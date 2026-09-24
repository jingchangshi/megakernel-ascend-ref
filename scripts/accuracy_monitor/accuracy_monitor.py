#!/usr/bin/env python3
"""
Unified accuracy monitor for a running sglang server.

Provides three independent check modules:
  1. Golden output check
  2. GSM8K quick regression
  3. Logprobs distribution check

The script does NOT require sglang/megakernel imports and can be run standalone.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np  # type: ignore
import requests

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a",
    'def fibonacci(n):\n    """Return the nth Fibonacci number."""',
    "The three primary colors are",
    "Explain quantum computing in simple terms:",
    "What is the meaning of life?",
    "Write a haiku about mountains:",
    "The future of artificial intelligence is",
]

# max_new_tokens used by every /generate call (baseline generation, golden
# check and logprobs check).  Keep all call sites consistent: comparing runs
# generated with different lengths can never reproduce a 1.0 match rate.
GENERATION_MAX_NEW_TOKENS = 128


# --------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
class _Color:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    RESET = "\033[0m"


def _green(text: str) -> str:
    return f"{_Color.GREEN}{text}{_Color.RESET}"


def _red(text: str) -> str:
    return f"{_Color.RED}{text}{_Color.RESET}"


def _yellow(text: str) -> str:
    return f"{_Color.YELLOW}{text}{_Color.RESET}"


def _cyan(text: str) -> str:
    return f"{_Color.CYAN}{text}{_Color.RESET}"


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------
def load_prompts(prompts_file: Optional[str]) -> List[str]:
    if prompts_file and Path(prompts_file).exists():
        with open(Path(prompts_file), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and all(isinstance(p, str) for p in data):
            return data
        if isinstance(data, dict) and "prompts" in data:
            return data["prompts"]
        raise ValueError(
            "prompts file must be a JSON array of strings or an object with a 'prompts' key"
        )
    return DEFAULT_PROMPTS


# ---------------------------------------------------------------------------
# sglang /generate interaction
# ---------------------------------------------------------------------------
def call_generate(
    server_url: str,
    prompt: str,
    max_new_tokens: int,
    return_logprob: bool = False,
    top_k: Optional[int] = None,
) -> Tuple[str, Optional[List[Any]], Optional[List[Any]]]:
    payload: Dict[str, Any] = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
        },
        "return_logprob": return_logprob,
    }
    if return_logprob and top_k is not None:
        payload["top_logprobs_num"] = top_k
        payload["return_text_in_logprobs"] = True

    try:
        response = requests.post(
            f"{server_url}/generate",
            json=payload,
            timeout=300,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Failed to call /generate: {exc}") from exc

    data = response.json()
    text = data.get("text", "")
    token_logprobs: Optional[List[Any]] = None
    top_logprobs: Optional[List[Any]] = None

    if return_logprob and isinstance(data.get("meta_info"), dict):
        meta = data["meta_info"]
        token_logprobs = meta.get("output_token_logprobs")
        top_logprobs = meta.get("output_top_logprobs")

    return text, token_logprobs, top_logprobs


def generate_baseline(
    server_url: str, prompts: List[str], top_k: int
) -> List[Dict[str, Any]]:
    """Generate a golden baseline containing text + logprobs for each prompt."""
    entries: List[Dict[str, Any]] = []
    for idx, prompt in enumerate(prompts, 1):
        print(f"[{idx}/{len(prompts)}] Generating baseline for prompt: {prompt[:60]}...")
        text, token_logprobs, top_logprobs = call_generate(
            server_url,
            prompt,
            max_new_tokens=GENERATION_MAX_NEW_TOKENS,
            return_logprob=True,
            top_k=top_k,
        )
        entries.append(
            {
                "prompt": prompt,
                "text": text,
                "output_token_logprobs": token_logprobs,
                "output_top_logprobs": top_logprobs,
            }
        )
    return entries


# ---------------------------------------------------------------------------
# Text / token matching helpers
# ---------------------------------------------------------------------------
def _extract_token_ids(logprobs: List[Any]) -> List[int]:
    return [entry[1] for entry in logprobs if isinstance(entry, (list, tuple)) and len(entry) >= 2]


def compute_token_match_rate(
    golden_tokens: List[int], current_tokens: List[int]
) -> float:
    matches = 0
    max_len = max(len(golden_tokens), len(current_tokens))
    if max_len == 0:
        return 1.0
    for g, c in zip(golden_tokens, current_tokens):
        if g == c:
            matches += 1
    return matches / max_len


def compute_text_match_rate(golden_text: str, current_text: str) -> float:
    golden_words = golden_text.split()
    current_words = current_text.split()
    return compute_token_match_rate(
        [hash(w) for w in golden_words], [hash(w) for w in current_words]
    )


# ---------------------------------------------------------------------------
# Logprobs distribution helpers
# ---------------------------------------------------------------------------
def _softmax(logits: List[float]) -> np.ndarray:
    arr = np.array(logits, dtype=np.float64)
    if arr.size == 0:
        return arr
    arr -= np.max(arr)
    exp_arr = np.exp(arr)
    return exp_arr / np.sum(exp_arr)


def _position_kl_and_overlap(
    golden_pos: List[Any], current_pos: List[Any], top_k: int
) -> Tuple[Optional[float], Optional[float], Optional[bool]]:
    if not isinstance(golden_pos, (list, tuple)) or not isinstance(current_pos, (list, tuple)):
        return None, None, None

    g = golden_pos[:top_k]
    c = current_pos[:top_k]
    if not g or not c:
        return None, None, None

    if not all(isinstance(e, (list, tuple)) and len(e) >= 2 for e in g + c):
        return None, None, None

    g_ids = [e[1] for e in g]
    c_ids = [e[1] for e in c]
    g_logprobs = [e[0] for e in g]
    c_logprobs = [e[0] for e in c]

    # Build distributions over the union of token IDs.
    union_ids = sorted(set(g_ids) | set(c_ids))
    id_to_idx = {tid: i for i, tid in enumerate(union_ids)}

    p = np.zeros(len(union_ids), dtype=np.float64)
    q = np.zeros(len(union_ids), dtype=np.float64)

    g_probs = _softmax(g_logprobs)
    c_probs = _softmax(c_logprobs)

    for idx, tid in enumerate(g_ids):
        p[id_to_idx[tid]] = g_probs[idx]
    for idx, tid in enumerate(c_ids):
        q[id_to_idx[tid]] = c_probs[idx]

    # KL(golden || current).  Give current distribution a small floor to avoid
    # log(0) and then re-normalise.
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    q = q / q.sum()

    kl = float(np.sum(p * np.log(p / q)))

    # Top-k rank overlap: Jaccard similarity of token ID sets.
    intersection = set(g_ids) & set(c_ids)
    union = set(g_ids) | set(c_ids)
    jaccard = len(intersection) / len(union) if union else 1.0

    # Argmax match: first entry is the most likely token.
    argmax_match = g_ids[0] == c_ids[0]

    return kl, jaccard, argmax_match


def prompt_logprobs_metrics(
    golden_top: List[Any], current_top: List[Any], top_k: int
) -> Tuple[float, float, float]:
    """Return (mean_kl, mean_rank_overlap, token_match_rate) for a single prompt."""
    min_len = min(len(golden_top), len(current_top))
    compared = 0
    kls: List[float] = []
    overlaps: List[float] = []
    argmax_matches = 0

    for i in range(min_len):
        kl, overlap, am = _position_kl_and_overlap(golden_top[i], current_top[i], top_k)
        if kl is None or overlap is None or am is None:
            continue
        kls.append(kl)
        overlaps.append(overlap)
        argmax_matches += int(am)
        compared += 1

    mean_kl = float(np.mean(kls)) if kls else float("nan")
    mean_overlap = float(np.mean(overlaps)) if overlaps else float("nan")
    # Rate over the positions actually compared.  Dividing by the max length
    # instead capped the rate at min_len/max_len (e.g. 64/128 = 0.5) even when
    # the compared positions matched perfectly.
    token_match = argmax_matches / compared if compared else 1.0
    return mean_kl, mean_overlap, token_match


# ---------------------------------------------------------------------------
# Module 1: Golden output check
# ---------------------------------------------------------------------------
def run_golden_check(
    server_url: str,
    prompts: List[str],
    golden_path: Path,
    token_match_threshold: float,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"enabled": True}

    if golden_path.exists():
        with open(golden_path, "r", encoding="utf-8") as f:
            baseline = json.load(f)

        per_prompt_results: List[Dict[str, Any]] = []
        all_match_rates: List[float] = []

        for idx, (entry, prompt) in enumerate(zip(baseline, prompts), 1):
            print(f"[{idx}/{len(prompts)}] Golden check: {prompt[:60]}...")
            current_text, current_token_logprobs, _ = call_generate(
                server_url,
                prompt,
                max_new_tokens=GENERATION_MAX_NEW_TOKENS,
                return_logprob=True,
            )

            if current_token_logprobs is not None and "output_token_logprobs" in entry:
                golden_tokens = _extract_token_ids(entry["output_token_logprobs"])
                current_tokens = _extract_token_ids(current_token_logprobs)
                match_rate = compute_token_match_rate(golden_tokens, current_tokens)
            else:
                match_rate = compute_text_match_rate(entry.get("text", ""), current_text)

            per_prompt_results.append(
                {
                    "prompt": prompt,
                    "match_rate": round(match_rate, 4),
                    "passed": match_rate >= token_match_threshold,
                    "baseline_text_preview": entry.get("text", "")[:120],
                    "current_text_preview": current_text[:120],
                }
            )
            all_match_rates.append(match_rate)

        if len(baseline) != len(prompts):
            print(
                _yellow(
                    f"Warning: baseline has {len(baseline)} prompts, "
                    f"current run has {len(prompts)}."
                )
            )

        mean_match = float(np.mean(all_match_rates)) if all_match_rates else 0.0
        passed = mean_match >= token_match_threshold

        result.update(
            {
                "passed": passed,
                "mean_token_match": round(mean_match, 4),
                "threshold": token_match_threshold,
                "per_prompt": per_prompt_results,
            }
        )
    else:
        print(f"Golden baseline not found at {golden_path}; generating a new one...")
        entries = generate_baseline(server_url, prompts, top_k=5)
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        with open(golden_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        result.update(
            {
                "passed": True,
                "message": "Golden baseline generated",
                "path": str(golden_path),
            }
        )

    return result


# ---------------------------------------------------------------------------
# Module 2: GSM8K quick regression
# ---------------------------------------------------------------------------
def run_gsm8k_check(
    server_url: str,
    sglang_dir: str,
    num_questions: int,
    threshold: float,
    data_path: Optional[str],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"enabled": True}

    if not data_path or not Path(data_path).exists():
        result.update(
            {
                "passed": None,
                "message": "GSM8K data path not provided or does not exist; skipping.",
            }
        )
        print(_yellow(result["message"]))
        return result

    script_path = Path(sglang_dir) / "benchmark" / "gsm8k" / "bench_sglang.py"
    if not script_path.exists():
        msg = f"GSM8K benchmark script not found: {script_path}"
        print(_red(msg))
        result.update({"passed": False, "message": msg})
        return result

    host = server_url.rsplit(":", 1)[0].replace("http://", "").replace("https://", "")
    port = server_url.rsplit(":", 1)[1]

    cmd = [
        "python3",
        str(script_path),
        "--num-questions",
        str(num_questions),
        "--host",
        host,
        "--port",
        port,
        "--data-path",
        str(data_path),
        "--max-new-tokens",
        "1500",
    ]

    print(f"Running GSM8K benchmark:\n  {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
        )
    except subprocess.TimeoutExpired as exc:
        result.update({"passed": False, "message": f"GSM8K benchmark timed out: {exc}"})
        return result
    except Exception as exc:  # pylint: disable=broad-except
        result.update({"passed": False, "message": f"GSM8K benchmark failed: {exc}"})
        return result

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    accuracy_match = re.search(r"^Accuracy:\s*([\d\.]+)", stdout, re.MULTILINE)
    invalid_match = re.search(r"^Invalid:\s*(\d+)", stdout, re.MULTILINE)
    latency_match = re.search(r"^Latency:\s*([\d\.]+)", stdout, re.MULTILINE)

    accuracy = float(accuracy_match.group(1)) if accuracy_match else 0.0
    invalid = int(invalid_match.group(1)) if invalid_match else None
    latency = float(latency_match.group(1)) if latency_match else None

    passed = accuracy >= threshold

    result.update(
        {
            "passed": passed,
            "accuracy": accuracy,
            "threshold": threshold,
            "invalid": invalid,
            "latency": latency,
            "num_questions": num_questions,
        }
    )

    if proc.returncode != 0:
        result["passed"] = False
        result["benchmark_error"] = stderr or stdout

    return result


# ---------------------------------------------------------------------------
# Module 3: Logprobs distribution check
# ---------------------------------------------------------------------------
def run_logprobs_check(
    server_url: str,
    prompts: List[str],
    golden_path: Path,
    top_k: int,
    kl_threshold: float,
    rank_overlap_threshold: float,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"enabled": True}

    if not golden_path.exists():
        print(
            f"Golden baseline (with logprobs) not found at {golden_path}; generating..."
        )
        entries = generate_baseline(server_url, prompts, top_k=top_k)
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        with open(golden_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        result.update(
            {
                "passed": True,
                "message": "Golden baseline (with logprobs) generated",
                "path": str(golden_path),
            }
        )
        return result

    with open(golden_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    baseline_by_prompt = {entry.get("prompt"): entry for entry in baseline}

    kls: List[float] = []
    overlaps: List[float] = []
    token_matches: List[float] = []
    per_prompt_results: List[Dict[str, Any]] = []

    for idx, prompt in enumerate(prompts, 1):
        print(f"[{idx}/{len(prompts)}] Logprobs check: {prompt[:60]}...")
        _, _, current_top = call_generate(
            server_url,
            prompt,
            max_new_tokens=GENERATION_MAX_NEW_TOKENS,
            return_logprob=True,
            top_k=top_k,
        )

        entry = baseline_by_prompt.get(prompt)
        if entry is None:
            print(_yellow(f"  No matching golden baseline entry for prompt: {prompt[:60]}..."))
            continue

        golden_top = entry.get("output_top_logprobs")
        if not golden_top or not current_top:
            print(_yellow("  Skipping prompt: missing logprobs data."))
            continue

        mean_kl, mean_overlap, token_match = prompt_logprobs_metrics(
            golden_top, current_top, top_k
        )

        per_prompt_results.append(
            {
                "prompt": prompt,
                "mean_kl": round(float(mean_kl), 6) if not np.isnan(mean_kl) else None,
                "mean_rank_overlap": round(float(mean_overlap), 4)
                if not np.isnan(mean_overlap)
                else None,
                "token_match_rate": round(float(token_match), 4),
            }
        )

        if not np.isnan(mean_kl):
            kls.append(mean_kl)
        if not np.isnan(mean_overlap):
            overlaps.append(mean_overlap)
        token_matches.append(token_match)

    mean_kl = float(np.mean(kls)) if kls else float("nan")
    mean_overlap = float(np.mean(overlaps)) if overlaps else float("nan")
    mean_token_match = float(np.mean(token_matches)) if token_matches else float("nan")

    passed = (
        not np.isnan(mean_kl)
        and not np.isnan(mean_overlap)
        and mean_kl <= kl_threshold
        and mean_overlap >= rank_overlap_threshold
    )

    result.update(
        {
            "passed": passed,
            "mean_kl": round(float(mean_kl), 6) if not np.isnan(mean_kl) else None,
            "mean_rank_overlap": round(float(mean_overlap), 4)
            if not np.isnan(mean_overlap)
            else None,
            "mean_token_match": round(float(mean_token_match), 4)
            if not np.isnan(mean_token_match)
            else None,
            "kl_threshold": kl_threshold,
            "rank_overlap_threshold": rank_overlap_threshold,
            "top_k": top_k,
            "per_prompt": per_prompt_results,
        }
    )

    return result


# ---------------------------------------------------------------------------
# Reporting and CLI
# ---------------------------------------------------------------------------
def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Accuracy monitor for a running sglang server.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="sglang server host")
    parser.add_argument("--port", type=int, default=18333, help="sglang server port")
    parser.add_argument(
        "--golden-check", action="store_true", help="Enable golden output check"
    )
    parser.add_argument(
        "--gsm8k-check", action="store_true", help="Enable GSM8K accuracy check"
    )
    parser.add_argument(
        "--logprobs-check", action="store_true", help="Enable logprobs distribution check"
    )
    parser.add_argument(
        "--golden-path",
        default="./golden_baseline.json",
        help="Golden baseline file path (used by golden and logprobs checks)",
    )
    parser.add_argument(
        "--gsm8k-questions",
        type=int,
        default=10,
        help="Number of GSM8K questions (default: 30)",
    )
    parser.add_argument(
        "--gsm8k-threshold",
        type=float,
        default=0.85,
        help="Minimum GSM8K accuracy (default: 0.85)",
    )
    parser.add_argument(
        "--gsm8k-data-path",
        default="./GSM8K.jsonl",
        help="Path to GSM8K dataset (e.g. /path/to/GSM8K.jsonl)",
    )
    parser.add_argument(
        "--logprobs-kl-threshold",
        type=float,
        default=0.15,
        help="KL divergence threshold (default: 0.15)",
    )
    parser.add_argument(
        "--logprobs-rank-overlap",
        type=float,
        default=0.8,
        help="Top-k rank overlap threshold (default: 0.8)",
    )
    parser.add_argument(
        "--logprobs-top-k",
        type=int,
        default=5,
        help="Number of top logprobs to compare (default: 5)",
    )
    parser.add_argument(
        "--token-match-rate",
        type=float,
        default=0.7,
        help="Minimum token match rate for golden check (default: 0.7)",
    )
    parser.add_argument(
        "--prompts-file",
        default=None,
        help="Custom prompts JSON file (array of strings)",
    )
    parser.add_argument(
        "--output-report",
        default="./accuracy_report.json",
        help="Output JSON report path",
    )
    parser.add_argument(
        "--sglang-dir",
        dest="sglang_dir",
        default="../sglang",
        help="Path to sglang repo (needed for GSM8K)",
    )
    return parser


def print_summary(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 70)
    print(_cyan("Accuracy Monitor Summary"))
    print(f"Server : {report['server']}")
    print(f"Time   : {report['timestamp']}")
    print("-" * 70)

    for mod_name, mod_result in report["modules"].items():
        if not mod_result.get("enabled"):
            print(f"{mod_name}: {_yellow('DISABLED')}")
            continue

        passed = mod_result.get("passed")
        status = _green("PASS") if passed else _red("FAIL")
        if passed is None:
            status = _yellow("SKIP")
        print(f"{mod_name}: {status}")

        if "mean_token_match" in mod_result:
            print(f"  mean_token_match = {mod_result['mean_token_match']}")
        if "mean_kl" in mod_result:
            print(f"  mean_kl          = {mod_result['mean_kl']}")
        if "mean_rank_overlap" in mod_result:
            print(f"  mean_rank_overlap= {mod_result['mean_rank_overlap']}")
        if "accuracy" in mod_result:
            print(f"  accuracy         = {mod_result['accuracy']}")
        if "message" in mod_result:
            print(f"  message          = {mod_result['message']}")

    overall = report.get("overall_passed", False)
    print("-" * 70)
    print(f"Overall: {_green('PASS') if overall else _red('FAIL')}")
    print("=" * 70 + "\n")


def main() -> int:
    parser = build_cli_parser()
    args = parser.parse_args()

    # If no module flag is provided, run all three by default.
    if not any([args.golden_check, args.gsm8k_check, args.logprobs_check]):
        args.golden_check = True
        args.gsm8k_check = True
        args.logprobs_check = True

    server_url = f"http://{args.host}:{args.port}"
    prompts = load_prompts(args.prompts_file)
    golden_path = Path(args.golden_path)

    report: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + "Z",
        "server": server_url,
        "modules": {},
    }

    # Module 1: Golden output check
    if args.golden_check:
        try:
            report["modules"]["golden_check"] = run_golden_check(
                server_url,
                prompts,
                golden_path,
                args.token_match_rate,
            )
        except Exception as exc:  # pylint: disable=broad-except
            report["modules"]["golden_check"] = {
                "enabled": True,
                "passed": False,
                "error": str(exc),
            }
            print(_red(f"Golden check failed: {exc}"))
    else:
        report["modules"]["golden_check"] = {"enabled": False}

    # Module 2: GSM8K quick regression
    if args.gsm8k_check:
        try:
            report["modules"]["gsm8k_check"] = run_gsm8k_check(
                server_url,
                args.sglang_dir or "",
                args.gsm8k_questions,
                args.gsm8k_threshold,
                args.gsm8k_data_path,
            )
        except Exception as exc:  # pylint: disable=broad-except
            report["modules"]["gsm8k_check"] = {
                "enabled": True,
                "passed": False,
                "error": str(exc),
            }
            print(_red(f"GSM8K check failed: {exc}"))
    else:
        report["modules"]["gsm8k_check"] = {"enabled": False}

    # Module 3: Logprobs distribution check
    if args.logprobs_check:
        try:
            report["modules"]["logprobs_check"] = run_logprobs_check(
                server_url,
                prompts,
                golden_path,
                args.logprobs_top_k,
                args.logprobs_kl_threshold,
                args.logprobs_rank_overlap,
            )
        except Exception as exc:  # pylint: disable=broad-except
            report["modules"]["logprobs_check"] = {
                "enabled": True,
                "passed": False,
                "error": str(exc),
            }
            print(_red(f"Logprobs check failed: {exc}"))
    else:
        report["modules"]["logprobs_check"] = {"enabled": False}

    # Overall pass/fail
    overall_passed = all(
        mod.get("passed") is True
        for mod in report["modules"].values()
        if mod.get("enabled")
    )
    report["overall_passed"] = overall_passed

    # Write report
    try:
        output_path = Path(args.output_report)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Report written to: {output_path}")
    except Exception as exc:  # pylint: disable=broad-except
        print(_red(f"Failed to write report: {exc}"))

    print_summary(report)
    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
