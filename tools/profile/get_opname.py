#!/usr/bin/env python3
import argparse
import re


def parse_opnames(log_file: str) -> str:
    if not log_file:
        raise ValueError("log file path is empty")

    begin_tag = "[DumpOpHandles]=====BEGIN====="

    op_names = []
    started = False

    try:
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not started:
                    if begin_tag in line:
                        started = True
                    continue

                if "[DumpOpHandles]" in line and "END" in line:
                    break

                match = re.search(r"opName:([^\s]+)", line)
                if match:
                    op_names.append(match.group(1))

    except OSError as e:
        raise RuntimeError(f"failed to read log file: {log_file}") from e

    return ",".join(op_names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "log_file",
        type=str,
        help="input log file path"
    )

    args = parser.parse_args()
    print(parse_opnames(args.log_file))


if __name__ == "__main__":
    main()
