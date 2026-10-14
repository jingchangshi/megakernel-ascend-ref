---
name: megakernel-debug-profile
description: Build, install, run, debug, and collect validated profiling traces for MegaKernel workloads, especially GLM-5.2 TP1/TP8 runs on Ascend A5. Use when a request involves MegaKernel compilation, AICPU/AICore profiling, msnpureport collection, TP rank failures, missing or stale raw_profile data, or trace analysis. Do not use for unrelated C++ builds or generic NPU diagnostics.
---

# MegaKernel Debug and Profiling

Work from the repository root. Discover it with `git rev-parse --show-toplevel` when the current directory is uncertain. Preserve unrelated working-tree changes.

## Establish the requested outcome

Extract or reasonably infer these parameters before running:

- platform: normally `A5` on Ascend 950DT;
- physical devices and TP size;
- layer count, iteration count, and batch size;
- `synthetic` or `real` weights;
- whether the user wants diagnosis only, code changes, installation, or an actual profiling artifact.

Synthetic weights are appropriate for execution-path profiling unless the user requests numerical or checkpoint validation. State this in the handoff.

Installation mutates the configured CANN tree. Device reset, driver restart, killing unrelated jobs, or deleting existing profile runs requires explicit authorization. Never reset busy devices.

## Preflight

Before a run:

1. Read repository-local instructions if present.
2. Inspect `git status --short`; do not overwrite unrelated edits.
3. Check `npu-smi info` and ensure requested devices have no unrelated processes.
4. Locate `msnpureport`. Prefer `command -v msnpureport`; common fallback is `/usr/local/Ascend/driver/tools/msnpureport`.
5. Confirm the build contains the runtime profiling code and the correct platform flag. Profiling itself is selected when the workload starts, not when MegaKernel is compiled.

Use the repository environment and the installed shmem environment when available:

```bash
source ./set_env.sh
if [[ -f /mnt/share/x00464572/shmem/install/set_env.sh ]]; then
  source /mnt/share/x00464572/shmem/install/set_env.sh
fi
```

## Build and install

For an A5 build with runtime-selectable profiling:

```bash
bash ./build.sh -p A5 -j "${JOBS:-32}"
bash ./install.sh
```

Verify rather than trusting a successful command alone:

- `output/libaicpu_manager.so` is fresh;
- `output/lib/libmega.so` references the profiling AICPU SO selected by the source;
- `output/Ascend-aicpu_pk.tar.gz` contains both the normal manager and the profiling manager;
- the library inside the installed archive hashes to the freshly built manager.

For the current profiling design, preserve these invariants:

- AICPU logger and profile files use `/var/log/npu/slog/debug` inside the selected device context. `msnpureport -d N` performs physical-device selection; do not append the host device ID as a Device OS subdirectory.
- Initialize the global `device_id_path` in `testFunc` after C++ global initialization, not only from an `__attribute__((constructor))` function.
- A profiling-specific SO name prevents collision with a previously loaded non-profiling manager. Keep the host launch name and packaged filename identical.

## Run a workload

Use a unique UTC run ID so logs and traces are never overwritten. For the validated GLM-5.2 TP8 case:

```bash
RUN_ID="tp8_78l_10it_profile_$(date -u +%Y%m%dT%H%M%SZ)"
NUM_LAYERS=78 ITERATIONS=10 WEIGHTS=synthetic RUN_ID="$RUN_ID" \
  ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=3 \
  bash examples/models/glm_5_2/run_tp2.sh 0 1 2 3 4 5 6 7
```

Do not treat the launcher exit alone as sufficient. Check every rank log under `logs/glm_5_2/$RUN_ID/`:

- every rank exits with code 0;
- every rank reaches the requested final iteration;
- no traceback, exception, or runtime error is present;
- the reported layer, iteration, TP, device, and weights settings match the request.

For a risky runtime or packaging change, first use a cheap smoke run such as one layer, one iteration, and one idle device. Capture that device and require both AICPU and AICore files before launching a full TP8 run.

## Control SGLang MegaKernel profiling with HTTP

When SGLang contains the MegaKernel profiling API integration, use its existing
`/start_profile` and `/stop_profile` endpoints with the `MK` activity. Discover
the actual server port from the launch script or `server_args`; do not assume
SGLang's usual port. For example, `run_mtp.sh --port 8030` requires port 8030.

Before starting SGLang, disable collection so the HTTP request defines a clean
capture window. Do this after sourcing environment scripts that may default it
back to `ON`:

```bash
export ENABLE_PROFILE=OFF
export ENABLE_PROFILE_AICORE=OFF
unset SGLANG_PROFILE_V2
```

Also verify that the launcher's `PYTHONPATH` points at the SGLang checkout being
tested. A hard-coded path to another checkout silently bypasses local API
changes.

Start profiling:

```bash
curl -X POST http://127.0.0.1:8030/start_profile \
  -H 'Content-Type: application/json' \
  -d '{
    "activities": ["MK"],
    "mk_filter_level": 3,
    "mk_aicore": true
  }'
```

Send one or more inference requests, then stop future collection:

```bash
curl -X POST http://127.0.0.1:8030/stop_profile
```

`mk_filter_level` accepts `0..5`. If omitted, the worker preserves its current
`PROFILE_FILTER_LEVEL`; if that environment variable is also absent,
MegaKernel clamps the effective default to `0`. `mk_aicore` controls
`ENABLE_PROFILE_AICORE`. It may be omitted to preserve the worker's existing
setting. `MK` may be combined with ordinary profiler activities such as `CPU`
and `GPU`.

Verify that every TP rank logs both the start configuration and stop event. A
200 response from the HTTP frontend alone does not prove that every worker
received the setting. Capture with `msnpureport` only after `/stop_profile`
returns and the profiled inference has completed.

## Capture and convert profiling data

After the workload exits, run:

```bash
MSNPUREPORT=/usr/local/Ascend/driver/tools/msnpureport \
bash tools/profile/mega_profile.sh \
  --platform A5 \
  --devices 0,1,2,3,4,5,6,7 \
  --run-id "$RUN_ID" \
  --op-log "logs/glm_5_2/$RUN_ID/tp_rank0.log"
```

`mega_profile.sh` must:

- run each device capture in an isolated working directory;
- discover actual `raw_profile_*.data`, `raw_profile_aicore_*.data`, and optional host/map files recursively;
- accept both flat `hisi_logs/` dumps and legacy `hisi_logs/device-<id>/` layouts;
- reject a requested multi-device capture if any requested device is missing;
- emit timestamped names such as `mk_profile_device0_20260826T095907Z.json`;
- preserve existing run directories.

Do not ingest files with unrelated user prefixes merely to make device counts pass. Their op IDs and timestamps may belong to another workload.

## Validate the artifact

Require all of the following:

1. `manifest.json` parses and its `device_count` matches requested devices.
2. Every requested `raw/deviceN/` exists and contains non-empty AICPU and AICore files.
3. Every requested timestamped device trace parses as JSON and contains events.
4. `reports/combined.json` parses, is non-empty, and contains events from all devices.
5. `reports/profile_summary.txt` exists and the parser completed successfully.
6. Operator IDs or names agree with the workload graph. When using `--op-log`, individual device traces should contain mapped names.

For the current 4-AICPU-thread TP8 configuration, the expected shape is 8 raw files per device, 64 total. Treat that as configuration-specific rather than a universal constant.

## Diagnose missing or stale data

Use evidence from fresh and prior captures:

- Identical hashes across supposedly new runs indicate stale files.
- Files whose maximum op ID is far below the current graph op count are unrelated or stale.
- Empty `mega_pk_log.log` plus unchanged raw hashes suggests the expected manager or path was not used.
- No raw files despite a successful workload usually means `fopen` silently failed, profiling was compiled out, or the wrong AICPU SO was loaded.
- Data on only a subset of physical cards often means code incorrectly derived a Device OS directory from the host device ID.
- A successful `msnpureport` exit does not prove that profile files exist; inspect its captured tree.

When changing path or loading behavior, rebuild, reinstall, use a new run ID, run a one-device smoke test, and only then repeat the expensive TP workload.

For SGLang captures, pass the log from the same server process to `--op-log`.
Do not reuse a prior day's or prior launch's log: if the mapping contains N
names, AICore IDs at or above N remain numeric. Confirm the selected log has
the current `[DumpOpHandles]` block and covers the maximum raw op ID. The
current HTTP control toggles profiling but does not itself package an
`op_name_map_*.txt`, so correct log selection remains required.

## Analyze and hand off

Report the outcome first, including:

- exact TP, layers, iterations, batch size, and weight mode;
- rank success count;
- raw file count and per-device trace/event counts;
- whether JSON and combined parsing passed;
- clickable paths to the combined trace, manifest, summary, per-device trace, and rank logs;
- any skipped analysis caused by the configured profile filter level.

Never present a partial multi-device trace as successful. If the workload succeeded but capture validation failed, say so explicitly and preserve the diagnostic captures for inspection.
