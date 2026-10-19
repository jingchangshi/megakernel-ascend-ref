"""Pass torchrun's rank/device to the existing manually ranked forward test."""

import os
from pathlib import Path
import runpy
import sys


def main():
    script = Path(__file__).with_name("test_forward.py")
    if not script.is_file() or script.stat().st_size == 0:
        raise RuntimeError(f"missing or empty forward test: {script}")
    if "RANK" not in os.environ or "LOCAL_RANK" not in os.environ:
        raise RuntimeError("use torchrun to launch one process per NPU")
    local_rank = int(os.environ["LOCAL_RANK"])
    selected_devices = os.environ.get("_MK_EP_DEVICE_IDS", "")
    device_id = int(selected_devices.split(",")[local_rank]) if selected_devices else local_rank
    print(f"[rank {os.environ['RANK']}] forward launcher selects npu:{device_id}", flush=True)
    sys.argv = [
        str(script), *sys.argv[1:],
        "--rank", os.environ["RANK"], "--device_id", str(device_id),
    ]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
