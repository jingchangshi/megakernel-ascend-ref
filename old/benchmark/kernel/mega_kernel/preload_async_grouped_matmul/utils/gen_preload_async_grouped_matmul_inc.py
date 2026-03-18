#!/usr/bin/env python3
# gen_preload_async_matmul_inc.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# -----------------------
# Search space (you provided)
# -----------------------

L1M_LIST = [16]
L1N_LIST = [16,32,64, 128, 256, 512, 768, 1024, 2048]
L1K_LIST = [64, 128, 256, 384, 512, 768,1024, 2048]


UNIT_FLAG_LIST = [False, True]
SHUFFLEK_LIST = [False, True]

PRELOAD_STAGES_LIST = [1, 2]
L1_STAGES_LIST = [2, 4]
L0A_STAGES_LIST = [2, 4]
L0B_STAGES_LIST = [2, 4]
L0C_STAGES_LIST = [1, 2, 4]

# -----------------------
# Fixed capacities (bytes)
# -----------------------
L1_SIZE_BYTES = 512 * 1024
L0A_SIZE_BYTES = 64 * 1024
L0B_SIZE_BYTES = 64 * 1024
L0C_SIZE_BYTES = 128 * 1024

# dtype sizes
BF16_BYTES = 2
C_BYTES = 4  # you specified "*4" for C

# -----------------------
# l1k -> l0k mapping (you provided)
# -----------------------
L1K_TO_L0K = {
    2048: 512,
    1024: 256,
    768: 192,
    512: 128,
    384: 96,
    256: 64,
    128: 32,
    64: 16,
}


def bool_lit(x: bool) -> str:
    return "true" if x else "false"


def l1_fits(l1_stages: int, l1m: int, l1n: int, l1k: int) -> bool:
    # l1stages*(l1m*l1k + l1k*l1n)*2 <= L1_SIZE
    need = l1_stages * (l1m * l1k + l1k * l1n) * BF16_BYTES
    return need <= L1_SIZE_BYTES


def l0a_fits(l0a_stages: int, l0m: int, l0k: int) -> bool:
    # l0Astages*l0m*l0k*2 <= L0A_SIZE
    need = l0a_stages * l0m * l0k * BF16_BYTES
    return need <= L0A_SIZE_BYTES


def l0b_fits(l0b_stages: int, l0k: int, l0n: int) -> bool:
    # l0Bstages*l0k*l0n*2 <= L0B_SIZE
    need = l0b_stages * l0k * l0n * BF16_BYTES
    return need <= L0B_SIZE_BYTES


def l0c_fits(l0c_stages: int, l0m: int, l0n: int) -> bool:
    # l0Cstages*l0m*l0n*4 <= L0C_SIZE
    need = l0c_stages * l0m * l0n * C_BYTES
    return need <= L0C_SIZE_BYTES


def gen_lines() -> Iterable[str]:
    for l1m in L1M_LIST:
        for l1n in L1N_LIST:
            for l1k in L1K_LIST:
                l0k = L1K_TO_L0K.get(l1k)
                if l0k is None:
                    continue

                l0m = l1m
                l0n = l1n

                for unit_flag in UNIT_FLAG_LIST:
                    for shufflek in SHUFFLEK_LIST:
                        for preload_stages in PRELOAD_STAGES_LIST:
                            for l1_stages in L1_STAGES_LIST:
                                # constraint: preload <= l1
                                if preload_stages >= l1_stages:
                                    print("preload_stages >= l1_stages")
                                    continue

                                # L1 capacity constraint
                                if not l1_fits(l1_stages, l1m, l1n, l1k):
                                    print("not l1_fits(l1_stages, l1m, l1n, l1k)")
                                    continue

                                for l0a_stages in L0A_STAGES_LIST:
                                    if not l0a_fits(l0a_stages, l0m, l0k):
                                        print("not l0a_fits(l0a_stages, l0m, l0k)")
                                        continue

                                    for l0b_stages in L0B_STAGES_LIST:
                                        if not l0b_fits(l0b_stages, l0k, l0n):
                                            print("not l0b_fits(l0b_stages, l0k, l0n)")
                                            continue

                                        for l0c_stages in L0C_STAGES_LIST:
                                            if not l0c_fits(l0c_stages, l0m, l0n):
                                                print("not l0c_fits(l0c_stages, l0m, l0n)")
                                                continue

                                            yield (
                                                "GEN_PRELOAD_ASYNC_GROUPEDMATMUL("
                                                f"{l1m}, {l1n}, {l1k}, {l0k}, "
                                                f"{bool_lit(unit_flag)}, {bool_lit(shufflek)}, "
                                                f"{preload_stages}, {l1_stages}, {l0a_stages}, {l0b_stages}, {l0c_stages}"
                                                ");"
                                            )


def main() -> None:
    lines = list(gen_lines())
    lines.sort()

    out_path = "generated_preload_async_grouped_matmul.inc"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated. DO NOT EDIT.\n")
        f.write(f"// Count: {len(lines)}\n\n")
        for ln in lines:
            f.write(ln + "\n")

    print(f"[OK] Wrote {len(lines)} lines -> {out_path}")


if __name__ == "__main__":
    main()
