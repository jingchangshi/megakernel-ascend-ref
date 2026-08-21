import argparse
import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# 使用指南
# 指定全部维度
# python test_matmul.py --m 8192 --k 128 --n 128

# 只指定部分维度（未指定的默认为128）
# python test_matmul.py --m 256 --k 6144

# 不指定参数，使用默认 TEST_CASES
# python test_matmul.py

# ==========================================
# Golden 实现
# ==========================================
# C++ convention: A[M,K] @ B[N,K]^T = Y[M,N]
# B is stored as [N, K] RowMajor (= ColumnMajor [K, N])
# Golden: Y = A @ B^T
def torch_matmul_golden(A: torch.Tensor, B: torch.Tensor):
    # FP32 matmul -> cast to BF16 -> back to FP32 (matches C++ golden: (float)(bfloat16)sum)
    result = torch.matmul(A.float(), B.float().t())
    return result.to(A.dtype).float()


# ==========================================
# Module 封装
# ==========================================
class MatmulTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor):
        y = torch.ops.mk_ascendc.matmul_colmajor(A, B, 1)
        return y


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = MatmulTestModule()

    def forward(self, A: torch.Tensor, B: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(A, B)

        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
# MatMul A5 ColumnMajor kernel L1TileShape = <256, 256, 128>
# A[M,K] @ B^T[K,N] = Y[M,N], dtype = BF16
# B stored as [N, K] RowMajor (same as C++ matmulA5 test)
# K must be multiple of 128
TEST_CASES = [
    # (M,   K,     N)      来源
    # (256,  6144,  160),   # qkv projection
    # (256,  6144,  256),   # gate projection
    # (256,  6144,  6144),  # square hidden
    # (256,  128,   128),   # small head
    # (4,    6144,  160),   # low batch
    # (4,    6144,  6144),  # low batch full
    (8192, 128,   128),   # large M
    # (128,  128,   128),   # small square
    # (256,  6144,  512),   # lmhead
]


def run_single_test(M, K, N, dtype=torch.bfloat16):
    kernel = SingleOpTestKernel()

    # Generate FP32 first, then convert to BF16 (same as C++ test)
    A_input = torch.randn(M, K, dtype=torch.float32).to(dtype).to("npu")
    B_input = torch.randn(N, K, dtype=torch.float32).to(dtype).to("npu")

    # Golden uses the BF16 values (same data NPU sees)
    A_golden = A_input.cpu()
    B_golden = B_input.cpu()

    npu_y = kernel.forward(A_input, B_input)
    golden_y = torch_matmul_golden(A_golden, B_golden).npu()
    print(f"  Shape: A=[{M},{K}], B=[{N},{K}], Y=[{M},{N}]")

    # 前5个值对比
    flat_npu = npu_y.flatten()
    flat_golden = golden_y.flatten()
    for i in range(min(5, flat_npu.numel())):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"    位置 [{i}]: NPU = {val_npu:<10.6f} |  Golden = {val_golden:<10.6f} | 绝对误差 = {abs_diff:.6f}")

    max_diff = torch.max(torch.abs(npu_y.float() - golden_y.float())).item()
    print(f"    最大絶对误差 (Max Abs Diff): {max_diff}")

    # BF16 has ~1e-2 precision, use rtol=1e-2, atol=1e-3
    passed = torch.allclose(npu_y.float(), golden_y.float(), rtol=1e-2, atol=1e-3)
    return passed


def parse_args():
    parser = argparse.ArgumentParser(description="Matmul operator test")
    parser.add_argument("--m", type=int, help="M dimension (rows of A)")
    parser.add_argument("--k", type=int, help="K dimension (cols of A / cols of B)")
    parser.add_argument("--n", type=int, help="N dimension (rows of B)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.npu.set_device(0)

    # If any of m, k, n is specified via command line, use that single test case instead of TEST_CASES
    if args.m is not None or args.k is not None or args.n is not None:
        m_val = args.m if args.m is not None else 128
        k_val = args.k if args.k is not None else 128
        n_val = args.n if args.n is not None else 128
        test_cases = [(m_val, k_val, n_val)]
    else:
        test_cases = TEST_CASES

    all_pass = True
    for M, K, N in test_cases:
        print(f"\n{'='*60}")
        print(f"Test case: M={M}, K={K}, N={N}, dtype=BF16")
        print(f"{'='*60}")
        try:
            passed = run_single_test(M, K, N)
            if passed:
                print(f"  Result: PASS")
            else:
                print(f"  Result: FAILED")
                all_pass = False
        except Exception as e:
            print(f"  Result: ERROR - {e}")
            import traceback
            traceback.print_exc()
            all_pass = False
            # Reset NPU device to recover from aicore error state
            try:
                torch.npu.synchronize()
            except Exception:
                pass

    print(f"\n{'#'*60}")
    if all_pass:
        print("All test cases PASSED!")
    else:
        print("Some test cases FAILED!")
    print(f"{'#'*60}")