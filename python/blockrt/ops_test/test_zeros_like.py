import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
# zeros_like: y 与 x 同 shape/dtype，全 0（不读取 x 的数据）
def torch_zeros_like_golden(x: torch.Tensor):
    return torch.zeros_like(x)


# ==========================================
# Module 封装
# ==========================================
class ZerosLikeTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        return torch.ops.mk_ascendc.zeros_like(x)


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = ZerosLikeTestModule()

    def forward(self, x: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(M, N, seed=42):
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    # zeros_like 是 INT32 2 维 [M, N]；输入数据不被读取，全 0 输出
    x_input = torch.randint(-100, 100, (M, N), dtype=torch.int32, device="npu")
    golden_y = torch.zeros_like(x_input.cpu())

    npu_y = kernel.forward(x_input)
    print(f"  [zeros_like INT32 M={M}, N={N}] y shape={tuple(npu_y.shape)} dtype={npu_y.dtype}")

    npu_y_cpu = npu_y.cpu()
    ok = (npu_y_cpu.shape == golden_y.shape) and (npu_y_cpu.dtype == golden_y.dtype) and \
         torch.allclose(npu_y_cpu, golden_y, rtol=0, atol=0)
    print(f"  前 5 个值: {npu_y_cpu.flatten()[:5].tolist()} (期望全 0)")
    print(f"  最大绝对误差: {torch.max(torch.abs(npu_y_cpu - golden_y)).item()}")
    print(f"  {'test pass!' if ok else 'test failed!'}")
    return ok


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    print("\n=== ZerosLike INT32 ===")
    run_single_test(M=8, N=6144)

    # print("\n=== ZerosLike INT32 (大行小 inner，跨多核) ===")
    # run_single_test(M=1024, N=4)
