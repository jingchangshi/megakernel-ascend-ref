import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
# concat_D: 沿最后一维拼接两个张量 (BF16)。
#   2D: y[b, n1+n2]  = cat(x1[b, n1], x2[b, n2])
#   3D: y[b, m, n1+n2] = cat(x1[b, m, n1], x2[b, m, n2])
def torch_concat_D_golden(x1, x2):
    return torch.cat([x1, x2], dim=-1)


# ==========================================
# Module 封装
# ==========================================
class ConcatDTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        return torch.ops.mk_ascendc.concat_D(x1, x2)


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = ConcatDTestModule()

    def forward(self, x1, x2):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x1, x2)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(shape1, shape2, seed=42):
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    x1 = torch.randn(*shape1, dtype=torch.bfloat16, device="npu")
    x2 = torch.randn(*shape2, dtype=torch.bfloat16, device="npu")

    golden_y = torch_concat_D_golden(x1.cpu(), x2.cpu())
    npu_y = kernel.forward(x1, x2)

    print(f"  [x1={list(shape1)}, x2={list(shape2)}] y shape={tuple(npu_y.shape)} dtype={npu_y.dtype}")

    npu_y_cpu = npu_y.cpu()
    ok = (npu_y_cpu.shape == golden_y.shape) and \
         torch.allclose(npu_y_cpu, golden_y, rtol=1e-2, atol=1e-2)

    # 拆列校验：y 前 n1 列应等于 x1，后 n2 列应等于 x2
    n1 = shape1[-1]
    left_ok = torch.allclose(npu_y_cpu[..., :n1], x1.cpu(), rtol=1e-2, atol=1e-2)
    right_ok = torch.allclose(npu_y_cpu[..., n1:], x2.cpu(), rtol=1e-2, atol=1e-2)
    print(f"  前 {n1} 列 == x1: {bool(left_ok)}; 后 {shape2[-1]} 列 == x2: {bool(right_ok)}")
    print(f"  最大绝对误差: {torch.max(torch.abs(npu_y_cpu - golden_y)).item():.6f}")
    print(f"  {'test pass!' if (ok and left_ok and right_ok) else 'test failed!'}")
    return ok and left_ok and right_ok


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    print("\n=== ConcatD 2D BF16 ===")
    run_single_test((8, 6144), (8, 6144))

    # print("\n=== ConcatD 3D BF16 ===")
    # run_single_test((4, 128, 256), (4, 128, 512))
