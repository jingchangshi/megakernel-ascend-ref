import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_swiglu_golden(x: torch.Tensor, dim: int = -1):
    # SwiGLU: SiLU(left) * right
    # 与 C++ 内核实现一致: B = x[:, half:], A = x[:, :colLen], output = SiLU(A) * B
    half = x.shape[dim] // 2
    x1 = x[..., :half]   # A (left half)
    x2 = x[..., half:]   # B (right half)
    return (torch.nn.functional.silu(x1.float()) * x2.float()).to(x.dtype)

# ==========================================
# Module 封装
# ==========================================
class SwigluTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        y = torch.ops.mk_ascendc.swiglu(x)
        return y

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = SwigluTestModule()

    def forward(self, x: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x)

        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs

# ==========================================
# 精度校验
# ==========================================
if __name__ == "__main__":
    torch.npu.set_device(0)

    TOTAL_TOKENS = 256
    HIDDEN_SIZE = 3072

    kernel = SingleOpTestKernel()

    # swiglu 输入最后一维为 2x 输出，因为左右各占一半
    x_input = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE * 2, dtype=torch.bfloat16, device="npu")

    x_golden = x_input.clone()

    npu_y = kernel.forward(x_input)
    golden_y = torch_swiglu_golden(x_golden)

    print("[前 5 个数值明细对比]:")
    flat_npu = npu_y.flatten()
    flat_golden = golden_y.flatten()
    for i in range(5):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"  位置 [{i}]: NPU = {val_npu:<10.6f} |  Golden = {val_golden:<10.6f} | 绝对误差 = {abs_diff:.6f}")
    print("-" * 50)

    max_diff = torch.max(torch.abs(npu_y.float() - golden_y.float())).item()
    print(f"最大绝对误差 (Max Abs Diff): {max_diff}")

    if torch.allclose(npu_y, golden_y, rtol=1e-2, atol=1e-3):
        print(" test pass! ")
    else:
        print(" test failed! ")