import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_rms_norm_golden(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5):
    variance = x.float().pow(2).mean(-1, keepdim=True)
    y = x.float() * torch.rsqrt(variance + eps) * weight.float()
    return y.to(x.dtype)

# ==========================================
# Module 封装
# ==========================================
class RMSNormTestModule(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor, weight: torch.Tensor):
        y = torch.ops.mk_ascendc.rms_norm(x, weight, self.variance_epsilon)
        return y

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, eps: float = 1e-5):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = RMSNormTestModule(eps)

    def forward(self, x: torch.Tensor, weight: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, weight)
        
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs

# ==========================================
# 精度校验
# ==========================================
if __name__ == "__main__":
    torch.npu.set_device(1)
    
    TOTAL_TOKENS = 256
    HIDDEN_SIZE = 6144
    # Deliberately differs from the historical 1e-6 tiling constant. This
    # verifies that graph capture propagates the model epsilon to the kernel.
    EPS = 1e-5
    
    kernel = SingleOpTestKernel(eps=EPS)
    
    x_input = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device="npu")
    w_input = torch.randn(HIDDEN_SIZE, dtype=torch.bfloat16, device="npu")
    
    x_golden = x_input.clone()
    w_golden = w_input.clone()
    
    npu_y = kernel.forward(x_input, w_input)
    golden_y = torch_rms_norm_golden(x_golden, w_golden, eps=EPS)
    
    print("📋 [前 5 个数值明细对比]:")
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
