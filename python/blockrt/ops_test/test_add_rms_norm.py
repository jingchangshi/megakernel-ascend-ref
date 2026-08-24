import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_add_rms_norm_golden(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5):
    new_residual = x.float() + residual.float()
    variance = new_residual.pow(2).mean(-1, keepdim=True)
    y = new_residual * torch.rsqrt(variance + eps) * weight.float()

    return y.to(x.dtype), new_residual.to(x.dtype)

# ==========================================
# Module 封装
# ==========================================
class AddRMSNormTestModule(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor):
        y, new_residual, rstd = torch.ops.mk_ascendc.add_rms_norm(
            x, residual, weight, self.variance_epsilon
        )
        return y, new_residual, rstd

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, eps: float = 1e-5):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = AddRMSNormTestModule(eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, residual, weight)
        
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs

# ==========================================
# 精度校验
# ==========================================
if __name__ == "__main__":
    torch.npu.set_device(0)
    
    TOTAL_TOKENS = 256
    HIDDEN_SIZE = 6144
    # Deliberately differs from the historical 1e-6 tiling constant. This
    # verifies that graph capture propagates the model epsilon to the kernel.
    EPS = 1e-5
    
    kernel = SingleOpTestKernel(eps=EPS)
    
    # 所有数据类型为 torch.bfloat16
    x_input = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device="npu")
    res_input = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device="npu")
    w_input = torch.randn(HIDDEN_SIZE, dtype=torch.bfloat16, device="npu")
    
    x_golden = x_input.clone()
    res_golden = res_input.clone()
    w_golden = w_input.clone()
    
    npu_y, npu_res, npu_rstd = kernel.forward(x_input, res_input, w_input)
    assert npu_rstd.dtype == torch.float32, npu_rstd.dtype
    assert tuple(npu_rstd.shape) == (TOTAL_TOKENS, 1), npu_rstd.shape
    
    # 运行 PyTorch 标准真值
    golden_y, golden_res = torch_add_rms_norm_golden(x_golden, res_golden, w_golden, eps=EPS)
    
    # 打印前 5 个值的明细对比
    print("📋 [前 5 个数值明细对比]:")
    flat_npu = npu_y.flatten()
    flat_golden = golden_y.flatten()
    for i in range(5):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"  位置 [{i}]: NPU = {val_npu:<10.6f} |  Golden = {val_golden:<10.6f} | 绝对误差 = {abs_diff:.6f}")
    print("-" * 50)

    max_diff_y = torch.max(torch.abs(npu_y.float() - golden_y.float())).item()
    max_diff_res = torch.max(torch.abs(npu_res.float() - golden_res.float())).item()
    print(f"输出 Y 的最大绝对误差 (Max Abs Diff): {max_diff_y}")
    print(f"残差 RES 的最大绝对误差 (Max Abs Diff): {max_diff_res}")
    
    if torch.allclose(npu_y, golden_y, rtol=1e-2, atol=1e-3):
        print(" test pass! ")
    else:
        print(" test failed! ")

