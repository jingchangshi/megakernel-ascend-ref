import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# RMSNorm (FP32 Golden)
# ==========================================
def torch_rms_norm_fp32(x, gamma, eps=1e-5):
    variance = x.pow(2).mean(-1, keepdim=True)
    x_norm = x * torch.rsqrt(variance + eps) * gamma.float()
    return x_norm

# ==========================================
# 反量化
# ==========================================
def dequantize_mxfp8(y, y_scale, block_size=32):
    y_flat = y.flatten()
    scale_flat = y_scale.flatten().float()
    result = torch.zeros_like(y_flat, dtype=torch.float32)
    
    for i, scale in enumerate(scale_flat):
        start = i * block_size
        end = min(start + block_size, y_flat.numel())
        result[start:end] = y_flat[start:end].float() * scale
    
    return result.reshape(y.shape)

# ==========================================
# Module 封装
# ==========================================
class RmsNormDynamicMxfp8TestModule(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x, gamma):
        return torch.ops.mk_ascendc.rms_norm_dynamic_mxfp8(x, gamma, self.eps)

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = RmsNormDynamicMxfp8TestModule()

    def forward(self, x, gamma):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, gamma)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs

# ==========================================
# 精度校验
# ==========================================
if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")
    
    row = 1
    col = 2048
    BLOCK_SIZE = 32
    eps = 1e-5
    ABS_TOL = 0.15   # 绝对容差
    REL_TOL = 0.15   # 相对容差
    
    print(f"row={row}, col={col}, BLOCK_SIZE={BLOCK_SIZE}")
    print(f"容差: abs_tol={ABS_TOL}, rel_tol={REL_TOL}")
    print("-" * 50)
    
    torch.manual_seed(42)
    kernel = SingleOpTestKernel(device_id=DEVICE_ID)
    
    x = torch.randn(row, col, dtype=torch.float32, device=f"npu:{DEVICE_ID}")
    gamma = torch.randn(col, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    
    x_golden = x.cpu().clone()
    gamma_golden = gamma.cpu().clone()
    
    npu_y, npu_y_scale = kernel.forward(x, gamma)
    torch.npu.synchronize()
    
    # Golden: FP32 RMSNorm
    golden_fp32 = torch_rms_norm_fp32(x_golden, gamma_golden, eps)
    
    # NPU 反量化
    npu_dequant = dequantize_mxfp8(npu_y.cpu(), npu_y_scale.cpu(), BLOCK_SIZE)
    
    # ===== 误差计算 (绝对误差 + 相对误差) =====
    abs_diff = torch.abs(npu_dequant.flatten() - golden_fp32.flatten())
    max_abs_diff = abs_diff.max().item()
    
    # 相对误差: |a-b| / max(|a|, |b|)
    golden_abs = torch.abs(golden_fp32.flatten())
    denominator = torch.max(golden_abs, torch.tensor(1e-8))
    rel_diff = abs_diff / denominator
    max_rel_diff = rel_diff.max().item()
    
    # 判断是否通过: 绝对误差或相对误差在容差内
    max_pos = abs_diff.argmax().item()
    
    print(f"\n最大绝对误差: {max_abs_diff:.6f} ")
    print(f"最大相对误差: {max_rel_diff:.6f} ")
    
    # ===== 检查相对误差是否在容差内 =====
    abs_pass = max_abs_diff <= ABS_TOL
    rel_pass = max_rel_diff <= REL_TOL
    passed = abs_pass or rel_pass  
    
    
    if passed:
        print(f"\n test pass! ")
    else:
        print(f"\n test failed! ")