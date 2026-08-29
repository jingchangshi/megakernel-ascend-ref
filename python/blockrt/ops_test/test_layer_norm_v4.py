import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_layer_norm_v4_golden(x: torch.Tensor, normalized_shape: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5):
    """
    LayerNorm 的 CPU 参考实现
    formula: y = (x - mean) / sqrt(var + eps) * gamma + beta
    """
    norm_shape = tuple(normalized_shape.cpu().numpy().tolist())
    mean = x.float().mean(-1, keepdim=True)
    var = x.float().var(-1, keepdim=True, unbiased=False)
    y = (x.float() - mean) * torch.rsqrt(var + eps) * gamma.float() + beta.float()
    return y.to(x.dtype), mean, var

# ==========================================
# Module 封装
# ==========================================
class LayerNormV4TestModule(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor, normalized_shape: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor):
        y, mean, rstd = torch.ops.mk_ascendc.layer_norm_v4(x, normalized_shape, gamma, beta, self.variance_epsilon)
        return y, mean, rstd

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, eps: float = 1e-5, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = LayerNormV4TestModule(eps)

    def forward(self, x: torch.Tensor, normalized_shape: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, normalized_shape, gamma, beta)
        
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
    
    TOTAL_TOKENS = 256
    HIDDEN_SIZE = 6144
    EPS = 1e-6
    
    print(f"配置: TOTAL_TOKENS={TOTAL_TOKENS}, HIDDEN_SIZE={HIDDEN_SIZE}, EPS={EPS}")
    print("-" * 50)
    
    kernel = SingleOpTestKernel(eps=EPS, device_id=DEVICE_ID)
    
    # 准备输入数据
    x_input = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    normalized_shape = torch.tensor([HIDDEN_SIZE], dtype=torch.int32, device=f"npu:{DEVICE_ID}")
    gamma = torch.randn(HIDDEN_SIZE, dtype=torch.float, device=f"npu:{DEVICE_ID}")
    beta = torch.randn(HIDDEN_SIZE, dtype=torch.float, device=f"npu:{DEVICE_ID}")
    
    x_golden = x_input.clone()
    gamma_golden = gamma.clone()
    beta_golden = beta.clone()
    
    npu_y, npu_mean, npu_rstd = kernel.forward(x_input, normalized_shape, gamma, beta)
    
    # 运行 PyTorch 标准真值
    golden_y, golden_mean, golden_var = torch_layer_norm_v4_golden(
        x_golden.cpu(), normalized_shape.cpu(), gamma_golden.cpu(), beta_golden.cpu(), eps=EPS
    )
    
    # 打印前 5 个值的明细对比 (只对比 y)
    print("\n📋 [前 5 个数值明细对比] (Y):")
    flat_npu = npu_y.flatten()
    flat_golden = golden_y.flatten()
    for i in range(5):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"  位置 [{i}]: NPU = {val_npu:<10.6f} |  Golden = {val_golden:<10.6f} | 绝对误差 = {abs_diff:.6f}")
    print("-" * 50)

    npu_y_cpu = npu_y.cpu().float()
    golden_y_f32 = golden_y.float()
    
    max_diff = torch.max(torch.abs(npu_y_cpu - golden_y_f32)).item()
    mean_diff = torch.mean(torch.abs(npu_y_cpu - golden_y_f32)).item()
    
    print(f"\n【整体统计】")
    print(f"  最大绝对误差 (Max Abs Diff): {max_diff:.6f}")
    print(f"  平均绝对误差 (Mean Abs Diff): {mean_diff:.6f}")
    
    
    if torch.allclose(npu_y_cpu, golden_y_f32, rtol=1e-2, atol=1e-3):
        print("\n test pass! ")
    else:
        print("\n test failed! ")