import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_gather_v2_golden(weight: torch.Tensor, indices: torch.Tensor):
    """
    gather_v2 的 CPU 参考实现
    weight: [vocab_size, hidden_size]
    indices: [num_tokens]
    output: [num_tokens, hidden_size]
    """
    return weight[indices]

# ==========================================
# Module 封装
# ==========================================
class GatherV2TestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, weight: torch.Tensor, indices: torch.Tensor):
        y = torch.ops.mk_ascendc.gather_v2(weight, indices)
        return y

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = GatherV2TestModule()

    def forward(self, weight: torch.Tensor, indices: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(weight, indices)
        
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs

# ==========================================
# 精度校验
# ==========================================
if __name__ == "__main__":
    torch.npu.set_device(1)
    
    VOCAB_SIZE = 19360
    HIDDEN_SIZE = 6144
    NUM_TOKENS = 256
    
    kernel = SingleOpTestKernel()
    
    weight = torch.randn(VOCAB_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16, device="npu")
    indices = torch.randint(0, VOCAB_SIZE, (NUM_TOKENS,), dtype=torch.int64, device="npu")
    
    weight_golden = weight.clone()
    indices_golden = indices.clone()
    
    npu_y = kernel.forward(weight, indices)
    golden_y = torch_gather_v2_golden(weight_golden.cpu(), indices_golden.cpu())
    
    print("📋 [前 5 个数值明细对比]:")
    flat_npu = npu_y.flatten()
    flat_golden = golden_y.flatten()
    for i in range(5):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"  位置 [{i}]: NPU = {val_npu:<10.6f} | Golden = {val_golden:<10.6f} | 绝对误差 = {abs_diff:.6f}")
    print("-" * 50)
    
    npu_y_f32 = npu_y.cpu().float()
    golden_y_f32 = golden_y.float()
    
    max_diff = torch.max(torch.abs(npu_y_f32 - golden_y_f32)).item()
    mean_diff = torch.mean(torch.abs(npu_y_f32 - golden_y_f32)).item()
    
    print(f"\n【整体统计】")
    print(f"  最大绝对误差: {max_diff:.6f}")
    print(f"  平均绝对误差: {mean_diff:.6f}")
    
    if torch.allclose(npu_y_f32, golden_y_f32, rtol=1e-2, atol=1e-3):
        print(" test pass! ")
    else:
        print(" test failed! ")