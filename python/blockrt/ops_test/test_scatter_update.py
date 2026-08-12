import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_scatter_update_golden(data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor):
    result = data.clone()
    if indices.dim() == 2 and indices.shape[1] == 1:
        idx_flat = indices.flatten()
    else:
        idx_flat = indices
    result[idx_flat] = updates
    return result

# ==========================================
# Module 封装
# ==========================================
class ScatterUpdateTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor):
        return torch.ops.mk_ascendc.scatter_update(data, indices, updates)

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = ScatterUpdateTestModule()

    def forward(self, data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(data, indices, updates)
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
    
    M, N, K = 526592, 128, 256
    print(f"data: [{M}, {N}], indices: [{K}, 1], updates: [{K}, {N}]\n")
    
    torch.manual_seed(42)
    kernel = SingleOpTestKernel(device_id=DEVICE_ID)
    
    data = torch.randn(M, N, dtype=torch.float32, device=f"npu:{DEVICE_ID}")
    indices = torch.tensor([[(i * 2777 + 12345) % M] for i in range(K)], 
                           dtype=torch.int32, device=f"npu:{DEVICE_ID}")
    updates = torch.randn(K, N, dtype=torch.float32, device=f"npu:{DEVICE_ID}")
    
    data_golden = data.clone()
    indices_golden = indices.clone()
    updates_golden = updates.clone()
    
    kernel.forward(data, indices, updates)
    npu_y = data
    torch.npu.synchronize()
    
    golden_y = torch_scatter_update_golden(data_golden.cpu(), indices_golden.cpu(), updates_golden.cpu())
    
    print("📋 [验证更新结果]:")
    indices_cpu = indices_golden.cpu().flatten()
    for i in range(min(5, K)):
        idx = indices_cpu[i].item()
        diff = torch.max(torch.abs(npu_y[idx, :5].cpu().float() - golden_y[idx, :5].float())).item()
        print(f"  索引 [{idx:>6}]: 前5个值最大误差 = {diff:.6f}")
    print("-" * 50)
    
    npu_y_cpu = npu_y.cpu().float()
    golden_y_f32 = golden_y.float()
    max_diff = torch.max(torch.abs(npu_y_cpu - golden_y_f32)).item()
    
    print(f"最大绝对误差: {max_diff:.6f}")
    
    if torch.allclose(npu_y_cpu, golden_y_f32, rtol=1e-5, atol=1e-5):
        print(" test pass! ")
    else:
        print(" test failed! ")