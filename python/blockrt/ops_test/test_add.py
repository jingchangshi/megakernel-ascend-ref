import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_add_golden(x1: torch.Tensor, x2: torch.Tensor):
    return x1 + x2

# ==========================================
# Module 封装
# ==========================================
class AddTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        y = torch.ops.mk_ascendc.add(x1, x2)
        return y

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = AddTestModule()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x1, x2)
        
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
    
    print(f"配置: TOTAL_TOKENS={TOTAL_TOKENS}, HIDDEN_SIZE={HIDDEN_SIZE}")
    print("测试场景: x1 [256, 6144] + x2 [1, 6144] (广播)")
    print("-" * 50)
    
    kernel = SingleOpTestKernel(device_id=DEVICE_ID)
    
    # x1: [256, 6144]
    x1_input = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    # x2: [1, 6144] (2维，第0维是1)
    x2_input = torch.randn(1, HIDDEN_SIZE, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    
    print(f"x1 shape: {x1_input.shape}")
    print(f"x2 shape: {x2_input.shape}")
    print(f"期望输出 shape: [{TOTAL_TOKENS}, {HIDDEN_SIZE}]")
    print("-" * 50)
    
    x1_golden = x1_input.clone()
    x2_golden = x2_input.clone()
    
    npu_y = kernel.forward(x1_input, x2_input)
    torch.npu.synchronize()
    
    # 运行 PyTorch 标准真值 (CPU)
    golden_y = torch_add_golden(x1_golden.cpu(), x2_golden.cpu())
    
    # 打印前 5 个值的明细对比
    print("\n📋 [前 5 个数值明细对比]:")
    flat_npu = npu_y.flatten()
    flat_golden = golden_y.flatten()
    for i in range(5):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"  位置 [{i}]: NPU = {val_npu:<10.6f} |  Golden = {val_golden:<10.6f} | 绝对误差 = {abs_diff:.6f}")
    print("-" * 50)

    # 移到 CPU 比较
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