import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
def torch_cumsum_golden(x: torch.Tensor):
    """
    cumsum 的 CPU 参考实现
    沿着最后一个维度做累加
    """
    return torch.cumsum(x, dim=-1)

# ==========================================
# Module 封装
# ==========================================
class CumsumTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        y = torch.ops.mk_ascendc.cumsum(x)
        return y

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = CumsumTestModule()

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
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    print("\n" + "=" * 60)
    print("测试1: 一维 cumsum (int64)")
    print("=" * 60)
    
    LENGTH = 1024
    print(f"配置: LENGTH={LENGTH}, dtype=torch.int64")
    print("-" * 50)
    
    kernel = SingleOpTestKernel(device_id=DEVICE_ID)
    
    # int64 一维输入
    x_input = torch.randint(0, 100, (LENGTH,), dtype=torch.int64, device=f"npu:{DEVICE_ID}")
    x_golden = x_input.clone()
    
    npu_y = kernel.forward(x_input)
    golden_y = torch_cumsum_golden(x_golden.cpu())
    
    print("📋 [前 5 个数值明细对比]:")
    for i in range(5):
        val_npu = npu_y[i].item()
        val_golden = golden_y[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"  位置 [{i}]: NPU = {val_npu:<10} |  Golden = {val_golden:<10} | 绝对误差 = {abs_diff}")
    print("-" * 50)
    
    npu_y_cpu = npu_y.cpu()
    golden_y_cpu = golden_y
    
    max_diff = torch.max(torch.abs(npu_y_cpu - golden_y_cpu)).item()
    mean_diff = torch.mean(torch.abs(npu_y_cpu - golden_y_cpu).float()).item()
    
    print(f"\n【整体统计】")
    print(f"  最大绝对误差: {max_diff}")
    print(f"  平均绝对误差: {mean_diff:.6f}")
    
    if torch.allclose(npu_y_cpu, golden_y_cpu, rtol=0, atol=0):
        print(" test pass! ")
    else:
        print(" test failed! ")