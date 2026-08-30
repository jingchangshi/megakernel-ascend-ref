import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现（标量索引模式：index 为一个数，选 data 第一维一行整行替换）
# ==========================================
def torch_scatter_update_scalar_golden(data: torch.Tensor, index: int, update: torch.Tensor):
    result = data.clone()
    if index < 0:
        index += data.shape[0]
    result[index] = update
    return result


def test_mtp_int32_contract():
    """MTP feeds int32 argmax results into an int32 draft-token buffer."""
    data = torch.full((4, 2), -1, dtype=torch.int32, device="npu")
    updates = torch.tensor([[1234, 5678]], dtype=torch.int32, device="npu")

    actual = torch.ops.mk_ascendc.scatter_update_scalar(data, 2, updates)

    torch.npu.synchronize()
    expected = torch_scatter_update_scalar_golden(
        torch.full((4, 2), -1, dtype=torch.int32), 2, updates.cpu()
    )
    assert torch.equal(actual.cpu(), expected)

# ==========================================
# Module 封装
# ==========================================
class ScatterUpdateScalarTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, data: torch.Tensor, index: int, updates: torch.Tensor):
        return torch.ops.mk_ascendc.scatter_update_scalar(data, index, updates)

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpScalarTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = ScatterUpdateScalarTestModule()

    def forward(self, data: torch.Tensor, index: int, updates: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(data, index, updates)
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

    M, N = 526592, 128
    index = (123456789 * 7 + 555) % M  # 标量索引（一个数），选择第 index 行
    print(f"data: [{M}, {N}], index (标量): {index}, updates: [1, {N}]\n")

    torch.manual_seed(42)
    kernel = SingleOpScalarTestKernel(device_id=DEVICE_ID)

    data = torch.randn(M, N, dtype=torch.float32, device=f"npu:{DEVICE_ID}")
    updates = torch.randn(1, N, dtype=torch.float32, device=f"npu:{DEVICE_ID}")

    data_golden = data.clone()
    updates_golden = updates.clone()

    npu_y = kernel.forward(data, index, updates)
    torch.npu.synchronize()

    golden_y = torch_scatter_update_scalar_golden(data_golden.cpu(), index, updates_golden.cpu())

    print(f"📋 [标量索引 {index}] 验证更新结果:")
    diff = torch.max(torch.abs(npu_y[index, :].cpu().float() - golden_y[index, :].float())).item()
    print(f"  目标行 {index} 整行最大误差 = {diff:.6f}")
    # 其余行应保持不变
    mask = torch.ones(M, dtype=torch.bool)
    mask[index] = False
    rest_diff = torch.max(torch.abs(npu_y.cpu().float()[mask] - golden_y.float()[mask])).item()
    print(f"  其余行最大误差 = {rest_diff:.6f}")
    print("-" * 50)

    npu_y_cpu = npu_y.cpu().float()
    golden_y_f32 = golden_y.float()
    max_diff = torch.max(torch.abs(npu_y_cpu - golden_y_f32)).item()

    print(f"最大绝对误差: {max_diff:.6f}")

    if torch.allclose(npu_y_cpu, golden_y_f32, rtol=1e-5, atol=1e-5):
        print(" test pass! ")
    else:
        print(" test failed! ")
