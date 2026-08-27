import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
# masked_fill: y[i][j] = mask[i] ? value : x[i][j]
# x: [M, inner] BF16；mask: [M, 1] BOOL(uint8) 沿最后一维广播；value: 标量 BF16
def torch_masked_fill_golden(x, mask, value):
    return torch.where(mask != 0, value, x)


# ==========================================
# Module 封装
# ==========================================
class MaskedFillTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, mask: torch.Tensor, value: torch.Tensor):
        return torch.ops.mk_ascendc.masked_fill(x, mask, value)


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = MaskedFillTestModule()

    def forward(self, x, mask, value):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, mask, value)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(dtype, M, inner, value_f, seed=42):
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    # x: 随机数据避免偶发全等
    if dtype == torch.bfloat16:
        x = torch.randn(M, inner, dtype=torch.bfloat16, device="npu")
    else:
        x = torch.randint(-100, 100, (M, inner), dtype=dtype, device="npu")

    # mask: [M, 1] bool，每 3 行置 1
    mask = torch.zeros(M, 1, dtype=torch.bool, device="npu")
    mask[::3, 0] = True
    value = torch.tensor([value_f], dtype=dtype, device="npu")

    npu_y = kernel.forward(x, mask, value)

    golden_y = torch_masked_fill_golden(x.cpu(), mask.cpu().to(torch.uint8), value.cpu())

    print(f"  [{dtype} M={M}, inner={inner} value={value_f}] y shape={tuple(npu_y.shape)} dtype={npu_y.dtype}")
    ok = True
    # 逐行抽样：mask[i]!=0 的行应全为 value，否则保持 x 行
    for i in range(min(6, M)):
        expected_row = value.item() if mask[i, 0].item() != 0 else x[i]
        got_row = npu_y[i]
        if mask[i, 0].item() != 0:
            same = torch.allclose(got_row.float(), torch.full_like(got_row, value_f).float(),
                                  rtol=0, atol=1e-3)
        else:
            same = torch.allclose(got_row.float(), expected_row.float(), rtol=0, atol=0)
        ok = ok and bool(same)
        print(f"    行[{i}] mask={int(mask[i,0].item())} "
              f"{'全value' if mask[i,0].item()!=0 else '保持x'} 一致={bool(same)}")

    # 全量精确比对 (BF16 under 1e-3 tolerance for value fill rows)
    full_ok = torch.allclose(npu_y.float(), golden_y.float(), rtol=1e-3, atol=1e-3)
    ok = ok and bool(full_ok)
    if not full_ok:
        diff = (npu_y.float() - golden_y.float()).abs()
        n_bad = (diff > 1e-3).sum().item()
        print(f"  全量不一致个数: {n_bad} / {M * inner}")
    print(f"  {'test pass!' if ok else 'test failed!'}")
    return ok


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    M = 256
    inner = 6144
    value_f = 3.5

    print("\n=== MaskedFill BF16 ===")
    run_single_test(torch.bfloat16, M, inner, value_f)
