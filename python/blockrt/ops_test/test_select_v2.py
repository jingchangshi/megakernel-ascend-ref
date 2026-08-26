import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
# select_v2: y[i][j] = cond[i] ? true_val[i][j] : false_val[i][j]
# cond: [M] BOOL (uint8)；true_val/false_val/y: [M, inner] T (INT32/BF16)
def torch_select_v2_golden(cond, true_val, false_val):
    # cond 广播到 [M, 1] 后按行选择
    return torch.where(cond.unsqueeze(1) != 0, true_val, false_val)


# ==========================================
# Module 封装
# ==========================================
class SelectV2TestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, cond: torch.Tensor, true_val: torch.Tensor, false_val: torch.Tensor):
        return torch.ops.mk_ascendc.select_v2(cond, true_val, false_val)


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = SelectV2TestModule()

    def forward(self, cond, true_val, false_val):
        with DAGCapture() as cap:
            self.outs = self.model.forward(cond, true_val, false_val)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(dtype, M, inner, seed=42):
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    # cond 奇偶行交替（[M] bool），true/false 用随机数据避免偶发全等
    cond = torch.randint(0, 2, (M,), dtype=torch.bool, device="npu")
    if dtype == torch.bfloat16:
        true_val = torch.randn(M, inner, dtype=torch.bfloat16, device="npu")
        false_val = torch.randn(M, inner, dtype=torch.bfloat16, device="npu")
    else:
        true_val = torch.randint(-100, 100, (M, inner), dtype=dtype, device="npu")
        false_val = torch.randint(-100, 100, (M, inner), dtype=dtype, device="npu")

    npu_y = kernel.forward(cond, true_val, false_val)

    golden_y = torch_select_v2_golden(cond.cpu(), true_val.cpu(), false_val.cpu())

    # 逐行抽样校：偶行取 true_val，奇行取 false_val
    print(f"  [{dtype} M={M}, inner={inner}] y shape={tuple(npu_y.shape)} dtype={npu_y.dtype}")
    print("  [抽样校]: 偶行应取 true_val / 奇行应取 false_val")
    ok = True
    for i in range(min(4, M)):
        expected_row = true_val[i] if cond[i].item() != 0 else false_val[i]
        got_row = npu_y[i]
        same = torch.allclose(got_row.float(), expected_row.float(), rtol=0, atol=0)
        ok = ok and same
        print(f"    行[{i}] cond={int(cond[i].item())} 取{'true_val' if cond[i].item()!=0 else 'false_val'} "
              f"一致={bool(same)}")

    if ok:
        print("  test pass!")
    else:
        print("  test failed!")


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    M = 256
    inner = 6144

    # print("\n=== SelectV2 INT32 ===")
    # run_single_test(torch.int32, M, inner)

    print("\n=== SelectV2 BF16 ===")
    run_single_test(torch.bfloat16, M, inner)
