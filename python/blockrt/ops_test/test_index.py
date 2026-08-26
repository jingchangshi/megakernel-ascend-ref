import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
# index: y[m][:]  = x[indices[m]][:]       (INT32 分支 kernel 另行 +1 写入 y)
#        yBefore[m][:] = x[indices[m]][:]  (加 1 前的原始结果, 仅 INT32 写入;
#                                            BF16 分支 kernel 不写 yBefore)
def torch_index_golden(x, indices):
    idx = indices.long()
    y = x[idx]
    y_before = y.clone()
    if x.dtype == torch.int32:
        y = y + 1
    return y, y_before


# ==========================================
# Module 封装
# ==========================================
class IndexTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, indices: torch.Tensor):
        return torch.ops.mk_ascendc.index(x, indices)


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = IndexTestModule()

    def forward(self, x, indices):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, indices)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(dtype, D, inner, M, seed=42):
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    if dtype == torch.bfloat16:
        x = torch.randn(D, inner, dtype=torch.bfloat16, device="npu")
    else:
        x = torch.randint(-100, 100, (D, inner), dtype=dtype, device="npu")

    # 确定性、可复现的索引（含边界与回绕）
    indices = torch.tensor(
        [0, D // 2, D - 1, M - 7, 1],
        dtype=torch.int64, device="npu",
    )[:M]

    npu_out = kernel.forward(x, indices)
    npu_y, npu_y_before = npu_out

    golden_y, golden_y_before = torch_index_golden(x.cpu(), indices.cpu())

    print(f"  [{dtype} D={D}, inner={inner}, M={M}] y shape={tuple(npu_y.shape)} dtype={npu_y.dtype}")

    # --- y（加 1 后, INT32）/ 纯拷贝（BF16) ---
    ok = True
    npu_y_before = npu_y_before.cpu()
    for m in range(M):
        idx = indices[m].item()
        exp_row = golden_y[m]
        got_row = npu_y[m].cpu()
        same_y = torch.allclose(got_row.float(), exp_row.float(), rtol=0, atol=0)
        if not same_y:
            ok = False
            print(f"    y 行[{m}] idx={idx} 不一致! got[0:3]={got_row[:3].tolist()} "
                  f"exp[0:3]={exp_row[:3].tolist()}")
        else:
            print(f"    y 行[{m}] idx={idx} 一致={True}")
        # --- yBefore（加 1 前；BF16 分支 kernel 不写, 跳过校验）---
        if dtype == torch.int32:
            same_b = torch.allclose(npu_y_before[m].float(), golden_y_before[m].float(),
                                    rtol=0, atol=0)
            if not same_b:
                ok = False
                print(f"    yBefore 行[{m}] idx={idx} 不一致! got[0:3]={npu_y_before[m][:3].tolist()} "
                      f"exp[0:3]={golden_y_before[m][:3].tolist()}")

    print(f"  {dtype}: {'test pass!' if ok else 'test failed!'}")


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    # print("\n=== Index INT32 (x=[D, inner], indices int64) ===")
    # run_single_test(torch.int32, D=256, inner=16, M=5)  

    print("\n=== Index BF16 (x=[D, inner], indices int64) ===")
    run_single_test(torch.bfloat16, D=256, inner=16, M=5)
