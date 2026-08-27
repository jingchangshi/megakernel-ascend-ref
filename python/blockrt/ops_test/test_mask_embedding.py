import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现 (与 vLLM get_masked_input_and_mask 保持一致)
# ==========================================
# mask_embedding: 对每个 token-id(idx) 计算:
#   in_org(idx)   = (idx >= org_start) && (idx < org_end)
#   in_added(idx) = (idx >= added_start) && (idx < added_end)
#   in_vocab(idx) = in_org || in_added
#   y[idx]    = (idx - (in_org*org_start + in_added*added_offset_val)) * in_vocab
#   mask[idx] = in_vocab ? 0 : 1     (out-of-vocab = 1, = ~vocab_mask)
# added_offset_val = added_start - (org_end - org_start) - padding
def torch_mask_embedding_golden(
    x,
    org_start,
    org_end,
    padding,
    added_start,
    added_end,
):
    added_offset_val = added_start - (org_end - org_start) - padding
    idx = x.long()
    in_org = (idx >= org_start) & (idx < org_end)
    in_added = (idx >= added_start) & (idx < added_end)
    in_vocab = in_org | in_added

    shift = torch.where(in_org, torch.tensor(org_start, dtype=torch.int64),
                        torch.tensor(0, dtype=torch.int64))
    shift = torch.where(in_added, torch.tensor(added_offset_val, dtype=torch.int64),
                        shift)
    y = (idx - shift) * in_vocab.to(torch.int64)
    mask = (~in_vocab).to(torch.uint8)
    return y, mask


# ==========================================
# Module 封装
# ==========================================
class MaskEmbeddingTestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        org_start: int,
        org_end: int,
        padding: int,
        added_start: int,
        added_end: int,
    ):
        return torch.ops.mk_ascendc.mask_embedding(
            x, org_start, org_end, padding, added_start, added_end,
        )


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = MaskEmbeddingTestModule()

    def forward(self, x, org_start, org_end, padding, added_start, added_end):
        with DAGCapture() as cap:
            self.outs = self.model.forward(
                x, org_start, org_end, padding, added_start, added_end,
            )
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(
    M, numCol,
    org_start, org_end, padding,
    added_start, added_end,
    seed=42,
):
    # 输入: 每行填入有代表性的 token-id, 覆盖 org 域 / added 域 / 其它域
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    total = M * numCol
    idxs = torch.arange(total, dtype=torch.int64, device="npu")
    p = idxs % 10
    x = torch.where(
        # org 域取值 = org_start + i, 使第 1 组(org_start=0)落到 [0,1000),
        #    第 2 组(org_start=100)落到 [100,2000), 始终在 org 区间内
        p < 4, torch.tensor(org_start, dtype=torch.int64, device="npu") + idxs,
        torch.where(p < 7, torch.tensor(added_start, dtype=torch.int64, device="npu") + idxs,
                    torch.tensor(200000, dtype=torch.int64, device="npu") + idxs),
    ).reshape(M, numCol)

    npu_y, npu_mask = kernel.forward(
        x, org_start, org_end, padding, added_start, added_end,
    )
    golden_y, golden_mask = torch_mask_embedding_golden(
        x.cpu(), org_start, org_end, padding, added_start, added_end,
    )

    print(f"  [M={M}, numCol={numCol}] y shape={tuple(npu_y.shape)} "
          f"dtype={npu_y.dtype}, mask shape={tuple(npu_mask.shape)} dtype={npu_mask.dtype} "
          f"(mask: out-of-vocab=1)")

    npu_y_cpu = npu_y.cpu()
    npu_mask_cpu = npu_mask.cpu()

    ok = True
    # y: INT64 精确比较
    same_y = torch.equal(npu_y_cpu, golden_y)
    if not same_y:
        ok = False
        bad = (npu_y_cpu != golden_y).nonzero()
        n_show = min(5, bad.shape[0])
        print(f"    y 不一致 {bad.shape[0]} 处!")
        for r in range(n_show):
            row = bad[r]
            print(f"      {tuple(row.tolist())}: got={npu_y_cpu[tuple(row)].item()} "
                  f"exp={golden_y[tuple(row)].item()}")
    else:
        print("    y 完全一致 = True")

    # mask: UINT8 精确比较
    same_mask = torch.equal(npu_mask_cpu, golden_mask)
    if not same_mask:
        ok = False
        bad = (npu_mask_cpu != golden_mask).nonzero()
        n_show = min(5, bad.shape[0])
        print(f"    mask 不一致 {bad.shape[0]} 处!")
        for r in range(n_show):
            row = bad[r]
            print(f"      {tuple(row.tolist())}: got={npu_mask_cpu[tuple(row)].item()} "
                  f"exp={golden_mask[tuple(row)].item()}")
    else:
        print("    mask 完全一致 = True")

    print(f"  {'test pass!' if ok else 'test failed!'}")
    return ok


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    # 与 C++ 测试主程序一致: org=[0,1000), added=[80000,151936), padding=0
    # -> added_offset_val = 80000 - (1000 - 0) - 0 = 79000
    print("\n=== MaskEmbedding INT64 (2D M=16, numCol=8) ===")
    run_single_test(
        M=16, numCol=8,
        org_start=0, org_end=1000, padding=0,
        added_start=80000, added_end=151936,
    )

    # 稍大一点的 shape，仍满足 numCol*8B%32==0 对齐
    # print("\n=== MaskEmbedding INT64 (2D M=64, numCol=16) ===")
    # run_single_test(
    #     M=64, numCol=16,
    #     org_start=100, org_end=2000, padding=50,
    #     added_start=90000, added_end=120000,
    # )
