import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# ==========================================
# Golden 实现
# ==========================================
# argmax_v2: 对 logits 最后一维 (vocab) 做 argmax，返回每个 batch 的 token id
# 输出契约为 int32 (与 C++ schema DType::I32 / kernel int32_t* 写一致)。
def torch_argmax_v2_golden(logits):
    return logits.argmax(dim=-1).to(torch.int32)


# ==========================================
# Module 封装
# ==========================================
class ArgmaxV2TestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor):
        return torch.ops.mk_ascendc.argmax_v2(logits)


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, device_id=1):
        self.outs = None
        self.device_id = device_id
        self.model = ArgmaxV2TestModule()

    def forward(self, logits: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(logits)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
def run_single_test(dtype, batch, vocab, seed=42):
    torch.manual_seed(seed)
    kernel = SingleOpTestKernel()

    logits = torch.randn(batch, vocab, dtype=dtype, device="npu")
    golden_y = torch_argmax_v2_golden(logits.cpu())

    npu_y = kernel.forward(logits)
    print(f"  [{dtype} batch={batch}, vocab={vocab}] y shape={tuple(npu_y.shape)} dtype={npu_y.dtype}")

    npu_y_cpu = npu_y.cpu()
    ok = (npu_y_cpu.shape == golden_y.shape) and (npu_y_cpu.dtype == golden_y.dtype) and \
         torch.equal(npu_y_cpu, golden_y)

    n_show = min(5, batch)
    for i in range(n_show):
        print(f"    batch[{i}] npu_argmax={npu_y_cpu[i].item():>6}  golden_argmax={golden_y[i].item():>6}")
    print(f"  匹配数: {(npu_y_cpu == golden_y).sum().item()} / {batch}")
    print(f"  {'test pass!' if ok else 'test failed!'}")
    return ok


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")

    # print("\n=== ArgMaxV2 FP32 ===")
    # run_single_test(torch.float32, batch=128, vocab=154880)

    print("\n=== ArgMaxV2 BF16 ===")
    run_single_test(torch.bfloat16, batch=128, vocab=154880)
