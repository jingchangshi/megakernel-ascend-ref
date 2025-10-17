import torch
import torch_npu
import numpy as np

router_logits = torch.randn((3500, 128),dtype=torch.float16)
router_logits.numpy().tofile("npu_input.bin")
router_logits_npu = router_logits.npu()
router_logits = torch.tensor(router_logits).npu()
print(router_logits)
topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k_softmax(
                x=router_logits, finished=None, k=8)
# topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
topk_weights.cpu().numpy().tofile("topk_weights.bin")
topk_ids.cpu().numpy().tofile("topk_ids.bin")
