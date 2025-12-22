set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
# moe_init_routing 算子
include(../../moe_init_routing/kernel/CMakeLists.txt)
build_moe_init_routing(moe_init_routing examples/qwen3-30B)

#moe_compute_expert_tokens 算子
include(../../moe_compute_expert_tokens/kernel/CMakeLists.txt)
build_moe_compute_expert_tokens(moe_compute_expert_tokens examples/qwen3-30B)

# grouped matmul
include(../../grouped_matmul/kernel/CMakeLists.txt)
build_group_matmul(tiled_grouped_matmul_op examples/qwen3-30B)

#swiglu op
include(../../swiglu_forward/kernel/CMakeLists.txt)
build_swiglu_forward(swiglu_forward examples/qwen3-30B)

#Moe_finalize_routing_v2 op
include(../../moe_finalize_routing_v2/kernel/CMakeLists.txt)
build_moe_finalize_routing_v2(moe_finalize_routing_demo examples/qwen3-30B)

# gate op
include(../../ffn/kernels/CMakeLists.txt)
build_matmul(tile_up_proj_op examples/qwen3-30B)

# gating_topk_softmax
include(../../moe_gating_topk_softmax/kernel/CMakeLists.txt)
build_moe_gating_topk_softmax(moe_gating_topk_softmax examples/qwen3-30B)

# add_rms_norm op
include(../../add_rms_norm/kernel/CMakeLists.txt)
build_add_rms_norm(add_rms_norm_op examples/qwen3-30B)


#norm_rope
include(../../attn_gqa/kernel/CMakeLists.txt)
build_norm_rope(norm_rope examples/qwen3-30B)

#reshape and cache
include(../../attn_gqa/kernel/CMakeLists.txt)
build_reshape_cache(reshape_cache examples/qwen3-30B)

#fai
# include(../../attn_gqa/kernel/CMakeLists.txt)
include(../../fai/kernel/CMakeLists.txt)
build_fai(tiled_fai_op examples/qwen3-30B)

# rms_norm op

include(../../rms_norm/kernel/CMakeLists.txt)
build_rms_norm(rms_norm_op examples/qwen3-30B)

include(../../allreduce_shmem/kernel/CMakeLists.txt)
build_all_reduce(allreduce examples/qwen3-30B)
# embedding
include(../../embedding/kernel/CMakeLists.txt)
build_embedding(gather_v2 examples/qwen3-30B)