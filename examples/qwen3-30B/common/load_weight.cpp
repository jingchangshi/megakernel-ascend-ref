//
// Created by x00464572 on 2025/11/1.
//
#include <vector>
#include <experiment/runtime/runtime/kernel.h>
#include <acl/acl.h>
#include "load_weight.h"
#include "model_args.h"
#include "data_type.h"
#include "prof_utils.h"
#include "helper_funcs.hpp"
template <typename DataType>
std::map<std::string, DataType *> GenerateQwen30BWeight(Mega::ModelArgs &modelArgs, uint32_t tpSize)
{
    std::map<std::string, DataType *> weight;

    for (uint32_t layer = 0; layer < modelArgs.layerCount; layer++) {
        std::string head = "model.layers." + std::to_string(layer) + ".";
        std::string name = head + "input_layernorm.weight";

        // void *InputX2_device;

        std::vector<DataType> input_layernorm_host(modelArgs.hidden_size);
        fill_random<DataType>(input_layernorm_host, 1.0f, 1.0f);

        DataType *input_layernorm_device;
        uint64_t InputGammaSize = modelArgs.hidden_size * sizeof(DataType);
        CHECK_ACL(aclrtMalloc((void **)&input_layernorm_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)input_layernorm_device, InputGammaSize, input_layernorm_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = input_layernorm_device;

        name = head + "post_attention_layernorm.weight";
        DataType *post_attention_layernorm;
        CHECK_ACL(aclrtMalloc((void **)&post_attention_layernorm, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)post_attention_layernorm, InputGammaSize, input_layernorm_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = post_attention_layernorm;

        name = head + "self_attn.qkv_proj.weight";
        DataType *qkv_proj_weight_mat;
        uint32_t n = (modelArgs.num_head + modelArgs.kvHeads * 2) * modelArgs.head_dim;
        uint32_t k = modelArgs.hidden_size;
        int qkv_proj_weight_size = k * n * sizeof(DataType);
        std::vector<DataType> qkv_proj_weight_mat_host(k * n);
        fill_random<DataType>(qkv_proj_weight_mat_host, 0.01f, 0.01f);
        CHECK_ACL(aclrtMalloc((void **)&qkv_proj_weight_mat, qkv_proj_weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)qkv_proj_weight_mat, qkv_proj_weight_size, qkv_proj_weight_mat_host.data(),
                              qkv_proj_weight_size, ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = qkv_proj_weight_mat;

        name = head + "self_attn.o_proj.weight";
        DataType *o_proj_weight_mat;
        n = modelArgs.hidden_size;
        k = modelArgs.num_head * modelArgs.head_dim;
        int o_proj_weight_size = k * n * sizeof(DataType);
        std::vector<DataType> o_proj_weight_mat_host(k * n);
        fill_random<DataType>(o_proj_weight_mat_host, 0.01f, 0.01f);

        CHECK_ACL(aclrtMalloc((void **)&o_proj_weight_mat, o_proj_weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)o_proj_weight_mat, o_proj_weight_size, o_proj_weight_mat_host.data(),
                              o_proj_weight_size, ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = o_proj_weight_mat;

        name = head + "mlp.gate.weight";
        DataType *gate_weight_mat;
        n = modelArgs.num_expert;
        k = modelArgs.hidden_size;
        int gate_weight_size = k * n * sizeof(DataType);
        std::vector<DataType> gate_weight_mat_host(k * n);
        fill_random<DataType>(gate_weight_mat_host, 0.01f, 0.01f);

        CHECK_ACL(aclrtMalloc((void **)&gate_weight_mat, gate_weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)gate_weight_mat, gate_weight_size, gate_weight_mat_host.data(), gate_weight_size,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = gate_weight_mat;


        name = head + "self_attn.q_norm.weight";
        InputGammaSize = 4096 * sizeof(DataType);
        std::vector<DataType> q_norm_host(4096);
        fill_random<DataType>(q_norm_host, -5.0f, 5.0f);

        DataType *q_norm_device;
        CHECK_ACL(aclrtMalloc((void **)&q_norm_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)q_norm_device, InputGammaSize, q_norm_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = q_norm_device;

        name = head + "self_attn.k_norm.weight";
        InputGammaSize = 512 * sizeof(DataType);
        std::vector<DataType> k_norm_host(512);
        fill_random<DataType>(k_norm_host, -5.0f, 5.0f);
        DataType *k_norm_device;
        CHECK_ACL(aclrtMalloc((void **)&k_norm_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)k_norm_device, InputGammaSize, k_norm_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = k_norm_device;

        uint64_t w13_weight_size = modelArgs.expert_weight_dim * modelArgs.hidden_size * modelArgs.num_expert / modelArgs.ranks;
        name = head + "mlp.experts.w13_weight";
        DataType *w13_weight_device;
        std::vector<DataType> w13_weight_host(w13_weight_size);
        // fill matrix with random values
        fill_random<DataType>(w13_weight_host, 0.01f, 0.01f);

        // malloc gm and perform memcpy

        CHECK_ACL(aclrtMalloc((void **)&w13_weight_device, w13_weight_size * sizeof(DataType),
                              ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)w13_weight_device, w13_weight_size * sizeof(DataType),
                              w13_weight_host.data(),
                              w13_weight_size * sizeof(DataType),
                              aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = w13_weight_device;

        name = head + "mlp.experts.w2_weight";
        DataType *w2_weight_device;
        uint64_t w2_weight_size = modelArgs.hidden_size * modelArgs.expert_weight_dim / 2 * modelArgs.num_expert/ modelArgs.ranks;
        std::vector<DataType> w2_weight_host(w2_weight_size);
        // fill matrix with random values
        fill_random<DataType>(w2_weight_host, 0.01f, 0.01f);

        // malloc gm and perform memcpy

        CHECK_ACL(aclrtMalloc((void **)&w2_weight_device, w2_weight_size * sizeof(DataType),
                              ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)w2_weight_device, w2_weight_size * sizeof(DataType),
                              w2_weight_host.data(),
                              w2_weight_size * sizeof(DataType),
                              aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = w2_weight_device;
    }
    return weight;
}

template std::map<std::string, bfloat16 *> GenerateQwen30BWeight(Mega::ModelArgs &modelArgs, uint32_t tpSize);