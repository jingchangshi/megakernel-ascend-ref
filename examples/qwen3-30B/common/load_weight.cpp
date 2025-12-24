/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.Date: 2025-12-22 15:42:10
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.LastEditTime: 2025-12-22 15:48:54
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.FilePath: \megakernel\examples\qwen3-30B\common\load_weight.cpp
 */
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

/**
 * @brief 从二进制文件中读取权重数据。
 *
 * @tparam T 权重的数据类型 (例如: float, bf16)。
 * @param filename 要读取的文件名。
 * @param weights 用于存储读取数据的 vector (会清除原有内容)。
 * @return true 读取成功, false 读取失败。
 */
template <typename T>
bool read_weights_from_binary(const std::string& filename, std::vector<T>& weights) {
    std::ifstream infile(filename, std::ios::in | std::ios::binary);

    if (!infile.is_open()) {
        std::cerr << "Error: Cannot open file for reading: " << filename << std::endl;
        return false;
    }

    weights.clear();
    uint64_t count = 0;

    // 1. 读取元素数量
    if (!infile.read(reinterpret_cast<char*>(&count), sizeof(count))) {
        if (infile.eof()) {
            std::cerr << "Warning: File is empty or too short to read the element count: "
                      << filename << std::endl;
        } else {
            std::cerr << "Error: Failed to read element count from file: " << filename << std::endl;
        }
        infile.close();
        return false;
    }

    // 2. 准备读取数据
    weights.resize(count);

    // 3. 读取实际的权重数据
    if (!infile.read(reinterpret_cast<char*>(weights.data()), count * sizeof(T))) {
        std::cerr << "Error: Failed to read all data elements from file: " << filename << std::endl;
        infile.close();
        return false;
    }

    infile.close();

    std::cout << "Successfully read " << weights.size() << " elements (Type size: "
              << sizeof(T) << " bytes) from " << filename << std::endl;
    return true;
}

template <typename DataType>
std::map<std::string, DataType *> GenerateQwen30BWeight(Mega::ModelArgs &modelArgs, uint32_t tpSize)
{
    std::map<std::string, DataType *> weight;
    std::string prefix = "../../../examples/qwen3-30B/utils/";
    
    // generate embedding weight
    std::string name = "model.embed_tokens.weight";
    std::vector<DataType>input_embedding_host(modelArgs.vocab_size * modelArgs.hidden_size);
    read_weights_from_binary(prefix + name, input_embedding_host);
    
    DataType *input_embedding_device;
    uint64_t embeddingSize = modelArgs.vocab_size * modelArgs.hidden_size * sizeof(DataType);
    CHECK_ACL(aclrtMalloc((void **)&input_embedding_device, embeddingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy((void *)input_embedding_device, embeddingSize, input_embedding_host.data(), embeddingSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    weight[name] = input_embedding_device;
    for (uint32_t layer = 0; layer < modelArgs.layerCount; layer++) {
        std::string head = "model.layers." + std::to_string(layer) + ".";
        std::string name = head + "input_layernorm.weight";

        // void *InputX2_device;

        std::vector<DataType> input_layernorm_host(modelArgs.hidden_size);
        // fill_random<DataType>(input_layernorm_host, 1.0f, 1.0f);
        read_weights_from_binary(prefix + name, input_layernorm_host);
        for(int i = 0; i < 10; i++){
            std::cout << "input_layernorm value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)input_layernorm_host[i] << "\n";
        }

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
        // fill_random<DataType>(qkv_proj_weight_mat_host, 0.01f, 0.01f);
        read_weights_from_binary(prefix + name, qkv_proj_weight_mat_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "self_attn.qkv_proj value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)qkv_proj_weight_mat_host[i] << "\n";
        // }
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
        // fill_random<DataType>(o_proj_weight_mat_host, 0.01f, 0.01f);
        read_weights_from_binary(prefix + name, o_proj_weight_mat_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "self_attn.o_proj value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)o_proj_weight_mat_host[i] << "\n";
        // }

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
        // fill_random<DataType>(gate_weight_mat_host, 0.01f, 0.01f);
        read_weights_from_binary(prefix + name, gate_weight_mat_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "mlp.gate value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)gate_weight_mat_host[i] << "\n";
        // }

        CHECK_ACL(aclrtMalloc((void **)&gate_weight_mat, gate_weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)gate_weight_mat, gate_weight_size, gate_weight_mat_host.data(), gate_weight_size,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = gate_weight_mat;


        name = head + "self_attn.q_norm.weight";
        InputGammaSize = 4096 * sizeof(DataType);
        std::vector<DataType> q_norm_host(4096);
        // fill_random<DataType>(q_norm_host, -5.0f, 5.0f);
        read_weights_from_binary(prefix + name, q_norm_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "self_attn.q_norm value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)q_norm_host[i] << "\n";
        // }

        DataType *q_norm_device;
        CHECK_ACL(aclrtMalloc((void **)&q_norm_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy((void *)q_norm_device, InputGammaSize, q_norm_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = q_norm_device;

        name = head + "self_attn.k_norm.weight";
        InputGammaSize = 512 * sizeof(DataType);
        std::vector<DataType> k_norm_host(512);
        // fill_random<DataType>(k_norm_host, -5.0f, 5.0f);
        read_weights_from_binary(prefix + name, k_norm_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "self_attn.k_norm value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)k_norm_host[i] << "\n";
        // }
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
        // fill_random<DataType>(w13_weight_host, 0.01f, 0.01f);
        read_weights_from_binary(prefix + name, w13_weight_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "mlp.experts.w13 value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)w13_weight_host[i] << "\n";
        // }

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
        // fill_random<DataType>(w2_weight_host, 0.01f, 0.01f);
        read_weights_from_binary(prefix + name, w2_weight_host);
        // for(int i = 0; i < 10; i++){
        //     std::cout << "mlp.experts.w2 value!!!!!!!!!!!!!!!!!!!!!!!!!!!" << (float)w2_weight_host[i] << "\n";
        // }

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