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
template<typename DataType>
std::map<std::string, DataType *> GenerateQwen30BWeight(Mega::ModelArgs &modelArgs)
{
    std::map<std::string, DataType *> weight;

    for (uint32_t layer = 0; layer < 48; layer++) {
        std::string head = "model.layers." + std::to_string(layer) + ".";
        std::string name =  head + "input_layernorm.weight";

        // void *InputX2_device;

        std::vector<bfloat16> InputGamma_host(modelArgs.hidden_size);
        fill_random<bfloat16>(InputGamma_host, 1.0f, 1.0f);

        bfloat16 *InputGamma_device;
        uint64_t InputGammaSize = modelArgs.hidden_size  * sizeof(bfloat16);
        CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = InputGamma_device;


        name =  head + "mlp.gate.weight";
        weight[name] = nullptr;

        bfloat16 *post_attention_layernorm;
        CHECK_ACL(aclrtMalloc((void **)&post_attention_layernorm, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host.data(), InputGammaSize,
                              ACL_MEMCPY_HOST_TO_DEVICE));
        weight[name] = InputGamma_device;

        name =  head + "post_attention_layernorm.weight";
        weight[name] = nullptr;
        name =  head + "self_attn.k_norm.weight";
        weight[name] = nullptr;
        name =  head + "self_attn.k_proj.weight";
        weight[name] = nullptr;
        name =  head + "self_attn.o_proj.weight";
        weight[name] = nullptr;
        name =  head + "self_attn.q_norm.weight";
        weight[name] = nullptr;
        name =  head + "self_attn.q_proj.weight";
        weight[name] = nullptr;
        name =  head + "self_attn.v_proj.weight";
        weight[name] = nullptr;

        for (uint32_t expertId = 0; expertId < 128; expertId++) {
            name = head + "mlp.experts." + std::to_string(expertId) + ".down_proj.weight";
            weight[name] = nullptr;
            name = head + "mlp.experts." + std::to_string(expertId) + ".gate_proj.weight";
            weight[name] = nullptr;
            name = head + "mlp.experts." + std::to_string(expertId) + ".up_proj.weight";
            weight[name] = nullptr;
        }

    }
    return weight;
}

template std::map<std::string, bfloat16 *> GenerateQwen30BWeight(Mega::ModelArgs &modelArgs);