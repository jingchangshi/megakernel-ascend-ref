#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <ctime>
#include <map>

#include "data_type.h"
#include "model_args.h"

/**
 * @brief 随机生成指定数量的权重数据，并以二进制形式写入文件。
 *
 * @tparam T 权重的数据类型 (例如: float, bf16)。
 * @param filename 要写入的文件名。
 * @param count 要生成的元素数量。
 * @return true 写入成功, false 写入失败。
 */
template <typename T>
bool generate_random_weights_to_binary(const std::string& filename, uint64_t count) {
    if (count == 0) {
        std::cerr << "Warning: Count is 0. Writing an empty file." << std::endl;
        std::ofstream outfile(filename, std::ios::out | std::ios::binary);
        if (outfile.is_open()) {
            outfile.write(reinterpret_cast<const char*>(&count), sizeof(count)); // 仍然写入 size 头部
            outfile.close();
            return true;
        }
        return false;
    }

    // 1. 设置随机数生成器
    // 使用 std::mt19937 作为随机数引擎
    // 使用当前时间作为种子，确保每次运行生成不同的数据
    std::mt19937 rng(static_cast<unsigned int>(std::time(nullptr)));

    // 2. 确定数据类型和随机分布
    // 假设我们希望生成一个 [0.0, 1.0] 范围内的浮点数，或者如果 T 是整型，则生成一个较大的随机数。
    
    // 创建一个 vector 来存储生成的随机数据
    std::vector<T> weights(count);

    if constexpr (std::is_floating_point_v<T>) {
        // 对于 float 或 double 类型，使用均匀分布
        std::uniform_real_distribution<T> dist(-1.0, 1.0); // 生成 -1.0 到 1.0 之间的随机数
        std::generate(weights.begin(), weights.end(), [&]() { return dist(rng); });

    } else if constexpr (std::is_integral_v<T> && sizeof(T) <= 4) {
        // 对于 bf16 (通常是 uint16_t) 或其他小整型，使用均匀整型分布
        // 范围设置为 [0, 65535] 模拟 16-bit 数据
        std::uniform_int_distribution<T> dist(0, std::numeric_limits<T>::max());
        std::generate(weights.begin(), weights.end(), [&]() { return dist(rng); });

    } else {
        // 对于其他类型（如自定义的 bf16 结构体，如果它不是 POD，可能需要特定的生成逻辑）
        // 这里只是为了演示，我们假设它可以被 `char` 初始化为零
        // **注意:** 如果你的 bf16 是一个复杂的结构体，你可能需要修改这部分逻辑。
        std::cerr << "Warning: Using simple initialization for non-standard type T." << std::endl;
        std::fill(weights.begin(), weights.end(), T{});
    }

    // 3. 文件写入操作
    std::ofstream outfile(filename, std::ios::out | std::ios::binary);

    if (!outfile.is_open()) {
        std::cerr << "Error: Cannot open file for writing: " << filename << std::endl;
        return false;
    }

    // a. 写入元素数量
    outfile.write(reinterpret_cast<const char*>(&count), sizeof(count));

    // b. 写入实际的权重数据
    outfile.write(reinterpret_cast<const char*>(weights.data()), count * sizeof(T));

    outfile.close();

    if (outfile.fail()) {
        std::cerr << "Error: Writing operation failed for file: " << filename << std::endl;
        return false;
    }

    std::cout << "Successfully generated and wrote " << count << " random elements (Type size: "
              << sizeof(T) << " bytes) to " << filename << std::endl;
    return true;
}

int main(){
    Mega::ModelArgs modelArgs = {
        .hidden_size = 2048,
        .num_expert = 128,
        .expert_weight_dim = 1536,
        .head_dim = 128,
        .num_head = 32,
        .kvHeads = 4,
        .intermediate_size = 1536,
        .layerCount = 48
    };

    for(int layerId = 0; layerId < modelArgs.layerCount; layerId++){
        std::string head = "model.layers." + std::to_string(layerId) + ".";

        std::string name = head + "input_layernorm.weight";
        generate_random_weights_to_binary<bfloat16>(name, modelArgs.hidden_size);

        name = head + "self_attn.qkv_proj.weight";
        uint32_t n = (modelArgs.num_head + modelArgs.kvHeads * 2) * modelArgs.head_dim;
        uint32_t k = modelArgs.hidden_size;
        generate_random_weights_to_binary<bfloat16>(name, k * n);

        name = head + "self_attn.o_proj.weight";
        n = modelArgs.hidden_size;
        k = modelArgs.num_head * modelArgs.head_dim;
        generate_random_weights_to_binary<bfloat16>(name, k * n);

        name = head + "mlp.gate.weight";
        n = modelArgs.num_expert;
        k = modelArgs.hidden_size;
        generate_random_weights_to_binary<bfloat16>(name, k * n);

        name = head + "self_attn.q_norm.weight";
        generate_random_weights_to_binary<bfloat16>(name, 4096);

        name = head + "self_attn.k_norm.weight";
        generate_random_weights_to_binary<bfloat16>(name, 512);

        name = head + "mlp.experts.w13_weight";
        uint64_t w13_weight_size = modelArgs.expert_weight_dim * modelArgs.hidden_size * modelArgs.num_expert;
        generate_random_weights_to_binary<bfloat16>(name, w13_weight_size);

        name = head + "mlp.experts.w2_weight";
        uint64_t w2_weight_size = modelArgs.hidden_size * modelArgs.expert_weight_dim / 2 * modelArgs.num_expert;
        generate_random_weights_to_binary<bfloat16>(name, w2_weight_size);
    }
}