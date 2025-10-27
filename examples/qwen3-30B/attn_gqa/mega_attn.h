#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <cstdint>

#include "megakernel.h"
#include "build_tile_graph.h"
#include "data_pack.h"

#include "./tiling/rope_tiling_data.h"
#include "./tiling/rope_tiling.h"
#include "./tiling/reshape_and_cache_tiling_data.h"
#include "./tiling/reshape_and_cache_tiling.h"
#include "fai_tiling.h"

#include "op/helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
#include "../../fai/common_type.hpp"
#include "../../fai/helper_func.hpp"
#include "common.h"
#include "model_args.h"
namespace Mega {

using std::cout;
using std::endl;
using std::string;

// using OpsInputAddr = std::vector<void*>;
// using OpsOutputAddr = std::vector<void*>;

template <typename T>
bool save_vector_bin(const std::vector<T>& v, const std::string& filename)
{
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cout << "Cannot open file for writing: " << filename << std::endl;
        return false;
    }

    // 获取数据指针和大小（以字节为单位）
    const char* ptr = reinterpret_cast<const char*>(v.data());
    std::streamsize size = static_cast<std::streamsize>(v.size() * sizeof(fp16_t));

    file.write(ptr, size);
    if (!file.good()) {
        std::cout << "Error writing to file: " << filename << std::endl;
        return false;
    }

    file.close();
    return true;
}

//uint32_t Ops_Runner_Matmul(OpGraphTileConverter &Converter, OpsInputAddr &OpInput, OpsOutputAddr &OpOutput, ModelArgs &OpArgs, int m, int n, int k)
//{
//    // int m = OpArgs.num_token;
//    // int n = (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim;
//    // int k = OpArgs.hidden_size;
//
//    int input_mat_size = m * k * sizeof(bfloat16);
//    int weight_size = k * n * sizeof(bfloat16);
//    int output_size = m * n * sizeof(bfloat16);
//    void *input_mat = OpInput[0];
//    void *weight_mat, *matmul_output;
//    // std::vector<bfloat16> input_mat_host(num_token * num_attn_head * attn_head_dim);
//    // fill_random<bfloat16>(input_mat_host, 0.1f, 0.1f);
//    std::vector<bfloat16> weight_mat_host(k * n);
//    fill_random<bfloat16>(weight_mat_host, 0.01f, 0.01f);
//
//    // CHECK_ACL(aclrtMalloc(&input_mat, input_mat_size, ACL_MEM_MALLOC_HUGE_FIRST));
//    // CHECK_ACL(aclrtMemcpy(input_mat, input_mat_size, input_mat_host.data(), input_mat_size, ACL_MEMCPY_HOST_TO_DEVICE));
//    CHECK_ACL(aclrtMalloc(&weight_mat, weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
//    CHECK_ACL(aclrtMemcpy(weight_mat, weight_size, weight_mat_host.data(), weight_size, ACL_MEMCPY_HOST_TO_DEVICE));
//
//    CHECK_ACL(aclrtMalloc(&matmul_output, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
//
//    struct MatmulArgs{
//        void* hidden_states_;
//        void* weight_;
//        void* output_;
//        uint64_t M_, N_, K_;
//        uint64_t projTM_, projTN_;
//
//        MatmulArgs(void* hidden_states, void* weight, void* output, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM, uint64_t projTN):hidden_states_(hidden_states), weight_(weight), output_(output), M_(M), N_(N), K_(K), projTM_(projTM), projTN_(projTN) {}
//    };
//    MatmulArgs *matmul_args = (MatmulArgs*)malloc(sizeof(MatmulArgs));
//    /*
//    目前：
//    input_mat ---- [24,4096]
//    weight_mat --- [4096,2048]
//    matmul_output --- [24,2048]
//    */
//    *matmul_args = MatmulArgs(input_mat, weight_mat, matmul_output, m, n, k, 1, 256);
//
//    // auto inputMatNode = std::make_shared<InputNode>(input_mat,
//    //                   std::vector<int>{int(num_token), int(num_attn_head * attn_head_dim)});
//
//    auto inputWeightNode = std::make_shared<InputNode>(weight_mat,
//                      std::vector<int>{int(k), int(n)});
//
//    auto MatmulNode = std::make_shared<OpNode>(std::vector<void*>{matmul_output},
//                      std::vector<void*>{input_mat, weight_mat},
//                      std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
//                      std::vector<TileInfo>{TileInfo{1, 256}},
//                      "tile_up_proj", "tile_up_proj_op.o",
//                      matmul_args, sizeof(*matmul_args), 0);
//
//    // Converter.addInputNode(inputMatNode);
//    Converter.addInputNode(inputWeightNode);
//    Converter.addOp(MatmulNode);
//
//    OpOutput.push_back(matmul_output);
//    return 0;
//}
}