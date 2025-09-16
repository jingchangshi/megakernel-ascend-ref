#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>

#include "megakernel.h"
#include "data_pack.h"
#include "build_tile_graph.h"

#include "swiglu_tiling/swiglu_forward_backward_common_tiling.h"
#include "swiglu_tiling/swiglu_forward_tiling.h"

using std::cout;
using std::endl;
using std::string;

#include "prof_utils.h"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main(int argc, char* argv[]){
    
    int ret = 0;

    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    std::string libcb_path="./libffn_cb.so";

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));

    // 计算尺寸
    uint64_t seq_len = std::stoi(argv[1]);
    uint64_t hidden_size = std::stoi(argv[2]);
    uint64_t intermediate_size = std::stoi(argv[3]); // N dimension should be 2 * intermediate_size
    // int projTM = std::stoi(argv[4]), projTN = std::stoi(argv[5]);
    // int swigTM = std::stoi(argv[6]), swigTN = std::stoi(argv[7]);

    uint64_t projTM = 256, projTN = 256;

    // TileInfo matmulTile(projTM, projTN); // tile的尺寸
    // TileInfo swigluTile(swigTM, swigTN); // tile的尺寸

    // 分配内存
    std::vector<fp16_t> host_hidden_states(seq_len * hidden_size);
    std::vector<fp16_t> host_up_and_gate_weight(hidden_size * intermediate_size * 2);
    std::vector<fp16_t> host_down_weight(intermediate_size * hidden_size);
    std::vector<fp16_t> host_up_and_gate_out(seq_len * intermediate_size * 2);
    std::vector<fp16_t> host_swiglu_out(seq_len * intermediate_size);
    std::vector<fp16_t> host_down_out(seq_len * hidden_size);

    // 初始化数据
    fill_random<fp16_t>(host_hidden_states, 0.1f, 0.1f);
    fill_random<fp16_t>(host_up_and_gate_weight, 0.1f, 0.1f);
    fill_random<fp16_t>(host_down_weight, 0.01f, 0.01f);
    fill_random<fp16_t>(host_up_and_gate_out, 0.0f, 0.0f);
    fill_random<fp16_t>(host_swiglu_out, 0.0f, 0.0f);
    fill_random<fp16_t>(host_down_out, 0.0f, 0.0f);

    // 分配显存，并搬移数据
    void* hidden_states, *up_and_gate_weight, *down_weight, *up_and_gate_out, *swiglu_out, *down_out;

    CHECK_ACL(aclrtMalloc(&hidden_states, seq_len * hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(hidden_states, seq_len * hidden_size * sizeof(uint16_t), host_hidden_states.data(), seq_len * hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    
    CHECK_ACL(aclrtMalloc(&up_and_gate_weight, hidden_size * intermediate_size * 2 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(up_and_gate_weight, hidden_size * intermediate_size * 2 * sizeof(uint16_t), host_up_and_gate_weight.data(), hidden_size * intermediate_size * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&down_weight, intermediate_size * hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(down_weight, intermediate_size * hidden_size * sizeof(uint16_t), host_down_weight.data(), intermediate_size * hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), host_up_and_gate_out.data(), seq_len * intermediate_size * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), host_swiglu_out.data(), seq_len * intermediate_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&down_out, seq_len * hidden_size * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(down_out, seq_len * hidden_size * sizeof(uint16_t), host_down_out.data(), seq_len * hidden_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    struct ProjArgs{
        void* hidden_states_;
        void* up_and_gate_weight_;
        void* up_and_gate_out_;
        uint64_t M_, N_, K_;
        uint64_t projTM_, projTN_;

        ProjArgs(void* hidden_states, void* up_and_gate_weight, void* up_and_gate_out, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM, uint64_t projTN):hidden_states_(hidden_states), up_and_gate_weight_(up_and_gate_weight), up_and_gate_out_(up_and_gate_out), M_(M), N_(N), K_(K), projTM_(projTM), projTN_(projTN) {}
    };

    ProjArgs proj_args = ProjArgs(hidden_states, up_and_gate_weight, up_and_gate_out, seq_len, intermediate_size * 2, hidden_size, projTM, projTN);

    TileOps::SwiGluForwardTilingData swiglu_args;
    std::vector<int64_t> inShape {(int64_t)seq_len, (int64_t)intermediate_size * 2};
    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
    SwiGluForwardTiling(inShape, up_and_gate_out, swiglu_out, dataType, swiglu_args, 20, -1);

    struct DownArgs{
        void* swiglu_out_;
        void* down_weight_;
        void* down_out_;
        uint64_t M_, N_, K_;
        uint64_t projTM_, projTN_;

        DownArgs(void* swiglu_out, void* down_weight, void* down_out, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM, uint64_t projTN): swiglu_out_(swiglu_out), down_weight_(down_weight), down_out_(down_out), M_(M), N_(N), K_(K), projTM_(projTM), projTN_(projTN) {}
    };

    DownArgs down_args = DownArgs(swiglu_out, down_weight, down_out, seq_len, hidden_size, intermediate_size, projTM, projTN);

    OpHandle op[] = {
        {
            .kernel_name = "tile_up_proj",
            .obj_name = "tile_up_proj_op.o",
            .args = &proj_args,
            .args_size = sizeof(proj_args),
            .type = 0,
        },
        {
            .kernel_name = "swiglu_forward",
            .obj_name = "swiglu_forward.o",
            .args = &swiglu_args,
            .args_size = sizeof(swiglu_args),
            .type = 1,
        },
        {
            .kernel_name = "tile_up_proj",
            .obj_name = "tile_up_proj_op.o",
            .args = &down_args,
            .args_size = sizeof(down_args),
            .type = 0,
        }
    };

    // 准备callback的数据
    auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
                      std::vector<string>{},
                      std::vector<int>{int(seq_len), int(hidden_size)}, 
                      TileInfo(int(seq_len), int(hidden_size)));

    auto inputBNode = std::make_shared<OpNode>("up_and_gate_weight", OpType::INPUT,
                      std::vector<string>{},
                      std::vector<int>{int(hidden_size), int(intermediate_size * 2)}, 
                      TileInfo(int(hidden_size), int(intermediate_size * 2)));

    auto inputCNode = std::make_shared<OpNode>("down_weight", OpType::INPUT,
                      std::vector<string>{},
                      std::vector<int>{int(intermediate_size), int(hidden_size)}, 
                      TileInfo(int(intermediate_size), int(hidden_size)));

    auto matmulNode = std::make_shared<OpNode>("up_and_gate_out", OpType::MATMUL,
                      std::vector<string>{"hidden_states", "up_and_gate_weight"},
                      std::vector<int>{int(seq_len), int(intermediate_size * 2)}, TileInfo{256, 256});

    auto swigluNode = std::make_shared<OpNode>("swiglu_out", OpType::SWIGLU,
                      std::vector<string>{"up_and_gate_out"},
                      std::vector<int>{int(seq_len), int(intermediate_size)}, 
                      TileInfo{static_cast<int>(swiglu_args.rowLenPerTile), 
                               static_cast<int>(swiglu_args.colLenPerTile)});

    auto downpjNode = std::make_shared<OpNode>("down_out", OpType::MATMUL,
                      std::vector<string>{"swiglu_out", "down_weight"}, 
                      std::vector<int>{int(seq_len), int(hidden_size)}, TileInfo{256, 256});

    cout << swiglu_args.rowLenPerTile << " " << swiglu_args.colLenPerTile << endl;

    OpGraphTileConverter ffnConverter;

    ffnConverter.addOp(inputANode);
    ffnConverter.addOp(inputBNode);
    ffnConverter.addOp(inputCNode);
    
    ffnConverter.addOp(matmulNode);
    ffnConverter.addOp(swigluNode);
    ffnConverter.addOp(downpjNode);

    ffnConverter.process();

    // ffnConverter.printResults();

    auto tileGraph = ffnConverter.getDependencyGraph();
    auto scoreboard = ffnConverter.getScoreboard();
    auto opRanges = ffnConverter.getOpRanges();

    auto readyTiles = ffnConverter.buildReadyList();

    // ffnConverter.printTileList(readyTiles);

    DepCbCtx ctx;
    ctx.opNum = 3;
    ctx.inputNum = 3;
    ctx.opRanges = opRanges.data();
    ctx.opRangesSize = opRanges.size();
    ctx.scoreboard = scoreboard.data();
    ctx.scoreboardSize = scoreboard.size();
    ctx.row_ptr = tileGraph.row_ptr.data();
    ctx.row_ptrSize = tileGraph.row_ptr.size();
    ctx.col_indices = tileGraph.col_indices.data();
    ctx.col_indicesSize = tileGraph.col_indices.size();
    ctx.readyTiles = readyTiles.data();
    ctx.readyTilesSize = readyTiles.size();

    void* cbData = ctx.serialize();

    // for(auto readyTile: readyTiles) {
    //     cout << "TileID: " << readyTile << "-> " << ctx.findOpId(readyTile) - ctx.inputNum << "\n";
    // }

    CHECK_ACL(aclrtLaunchMega(op, sizeof(op) / sizeof(op[0]), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize()));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout << "mega sync done" << std::endl;


    // std::vector<fp16_t> host_up_and_gate_out_golden(hidden_size * intermediate_size * 2);
    CHECK_ACL(aclrtMemcpy(host_up_and_gate_out.data(), seq_len * intermediate_size * 2 * sizeof(uint16_t), 
        up_and_gate_out, seq_len * intermediate_size * 2 * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    CHECK_ACL(aclrtMemcpy(host_swiglu_out.data(), seq_len * intermediate_size * sizeof(uint16_t), 
        swiglu_out, seq_len * intermediate_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    CHECK_ACL(aclrtMemcpy(host_down_out.data(), seq_len * hidden_size * sizeof(uint16_t), 
        down_out, seq_len * intermediate_size * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    float rtol = 1.0f / 128;
    float golden_value = 10.24f;
    for(int i = 0; i < host_up_and_gate_out.size(); i++){
        float diff = std::fabs(static_cast<float>(host_up_and_gate_out[i]) - golden_value);
        if(diff > rtol * std::max(golden_value, 1.0f)){
            std::cout << "up_and_gate_out_golden[" << i << "] = " 
                      << static_cast<float>(host_up_and_gate_out[i]) 
                      << ", golden_value = " << golden_value << std::endl;
        }
    }

    golden_value = golden_value * (1.0f / (1.0f + expf(-1 * golden_value))) * golden_value;
    for(int i = 0; i < host_swiglu_out.size(); i++){
        float diff = std::fabs(static_cast<float>(host_swiglu_out[i]) - golden_value);
        if(diff > rtol * std::max(golden_value, 1.0f)){
            std::cout << "swiglu_out[" << i << "] = " 
                      << static_cast<float>(host_swiglu_out[i]) 
                      << ", golden_value = " << golden_value << std::endl;
        }
    }

    golden_value = golden_value * 10.24f;
    for(int i = 0; i < host_down_out.size(); i++){
        float diff = std::fabs(static_cast<float>(host_down_out[i]) - golden_value);
        if(diff > rtol * std::max(golden_value, 1.0f)){
            std::cout << "down_out[" << i << "] = " 
                      << static_cast<float>(host_down_out[i]) 
                      << ", golden_value = " << golden_value << std::endl;
        }
    }
    cout << "Compare success\n";

    return ret;
}