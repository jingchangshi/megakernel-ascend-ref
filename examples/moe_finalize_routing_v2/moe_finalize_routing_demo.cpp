#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <memory>
#include "megakernel.h"
#include "build_tile_graph.h"
#include "data_pack.h"
#include "tiling/moe_finalize_routing_v2_tiling.h"
using std::cout;
using std::endl;
#include "prof_utils.h"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret);                \
        }                                                                                   \
    } while (0);

#define EXPERT_NUM 8
#define BATCH_SIZE 32
#define COL 2048
int main(int argc, char* argv[]) // ./a.out [path to kernel object file ] [path to libcb.so]
{
    if (argc != 3) {
        fprintf(stderr, "error, number of arguments is wrong!\n");
        fprintf(stderr, "用法: %s <path to kernel obj file> <path of cb so file>\n", argv[0]);
        
        return EXIT_FAILURE;
    }

    int ret = 0;
    std::string target_obj(argv[1]);  // kernel目标文件
    const char *fn = "moe_finalize_routing_v2";
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);

    // 初始化
    printf("start init %ld\n", (long)getpid());
    CHECK_ACL(aclInit(nullptr));
    printf("set device %d\n", deviceId);
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    printf("create stream \n");
    CHECK_ACL(aclrtCreateStream(&stm));
    // PersistentKernel流程测试
    uint64_t hidden_state_size = EXPERT_NUM * BATCH_SIZE * COL * sizeof(uint16_t);

    std::vector<fp16_t> host_hidden_state(EXPERT_NUM * BATCH_SIZE * COL);
    // fill matrix with random values
//    fill_random<fp16_t>(host_hidden_state, -5.0f, 5.0f);
//
//    std::vector<fp16_t> topk_weights{0.2070, 0.1445, 0.1416, 0.1123, 0.1069, 0.1055, 0.0977, 0.0850};

    fill_random<fp16_t>(host_hidden_state, 1.0f, 1.0f);

    std::vector<fp16_t> topk_weights{0.2197, 0.1826, 0.1279, 0.1123, 0.0962, 0.0962, 0.0874, 0.0771,
    0.2197, 0.1738, 0.1196, 0.1196, 0.1104, 0.0962, 0.0835, 0.0771,
    0.1689, 0.1592, 0.1426, 0.1406, 0.1279, 0.1040, 0.0835, 0.0737,
    0.1855, 0.1562, 0.1416, 0.1235, 0.1235, 0.1157, 0.0811, 0.0737,
    0.2041, 0.1660, 0.1494, 0.1338, 0.1108, 0.0903, 0.0850, 0.0613,
    0.2227, 0.1582, 0.1309, 0.1191, 0.1089, 0.0928, 0.0859, 0.0806,
    0.2500, 0.1514, 0.1235, 0.1128, 0.1060, 0.0947, 0.0850, 0.0762,
    0.2314, 0.1621, 0.1318, 0.1167, 0.1045, 0.0981, 0.0815, 0.0742,
    0.1592, 0.1572, 0.1543, 0.1260, 0.1201, 0.1094, 0.0952, 0.0786,
    0.2949, 0.1738, 0.1104, 0.0962, 0.0918, 0.0918, 0.0713, 0.0693,
    0.1963, 0.1650, 0.1367, 0.1172, 0.1118, 0.0957, 0.0928, 0.0854,
    0.2285, 0.1387, 0.1367, 0.1167, 0.1147, 0.1001, 0.0830, 0.0815,
    0.1885, 0.1592, 0.1357, 0.1235, 0.1235, 0.1089, 0.0811, 0.0796,
    0.1660, 0.1514, 0.1445, 0.1143, 0.1123, 0.1108, 0.1011, 0.0991,
    0.1895, 0.1553, 0.1387, 0.1367, 0.1099, 0.1064, 0.0815, 0.0815,
    0.2236, 0.1416, 0.1250, 0.1216, 0.1055, 0.1055, 0.0947, 0.0820,
    0.2275, 0.1494, 0.1357, 0.1216, 0.1182, 0.0933, 0.0796, 0.0752,
    0.3281, 0.1455, 0.0986, 0.0972, 0.0874, 0.0820, 0.0806, 0.0796,
    0.2119, 0.1484, 0.1416, 0.1172, 0.1069, 0.0957, 0.0928, 0.0859,
    0.2139, 0.1641, 0.1406, 0.1260, 0.1201, 0.1143, 0.0613, 0.0603,
    0.2988, 0.2041, 0.1143, 0.0962, 0.0835, 0.0752, 0.0654, 0.0623,
    0.2100, 0.1582, 0.1357, 0.1123, 0.1104, 0.0991, 0.0903, 0.0850,
    0.2012, 0.1641, 0.1260, 0.1235, 0.1143, 0.0933, 0.0933, 0.0850,
    0.1787, 0.1729, 0.1416, 0.1172, 0.1035, 0.1001, 0.0972, 0.0898,
    0.2119, 0.1475, 0.1436, 0.1245, 0.1133, 0.0923, 0.0840, 0.0830,
    0.2500, 0.1260, 0.1216, 0.1182, 0.1123, 0.0933, 0.0903, 0.0889,
    0.2158, 0.1660, 0.1191, 0.1191, 0.1138, 0.0928, 0.0889, 0.0845,
    0.2520, 0.1523, 0.1187, 0.1152, 0.1001, 0.0957, 0.0854, 0.0806,
    0.2891, 0.1367, 0.1187, 0.1016, 0.0981, 0.0952, 0.0830, 0.0776,
    0.1709, 0.1660, 0.1396, 0.1289, 0.1211, 0.1035, 0.0859, 0.0835,
    0.1602, 0.1484, 0.1387, 0.1367, 0.1367, 0.1152, 0.0986, 0.0654,
    0.1689, 0.1533, 0.1445, 0.1416, 0.1270, 0.1250, 0.0747, 0.0649};
    uint64_t topk_weights_size = EXPERT_NUM  * BATCH_SIZE * sizeof(uint16_t);

    std::vector<uint32_t> expanded_row_idx{134, 135, 205, 137, 138, 139, 140, 141,  93, 193, 144, 145, 146,  61,
                                           147,  57, 148,  22, 150, 151, 194, 152, 153, 107,  23, 155, 156,  24,
                                           25, 159, 227, 228,  85,  86, 136, 206,  89, 208, 209, 210, 211,  94,
                                           212, 213, 214, 166, 215, 125, 101, 149, 218, 219, 104, 105, 106, 154,
                                           17, 109, 225, 157, 252, 226, 114, 115, 203,  29, 169,  88, 207, 172,
                                           173, 174, 142,  81, 176,  96,  40, 124,  99,  62,  42, 164, 102, 183,
                                           83, 220, 221, 222, 223, 249, 110, 111, 197, 190, 191, 161,  28, 230,
                                           87,   2,  32,  90,   5,  92,  36, 143,  95,  70,  97,  26, 179,  27,
                                           216,  43, 182, 103, 163,  47, 247,  49, 187,  77, 189, 251, 112,  19,
                                           54, 192, 167, 204,   1, 170, 171,   4,  91,   6, 175, 122,   8, 177,
                                           178, 255,  41,  59, 243, 217, 244,  45, 126, 184,  48, 186, 108, 224,
                                           51, 196, 158, 113, 160,  55, 229, 117,  30,  31,   3,  33,  34,  35,
                                           7, 237,  69,  39,  10,  56,  11,  82, 180, 201,  44,  14,  46, 246,
                                           76, 128, 129, 130,  18, 131, 132,  53,  20,  21, 116, 168, 231, 232,
                                           233, 234, 235,  68, 236,  60,  38, 238, 239, 240,  71, 100,  72,  12,
                                           13,  74,  63,  75, 185, 248, 195, 188,  78, 165,  79, 133, 202, 254,
                                           0,  65, 118, 198,  66,  67, 119, 120, 121,  37, 123,   9, 199,  98,
                                           241, 242, 200, 181,  73, 245, 162,  15, 127,  16,  84,  50, 250,  52,
                                           64, 253,  58,  80};
    uint64_t expanded_row_idx_size = EXPERT_NUM  * BATCH_SIZE  * sizeof(uint32_t);

    std::vector<uint32_t> topk_ids{ 77,  73, 125,  20, 101, 126,  74,   2,
                                     77,  73,  20, 126, 125,  74, 101,  62,
                                    125,  77, 101,  73,   2,  20, 126,  74,
                                     77, 125,  73,   2, 101,  20, 126, 118,
                                     77,  73, 125,  20, 101,   2, 126,  62,
                                     77, 125, 101,  73,   2,  20, 126,  62,
                                     77, 125, 101,   2,  73,  20, 126,  74,
                                     77, 125, 101,  73,   2,  20,  62,  74,
                                     73, 125,  77,  20, 101,   2, 126,  74,
                                    109,  73,  71,  77,  74, 126,  44,  20,
                                     77, 125, 101,  73,   2,  62,  20,  74,
                                     77, 125,  73,  62, 101,  20, 126,   2,
                                     77, 125,  20,  73, 101,   2, 126, 118,
                                     44,  98,  74,  15, 127,  23, 126,  73,
                                     77, 125,  73, 101,  20,   2,  62, 126,
                                     23,  74,  44,  17,  42,  71,  73, 126,
                                     77,  73,  20, 125, 126, 101,  62, 118,
                                      3,  77,  87,  20, 125, 118,   2, 101,
                                     77, 125,  73, 101, 126,  20,   2,  62,
                                     77, 125, 101,  73,  20,   2,  62, 126,
                                    109,  73,  71,  86,  74,  20,  44,  85,
                                     77,  73, 125,  20, 101, 126,  62,   2,
                                     77,  73, 125, 126,  20,  62, 101,  74,
                                     73,  77, 125,  20, 101,  74, 126,   2,
                                      3,   2, 125, 101,  73,  74, 109,  71,
                                     77,  73, 126,  62, 125,  74, 101,  20,
                                     77, 125,  73, 101,  20,   2,  62, 126,
                                      3,  77,  73, 126, 109,  74,  87,  20,
                                      3, 126, 109,  73,  77,  74,  62,  44,
                                     77, 125, 101,   2,  73,  20,  74, 126,
                                    125,  73, 101,  20,  77,   2, 118,  28,
                                    125,  73,  77, 101,  20,   2, 126,  62};
    uint64_t topk_ids_size = EXPERT_NUM  * BATCH_SIZE * sizeof(uint32_t);

    uint64_t out_hidden_state_size = BATCH_SIZE  * COL * sizeof(uint16_t);
    std::vector<fp16_t> out_host_hidden_state(BATCH_SIZE  * COL);
    fill_random<fp16_t>(out_host_hidden_state, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    TileOps::MoeFinalizeRoutingV2TilingData tilingData;
    CHECK_ACL(aclrtMalloc(&(tilingData.expandedPermutedRows),  hidden_state_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingData.expandedPermutedRows, hidden_state_size, host_hidden_state.data(),
                          hidden_state_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&(tilingData.scales),  topk_weights_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingData.scales, topk_weights_size, topk_weights.data(),
                          topk_weights_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&(tilingData.expandedSrcToDstRow),  expanded_row_idx_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingData.expandedSrcToDstRow, expanded_row_idx_size, expanded_row_idx.data(),
                          expanded_row_idx_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&(tilingData.expertForSourceRow),  topk_ids_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingData.expertForSourceRow, topk_ids_size, topk_ids.data(),
                          topk_ids_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&(tilingData.out),  out_hidden_state_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingData.out, out_hidden_state_size, out_host_hidden_state.data(),
                          out_hidden_state_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));




//    const uint32_t dataType = TENSOR_DTYPE_FLOAT16;
//    uint32_t Tiling4MoeComputeExpertTokens(std::vector<uint32_t> inShape,
//                                           int32_t numOfExpert,
//                                           MoeComputeExpertTokensTilingData &tilingData,
//                                           uint32_t tileCount)

    TileOps::MoeFinalizeRoutingV2InputShapes inputs;
    inputs.expandedXShape = {EXPERT_NUM * BATCH_SIZE, COL};  // Input, MoeF的FN输出，2D tensor; 数据类型是 FLOAT16、BFLOAT16、FLOAT32
    inputs.expandedRowIdxShape = {EXPERT_NUM * BATCH_SIZE};  // Input, 1D tensor
    inputs.x1OptionalShape = {};  // Input, 2D tensor
    inputs.x2OptionalShape = {};  // Input, 2D tensor
    inputs.biasOptionalShape = {};  // Input, 2D tensor
    inputs.scalesOptionalShape = {BATCH_SIZE, EXPERT_NUM};  // Input, 2D tensor
    inputs.expertIdxOptionalShape = {BATCH_SIZE, EXPERT_NUM};  // Input, 2D tensor
    inputs.outShape = {BATCH_SIZE, COL}; // Output, out, 2D tensor
    inputs.workspaceSizeShape = {0};  // Output, 需要在Device侧申请的workspace大小
    inputs.dropPadModeOptional = 0;  //  Input, int64数据类型，表示是否支持丢弃模式，取值范围为0，默认值为0

    int64_t tileNums = 20;
    int64_t ubSize = 16*1024;
    TileOps::DataType dataType = TileOps::DataType::FLOAT16;
    TileOps::Tiling4MoeFinalizeRoutingV2(inputs, tilingData, tileNums, ubSize, dataType);
    CHECK_ACL(aclrtMalloc(&(tilingData.userWS), tilingData.workSpaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    OpHandle op[] = {
            {
                    .kernel_name = fn,
                    .obj_name = target_obj.c_str(),
                    .args = &tilingData,
                    .args_size = sizeof(tilingData),
                    .type = 1,
            }
    };

    auto expandedPermutedRows = std::make_shared<InputNode>(tilingData.expandedPermutedRows,
                                                  inputs.expandedXShape);

    auto scales = std::make_shared<InputNode>(tilingData.scales,
                                                         inputs.scalesOptionalShape);
    auto expandedSrcToDstRow = std::make_shared<InputNode>(tilingData.expandedSrcToDstRow,
                                           inputs.expandedRowIdxShape);
    auto expertForSourceRow = std::make_shared<InputNode>(tilingData.expertForSourceRow,
                                           inputs.expertIdxOptionalShape);


    auto moeFinalizeRoutingNode = std::make_shared<OpNode>(tilingData.out, /*OpType::NormRope,*/
                                                 std::vector<void*>{tilingData.expandedPermutedRows,
                                                                    tilingData.scales,
                                                                    tilingData.expandedSrcToDstRow,
                                                                    tilingData.expertForSourceRow
                                                                    },
                                                 std::vector<int>{BATCH_SIZE, COL},
                                                 TileInfo(tilingData.normalCoreHandleNum , tilingData.normalH)); // (2, 1632)
    OpGraphTileConverter moeConverter;

    moeConverter.addInputNode(expandedPermutedRows);
    moeConverter.addInputNode(scales);
    moeConverter.addInputNode(expandedSrcToDstRow);
    moeConverter.addInputNode(expertForSourceRow);
    moeConverter.addOp(moeFinalizeRoutingNode);

    moeConverter.process();

    auto tileGraph = moeConverter.getDependencyGraph();
    auto scoreboard = moeConverter.getScoreboard();
    auto opRanges = moeConverter.getOpRanges();

    auto readyTiles = moeConverter.buildReadyList();

    // std::vector<OpHandle> op = ffnConverter.generateOpHandles();

    // ffnConverter.printTileList(readyTiles);

    DepCbCtx ctx;
    ctx.opNum = moeConverter.getOpNum();
    ctx.opRangesSize = opRanges.size();
    ctx.opRanges = (DepCbCtx::OpRange_*)malloc(sizeof(DepCbCtx::OpRange_) * ctx.opRangesSize);
    // ctx不需要维度信息
    for(int i = 0; i < ctx.opRangesSize; i++){
        ctx.opRanges[i].baseIndex = opRanges[i].baseIndex;
        ctx.opRanges[i].totalTiles = opRanges[i].totalTiles;
    }
    ctx.scoreboard = scoreboard.data();
    ctx.scoreboardSize = scoreboard.size();
    ctx.row_ptr = tileGraph.row_ptr.data();
    ctx.row_ptrSize = tileGraph.row_ptr.size();
    ctx.col_indices = tileGraph.col_indices.data();
    ctx.col_indicesSize = tileGraph.col_indices.size();
    ctx.readyTiles = readyTiles.data();
    ctx.readyTilesSize = readyTiles.size();

    void* cbData = ctx.serialize();

    std::string libcb_path(argv[2]);
//    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), tilingData.usedCoreNum, 3, stm, libcb_path, &tilingData, sizeof(tilingData)));
    CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), tilingData.usedCoreNum, 1, stm, libcb_path,
                              cbData, ctx.getSerializedSize(), 0));
    std::cout<<"mega done"<<std::endl;
    CHECK_ACL(aclrtSynchronizeStream(stm));
    std::cout<<"mega sync done"<<std::endl;
    CHECK_ACL(aclrtMemcpy(out_host_hidden_state.data(), out_hidden_state_size, tilingData.out,
                          out_hidden_state_size, aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint64_t i = 0 ; i < COL; i++) {
        if (i % 100 == 0) {
            printf("out index %lu, data %f\n", i, static_cast<float >(out_host_hidden_state[i]));
        }
    }
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}

