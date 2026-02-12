# 获取代码
``` shell
git clone https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel.git
```
# 获取第三库代码

```shell
git submodule update --init --recursive
```

# 编译benchmark
## 1. 在仓库顶层的CMakeLists.txt中打开对benchmark的编译开关
```cmake
add_subdirectory(src)
add_subdirectory(tools)
add_subdirectory(examples)
# add_subdirectory(benchmark) # 取消这里的注释，打开对benchmark的编译
```
## 2. 如果要测试mega算子，在仓库顶层的examples/<kernel_name>目录下，打开要测试的mega算子的编译开关，以完成算子.o文件和callback库的编译，benchmark测试mega算子的实现在这些文件中
### 测试full_loadA_gmm mega算子
需要特别注意的是，如果要编译full_loadA_gmm算子的话，需提前把下面的算子定义宏替换掉仓库顶层的examples/grouped_matmul/tiled_grouped_matmul_op.cpp中的算子定义：
```cpp
#define CAT2(a,b) a##b
#define CAT(a,b)  CAT2(a,b)

#define GMAT_NAME(L1M, L1N, L1K, UNIT_FLAG) \
tiled_grouped_matmul_l1m##L1M##_l1n##L1N##_l1k##L1K##_unitflag##UNIT_FLAG

#define GMAT_IMPL_NAME(L1M, L1N, L1K, UNIT_FLAG) \
CAT(GMAT_NAME(L1M, L1N, L1K, UNIT_FLAG), _impl)

#define GEN_FULL_LOAD_A_GROUPEDMATMUL( \
    L1M, L1N, L1K, L0K, \
    UNIT_FLAG) \
extern "C" __attribute__((noinline)) __aicore__ \
void GMAT_IMPL_NAME(L1M, L1N, L1K, UNIT_FLAG)( \
    __gm__ uint8_t* args, uint16_t tId /* problemId */, uint16_t tCnt /* problemCnt */) { \
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; \
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]); \
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]); \
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]); \
    unsigned int m = (unsigned int)(args_ptr[3]); \
    unsigned int n = (unsigned int)(args_ptr[4]); \
    unsigned int k = (unsigned int)(args_ptr[5]); \
    __gm__ uint8_t *groupList = (__gm__ uint8_t*)(args_ptr[6]); \
    unsigned int tileN = (unsigned int)(args_ptr[7]); \
    using DispatchPolicy = Gemm::MmadAtlasA2FullLoadA<UNIT_FLAG>; \
    using L1TileShape = GemmShape<L1M, L1N, L1K>; \
    using L0TileShape = GemmShape<L1M, L1N, L0K>; \
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>; \
    using BlockEpilogue = void; \
    using MatmulKernel = Gemm::Kernel::GroupedMatmulSliceM<BlockMmad, BlockEpilogue, BlockScheduler, int32_t>; \
    MatmulKernel gemm_op; \
    GemmCoord problemShape{m, n, k}; \
    LayoutA layoutA{m, k}; \
    LayoutB layoutB{k, n}; \
    LayoutC layoutC{m, n}; \
    MatmulKernel::Params params{problemShape, tCnt, tId, tileN, groupList, A, layoutA, B, layoutB, C, layoutC}; \
    gemm_op(params); \
} \
extern "C" __global__ __aicore__ \
void GMAT_NAME(L1M, L1N, L1K, UNIT_FLAG)() { \
    GMAT_IMPL_NAME(L1M, L1N, L1K, UNIT_FLAG)(nullptr,0,0); \
}

#include "./generated_full_load_a_grouped_matmul.inc"
```
然后运行benchmark/kernel/mega_kernel/full_loadA_grouped_matmul/utils/gen_full_load_a_grouped_matmul_inc.py生成generated_full_load_a_grouped_matmul.inc文件，其中包含所有设定的full_loadA_gmm算子实现的搜索空间，放置在examples/grouped_matmul中
### 测试preload_async_gmm mega算子
需要特别注意的是，如果要编译测试preload_async_gmm算子的话，需提前把下面的算子定义宏替换掉仓库顶层的examples/grouped_matmul/tiled_grouped_matmul_op.cpp中的算子定义：
```cpp
#define CAT2(a,b) a##b
#define CAT(a,b)  CAT2(a,b)

#define GMAT_NAME(L1M, L1N, L1K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES) \
tiled_grouped_matmul_l1m##L1M##_l1n##L1N##_l1k##L1K##_unitflag##UNIT_FLAG##_shufflek##SHUFFLEK##_preloadstages##PRELOAD_STAGES##_l1stages##L1_STAGES##_l0astages##L0A_STAGES##_l0bstages##L0B_STAGES##_l0cstages##L0C_STAGES

#define GMAT_IMPL_NAME(L1M, L1N, L1K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES) \
CAT(GMAT_NAME(L1M, L1N, L1K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES), _impl)

#define GEN_PRELOAD_ASYNC_GROUPEDMATMUL( \
    L1M, L1N, L1K, L0K, \
    UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, \
    L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES) \
extern "C" __attribute__((noinline)) __aicore__ \
void GMAT_IMPL_NAME(L1M, L1N, L1K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES)( \
    __gm__ uint8_t* args, uint16_t tId /* problemId */, uint16_t tCnt /* problemCnt */) { \
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args; \
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]); \
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]); \
    __gm__ uint8_t *C = (__gm__ uint8_t*)(args_ptr[2]); \
    unsigned int m = (unsigned int)(args_ptr[3]); \
    unsigned int n = (unsigned int)(args_ptr[4]); \
    unsigned int k = (unsigned int)(args_ptr[5]); \
    __gm__ uint8_t *groupList = (__gm__ uint8_t*)(args_ptr[6]); \
    unsigned int tileN = (unsigned int)(args_ptr[7]); \
    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsync< \
        PRELOAD_STAGES, \
        L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES, \
        UNIT_FLAG, SHUFFLEK>; \
    using L1TileShape = GemmShape<L1M, L1N, L1K>; \
    using L0TileShape = GemmShape<L1M, L1N, L0K>; \
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>; \
    using BlockEpilogue = void; \
    using MatmulKernel = Gemm::Kernel::GroupedMatmulSliceM<BlockMmad, BlockEpilogue, BlockScheduler, int32_t>; \
    MatmulKernel gemm_op; \
    GemmCoord problemShape{m, n, k}; \
    LayoutA layoutA{m, k}; \
    LayoutB layoutB{k, n}; \
    LayoutC layoutC{m, n}; \
    MatmulKernel::Params params{problemShape, tCnt, tId, tileN, groupList, A, layoutA, B, layoutB, C, layoutC}; \
    gemm_op(params); \
} \
extern "C" __global__ __aicore__ \
void GMAT_NAME(L1M, L1N, L1K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES)( \
    __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt) { \
    GMAT_IMPL_NAME(L1M, L1N, L1K, UNIT_FLAG, SHUFFLEK, PRELOAD_STAGES, L1_STAGES, L0A_STAGES, L0B_STAGES, L0C_STAGES)(args, tId, tCnt); \
}

#include "./generated_preload_async_grouped_matmul.inc"
```
然后运行benchmark/kernel/mega_kernel/preload_async_grouped_matmul/utils/gen_preload_async_grouped_matmul_inc.py生成generated_preload_async_grouped_matmul.inc文件，其中包含所有设定的preload_async_gmm算子实现的搜索空间，放置在examples/grouped_matmul中
## 3. 编译benchmark和要测试的算子实现
```shell
bash build.sh
```
# 运行benchmark
```shell
cd benchmark
mv kernel_<op_type>_<op_name>.json kernel.json # 其中op_type标识算子是mega算子还是常规算子，op_name标识算子名称
```
## 1. 测试mega算子
测试mega算子，需要在benchmark/scripts/run.sh中把下面这条指令打开：
```shell
...
# 执行megakernel性能测试
${EXE_DIR}/benchmark 0 ${PROJECT_DIR}/benchmark/kernel.json # 这条指令
...
```
## 2. 测试常规算子
测试常规算子，需要在benchmark/scripts/run.sh中把下面这写指令打开：
```shell
...
# 执行常规算子性能测试
OUTPUT_PATH=${PROJECT_DIR}/benchmark/perf_output/standard_kernel_data
mkdir -p ${OUTPUT_PATH}
APP="${EXE_DIR}/benchmark 1 ${PROJECT_DIR}/benchmark/kernel.json"
# 使用msprof op收集性能
msprof op --kernel-name="standard" --launch-count=5000 --output="${OUTPUT_PATH}" "${APP}"
python3 ${PROJECT_DIR}/benchmark/utils/process_data_for_msprof_op.py \
                                            --root ${PROJECT_DIR}/benchmark/perf_output/standard_kernel_data/  \
                                            --runlist ${PROJECT_DIR}/benchmark/perf_output/result.csv \
                                            --json ${PROJECT_DIR}/benchmark/kernel.json
```
# 查看性能数据
指令执行完成后，性能数据存放在perf_output目录中，其中的文件说明：
- data：存放mega kernel性能数据
- standard_kernel_data：存放常规算子性能数据
- result.csv：mega kernel或常规算子的性能结果