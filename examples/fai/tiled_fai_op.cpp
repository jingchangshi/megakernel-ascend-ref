#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "./fai_kernel.cpp"
// #include "fai_tiling.cpp"

#include "catlass/status.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "common_type.hpp"

using namespace Catlass;

using ArchTag = Arch::AtlasA2;
using ElementQ = bfloat16_t;
using LayoutQ = layout::RowMajor;
using ElementK = bfloat16_t;
using LayoutK = layout::ColumnMajor;
using ElementV = bfloat16_t;
using LayoutV = layout::RowMajor;
using ElementS = float;
using LayoutS = layout::RowMajor;
using ElementP = bfloat16_t;
using LayoutP = layout::RowMajor;
using ElementO = bfloat16_t;
using LayoutO = layout::RowMajor;
using ElementMask = bfloat16_t;
using LayoutMask = layout::RowMajor;
using ElementOTmp = float;
using LayoutOTmp = layout::RowMajor;
using ElementUpdate = float;
using LayoutUpdate = layout::RowMajor;
// L1TileShape::K must be embdding
using L1TileShape = GemmShape<128, 128, 128>;
using L0TileShape = L1TileShape;
// GEMM Block模块，实现Flash Attention Infer的Q * K^T
using DispatchPolicyQK = Gemm::MmadAtlasA2FAIQK<true, false>;
using QType = Gemm::GemmType<ElementQ, LayoutQ>;
using KType = Gemm::GemmType<ElementK, LayoutK>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShape, L0TileShape, QType, KType, SType>;

using DispatchPolicyQKTail = Gemm::MmadAtlasA2FAITailQK<true, false>;
using QType = Gemm::GemmType<ElementQ, LayoutQ>;
using KType = Gemm::GemmType<ElementK, LayoutK>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using BlockMmadQKTail = Gemm::Block::BlockMmad<DispatchPolicyQKTail, L1TileShape, L0TileShape, QType, KType, SType>;

// Epilogue Block模块，实现Flash Attention Infer中当前S基块的softmax
using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmax;
using PType = Gemm::GemmType<ElementP, LayoutP>;
using maskType = Gemm::GemmType<ElementMask, LayoutMask>;
using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, maskType>;

// GEMM Block模块，实现Flash Attention Infer的P * V
using DispatchPolicyPV = Gemm::MmadAtlasA2FAIPV<true, false>;
using VType = Gemm::GemmType<ElementV, LayoutV>;
using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShape, L0TileShape, PType, VType, OTmpType>;

using DispatchPolicyPVTail = Gemm::MmadAtlasA2FAITailPV<true, false>;
using VType = Gemm::GemmType<ElementV, LayoutV>;
using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
using BlockMmadPVTail =
    Gemm::Block::BlockMmad<DispatchPolicyPVTail, L1TileShape, L0TileShape, PType, VType, OTmpType>;

// Epilogue Block模块，实现Flash Attention Infer中当前O基块的更新
using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleO;
using OType = Gemm::GemmType<ElementO, LayoutO>;
using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType>;

// Kernel level
using FAInfer = FAInferKernel<
    BlockMmadQK, BlockMmadPV, BlockMmadQKTail, BlockMmadPVTail, EpilogueOnlineSoftmax, EpilogueRescaleO, true>;

extern "C" __attribute__((noinline)) __aicore__ void tiled_fai_impl(
        __gm__ uint8_t* args, uint16_t tileIdx, uint16_t tileCnt
){
    __gm__ uint64_t *args_ptr      = (__gm__ uint64_t*)args;
    __gm__ uint8_t *q              = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *k              = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *v              = (__gm__ uint8_t*)(args_ptr[2]);
    __gm__ uint8_t *o              = (__gm__ uint8_t*)(args_ptr[3]);
    __gm__ uint8_t *mask           = (__gm__ uint8_t*)(args_ptr[4]);
    __gm__ uint8_t *blockTables    = (__gm__ uint8_t*)(args_ptr[5]);
    __gm__ uint8_t *actualQseqlen  = (__gm__ uint8_t*)(args_ptr[6]);
    __gm__ uint8_t *actualKvseqlen = (__gm__ uint8_t*)(args_ptr[7]);
    __gm__ uint8_t *s              = (__gm__ uint8_t*)(args_ptr[8]);
    __gm__ uint8_t *p              = (__gm__ uint8_t*)(args_ptr[9]);
    __gm__ uint8_t *oTemp          = (__gm__ uint8_t*)(args_ptr[10]);
    __gm__ uint8_t *oUpdate        = (__gm__ uint8_t*)(args_ptr[11]);
    __gm__ uint8_t *tiling         = (__gm__ uint8_t*)(args_ptr[12]);
    unsigned int numHeadsInTile    = (unsigned int)(args_ptr[13]);
    unsigned int kvHeadsInTile     = (unsigned int)(args_ptr[14]);
    unsigned int embeddingSize     = (unsigned int)(args_ptr[15]);
    unsigned int numSeqlenInTile   = (unsigned int)(args_ptr[16]);
    unsigned int numHTilePerGroup  = (unsigned int)(args_ptr[17]);
    // unsigned int maxNumBlocksPerBatch = (unsigned int)(args_ptr[18]);

//     struct FATilingData {
//         uint32_t numHeads = 0;
//         uint32_t embeddingSize = 0;
//         uint32_t numBlocks = 0;
//         uint32_t blockSize = 0;
//         uint32_t maxKvSeqlen = 0;
//         uint32_t kvHeads = 0;
//         uint32_t batch = 0;
//         uint32_t maxNumBlocksPerBatch = 0;
// //        uint32_t firstBatchTaskNum = 0;
// //        uint32_t totalTaskNum = 0;
//         uint32_t maskType = 0;
//         uint64_t mm1OutSize = 0;
//         uint64_t smOnlineOutSize = 0;
//         uint64_t mm2OutSize = 0;
//         uint64_t UpdateSize = 0;
//         uint64_t workSpaceSize = 0;
//         float scaleValue = 0.0;
//         uint32_t numHeadsTotal = 0; 
//         uint32_t kvHeadsTotal = 0;
//         uint32_t numSeqlenTilesTotal = 0;
// //        uint32_t numHTilePerGroup = 0;
//     };

    __gm__ FATilingData* faTilingData = (__gm__ FATilingData*)(tiling);
    unsigned int totalQOHead = faTilingData->numHeadsTotal;
    unsigned int totalKVHead = faTilingData->kvHeadsTotal;
    unsigned int groupSize = totalQOHead / totalKVHead;
    int tilePerBatch = totalQOHead / faTilingData->numHeads;
    int batchId = tileIdx / tilePerBatch;
    int headTId  = tileIdx % tilePerBatch;
    unsigned int kvHeadIdx = headTId / numHTilePerGroup;
    unsigned int qoHeadIdx = kvHeadIdx * groupSize + (headTId % numHTilePerGroup) * numHeadsInTile;
    if((headTId % numHTilePerGroup) == (numHTilePerGroup - 1)) {
        faTilingData->numHeads = groupSize - (numHTilePerGroup - 1) * numHeadsInTile;
    }

//    if(faTilingData->maxKvSeqlen == 0){
//        unsigned int batch = faTilingData->batch;
//    int curMaxKvLen = -1;
//    AscendC::GlobalTensor<int32_t> gActualKvseqlen;
//    gActualKvseqlen.SetGlobalBuffer((__gm__ int32_t *)actualKvseqlen);
//        for(int i = 0; i < batch; i++){
//            int val = gActualKvseqlen.GetValue(i);
//            curMaxKvLen = curMaxKvLen > val ? curMaxKvLen : val;
//        }
//        faTilingData->maxKvSeqlen = curMaxKvLen; // curMaxKvLen;
//    }
//faTilingData->maxKvSeqlen = 54;

    __gm__ uint8_t *qTile = q + qoHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *oTile = o + qoHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *kTile = k + kvHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *vTile = v + kvHeadIdx * embeddingSize * sizeof(uint16_t);
    __gm__ uint8_t *sTile = s + (tileIdx % 20) * 131072 * sizeof(float) * 3;
    __gm__ uint8_t *pTile = p + (tileIdx % 20) * 131072 * sizeof(uint16_t) * 3;
    __gm__ uint8_t *oTempTile = oTemp + (tileIdx % 20) * 131072 * sizeof(float) * 3;
    __gm__ uint8_t *oUpdateTile = oUpdate + (tileIdx % 20) * 131072 * sizeof(float) * 3;

    FAInfer::Params params{qTile, kTile, vTile, mask, blockTables, actualQseqlen, actualKvseqlen,
                            oTile, sTile, pTile, oTempTile, oUpdateTile, (__gm__ uint8_t*)faTilingData, batchId};

    FAInfer flashAttnInfer;

    flashAttnInfer(params);
}

extern "C" __global__ __aicore__ void tiled_fai(){
    tiled_fai_impl(nullptr, 0, 0);
}