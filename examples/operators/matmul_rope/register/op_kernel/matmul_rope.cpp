#include "matmul_rope.h"
#include "../op_host/matmul_rope_tiling.h"
#include "mk_sync.h"

using namespace matmulRope;

extern "C" __attribute__((noinline)) __aicore__ void matmul_rope_impl(
    __gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tId, uint16_t tCnt, MkSyncCtx syncCtx) {
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t *X = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *W = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *Sin = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t *Cos = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t *Out = (__gm__ uint8_t*)(ios_ptr[4]);
    __gm__ uint8_t *WorkSpace = (__gm__ uint8_t*)(ios_ptr[5]);

    __gm__ MatmulRopeTilingData* tilingData = (__gm__ MatmulRopeTilingData*)args;
    unsigned int bs = tilingData->bs;                    // 1
    unsigned int numHead = tilingData->numHead;          // 8
    unsigned int matmulN = tilingData->matmulN;          // 512
    unsigned int matmulK = tilingData->matmulK;          // 192
    unsigned int ropeK = tilingData->ropeK;              // 64
    unsigned int tBs = tilingData->tBs;                  // 1
    unsigned int tNumHead = tilingData->tNumHead;        // 1
    unsigned int tMatmulN = tilingData->tMatmulN;        // 512

    // Wait upstream before any early return so dependency completion always fires.
    MK_SYNC_WAIT(syncCtx);

    if (matmulN != tMatmulN || tBs == 0 || tNumHead == 0) {
        return;
    }

    unsigned int numN = (numHead + tNumHead - 1) / tNumHead;
    unsigned int startT = tId / numN * tBs;
    unsigned int startN = tId % numN * tNumHead;
    if (startT >= bs || startN >= numHead) {
        return;
    }
    unsigned int tileBs = startT + tBs < bs ? tBs : bs - startT;
    unsigned int tileM = startN + tNumHead < numHead ? tNumHead : numHead - startN;
    if (tileBs == 0 || tileM == 0) {
        return;
    }

    // Single-op 6-port MIX dispatch: AIC runs MatmulQ, AIV0 (GetSubBlockIdx()==0)
    // runs CastX into WorkSpace, and AIV1 runs RopeScatter over the tile.
    bool isMatmulHalf = false;
    if ASCEND_IS_AIC {
        isMatmulHalf = true;
    } else {
        isMatmulHalf = (static_cast<uint32_t>(GetSubBlockIdx()) == 0);
    }
    if (isMatmulHalf) {
        // matmul + CastX
        MMParams mmParam;
        mmParam.bs = tileBs;
        mmParam.m = tileM;
        mmParam.n = matmulN;
        mmParam.k = matmulK;
        mmParam.baseN = 128;
        mmParam.baseK = 128;
        mmParam.stepK = 1;
        if ((mmParam.k > mmParam.baseK) && (mmParam.k % mmParam.baseK != 0)) {
            mmParam.baseK = 64;
            mmParam.stepK = 3; // support D = 192
        }
        mmParam.kL1StepSize = mmParam.baseK * mmParam.stepK;
        mmParam.stepM = mmParam.m;
        mmParam.mInStride = matmulK + ropeK;
        mmParam.mOutStride = matmulN + ropeK;
        mmParam.tokenInStride = numHead * mmParam.mInStride;
        mmParam.tokenOutStride = numHead * mmParam.mOutStride;
        mmParam.tokenInStrideContinue = numHead * matmulK;
        // CastX lays the workSpace out as [bs tokens, m heads * matmulK] with no
        // inter-head/inter-token padding, so the matmul A-matrix (sourced from
        // workSpace, not from the original float X) must use m*matmulK as its
        // per-token row stride.  Using numHead*matmulK here reads token1 from
        // far past the tile's workSpace region whenever tNumHead < numHead.
        mmParam.wsTokenStride = mmParam.m * matmulK;
        __gm__ uint8_t *tileX = X + (static_cast<uint64_t>(startT) * mmParam.tokenInStride + static_cast<uint64_t>(startN) * mmParam.mInStride) * sizeof(float);
        __gm__ uint8_t *tileW = W + (static_cast<uint64_t>(startN) * matmulN * matmulK) * sizeof(bfloat16_t);
        const uint64_t wsOffsetElems =
            (static_cast<uint64_t>(startT) * numHead + static_cast<uint64_t>(startN) * tileBs) *
            static_cast<uint64_t>(matmulK);
        __gm__ uint8_t *tileWorkSpace = WorkSpace + wsOffsetElems * sizeof(bfloat16_t);
        __gm__ uint8_t *tileOut = Out + (static_cast<uint64_t>(startT) * mmParam.tokenOutStride + static_cast<uint64_t>(startN) * mmParam.mOutStride) * sizeof(bfloat16_t);
        TPipe pipe;
        Matmul matmul(&pipe);
        matmul.Init(tileOut, tileX, tileW, tileWorkSpace);
        matmul.Process(mmParam);
    } else {
        // Rope on AIV1
        RopeScatterParams ropeScatterParam;
        ropeScatterParam.bs = tileBs;
        ropeScatterParam.row = tileM;
        ropeScatterParam.col = ropeK;
        ropeScatterParam.rowStride = matmulK + ropeK;
        ropeScatterParam.rowOutStride = matmulN + ropeK;
        ropeScatterParam.tokenInStride = numHead * ropeScatterParam.rowStride;
        ropeScatterParam.tokenOutStride = numHead * ropeScatterParam.rowOutStride;

        __gm__ uint8_t *tileX = X + (startT * ropeScatterParam.tokenInStride + startN * ropeScatterParam.rowStride + matmulK) * sizeof(float);
        __gm__ uint8_t *tileSin = Sin + (startT * ropeK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileCos = Cos + (startT * ropeK) * sizeof(bfloat16_t);
        __gm__ uint8_t *tileOut = Out + (startT * ropeScatterParam.tokenOutStride + startN * (matmulN + ropeK) + matmulN) * sizeof(bfloat16_t);
        TPipe pipe;
        RopeScatter ropeScatter(&pipe);
        ropeScatter.Init(tileOut, tileX, tileSin, tileCos, ropeScatterParam.bs, ropeScatterParam.row, ropeScatterParam.col);
        ropeScatter.Process(ropeScatterParam);
    }
}

extern "C" __global__ __aicore__ void matmul_rope() {
    MkSyncCtx noSync{};
    matmul_rope_impl(nullptr, nullptr, 0, 0, noSync);
}
