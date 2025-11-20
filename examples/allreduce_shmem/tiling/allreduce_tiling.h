//
// Created by x00464572 on 2025/11/20.
//

#ifndef MEGAKERNEL_TILING_H
#define MEGAKERNEL_TILING_H

struct AllGatherTilingData {
    void *inData;
    void *outData;
    void *shmemPtr;
    uint32_t len; //
    uint32_t rank; //
    uint32_t rankSize; //
};
#endif //MEGAKERNEL_TILING_H
