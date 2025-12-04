//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_MODEL_ARGS_H
#define MEGAKERNEL_MODEL_ARGS_H

namespace Mega {
struct ModelArgs{
    int num_token;
    int active_rows;
    int topk;
    int hidden_size;
    int num_expert;
    int expert_weight_dim;
    int head_dim;
    int num_head;
    int kvHeads;
    int intermediate_size;
    int rotaryDim;
    std::string DataPath;
    int layerCount;
    int KVBlockSize;
    int KVNumBlocks;
    int KVSeqLen;
    int MaskType;
    int rankId;
    int ranks;
    std::map<std::string, std::string> OpPath;
    int kvSeqLens;
};
}
#endif //MEGAKERNEL_MODEL_ARGS_H
