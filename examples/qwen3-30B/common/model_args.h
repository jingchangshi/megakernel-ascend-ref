//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_MODEL_ARGS_H
#define MEGAKERNEL_MODEL_ARGS_H

namespace Mega {
struct ModelArgs{
    int num_token;
    int active_rows;
    int max_position_embeddings;
    int topk;
    int hidden_size;
    int num_expert;
    int expert_weight_dim;
    int head_dim;
    int num_head;
    int kvHeads;
    int intermediate_size;
    int rotaryDim;
    int layerCount;
    int KVBlockSize;
    int KVNumBlocks;
    int MaskType;
    int rankId;
    int ranks;
    std::map<std::string, std::string> OpPath;
};
}
#endif //MEGAKERNEL_MODEL_ARGS_H
