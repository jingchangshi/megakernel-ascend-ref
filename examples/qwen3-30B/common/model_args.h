/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.Date: 2025-12-22 15:42:10
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.LastEditTime: 2025-12-22 16:04:30
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.FilePath: \megakernel\examples\qwen3-30B\common\model_args.h
 */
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
    int vocab_size;
    int seq_len;
};
}
#endif //MEGAKERNEL_MODEL_ARGS_H
