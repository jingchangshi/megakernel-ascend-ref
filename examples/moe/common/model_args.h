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
    std::string DataPath;
};
}
#endif //MEGAKERNEL_MODEL_ARGS_H
