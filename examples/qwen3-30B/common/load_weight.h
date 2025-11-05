//
// Created by x00464572 on 2025/11/1.
//

#ifndef MEGAKERNEL_LOAD_WEIGHT_H
#define MEGAKERNEL_LOAD_WEIGHT_H
#include <map>
#include <string>
#include "model_args.h"
template<typename DataType>
std::map<std::string, DataType *> GenerateQwen30BWeight(Mega::ModelArgs &modelArgs);
#endif //MEGAKERNEL_LOAD_WEIGHT_H
