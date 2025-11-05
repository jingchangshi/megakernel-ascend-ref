//
// Created by x00464572 on 2025/11/1.
//

#ifndef MEGAKERNEL_DATA_TYPE_H
#define MEGAKERNEL_DATA_TYPE_H

#ifndef __CCE_AICORE__
#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
#else
using fp16_t = half;
using bfloat16 = bfloat16_t;
#endif
#endif //MEGAKERNEL_DATA_TYPE_H
