#pragma once

#include <variant>
#include "fp16_t.h"
#include "bfloat16.h"

using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

using HostTensorVariant = std::variant<
    std::vector<bfloat16>,
    std::vector<fp16_t>,
    std::vector<int32_t>
>;

using HostDatasType = std::vector<HostTensorVariant>;