/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"

namespace mk {

mk::GraphTensor operatorKernel(std::string kernelName, mk::GraphTensor tensorA, mk::GraphTensor tensorB) 
{
    if (kernelName == "matmul") {
        return mk::ops::matmul(tensorA, tensorB);
    } else if (kernelName == "matmul_qkv") {
        return mk::ops::matmul_qkv(tensorA, tensorB);
    } else if (kernelName == "matmul_gate") {
        return mk::ops::matmul_gate(tensorA, tensorB);
    } else if (kernelName == "matmul_lmhead") {
        return mk::ops::matmul_lmhead(tensorA, tensorB);
    } else {
        printf("%s not found.\n", kernelName);
        return mk::GraphTensor();
    }
}
}