/*
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
 
#ifndef NORM_AND_ROPE_TILING_H
#define NORM_AND_ROPE_TILING_H
#include <vector>
#include "norm_and_rope_tiling_data.h"
// namespace TileOps {
uint32_t RmsNormAndRopeAndReshapeAndCacheTiling(void *inData0, void *inData1, void *inData2, void *inData3, void *inData4,
                                            void *inData6, void *outData, 
                                            std::vector<int64_t> xShape, std::vector<int64_t> keyRopeShape, 
                                            std::vector<int64_t> cosShape, std::vector<int64_t> slotMappingShape, 
                                            const uint32_t tileCount, RmsNormAndRopeAndReshapeAndCacheTilingData &tilingData);
// } // namespace TileOps
#endif // NORM_AND_ROPE_TILING_H