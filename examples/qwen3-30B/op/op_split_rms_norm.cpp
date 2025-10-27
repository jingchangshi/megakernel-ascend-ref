//
// Created by x00464572 on 2025/10/27.
//
#include "op_split_rms_norm.h"
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <cstdint>

#include "megakernel.h"
#include "data_pack.h"
#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
#include "../rms_norm/tiling/tiling_data.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
namespace Mega {
    Result OpRunnerSplitRmsNorm::Build(OpGraphTileConverter& Converter)
    {
        uint32_t num_token = OpArgs.num_token;
        uint32_t hidden_size = stride_;

        AsdOps::TilingTensor xShape,gammaShape,yShape,rstdShape;

        //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
        xShape = AsdOps::TilingTensor(2, {num_token, strideQKV});
        gammaShape = AsdOps::TilingTensor(1, {hidden_size});
        yShape = AsdOps::TilingTensor(2, {num_token, stride_});
        rstdShape = AsdOps::TilingTensor(1, {num_token});

        const float epsilon=1e-6;

        uint64_t InputXSize=xShape.GetNumel()*sizeof(bfloat16);
        uint64_t InputYSize=yShape.GetNumel()*sizeof(bfloat16);
        uint64_t InputGammaSize=gammaShape.GetNumel()*sizeof(bfloat16);
        uint64_t RstdSize=rstdShape.GetNumel()*sizeof(float);
        // bfloat16 *InputX_host=(bfloat16*)malloc(InputXSize);
        // bfloat16 *InputGamma_host=(bfloat16*)malloc(InputGammaSize);
        // bfloat16 *OutputY_host=(bfloat16*)malloc(InputYSize);
        // std::vector<bfloat16> InputX_host(xShape.GetNumel());
        std::vector<bfloat16> InputGamma_host(gammaShape.GetNumel());

        // fill_random<bfloat16>(InputX_host, 1.0f, 1.0f);
        fill_random<bfloat16>(InputGamma_host, -5.0f, 5.0f);

        // for(int i=0; i<100; ++i)std::cout<<"idx#"<<i<<": "<<(float)InputX_host[i]<<std::endl;

        // for(int i=0; i<100; ++i)std::cout<<"idx#"<<i<<": "<<(float)InputGamma_host[i]<<std::endl;

        void *InputX_device = OpInput[0];
        void *InputGamma_device;
        void *OutputY_device;
        void *OutputRstd_device;

        // CHECK_ACL(aclrtMalloc((void **)&InputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void **)&InputGamma_device, InputGammaSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputYSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));

        // CHECK_ACL(aclrtMemcpy(InputX_device, InputXSize, InputX_host.data(), InputXSize, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(InputGamma_device, InputGammaSize, InputGamma_host.data(), InputGammaSize, ACL_MEMCPY_HOST_TO_DEVICE));

        auto rms_norm_args = (AsdOps::RmsNormForwardTilingData*)malloc(sizeof(AsdOps::RmsNormForwardTilingData));
        if(AsdOps::RmsNormTiling((void*)((bfloat16*)InputX_device + Offset), InputGamma_device, OutputY_device, OutputRstd_device,
                                 xShape, gammaShape, epsilon, rms_norm_args, 2, xShape.info[1]))puts("Tiling fault!");

        printf("%d\n%d\n%d\n%d\n%d\n%d\n%.4f\n%.4f\n%d\n",rms_norm_args->numRow,
               rms_norm_args->numCol,
               rms_norm_args->stride,
               rms_norm_args->blockFactor,
               rms_norm_args->rowFactor,
               rms_norm_args->ubFactor,
               rms_norm_args->epsilon,
               rms_norm_args->avgFactor,
               rms_norm_args->tilingkey);

        auto inputXNode = std::make_shared<InputNode>(InputX_device,
                                                      std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});

        //InputGamma
        auto inputGammaNode = std::make_shared<InputNode>(InputGamma_device,
                                                          std::vector<int>{int(gammaShape.info[0])});

        auto RmsNormNode = std::make_shared<OpNode>(
            std::vector<void*>{OutputY_device, OutputRstd_device},
            std::vector<void*>{InputX_device, InputGamma_device},
            std::vector<std::vector<int>>{{int(yShape.info[0]), int(yShape.info[1])},
                                          {int(rstdShape.info[0])}},
            std::vector<TileInfo>{TileInfo(std::vector<int>{int(rms_norm_args->blockFactor), int(yShape.info[1])}),
                                  TileInfo({int(rms_norm_args->blockFactor)})},
            "rms_norm_forward","rms_norm_op.o",
            rms_norm_args, sizeof(*rms_norm_args), 1);

        // Converter.addInputNode(inputXNode);
        Converter.addInputNode(inputGammaNode);

        Converter.addOp(RmsNormNode);

        OpOutput.push_back(OutputY_device);
        return 0;
    }
}