//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_OP_RUNNER_H
#define MEGAKERNEL_OP_RUNNER_H

#include <map>
#include "build_tile_graph.h"
#include "common.h"
#include "model_args.h"
#include <filesystem>
#include <acl/acl.h>
#include "helper_funcs.hpp"
#define MK_DUMP_LOG_PATH "MK_DUMP_LOG_PATH"

namespace Mega {
class OpRunner {
public:
    OpRunner() {}
    explicit OpRunner(std::string &name, ModelArgs &opArgs_) : name_(name), OpArgs(opArgs_){}
    explicit OpRunner(std::string &name) : name_(name){}
    virtual Result Build(OpGraphTileConverter &Converter, uint32_t layerId) = 0;

    inline OpsOutputAddr &GetOutput()
    {
        return OpOutput_;
    }

    inline OpsInputAddr &GetWorkspace()
    {
        return OpWorkSpace_;
    }

    virtual Result GenerateOutput() = 0;

    virtual Result Check() = 0;

    inline std::string GetName(){
        return name_;
    }

    Result MockInputFile(std::string binName, void*& dev_ptr, size_t s = 0) {
        fs::path logPath;
        const char* env_val = std::getenv(MK_DUMP_LOG_PATH);
        if (env_val != nullptr && *env_val != '\0') {
            logPath = fs::path(env_val);
        } else {
            logPath = fs::path("/tmp");
        }
        std::string dataPath = logPath.string() +  "/SGLang/check_results/tp_" + std::to_string(OpArgs.ranks) 
            + "/rank_" + std::to_string(OpArgs.rankId) + "/" + GetName() + "/" + binName + ".bin";
        std::cout<< "Mock read dataPath" << dataPath << std::endl; 
        uint8_t *HostData;
        CHECK_ACL(aclrtMallocHost((void **)(&HostData), s));
        CHECK_ACL(aclrtMalloc((void**)(&dev_ptr), s, ACL_MEM_MALLOC_HUGE_FIRST));
        bool read_success = ReadFile(dataPath, HostData, s);
        if (!read_success) {
            aclrtFreeHost(HostData); 
            aclrtFree(dev_ptr); 
            return ErrorCode::MEGA_ERROR;
        }
        CHECK_ACL(aclrtMemcpy(dev_ptr, s, HostData, s, ACL_MEMCPY_HOST_TO_DEVICE));
        aclrtFreeHost(HostData);
        return ErrorCode::MEGA_OK;
    }

protected:
    ModelArgs OpArgs;
    std::string name_;
    OpsInputAddr OpInput_;
    OpsOutputAddr OpOutput_;
    OpsInputAddr OpWorkSpace_;
    LayerWorkSpace *LayerWorkSpace_;
};
}

#endif //MEGAKERNEL_OP_RUNNER_H
