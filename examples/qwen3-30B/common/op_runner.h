//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_OP_RUNNER_H
#define MEGAKERNEL_OP_RUNNER_H

#include <map>
#include "build_tile_graph.h"
#include "common.h"
#include "model_args.h"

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

    Result GetCheckResultPath(std::string &dataPath) {
        dataPath = logLoot.string() + "/check_results/tp_" + std::to_string(OpArgs.ranks) 
            + "/rank_" + std::to_string(OpArgs.rankId) + "/" + GetName() + "/";
        if (!dataPath.empty()) {
            try {
                fs::create_directories(dataPath);
            } catch (const fs::filesystem_error& e) {
                std::cerr << "Make dir error: " << e.what() << std::endl;
                return ErrorCode::MEGA_ERROR;
            }
        }
        return ErrorCode::MEGA_OK;;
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
