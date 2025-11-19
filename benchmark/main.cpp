#include <iostream>
#include <string>
#include <libgen.h>
#include <acl/acl.h>
#include "include/acl_check.h"
#include "include/json_parser.h"
#include "include/kernel_dispatcher.h"
#include "rapidcsv.h"
#include "include/trace_analyzer.h"
#include "include/utils.h"
#include "include/options.h"

int main(int argc, char* argv[])
{
    //--------------------------------------------------------------
    // 解析输入参数
    //--------------------------------------------------------------
    
    // 获取project路径
    char buf[1024];
    realpath(argv[0], buf);       
    std::string dirPath = dirname(buf);
    std::string projectPath = dirPath + "/../..";

    Options options;
    options.Parse(argc, argv);

    int kernelType = options.kernelType;
    std::string inputJsonPath = options.inputJsonPath;

    //--------------------------------------------------------------
    // 解析json文件，生成tiling搜索空间
    //--------------------------------------------------------------

    // 创建 JsonParser 对象
    JsonParser parser;

    // 解析 JSON 文件
    if (parser.parseJson(inputJsonPath) != 0) {
        std::cerr << "json文件解析失败" << std::endl;
        return -1;
    }

    // 获取形状和 tile 维度的组合
    const auto& opType = parser.getOperatorType();
    const auto& dataType = parser.getDataType();
    const auto& shapeCombinations = parser.getShapeCombinations();
    const auto& tileShapeCombinations = parser.getTileShapeCombinations();
    const auto& shapeHeader = parser.getAllDimNamesCSV();

    //--------------------------------------------------------------
    // 测试性能
    //--------------------------------------------------------------
    
    //--- 初始化runtime ---//
    const char* devIdEnv = std::getenv("DEVICE_ID");
    int32_t deviceId = std::stoi(devIdEnv);
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stm = nullptr;
    CHECK_ACL(aclrtCreateStream(&stm));
    
    const char* warmUpTimesEnv = std::getenv("WARM_UP_TIMES");
    uint32_t warmUpTimes = std::stoi(warmUpTimesEnv);
    const char* testCycleTimesEnv = std::getenv("TEST_CYCLE_TIMES");
    uint32_t testCycleTimes = std::stoi(testCycleTimesEnv);

    auto freeSpaceFunc = [](std::vector<void*> &devicePtrs) {
        for (auto ptr : devicePtrs) {
            if (ptr != nullptr) {
                CHECK_ACL(aclrtFree(ptr));
            }
        }
    };

    //--- 通过kernel_dispatcher选择执行mega算子，收集性能数据并分析 ---//
    if (kernelType == 0) {
        // 收集性能数据
        auto allocateSpaceFunc = KernelDispatcher::GetAllocateSpaceFunc("mega" + opType, dataType);
        auto launchFunc = KernelDispatcher::GetLaunchFunc("mega" + opType, dataType);
        auto checkResultFunc = KernelDispatcher::GetCheckResultFunc("mega" + opType, dataType);

        for (const auto &shape : shapeCombinations) {
            std::vector<std::vector<fp16_t>> hostDatas;
            std::vector<void *> devicePtrs;
            allocateSpaceFunc(hostDatas, devicePtrs, shape);

            // warmup
            for (int i = 0; i < warmUpTimes; ++i) {
                launchFunc(stm, devicePtrs, shape, tileShapeCombinations[0]);
            }

            // 正式测试
            for (const auto &tileShape : tileShapeCombinations) {
                for (int i = 0; i < testCycleTimes; ++i) {
                    launchFunc(stm, devicePtrs, shape, tileShape);
                }
                checkResultFunc(hostDatas, devicePtrs, shape);
            }

            freeSpaceFunc(devicePtrs);
        }

        // 在device侧获取性能数据
        const char* devIpEnv = std::getenv("DEVICE_IP");
        std::string devIp(devIpEnv);
        std::string cmd = "DEVICE_IP=" + devIp + " bash " + projectPath + "/benchmark/scripts/mega_profile.sh";
        RunShellCommand(cmd);

        // 分析性能数据
        TraceAnalyzer ta(warmUpTimes, testCycleTimes, tileShapeCombinations.size());
        ta.loadFromFile(GetMaxJsonFilenameInDir(projectPath + "/benchmark/perf_output/data"));
        ta.analyze();
        ta.dumpToCsv(projectPath + "/benchmark/perf_output/result.csv", shapeHeader, shapeCombinations, tileShapeCombinations);
    }
    

    //--- 通过kernel_dispatcher选择执行常规算子，收集性能数据并分析 ---//
    if (kernelType == 1) {
        // 收集性能数据
        auto allocateSpaceFuncForSK = KernelDispatcher::GetAllocateSpaceFunc(opType, dataType);
        auto launchFuncForSK = KernelDispatcher::GetLaunchFunc(opType, dataType);
        auto checkResultFuncForSK = KernelDispatcher::GetCheckResultFunc(opType, dataType);

        for (const auto &shape : shapeCombinations) {
            std::vector<std::vector<fp16_t>> hostDatas;
            std::vector<void *> devicePtrs;
            allocateSpaceFuncForSK(hostDatas, devicePtrs, shape);

            // warmup
            for (int i = 0; i < warmUpTimes; ++i) {
                launchFuncForSK(stm, devicePtrs, shape, tileShapeCombinations[0]);
            }

            // 正式测试
            for (const auto &tileShape : tileShapeCombinations) {
                for (int i = 0; i < testCycleTimes; ++i) {
                    launchFuncForSK(stm, devicePtrs, shape, tileShape);
                }
                checkResultFuncForSK(hostDatas, devicePtrs, shape);
            }

            freeSpaceFunc(devicePtrs);
        }
    }

    //--- 回收runtime ---//
    CHECK_ACL(aclrtDestroyStream(stm));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

}