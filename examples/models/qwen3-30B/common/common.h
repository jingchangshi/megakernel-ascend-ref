//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_COMMON_H
#define MEGAKERNEL_COMMON_H
#include <vector>
#include <cstdint>
#include <map>
#include <string>
#include <chrono>
#include <ctime>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <acl/acl.h>
#include "logger.h"

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stdout, "[ERROR]  " fmt "\n", ##args)

namespace fs = std::filesystem;

#define MK_DUMP_LOG_PATH "MK_DUMP_LOG_PATH"

#define PROCESS_DATA(var, op_name, size, src_array, src_idx) \
do { \
    uint8_t *var; \
    MK_ASSERT(ACL_ERROR_NONE == aclrtMallocHost((void **)(&var), size)); \
    MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(var, size, src_array[src_idx], size, ACL_MEMCPY_DEVICE_TO_HOST)); \
    bool write_success_##var = WriteFile(dataPath, #var, op_name, var, size); \
    aclrtFreeHost(var); \
} while(0)

#define DUMP_INPUT(var, op_name, idx, size) \
    PROCESS_DATA(var, op_name, size, OpInput_, idx)

#define DUMP_OUTPUT(var, op_name, idx, size) \
    PROCESS_DATA(var, op_name, size, OpOutput_, idx)

#define DUMP(var, op_name, idx, size) \
    PROCESS_DATA(var, op_name, size, OpOutput_, idx)

namespace Mega {

using OpsInputAddr = std::vector<void*>;
using OpsOutputAddr = std::vector<void*>;
using Result = int32_t;

struct OpWorkSpace {
    OpsInputAddr workSpace_;
    OpsOutputAddr outputAddr_;
    OpWorkSpace (OpsInputAddr &inputAddr, OpsOutputAddr &outputAddr)
    {
        workSpace_ = inputAddr;
        outputAddr_ = outputAddr;
    }
};
using LayerWorkSpace = std::map<std::string, OpWorkSpace>;
using GroupWorkSpace = std::map<uint32_t, LayerWorkSpace>;

enum MErrorCode : int32_t {
    MEGA_OK = 0,
    MEGA_ERROR = -1,
};

};

inline fs::path GenerateLogLoot() {
    fs::path logPath;
    const char* env_val = std::getenv(MK_DUMP_LOG_PATH);
    if (env_val != nullptr && *env_val != '\0') {
        logPath = fs::path(env_val);
    } else {
        logPath = fs::path("/tmp");
        auto now = std::chrono::system_clock::now();
        auto now_c = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&now_c), "log_%Y-%m-%d_%H-%M-%S");
        logPath /= ss.str();
    }
    return logPath;
}


inline const fs::path logLoot = GenerateLogLoot();

inline Mega::Result GetCheckResultPath(std::string &dataPath,bool is_mk,int tp_size, int rank_id,int layerId) {
        if (is_mk) {
            dataPath = logLoot.string() + "/MegaKernel/check_results/tp_" + std::to_string(tp_size) 
                + "/rank_" + std::to_string(rank_id) ;
        } else {
            dataPath = logLoot.string() + "/SGLang/check_results/tp_" + std::to_string(tp_size) 
                + "/rank_" + std::to_string(rank_id) ;
        }
        if (!dataPath.empty()) {
            try {
                fs::create_directories(dataPath);
            } catch (const fs::filesystem_error& e) {
                std::cerr << "Make dir error: " << e.what() << std::endl;
                return Mega::MErrorCode::MEGA_ERROR;
            }
        }
        return Mega::MErrorCode::MEGA_OK;;
}

inline bool ReadFile(const std::string &filePath, void *buffer, size_t bufferSize)
{
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1) {
        ERROR_LOG("Failed to get file %s", filePath.c_str());
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0) {
        ERROR_LOG("%s is not a file, please enter a file.", filePath.c_str());
        return false;
    }

    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed. path = %s.", filePath.c_str());
        return false;
    }

    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        ERROR_LOG("File size is 0");
        file.close();
        return false;
    }
    if (size > bufferSize) {
        ERROR_LOG("File size is larger than buffer size.");
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    file.close();
    return true;
}

inline bool WriteFile(const std::string &dataPath, std::string binName, std::string OpName, const void *buffer, size_t size, size_t offset = 0)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed. Buffer is nullptr.");
        return false;
    }
    std::string filePath = dataPath + '/' + OpName + '/'+ binName + ".bin" ;
    fs::path fullPath(filePath);
    fs::path parentDir = fullPath.parent_path();
    if (!parentDir.empty()) {
            try {
                fs::create_directories(parentDir);
            } catch (const fs::filesystem_error& e) {
                std::cerr << "Make dir error: " << e.what() << std::endl;
                return Mega::MErrorCode::MEGA_ERROR;
            }
        }
    int fd = open(filePath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd == -1) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    // lock
    if (flock(fd, LOCK_EX) == -1) {
        std::cerr << "Failed to acquire lock on '" << filePath << "': " << strerror(errno) << std::endl;
        close(fd);
        return false;
    }

    // move ptr to specified offset
    if (lseek(fd, offset, SEEK_SET) == -1) {
        std::cerr << "Failed to seek in file: " << strerror(errno) << std::endl;
        close(fd);
        return false;
    }

    // write data
    size_t remaining = size;
    auto ptr = static_cast<const uint8_t *>(buffer);
    while (remaining > 0) {
        size_t chunk = std::min(remaining, static_cast<size_t>(1 << 20));
        ssize_t written = write(fd, ptr, chunk);
        if (written < 0) {
            std::cerr << "Failed to write to file: " << strerror(errno) << std::endl;
            break;
        }
        if (written != static_cast<ssize_t>(chunk)) {
            std::cerr << "Partial write to file: " << strerror(errno) << std::endl;
        }
        ptr += written;
        remaining -= written;
    }
    fsync(fd);
    // unlock
    flock(fd, LOCK_UN);
    close(fd);
    return true;
}
#endif //MEGAKERNEL_COMMON_H
