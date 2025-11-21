#pragma once
#include <iostream>
#include <string>
#include <stdexcept>
#include <unistd.h>
#include <limits.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <cstdio>
#include <array>
#include <memory>
#include <cstring>

inline bool HasJsonExtension(const char* name) {
    if (!name) return false;
    size_t len = std::strlen(name);
    const char* ext = ".json";
    size_t extlen = 5;
    if (len < extlen) return false;
    return std::strcmp(name + (len - extlen), ext) == 0;
}

inline std::string JoinPath(const std::string& dirPath, const char* entryName) {
    if (dirPath.empty()) return std::string(entryName ? entryName : "");
    if (!entryName || entryName[0] == '\0') return dirPath;
    if (dirPath.back() == '/') return dirPath + entryName;
    return dirPath + "/" + entryName;
}

inline std::string GetMaxJsonFilenameInDir(const std::string& dirPath) {
    struct stat st {};
    if (stat(dirPath.c_str(), &st) != 0) {
        throw std::runtime_error("目录不存在: " + dirPath);
    }
    if (!S_ISDIR(st.st_mode)) {
        throw std::runtime_error("不是有效目录: " + dirPath);
    }

    DIR* dp = opendir(dirPath.c_str());
    if (!dp) {
        throw std::runtime_error("无法打开目录: " + dirPath);
    }

    std::string maxFileName; // 仅用于比较（文件名）
    std::string maxFullPath; // 保存完整路径
    bool hasJsonFile = false;

    errno = 0;
    while (dirent* de = readdir(dp)) {
        const char* name = de->d_name;
        if (!name || name[0] == '\0' || (name[0] == '.' && (name[1] == '\0' || (name[1] == '.' && name[2] == '\0')))) {
            continue;
        }
        if (!HasJsonExtension(name)) {
            continue; // 只处理 .json
        }

        std::string full = JoinPath(dirPath, name);
        struct stat fst {};
        if (stat(full.c_str(), &fst) != 0) {
            continue;
        }
        if (!S_ISREG(fst.st_mode)) {
            continue;
        }

        if (!hasJsonFile || std::string(name) > maxFileName) {
            maxFileName = name;
            maxFullPath = full;
            hasJsonFile = true;
        }
    }

    int savedErrno = errno;
    closedir(dp);
    if (savedErrno != 0) {
        throw std::runtime_error("读取目录时出错: " + std::string(std::strerror(savedErrno)));
    }

    if (!hasJsonFile) {
        throw std::runtime_error("目录中未找到任何 .json 文件: " + dirPath);
    }
    return maxFullPath;
}

// 执行 Shell 命令并返回输出和退出码
struct ShellResult {
    std::string output;
    int exitCode;
};

inline ShellResult RunShellCommand(const std::string& command) {
    std::array<char, 256> buffer{};
    std::string output;

    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen((command + " 2>&1").c_str(), "r"), pclose);
    if (!pipe) {
        throw std::runtime_error("无法执行命令: " + command);
    }

    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe.get()) != nullptr) {
        output += buffer.data();
    }

    int status = pclose(pipe.release());
    int exitCode = -1;
    if (WIFEXITED(status)) {
        exitCode = WEXITSTATUS(status);
    } else {
        exitCode = -1;
    }

    return {output, exitCode};
}

inline std::string GetExecutableDir() {
    char buf[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len == -1) {
        perror("readlink");
        return "";
    }
    buf[len] = '\0';
    // 提取目录部分：找到最后一个 '/'
    std::string path(buf);
    std::string::size_type pos = path.rfind('/');
    if (pos == std::string::npos) {
        return "."; // 没有 '/' 的极端情况
    }
    if (pos == 0) {
        return "/"; // 根目录
    }
    return path.substr(0, pos);
}