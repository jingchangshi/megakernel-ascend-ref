#include <unistd.h>
#include <stdio.h>
#include <string>
#include <array>
#include <cstdio>     // for FILE, popen, pclose
#include <memory>     // for std::unique_ptr
#include <cstring>    // for strcmp

std::string exec(const char* cmd) {
    std::array<char, 128> buffer;
    std::string result;
    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd, "r"), pclose);
    if (!pipe) {
        return "";
    }
    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        result += buffer.data();
    }
    return result;
}


int main(int argc, char *argv[], char *envp[]) {
    if(argc > 1 && strcmp(argv[1], "/var/aicpu_scheduler") == 0){
        std::string hash = exec("sha256sum /var/aicpu_scheduler.exe");
        printf("%s  /var/aicpu_scheduler", hash.c_str());
        return 0;
    }
    int ret = execve("/usr/sbin/sha256sum.exe", argv, envp);
    return 0;
}