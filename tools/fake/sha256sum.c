#include <unistd.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char *argv[], char *envp[]) {
    if(argc > 1 && strcmp(argv[1], "/var/aicpu_scheduler") == 0){
#ifndef ENABLE_PLATFORM_A3
        printf("5acc26630c5ea11fb7bd716b3cf0817bcf58a9d690b95fbc39aaee0643e3b5ee  /var/aicpu_scheduler");
#else
        printf("2f6ff2d3e48999fb5fb327c6e1cbef811da084eac4d1eebab7bd106861bea941  /var/aicpu_scheduler");
#endif
        return 0;
    }
    int ret = execve("/usr/sbin/sha256sum.exe", argv, envp);
    return 0;
}