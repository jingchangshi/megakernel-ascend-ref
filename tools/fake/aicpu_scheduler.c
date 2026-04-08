#include <unistd.h>
#include <stdio.h>

int main(int argc, char *argv[], char *envp[]) {
    
    FILE *fp = fopen("/home/HwHiAiUser/yhm", "a+");
    fprintf(fp, "START!!!!\n");
    char *new_envp[50];
    char **env = envp, **new_env = new_envp;
    while(*env){
        fprintf(fp, "env %s\n", *env);
        *new_env = *env;
        ++env;
        ++new_env;
    }
    fclose(fp);
    *new_env = (char *)"LD_PRELOAD=/home/HwHiAiUser/libaicpu_manager.so";
    ++new_env;
    *new_env = NULL;

    int ret = execve("/var/aicpu_scheduler.exe", argv, new_envp);
    //printf ("YHM!!!!!!!!!!! %d", ret);
    return 0;
}