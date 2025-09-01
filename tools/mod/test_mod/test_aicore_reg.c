// $ gcc test_aicore_reg.c -o test_aicore_reg
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#include <dlfcn.h>
#include "assert.h"
#include <time.h>
#include <math.h>
#include <sys/mman.h>
#include <arm_neon.h>
#include <unistd.h>
#include <stdbool.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <errno.h>
#include <elf.h>
#include <link.h>


/* 全局调试开关 - 设为1启用调试，0禁用 */
#define DEBUG_ENABLED 1

/* 调试输出宏实现 */
#if DEBUG_ENABLED
#define debug_print(...)                                        \
    do {                                                        \
        fprintf(stderr, "[DEBUG] %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__);                           \
    } while (0)
#else
#define debug_print(...) ((void)0)
#endif

struct set_dev_id_arg {
    uint32_t dev_id;
};
#define IOCTRL_SET_DEV_ID _IOWR('D', 1, struct set_dev_id_arg)
#define MB (0x00100000UL)
#define MMAP_SIZE 200

int mmap_dev(uint32_t dev_id)
{
    // 打开设备文件
    int fd = open("/dev/ai-cores-handler", O_RDWR);
    if (fd < 0) {
        perror("Failed to open device");
        return EXIT_FAILURE;
    }

    struct set_dev_id_arg arg;
    arg.dev_id = dev_id;
    // 发出IOCTL请求，设置device id
    if (ioctl(fd, IOCTRL_SET_DEV_ID, &arg) < 0) {
        perror("IOCTL failed");
        close(fd);
        return EXIT_FAILURE;
    }

    uint8_t *aicore_base = (uint8_t *)mmap(NULL, MMAP_SIZE * MB, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 1 << 12);

    close(fd);
    return EXIT_SUCCESS;
}

int main(int argc, char *argv[])
{
    uint32_t dev_id = 0;
    if (argc != 2) {
        printf("Usage: ./test_aicore_reg $dev_id\n");
        return 0;
    }

    dev_id = atoi(argv[1]);
    debug_print("Device Id: %d\n", dev_id);
    mmap_dev(dev_id);
    while (1)
        ;
    return 0;
}
