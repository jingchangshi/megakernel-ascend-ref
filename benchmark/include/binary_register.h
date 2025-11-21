#pragma once
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/dev.h>
#include <experiment/ascend_hal/driver/ascend_hal.h>
#include <experiment/runtime/runtime/rt_ffts.h>

char *readBinFile(const char *file_name, uint32_t *fileSize)
{
    std::filebuf *pbuf;
    std::ifstream filestr;
    size_t size;
    filestr.open(file_name, std::ios::binary);
    if (!filestr) {
        return (char *)("cannot open file ");
        return NULL;
    }
    pbuf = filestr.rdbuf();
    size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
    pbuf->pubseekpos(0, std::ios::in);
    char *buffer = new char[size];
    if (NULL == buffer) {
        return (char *)("cannot malloc buffer size");
        return NULL;
    }
    pbuf->sgetn(buffer, size);
    *fileSize = size;
    filestr.close();
    return buffer;
}


std::string RegisterBinaryKernel(const char *func_name, const char *bin_file, char **buffer, uint32_t kernel_type)
{
    rtDevBinary_t binary;
    void *binHandle = NULL;

    uint32_t bufferSize = 0;
    *buffer = readBinFile(bin_file, &bufferSize);
    if (NULL == *buffer) {
        printf("readBinFile failed\n");
        return "readBinFile failed";
    }

    binary.data = *buffer;
    binary.length = bufferSize;

    binary.magic = RT_DEV_BINARY_MAGIC_ELF; 
    if(kernel_type == 1) // vec算子设置成RT_DEV_BINARY_MAGIC_ELF_AIVEC
        binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;

    binary.version = 0;
    rtError_t rtRet = rtDevBinaryRegister(&binary, &binHandle);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtDevBinaryRegister failed: %d.\n", rtRet);
        return "rtDevBinaryRegister failed!";
    }
    rtRet = rtFunctionRegister(binHandle, func_name, func_name, (void *)func_name, 0);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtFunctionRegister failed: %d\n", rtRet);
        return "rtFunctionRegister failed!";
    }
    return "true";
}