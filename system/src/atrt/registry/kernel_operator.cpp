#include "kernel_operator.h"

namespace mk {

mk::GraphTensor operatorKernel(std::string kernelName, mk::GraphTensor tensorA, mk::GraphTensor tensorB) 
{
    if (kernelName == "matmul") {
        return mk::ops::matmul(tensorA, tensorB);
    } else if (kernelName == "matmul_qkv") {
        return mk::ops::matmul_qkv(tensorA, tensorB);
    } else if (kernelName == "matmul_gate") {
        return mk::ops::matmul_gate(tensorA, tensorB);
    } else if (kernelName == "matmul_lmhead") {
        return mk::ops::matmul_lmhead(tensorA, tensorB);
    } else {
        printf("%s not found.\n", kernelName);
        return mk::GraphTensor();
    }
}
}