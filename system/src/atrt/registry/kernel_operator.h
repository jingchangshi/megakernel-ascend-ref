#include <string>

#include "atrt/graph/graph.h"
#include "../../../../operators/matmul/register_matmul.h"

namespace mk {

mk::GraphTensor operatorKernel(std::string kernelName, mk::GraphTensor tensorA, mk::GraphTensor tensorB);

}