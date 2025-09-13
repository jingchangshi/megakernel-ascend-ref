//#include <experiment/runtime/runtime/kernel.h>
#include <unistd.h>
#include <vector>
//#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>

//#include "megakernel.h"
//#include "data_pack.h"
#include "build_tile_graph.h"

using std::cout;
using std::endl;
using std::string;

//#include "prof_utils.h"

//#include "fp16_t.h"
//using fp16_t = op::fp16_t;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);

int main(int argc, char* argv[]){
    int ret = 0;

    void* hidden_states, *up_and_gate_weight, *up_and_gate_out;

    int seq_len = std::stoi(argv[1]);
    int hidden_size = std::stoi(argv[2]);
    int intermediate_size = std::stoi(argv[3]); // N dimension should be 2 * intermediate_size
    int projTM = std::stoi(argv[4]), projTN = std::stoi(argv[5]);
    int swigTM = std::stoi(argv[6]), swigTN = std::stoi(argv[7]);
    TileInfo matmulTile(projTM, projTN); // tile的尺寸
    TileInfo swigluTile(swigTM, swigTN); // tile的尺寸

    auto inputANode = std::make_shared<OpNode>("hidden_states", OpType::INPUT,
                      std::vector<string>{},
                      std::vector<int>{seq_len, hidden_size}, TileInfo(seq_len, hidden_size));
    auto inputBNode = std::make_shared<OpNode>("up_and_gate_weight", OpType::INPUT,
                      std::vector<string>{},
                      std::vector<int>{hidden_size, intermediate_size * 2}, TileInfo(hidden_size, intermediate_size * 2));

    auto matmulNode = std::make_shared<OpNode>("up_and_gate_out", OpType::MATMUL,
                      std::vector<string>{"hidden_states", "up_and_gate_weight"},
                      std::vector<int>{seq_len, intermediate_size * 2}, matmulTile);
    auto swigluNode = std::make_shared<OpNode>("swiglu", OpType::SWIGLU,
                      std::vector<string>{"up_and_gate_out"},
                      std::vector<int>{seq_len, intermediate_size}, swigluTile);

    OpGraphTileConverter ffnConverter;
    ffnConverter.addOp(inputANode);
    ffnConverter.addOp(inputBNode);
    ffnConverter.addOp(matmulNode);
    ffnConverter.addOp(swigluNode);

    ffnConverter.process();

    ffnConverter.printResults();

    return ret;
}