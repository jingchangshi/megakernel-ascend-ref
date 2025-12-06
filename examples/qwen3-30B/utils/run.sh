#!/bin/bash

g++ -o gen_weight gen_weight.cpp -std=c++17 -lnnopbase -I/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/aclnn/opdev/ -I/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/aclnn -I../common -L/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/

./gen_weight