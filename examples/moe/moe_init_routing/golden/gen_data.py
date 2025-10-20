#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import sys
import numpy as np


def moe_init_routing(input_activations: np.ndarray,
                    source_rows: np.ndarray,
                    expert_for_source_row: np.ndarray,
                    active_rows: int) -> (np.ndarray, np.ndarray, np.ndarray):
    num_rows = input_activations.shape[0]
    hidden_size = input_activations.shape[-1]
    k = expert_for_source_row.shape[-1]
    # expertIdx升序排序的index
    sort_expert_for_source_row = np.argsort(expert_for_source_row.reshape((-1,)), axis=-1, kind="stable") 
    print("sort_expert_for_source_row")
    print(sort_expert_for_source_row)
    # expertIdx升序排序
    new_expert_for_source_row = np.sort(expert_for_source_row.reshape((-1,)), axis=-1)
    print("new_expert_for_source_row")
    print(new_expert_for_source_row)

    # 按expertIdx升序循序获取source_rows
    expanded_dst_to_src_row = np.take_along_axis(source_rows.reshape((-1,)), sort_expert_for_source_row, axis=-1)
    print("expanded_dst_to_src_row")
    print(expanded_dst_to_src_row)
    expanded_src_to_dst_row = np.zeros(expanded_dst_to_src_row.shape)
     # src到dst的映射
    expanded_src_to_dst_row[expanded_dst_to_src_row] = np.arange(expanded_dst_to_src_row.shape[-1])
    print("expanded_src_to_dst_row")
    print(expanded_src_to_dst_row)

    active_rows = min(active_rows, num_rows) * k
    expanded_activations = input_activations[expanded_dst_to_src_row[:active_rows] % num_rows, :]

    return expanded_activations, expanded_src_to_dst_row.astype("int32"), new_expert_for_source_row.astype("int32")


def gen_golden_data_simple(num_rows, k, hidden_size, active_rows, dtype):
    num_rows = int(num_rows)
    k = int(k)
    hidden_size = int(hidden_size)
    active_rows = int(active_rows)

    # input_x = np.random.uniform(-1, 100, [num_rows, hidden_size]).astype(dtype)
    input_x = np.ones([num_rows, hidden_size]).astype(np.float16)
    print("input_x")
    print(input_x)
    # input_rowIdx = np.arange(num_rows * k).reshape([k, num_rows]).transpose(1, 0).astype("int32")
    input_rowIdx = np.array([[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]])
    print("input_rowIdx")
    print(input_rowIdx)
    # input_expertIdx = np.random.randint(0, 100, size=(num_rows, k)).astype("int32")
    # input_expertIdx = np.arange(num_rows * k).reshape([num_rows, k]).astype("int32")
    input_expertIdx = np.array([[7, 6, 5, 4, 3, 2, 1, 0], [7, 6, 5, 4, 3, 2, 1, 0]])
    print("input_expertIdx")
    print(input_expertIdx)
    # input_rowIdx = np.array([[ 0,  8],
    #    [ 1,  9],
    #    [ 2, 10],
    #    [ 3, 11],
    #    [ 4, 12],
    #    [ 5, 13],
    #    [ 6, 14],
    #    [ 7, 15]]).astype("int32")
    # input_expertIdx = np.array([[23, 14],
    #    [13, 81],
    #    [58, 17],
    #    [25, 42],
    #    [70, 53],
    #    [31,  9],
    #    [11, 90],
    #    [35, 23]]).astype("int32")

    expandedX, expandedRowIdx, expandedExpertIdx  = moe_init_routing(input_x, input_rowIdx, input_expertIdx, active_rows)

    input_x.tofile("./input_x.bin")
    input_rowIdx.tofile("./input_rowIdx.bin")
    input_expertIdx.tofile("./input_expertIdx.bin")

    expandedX.tofile("./golden_expandedX.bin")
    expandedRowIdx.tofile("./golden_expandedRowIdx.bin")
    expandedExpertIdx.tofile("./golden_expandedExpertIdx.bin")

# python3 gen_data.py 8 2 5120 8 float32
if __name__ == "__main__":
    # np.set_printoptions(threshold=np.inf)
    # 设置随机种子
    np.random.seed(1234)
    gen_golden_data_simple(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])