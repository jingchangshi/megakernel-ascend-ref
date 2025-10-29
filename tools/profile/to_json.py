#
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
#

import argparse
import json
import os
from datetime import datetime
from pathlib import Path


class ToJSONConverter:
    def __init__(self, data_dir):
        self._data_dir = data_dir
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._json_filename = os.path.join(data_dir, f"mk_profile_{now}.json")
        self._heads = ["ph", "cat", "name", "pid", "tid", "ts", "dur"]
        self._ns_to_us = 1000
        self._aicore_time_factor = 50   # aicore 50MHz

    def convert_to_json(self) -> str:
        """
        将输入megakernel原始profile数据转换为JSON格式
        """
        # 获取原始数据文件列表
        path = Path(self._data_dir)
        data_file_list = list(path.glob("raw_profile_*.data"))
        if not data_file_list:
            print("No raw data file found with name as raw_profile_*.data")
            return

        # 解析数据
        data = []
        for filename in data_file_list:
            with open(filename.absolute(), 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    split_line = line.split()
                    if len(split_line) != len(self._heads):
                        continue
                    kvs = dict(zip(self._heads, split_line))
                    if "aicore" in str(filename.absolute()):
                        kvs["ts"] = int(kvs["ts"]) / self._aicore_time_factor
                        kvs["dur"] = int(kvs["dur"]) / self._aicore_time_factor
                    else:
                        kvs["ts"] = int(kvs["ts"]) / self._ns_to_us
                        kvs["dur"] = int(kvs["dur"]) / self._ns_to_us
                    # print(kvs)
                    data.append(kvs)
        
        # 添加标签
        data.append({
            "name": "process_name",
            "pid": 1234,
            "tid": 0,
            "ph": "M",
            "args": {
                "name": "AICPU"
            }
        })
        data.append({
            "name": "process_name",
            "pid": 5678,
            "tid": 0,
            "ph": "M",
            "args": {
                "name": "AICore"
            }
        })

        with open(self._json_filename, 'w', encoding='utf-8') as json_file:
            json.dump(data, json_file, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='./', type=str, help="Directory path of raw profile data")
    args = parser.parse_args()

    if not os.path.exists(args.data_path):
        print(f"Directory {args.data_path} not exist.")
        return

    converter = ToJSONConverter(args.data_path)
    converter.convert_to_json()


if __name__ == "__main__":
    main()
