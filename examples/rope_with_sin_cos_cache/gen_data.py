import numpy as np
import struct
import os
import sys

def main():
    # print("Example: python gen_data.py ./data/")
    output_path = sys.argv[1]

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    input_token_num = 24
    q_heads = 2
    k_heads = 4
    head_size = 32
    rotary_dim = 32
    
    position = np.arange(input_token_num).astype(np.int64) # 位置编码，输入索引，建议非重复值
    query_in = np.random.uniform(-5, 5, size=(input_token_num, q_heads * head_size)).astype(np.float16)
    key_in = np.random.uniform(-5, 5, size=(input_token_num, k_heads * head_size)).astype(np.float16)
    cos_sin_cache = np.random.rand(input_token_num, rotary_dim).astype(np.float16)
    indices = np.random.permutation(input_token_num)
    cos_sin_cache = cos_sin_cache[indices].astype(np.float16)

    if output_path.endswith('/'):
        os.makedirs(output_path, exist_ok=True)
        prefix = output_path
    else:
        prefix = output_path

    pPath = f"{prefix}position.bin"
    qPath = f"{prefix}query.bin"
    kPath = f"{prefix}key.bin"
    cosPath = f"{prefix}cos_sin_cache.bin"
    
    if not os.path.exists(pPath):
        position.flatten().tofile(pPath)
    else:
        print(pPath + " already existes")

    if not os.path.exists(qPath):
        query_in.flatten().tofile(qPath)
    else:
        print(qPath + " already existes")

    if not os.path.exists(kPath):
        key_in.flatten().tofile(kPath)
    else:
        print(kPath + " already existes")

    if not os.path.exists(cosPath):
        cos_sin_cache.flatten().tofile(cosPath)
    else:
        print(cosPath + " already existes")


    print(f"Generated matrices end")

if __name__ == "__main__":
    main()

