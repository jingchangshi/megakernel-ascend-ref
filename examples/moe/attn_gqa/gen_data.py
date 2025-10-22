import numpy as np
import random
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
    q_heads = 32
    k_heads = 8
    v_heads = 8
    head_size = 128
    rotary_dim = 32
    block_size = 128
    num_blocks = 128
    dtype = "float16"
    
    position = np.arange(input_token_num).astype(np.int64) # 位置编码，输入索引，建议非重复值
    query_in = np.random.uniform(-5, 5, size=(input_token_num, q_heads * head_size)).astype(dtype)
    key_in = np.random.uniform(-5, 5, size=(input_token_num, k_heads * head_size)).astype(dtype)
    cos_sin_cache = np.random.rand(input_token_num, rotary_dim).astype(dtype)
    indices = np.random.permutation(input_token_num)
    cos_sin_cache = cos_sin_cache[indices].astype(dtype)

    value = np.random.randint(1, 11, size=(input_token_num, head_size, v_heads)).astype(dtype)
    key_cache = np.zeros((num_blocks, block_size, head_size, k_heads)).astype(dtype)
    value_cache = np.zeros((num_blocks, block_size, head_size, v_heads)).astype(dtype)
    num_slots = block_size * num_blocks
    # slot_list = random.sample(range(0, num_slots), input_token_num)
    # slot_mapping = np.array(slot_list).astype(np.int32)
    slot_mapping = np.arange(input_token_num).astype(np.int32)

    mask = np.zeros((1024 * 1024)).astype(dtype)
    # block_list = random.sample(range(0, num_slots), input_token_num)
    block_table = np.arange(num_blocks).astype(np.int32)

    if output_path.endswith('/'):
        os.makedirs(output_path, exist_ok=True)
        prefix = output_path
    else:
        prefix = output_path

    pPath = f"{prefix}position.bin"
    qPath = f"{prefix}query.bin"
    kPath = f"{prefix}key.bin"
    cosPath = f"{prefix}cos_sin_cache.bin"
    vPath = f"{prefix}value.bin"
    keyCachePath = f"{prefix}key_cache.bin"
    valueCachePath = f"{prefix}value_cache.bin"
    slotPath = f"{prefix}slot_mapping.bin"

    maskPath = f"{prefix}mask.bin"
    blockTablePath = f"{prefix}block_table.bin"
    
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

    if not os.path.exists(vPath):
        value.flatten().tofile(vPath)
    else:
        print(vPath + " already existes")

    if not os.path.exists(keyCachePath):
        key_cache.flatten().tofile(keyCachePath)
    else:
        print(keyCachePath + " already existes")

    if not os.path.exists(valueCachePath):
        value_cache.flatten().tofile(valueCachePath)
    else:
        print(valueCachePath + " already existes")

    if not os.path.exists(slotPath):
        slot_mapping.flatten().tofile(slotPath)
    else:
        print(slotPath + " already existes")

    if not os.path.exists(maskPath):
        mask.flatten().tofile(maskPath)
    else:
        print(maskPath + " already existes")

    if not os.path.exists(blockTablePath):
        block_table.flatten().tofile(blockTablePath)
    else:
        print(blockTablePath + " already existes")

    print(f"Generated matrices end")

if __name__ == "__main__":
    main()

