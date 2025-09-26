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

    batch = 50
    seq_len = 1
    num_heads = 64
    head_size_k = 32
    head_size_v = 32
    block_size = 32
    num_blocks = 128
    num_tokens = batch * seq_len
    dtype = "float16"

    key = np.random.randint(1, 11, size=(num_tokens, num_heads, head_size_k)).astype(dtype)
    value = np.random.randint(1, 11, size=(num_tokens, num_heads, head_size_v)).astype(dtype)
    key_cache = np.zeros((num_blocks, block_size, num_heads, head_size_k)).astype(dtype)
    value_cache = np.zeros((num_blocks, block_size, num_heads, head_size_v)).astype(dtype)
    num_slots = block_size * num_blocks
    slot_list = random.sample(range(0, num_slots), num_tokens)
    slot_mapping = np.array(slot_list).astype(np.int32)

    if output_path.endswith('/'):
        os.makedirs(output_path, exist_ok=True)
        prefix = output_path
    else:
        prefix = output_path

    kPath = f"{prefix}key.bin"
    vPath = f"{prefix}value.bin"
    keyCachePath = f"{prefix}key_cache.bin"
    valueCachePath = f"{prefix}value_cache.bin"
    slotPath = f"{prefix}slot_mapping.bin"
    
    if not os.path.exists(kPath):
        key.flatten().tofile(kPath)
    else:
        print(kPath + " already existes")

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


    print(f"Generated matrices end")

if __name__ == "__main__":
    main()

