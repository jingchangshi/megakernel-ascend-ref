import numpy as np
import struct
import os
import sys

def main():
    # if len(sys.argv) < 4:
    #     print("Usage: python gen_data.py <input_token_num> <n> <k> [output_path]")
    #     print("Example: python gen_data.py 512 512 512 ./data/")
    #     sys.exit(1)

    # input_token_num, n, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    output_path = sys.argv[1]

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    input_token_num = 64
    head_num = 1
    head_dim_x = 512
    head_dim_rope = 64
    head_dim_RAC = 576
    rope_hidden_size = head_num * head_dim_rope
    block_num = 193
    block_size = 512
    
    x = np.random.uniform(-5, 5, size=(input_token_num, head_num, head_dim_x)).astype(np.float16)
    gamma = np.random.uniform(-5, 5, size=(head_dim_x)).astype(np.float16)
    key_rope = np.random.uniform(-5, 5, size=(input_token_num, rope_hidden_size)).astype(np.float16)
    cos = np.random.uniform(-5, 5, size=(input_token_num, head_dim_rope)).astype(np.float16)
    sin = np.random.uniform(-5, 5, size=(input_token_num, head_dim_rope)).astype(np.float16)
    random_permutation = np.random.permutation(input_token_num + 100).astype(np.int32)
    slot_mapping = random_permutation[:input_token_num] # slot不能有重复值，做地址搬运
    

    if output_path.endswith('/'):
        os.makedirs(output_path, exist_ok=True)
        prefix = output_path + "matrix"
    else:
        prefix = output_path

    xPath = f"{prefix}_{input_token_num}_{head_num}_{head_dim_x}_x.bin"
    gammaPath = f"{prefix}_{head_dim_x}_gamma.bin"
    keyropePath = f"{prefix}_{input_token_num}_{rope_hidden_size}_keyrope.bin"
    cosPath = f"{prefix}_{input_token_num}_{head_dim_rope}_cos.bin"
    sinPath = f"{prefix}_{input_token_num}_{head_dim_rope}_sin.bin"
    slotPath = f"{prefix}_{input_token_num}_slot.bin"
    

    if not os.path.exists(xPath):
        x.flatten().tofile(xPath)
    else:
        print(xPath + " already existes")

    if not os.path.exists(gammaPath):
        gamma.flatten().tofile(gammaPath)
    else:
        print(gammaPath + " already existes")

    if not os.path.exists(keyropePath):
        key_rope.flatten().tofile(keyropePath)
    else:
        print(keyropePath + " already existes")

    if not os.path.exists(cosPath):
        cos.flatten().tofile(cosPath)
    else:
        print(cosPath + " already existes")

    if not os.path.exists(sinPath):
        sin.flatten().tofile(sinPath)
    else:
        print(sinPath + " already existes")

    if not os.path.exists(slotPath):
        slot_mapping.flatten().tofile(slotPath)
    else:
        print(slotPath + " already existes")

    print(f"Generated matrices end")

if __name__ == "__main__":
    main()

