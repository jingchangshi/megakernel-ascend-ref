import os
import sys
import numpy as np
import torch

def main():
    if len(sys.argv) < 6:
        print("Usage: python gen_data.py <batch_size> <seq_len> <vocabe_size> <hidden_size> <output_path>")
        print("Example: python gen_data.py 5 128 512 512 ./data/")
        sys.exit(1)

    batch_size, seq_len, vocabe_size, hidden_size = map(int, sys.argv[1:5])
    out_dir = sys.argv[5]
    os.makedirs(out_dir, exist_ok=True)

    indices = np.random.uniform(0, vocabe_size, size=(batch_size, seq_len))
    indices = np.floor(indices).astype(np.int64)

    emb_weight = np.random.uniform(0, 100, size=(batch_size, vocabe_size, hidden_size)).astype(np.float32)

    emb_out = []
    for i in range(batch_size):
        emb_out.append(torch.index_select(torch.from_numpy(emb_weight[i]),0,torch.from_numpy(indices[i])).numpy())
    

    emb_out_np = np.array(emb_out).astype(np.float32)
   
    indices.astype(np.int64).flatten().tofile(os.path.join(out_dir, "indices.bin"))
    emb_weight.astype(np.float32).flatten().tofile(os.path.join(out_dir, "emb_weight.bin"))
    emb_out_np.flatten().tofile(os.path.join(out_dir, "emb_out.bin"))
    print("--------------emb_out_np-------------------------------")
    print(emb_out_np)
    print("--------------indices-------------------------------")
    print(indices)
    print("--------------emb_weight-------------------------------")
    print(emb_weight)

    print(f"generate data with batch_size:{batch_size}, seq_len:{seq_len}, vocabe_size:{vocabe_size}, hidden_size:{hidden_size}")

if __name__ == "__main__":
    main()
