import os
import sys
import numpy as np
import torch


batch_size, seq_len, vocabe_size, hidden_size = [5,16,128,128]

indices = np.random.uniform(0, vocabe_size, size=(batch_size, seq_len))
indices = np.floor(indices).astype(np.int64)
print(indices)

emb_weight = np.random.uniform(0, 100, size=(vocabe_size, hidden_size)).astype(np.float16)

emb_out = []
for i in range(batch_size):
    emb_out.append(torch.index_select(torch.from_numpy(emb_weight),0,torch.from_numpy(indices[i])).numpy())
   

emb_out_np = np.array(emb_out).astype(np.int32)

print(emb_out_np)
print(emb_out_np.shape)