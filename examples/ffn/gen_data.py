import os
import sys
import torch
import numpy as np

def tofile_tensor(t: torch.Tensor, path: str, save_dtype=np.float32):
    arr = t.detach().cpu().contiguous().numpy().astype(save_dtype, copy=False)
    arr.tofile(path)

def main():
    if len(sys.argv) < 5:
        print("Usage: python gen_data.py <seq_len> <hidden_size> <intermediate_size> <output_path>")
        print("Example: python gen_data.py 512 512 512 ./data/")
        sys.exit(1)

    seq_len, hidden_size, intermediate_size = map(int, sys.argv[1:4])
    out_dir = sys.argv[4]
    os.makedirs(out_dir, exist_ok=True)

    hidden_states = torch.empty((seq_len, hidden_size), dtype=torch.float32).uniform_(-1.0, 1.0)
    up_and_gate_weight = torch.empty((hidden_size, intermediate_size * 2), dtype=torch.float32).uniform_(-1.0, 1.0)
    down_weight = torch.empty((intermediate_size, hidden_size), dtype=torch.float32).uniform_(-1.0, 1.0)

    up_and_gate_out = hidden_states @ up_and_gate_weight                           # (seq_len, 2*intermediate)
    left, right = up_and_gate_out.split(intermediate_size, dim=-1)                 # (seq_len, i), (seq_len, i)
    left_swiglu = torch.nn.functional.silu(left)                                   # SiLU(left) = left * sigmoid(left)
    swiglu_out = left_swiglu * right                                               # (seq_len, i)
    down_out = swiglu_out @ down_weight                                            # (seq_len, hidden_size)

    tofile_tensor(hidden_states,        os.path.join(out_dir, "hidden_states.bin"), save_dtype=np.float16)
    tofile_tensor(up_and_gate_weight,   os.path.join(out_dir, "up_and_gate_weight.bin"), save_dtype=np.float16)
    tofile_tensor(down_weight,          os.path.join(out_dir, "down_weight.bin"), save_dtype=np.float16)
    tofile_tensor(up_and_gate_out,      os.path.join(out_dir, "up_and_gate_out.bin"))
    tofile_tensor(swiglu_out,           os.path.join(out_dir, "swiglu_out.bin"))
    tofile_tensor(down_out,             os.path.join(out_dir, "down_out.bin"))

    print(f"generate data with seq_len:{seq_len}, hidden_size:{hidden_size}, intermediate_size:{intermediate_size}")

if __name__ == "__main__":
    main()
