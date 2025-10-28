import os
import sys
import numpy as np

def silu(x: np.ndarray) -> np.ndarray:
    # SiLU(x) = x * sigmoid(x)
    return x / (1.0 + np.exp(-x))

def main():
    if len(sys.argv) < 5:
        print("Usage: python gen_data.py <seq_len> <hidden_size> <intermediate_size> <output_path>")
        print("Example: python gen_data.py 512 512 512 ./data/")
        sys.exit(1)

    seq_len, hidden_size, intermediate_size = map(int, sys.argv[1:4])
    out_dir = sys.argv[4]
    os.makedirs(out_dir, exist_ok=True)

    hidden_states = np.random.uniform(-1, 1, size=(seq_len, hidden_size)).astype(np.float16)
    up_and_gate_weight = np.random.uniform(-1, 1, size=(hidden_size, intermediate_size * 2)).astype(np.float16)
    down_weight = np.random.uniform(-1, 1, size=(intermediate_size, hidden_size)).astype(np.float16)

    up_and_gate_out = hidden_states.astype(np.float32) @ up_and_gate_weight.astype(np.float32)
    # 保证输入是16位的
    left, right = np.split(up_and_gate_out.astype(np.float16), 2, axis=-1)
    left_swiglu = silu(left.astype(np.float32))
    swiglu_out = left_swiglu * right.astype(np.float32)
    swiglu_out_fp16 = swiglu_out.astype(np.float16)
    down_out = np.matmul(swiglu_out_fp16.astype(np.float32), down_weight.astype(np.float32))

    hidden_states.astype(np.float16).flatten().tofile(os.path.join(out_dir, "hidden_states.bin"))
    up_and_gate_weight.astype(np.float16).flatten().tofile(os.path.join(out_dir, "up_and_gate_weight.bin"))
    down_weight.astype(np.float16).flatten().tofile(os.path.join(out_dir, "down_weight.bin"))

    up_and_gate_out.astype(np.float32).flatten().tofile(os.path.join(out_dir, "up_and_gate_out.bin"))
    swiglu_out.astype(np.float32).flatten().tofile(os.path.join(out_dir, "swiglu_out.bin"))
    down_out.astype(np.float32).flatten().tofile(os.path.join(out_dir, "down_out.bin"))

    print(f"generate data with seq_len:{seq_len}, hidden_size:{hidden_size}, intermediate_size:{intermediate_size}")

if __name__ == "__main__":
    main()
