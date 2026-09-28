"""Compare decode N128 internal blocks with the established N64 arithmetic.

Source set_env.sh, then run:
  python -m blockrt.ops_test.test_matmul_mxfp8_tiling --device 2
The capture attribute base_n=64 selects the original internal blocking.
"""
import argparse
import os
import tempfile

import torch
import torch_npu  # noqa: F401
import blockrt.ops  # noqa: F401
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm_5_2.modules.glm5_2_attention import MxFp8Linear


def check_case(m, k, n, device):
    projection = MxFp8Linear(k, n).to(device)
    projection.weight.data.copy_(
        (torch.randn(n, k, device=device) * 0.02).to(torch.float8_e4m3fn))
    projection.weight_scale.data.copy_(
        torch.randint(123, 130, (n, k // 32), device=device, dtype=torch.uint8))
    projection.preprocess_weights()
    x = torch.empty((m, k), device=device, dtype=torch.float8_e4m3fn)
    scale = torch.randint(123, 130, (m, k // 32), device=device, dtype=torch.uint8)
    graphs = []
    for base_n in (64, None):
        with DAGCapture() as capture:
            output = projection(x, scale)
            if base_n is not None:
                capture._nodes[-1].attrs['base_n'] = base_n
        graphs.append((capture.build(device_id=torch.npu.current_device()), output))
    for replay in range(3):
        values = torch.randn(m, k, device=device) * (0.25 if replay < 2 else 0.0)
        x.copy_(values.to(torch.float8_e4m3fn))
        for graph, _ in graphs:
            graph.run()
        torch.npu.synchronize()
        reference, actual = (output.cpu().view(torch.uint8) for _, output in graphs)
        mismatches = int((reference != actual).sum())
        print(f'M={m} K={k} N={n} replay={replay}: byte mismatches={mismatches}', flush=True)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(20260928)
    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='mk-mxfp8-tiling-') as directory:
        os.environ['TRITON_CACHE_DIR'] = directory + '/triton'
        os.chdir(directory)
        try:
            for shape in [(8, 6144, 2048), (8, 2048, 2048), (8, 6144, 576),
                          (1, 6144, 2048), (8, 7680, 2048), (8, 2048, 6144),
                          (8, 6144, 544), (16, 2048, 2048), (8, 768, 128),
                          (8, 16384, 128)]:
                check_case(*shape, f'npu:{args.device}')
        finally:
            os.chdir(original_cwd)
    print('PASS: N128 matches N64, including tails and fallback conditions', flush=True)


if __name__ == '__main__':
    main()
