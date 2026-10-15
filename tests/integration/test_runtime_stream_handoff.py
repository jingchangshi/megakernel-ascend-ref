"""NPU regression: queued native producers -> cached MK -> native consumers.

Run with SCHEDULING_MODE=dynamic on an idle device. Use an external timeout when testing a broken runtime;
the missing caller-to-AICore dependency can deadlock the device stream.
"""
import argparse
from pathlib import Path

def main():
    import torch
    import torch_npu  # noqa: F401
    import blockrt.ops  # noqa: F401
    from blockrt.runtime.tracer import DAGCapture
    from blockrt.scheduling import SCHEDULING_MODE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--gemm-size', type=int, default=4096)
    parser.add_argument('--producer-gemms', type=int, default=8)
    args = parser.parse_args()
    if SCHEDULING_MODE != "dynamic":
        parser.error("This regression requires SCHEDULING_MODE=dynamic")
    if min(args.rounds, args.gemm_size, args.producer_gemms) < 1:
        parser.error("Rounds, GEMM size and producer count must be positive")
    torch.npu.set_device(args.device)
    device = torch.device('npu', args.device)
    print('Loaded runtime:', flush=True)
    for line in Path('/proc/self/maps').read_text().splitlines():
        if 'libmega.so' in line and 'r-xp' in line:
            print(line.rsplit(None, 1)[-1], flush=True)

    stream = torch.npu.Stream(device=args.device)
    with torch.npu.stream(stream):
        a = torch.full((args.gemm_size, args.gemm_size), 0.01,
                       dtype=torch.bfloat16, device=device)
        scratch = torch.empty_like(a)
        torch.mm(a, a, out=scratch)
        torch.npu.synchronize()
        graphs = []
        for bs in (2, 4, 8, 16):
            x = torch.zeros((bs, 6144), dtype=torch.bfloat16, device=device)
            bias = torch.ones_like(x)
            with DAGCapture() as cap:
                out = torch.ops.mk_ascendc.add(x, bias)
            graph = cap.build(device_id=args.device)
            torch.npu.synchronize()
            graph.run()
            torch.npu.synchronize()
            torch.testing.assert_close(out.cpu(), torch.ones_like(out, device='cpu'))
            graphs.append((graph, x, out))
        print('Cold graphs passed; testing cached replay with pending native work', flush=True)
        observations = []
        # Adjacent same-graph replays and alternating graph sizes exercise both
        # event reuse and graph-context switching. No host sync inside this loop.
        for round_id in range(args.rounds):
            for idx in (0, 0, 1, 1, 2, 2, 3, 3, 2, 0):
                graph, x, out = graphs[idx]
                for _ in range(args.producer_gemms):
                    torch.mm(a, a, out=scratch)
                value = (round_id % 8) * 16 + idx + 2
                x.fill_(value)
                graph.run()
                observations.append((out.clone(), value + 1))
        print('Submitted replays; waiting for native consumers', flush=True)
        torch.npu.synchronize()
        for out, value in observations:
            actual = out.cpu()
            torch.testing.assert_close(actual, torch.full_like(actual, value), rtol=0, atol=0)
    print(f'PASS {len(observations)} cached replays: native producer/consumer order, BS=2/4/8/16', flush=True)


if __name__ == "__main__":
    main()
