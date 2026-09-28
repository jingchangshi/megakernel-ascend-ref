"""Single-card A/B test of the UB-fused routed MLP, including graph replay.

Run after an A5 build with its output/lib and output in the library path:
  python3 -m blockrt.ops_test.test_grouped_matmul_fusion --device 0 --tokens 1
"""
import argparse
import os
import time

import torch
import torch_npu  # noqa: F401
from blockrt.runtime.tracer import DAGCapture
from blockrt.models.glm_5_2.moe import MoeFinalizeRouting


def make_inputs(tokens, experts, topk, hidden, intermediate, device, active_experts=None, skewed=False):
    torch.manual_seed(23)
    if active_experts is None:
        if skewed:
            raise ValueError("--skewed requires --active-experts")
        ids = torch.stack([torch.randperm(experts)[:topk] for _ in range(tokens)]).int()
    else:
        if not topk <= active_experts <= min(experts, tokens * topk):
            raise ValueError("active experts must be between topk and min(experts, tokens*topk)")
        pool = torch.randperm(experts)[:active_experts]
        if skewed and tokens > 1:
            # Concentrate repeated assignments without repeating an expert
            # within a token; every selected expert is still visited.
            extra = tokens * topk - active_experts
            hot, remainder = divmod(extra, tokens - 1)
            rows = [list(range(hot)) for _ in range(tokens)]
            next_expert = hot
            if remainder:
                for row in rows[:remainder + 1]:
                    row.append(next_expert)
                next_expert += 1
            for row in rows:
                while len(row) < topk:
                    row.append(next_expert)
                    next_expert += 1
            ordinal = torch.tensor(rows)
        else:
            ordinal = torch.arange(tokens * topk).reshape(tokens, topk) % active_experts
        ids = pool[ordinal].int()
    print(f"routing: tokens={tokens} active_experts={ids.unique().numel()} skewed={skewed}", flush=True)
    order = torch.argsort(ids.flatten(), stable=True)
    row_map = torch.empty(tokens * topk, dtype=torch.int32)
    row_map[order] = torch.arange(tokens * topk, dtype=torch.int32)
    row_map = row_map.reshape(tokens, topk).T.contiguous().flatten()
    counts = torch.bincount(ids.flatten().long(), minlength=experts)
    groups = counts.cumsum(0)
    active_ids = counts.nonzero().flatten().int()
    active = torch.zeros(experts + 1, dtype=torch.int32)
    active[0] = active_ids.numel()
    active[1:1 + active_ids.numel()] = active_ids
    m = tokens * topk

    def move(x):
        # Keep float8 transfer independent of NPU cast support.
        if x.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            return x.view(torch.uint8).to(device).view(x.dtype)
        return x.to(device)

    def weight(k, n):
        return move(torch.randint(0, 256, (experts, k // 64, n // 16, 16, 32), dtype=torch.uint8))

    def scale(shape, exponent):
        return move(torch.full(shape, exponent, dtype=torch.uint8).view(torch.float8_e8m0fnu))

    return dict(
        x=move((torch.randn(m, hidden) * 0.25).to(torch.float8_e4m3fn)),
        up_w=weight(hidden, 2 * intermediate), down_w=weight(intermediate, hidden),
        scale_a=scale((m, hidden // 64, 2), 127),
        up_scale=scale((experts, 2 * intermediate, hidden // 64, 2), 120),
        down_scale=scale((experts, hidden, intermediate // 64, 2), 120),
        groups=move(groups), active=move(active), row_map=move(row_map), ids=move(ids),
        weights=move(torch.softmax(torch.randn(tokens, topk), dim=-1)),
        skip=move(torch.randn(tokens, hidden, dtype=torch.bfloat16)),
    )


def capture(data, experts, device, fuse_up, fuse_down, dump=True,
            pipeline_depth=2, gate_n=256, down_n=0, repeats=1):
    os.environ["MK_GLM52_FUSED_GATEUP_UB"] = str(int(fuse_up))
    os.environ["MK_GLM52_DOWN_N_SPLIT"] = "1"
    finalize = MoeFinalizeRouting()
    with DAGCapture() as cap:
        dependency = data['active']
        for _ in range(repeats):
            gate, q, s, origin, ready = torch.ops.mk_ascendc.grouped_matmul_w4a8_swiglu_quant(
                data['x'], data['up_w'], data['groups'], data['scale_a'], data['up_scale'],
                data['active'], dependency, experts, 256)
            if fuse_up:
                cap._nodes[-1].attrs['dump_intermediates'] = int(dump)
                cap._nodes[-1].attrs['pipeline_depth'] = pipeline_depth
                cap._nodes[-1].attrs['fused_tile_n'] = gate_n
                width = data['up_w'].shape[2] * 8
                cap._nodes[-1].attrs['fused_tile_count'] = min(32, data['x'].shape[0] * ((width + gate_n - 1) // gate_n))
            if dump:
                for output in (gate, q, s, origin):
                    cap.retain_output(output)
            if fuse_down:
                down, y = torch.ops.mk_ascendc.grouped_matmul_w4a8_finalize(
                    q, data['down_w'], data['groups'], s, data['down_scale'], data['active'], ready,
                    data['row_map'], data['ids'], data['weights'], data['skip'], experts, 2.5)
                cap._nodes[-1].attrs['dump_intermediates'] = int(dump)
                cap._nodes[-1].attrs['pipeline_depth'] = pipeline_depth
                if down_n:
                    cap._nodes[-1].attrs['fused_tile_n'] = down_n
                    width = data['down_w'].shape[2] * 16
                    cap._nodes[-1].attrs['fused_tile_count'] = min(32, data['ids'].shape[0] * ((width + down_n - 1) // down_n))
            else:
                down, _ = torch.ops.mk_ascendc.grouped_matmul_w4a8(
                    q, data['down_w'], data['groups'], s, data['down_scale'], data['active'], ready,
                    experts, 256, False)
                if dump:
                    cap.retain_output(down)
                y = finalize(down, data['row_map'], data['ids'], data['weights'], skip1=data['skip'])
            cap.retain_output(y)
            if fuse_down and dump:
                cap.retain_output(down)
            # The dependency input is a 1-D ordering token; its values are
            # never read by GEMM. A view preserves the producer dependency.
            dependency = y.view(-1)
    graph = cap.build(device_id=device, num_experts=experts, skip_steps=2,
                      callback="libskip_inactive_callback.so")
    outputs = dict(gate=gate, quant=q, scale=s, origin=origin, down=down, y=y) if dump else dict(y=y)
    return graph, outputs


def snapshot(outputs):
    result = {}
    for key, value in outputs.items():
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            result[key] = value.view(torch.uint8).cpu().clone()
        else:
            result[key] = value.cpu().clone()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--tokens', type=int, default=1)
    parser.add_argument('--experts', type=int, default=16)
    parser.add_argument('--active-experts', type=int, default=None,
                        help='Generate exactly this many active experts')
    parser.add_argument('--skewed', action='store_true',
                        help='Concentrate repeated routes while preserving active-expert count')
    parser.add_argument('--hidden', type=int, default=6144)
    parser.add_argument('--intermediate', type=int, default=256)
    parser.add_argument('--topk', type=int, default=8)
    parser.add_argument('--replays', type=int, default=5)
    parser.add_argument('--benchmark', type=int, default=0)
    parser.add_argument('--pipeline-depth', type=int, choices=(1, 2), default=2)
    parser.add_argument('--gate-n', type=int, choices=(128, 256), default=256)
    parser.add_argument('--down-n', type=int, choices=(0, 128, 256, 512), default=0,
                        help='0 uses production shape-based tiling')
    parser.add_argument('--graph-batch', type=int, default=16,
                        help='Serial MoE blocks per MegaKernel DAG to amortize host launch cost')
    parser.add_argument('--vary-input', action='store_true',
                        help='Alternate activation signs to detect stale pipeline results on replay')
    parser.add_argument('--no-skip', action='store_true')
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    data = make_inputs(args.tokens, args.experts, args.topk, args.hidden,
                       args.intermediate, f'npu:{args.device}', args.active_experts, args.skewed)
    if args.no_skip:
        data['skip'] = None
    references = {}
    original_x = data['x'].view(torch.uint8).clone()
    for up, down in ((False, False), (True, False), (False, True), (True, True)):
        print(f'CAPTURE up={up} down={down}', flush=True)
        config = dict(pipeline_depth=args.pipeline_depth, gate_n=args.gate_n, down_n=args.down_n)
        graph, outputs = capture(data, args.experts, args.device, up, down, **config)
        for replay in range(args.replays):
            if args.vary_input:
                data['x'].view(torch.uint8).copy_(original_x)
                if replay % 2:
                    data['x'].view(torch.uint8).bitwise_xor_(128)
            graph.run()
            torch.npu.synchronize()
            values = snapshot(outputs)
            reference = references.setdefault(replay, values)
            for name, actual in values.items():
                expected = reference[name]
                mismatches = int((actual.view(torch.uint8) != expected.view(torch.uint8)).sum())
                maximum = float((actual.float() - expected.float()).abs().max())
                print(f'up={up} down={down} replay={replay} {name}: mismatches={mismatches} max_abs={maximum}', flush=True)
                if mismatches:
                    raise AssertionError(f'{name} differs from the established path')
        if args.benchmark:
            data['x'].view(torch.uint8).copy_(original_x)
            reference = references[0]
            graph, timed_outputs = capture(data, args.experts, args.device, up, down, dump=False, repeats=args.graph_batch, **config)
            for _ in range(5):
                graph.run()
            torch.npu.synchronize()
            assert torch.equal(snapshot(timed_outputs)['y'], reference['y']), 'non-dump graph output differs'
            start_event = torch.npu.Event(enable_timing=True)
            end_event = torch.npu.Event(enable_timing=True)
            start = time.perf_counter()
            start_event.record()
            for _ in range(args.benchmark):
                graph.run()
            end_event.record()
            torch.npu.synchronize()
            wall_elapsed = time.perf_counter() - start
            count = args.benchmark * args.graph_batch
            assert torch.equal(snapshot(timed_outputs)['y'], reference['y']), 'replayed non-dump output differs'
            print(f'up={up} down={down} device_us={start_event.elapsed_time(end_event)*1000/count:.2f} '
                  f'wall_us={wall_elapsed*1e6/count:.2f}', flush=True)
    if args.vary_input and args.replays > 1:
        assert not torch.equal(references[0]['gate'], references[1]['gate']), 'test input mutation was not observed'
    print('PASS: baseline, gate/up fusion, down/finalize fusion and combined replay', flush=True)


if __name__ == '__main__':
    main()
