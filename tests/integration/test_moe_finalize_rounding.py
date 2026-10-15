"""Check BF16 halfway rounding in the A3 MoE weighted reduction."""


def main():
    import ctypes
    import os
    from pathlib import Path

    import torch
    import torch_npu  # noqa: F401

    home = Path(os.environ["MEGA_KERNEL_HOME"])
    ctypes.CDLL(str(home / "lib/blockrt_ops.so"), mode=ctypes.RTLD_GLOBAL)
    import ascendmk_rt as rt

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "14")))
    hidden, experts, topk = 2048, 128, 8
    expanded = torch.zeros(experts, 1, hidden, dtype=torch.bfloat16)
    expanded[0, 0] = torch.tensor([1.0, 1.0078125, -1.0, -1.0078125]).repeat(hidden // 4)
    expanded[1, 0] = torch.tensor([1.0, 1.0, -1.0, -1.0]).repeat(hidden // 4) / 256
    expected = expanded[:topk].float().sum(0).to(torch.bfloat16)
    host = [
        expanded,
        torch.arange(topk, dtype=torch.int32),
        torch.zeros(1, hidden, dtype=torch.bfloat16),
        torch.empty(0, hidden, dtype=torch.bfloat16),
        torch.empty(0, hidden, dtype=torch.bfloat16),
        torch.ones(topk, dtype=torch.bfloat16),
        torch.arange(topk, dtype=torch.int32).view(1, topk),
        torch.zeros(64 * 1024, dtype=torch.int32),
        torch.empty(1, hidden, dtype=torch.bfloat16),
    ]
    device = [value.npu() for value in host]
    tensors = []
    for value in host:
        tensor = rt.TensorDesc()
        tensor.shape = list(value.shape)
        tensor.stride = list(value.stride())
        tensor.dtype = rt.DType.I32 if value.dtype == torch.int32 else rt.DType.BF16
        tensors.append(tensor)
    op = rt.SessionOpDesc()
    op.op_type = "moe_finalize_routing_v2"
    op.op_name = "halfway_rounding"
    op.inputIndices = list(range(8))
    op.inputShapes = [list(value.shape) for value in host[:8]]
    op.outputIndices = [8]
    op.set_attrs({"skip1_is_null": 0, "skip2_is_null": 1, "bias_is_null": 1})
    desc = rt.SessionDesc()
    desc.tensors = tensors
    desc.tensorNames = [f"tensor{i}" for i in range(len(host))]
    desc.tensorAddrs = [value.data_ptr() for value in device]
    desc.ops = [op]
    desc.megaKernelHome = str(home)
    desc.aicoreBlockDim = 24
    desc.aicpuBlockDim = 1
    for static in (True, False):
        desc.staticScheduling = static
        desc.callbackLibPath = "" if static else str(home / "libdefault_callback.so")
        session = rt.create_session(desc)
        session.build()
        torch.npu.synchronize()
        for replay in range(5):
            session.run(torch.npu.current_stream().npu_stream)
            torch.npu.synchronize()
            actual = device[-1].cpu()
            print(
                f"static={static} replay={replay} actual={actual[0, :4].tolist()} "
                f"expected={expected[0, :4].tolist()}",
                flush=True,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del session
    print("PASS: MoE BF16 halfway rounding, both scheduling modes")


if __name__ == "__main__":
    main()
