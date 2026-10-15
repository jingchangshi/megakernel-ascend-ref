"""A3/A5 Session accuracy test; run inside the configured container."""


def main():
    import ctypes
    import gc
    import os
    from pathlib import Path
    import faulthandler

    faulthandler.enable()
    faulthandler.dump_traceback_later(60)

    import torch
    import torch_npu  # noqa: F401

    home = Path(os.environ["MEGA_KERNEL_HOME"])
    ctypes.CDLL(str(home / "lib/blockrt_ops.so"), mode=ctypes.RTLD_GLOBAL)
    import ascendmk_rt as rt
    from blockrt.runtime import _get_aicore_count

    device = int(os.environ.get("DEVICE_ID", "14"))
    torch.npu.set_device(device)
    torch.set_num_threads(4)
    shape = (189, 6144)
    a, b, residual = [
        torch.empty(shape, dtype=torch.bfloat16, device="npu") for _ in range(3)
    ]
    gamma = torch.empty(shape[1], dtype=torch.bfloat16, device="npu")
    output = torch.empty_like(a)
    shapes = [
        shape,
        shape,
        (shape[1],),
        shape,
        shape,
        (shape[0], 1),
        shape,
        shape,
        shape,
        (shape[0], 1),
    ]
    tensors = []
    for i, dims in enumerate(shapes):
        tensor = rt.TensorDesc()
        tensor.shape = list(dims)
        tensor.stride = [dims[1], 1] if len(dims) == 2 else [1]
        tensor.dtype = rt.DType.F32 if i in (5, 9) else rt.DType.BF16
        tensors.append(tensor)
    ops = []
    for inputs, outputs in [([0, 1, 2], [3, 4, 5]), ([3, 6, 2], [7, 8, 9])]:
        op = rt.SessionOpDesc()
        op.op_type = "add_rms_norm"
        op.op_name = "norm" + str(len(ops))
        op.inputIndices = inputs
        op.inputShapes = [list(shapes[i]) for i in inputs]
        op.outputIndices = outputs
        op.set_attrs({"epsilon": 1e-5})
        ops.append(op)


    def norm(x, y, weight):
        added = x.float() + y.float()
        return (
            added
            * torch.rsqrt(added.square().mean(-1, keepdim=True) + 1e-5)
            * weight.float()
        ).to(torch.bfloat16)


    for static in (True, False):
        desc = rt.SessionDesc()
        desc.tensors = tensors
        desc.tensorNames = ["tensor" + str(i) for i in range(len(tensors))]
        desc.tensorAddrs = [
            a.data_ptr(),
            b.data_ptr(),
            gamma.data_ptr(),
            0,
            0,
            0,
            residual.data_ptr(),
            output.data_ptr(),
            0,
            0,
        ]
        desc.ops = ops
        desc.megaKernelHome = str(home)
        desc.callbackLibPath = "" if static else str(home / "libdefault_callback.so")
        desc.aicoreBlockDim = _get_aicore_count(device)
        desc.aicpuBlockDim = 1
        desc.staticScheduling = static
        session = rt.create_session(desc)
        print(f"Building Python Session static={static}", flush=True)
        session.build()
        print("Session built", flush=True)
        for replay in range(20):
            if static and replay == 10:
                session.build()
            a.uniform_(0.1, 2.0)
            b.uniform_(0.1, 2.0)
            residual.uniform_(0.1, 1.0)
            gamma.uniform_(0.5, 1.5)
            # Use an independent CPU reference so accuracy checking adds no NPU
            # kernels to the stream being tested. Copies also finish input writes.
            hostA, hostB, hostResidual, hostGamma = [
                x.cpu() for x in (a, b, residual, gamma)
            ]
            reference = norm(norm(hostA, hostB, hostGamma), hostResidual, hostGamma)
            if static and replay in (0, 10):
                output.zero_()
                torch.npu.synchronize()
                tuning = session._warmup_static(torch.npu.current_stream().npu_stream)
                assert (
                    tuning["samples"] == 3
                    and tuning["baseline_ms"] > 0
                    and tuning["candidate_ms"] > 0
                )
                torch.testing.assert_close(output.cpu(), reference, rtol=0.02, atol=0.02)
                # A repeated warmup on the cached Session must not execute again.
                output.zero_()
                torch.npu.synchronize()
                assert (
                    session._warmup_static(torch.npu.current_stream().npu_stream) == tuning
                )
                assert output.cpu().count_nonzero().item() == 0
            session.run(torch.npu.current_stream().npu_stream)
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), reference, rtol=0.02, atol=0.02)
        del session
        gc.collect()
        print(
            f"PASS: Python Session {'static' if static else 'dynamic'} 20 replays vs torch"
        )

    desc.staticScheduling = True
    for experts, callback in [(1, ""), (0, "libcustom_callback.so")]:
        desc.numExperts = experts
        desc.callbackLibPath = callback
        try:
            rt.create_session(desc).build()
        except ValueError:
            continue
        raise AssertionError("Static Session accepted a dynamic callback")
    print("PASS: static callback restrictions")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
