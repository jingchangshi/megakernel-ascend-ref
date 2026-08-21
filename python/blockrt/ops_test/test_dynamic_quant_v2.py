import argparse
import torch
import torch.nn as nn
import torch_npu
from blockrt.runtime.tracer import DAGCapture

# 使用指南
# python test_dynamic_quant_v2.py --rows 256 --cols 3072
# python test_dynamic_quant_v2.py  (使用默认 TEST_CASES)


# ==========================================
# Golden 实现
# ==========================================
def torch_dynamic_quant_v2_golden(x: torch.Tensor):
    """FP8 E4M3 dynamic quantization with per-row scale and offset.

    y = clamp(round((x - offset) / scale), -448, 448)  as FP8_E4M3
    scale  = (max - min) / (2 * 448)
    offset = (max + min) / 2
    """
    x_fp32 = x.float()
    row_max = x_fp32.amax(dim=-1, keepdim=True)
    row_min = x_fp32.amin(dim=-1, keepdim=True)

    # FP8_E4M3 range: [-448, 448]
    fp8_max = 448.0
    scale = (row_max - row_min) / (2.0 * fp8_max)
    # avoid zero scale
    scale = scale.clamp(min=1e-8)
    offset = fp8_max - row_max / scale

    # quantize
    y_fp32 = (x_fp32 / scale + offset).clamp(-fp8_max, fp8_max)
    y_fp8 = y_fp32.to(torch.float8_e4m3fn)

    scale = scale.squeeze(-1)  # (rows,)
    offset = offset.squeeze(-1)  # (rows,)
    return y_fp8, scale, offset


# ==========================================
# Module 封装
# ==========================================
class DynamicQuantV2TestModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        y, scale, offset = torch.ops.mk_ascendc.dynamic_quant_v2(x)
        return y, scale, offset


# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = DynamicQuantV2TestModule()

    def forward(self, x: torch.Tensor):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x)

        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


# ==========================================
# 精度校验
# ==========================================
# dynamic_quant_v2: BF16 x -> (FP8 y, FP32 scale, FP32 offset)
# x shape: [rows, cols]
TEST_CASES = [
    # (rows, cols)
    (256,  3072),   # typical hidden
    # (4,    6144),   # low batch
    # (1,    128),    # single row small
    # (8192, 128),    # large rows
]


def run_single_test(rows, cols, dtype=torch.bfloat16):
    kernel = SingleOpTestKernel()

    x_input = torch.randn(rows, cols, dtype=dtype, device="npu")
    x_golden = x_input.clone()

    npu_y, npu_scale, npu_offset = kernel.forward(x_input)
    golden_y, golden_scale, golden_offset = torch_dynamic_quant_v2_golden(x_golden)

    print(f"  Shape: x=[{rows},{cols}]")
    print(f"  Output: y={npu_y.shape}({npu_y.dtype}), scale={npu_scale.shape}, offset={npu_offset.shape}")

    # --- scale 对比 ---
    scale_diff = torch.max(torch.abs(npu_scale.float() - golden_scale.float())).item()
    print(f"  scale 最大绝对误差: {scale_diff}")

    # --- offset 对比 ---
    offset_diff = torch.max(torch.abs(npu_offset.float() - golden_offset.float())).item()
    print(f"  offset 最大绝对误差: {offset_diff}")

    # --- y 对比 (FP8, 转 FP32 比较) ---
    y_npu_fp32 = npu_y.float()
    y_golden_fp32 = golden_y.float()
    max_diff = torch.max(torch.abs(y_npu_fp32 - y_golden_fp32)).item()
    print(f"  y 最大绝对误差 (Max Abs Diff): {max_diff}")

    # 前5个 y 值对比
    flat_npu = y_npu_fp32.flatten()
    flat_golden = y_golden_fp32.flatten()
    for i in range(min(5, flat_npu.numel())):
        val_npu = flat_npu[i].item()
        val_golden = flat_golden[i].item()
        abs_diff = abs(val_npu - val_golden)
        print(f"    y[{i}]: NPU = {val_npu:<10.4f} |  Golden = {val_golden:<10.4f} | 绝对误差 = {abs_diff:.4f}")

    # FP8 quantization tolerance: rtol=5e-2, atol=1.0
    y_pass = torch.allclose(y_npu_fp32, y_golden_fp32, rtol=5e-2, atol=1.0)
    scale_pass = torch.allclose(npu_scale.float(), golden_scale.float(), rtol=1e-2, atol=1e-3)
    offset_pass = torch.allclose(npu_offset.float(), golden_offset.float(), rtol=1e-2, atol=1e-3)

    # 打印未通过项的错误详情
    if not y_pass:
        y_diff = (y_npu_fp32 - y_golden_fp32).abs()
        indices = y_diff.argsort(descending=True).flatten()
        print(f"  [y FAIL] 前10个最大误差:")
        for k in range(min(10, indices.numel())):
            idx = indices[k].item()
            print(f"    y[{idx}]: NPU={flat_npu[idx].item():.4f}, Golden={flat_golden[idx].item():.4f}, diff={flat_npu[idx].item()-flat_golden[idx].item():.4f}")

    if not scale_pass:
        s_diff = (npu_scale.float() - golden_scale.float()).abs()
        indices = s_diff.argsort(descending=True).flatten()
        print(f"  [scale FAIL] 前10个最大误差:")
        for k in range(min(10, indices.numel())):
            idx = indices[k].item()
            print(f"    scale[{idx}]: NPU={npu_scale[idx].item():.6f}, Golden={golden_scale[idx].item():.6f}, diff={npu_scale[idx].item()-golden_scale[idx].item():.6f}")

    if not offset_pass:
        o_diff = (npu_offset.float() - golden_offset.float()).abs()
        indices = o_diff.argsort(descending=True).flatten()
        print(f"  [offset FAIL] 前10个最大误差:")
        for k in range(min(10, indices.numel())):
            idx = indices[k].item()
            print(f"    offset[{idx}]: NPU={npu_offset[idx].item():.6f}, Golden={golden_offset[idx].item():.6f}, diff={npu_offset[idx].item()-golden_offset[idx].item():.6f}")

    return y_pass and scale_pass and offset_pass


def parse_args():
    parser = argparse.ArgumentParser(description="Dynamic quant v2 operator test")
    parser.add_argument("--rows", type=int, help="Number of rows (batch/tokens)")
    parser.add_argument("--cols", type=int, help="Number of cols (hidden dim)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.npu.set_device(0)

    if args.rows is not None or args.cols is not None:
        rows_val = args.rows if args.rows is not None else 256
        cols_val = args.cols if args.cols is not None else 3072
        test_cases = [(rows_val, cols_val)]
    else:
        test_cases = TEST_CASES

    all_pass = True
    for rows, cols in test_cases:
        print(f"\n{'='*60}")
        print(f"Test case: rows={rows}, cols={cols}, dtype=BF16")
        print(f"{'='*60}")
        try:
            passed = run_single_test(rows, cols)
            if passed:
                print(f"  Result: PASS")
            else:
                print(f"  Result: FAILED")
                all_pass = False
        except Exception as e:
            print(f"  Result: ERROR - {e}")
            import traceback
            traceback.print_exc()
            all_pass = False
            try:
                torch.npu.synchronize()
            except Exception:
                pass

    print(f"\n{'#'*60}")
    if all_pass:
        print("All test cases PASSED!")
    else:
        print("Some test cases FAILED!")
    print(f"{'#'*60}")