import torch
import torch.nn as nn
import struct
from blockrt.runtime.tracer import DAGCapture

def torch_rms_norm_rope_scatter_golden(x, gamma, sin, cos, kv_kr_cache, cache_index, eps=1e-5):
    """
    内存布局 (d_tile=656 字节):
    - [0:512]     : FP8 RMS Norm 结果 (512 字节)
    - [512:640]   : BF16 RoPE 结果 (64个BF16 = 128 字节)
    - [640:656]   : FP32 Scale 信息 (4个float32，每个对应128个FP8元素，共16字节)
    """
    row, hidden_size = x.shape
    rms_head_size = 512
    rope_head_size = 64
    tile_size = 128
    d_tile = 656
    
    # 1. RMSNorm (前512维)
    x_rms = x[:, :rms_head_size]  # [1, 512]
    variance = x_rms.pow(2).mean(-1, keepdim=True)
    x_rms_norm = x_rms * torch.rsqrt(variance + eps)
    x_rms_norm = x_rms_norm * gamma.float()  # gamma shape: [512]
    
    # 2. RoPE (后64维) - 标准配对旋转
    x_rope = x[:, rms_head_size:]  # [1, 64]
    x_rope_pairs = x_rope.reshape(row, -1, 2)  # [1, 32, 2]
    
    cos_even = cos.float()[0::2]  # [32]
    sin_even = sin.float()[0::2]  # [32]
    
    x1 = x_rope_pairs[..., 0]  # [1, 32]
    x2 = x_rope_pairs[..., 1]  # [1, 32]
    
    new_x1 = x1 * cos_even - x2 * sin_even
    new_x2 = x1 * sin_even + x2 * cos_even
    
    x_rotated = torch.stack([new_x1, new_x2], dim=-1).reshape(row, rope_head_size)  # [1, 64]
    
    # 3. 构建输出 (字节级别)
    result = kv_kr_cache.clone()
    result_uint8 = result.view(torch.uint8)
    
    # === FP8 量化并写入 scale ===
    x_norm_flat = x_rms_norm.flatten()  # [512]
    
    for tile_idx in range(4):  # 512/128 = 4 tiles
        start = tile_idx * tile_size
        end = start + tile_size
        tile_data = x_norm_flat[start:end]  # [128]
        
        # 计算 scale (使用 max abs)
        scale_val = tile_data.abs().max().item()
        if scale_val < 1e-8:
            scale_val = 1.0
        
        # 量化到 [-1, 1] 然后转 FP8
        tile_normalized = (tile_data / scale_val).clamp(-1.0, 1.0)
        tile_fp8 = tile_normalized.to(torch.float8_e4m3fn)
        
        # 写入 FP8 数据
        result_uint8[start:end] = tile_fp8.view(torch.uint8)
        
        # 写入 scale (float32, 4字节) 到 640+tile_idx*4
        scale_offset = 640 + tile_idx * 4
        scale_bytes = list(struct.pack('f', scale_val))
        for k, byte_val in enumerate(scale_bytes):
            result_uint8[scale_offset + k] = byte_val
    
    # === BF16 写入 ===
    rope_bf16 = x_rotated.flatten().to(torch.bfloat16)  # [64]
    rope_bytes = rope_bf16.view(torch.uint8)  # [128] 字节
    result_uint8[512:640] = rope_bytes
    
    return result


def dequant_and_compare(npu_result, golden_result):
    """按照 C++ dequant 逻辑反量化并比较"""
    
    def dequant_helper(data_uint8):
        # FP8 部分 + scale 反量化
        fp8_raw = data_uint8[0:512].view(torch.float8_e4m3fn).float()
        
        scales = []
        for i in range(4):
            scale_bytes = bytes(data_uint8[640+i*4:640+(i+1)*4].tolist())
            scale_val = struct.unpack('f', scale_bytes)[0]
            scales.append(scale_val)
        
        dequant_fp8 = torch.zeros(512)
        for i in range(4):
            start = i * 128
            end = start + 128
            dequant_fp8[start:end] = fp8_raw[start:end] * scales[i]
        
        # BF16 部分
        bf16_data = data_uint8[512:640].view(torch.bfloat16).float()
        
        return torch.cat([dequant_fp8, bf16_data])
    
    npu_dequant = dequant_helper(npu_result.view(torch.uint8))
    golden_dequant = dequant_helper(golden_result.view(torch.uint8))
    
    diff = (npu_dequant - golden_dequant).abs()
    
    return {
        'max_diff': diff.max().item(),
        'mean_diff': diff.mean().item(),
        'fp8_max_diff': diff[:512].max().item(),
        'bf16_max_diff': diff[512:].max().item(),
        'npu_dequant': npu_dequant,
        'golden_dequant': golden_dequant,
        'diff': diff
    }


class RmsNormRopeScatterTestModule(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x, gamma, sin, cos, kv_kr_cache, cache_index):
        return torch.ops.mk_ascendc.rms_norm_rope_scatter(
            x, gamma, sin, cos, kv_kr_cache, cache_index, self.eps
        )


class SingleOpTestKernel:
    def __init__(self, device_id=0):
        self.outs = None
        self.device_id = device_id
        self.model = RmsNormRopeScatterTestModule()

    def forward(self, x, gamma, sin, cos, kv_kr_cache, cache_index):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, gamma, sin, cos, kv_kr_cache, cache_index)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs


if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    torch.manual_seed(42)
    
    print(f"使用设备: NPU {DEVICE_ID}")
    print("=" * 60)
    
    row = 1
    rms_head_size = 512
    rope_head_size = 64
    hidden_size = rms_head_size + rope_head_size  # 576
    d_tile = 656
    eps = 1e-5
    
    # ===== 准备输入数据 =====
    x = torch.randn(row, hidden_size, dtype=torch.float32, device=f"npu:{DEVICE_ID}")
    gamma = torch.randn(rms_head_size, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    sin = torch.randn(rope_head_size, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    cos = torch.randn(rope_head_size, dtype=torch.bfloat16, device=f"npu:{DEVICE_ID}")
    kv_kr_cache = torch.zeros(d_tile, dtype=torch.float8_e4m3fn, device=f"npu:{DEVICE_ID}")
    cache_index = torch.tensor([0], dtype=torch.int64, device=f"npu:{DEVICE_ID}")
    
    # 打印输入信息
    print("\n=== 输入数据 ===")
    print(f"x shape: {x.shape}, dtype: {x.dtype}")
    print(f"x 前10值: {x.cpu().flatten()[:10]}")
    print(f"gamma shape: {gamma.shape}, dtype: {gamma.dtype}")
    print(f"gamma 前10值: {gamma.cpu().flatten()[:10]}")
    print(f"sin 前10值: {sin.cpu().flatten()[:10]}")
    print(f"cos 前10值: {cos.cpu().flatten()[:10]}")
    print(f"cache_index: {cache_index.cpu().item()}")
    
    # ===== NPU 执行 =====
    print("\n=== NPU 执行 ===")
    kernel = SingleOpTestKernel(device_id=DEVICE_ID)
    
    try:
        npu_y = kernel.forward(x, gamma, sin, cos, kv_kr_cache, cache_index)
        torch.npu.synchronize()
        print("NPU 执行成功!")
    except Exception as e:
        print(f"NPU 执行失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # ===== CPU Golden 计算 =====
    print("\n=== CPU Golden 计算 ===")
    x_cpu = x.cpu().clone()
    gamma_cpu = gamma.cpu().clone()
    sin_cpu = sin.cpu().clone()
    cos_cpu = cos.cpu().clone()
    kv_kr_cache_cpu = kv_kr_cache.cpu().clone()
    
    golden_y = torch_rms_norm_rope_scatter_golden(
        x_cpu, gamma_cpu, sin_cpu, cos_cpu,
        kv_kr_cache_cpu, cache_index.cpu(), eps
    )
    print("Golden 计算完成!")
    
    # ===== Dump 原始数据 =====
    npu_cpu = npu_y.cpu()
    golden_cpu = golden_y
    
    print("\n=== NPU 原始输出 (前100字节) ===")
    npu_bytes = npu_cpu.view(torch.uint8)
    print(' '.join(f'{b:02x}' for b in npu_bytes[:100].numpy()))
    
    print("\n=== Golden 原始输出 (前100字节) ===")
    golden_bytes = golden_cpu.view(torch.uint8)
    print(' '.join(f'{b:02x}' for b in golden_bytes[:100].numpy()))
    
    # ===== 分区域分析 =====
    print("\n=== 分区域分析 ===")
    
    # FP8 区域
    npu_fp8_raw = npu_cpu[:512]
    golden_fp8_raw = golden_cpu[:512]
    fp8_byte_diff = (npu_bytes[:512] != golden_bytes[:512]).sum().item()
    
    print(f"\nFP8 区域 [0:512]:")
    print(f"  NPU 非零元素: {(npu_fp8_raw.view(torch.uint8) != 0).sum().item()}")
    print(f"  Golden 非零元素: {(golden_fp8_raw.view(torch.uint8) != 0).sum().item()}")
    print(f"  字节不匹配数: {fp8_byte_diff}/512")
    print(f"  NPU 前10值 (as float): {npu_fp8_raw.float()[:10]}")
    print(f"  Golden 前10值 (as float): {golden_fp8_raw.float()[:10]}")
    
    # BF16 区域
    npu_bf16_bytes = npu_bytes[512:640]
    golden_bf16_bytes = golden_bytes[512:640]
    bf16_byte_diff = (npu_bf16_bytes != golden_bf16_bytes).sum().item()
    
    print(f"\nBF16 区域 [512:640]:")
    print(f"  NPU 非零字节: {(npu_bf16_bytes != 0).sum().item()}")
    print(f"  Golden 非零字节: {(golden_bf16_bytes != 0).sum().item()}")
    print(f"  字节不匹配数: {bf16_byte_diff}/128")
    
    npu_bf16_vals = npu_bf16_bytes.view(torch.bfloat16).float()
    golden_bf16_vals = golden_bf16_bytes.view(torch.bfloat16).float()
    print(f"  NPU BF16 前10值: {npu_bf16_vals[:10]}")
    print(f"  Golden BF16 前10值: {golden_bf16_vals[:10]}")
    
    # Scale 区域
    npu_scale_bytes = npu_bytes[640:656]
    golden_scale_bytes = golden_bytes[640:656]
    scale_byte_diff = (npu_scale_bytes != golden_scale_bytes).sum().item()
    
    print(f"\nScale 区域 [640:656]:")
    print(f"  NPU 原始字节: {' '.join(f'{b:02x}' for b in npu_scale_bytes.numpy())}")
    print(f"  Golden 原始字节: {' '.join(f'{b:02x}' for b in golden_scale_bytes.numpy())}")
    print(f"  字节不匹配数: {scale_byte_diff}/16")
    
    # 解析 scales 为 float32
    npu_scales = []
    golden_scales = []
    for i in range(4):
        npu_scale = struct.unpack('f', bytes(npu_scale_bytes[i*4:(i+1)*4].tolist()))[0]
        golden_scale = struct.unpack('f', bytes(golden_scale_bytes[i*4:(i+1)*4].tolist()))[0]
        npu_scales.append(npu_scale)
        golden_scales.append(golden_scale)
    
    print(f"  NPU scales (float32): {npu_scales}")
    print(f"  Golden scales (float32): {golden_scales}")
    
    # ===== 反量化比较 =====
    print("\n=== 反量化比较 ===")
    result = dequant_and_compare(npu_cpu, golden_cpu)
    
    print(f"FP8 部分最大误差: {result['fp8_max_diff']:.6f}")
    print(f"BF16 部分最大误差: {result['bf16_max_diff']:.6f}")
    print(f"总体最大误差: {result['max_diff']:.6f}")
    print(f"总体平均误差: {result['mean_diff']:.6f}")
    
    # 打印前20个元素对比
    print("\n=== 前20个元素对比 (反量化后) ===")
    print(f"{'Index':<6} {'NPU':<14} {'Golden':<14} {'Diff':<14}")
    print("-" * 48)
    for i in range(20):
        n = result['npu_dequant'][i].item()
        g = result['golden_dequant'][i].item()
        d = result['diff'][i].item()
        print(f"{i:<6} {n:<14.8f} {g:<14.8f} {d:<14.8f}")
    
    # 最终判断
    print("\n" + "=" * 60)
    if result['max_diff'] < 0.15:
        print(f"✅ TEST PASSED! (最大误差: {result['max_diff']:.6f})")
    else:
        print(f"❌ TEST FAILED! (最大误差: {result['max_diff']:.6f})")
        
        # 分析失败原因
        if fp8_byte_diff > 0 and scale_byte_diff > 0:
            print("\n可能原因: FP8 量化策略不同 (scale 计算方式)")
        elif npu_bf16_bytes.sum() == 0:
            print("\n可能原因: NPU 输出全零，输入可能没有正确传递")
        elif fp8_byte_diff > 0:
            print("\n可能原因: FP8 数据不匹配但 scales 可能相同")