import torch
import torch.nn as nn
from blockrt.runtime.tracer import DAGCapture
import math

# ==========================================
# FP4 E2M1 查找表 (16个值)
# ==========================================
FP4_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=torch.float32)

# ==========================================
# FP8 E4M3 解码
# ==========================================
def fp8_e4m3_to_float(v):
    if v == 0 or v == 0x80:
        return 0.0
    sign = -1 if (v & 0x80) else 1
    exp = (v >> 3) & 0x0F
    mant = v & 0x07
    if exp == 0:
        val = (mant / 8.0) * (2.0 ** -6)
    elif exp == 15:
        val = float('inf') if mant == 0 else float('nan')
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return sign * val

# ==========================================
# E8M0 解码 (用于 scale)
# ==========================================
def e8m0_to_float(v):
    if v == 0:
        return 1.0
    exp = int(v) - 127
    scale = 2.0 ** exp
    if math.isnan(scale) or math.isinf(scale) or scale < 1e-20:
        scale = 1.0
    return scale

# ==========================================
# 量化到 FP8_E4M3
# ==========================================
def quantize_to_fp8_e4m3(value):
    best_code = 0
    best_dist = float('inf')
    for code in range(256):
        if (code & 0x7F) == 0x7F:
            continue
        fp8_val = fp8_e4m3_to_float(code)
        dist = abs(value - fp8_val)
        if dist < best_dist:
            best_dist = dist
            best_code = code
    return best_code

# ==========================================
# 数据生成函数 (只生成量化数据，不计算 Golden)
# ==========================================
def generate_data(M, K, N, num_groups, group_sizes):
    torch.manual_seed(42)
    
    K_BLK = 32
    N_BLK = 16
    K_blocks = K // K_BLK
    N_blocks = N // N_BLK
    
    # 1. 生成 FP32 原始数据
    x_fp32 = torch.randn(M, K, dtype=torch.float32) * 0.3
    w_fp32 = torch.randn(num_groups, N, K, dtype=torch.float32) * 0.3
    
    # 2. 量化 A: FP8_E4M3
    a_quant = torch.zeros(M, K, dtype=torch.uint8)
    a_scale = torch.zeros(M, K_blocks, dtype=torch.uint8)
    
    for m in range(M):
        for kb in range(K_blocks):
            max_abs = 0.0
            for kk in range(K_BLK):
                k_idx = kb * K_BLK + kk
                if k_idx < K:
                    val = abs(x_fp32[m, k_idx].item())
                    if val > max_abs:
                        max_abs = val
            
            exp = 0
            if max_abs > 1e-12:
                exp = int(math.floor(math.log2(max_abs))) - 8
                exp = max(-127, min(127, exp))
            scale = 2.0 ** exp
            if math.isnan(scale) or math.isinf(scale) or scale < 1e-20:
                scale = 1.0
                exp = 0
            a_scale[m, kb] = exp + 127
            
            for kk in range(K_BLK):
                k_idx = kb * K_BLK + kk
                if k_idx < K:
                    scaled = x_fp32[m, k_idx].item() / scale
                    a_quant[m, k_idx] = quantize_to_fp8_e4m3(scaled)
    
    # 3. 量化 B: FP4_E2M1
    b_packed = torch.zeros(num_groups, K_blocks, N_blocks, N_BLK, 16, dtype=torch.uint8)
    b_scale = torch.zeros(num_groups, N, K_blocks, dtype=torch.uint8)
    
    for g in range(num_groups):
        for n_idx in range(N):
            n_blk = n_idx // N_BLK
            n_inner = n_idx % N_BLK
            
            for kb in range(K_blocks):
                max_abs = 0.0
                for kk in range(K_BLK):
                    k_idx = kb * K_BLK + kk
                    if k_idx < K:
                        val = abs(w_fp32[g, n_idx, k_idx].item())
                        if val > max_abs:
                            max_abs = val
                
                exp = 0
                if max_abs > 1e-12:
                    exp = int(math.floor(math.log2(max_abs))) - 2
                    exp = max(-127, min(127, exp))
                scale = 2.0 ** exp
                if math.isnan(scale) or math.isinf(scale) or scale < 1e-20:
                    scale = 1.0
                    exp = 0
                b_scale[g, n_idx, kb] = exp + 127
                
                for kk in range(K_BLK):
                    k_idx = kb * K_BLK + kk
                    if k_idx < K:
                        val = w_fp32[g, n_idx, k_idx].item() / scale
                        diff = torch.abs(FP4_LUT - val)
                        fp4_idx = torch.argmin(diff).item()
                        
                        byte_col = kk // 2
                        nibble_pos = kk % 2
                        if nibble_pos == 0:
                            b_packed[g, kb, n_blk, n_inner, byte_col] = (b_packed[g, kb, n_blk, n_inner, byte_col] & 0xF0) | (fp4_idx & 0x0F)
                        else:
                            b_packed[g, kb, n_blk, n_inner, byte_col] = (b_packed[g, kb, n_blk, n_inner, byte_col] & 0x0F) | ((fp4_idx & 0x0F) << 4)
    
    group_list = torch.cumsum(torch.tensor(group_sizes, dtype=torch.int64), dim=0)
    active_ids = [idx for idx, size in enumerate(group_sizes) if size > 0]
    active_experts = torch.zeros(num_groups + 1, dtype=torch.int32)
    active_experts[0] = len(active_ids)
    active_experts[1:len(active_ids) + 1] = torch.tensor(active_ids, dtype=torch.int32)
    
    return {
        'x': a_quant,
        'w': b_packed,
        'group_list': group_list,
        'active_experts': active_experts,
        'x_scale': a_scale,
        'w_scale': b_scale,
        'M': M, 'K': K, 'N': N,
        'num_groups': num_groups,
        'K_blocks': K_blocks,
        'N_blocks': N_blocks,
    }

# ==========================================
# Module 封装
# ==========================================
class GroupedMatmulW4A8TestModule(nn.Module):
    def __init__(self, num_experts):
        super().__init__()
        self.num_experts = num_experts

    def forward(self, x, w, group_list, x_scale, w_scale, active_experts):
        return torch.ops.mk_ascendc.grouped_matmul_w4a8(
            x, w, group_list, x_scale, w_scale, active_experts, active_experts,
            self.num_experts, self.num_experts
        )

# ==========================================
# 单算子测试 Kernel 类
# ==========================================
class SingleOpTestKernel:
    def __init__(self, num_experts):
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model = GroupedMatmulW4A8TestModule(num_experts)

    def forward(self, x, w, group_list, x_scale, w_scale, active_experts):
        with DAGCapture() as cap:
            self.outs = self.model.forward(x, w, group_list, x_scale, w_scale, active_experts)
        graph = cap.build(device_id=self.device_id)
        graph.run()
        return self.outs

# ==========================================
# 精度校验
# ==========================================
if __name__ == "__main__":
    DEVICE_ID = 1
    torch.npu.set_device(DEVICE_ID)
    print(f"使用设备: NPU {DEVICE_ID}")
    
    # 大规模测试 (和 C++ 一致)
    M, K, N = 2048, 6144, 512
    num_groups = 256
    group_sizes = [8] * num_groups
    
    print(f"M={M}, K={K}, N={N}, num_groups={num_groups}")
    print(f"每个专家行数: {group_sizes[0]}")
    print("-" * 50)
    
    data = generate_data(M, K, N, num_groups, group_sizes)
    
    print(f"x shape: {data['x'].shape}")
    print(f"w shape: {data['w'].shape}")
    print(f"x_scale shape: {data['x_scale'].shape}")
    print(f"w_scale shape: {data['w_scale'].shape}")
    print("-" * 50)
    
    kernel = SingleOpTestKernel(num_experts=num_groups)
    
    x_npu = data['x'].to(torch.uint8).to(f"npu:{DEVICE_ID}")
    w_npu = data['w'].to(torch.uint8).to(f"npu:{DEVICE_ID}")
    group_list_npu = data['group_list'].to(torch.int64).to(f"npu:{DEVICE_ID}")
    active_experts_npu = data['active_experts'].to(f"npu:{DEVICE_ID}")
    x_scale_npu = data['x_scale'].to(torch.uint8).to(f"npu:{DEVICE_ID}")
    w_scale_npu = data['w_scale'].to(torch.uint8).to(f"npu:{DEVICE_ID}")
    
    try:
        npu_y = kernel.forward(
            x_npu, w_npu, group_list_npu, x_scale_npu, w_scale_npu,
            active_experts_npu)
        torch.npu.synchronize()
        print("✅ NPU 执行成功")
        print(f"\nnpu_y shape: {npu_y.shape}")
        print(f"npu_y dtype: {npu_y.dtype}")
        
        # 打印一些统计信息
        npu_flat = npu_y.cpu().float().flatten()
        print(f"\nNPU 输出统计:")
        print(f"  元素数: {npu_flat.numel()}")
        print(f"  均值: {npu_flat.mean().item():.6f}")
        print(f"  标准差: {npu_flat.std().item():.6f}")
        print(f"  最小值: {npu_flat.min().item():.6f}")
        print(f"  最大值: {npu_flat.max().item():.6f}")
        print(f"  有 NaN: {torch.isnan(npu_flat).any().item()}")
        print(f"  有 Inf: {torch.isinf(npu_flat).any().item()}")
        
        # 打印前 10 个值
        print("\n📋 [前 10 个数值]:")
        for i in range(min(10, npu_flat.numel())):
            print(f"  位置 [{i:>3}]: {npu_flat[i].item():.6f}")
        
    except Exception as e:
        print(f"❌ NPU 执行失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
