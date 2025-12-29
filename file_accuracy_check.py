import os
import torch
import numpy as np
import struct
import argparse

def read_pt_file(pt_path):
    """
    读取PyTorch的.pt文件（兼容PyTorch 2.6+ weights_only限制），返回张量并打印关键信息
    :param pt_path: .pt文件路径
    :return: 解析后的张量（统一维度为1D）
    """
    print("="*60)
    print(f"【读取 .pt 文件】: {pt_path}")
    print("="*60)
    
    # 检查文件是否存在
    if not os.path.exists(pt_path):
        print(f"错误：文件 {pt_path} 不存在！")
        return None
    
    try:
        # 关键修复：添加getattr到安全全局对象列表（兼容PyTorch 2.6+）
        import torch.serialization
        torch.serialization.add_safe_globals([getattr])
        
        # 加载.pt文件（保留weights_only=True，更安全）
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        tensor = None
        
        # 分场景解析
        if isinstance(data, torch.Tensor):
            tensor = data
            print(f"原始数据类型: PyTorch Tensor")
            print(f"原始形状: {tensor.shape}")
            print(f"原始数据类型: {tensor.dtype}")
        
        elif isinstance(data, dict):
            # 取第一个张量（适配权重字典场景）
            first_key = list(data.keys())[0]
            tensor = data[first_key]
            print(f"从权重字典中提取第一个张量: {first_key}")
            print(f"原始形状: {tensor.shape}")
            print(f"原始数据类型: {tensor.dtype}")
        
        elif isinstance(data, list):
            # 取第一个张量（适配列表场景）
            tensor = data[0]
            print(f"从张量列表中提取第一个张量")
            print(f"原始形状: {tensor.shape}")
            print(f"原始数据类型: {tensor.dtype}")
        
        if tensor is None:
            print(f"错误：未提取到有效张量！")
            return None
        
        # 统一维度为1D（适配[1,2048] -> [2048]）
        tensor_1d = tensor.flatten()
        print(f"统一维度后形状: {tensor_1d.shape}")
        
        # 打印基础信息
        # 兼容bf16/其他类型的数值显示
        if tensor_1d.dtype in [torch.bfloat16, torch.float16]:
            min_val = tensor_1d.min().to(torch.float32).item()
            max_val = tensor_1d.max().to(torch.float32).item()
            mean_val = tensor_1d.mean().to(torch.float32).item()
            top10_vals = tensor_1d[:129].to(torch.float32)
        else:
            min_val = tensor_1d.min().item()
            max_val = tensor_1d.max().item()
            mean_val = tensor_1d.mean().item()
            top10_vals = tensor_1d[2048:]
        
        print(f"数据范围: min={min_val:.6f}, max={max_val:.6f}, mean={mean_val:.6f}")
        print(f"前200个元素: {top10_vals}, 长度:{len(top10_vals)}")
        
        return tensor_1d
    
    except Exception as e:
        # 降级方案：若添加安全全局对象仍失败，关闭weights_only（仅可信文件）
        print(f"首次加载失败: {str(e)}")
        print("尝试降级方案：关闭weights_only=True（仅适用于可信文件）")
        try:
            data = torch.load(pt_path, map_location="cpu", weights_only=False)
            tensor = None
            if isinstance(data, torch.Tensor):
                tensor = data
            elif isinstance(data, dict):
                tensor = data[list(data.keys())[0]]
            elif isinstance(data, list):
                tensor = data[0]
            if tensor is None:
                print("降级方案仍未提取到张量！")
                return None
            tensor_1d = tensor.flatten()
            return tensor_1d
        except Exception as e2:
            print(f"降级方案也失败: {str(e2)}")
            return None

def read_bin_file(bin_path, dtype=torch.bfloat16, shape=None):
    """
    读取.bin二进制文件（适配torch.bfloat16），返回张量并打印关键信息
    :param bin_path: .bin文件路径
    :param dtype: 预设数据类型（默认torch.bfloat16）
    :param shape: 预设形状（None则自动推导）
    :return: 解析后的1D张量
    """
    print("\n" + "="*60)
    print(f"【读取 .bin 文件】: {bin_path}")
    print("="*60)
    
    # 检查文件是否存在
    if not os.path.exists(bin_path):
        print(f"错误：文件 {bin_path} 不存在！")
        return None
    
    try:
        file_size = os.path.getsize(bin_path)
        print(f"文件大小: {file_size} 字节")
        tensor = None
        
        # 处理bf16类型（核心）
        if dtype == torch.bfloat16:
            elem_size = 2
            if file_size % elem_size != 0:
                print(f"警告：文件大小({file_size}字节)不是bf16(2字节)的整数倍！")
                return None
            
            # 读取并转换为bf16张量
            with open(bin_path, "rb") as f:
                np_data = np.fromfile(f, dtype=np.uint16)
            int16_data = np_data.view(np.int16)
            tensor = torch.from_numpy(int16_data).view(torch.bfloat16)
            
            # 形状适配
            if shape is not None:
                expected_elem = np.prod(shape)
                if expected_elem != len(tensor):
                    print(f"警告：指定形状{shape}元素数({expected_elem})与文件元素数({len(tensor)})不匹配！")
                else:
                    tensor = tensor.reshape(shape)
        
        # 兼容其他数据类型
        else:
            dtype_np = {
                torch.float32: np.float32,
                torch.float16: np.float16,
                torch.int32: np.int32
            }.get(dtype, np.float32)
            elem_size = np.dtype(dtype_np).itemsize
            
            if shape is not None:
                num_elements = np.prod(shape)
                expected_size = num_elements * elem_size
                if file_size != expected_size:
                    print(f"警告：文件大小与预期不匹配！")
                    return None
                
                with open(bin_path, "rb") as f:
                    np_data = np.fromfile(f, dtype=dtype_np, count=num_elements)
                tensor = torch.from_numpy(np_data).reshape(shape)
            else:
                # 自动推导类型
                dtype_candidates = [np.float32, np.float16, np.int32, np.int16]
                for try_dtype in dtype_candidates:
                    dtype_size = np.dtype(try_dtype).itemsize
                    if file_size % dtype_size == 0:
                        num_elements = file_size // dtype_size
                        with open(bin_path, "rb") as f:
                            np_data = np.fromfile(f, dtype=try_dtype, count=num_elements)
                        tensor = torch.from_numpy(np_data)
                        print(f"自动匹配数据类型: {try_dtype}")
                        break
        
        if tensor is None:
            print(f"无法解析.bin文件！")
            return None
        
        # 统一为1D张量（适配[2048]）
        tensor_1d = tensor.flatten()
        print(f"原始形状: {tensor.shape}")
        print(f"统一维度后形状: {tensor_1d.shape}")
        print(f"数据类型: {tensor_1d.dtype}")
        
        # 打印数值信息（兼容低精度类型）
        if tensor_1d.dtype in [torch.bfloat16, torch.float16]:
            min_val = tensor_1d.min().to(torch.float32).item()
            max_val = tensor_1d.max().to(torch.float32).item()
            mean_val = tensor_1d.mean().to(torch.float32).item()
            top10_vals = tensor_1d[:129].to(torch.float32)
        else:
            min_val = tensor_1d.min().item()
            max_val = tensor_1d.max().item()
            mean_val = tensor_1d.mean().item()
            top10_vals = tensor_1d[2048:]
        
        print(f"数据范围: min={min_val:.6f}, max={max_val:.6f}, mean={mean_val:.6f}")
        print(f"前129个元素: {top10_vals}")
        
        return tensor_1d
    
    except Exception as e:
        print(f"读取失败: {str(e)}")
        return None

def compare_tensors(pt_tensor, bin_tensor):
    """
    对比两个1D张量（pt_tensor: [2048], bin_tensor: [2048]）
    :param pt_tensor: .pt文件的1D张量
    :param bin_tensor: .bin文件的1D张量
    """
    print("\n" + "="*80)
    print("【张量对比结果】")
    print("="*80)
    
    # 前置校验
    if pt_tensor is None or bin_tensor is None:
        print("错误：待对比的张量为空！")
        return
    
    # 形状校验
    if len(pt_tensor) != len(bin_tensor):
        print(f"警告：张量长度不匹配！PT张量长度={len(pt_tensor)}, BIN张量长度={len(bin_tensor)}")
        # 取较短的长度进行对比
        min_len = min(len(pt_tensor), len(bin_tensor))
        pt_tensor = pt_tensor[:min_len]
        bin_tensor = bin_tensor[:min_len]
        print(f"已截断至最短长度: {min_len}")
    
    # 统一数据类型为float32（避免精度对比误差）
    pt_float = pt_tensor.to(torch.float32)
    bin_float = bin_tensor.to(torch.float32)
    
    # 核心对比项
    # 1. 逐元素绝对误差
    
    abs_error = torch.abs(pt_float - bin_float)
    
    '''
    threshold = 1e-5
    #non_zero_mask = abs_error >threshold
    # step2：提取非零元素的索引（torch.nonzero() 返回索引张量，squeeze() 去掉多余维度）
    non_zero_indices = torch.nonzero(abs_error, as_tuple=False).squeeze()

    # 4. 打印结果
    #torch.set_printoptions(threshold=torch.inf, linewidth=torch.inf)
    
    torch.set_printoptions(threshold=10000, linewidth=10000)
    print("非零误差的索引：", non_zero_indices)
    '''
# 输出：tensor([1, 4])
    # 2. 逐元素相对误差（避免除0）
    rel_error = torch.where(
        pt_float != 0,
        abs_error / torch.abs(pt_float),
        torch.zeros_like(abs_error)
    )

    # 统计信息
    print(f"数据类型统一为: torch.float32")
    print(f"对比长度: {len(pt_float)}")
    print(f"绝对误差 - 最小值: {abs_error.min():.6f}, 最大值: {abs_error.max():.6f}, 均值: {abs_error.mean():.6f}")
    print(f"相对误差 - 最小值: {rel_error.min():.6f}, 最大值: {rel_error.max():.6f}, 均值: {rel_error.mean():.6f}")
    
    # 前10个元素对比
    print("\n【前100个元素逐值对比】")
    print(f"{'索引':<6} {'PT值':<12} {'BIN值':<12} {'绝对误差':<12} {'相对误差':<12}")
    print("-"*60)
    for i in range(min(100, len(pt_float))):
        pt_val = pt_float[i].item()
        bin_val = bin_float[i].item()
        a_err = abs_error[i].item()
        r_err = rel_error[i].item() if pt_val != 0 else 0.0
        print(f"{i:<6} {pt_val:<12.6f} {bin_val:<12.6f} {a_err:<12.6f} {r_err:<12.6f}")
    
    # 一致性校验（阈值可调整）
    threshold = 1e-5  # 绝对误差阈值
    match_ratio = (abs_error < threshold).float().mean().item()
    print(f"\n【一致性校验】")
    print(f"绝对误差 < {threshold} 的元素占比: {match_ratio*100:.2f}%")
    if match_ratio == 1.0:
        print("✅ 两个张量完全一致（在阈值范围内）")
    else:
        print(f"❌ 存在 {int((1-match_ratio)*len(pt_float))} 个元素超出误差阈值")

if __name__ == "__main__":
    # 创建参数解析器
    parser = argparse.ArgumentParser(description="Process file paths.")

    # 添加参数，设置默认值
    parser.add_argument('--pt_file_path', type=str, default="/home/y00648680/result/sglang_q.pt",
                        help='Path to the PT file (default: /home/y00648680/result/sglang_q.pt)')
    parser.add_argument('--bin_file_path', type=str, default="/home/y00648680/result/check/mk_service_x1splitRmsNormQOp10.bin",
                        help='Path to the BIN file (default: /home/y00648680/result/check/mk_service_x1splitRmsNormQOp10.bin)')
    args = parser.parse_args()
    #bin_file_path = "/home/l00944123/mega_benchmark/rms_test2.pt"
    # 可选：指定.bin文件的原始形状（如[2048]）
    bin_shape = None  # 若已知是[2048]，可设为(2048,)
    
    # 读取两个文件的张量（统一为1D）
    pt_tensor = read_pt_file(args.pt_file_path)
    #bin_tensor = read_pt_file(bin_file_path)
    #pt_tensor = pt_tensor.reshape(2048,5120)
    #bin_tensor=read_pt_file(bin_file_path)
    #pt_tensor = read_bin_file(pt_file_path1, dtype=torch.bfloat16, shape=bin_shape)
    bin_tensor = read_bin_file(args.bin_file_path, dtype=torch.bfloat16, shape=bin_shape)
    #bin_tensor= bin_tensor.reshape(5120,2048)
    #chunks = bin_tensor.chunk(2)  # 拆成2个分片，返回元组
    #second_half = chunks[1]
    
    #non_zero_indices = torch.nonzero(bin_tensor, as_tuple=False).squeeze()

    # 4. 打印结果
    #torch.set_printoptions(threshold=torch.inf, linewidth=torch.inf)
    #torch.set_printoptions(threshold=10000, linewidth=10000)
    #print("非零误差的索引：", non_zero_indices)

    # 执行张量对比
    
    if pt_tensor is not None and bin_tensor is not None:
        compare_tensors(pt_tensor, bin_tensor)
    else:
        print("\n❌ 张量对比失败：至少一个文件读取失败！")
    
    
    print("\n" + "="*60)
    print("执行完成！")
    print("="*60)
