import os
import sys
import torch
import fnmatch

def compare_bf16_files(file_a_path: str, file_b_path: str) -> tuple[bool, str]:
    """
    比较两个被认为包含 bfloat16 原始数据的文件。

    :param file_a_path: 第一个文件的路径。
    :param file_b_path: 第二个文件的路径。
    :return: 一个元组 (is_close, message)。
             is_close: 如果张量在数值上相近则为 True。
             message: 描述比较结果的字符串。
    """
    try:
        # 1. 以二进制模式读取文件全部内容
        with open(file_a_path, 'rb') as f_a, open(file_b_path, 'rb') as f_b:
            bytes_a = f_a.read()
            bytes_b = f_b.read()

        # 2. 检查文件大小是否为 bfloat16 (2字节) 的整数倍
        if len(bytes_a) % 2 != 0 or len(bytes_b) % 2 != 0:
            return False, f"文件大小不是 bfloat16 (2字节) 的整数倍。A: {len(bytes_a)}, B: {len(bytes_b)}"

        # 3. 将字节串转换为 torch.bfloat16 张量
        #    - torch.frombuffer: 创建一个与字节串共享内存的张量
        #    - dtype=torch.bfloat16: 指定数据类型
        #    - count=len(bytes)//2: 指定元素数量
        tensor_a = torch.frombuffer(bytes_a, dtype=torch.bfloat16, count=len(bytes_a)//2).clone()
        tensor_b = torch.frombuffer(bytes_b, dtype=torch.bfloat16, count=len(bytes_b)//2).clone()
        if tensor_a.shape != tensor_b.shape:
            return False, f"张量大小不匹配。{file_a_path}: {tensor_a.shape}, {file_b_path}: {tensor_b.shape}"
        # 4. 使用 torch.allclose 进行数值比较
        #    - rtol: 相对容差
        #    - atol: 绝对容差
        #    - equal_nan: 是否将 NaN 视为相等
        #    注意：对于 bfloat16，通常使用较小的容差
        is_close = torch.allclose(tensor_a, tensor_b, atol=2**-8, equal_nan=False)

        if is_close:
            message = (f"张量在数值上相近。 "
                f"且完全相等: {torch.equal(tensor_a, tensor_b)}")
            return True, message
        else:
            # 2. 如果失败，则启动详细诊断
            print("   -> 精度比较失败，开始详细分析...")
            

            abs_error = torch.abs(tensor_a - tensor_b)
            indices = torch.where(abs_error > 2**-8)[0]
       

            rel_error = torch.where(
                tensor_a != 0,
                abs_error / torch.abs(tensor_a),
                torch.zeros_like(abs_error)
            )
            
            max_abs_err = torch.max(abs_error).item()
            max_rel_err = torch.max(rel_error).item()
            
            # 为了简洁，我们只返回关键的错误信息
            # 在实际调试中，你可以打印出你代码中的所有详细信息
            message = (f"张量在数值上不相近。 "
                    f"最大绝对误差: {max_abs_err:.6f}, "
                    f"最大相对误差: {max_rel_err:.6f},"
                    # f"大于2e-8的索引: {indices.tolist()},"
                    # f"对应的误差值：{abs_error[indices].tolist()}"
                    )
                    
            return False, message

    except FileNotFoundError as e:
        return False, f"文件未找到: {e}"
    except Exception as e:
        return False, f"比较时发生未知错误: {e}"


def process_op_directory(sglang_op_dir: str, passed_ops: list, failed_ops: list):
    """
    处理一个 OP_NAME 目录，比较其下的所有 .bin 文件。
    """
    op_name = os.path.basename(sglang_op_dir)
    print(f"--- 正在处理 OpName: {op_name} ---")

    megakernel_op_dir = sglang_op_dir.replace("/SGLang/", "/MegaKernel/")


    if not os.path.isdir(sglang_op_dir) or not os.path.isdir(megakernel_op_dir):
        print(f"结果: 目录不存在，跳过。")
        print("-" * 40, "\n")
        return

    sglang_bin_files = sorted([f for f in os.listdir(sglang_op_dir) if f.endswith('.bin')])
    
    if not sglang_bin_files:
        print(f"结果: 在 SGLang 目录中未找到任何 .bin 文件，跳过。")
        print("-" * 40, "\n")
        return
        
    print(f"在 '{op_name}' 下找到 {len(sglang_bin_files)} 个 .bin 文件待比较: {sglang_bin_files}")
    
    op_success = True

    for bin_filename in sglang_bin_files:
        sglang_bin_path = os.path.join(sglang_op_dir, bin_filename)
        megakernel_bin_path = os.path.join(megakernel_op_dir, bin_filename)

        print(f"\n  -> 正在比较文件: {bin_filename}")

        is_close, message = compare_bf16_files(sglang_bin_path, megakernel_bin_path)

        if is_close:
            print(f"     结果: [成功] {message}")
        else:
            print(f"     结果: [失败] {message}")
            op_success = False

    print("")
    if op_success:
        print(f"结果: [成功] OpName '{op_name}' 的所有 .bin 文件比较均通过。")
        passed_ops.append(op_name)
    else:
        print(f"结果: [失败] OpName '{op_name}' 存在至少一个 .bin 文件比较失败。")
        failed_ops.append(op_name)
    print("-" * 40, "\n")


def find_op_directories(root_dir: str, pattern: str):
    """递归查找匹配特定模式的 OP 目录。"""
    for dirpath, dirnames, _ in os.walk(root_dir):
        for dirname in dirnames:
            full_path = os.path.join(dirpath, dirname)
            if fnmatch.fnmatch(full_path, pattern):
                yield full_path


def compare():
    print("==========================================================")
    print("开始执行Megakernel和Sglang文件精度比较...")
    MK_DUMP_LOG_PATH = os.getenv("MK_DUMP_LOG_PATH")
    if MK_DUMP_LOG_PATH is None:
        print("没有找到对应的文件路径")
        exit(1)
    print(f"日志根目录: {MK_DUMP_LOG_PATH}")
    print("==========================================================")
    print("")

    OP_NAME = sys.argv[1] if len(sys.argv) > 1 else ""
    sglang_search_root = os.path.join(MK_DUMP_LOG_PATH, "SGLang")

    passed_ops_summary = []
    failed_ops_summary = []

    if OP_NAME:
        print(f"正在查找算子: '{OP_NAME}' 的目录...")
        search_pattern = os.path.join(sglang_search_root, "**", OP_NAME)
        found_dirs = list(find_op_directories(sglang_search_root, search_pattern))

        if not found_dirs:
            print(f"错误: 未在 SGLang 目录下找到算子为 '{OP_NAME}' 的目录。", file=sys.stderr)
        else:
            for dir_path in found_dirs:
                process_op_directory(dir_path, passed_ops_summary, failed_ops_summary)
    else:
        print("未指定算子，将自动遍历所有符合条件的算子...")
        print("")
        search_pattern = os.path.join(sglang_search_root, "**", "tp_*", "rank_*", "*")
        for op_dir in find_op_directories(sglang_search_root, search_pattern):
            if not any(x in op_dir.split(os.sep)[-1] for x in ['tp_', 'rank_']):
                process_op_directory(op_dir, passed_ops_summary, failed_ops_summary)

    print("==========================================================")
    print("                      比较结果总览")
    print("==========================================================")
    print(f"通过的算子 ({len(passed_ops_summary)}):")
    if passed_ops_summary:
        for op in sorted(passed_ops_summary):
            print(f"  - {op}")
    else:
        print("  (无)")

    print(f"\n失败的算子 ({len(failed_ops_summary)}):")
    if failed_ops_summary:
        for op in sorted(failed_ops_summary):
            print(f"  - {op}")
    else:
        print("  (无)")
    print("==========================================================")
    print("所有文件比较任务完成。")
    print("==========================================================")        



if __name__ == "__main__":
    compare()