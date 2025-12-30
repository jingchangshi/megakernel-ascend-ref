#!/bin/bash

# ==============================================================================
# accuracy_comparison.sh
#
# 一个自动化脚本，用于调用 Python 脚本比较 SGLang 和 MegaKernel 生成的输出文件。
#
# 用法:
#   1. 比较所有算子:
#       ./accuracy_comparison.sh
#
#   2. 只比较指定的算子 (例如 layerNormOp):
#       ./accuracy_comparison.sh layerNormOp
# ==============================================================================

# --- 1. 配置参数 ---
PYTHON_SCRIPT="./file_accuracy_check.py"
# 假设 MK_DUMP_LOG_PATH 是一个已经设置好的环境变量
# 如果没有，可以在这里硬编码，例如: MK_DUMP_LOG_PATH="/tmp"
if [ -z "${MK_DUMP_LOG_PATH}" ]; then
    echo "环境变量 MK_DUMP_LOG_PATH 未设置。" >&2
    MK_DUMP_LOG_PATH="/tmp"
fi

# --- 2. 定义核心比较函数 ---
# 这个函数现在接收一个完整的 .bin 文件路径，并从中解析所需信息
compare_op_from_path() {
    local sglang_bin_path="$1"
    
    # 从路径中提取 OpName (即 .bin 文件所在的目录名)
    local op_name=$(basename "$(dirname "$sglang_bin_path")")

    echo "--- 正在比较 OpName: ${op_name} ---"

    # 从 SGLang 的 .bin 路径中解析 TP_NUM 和 RANK_ID
    # 1. 解析 RANK_ID
    local rank_part="${sglang_bin_path##*rank_}"
    local RANK_ID="${rank_part%%/*}"

    # 2. 解析 TP_NUM
    local tp_part="${sglang_bin_path%/rank_*}"
    local TP_NUM="${tp_part##*tp_}"

    # 构建 MegaKernel 侧对应的 .bin 文件路径
    # 通过字符串替换 "SGLang" 为 "MegaKernel" 来实现
    local megakernel_bin_path="${sglang_bin_path/SGLang/MegaKernel}"
    
    echo "PyTorch 文件: ${sglang_bin_path}"
    echo "Binary  文件: ${megakernel_bin_path}"

    # 检查文件是否存在
    if [ ! -f "$sglang_bin_path" ]; then
        echo "结果: [警告] SGLang 文件 '${sglang_bin_path}' 不存在，跳过。"
        echo ""
        return
    fi
    if [ ! -f "$megakernel_bin_path" ]; then
        echo "结果: [警告] MegaKernel 文件 '${megakernel_bin_path}' 不存在，跳过。"
        echo ""
        return
    fi

    # --- 核心步骤：调用 Python 比较脚本 ---
    echo "执行命令: python3 ${PYTHON_SCRIPT} --pt_file_path ${sglang_bin_path} --bin_file_path ${megakernel_bin_path}"
    python3 "${PYTHON_SCRIPT}" --pt_file_path "${sglang_bin_path}" --bin_file_path "${megakernel_bin_path}"

    # 检查 Python 脚本的退出码
    if [ $? -eq 0 ]; then
        echo "结果: [成功] OpName '${op_name}' 的两个文件内容一致。"
    else
        echo "结果: [失败] OpName '${op_name}' 的两个文件内容不一致或比较脚本出错。"
    fi
    echo ""
}


# --- 3. 主执行逻辑 ---
echo "=========================================================="
echo "开始执行文件精度比较..."
echo "日志根目录: ${MK_DUMP_LOG_PATH}"
echo "=========================================================="
echo ""

OP_NAME="${1:-}" # 从命令行获取第一个参数，如果没有则为空

if [ -n "$OP_NAME" ]; then
    # --- 场景一：用户指定了单个 OpName ---
    # 我们需要找到这个 OpName 对应的 .bin 文件路径
    # 使用 find 命令来定位，因为 TP_NUM 和 RANK_ID 是未知的
    echo "正在查找 OpName: '${OP_NAME}' 的文件..."
    # 使用 -print0 和 read -d $'\0' 来安全处理带空格的文件名
    found_paths=$(find "${MK_DUMP_LOG_PATH}/SGLang" -type f -path "*/${OP_NAME}/output.bin")

    if [ -z "$found_paths" ]; then
        echo "错误: 未在 SGLang 目录下找到 OpName 为 '${OP_NAME}' 的 output.bin 文件。" >&2
    else
        # 遍历找到的路径 (通常只有一个) 并进行比较
        echo "$found_paths" | while IFS= read -r path; do
            if [ -n "$path" ]; then
                compare_op_from_path "$path"
            fi
        done
    fi

else
    # --- 场景二：用户未指定 OpName，进行全量遍历 ---
    echo "未指定 OpName，将自动遍历所有符合条件的算子..."
    echo ""
    
    # 搜索 SGLang 下所有的 output.bin 文件
    # -path '*/tp_*/rank_*/*/output.bin' 确保了路径的正确性
    find "${MK_DUMP_LOG_PATH}/SGLang" -type f -path '*/tp_*/rank_*/*/output.bin' -print0 | while IFS= read -r -d $'\0' pt_path; do
        # 对每个找到的 .bin 文件路径调用比较函数
        compare_op_from_path "$pt_path"
    done

fi

echo "=========================================================="
echo "所有文件比较任务完成。"
echo "=========================================================="