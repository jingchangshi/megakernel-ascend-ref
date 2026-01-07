#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")
PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)
declare -A params
declare -a device_ids  # 存储数组型参数

# 参数解析函数（支持数组）
parse_arguments() {
    for arg in "$@"; do
        if [[ "$arg" =~ ^(tp|batchsize)=([0-9]+)$ ]]; then
            params["${BASH_REMATCH[1]}"]=${BASH_REMATCH[2]}
        elif [[ "$arg" =~ ^deviceid=([0-9,]+)$ ]]; then
            IFS=',' read -ra device_ids <<< "${BASH_REMATCH[1]}"
        else
            echo "错误：非法参数 [$arg]，有效格式：tp|batchsize=数字 或 deviceid=数字列表" >&2
            exit 1
        fi
    done
}

validate_batchsize() {
    if ! [[ ${params[batchsize]} =~ ^[1-9][0-9]*$ ]]; then
        echo "错误：batchsize 必须是正整数（当前值：${params[batchsize]}）" >&2
        exit 6
fi

    if (( params[batchsize] > 16 )); then
        echo "警告：batchsize 超过推荐最大值16，可能影响系统稳定性" >&2
    fi
}


# 必需参数检查
check_required() {
    local missing=()
    [[ -z "${params[tp]}" ]] && missing+=("tp")
    [[ -z "${params[batchsize]}" ]] && missing+=("batchsize")  # 新增必填项
    [[ ${#device_ids[@]} -eq 0 ]] && missing+=("deviceid")

    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "错误：缺少必需参数 [${missing[*]}]" >&2
        exit 2
    fi
}


# 数值验证
validate_numbers() {
    # 验证tp
    if ! [[ ${params[tp]} =~ ^[1-9][0-9]*$ ]]; then
        echo "错误：tp 必须是正整数（当前值：${params[tp]}）" >&2
        exit 3
    fi

    # 验证deviceid数组
    for id in "${device_ids[@]}"; do
        if ! [[ $id =~ ^[0-9]+$ ]]; then
            echo "错误：deviceid 包含非数字元素 [$id]" >&2
            exit 4
        fi
    done
    validate_batchsize
}

### 新增校验函数 ###
validate_count_match() {
    local expected=${params[tp]}
    local actual=${#device_ids[@]}

    if (( actual != expected )); then
        echo "错误：deviceid 数量 ($actual) 与 tp 值 ($expected) 不匹配" >&2
        exit 5
    fi
}

### 主程序 ###
parse_arguments "$@"
check_required
validate_numbers
validate_count_match
# 输出结果
echo "✅ 参数解析成功："
echo " - tp:       ${params[tp]}"
echo " - deviceid: [${device_ids[*]}]"
export ENABLE_PROFILE=ON
#pkill -9 test_qwen3_30B
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/shmem/latest/set_env.sh
export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}

kv_seqlen=6800

# python script.py batch q_seqlen(默认1) kv_seqlen num_head kv_heads embedding_size is_varied_len(默认用0) mask_type(默认1) data_type kvdtype(默认用1)
python3 ${PROJECT_DIR}/examples/qwen3-30B/utils/gen_kv_cache.py ${params[batchsize]} 1 ${kv_seqlen} 32 4 128 0 1 half 1

cd ${PROJECT_DIR}/output/examples/qwen3-30B
test_func() {
  ./test_qwen3_30B moe_init_routing.o libqwen3-30B_cb.so ${params[batchsize]} 8 2048 768 ${PROJECT_DIR}/examples/qwen3-30B/golden_data 4 3 100 ${1} ${2} ${3} 48 ${kv_seqlen}
}
test_func_gdb() {
  gdb --args ./test_qwen3_30B moe_init_routing.o libqwen3-30B_cb.so ${params[batchsize]} 8 2048 768 ${PROJECT_DIR}/examples/qwen3-30B/golden_data 4 3 100 ${1} ${2} ${3} 48 ${kv_seqlen}
}

deploy_device() {
export DEVICE_IP=192.168.1.$(echo 199-${1} | bc -q)
sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/
if npu-smi info 2>&1 | grep -q "910B"; then
  echo "Found Ascend 910B"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_a2.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
else
  echo "Found Ascend 910C"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_a3.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
fi
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/raw_profile*'
}


# 实际使用示例：
# 遍历设备ID
echo "需要启动 ${#device_ids[@]} 个device："
rankid=-1
i=1
last_element="${device_ids[-1]}"
for dev_id in "${device_ids[@]}"; do
  echo "[$((i++))/${#device_ids[@]}] 启动device $dev_id  rankid $((rankid++))"
  deploy_device ${dev_id}
if [ "$dev_id" == "$last_element" ]; then
  test_func ${rankid} ${#device_ids[@]} ${dev_id}
  else
  test_func ${rankid} ${#device_ids[@]} ${dev_id}  &> /dev/null &
fi
done

cd -
