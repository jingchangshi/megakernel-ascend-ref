# megakernel
## 获取代码
``` shell
git clone https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel.git
```
### 获取第三库代码

```shell
cd megakernel
git submodule update --init --recursive # 需要tileops开发者权限
```
### 编译并运行demo
```shell
bash build.sh
./prepare.sh #只需要执行一次
bash examples/demo/run_demo.sh
```

### 脚本说明
- build.sh
  编译整个工程
- prepare.sh
  部署scheduler，只需要执行一次, hdk成熟后不需要这个脚本
- examples/demo/run_demo.sh
  运行megakernel demo小例子
- bld_mega.sh
  老版本编译megakernel脚本, cmakelist稳定之后删除
- bld.sh
  老版本编译运行demo小例子,cmakelist稳定之后删除

## 工具
### tools/fake
* aicpu_scheduler：伪装的aicpu_scheduler，目的是加载动态链接库
* sha256sum：伪装sha256sum，目的是绕过aicpu_scheduler的校验码检测机制
### tools/mod
* test.ko：后续用于透传aicore寄存器给aicpu

## MegaKernel算子开发流程
参考wiki：[MegaKernel算子开发流程](https://wiki.huawei.com/domains/132981/wiki/258848/WIKI202508288054023)


## sglang + megaKernel 精度校验流程
下载sglang和megakernel源码
```shell
cd megakernel
bash build.sh
source set_env.sh

vim config.json 将num_hidden_layers修改为1
cd sglang_npu
vim deploy_qwens.sh
export MK_DUMP_LOG_PATH= ${dump数据的主目录名称 ex. /home/user/dumpTensor/} 
--load-MK megakernel/sglang :True #表示是走megakernel分支还是sglang分支:表示是否开启精度校验dump数据
bash +x deploy_qwen3.sh tp=2 deviceid=2,3 correct #表示保持多次拉起输入一致：且output-len默认为2

# !!! 这里需要运行两次：一次设置为--load-MK megakernel：True dump megakernel算子数据 一次设置为--load-MK sglang:True dump sglang算子数据

ex.运行cmd
python3 -m sglang.bench_one_batch --model-path /home/x00464572/Qwen3-30B-A3B_xp --correct --load-MK mega_kernel:True --tp ${#device_ids[@]} --batch 1 --mem-fraction-static 0.95 --input-len 6144 --output-len 1500 --profile --device npu  --attention-backend ascend --disable-cuda-graph --max-total-tokens 131072 --max-running-requests 32 --base-gpu-id "${device_ids[0]}" 2>&1 | tee server_output_6.log


运行结束
export MK_DUMP_LOG_PATH= ${dump数据的主目录名称 ex. /home/user/dumpTensor/} 
bash compile_file.sh  # 进行每个算子输出的比较

```



## sglang + megakernel 性能校验流程
下载sglang和megakernel源码
```shell
cd megakernel
bash build.sh
source set_env.sh

cd sglang_npu
vim deploy_qwens.sh
--load-MK megakernel/sglang :False #表示是走megakernel分支还是sglang分支:表示是否开启精度校验dump数据
bash +x deploy_qwen3.sh tp=2 deviceid=2,3

运行结束
cd megakernel
export DEVICE_ID=2
rm -f ./tools/profile/data/* && bash tools/profile/mega_profile.sh && grep "work" tools/profile/data/*.json -rn -A5 | awk '/dur/{print $3}' | sort -n | head -n $(($(grep "work" tools/profile/data/*.json | wc -l) - 120)) | awk '{a[NR]=$1;sum+=$1;min=NR==1?$1:(min<$1?min:$1);max=NR==1?$1:(max>$1?max:$1)} END{n=NR;median=(n%2)?a[int(n/2)+1]:(a[n/2]+a[n/2+1])/2;idx=(n*0.9<1)?1:int(n*0.9);printf "%d %.2f %.2f %.2f %.2f\n",n,min,sum/n,median,a[idx]}'
```