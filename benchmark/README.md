# 获取代码
``` shell
git clone https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel.git
```
# 获取第三库代码

```shell
git submodule update --init --recursive # 需要tileops开发者权限
```
# 设置要测试的算子
```shell
cd benchmark
mv kernel_xxx.json kernel.json # 其中xxx是算子名称
```

# 编译并运行benchmark
```shell
bash build.sh
./prepare.sh #只需要执行一次
bash ./scripts/run.sh
```
# 查看性能数据
指令执行完成后，性能数据存放在perf_output目录中，其中的文件说明：
- data：存放mega kernel性能数据
- standard_kernel_data：存放常规算子性能数据
- result.csv：mega kernel和常规算子的性能对比结果汇总