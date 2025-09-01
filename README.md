# megakernel
## 获取代码
``` shell
git clone https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel.git
```
### 获取第三库代码

```shell
cd megakernel
git submodule update --init --recursive
```
### 编译并运行demo
```shell
bash build.sh
bash run_demo.sh
```

## 组件
### fake
* aicpu_scheduler：伪装的aicpu_scheduler，目的是加载动态链接库
* sha256sum：伪装sha256sum，目的是绕过aicpu_scheduler的校验码检测机制
### mod
* test.ko：后续用于透传aicore寄存器给aicpu
### test_lib.c
用于实现aicpu算子
### libmega.so
megakernel接口实现

## 执行方式

./prepare.sh #只需要执行一次

./bld.sh 

## MegaKernel算子开发流程
参考wiki：[MegaKernel算子开发流程](https://wiki.huawei.com/domains/132981/wiki/258848/WIKI202508288054023)