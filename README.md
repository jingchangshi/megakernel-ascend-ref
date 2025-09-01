# megakernel
## 获取代码
``` shell
git clone https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel.git
```
### 获取第三库代码

```shell
cd megakernel
git submodule update --init --recursive # 需要catlass-mk开发者权限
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

## 组件
### tools/fake
* aicpu_scheduler：伪装的aicpu_scheduler，目的是加载动态链接库
* sha256sum：伪装sha256sum，目的是绕过aicpu_scheduler的校验码检测机制
### tools/mod
* test.ko：后续用于透传aicore寄存器给aicpu
### test_lib.c
用于实现aicpu算子
### libmega.so
megakernel接口实现

## MegaKernel算子开发流程
参考wiki：[MegaKernel算子开发流程](https://wiki.huawei.com/domains/132981/wiki/258848/WIKI202508288054023)