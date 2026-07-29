# MXFP8BatchMatmulTla Example Readme


## 使用示例


```bash
# 编译
bash build.sh -p A5
# 生成测试样例（在 examples/operators/matmulA5_w4a8/data 下生成 bin）
cd examples/operators/matmulA5_w4a8
python3 gen_data.py 5 5 256 256 256 0 1
# 输入参数分别对应 b, m, n, k, trans_a, trans_b
# trans_a表示A矩阵是否转置，0是不转置，1是转置
# trans_b表示B矩阵是否转置，0是不转置，1是转置

# 执行测试样例 注意需要cd到路径下执行，因读取相对路径数据。
cd build/examples/operators
./matmulA5_w4a8_exe
```

执行结果如下，说明精度比对成功。

```
Compare success.
```