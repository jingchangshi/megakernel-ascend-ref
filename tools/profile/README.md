# megakernel profiling工具

## 相关文件
- include/aicpu_prof.h：提供打点功能，包括INIT_PROFILE/PROFILE_BEGIN/PROFILE_END/PROFILE_DUMP等宏定义，生成原始打点数据。
- tools/profile/to_json.py：将host侧的原始打点转换为json文件，文件符合[Trace Event Format协议](https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/edit?pli=1&tab=t.0#heading=h.yr4qxyxotyw)，可以通过mindstudio查看泳道图。
- mega_profile.sh：将device侧的原始打点数据复制到host侧，并调用to_json.py生成json文件


## 原理介绍
打点流程如下图所示：
- 编译时开启profile选项：`ENABLE_PROFILE=ON bash build.sh -c`
- 修改需要打点测试的代码，
    - 引用头文件aicpu_prof.h
    - 调用宏INIT_PROFILE，进行profile初始化，传入参数args->aicpuDim代表aicpu个数
    - 在需要打点分析的代码段开头调用宏PROFILE_BEGIN(XXX)，其中XXX为用户对程序段定义的名字
    - 在需要打点分析的代码段结尾调用宏PROFILE_END(XXX, curTid)，其中XXX与PROFILE_BEGIN中的名字对应，curTid代表当前aicpu的编号
    - 在程序结束时，调用PROFILE_DUMP(curTid)，curTid代表当前aicpu的编号。这个宏定义将当前aicpu收集的数据打印到device侧/tmp/raw_profile_{curTid}.data中
- 执行完上述代码修改后，编译运行测试代码。执行成功后执行脚本mega_profile.sh生成json文件，通过mindstudio可以查看泳道图。mega_profile.sh的工作流程如下：
    - 从device侧拷贝原始数据/tmp/raw_profile_*.data到host侧目录/tools/profile/data
    - 调用to_json.py脚本，将原始数据中的每一行解析成一个json对象，最终所有json对象写入json文件mk_profile_{timestamp}.json
    - 将mk_profile_{timestamp}.json导入MindStudio即可查看打点数据的泳道图

![打点流程图](image.png)

##  使用方法
- 参考原理介绍，对需要分析的代码进行打点修改
- 修改完成且运行成功之后执行脚本tools/profile/mega_profile.sh，如需要对aicore上执行的算子名进行解析，需要依次传入调用megakernel框架时的算子名（用逗号连接），如只有一个matmul算子时，可执行bash tools/profile/mega_profile.sh matmul命令，生成的泳道图中可标记算子名
![matmul泳道图](matmul_profile.png)

