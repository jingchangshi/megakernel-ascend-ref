# MegaKernel - MultiKernel Launch框架

## 使用流程
1. 声明Converter
```
OpGraphTileConverter ffnConverter;
```
2. 定义节点

OpNode声明方式(更多声明方式间附录，如debug友好型，tile graph构建友好型)

```
OpNode(void* outputAddr,
           OpType type, // 可缺省，构建TileGraph时会默认前序Op的所有Tile都为依赖项
           const std::vector<void*>& inputsAddr, // 仅需要输入tensor，tilingData、workspace等kernel内维护的信息不需要传递
           const std::vector<int>& shape, // output tensor的形状
           const TileInfo& tileInfo // output tensor的tile尺寸，见下图
        );
```
![alt text](./figs/image.png)

用例：
```
auto inputANode = std::make_shared<OpNode>(hidden_states, OpType::INPUT,
                      std::vector<void*>{},
                      std::vector<int>{int(seq_len), int(hidden_size)}, 
                      TileInfo(int(seq_len), int(hidden_size)));
auto inputBNode = ...
auto inputCNode = ...

auto upprojNode = std::make_shared<OpNode>(up_and_gate_out,
                    std::vector<void*>{hidden_states, up_and_gate_weight},
                    std::vector<int>{int(seq_len), int(intermediate_size * 2)}, 
                    TileInfo{256, 256}); // 将一个二维Tensor切分为[256, 256]大小的Tile

auto swigluNode = ...
auto downpjNode = ...
```
3. 将节点添加到Converter中
```
ffnConverter.addOp(inputANode);
ffnConverter.addOp(inputBNode);
ffnConverter.addOp(inputCNode);

ffnConverter.addOp(uprojNode);
ffnConverter.addOp(swigluNode);
ffnConverter.addOp(downpjNode);
```
4. 调用process()方法生成Tile Graph
```
ffnConverter.process();
```
5. 生成cbCtx数据（如无调度优化需求，可以直接复制粘贴）
```
auto tileGraph = ffnConverter.getDependencyGraph();
auto scoreboard = ffnConverter.getScoreboard();
auto opRanges = ffnConverter.getOpRanges();

auto readyTiles = ffnConverter.buildReadyList(); // 用于初次launch的tile op

DepCbCtx ctx;
ctx.opNum = ffnConverter.getOpNum();
ctx.opRangesSize = opRanges.size();
ctx.opRanges = (DepCbCtx::OpRange_*)malloc(sizeof(DepCbCtx::OpRange_) * ctx.opRangesSize);
for(int i = 0; i < ctx.opRangesSize; i++){
    ctx.opRanges[i].baseIndex = opRanges[i].baseIndex;
    ctx.opRanges[i].totalTiles = opRanges[i].totalTiles;
}
ctx.scoreboard = scoreboard.data();
ctx.scoreboardSize = scoreboard.size();
ctx.row_ptr = tileGraph.row_ptr.data();
ctx.row_ptrSize = tileGraph.row_ptr.size();
ctx.col_indices = tileGraph.col_indices.data();
ctx.col_indicesSize = tileGraph.col_indices.size();
ctx.readyTiles = readyTiles.data();
ctx.readyTilesSize = readyTiles.size();

void* cbData = ctx.serialize(); // 序列化cbCtx进行host cpu和aicpu间的拷贝
```
6. Launch MegaKernel  
opHandle构建参照常规方式即可。  
TODO: 可以集成到converter中自动生成
```
CHECK_ACL(aclrtLaunchMega(op, sizeof(op)/sizeof(op[0]), 20, 1, stm, libcb_path,
                                  cbData, ctx.getSerializedSize()));
```



## 附录
### OpNode声明类型：
1. 输入、输出以字符串的形式（如变量名）传递，更方便检查依赖关系构建是否正确等  
```
OpNode(const std::string& outputName,
           const std::vector<std::string>& inputs,
           const std::vector<int>& shape,
           const TileInfo& tileInfo);
```  
输出示例如下：
```
Tile 27 (up_and_gate_out[3,3]): score=0
Tile 28 (up_and_gate_out[3,4]): score=0
Tile 29 (up_and_gate_out[3,5]): score=0
Tile 30 (up_and_gate_out[3,6]): score=0
Tile 31 (up_and_gate_out[3,7]): score=0
Tile 32 (swiglu_out[0,0]): score=32
Tile 33 (swiglu_out[1,0]): score=32
Tile 34 (swiglu_out[2,0]): score=32
Tile 35 (swiglu_out[3,0]): score=32
```
2. 细粒度的Tile依赖关系构建，显式声明OpType
声明Type类型后，converter会根据实际需求需求构建Tile Graph  
目前convert支持Matmul、elementwise、swiglu三个算子的自动构建，其他算子需要根据计算逻辑自行添加处理函数  
可参考`build_tile_graph.h:536,603`的样例实现

```
OpNode(void* outputAddr,
           OpType type, // 需要Converter支持OpType的实现
           const std::vector<void*>& inputsAddr,
           const std::vector<int>& shape,
           const TileInfo& tileInfo);
```