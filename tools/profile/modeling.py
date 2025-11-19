import heapq
import json
from typing import List, Dict, Set, Callable
from dataclasses import dataclass
from enum import Enum

class OpType(Enum):
    AIV_OP = "aiv_op"
    AIC_OP = "aic_op"
    MIX_OP = "mix_op"

@dataclass
class Tile:
    op_name: str
    tile_id: int
    op_type: OpType
    execution_time: float
    dependencies: Set[str]  # tile的依赖，格式为 "op_name:tile_id"
    
class Event:
    def __init__(self, time: float, event_type: str, data: dict):
        self.time = time
        self.event_type = event_type
        self.data = data
    
    def __lt__(self, other):
        return self.time < other.time

class CoreAllocator:
    """Core分配器，支持用户自定义分配策略"""
    
    def __init__(self, num_aic: int, num_aiv: int):
        self.num_aic = num_aic
        self.num_aiv = num_aiv
        
        # Round Robin索引
        self.aiv_rr_index = 0  # AIV专用的round robin索引
        self.aic_mix_rr_index = 0  # AIC和MIX共享的round robin索引
    
    def default_allocate(self, op_type: OpType, tile_id: int) -> List[int]:
        """
        默认的core分配策略（Round Robin）
        
        参数:
            op_type: 算子类型
            tile_id: tile编号（保留参数，供用户自定义策略使用）
        
        返回:
            List[int]: 分配的core id列表
        """
        if op_type == OpType.AIV_OP:
            # AIV算子：使用AIV专用的round robin索引
            aiv_offset = self.aiv_rr_index % self.num_aiv
            self.aiv_rr_index += 1
            return [self.num_aic + aiv_offset]
            
        elif op_type == OpType.AIC_OP:
            # AIC算子：使用AIC/MIX共享的round robin索引
            aic_id = self.aic_mix_rr_index % self.num_aic
            self.aic_mix_rr_index += 1
            return [aic_id]
            
        else:  # MIX_OP
            # MIX算子：1个AIC + 2个对应的AIV
            # 使用AIC/MIX共享的round robin索引
            aic_id = self.aic_mix_rr_index % self.num_aic
            self.aic_mix_rr_index += 1
            
            # 根据AIC计算对应的两个AIV
            # 映射关系：{aic_id, num_aic + aic_id*2, num_aic + aic_id*2 + 1}
            aiv_id_1 = self.num_aic + aic_id * 2
            aiv_id_2 = self.num_aic + aic_id * 2 + 1
            
            return [aic_id, aiv_id_1, aiv_id_2]

class SimulationConfig:
    def __init__(self):
        # 时延配置（单位：微秒）
        self.dispatch_latency = 1.0
        self.readyq_write_latency = 0.5
        self.dependency_resolve_latency = 0.8
        self.interrupt_latency = 0.5
        self.readyq_read_latency = 0.3
        
        # 硬件配置
        self.num_aic = 32
        self.num_aiv = 64  # 每个AIC配2个AIV
        self.num_aicpu = 4
        
        # 计算每个AICPU负责的AIC数量
        self.aic_per_aicpu = (self.num_aic + self.num_aicpu - 1) // self.num_aicpu

class MegakernelSimulator:
    def __init__(self, config: SimulationConfig, op_graph: List[Dict],
                 core_allocation_func: Callable[[OpType, int], List[int]] = None):
        """
        参数:
            config: 模拟配置
            op_graph: 算子图
            core_allocation_func: core分配函数，签名为 func(op_type, tile_id) -> List[core_ids]
                                 如果为None，则使用默认的Round Robin策略
        """
        self.config = config
        self.op_graph = op_graph
        
        # Core分配器
        self.core_allocator = CoreAllocator(config.num_aic, config.num_aiv)
        
        # 设置core分配函数
        if core_allocation_func is None:
            self.core_allocation_func = self.core_allocator.default_allocate
        else:
            self.core_allocation_func = core_allocation_func
        
        # 事件队列
        self.event_queue = []
        
        # ReadyQ（共享，需要串行访问）
        self.ready_queue = []
        self.readyq_lock_until = 0.0  # ReadyQ锁定时间
        
        # Tile依赖管理
        self.tile_dependencies = {}  # tile_key -> set of dependency tile_keys (我依赖谁)
        self.dependent_tiles = {}  # tile_key -> set of tile_keys that depend on me (谁依赖我) - 反向索引
        self.tile_dep_count = {}  # tile_key -> remaining dependency count
        self.tiles = {}  # tile_key -> Tile object
        
        # AICPU状态
        self.aicpu_busy_until = [0.0] * config.num_aicpu
        
        # AICore状态
        self.aicore_busy_until = [0.0] * (config.num_aic + config.num_aiv)
        
        # 输出trace
        self.trace_events = []
        
        # 当前时间
        self.current_time = 0.0
        
        # 完成的tile
        self.completed_tiles = set()
        
    def get_tile_key(self, op_name: str, tile_id: int) -> str:
        return f"{op_name}:{tile_id}"
    
    def get_aicpu_id(self, core_id: int) -> int:
        """根据core_id确定负责的AICPU"""
        if core_id < self.config.num_aic:
            # AIC core
            aic_id = core_id
            return aic_id // self.config.aic_per_aicpu
        else:
            # AIV core
            aiv_id = core_id - self.config.num_aic
            aic_id = aiv_id // 2
            return aic_id // self.config.aic_per_aicpu
    
    def get_core_ids(self, op_type: OpType, tile_id: int) -> List[int]:
        """调用用户配置的core分配函数"""
        return self.core_allocation_func(op_type, tile_id)
    
    def initialize_tiles(self):
        """初始化所有tiles和依赖关系"""
        # 构建op级别的依赖
        op_deps = {}
        for op in self.op_graph:
            op_deps[op["op_name"]] = op["dependencies"]
        
        # 为每个tile建立依赖关系
        for op in self.op_graph:
            op_name = op["op_name"]
            op_type = OpType(op["op_type"])
            tile_num = op["tile_num"]
            tile_exec_time = op.get("tile_execution_time", 10.0)  # 默认10微秒
            
            for tile_id in range(tile_num):
                tile_key = self.get_tile_key(op_name, tile_id)
                
                # 构建tile依赖
                tile_deps = set()
                for dep_op_name in op["dependencies"]:
                    # 假设依赖前一个op的所有tiles
                    dep_op = next(o for o in self.op_graph if o["op_name"] == dep_op_name)
                    for dep_tile_id in range(dep_op["tile_num"]):
                        tile_deps.add(self.get_tile_key(dep_op_name, dep_tile_id))
                
                tile = Tile(
                    op_name=op_name,
                    tile_id=tile_id,
                    op_type=op_type,
                    execution_time=tile_exec_time,
                    dependencies=tile_deps
                )
                
                self.tiles[tile_key] = tile
                self.tile_dependencies[tile_key] = tile_deps
                self.tile_dep_count[tile_key] = len(tile_deps)
                self.dependent_tiles[tile_key] = set()  # 初始化反向索引
        
        # 建立反向依赖索引
        for tile_key, deps in self.tile_dependencies.items():
            for dep_tile_key in deps:
                self.dependent_tiles[dep_tile_key].add(tile_key)
        
        # 将没有依赖的tiles加入ReadyQ
        for tile_key, tile in self.tiles.items():
            if self.tile_dep_count[tile_key] == 0:
                self.ready_queue.append(tile_key)
                print(f"初始Ready Tile: {tile_key}")
    
    def add_trace_event(self, ph: str, cat: str, name: str, pid: str, tid: str, 
                       ts: float, dur: float, args: dict):
        """添加trace事件"""
        self.trace_events.append({
            "ph": ph,
            "cat": cat,
            "name": name,
            "pid": pid,
            "tid": tid,
            "ts": ts,
            "dur": dur,
            "args": args
        })
    
    def schedule_event(self, time: float, event_type: str, data: dict):
        """调度一个事件"""
        heapq.heappush(self.event_queue, Event(time, event_type, data))
    
    def try_dispatch_tiles(self):
        """尝试从ReadyQ分配任务"""
        for aicpu_id in range(self.config.num_aicpu):
            if self.current_time >= self.aicpu_busy_until[aicpu_id]:
                # AICPU空闲，尝试分配任务
                if self.ready_queue and self.current_time >= self.readyq_lock_until:
                    # 获取ReadyQ锁
                    self.readyq_lock_until = self.current_time + self.config.readyq_read_latency
                    
                    # 取出一个ready tile
                    tile_key = self.ready_queue.pop(0)
                    tile = self.tiles[tile_key]
                    
                    # 使用配置的分配策略获取cores
                    core_ids = self.get_core_ids(tile.op_type, tile.tile_id)
                    
                    # 检查cores是否可用
                    earliest_available = max(self.aicore_busy_until[cid] for cid in core_ids)
                    
                    if earliest_available <= self.current_time:
                        # Cores可用，立即下发
                        dispatch_time = self.current_time + self.config.readyq_read_latency
                        self.schedule_dispatch(aicpu_id, tile_key, core_ids, dispatch_time)
                    else:
                        # Cores忙，放回队列，稍后重试
                        self.ready_queue.insert(0, tile_key)
                        self.schedule_event(earliest_available, "retry_dispatch", {"aicpu_id": aicpu_id})
    
    def schedule_dispatch(self, aicpu_id: int, tile_key: str, core_ids: List[int], 
                         dispatch_time: float):
        """调度tile下发"""
        tile = self.tiles[tile_key]
        
        # AICPU下发任务
        self.aicpu_busy_until[aicpu_id] = dispatch_time + self.config.dispatch_latency
        
        # 记录dispatch事件
        self.add_trace_event(
            ph="X", cat="aicpu_op", name="dispatch",
            pid="1234", tid=str(aicpu_id),
            ts=dispatch_time, dur=self.config.dispatch_latency,
            args={
                "op_name": tile.op_name,
                "tile_id": tile.tile_id,
                "target_cores": core_ids
            }
        )
        
        # AICore开始执行
        exec_start = dispatch_time + self.config.dispatch_latency
        exec_end = exec_start + tile.execution_time
        
        # 标记cores忙碌
        for core_id in core_ids:
            self.aicore_busy_until[core_id] = exec_end
        
        # 记录AICore执行事件
        for core_id in core_ids:
            self.add_trace_event(
                ph="X", cat="aicore_op", name=f"{tile.op_name}_compute",
                pid="5678", tid=str(core_id),
                ts=exec_start, dur=tile.execution_time,
                args={
                    "op_name": tile.op_name,
                    "tile_id": tile.tile_id
                }
            )
        
        # 调度中断事件
        self.schedule_event(exec_end, "interrupt", {
            "tile_key": tile_key,
            "aicpu_id": aicpu_id
        })
    
    def handle_interrupt(self, tile_key: str, aicpu_id: int):
        """处理AICore完成中断"""
        interrupt_start = self.current_time
        interrupt_end = interrupt_start + self.config.interrupt_latency
        
        # 记录中断处理
        self.add_trace_event(
            ph="X", cat="aicpu_op", name="interrupt_handle",
            pid="1234", tid=str(aicpu_id),
            ts=interrupt_start, dur=self.config.interrupt_latency,
            args={"tile_key": tile_key}
        )
        
        # 标记tile完成
        self.completed_tiles.add(tile_key)
        print(f"Tile完成: {tile_key} at {self.current_time:.2f}μs")
        
        # 解除依赖 - 使用反向索引
        dep_resolve_start = interrupt_end
        dep_resolve_end = dep_resolve_start + self.config.dependency_resolve_latency
        
        new_ready_tiles = []
        # 找到所有依赖这个tile的tiles
        for dependent_tile_key in self.dependent_tiles[tile_key]:
            if dependent_tile_key not in self.completed_tiles:
                self.tile_dep_count[dependent_tile_key] -= 1
                if self.tile_dep_count[dependent_tile_key] == 0:
                    new_ready_tiles.append(dependent_tile_key)
                    print(f"  新Ready Tile: {dependent_tile_key}")
        
        # 记录解依赖
        self.add_trace_event(
            ph="X", cat="aicpu_op", name="resolve_dependency",
            pid="1234", tid=str(aicpu_id),
            ts=dep_resolve_start, dur=self.config.dependency_resolve_latency,
            args={
                "completed_tile": tile_key,
                "new_ready_tiles": len(new_ready_tiles)
            }
        )
        
        # 更新AICPU忙碌时间
        self.aicpu_busy_until[aicpu_id] = dep_resolve_end
        
        # 将新ready的tiles逐个加入ReadyQ（每个tile写入一次，其他线程可在写入间隙取出）
        if new_ready_tiles:
            current_write_time = dep_resolve_end
            
            for i, ready_tile_key in enumerate(new_ready_tiles):
                # 等待ReadyQ锁
                write_start = max(current_write_time, self.readyq_lock_until)
                write_end = write_start + self.config.readyq_write_latency
                
                # 更新ReadyQ锁定时间
                self.readyq_lock_until = write_end
                
                # 加入ReadyQ
                self.ready_queue.append(ready_tile_key)
                
                # 记录每次写入事件
                self.add_trace_event(
                    ph="X", cat="aicpu_op", name="readyq_write",
                    pid="1234", tid=str(aicpu_id),
                    ts=write_start, dur=self.config.readyq_write_latency,
                    args={
                        "tile_key": ready_tile_key,
                        "batch_index": f"{i+1}/{len(new_ready_tiles)}"
                    }
                )
                
                # 更新下一次写入的最早时间
                current_write_time = write_end
                
                # 在写入间隙，其他AICPU可能从ReadyQ取tile，所以调度尝试分配
                # 这里通过事件机制实现：在每次写入完成后，触发一次调度尝试
                if i < len(new_ready_tiles) - 1:  # 不是最后一个
                    self.schedule_event(write_end, "try_dispatch_on_write", {})
            
            # 更新AICPU的忙碌时间到最后一次写入完成
            self.aicpu_busy_until[aicpu_id] = current_write_time
    
    def run(self):
        """运行模拟"""
        self.initialize_tiles()
        
        print(f"\n总共 {len(self.tiles)} 个tiles需要执行\n")
        
        # 初始调度
        self.try_dispatch_tiles()
        
        # 事件循环
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.current_time = event.time
            
            if event.event_type == "interrupt":
                self.handle_interrupt(event.data["tile_key"], event.data["aicpu_id"])
            elif event.event_type == "retry_dispatch":
                pass  # 重试会在下一次try_dispatch中处理
            elif event.event_type == "try_dispatch_on_write":
                pass  # 写入间隙的调度尝试
            
            # 每次事件后尝试调度
            self.try_dispatch_tiles()
        
        print(f"\n模拟完成！完成了 {len(self.completed_tiles)} 个tiles")
        return self.trace_events


# ============= 使用示例 =============

def my_custom_allocator(allocator: CoreAllocator):
    """
    用户自定义分配策略的示例
    """
    def allocate(op_type: OpType, tile_id: int) -> List[int]:
        # 使用默认策略
        return allocator.default_allocate(op_type, tile_id)
    
    return allocate


if __name__ == "__main__":
    # 定义op_graph
    op_graph = [
        {"op_name": "AddRMSNorm1", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 5.0, "dependencies": []},
        {"op_name": "QKVProj", "op_type": "aic_op", "tile_num": 20, "tile_execution_time": 15.0, "dependencies": ["AddRMSNorm1"]},
        {"op_name": "QRMSNorm", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 5.0, "dependencies": ["QKVProj"]},
        {"op_name": "KRMSNorm", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 5.0, "dependencies": ["QKVProj"]},
        {"op_name": "Rope", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 8.0, "dependencies": ["QRMSNorm", "KRMSNorm"]},
        {"op_name": "Reshape", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 3.0, "dependencies": ["QKVProj", "Rope"]},
        {"op_name": "FA", "op_type": "mix_op", "tile_num": 8, "tile_execution_time": 25.0, "dependencies": ["Reshape", "Rope"]},
        {"op_name": "OProj", "op_type": "aic_op", "tile_num": 16, "tile_execution_time": 18.0, "dependencies": ["FA"]},
        {"op_name": "AddRMSNorm2", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 5.0, "dependencies": ["AddRMSNorm1", "OProj"]},
        {"op_name": "Gate", "op_type": "aic_op", "tile_num": 1, "tile_execution_time": 10.0, "dependencies": ["AddRMSNorm2"]},
        {"op_name": "TopK", "op_type": "aiv_op", "tile_num": 1, "tile_execution_time": 12.0, "dependencies": ["Gate"]},
        {"op_name": "InitRouting", "op_type": "aiv_op", "tile_num": 8, "tile_execution_time": 8.0, "dependencies": ["TopK", "AddRMSNorm2"]},
    ]
    
    # 创建配置
    config = SimulationConfig()
    
    # 使用默认的Round Robin策略
    print("=== 使用默认Round Robin策略 ===")
    simulator = MegakernelSimulator(config, op_graph)
    trace_events = simulator.run()
    
    from datetime import datetime
    trace_file = "megakernel_trace_" + datetime.now().strftime("%Y%m%d%H%M%S") + ".json"
    with open(trace_file, "w") as f:
        json.dump(trace_events, f, indent=2)
    
    print(f"\n生成了 {len(trace_events)} 个事件")
    print(f"总执行时间: {simulator.current_time:.2f} 微秒")
    print("结果已保存到 megakernel_trace.json")
    print("\n可以使用 chrome://tracing 查看结果")
