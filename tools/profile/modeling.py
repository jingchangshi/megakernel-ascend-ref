import json
from typing import List, Dict, Optional
from enum import Enum
import heapq
from collections import defaultdict

class CoreType(Enum):
    """计算核类型"""
    AIV = "aiv_op"
    AIC = "aic_op"

class EventType(Enum):
    """事件类型"""
    CPU_IDLE = "cpu_idle"
    TILE_COMPUTE_COMPLETE = "tile_compute_complete"

class Event:
    """事件"""
    def __init__(self, time: float, event_type: EventType, data: Dict):
        self.time = time
        self.event_type = event_type
        self.data = data
    
    def __lt__(self, other):
        return self.time < other.time

class Tile:
    """Tile任务"""
    def __init__(self, op_name: str, tile_id: int):
        self.op_name = op_name
        self.tile_id = tile_id
        self.dispatch_start_time = None
        self.compute_start_time = None
        self.compute_end_time = None
        self.dependency_resolved_time = None

class Op:
    """算子"""
    def __init__(self, op_name: str, op_type: str, tile_num: int, dependencies: List[str] = None):
        self.op_name = op_name
        self.op_type = op_type
        self.tile_num = tile_num
        self.dependencies = dependencies if dependencies else []
        self.tiles = [Tile(op_name, i) for i in range(tile_num)]
        self.completed_tiles = 0
        self.dispatched_tiles = 0
        self.all_tiles_completed = False

class ComputeCore:
    """计算核"""
    def __init__(self, core_id: int, core_type: CoreType):
        self.core_id = core_id
        self.core_type = core_type
        self.next_available_time = 0.0  # 下次可用时间

class CPU:
    """CPU调度器"""
    def __init__(self, cpu_id: int, assigned_cores: List[ComputeCore]):
        self.cpu_id = cpu_id
        self.assigned_cores = assigned_cores
        self.round_robin_index = {CoreType.AIV: 0, CoreType.AIC: 0}
    
    def get_next_core(self, core_type: CoreType) -> Optional[ComputeCore]:
        """使用round robin策略获取下一个计算核（不管是否busy）"""
        cores_of_type = [core for core in self.assigned_cores 
                         if core.core_type == core_type]
        
        if not cores_of_type:
            return None
        
        # Round robin选择
        index = self.round_robin_index[core_type]
        selected_core = cores_of_type[index]
        
        # 更新round robin索引
        self.round_robin_index[core_type] = (index + 1) % len(cores_of_type)
        
        return selected_core

class OpGraphScheduler:
    """Op图调度系统（支持DAG和Scoreboard）"""
    def __init__(self, num_cpus: int, num_aiv_cores: int, num_aic_cores: int,
                 cpu_dispatch_latency: float = 10.0,
                 cpu_notify_latency: float = 5.0,
                 aicpu_dependency_latency: float = 8.0, # 解依赖花费的时间
                 compute_latency_per_tile: float = 2.0):
        """初始化调度系统"""
        self.num_cpus = num_cpus
        self.cpu_dispatch_latency = cpu_dispatch_latency
        self.cpu_notify_latency = cpu_notify_latency
        self.aicpu_dependency_latency = aicpu_dependency_latency
        self.compute_latency_per_tile = compute_latency_per_tile
        
        # 创建计算核
        self.aic_cores = [ComputeCore(i, CoreType.AIC) for i in range(num_aic_cores)]
        self.aiv_cores = [ComputeCore(i + num_aic_cores, CoreType.AIV) for i in range(num_aiv_cores)]
        self.vdc = num_aiv_cores / num_aic_cores
        
        # 为每个CPU分配计算核
        self.cpus = []
        # cores_per_cpu = len(all_cores) // num_cpus
        aics_per_cpu = int((num_aic_cores + num_cpus - 1) / num_cpus)
        
        for cpu_id in range(num_cpus):
            start_idx = cpu_id * aics_per_cpu
            end_idx = min(start_idx + aics_per_cpu, num_aic_cores)
            assigned_cores = self.aic_cores[start_idx:end_idx]
            assigned_cores += self.aiv_cores[start_idx * 2: end_idx * 2]
            self.cpus.append(CPU(cpu_id, assigned_cores))
        
        # Op图相关
        self.ops = {}  # op_name -> Op
        self.scoreboard = {}  # op_name -> 依赖计数
        self.ready_ops = set()  # scoreboard为0的op集合
        self.completed_ops = set()  # 所有tile都完成的op集合
        
        # 事件队列
        self.event_queue = []
        self.current_time = 0.0
        
        # 执行记录
        self.tile_execution_log = []
        self.op_execution_log = []
        
        # CPU轮询索引
        self.cpu_round_robin = 0
        
        # 待调度的tiles队列（按op顺序）
        self.pending_tiles = []  # (op_name, tile_id)
    
    def add_op(self, op_name: str, op_type: str, tile_num: int, dependencies: List[str] = None):
        """添加算子到op图"""
        op = Op(op_name, op_type, tile_num, dependencies)
        self.ops[op_name] = op
        
        # 初始化scoreboard
        if dependencies:
            self.scoreboard[op_name] = len(dependencies)
        else:
            self.scoreboard[op_name] = 0
            self.ready_ops.add(op_name)
    
    def build_graph_from_list(self, op_graph: List[Dict]):
        """从op列表构建图"""
        for op_info in op_graph:
            self.add_op(
                op_info["op_name"],
                op_info["op_type"],
                op_info["tile_num"],
                op_info.get("dependencies", [])
            )
    
    def schedule(self) -> Dict:
        """执行调度"""
        # 重置状态
        self.event_queue = []
        self.current_time = 0.0
        self.tile_execution_log = []
        self.op_execution_log = []
        self.completed_ops = set()
        self.pending_tiles = []
        
        # 重置每个op的状态
        for op in self.ops.values():
            op.completed_tiles = 0
            op.dispatched_tiles = 0
            op.all_tiles_completed = False
        
        # 重置core的可用时间
        for cpu in self.cpus:
            for core in cpu.assigned_cores:
                core.next_available_time = 0.0
        
        # 将所有ready的op的tiles加入待调度队列
        self._update_pending_tiles()
        
        # 初始化：触发调度事件
        heapq.heappush(self.event_queue, 
                      Event(0.0, EventType.CPU_IDLE, {}))
        
        # 事件循环
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.current_time = event.time
            
            if event.event_type == EventType.CPU_IDLE:
                self._handle_cpu_idle(event)
            elif event.event_type == EventType.TILE_COMPUTE_COMPLETE:
                self._handle_tile_compute_complete(event)
        
        return self._generate_report()
    
    def _update_pending_tiles(self):
        """更新待调度的tiles队列"""
        # 将所有ready的op的未调度tiles加入队列
        for op_name in list(self.ready_ops):
            op = self.ops[op_name]
            while op.dispatched_tiles < op.tile_num:
                tile_id = op.dispatched_tiles
                self.pending_tiles.append((op_name, tile_id))
                op.dispatched_tiles += 1
    
    def _handle_cpu_idle(self, event: Event):
        """处理CPU空闲事件 - 批量调度所有待处理的tiles"""
        
        # 如果没有待调度的tiles，结束
        if not self.pending_tiles:
            return
        
        # 遍历所有待调度的tiles，为它们分配core
        tiles_to_schedule = self.pending_tiles.copy()
        self.pending_tiles = []
        
        for op_name, tile_id in tiles_to_schedule:
            op = self.ops[op_name]
            tile = op.tiles[tile_id]
            
            # 确定核心类型
            if op.op_type == "aiv_op":
                core_type = CoreType.AIV
            elif op.op_type == "aic_op":
                core_type = CoreType.AIC
            else:
                continue
            
            # 选择CPU（round robin）
            cpu = self.cpus[self.cpu_round_robin]
            self.cpu_round_robin = (self.cpu_round_robin + 1) % self.num_cpus
            
            # 选择计算核（round robin，不管是否busy）
            compute_core = cpu.get_next_core(core_type)
            
            if compute_core is None:
                print(f"警告: CPU{cpu.cpu_id} 没有 {core_type.value} 类型的核心")
                continue
            
            # 步骤1: CPU下发tile的时间
            dispatch_start_time = self.current_time
            dispatch_end_time = dispatch_start_time + self.cpu_dispatch_latency
            
            # 步骤2: 计算核开始计算的时间
            # 取 max(下发完成时间, core的下次可用时间)
            compute_start_time = max(dispatch_end_time, compute_core.next_available_time)
            compute_duration = self.compute_latency_per_tile
            compute_end_time = compute_start_time + compute_duration
            
            # 更新core的下次可用时间
            compute_core.next_available_time = compute_end_time
            
            # 记录tile信息
            tile.dispatch_start_time = dispatch_start_time
            tile.compute_start_time = compute_start_time
            tile.compute_end_time = compute_end_time
            
            # 添加计算完成事件
            heapq.heappush(self.event_queue,
                          Event(compute_end_time, EventType.TILE_COMPUTE_COMPLETE,
                                {"op_name": op_name, "tile_id": tile_id,
                                 "cpu_id": cpu.cpu_id, "core_id": compute_core.core_id}))
    
    def _handle_tile_compute_complete(self, event: Event):
        """处理tile计算完成事件"""
        op_name = event.data["op_name"]
        tile_id = event.data["tile_id"]
        cpu_id = event.data["cpu_id"]
        core_id = event.data["core_id"]
        
        op = self.ops[op_name]
        tile = op.tiles[tile_id]
        
        # 步骤3: CPU感知到计算完成
        notify_end_time = self.current_time + self.cpu_notify_latency
        
        # 步骤4: AICPU执行依赖解析
        dependency_resolved_time = notify_end_time + self.aicpu_dependency_latency
        tile.dependency_resolved_time = dependency_resolved_time
        
        # tile完成
        op.completed_tiles += 1
        
        # 记录tile执行日志
        tile_record = {
            "op_name": op_name,
            "tile_id": tile_id,
            "op_type": op.op_type,
            "cpu_id": cpu_id,
            "core_id": core_id,
            "dispatch_start_time": round(tile.dispatch_start_time, 2),
            "compute_start_time": round(tile.compute_start_time, 2),
            "compute_duration": round(compute_duration if 'compute_duration' in locals() else self.compute_latency_per_tile, 2),
            "compute_end_time": round(tile.compute_end_time, 2),
            "dependency_resolved_time": round(dependency_resolved_time, 2),
            "total_latency": round(dependency_resolved_time - tile.dispatch_start_time, 2),
            "wait_time": round(tile.compute_start_time - (tile.dispatch_start_time + self.cpu_dispatch_latency), 2)
        }
        self.tile_execution_log.append(tile_record)
        
        # 检查该op的所有tile是否都完成了
        if op.completed_tiles == op.tile_num and not op.all_tiles_completed:
            op.all_tiles_completed = True
            self.completed_ops.add(op_name)
            
            # 从ready队列移除
            if op_name in self.ready_ops:
                self.ready_ops.remove(op_name)
            
            # 记录op完成信息
            op_start_time = op.tiles[0].dispatch_start_time
            op_end_time = max(t.dependency_resolved_time for t in op.tiles)
            
            op_record = {
                "op_name": op_name,
                "op_type": op.op_type,
                "tile_num": op.tile_num,
                "start_time": round(op_start_time, 2),
                "end_time": round(op_end_time, 2),
                "duration": round(op_end_time - op_start_time, 2)
            }
            self.op_execution_log.append(op_record)
            
            print(f"[{dependency_resolved_time:.2f}μs] Op '{op_name}' 所有tiles完成")
            
            # 更新依赖该op的其他op的scoreboard
            newly_ready_ops = []
            for other_op_name, other_op in self.ops.items():
                if op_name in other_op.dependencies:
                    self.scoreboard[other_op_name] -= 1
                    
                    # 如果scoreboard变为0，加入ready队列
                    if self.scoreboard[other_op_name] == 0:
                        self.ready_ops.add(other_op_name)
                        newly_ready_ops.append(other_op_name)
                        print(f"[{dependency_resolved_time:.2f}μs] Op '{other_op_name}' "
                              f"依赖已满足 (scoreboard=0)，加入ready队列")
            
            # 如果有新的ready op，更新pending tiles并触发调度
            if newly_ready_ops:
                self._update_pending_tiles()
                heapq.heappush(self.event_queue,
                              Event(dependency_resolved_time, EventType.CPU_IDLE, {}))
    
    def _generate_report(self) -> Dict:
        """生成执行报告"""
        # 统计core利用率
        core_utilization = {}
        for cpu in self.cpus:
            for core in cpu.assigned_cores:
                core_utilization[f"Core{core.core_id}"] = {
                    "type": core.core_type.value,
                    "total_busy_time": round(core.next_available_time, 2),
                    "utilization": round(core.next_available_time / self.current_time * 100, 2) if self.current_time > 0 else 0
                }
        
        return {
            "system_config": {
                "num_cpus": self.num_cpus,
                "num_aiv_cores": len(self.aiv_cores),
                "num_aic_cores": len(self.aic_cores),
                "latencies": {
                    "cpu_dispatch": self.cpu_dispatch_latency,
                    "cpu_notify": self.cpu_notify_latency,
                    "aicpu_dependency": self.aicpu_dependency_latency,
                    "compute_per_tile": self.compute_latency_per_tile
                }
            },
            "op_graph": {
                op_name: {
                    "op_type": op.op_type,
                    "tile_num": op.tile_num,
                    "dependencies": op.dependencies
                }
                for op_name, op in self.ops.items()
            },
            "statistics": {
                "total_ops": len(self.ops),
                "total_tiles": sum(op.tile_num for op in self.ops.values()),
                "total_execution_time": round(self.current_time, 2)
            },
            "core_utilization": core_utilization,
            "op_execution_summary": sorted(self.op_execution_log, 
                                          key=lambda x: x["start_time"]),
            "tile_execution_details": sorted(self.tile_execution_log,
                                           key=lambda x: (x["op_name"], x["tile_id"]))
        }
    
    def export_json(self, filename: str = "op_graph_execution.json"):
        """导出执行日志为JSON文件"""
        report = self._generate_report()
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report
    
    def print_summary(self):
        """打印执行摘要"""
        print("\n" + "=" * 100)
        print("Op执行摘要")
        print("=" * 100)
        
        for op_record in sorted(self.op_execution_log, key=lambda x: x["start_time"]):
            print(f"\nOp: {op_record['op_name']}")
            print(f"  类型: {op_record['op_type']}")
            print(f"  Tile数量: {op_record['tile_num']}")
            print(f"  开始时间: {op_record['start_time']:.2f} μs")
            print(f"  结束时间: {op_record['end_time']:.2f} μs")
            print(f"  持续时间: {op_record['duration']:.2f} μs")
    
    def print_core_utilization(self):
        """打印核心利用率"""
        report = self._generate_report()
        
        print("\n" + "=" * 100)
        print("计算核利用率统计")
        print("=" * 100)
        
        for core_name, stats in sorted(report["core_utilization"].items()):
            print(f"{core_name} ({stats['type']}): "
                  f"忙碌时间 {stats['total_busy_time']:.2f}μs, "
                  f"利用率 {stats['utilization']:.2f}%")
    
    def visualize_scoreboard(self):
        """可视化scoreboard状态"""
        print("\n" + "=" * 100)
        print("初始Scoreboard状态")
        print("=" * 100)
        
        for op_name in sorted(self.ops.keys()):
            deps = self.ops[op_name].dependencies
            score = len(deps)
            deps_str = ", ".join(deps) if deps else "无依赖"
            status = "READY" if score == 0 else "WAITING"
            print(f"Op: {op_name:15s} | Scoreboard: {score} | 状态: {status:8s} | 依赖: [{deps_str}]")
    
    def print_tile_timeline(self, op_name: str = None):
        """打印tile执行时间线"""
        print("\n" + "=" * 100)
        if op_name:
            print(f"Op '{op_name}' 的Tile执行时间线")
            tiles = [t for t in self.tile_execution_log if t['op_name'] == op_name]
        else:
            print("所有Tile执行时间线")
            tiles = self.tile_execution_log
        print("=" * 100)
        
        for tile in sorted(tiles, key=lambda x: x['compute_start_time']):
            wait_str = f"(等待 {tile['wait_time']:.2f}μs)" if tile['wait_time'] > 0 else ""
            print(f"{tile['op_name']:10s} Tile#{tile['tile_id']:2d} | "
                  f"CPU{tile['cpu_id']} Core{tile['core_id']:2d} | "
                  f"下发@{tile['dispatch_start_time']:7.2f}μs → "
                  f"计算@{tile['compute_start_time']:7.2f}μs {wait_str} → "
                  f"完成@{tile['dependency_resolved_time']:7.2f}μs")


# ============ 使用示例 ============
if __name__ == "__main__":
    # 创建调度器：3个CPU，40个AIV核心，20个AIC核心
    scheduler = OpGraphScheduler(
        num_cpus=3,
        num_aiv_cores=40,
        num_aic_cores=20,
        cpu_dispatch_latency=10.0,
        cpu_notify_latency=5.0,
        aicpu_dependency_latency=8.0,
        compute_latency_per_tile=2.0
    )
    
    # 定义Op图
    # batch = 1
    op_graph = [
        {"op_name": "AddRMSNorm1", "op_type": "aiv_op", "tile_num": 1, "dependencies": []},
        {"op_name": "QKVProj", "op_type": "aic_op", "tile_num": 20, "dependencies": ["AddRMSNorm1"]},
        {"op_name": "QRMSNorm", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QKVProj"]},
        {"op_name": "KRMSNorm", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QKVProj"]},
        {"op_name": "Rope", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QRMSNorm", "KRMSNorm"]},
        {"op_name": "Reshape", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QKVProj", "Rope"]},
        {"op_name": "FA", "op_type": "mix_op", "tile_num": 8, "dependencies": ["Reshape", "Rope"]},
        {"op_name": "OProj", "op_type": "aic_op", "tile_num": 16, "dependencies": ["FA"]},
        {"op_name": "AddRMSNorm2", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["AddRMSNorm1", "OProj"]},
        {"op_name": "Gate", "op_type": "aic_op", "tile_num": 1, "dependencies": ["AddRMSNorm2"]},
        {"op_name": "TopK", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["Gate"]},
        {"op_name": "InitRouting", "op_type": "aiv_op", "tile_num": 8, "dependencies": ["TopK", "AddRMSNorm2"]},

    ]
    
    print("构建Op图...")
    scheduler.build_graph_from_list(op_graph)
    
    # 显示scoreboard初始状态
    scheduler.visualize_scoreboard()
    
    print(f"\n系统配置:")
    print(f"  CPU数量: {scheduler.num_cpus}")
    print(f"  AIV核心数量: {len(scheduler.aiv_cores)}")
    print(f"  AIC核心数量: {len(scheduler.aic_cores)}")
    print(f"\n开始调度执行...\n")
    
    # 执行调度
    report = scheduler.schedule()
    
    # 打印摘要
    scheduler.print_summary()
    
    # 打印核心利用率
    scheduler.print_core_utilization()
    
    # 打印部分tile时间线
    print("\n" + "=" * 100)
    print("前20个Tile的执行时间线:")
    print("=" * 100)
    for tile in sorted(report["tile_execution_details"][:20], 
                      key=lambda x: x['compute_start_time']):
        wait_str = f"(等待 {tile['wait_time']:.2f}μs)" if tile['wait_time'] > 0 else ""
        print(f"{tile['op_name']:10s} Tile#{tile['tile_id']:2d} | "
              f"CPU{tile['cpu_id']} Core{tile['core_id']:2d} | "
              f"下发@{tile['dispatch_start_time']:7.2f}μs → "
              f"计算@{tile['compute_start_time']:7.2f}μs {wait_str} → "
              f"完成@{tile['dependency_resolved_time']:7.2f}μs")
    
    print("\n" + "=" * 100)
    print(f"总执行时间: {report['statistics']['total_execution_time']} μs")
    print(f"总Op数量: {report['statistics']['total_ops']}")
    print(f"总Tile数量: {report['statistics']['total_tiles']}")
    print("=" * 100)
    
    # 导出JSON
    scheduler.export_json("op_graph_execution.json")
    print("\n执行日志已导出到 op_graph_execution.json")
    
    # 显示一个op的详细tile时间线
    scheduler.print_tile_timeline("conv1")
