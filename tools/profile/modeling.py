import json
from typing import List, Dict, Optional
from enum import Enum
import heapq

class CoreType(Enum):
    """计算核类型"""
    AIV = "aiv_op"
    AIC = "aic_op"

class EventType(Enum):
    """事件类型"""
    CPU_AVAILABLE = "cpu_available"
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
        self.dispatch_end_time = None
        self.compute_start_time = None
        self.compute_end_time = None
        self.notify_start_time = None
        self.notify_complete_time = None
        self.dependency_start_time = None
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
        self.next_available_time = 0.0

class CPU:
    """CPU调度器"""
    def __init__(self, cpu_id: int, assigned_cores: List[ComputeCore]):
        self.cpu_id = cpu_id
        self.assigned_cores = assigned_cores
        self.next_available_time = 0.0
        self.pending_notify_tasks = []
        
        # 按类型分组cores，用于顺序分配
        self.aic_cores = [c for c in assigned_cores if c.core_type == CoreType.AIC]
        self.aiv_cores = [c for c in assigned_cores if c.core_type == CoreType.AIV]
        self.next_core_index = {CoreType.AIV: 0, CoreType.AIC: 0}
    
    def get_next_core(self, core_type: CoreType) -> Optional[ComputeCore]:
        """顺序获取下一个计算核"""
        if core_type == CoreType.AIC:
            cores = self.aic_cores
        else:
            cores = self.aiv_cores
        
        if not cores:
            return None
        
        # 顺序选择下一个core
        idx = self.next_core_index[core_type]
        core = cores[idx]
        
        # 更新索引（循环）
        self.next_core_index[core_type] = (idx + 1) % len(cores)
        
        return core
    
    def has_core_type(self, core_type: CoreType) -> bool:
        """检查是否有指定类型的core"""
        if core_type == CoreType.AIC:
            return len(self.aic_cores) > 0
        else:
            return len(self.aiv_cores) > 0

class OpGraphScheduler:
    """Op图调度系统"""
    def __init__(self, num_cpus: int, num_aiv_cores: int, num_aic_cores: int,
                 cpu_dispatch_latency: float = 10.0,
                 cpu_notify_latency: float = 5.0,
                 aicpu_dependency_latency: float = 8.0,
                 compute_latency_per_tile: float = 2.0):
        """初始化调度系统"""
        self.num_cpus = num_cpus
        self.cpu_dispatch_latency = cpu_dispatch_latency
        self.cpu_notify_latency = cpu_notify_latency
        self.aicpu_dependency_latency = aicpu_dependency_latency
        self.compute_latency_per_tile = compute_latency_per_tile
        
        # 创建计算核
        self.aic_cores = [ComputeCore(i, CoreType.AIC) for i in range(num_aic_cores)]
        self.aiv_cores = [ComputeCore(i + num_aic_cores, CoreType.AIV) 
                          for i in range(num_aiv_cores)]
        
        # 为每个CPU分配计算核
        self.cpus = []
        cores_per_cpu = int((len(self.aic_cores) + num_cpus - 1) / num_cpus)
        
        for cpu_id in range(num_cpus):
            start_idx = cpu_id * cores_per_cpu
            end_idx = min(start_idx + cores_per_cpu, len(self.aic_cores))
            assigned_cores = self.aic_cores[start_idx: end_idx]
            assigned_cores += self.aiv_cores[start_idx * 2: end_idx * 2]
            self.cpus.append(CPU(cpu_id, assigned_cores))
        
        # 打印CPU core分配信息
        print(f"\n核心分配情况:")
        print(f"  AIC cores总数: {num_aic_cores} 个 (ID: 0-{num_aic_cores-1})")
        print(f"  AIV cores总数: {num_aiv_cores} 个 (ID: {num_aic_cores}-{num_aic_cores+num_aiv_cores-1})")
        for cpu in self.cpus:
            aic_count = len(cpu.aic_cores)
            aiv_count = len(cpu.aiv_cores)
            aic_ids = [c.core_id for c in cpu.aic_cores]
            aiv_ids = [c.core_id for c in cpu.aiv_cores]
            print(f"  CPU{cpu.cpu_id}: {aic_count}个AIC {aic_ids}, {aiv_count}个AIV {aiv_ids}")
        
        # Op图相关
        self.ops = {}
        self.scoreboard = {}
        self.ready_ops = set()
        self.completed_ops = set()
        
        # 事件队列
        self.event_queue = []
        self.current_time = 0.0
        
        # 执行记录
        self.tile_execution_log = []
        self.op_execution_log = []
        
        # Chrome Trace事件记录
        self.trace_events = []
        
        # 待调度的tiles队列（全局共享）
        self.pending_tiles = []
        
        # 全局dispatch锁（确保dispatch串行）
        self.global_dispatch_available_time = 0.0
    
    def add_op(self, op_name: str, op_type: str, tile_num: int, dependencies: List[str] = None):
        """添加算子到op图"""
        op = Op(op_name, op_type, tile_num, dependencies)
        self.ops[op_name] = op
        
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
    
    def _add_trace_event(self, name: str, cat: str, tid: int, ts: float, dur: float, args: Dict = None):
        """添加Chrome Trace事件"""
        if cat == "aicpu_op":
            pid = "1234"
        else:
            pid = "5678"
        event = {
            "ph": "X",
            "cat": cat,
            "name": name,
            "pid": pid,
            "tid": str(tid),
            "ts": round(ts, 2),
            "dur": round(dur, 2)
        }
        if args:
            event["args"] = args
        self.trace_events.append(event)
    
    def schedule(self) -> Dict:
        """执行调度"""
        # 重置状态
        self.event_queue = []
        self.current_time = 0.0
        self.tile_execution_log = []
        self.op_execution_log = []
        self.completed_ops = set()
        self.pending_tiles = []
        self.trace_events = []
        self.global_dispatch_available_time = 0.0  # 重置全局dispatch锁
        
        for op in self.ops.values():
            op.completed_tiles = 0
            op.dispatched_tiles = 0
            op.all_tiles_completed = False
        
        for cpu in self.cpus:
            cpu.next_available_time = 0.0
            cpu.pending_notify_tasks = []
            cpu.next_core_index = {CoreType.AIV: 0, CoreType.AIC: 0}
            for core in cpu.assigned_cores:
                core.next_available_time = 0.0
        
        # 将所有ready的op的tiles加入待调度队列
        self._update_pending_tiles()
        
        # 初始化：所有CPU可用
        for cpu in self.cpus:
            heapq.heappush(self.event_queue, 
                          Event(0.0, EventType.CPU_AVAILABLE, {"cpu_id": cpu.cpu_id}))
        
        # 事件循环
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.current_time = event.time
            
            if event.event_type == EventType.CPU_AVAILABLE:
                self._handle_cpu_available(event)
            elif event.event_type == EventType.TILE_COMPUTE_COMPLETE:
                self._handle_tile_compute_complete(event)
        
        return self._generate_report()
    
    def _update_pending_tiles(self):
        """更新待调度的tiles队列"""
        for op_name in list(self.ready_ops):
            op = self.ops[op_name]
            while op.dispatched_tiles < op.tile_num:
                tile_id = op.dispatched_tiles
                self.pending_tiles.append((op_name, tile_id))
                op.dispatched_tiles += 1
    
    def _handle_cpu_available(self, event: Event):
        """处理CPU可用事件"""
        cpu_id = event.data["cpu_id"]
        cpu = self.cpus[cpu_id]
        
        # 最高优先级：处理pending的notify任务（checkComplete + resolveDep）
        if cpu.pending_notify_tasks:
            pending_task = cpu.pending_notify_tasks.pop(0)
            self._process_notify_and_resolve(cpu, pending_task)
            return  # checkComplete和resolveDep是连续的，处理完后返回
        
        # 如果没有pending notify，尝试从全局队列取新的tile进行dispatch
        if not self.pending_tiles:
            return
        
        # 检查这个CPU是否有对应类型的core
        tile_taken = None
        tile_index = None
        
        for idx, (op_name, tile_id) in enumerate(self.pending_tiles):
            op = self.ops[op_name]
            
            # 确定核心类型
            if op.op_type == "aiv_op":
                core_type = CoreType.AIV
            elif op.op_type == "aic_op":
                core_type = CoreType.AIC
            else:
                continue
            
            # 检查这个CPU是否有对应类型的core
            if cpu.has_core_type(core_type):
                tile_taken = (op_name, tile_id)
                tile_index = idx
                break
        
        if tile_taken is None:
            # 这个CPU没有合适的core来处理任何pending task
            return
        
        # 从队列中移除这个tile
        self.pending_tiles.pop(tile_index)
        op_name, tile_id = tile_taken
        
        op = self.ops[op_name]
        tile = op.tiles[tile_id]
        
        # 确定核心类型
        if op.op_type == "aiv_op":
            core_type = CoreType.AIV
        elif op.op_type == "aic_op":
            core_type = CoreType.AIC
        else:
            return
        
        # 选择计算核（顺序分配）
        compute_core = cpu.get_next_core(core_type)
        
        if compute_core is None:
            print(f"错误: CPU{cpu.cpu_id} 应该有 {core_type.value} 类型的核心")
            return
        
        # CPU开始下发tile（CPU忙碌）
        # 关键：dispatch需要串行，所以要考虑全局dispatch锁
        dispatch_start_time = max(self.current_time, 
                                  cpu.next_available_time,
                                  self.global_dispatch_available_time)
        dispatch_end_time = dispatch_start_time + self.cpu_dispatch_latency
        
        # 更新全局dispatch锁（确保下一个dispatch在这个dispatch完成后才能开始）
        self.global_dispatch_available_time = dispatch_end_time
        
        # 添加CPU dispatch trace事件
        self._add_trace_event(
            name=f"dispatch",
            cat="aicpu_op",
            tid=cpu_id,
            ts=dispatch_start_time,
            dur=self.cpu_dispatch_latency,
            args={
                "op_name": op_name,
                "tile_id": tile_id,
                "target_core": compute_core.core_id
            }
        )
        
        # 更新CPU的下次可用时间
        cpu.next_available_time = dispatch_end_time
        
        # 计算核开始计算的时间
        compute_start_time = max(dispatch_end_time, compute_core.next_available_time)
        compute_duration = self.compute_latency_per_tile
        compute_end_time = compute_start_time + compute_duration
        
        # 添加Core compute trace事件
        self._add_trace_event(
            name=f"{op_name}",
            cat=op.op_type,
            tid=compute_core.core_id,
            ts=compute_start_time,
            dur=compute_duration,
            args={
                "op_name": op_name,
                "tile_id": tile_id,
                "cpu_id": cpu_id
            }
        )
        
        # 更新core的下次可用时间
        compute_core.next_available_time = compute_end_time
        
        # 记录tile信息
        tile.dispatch_start_time = dispatch_start_time
        tile.dispatch_end_time = dispatch_end_time
        tile.compute_start_time = compute_start_time
        tile.compute_end_time = compute_end_time
        
        # 添加计算完成事件
        heapq.heappush(self.event_queue,
                      Event(compute_end_time, EventType.TILE_COMPUTE_COMPLETE,
                            {"op_name": op_name, "tile_id": tile_id,
                             "cpu_id": cpu_id, "core_id": compute_core.core_id}))
        
        # CPU完成下发后再次可用
        heapq.heappush(self.event_queue,
                      Event(dispatch_end_time, EventType.CPU_AVAILABLE,
                            {"cpu_id": cpu_id}))
        
        # 如果还有pending tiles，触发其他空闲CPU尝试dispatch
        if self.pending_tiles:
            for other_cpu in self.cpus:
                if other_cpu.cpu_id != cpu_id and other_cpu.next_available_time <= dispatch_end_time:
                    heapq.heappush(self.event_queue,
                                  Event(dispatch_end_time, EventType.CPU_AVAILABLE,
                                        {"cpu_id": other_cpu.cpu_id}))
    
    def _handle_tile_compute_complete(self, event: Event):
        """处理tile计算完成事件 - 立即中断CPU"""
        op_name = event.data["op_name"]
        tile_id = event.data["tile_id"]
        cpu_id = event.data["cpu_id"]
        core_id = event.data["core_id"]
        
        cpu = self.cpus[cpu_id]
        
        # tile计算完成，立即中断CPU（最高优先级）
        # 使用insert(0)确保在队列最前面
        cpu.pending_notify_tasks.insert(0, {
            "op_name": op_name,
            "tile_id": tile_id,
            "cpu_id": cpu_id,
            "core_id": core_id,
            "complete_time": self.current_time
        })
        
        # 立即触发CPU处理checkComplete
        # 无论CPU当前状态如何，都在CPU当前操作完成后立即处理
        trigger_time = cpu.next_available_time
        
        heapq.heappush(self.event_queue,
                      Event(trigger_time, EventType.CPU_AVAILABLE,
                            {"cpu_id": cpu_id}))
    
    def _process_notify_and_resolve(self, cpu: CPU, task: Dict):
        """CPU处理notify和resolve任务 - checkComplete和resolveDep连续执行"""
        op_name = task["op_name"]
        tile_id = task["tile_id"]
        cpu_id = task["cpu_id"]
        core_id = task["core_id"]
        
        # ========== 第一步：checkComplete ==========
        notify_start_time = max(self.current_time, cpu.next_available_time)
        notify_end_time = notify_start_time + self.cpu_notify_latency
        
        # 添加CPU notify trace事件
        self._add_trace_event(
            name=f"checkComplete",
            cat="aicpu_op",
            tid=cpu_id,
            ts=notify_start_time,
            dur=self.cpu_notify_latency,
            args={
                "op_name": op_name,
                "tile_id": tile_id,
                "core_id": core_id
            }
        )
        
        # 更新CPU的下次可用时间
        cpu.next_available_time = notify_end_time
        
        op = self.ops[op_name]
        tile = op.tiles[tile_id]
        tile.notify_start_time = notify_start_time
        tile.notify_complete_time = notify_end_time
        
        # ========== 第二步：resolveDep（立即连续执行）==========
        dependency_start_time = notify_end_time  # 紧接着checkComplete
        dependency_end_time = dependency_start_time + self.aicpu_dependency_latency
        
        # 添加CPU dependency trace事件
        self._add_trace_event(
            name=f"resolveDep",
            cat="aicpu_op",
            tid=cpu_id,
            ts=dependency_start_time,
            dur=self.aicpu_dependency_latency,
            args={
                "op_name": op_name,
                "tile_id": tile_id
            }
        )
        
        # 更新CPU的下次可用时间
        cpu.next_available_time = dependency_end_time
        
        tile.dependency_start_time = dependency_start_time
        tile.dependency_resolved_time = dependency_end_time
        
        # ========== tile完全完成 ==========
        # 更新当前时间到dependency完成时刻
        self.current_time = dependency_end_time
        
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
            "dispatch_end_time": round(tile.dispatch_end_time, 2),
            "compute_start_time": round(tile.compute_start_time, 2),
            "compute_end_time": round(tile.compute_end_time, 2),
            "notify_complete_time": round(tile.notify_complete_time, 2),
            "dependency_resolved_time": round(tile.dependency_resolved_time, 2),
            "total_latency": round(tile.dependency_resolved_time - tile.dispatch_start_time, 2),
            "core_wait_time": round(tile.compute_start_time - tile.dispatch_end_time, 2),
            "cpu_process_time": round(tile.dependency_resolved_time - tile.compute_end_time, 2)
        }
        self.tile_execution_log.append(tile_record)
        
        # 检查该op的所有tile是否都完成了
        if op.completed_tiles == op.tile_num and not op.all_tiles_completed:
            op.all_tiles_completed = True
            self.completed_ops.add(op_name)
            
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
            
            print(f"[{self.current_time:.2f}μs] Op '{op_name}' 所有tiles完成")
            
            # 更新依赖该op的其他op的scoreboard
            newly_ready_ops = []
            for other_op_name, other_op in self.ops.items():
                if op_name in other_op.dependencies:
                    self.scoreboard[other_op_name] -= 1
                    
                    if self.scoreboard[other_op_name] == 0:
                        self.ready_ops.add(other_op_name)
                        newly_ready_ops.append(other_op_name)
                        print(f"[{self.current_time:.2f}μs] Op '{other_op_name}' "
                              f"依赖已满足 (scoreboard=0)，加入ready队列")
            
            # 如果有新的ready op，更新pending tiles
            if newly_ready_ops:
                self._update_pending_tiles()
        
        # CPU完成checkComplete和resolveDep后再次可用
        heapq.heappush(self.event_queue,
                      Event(dependency_end_time, EventType.CPU_AVAILABLE,
                            {"cpu_id": cpu_id}))
        
        # 如果还有pending tiles，触发其他空闲CPU尝试dispatch
        if self.pending_tiles:
            for other_cpu in self.cpus:
                if other_cpu.cpu_id != cpu_id and other_cpu.next_available_time <= dependency_end_time:
                    heapq.heappush(self.event_queue,
                                  Event(dependency_end_time, EventType.CPU_AVAILABLE,
                                        {"cpu_id": other_cpu.cpu_id}))
    
    def _generate_report(self) -> Dict:
        """生成执行报告"""
        # 统计CPU利用率
        cpu_utilization = {}
        for cpu in self.cpus:
            cpu_utilization[f"CPU{cpu.cpu_id}"] = {
                "total_busy_time": round(cpu.next_available_time, 2),
                "utilization": round(cpu.next_available_time / self.current_time * 100, 2) if self.current_time > 0 else 0
            }
        
        # 统计core利用率
        core_utilization = {}
        for cpu in self.cpus:
            for core in cpu.assigned_cores:
                core_utilization[f"Core{core.core_id}"] = {
                    "type": core.core_type.value,
                    "cpu_id": cpu.cpu_id,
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
            "cpu_utilization": cpu_utilization,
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
    
    def export_trace(self, filename: str = "trace.json"):
        """导出Chrome Trace格式文件"""
        # 添加进程名称
        self.trace_events.append({
            "name": "process_name",
            "pid": 1234,
            "tid": 0,
            "ph": "M",
            "args": {
                "name": "AICPU"
            }
        })
        self.trace_events.append({
            "name": "process_name",
            "pid": 5678,
            "tid": 0,
            "ph": "M",
            "args": {
                "name": "AICore"
            }
        })

        # 设置线程排序
        base_pattern = {
            "name": "thread_sort_index",
            "ph": "M",
            "pid": 5678,
            "tid": 0,
            "args": {"sort_index": 0}
        }
        import copy
        for tid in range(len(self.aic_cores) + len(self.aiv_cores)):
            sort_info = copy.deepcopy(base_pattern)
            sort_info["tid"] = tid
            sort_info["args"]["sort_index"] = tid
            self.trace_events.append(sort_info)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.trace_events, f, indent=2)
        
        print(f"\nChrome Trace文件已导出到 {filename}")
        print(f"可以在 chrome://tracing 或 https://ui.perfetto.dev/ 中打开查看")
        print(f"总共 {len(self.trace_events)} 个事件")
        
        return self.trace_events
    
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
    
    def print_resource_utilization(self):
        """打印资源利用率"""
        report = self._generate_report()
        
        print("\n" + "=" * 100)
        print("CPU利用率统计")
        print("=" * 100)
        for cpu_name, stats in sorted(report["cpu_utilization"].items()):
            print(f"{cpu_name}: 忙碌时间 {stats['total_busy_time']:.2f}μs, "
                  f"利用率 {stats['utilization']:.2f}%")
        
        print("\n" + "=" * 100)
        print("计算核利用率统计")
        print("=" * 100)
        for core_name, stats in sorted(report["core_utilization"].items()):
            print(f"{core_name} ({stats['type']}, 属于CPU{stats['cpu_id']}): "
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


# ============ 使用示例 ============
if __name__ == "__main__":
    # 创建调度器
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
    op_graph = [
        {"op_name": "conv1", "op_type": "aiv_op", "tile_num": 12, "dependencies": []},
        {"op_name": "relu1", "op_type": "aiv_op", "tile_num": 12, "dependencies": ["conv1"]},
        {"op_name": "pool1", "op_type": "aic_op", "tile_num": 12, "dependencies": ["relu1"]},
        
        {"op_name": "conv2", "op_type": "aiv_op", "tile_num": 12, "dependencies": []},
        {"op_name": "relu2", "op_type": "aiv_op", "tile_num": 12, "dependencies": ["conv2"]},
        
        {"op_name": "concat", "op_type": "aic_op", "tile_num": 24, "dependencies": ["pool1", "relu2"]},
        {"op_name": "fc1", "op_type": "aiv_op", "tile_num": 16, "dependencies": ["concat"]},
    ]
    
    print("=" * 100)
    print("构建Op图...")
    scheduler.build_graph_from_list(op_graph)
    scheduler.visualize_scoreboard()
    
    print(f"\n开始调度执行...\n")
    
    # 执行调度
    report = scheduler.schedule()
    
    # 打印结果
    scheduler.print_summary()
    scheduler.print_resource_utilization()
    
    print("\n" + "=" * 100)
    print(f"总执行时间: {report['statistics']['total_execution_time']} μs")
    print("=" * 100)
    
    # 导出JSON和Trace
    scheduler.export_json("op_graph_execution.json")
    from datetime import datetime
    current_time = datetime.now().strftime("%Y%m%d%H%M%S")
    scheduler.export_trace("trace_" + current_time + ".json")
    
    # 显示部分trace事件示例
    print("\n" + "=" * 100)
    print("Chrome Trace格式示例（前10个事件）:")
    print("=" * 100)
    for event in scheduler.trace_events[:10]:
        print(json.dumps(event, indent=2))
