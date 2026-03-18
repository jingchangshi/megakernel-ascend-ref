import simpy
import json
import itertools
from collections import defaultdict, deque
import math

# --- 1. 仿真参数与时延 (单位: 微秒 us) ---
PARAMS = {
    "dispatch_delay": 0.3,        # Tile task 下发时延 (us)
    "readyq_access_delay": 0.2,   # ReadyQ 单次读/写访问时延 (us)
    "resolve_delay": 0.1,         # 解依赖操作本身的时延 (us)
    "interrupt_delay": 0.2,       # AICore 上报 AICPU 时延 (us)
    "num_aic": 20,                # AIC 数量 (ID: 0-19)
    "num_aiv": 40,                # AIV 数量 (ID: 20-59)
    "num_aicpu": 3,               # AICPU 数量
}

# --- 2. Op Graph 输入 ---
OP_GRAPH_INPUT = [
    {"op_name": "AddRMSNorm1", "op_type": "aiv_op", "tile_num": 1, "dependencies": [], "tile_execution_time": 1.0},
    {"op_name": "QKVProj", "op_type": "aic_op", "tile_num": 20, "dependencies": ["AddRMSNorm1"], "tile_execution_time": 5.0},
    {"op_name": "QRMSNorm", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QKVProj"], "tile_execution_time": 3.0},
    {"op_name": "KRMSNorm", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QKVProj"], "tile_execution_time": 3.0},
    {"op_name": "Rope", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QRMSNorm", "KRMSNorm"], "tile_execution_time": 1.0},
    {"op_name": "Reshape", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["QKVProj", "Rope"], "tile_execution_time": 2.0},
    {"op_name": "FA", "op_type": "mix_op", "tile_num": 8, "dependencies": ["Reshape", "Rope"], "tile_execution_time": 10.0},
    {"op_name": "OProj", "op_type": "aic_op", "tile_num": 20, "dependencies": ["FA"], "tile_execution_time": 6.0},
    {"op_name": "AddRMSNorm2", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["AddRMSNorm1", "OProj"], "tile_execution_time": 2.0},
    {"op_name": "Gate", "op_type": "aic_op", "tile_num": 1, "dependencies": ["AddRMSNorm2"], "tile_execution_time": 3.0},
    {"op_name": "TopK", "op_type": "aiv_op", "tile_num": 1, "dependencies": ["Gate"], "tile_execution_time": 3.0},
    {"op_name": "InitRouting", "op_type": "aiv_op", "tile_num": 4, "dependencies": ["TopK", "AddRMSNorm2"], "tile_execution_time": 6.0},
]

# --- 3. 全局计数器和 Trace 列表 ---
TRACE_EVENTS = []
tile_counter = itertools.count() 

def record_event(ph, cat, name, pid, tid, ts, dur=None, args=None):
    """记录符合 Trace Event Format 的事件，ts和dur单位为微秒 (us)"""
    event = {
        "ph": ph,
        "cat": cat,
        "name": name,
        "pid": pid,
        "tid": str(tid), 
        "ts": ts, 
    }
    if dur is not None:
        event["dur"] = dur 
    if args is not None:
        event["args"] = args
    TRACE_EVENTS.append(event)

# --- 4. 核心拓扑结构定义 ---

class CoreGroup:
    def __init__(self, aic_id, num_aic, aicpu_id):
        self.aic_id = aic_id
        self.core_id = aic_id                      
        self.aiv0_id = num_aic + aic_id * 2        
        self.aiv1_id = num_aic + aic_id * 2 + 1    
        self.responsible_aicpu_id = aicpu_id       

# --- 5. 仿真器主体 ---

class Simulator:
    def __init__(self, env, params, op_graph_input):
        self.env = env
        self.params = params
        self.num_aic = params["num_aic"]
        self.num_aiv = params["num_aiv"]
        self.num_aicpu = params["num_aicpu"]
        
        # --- 资源初始化 ---
        self.readyq_mutex = simpy.Resource(env, capacity=1)
        
        self.all_aic_cores = {i: simpy.Resource(env, capacity=1) for i in range(self.num_aic)}
        self.all_aiv_cores = {i: simpy.Resource(env, capacity=1) for i in range(self.num_aic, self.num_aic + self.num_aiv)}
        
        self.aicpu_core_pools = [defaultdict(deque) for _ in range(self.num_aicpu)]
        self.mix_group_stores = [simpy.Store(env) for _ in range(self.num_aicpu)]
        
        # 依赖跟踪 
        self.ready_q = deque()  
        self.op_pending_tiles = {}
        self.op_downstreams = defaultdict(set)
        
        # AICPU 中断等待机制
        self.aicpu_interrupt_stores = [simpy.Store(env) for _ in range(self.num_aicpu)]

        # --- Core Group 静态分配 ---
        self.aic_core_responsibility = {} 
        aic_per_cpu = math.ceil(self.num_aic / self.num_aicpu)
        
        for aic_id in range(self.num_aic):
            aicpu_id = min(aic_id // aic_per_cpu, self.num_aicpu - 1)
            self.aic_core_responsibility[aic_id] = aicpu_id
            
            self.aicpu_core_pools[aicpu_id]["aic"].append(aic_id)
            
            aiv0_id = self.num_aic + aic_id * 2
            aiv1_id = self.num_aic + aic_id * 2 + 1
            self.aicpu_core_pools[aicpu_id]["aiv"].append(aiv0_id)
            self.aicpu_core_pools[aicpu_id]["aiv"].append(aiv1_id)
            
            group = CoreGroup(aic_id, self.num_aic, aicpu_id)
            self.mix_group_stores[aicpu_id].put(group)


        self._preprocess_graph(op_graph_input)

    # --- 6. 辅助方法 ---

    def _preprocess_graph(self, op_graph_input):
        for op_info in op_graph_input:
            op_name = op_info["op_name"]
            self.op_pending_tiles[op_name] = op_info["tile_num"]
            for dep_op_name in op_info["dependencies"]:
                self.op_downstreams[dep_op_name].add(op_name)

        for op_info in op_graph_input:
            op_name = op_info["op_name"]
            if not op_info["dependencies"]:
                for i in range(op_info["tile_num"]):
                    tile_global_id = next(tile_counter) 
                    tile_local_id = i 
                    op_type = op_info["op_type"]
                    
                    target_group_id = i % self.num_aic 
                    responsible_aicpu_id = self.aic_core_responsibility.get(target_group_id, 0)
                    
                    self.ready_q.append({
                        "id": tile_global_id,
                        "op_name": op_name,
                        "op_type": op_type,
                        "exec_time": op_info["tile_execution_time"],
                        "target_aicpu_id": responsible_aicpu_id,
                        "tile_local_id": tile_local_id
                    })

    def _get_core_resources_and_id(self, op_type, aicpu_id):
        if op_type == "mix_op":
            group_request = self.mix_group_stores[aicpu_id].get()
            return {"type": "mix", "requests": [group_request], "core_id": -1}

        core_pool = self.aicpu_core_pools[aicpu_id][op_type.split('_')[0]]
        
        if not core_pool:
            return None 
            
        core_id = core_pool.popleft() 
        
        if op_type == "aic_op":
            core_resource = self.all_aic_cores[core_id]
        else: 
            core_resource = self.all_aiv_cores[core_id]
            
        return {"type": op_type, "requests": [core_resource.request()], "core_id": core_id}

    def _release_core_resources(self, core_id, op_type, core_requests, core_group=None):
        if op_type == "mix_op":
            aicpu_id = core_group.responsible_aicpu_id
            self.mix_group_stores[aicpu_id].put(core_group)
            
            self.aicpu_core_pools[aicpu_id]["aic"].append(core_group.core_id)
            self.aicpu_core_pools[aicpu_id]["aiv"].append(core_group.aiv0_id)
            self.aicpu_core_pools[aicpu_id]["aiv"].append(core_group.aiv1_id)
            
            for req in core_requests:
                req.resource.release(req)
            
        else: 
            if core_id < self.num_aic: 
                aicpu_id = self.aic_core_responsibility.get(core_id, -1)
            else: 
                aic_id = (core_id - self.num_aic) // 2 
                aicpu_id = self.aic_core_responsibility.get(aic_id, -1)
            
            if aicpu_id != -1:
                core_pool_type = op_type.split('_')[0]
                self.aicpu_core_pools[aicpu_id][core_pool_type].append(core_id)
            
            core_requests[0].resource.release(core_requests[0])


    def _tile_execution_process(self, tile, aicpu_id, core_requests, resource_type, core_id):
        """Tile 任务在 Core 上的执行过程"""
        
        op_name = tile["op_name"]
        tile_local_id = tile["tile_local_id"]
        op_type = tile["op_type"]
        
        execution_duration = tile["exec_time"]
        start_ts = self.env.now
        
        
        if op_type == "mix_op":
            core_group = core_requests[0] 
            yield self.env.timeout(execution_duration)
            
            # 1. 记录 Mix Op 的三个子事件 (执行时间严格等于 tile_execution_time)
            record_event(ph="X", cat="mix_op_aic", name=f"{op_name}_tile{tile_local_id}_AIC", pid="5678", 
                         tid=core_group.core_id, ts=start_ts, dur=execution_duration,
                         args={"op_name": op_name, "tile_id": tile_local_id})
            record_event(ph="X", cat="mix_op_aiv", name=f"{op_name}_tile{tile_local_id}_AIV0", pid="5678", 
                         tid=core_group.aiv0_id, ts=start_ts, dur=execution_duration,
                         args={"op_name": op_name, "tile_id": tile_local_id})
            record_event(ph="X", cat="mix_op_aiv", name=f"{op_name}_tile{tile_local_id}_AIV1", pid="5678", 
                         tid=core_group.aiv1_id, ts=start_ts, dur=execution_duration,
                         args={"op_name": op_name, "tile_id": tile_local_id})
            
            # 2. 释放资源 
            simpy_reqs = [core_group.aic_req_handle, core_group.aiv0_req_handle, core_group.aiv1_req_handle]
            self._release_core_resources(-1, op_type, simpy_reqs, core_group=core_group)
            
            target_core = core_group.core_id 
        
        else: # aic_op or aiv_op
            yield self.env.timeout(execution_duration)
            
            # 1. 记录单核 Op 事件 
            record_event(ph="X", cat=op_type, name=f"{op_name}_tile{tile_local_id}", pid="5678", 
                         tid=core_id, ts=start_ts, dur=execution_duration,
                         args={"op_name": op_name, "tile_id": tile_local_id})
            
            # 2. 释放资源
            self._release_core_resources(core_id, op_type, core_requests)
            target_core = core_id 
            
        # 3. AICore 上报 AICPU (发起中断)
        interrupt_start_ts = self.env.now
        interrupt_duration = self.params["interrupt_delay"]
        yield self.env.timeout(interrupt_duration)
        interrupt_end_ts = self.env.now 

        # 记录中断上报时延 (dur 严格等于 0.2 us)
        record_event(
            ph="X", cat="aicore_interrupt", name="interrupt_report", pid="5678", 
            tid=target_core, ts=interrupt_start_ts, dur=interrupt_duration,
            args={"op_name": op_name, "tile_id": tile_local_id}
        )
        
        # 4. 将完成信息发送给对应的 AICPU 
        self.aicpu_interrupt_stores[aicpu_id].put({
            "op_name": op_name, 
            "tile_local_id": tile_local_id, 
            "target_core": target_core,
            "op_type": op_type,
            "report_time": interrupt_end_ts 
        })

    # --- 7. AICPU 进程 ---

    def _aicpu_process(self, aicpu_id):
        
        while True:
            # 1. 优先处理中断
            if self.aicpu_interrupt_stores[aicpu_id].items:
                yield self.env.process(self._handle_interrupt(aicpu_id))
                continue 
            
            # 2. 获取任务 (从 ReadyQ)
            tile_to_dispatch = None
            
            # Step A: 获取 ReadyQ 锁
            req_ts = self.env.now
            with self.readyq_mutex.request() as req:
                yield req
                wait_lock_dur = self.env.now - req_ts
                
                # 记录 ReadyQ 互斥锁等待时间 (dur 是波动的)
                if wait_lock_dur > 1e-9: 
                    record_event(
                        ph="X", cat="aicpu_timing", name="readyq_lock_wait", pid="1234", 
                        tid=aicpu_id, ts=req_ts, dur=wait_lock_dur, args={"action": "read"}
                    )
                
                # Step B: 访问 ReadyQ (单次访问，时延 0.2 us)
                access_duration = self.params["readyq_access_delay"]
                access_start = self.env.now
                yield self.env.timeout(access_duration) 
                
                # 查找 Tile
                found_index = -1
                for i, tile in enumerate(self.ready_q):
                    if tile["target_aicpu_id"] == aicpu_id:
                        found_index = i
                        break

                if found_index != -1:
                    tile_to_dispatch = self.ready_q[found_index]  
                    del self.ready_q[found_index]                 
                
                # 记录 ReadyQ 访问时间 (dur 严格等于 0.2 us)
                record_event(
                    ph="X", cat="aicpu_timing", name="readyq_access", pid="1234", 
                    tid=aicpu_id, ts=access_start, dur=access_duration, args={"action": "read"}
                )

            # 3. 任务调度 (Dispatch)
            if tile_to_dispatch:
                
                op_name = tile_to_dispatch["op_name"]
                tile_local_id = tile_to_dispatch["tile_local_id"]
                op_type = tile_to_dispatch["op_type"]
                
                # C. 获取核心资源请求和 ID (省略等待核心资源部分，与固定时延无关)
                resource_info = self._get_core_resources_and_id(op_type, aicpu_id)
                
                # 如果没有可用核心，将 Tile 放回 ReadyQ 队首 (需要再次访问 ReadyQ)
                if resource_info is None:
                    
                    req_revert_ts = self.env.now
                    with self.readyq_mutex.request() as req_revert:
                        yield req_revert
                        wait_lock_dur = self.env.now - req_revert_ts
                        
                        if wait_lock_dur > 1e-9: 
                             record_event(
                                ph="X", cat="aicpu_timing", name="readyq_lock_wait", pid="1234", 
                                tid=aicpu_id, ts=req_revert_ts, dur=wait_lock_dur, args={"action": "revert_write"}
                            )
                        
                        # ReadyQ 访问 (dur 严格等于 0.2 us)
                        access_revert_duration = self.params["readyq_access_delay"]
                        access_revert_start = self.env.now
                        yield self.env.timeout(access_revert_duration) 
                        self.ready_q.appendleft(tile_to_dispatch)
                        
                        record_event(
                            ph="X", cat="aicpu_timing", name="readyq_access", pid="1234", 
                            tid=aicpu_id, ts=access_revert_start, dur=access_revert_duration, args={"action": "revert_write"}
                        )
                        
                    yield self.env.timeout(1)
                    continue

                # ... 核心资源获取逻辑 ...
                start_req_ts = self.env.now
                resource_type = resource_info["type"]
                core_id = resource_info["core_id"]
                core_requests = [] 
                # ... 获取资源并等待 ...
                if resource_type == "mix":
                    group_request = resource_info["requests"][0]
                    core_group = yield group_request 
                    core_group.aic_req_handle = self.all_aic_cores[core_group.core_id].request()
                    core_group.aiv0_req_handle = self.all_aiv_cores[core_group.aiv0_id].request()
                    core_group.aiv1_req_handle = self.all_aiv_cores[core_group.aiv1_id].request()
                    yield self.env.all_of([
                        core_group.aic_req_handle, core_group.aiv0_req_handle, core_group.aiv1_req_handle
                    ]) 
                    core_requests = [core_group] 
                else: 
                    core_requests = resource_info["requests"]
                    yield self.env.all_of(core_requests)
                    
                end_req_ts = self.env.now
                wait_core_dur = end_req_ts - start_req_ts
                
                # 4. 记录 Dispatch 事件 (dur 严格等于 0.3 us)
                dispatch_start_ts = self.env.now
                dispatch_duration = self.params["dispatch_delay"]
                yield self.env.timeout(dispatch_duration)
                
                target_core_hint = "Mix_Group" if resource_type == "mix" else f"Core_{core_id}"
                
                record_event(
                    ph="X", cat="aicpu_op", name="dispatch", pid="1234", 
                    tid=aicpu_id, ts=dispatch_start_ts, dur=dispatch_duration, # <-- 严格 0.3 us
                    args={
                        "op_name": op_name, "tile_id": tile_local_id, 
                        "target_core_hint": target_core_hint, "wait_core_dur": wait_core_dur
                    }
                )
                
                # 5. 启动 Tile 执行进程
                self.env.process(self._tile_execution_process(
                    tile_to_dispatch, aicpu_id, core_requests, resource_type, core_id
                ))
            
            else:
                if not self.ready_q and not any(self.op_pending_tiles.values()):
                    break
                yield self.env.timeout(1) 

    # --- 8. 中断处理 (解依赖) ---
    def _handle_interrupt(self, aicpu_id):
        
        interrupt_info = yield self.aicpu_interrupt_stores[aicpu_id].get()
        completed_op_name = interrupt_info["op_name"]
        completed_tile_local_id = interrupt_info["tile_local_id"] 
        
        # 记录 AICPU 响应中断的等待时间 (这是必须波动的)
        wait_interrupt_dur = self.env.now - interrupt_info["report_time"]
        if wait_interrupt_dur > 1e-9:
            record_event(
                ph="X", cat="aicpu_timing", name="interrupt_wait", pid="1234", 
                tid=aicpu_id, ts=interrupt_info["report_time"], dur=wait_interrupt_dur,
                args={"source": interrupt_info["target_core"]}
            )

        resolve_start_ts = self.env.now
        
        # 1. 执行固定时延的依赖检查和计数器更新 (0.1 us)
        resolve_duration = self.params["resolve_delay"]
        yield self.env.timeout(resolve_duration)

        self.op_pending_tiles[completed_op_name] -= 1
        newly_ready_ops = []

        if self.op_pending_tiles[completed_op_name] == 0:
            for downstream_op_name in self.op_downstreams[completed_op_name]:
                downstream_op_info = next(item for item in OP_GRAPH_INPUT if item["op_name"] == downstream_op_name)
                all_deps_met = all(self.op_pending_tiles.get(dep_op, 0) == 0 
                                  for dep_op in downstream_op_info["dependencies"])
                if all_deps_met:
                    newly_ready_ops.append(downstream_op_info)
        
        # 2. 记录 解依赖事件 (dur 严格等于 0.1 us)
        record_event(
            ph="X", cat="aicpu_op", name="dependency_resolve", pid="1234", 
            tid=aicpu_id, ts=resolve_start_ts, dur=resolve_duration, # <-- 严格 0.1 us
            args={"completed_tile": f"{completed_op_name}_tile{completed_tile_local_id}", 
                  "newly_ready_ops": [op["op_name"] for op in newly_ready_ops]}
        )
        
        # 3. 检查是否需要进行 ReadyQ 写入 (可选的、有开销的步骤)
        if newly_ready_ops:
            # Step A: 获取 ReadyQ 锁 (写)
            req_ts = self.env.now
            with self.readyq_mutex.request() as req:
                yield req
                wait_lock_dur = self.env.now - req_ts
                
                # 记录 ReadyQ 互斥锁等待时间 (dur 是波动的)
                if wait_lock_dur > 1e-9: 
                    record_event(
                        ph="X", cat="aicpu_timing", name="readyq_lock_wait", pid="1234", 
                        tid=aicpu_id, ts=req_ts, dur=wait_lock_dur, args={"action": "write"}
                    )
                
                # Step B: 访问 ReadyQ (单次访问，时延 0.2 us)
                access_duration = self.params["readyq_access_delay"]
                access_start = self.env.now
                yield self.env.timeout(access_duration) 

                # 写入 ReadyQ (纯 Python 逻辑，不占用 SimPy 时间)
                for op_info in newly_ready_ops:
                    op_name = op_info["op_name"]
                    for i in range(op_info["tile_num"]):
                        tile_global_id = next(tile_counter)
                        tile_local_id = i 
                        op_type = op_info["op_type"]
                        target_group_id = i % self.num_aic 
                        responsible_aicpu_id = self.aic_core_responsibility.get(target_group_id, 0)
                        self.ready_q.append({
                            "id": tile_global_id, "op_name": op_name, "op_type": op_type,
                            "exec_time": op_info["tile_execution_time"], "target_aicpu_id": responsible_aicpu_id,
                            "tile_local_id": tile_local_id 
                        })
                
                # 记录 ReadyQ 访问时间 (dur 严格等于 0.2 us)
                record_event(
                    ph="X", cat="aicpu_timing", name="readyq_access", pid="1234", 
                    tid=aicpu_id, ts=access_start, dur=access_duration, args={"action": "write"}
                )
        
        if not any(self.op_pending_tiles.values()) and not self.ready_q:
             pass 

# --- 9. 运行函数 ---
def run_simulation():
    env = simpy.Environment()
    sim = Simulator(env, PARAMS, OP_GRAPH_INPUT)
    
    for i in range(PARAMS["num_aicpu"]):
        env.process(sim._aicpu_process(i))
    
    MAX_SIM_TIME = 100000 
    env.run(until=MAX_SIM_TIME)

    print(f"--- 仿真运行结束 ---")
    
    total_tiles = sum(op["tile_num"] for op in OP_GRAPH_INPUT)
    dispatched_tiles = next(tile_counter) - 1 
    print(f"总 Tile 数: {total_tiles}, 调度并完成 Tile 数: {dispatched_tiles}")
    
    from datetime import datetime
    currTime = datetime.now().strftime("%Y%m%d%H%M%S")
    trace_file_name = "megakernel_trace_" + currTime + ".json"
    
    TRACE_EVENTS.append({
        "name": "process_name",
        "pid": 1234,
        "tid": 0,
        "ph": "M",
        "args": {
            "name": "AICPU"
        }
    })
    
    TRACE_EVENTS.append({
        "name": "process_name",
        "pid": 5678,
        "tid": 0,
        "ph": "M",
        "args": {
            "name": "AICore"
        }
    })
    base_pattern = {
        "name": "thread_sort_index",
        "ph": "M",
        "pid": 5678,
        "tid": 0,
        "args": {"sort_index": 0}
    }
    import copy
    for tid in range(PARAMS["num_aic"] + PARAMS["num_aiv"]):
        sort_info = copy.deepcopy(base_pattern)
        sort_info["tid"] = tid
        sort_info["args"]["sort_index"] = tid
        TRACE_EVENTS.append(sort_info)

    with open(trace_file_name, "w") as f:
        trace_output = {
            "traceEvents": TRACE_EVENTS,
        }
        json.dump(trace_output, f, indent=2)
    
    print("\nTracing events 已导出到 megakernel_trace.json (时间单位为微秒 us)")

if __name__ == "__main__":
    run_simulation()