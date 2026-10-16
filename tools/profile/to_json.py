#
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
#

import argparse
import json
import os
import copy
from datetime import datetime
from pathlib import Path

OP_COLORS = (
    "rail_response", "rail_animation", "rail_idle", "rail_load",
    "thread_state_runnable", "thread_state_uninterruptible",
    "thread_state_unknown", "background_memory_dump",
    "light_memory_dump", "detailed_memory_dump", "good", "olive",
)


class ToJSONConverter:
    def __init__(self, data_dir, op_names="", platform="A3", output="",
                 source_label="", pid_offset=0,
                 op_names_target="", op_names_draft="", op_names_json=""):
        self._data_dir = data_dir

        # Parse model-distinguished op names (target vs draft/MTP).
        #
        # graph_id_map: {graph_id: model_tag} — maps C++ graph identities
        # (stamped in every profile event) to "target"/"draft" tags.  When
        # present, op names are resolved per-graph_id, not by opId offset.
        #
        # target_count: fallback when graph_id_map is empty — combined list
        # [target_ops + draft_ops] with target_count as the split point.
        self._target_count = 0
        self._model_aware = False
        self._graph_id_map: dict[int, str] = {}
        self._target_names: list[str] = []
        self._draft_names: list[str] = []
        self._op_names: list[str] = []  # flat fallback for legacy --op_names

        if op_names_json:
            data = json.loads(op_names_json)
            self._target_names = [s for s in data.get("target", []) if s]
            self._draft_names = [s for s in data.get("draft", []) if s]
            self._target_count = data.get("target_count", len(self._target_names))
            # graph_id_map from get_opname.py (maps graph_id → "target"/"draft")
            raw_map = data.get("graph_id_map", {})
            if raw_map:
                self._graph_id_map = {int(k): v for k, v in raw_map.items()}
            self._op_names = self._target_names + self._draft_names
            self._model_aware = bool(self._target_names or self._draft_names)
        elif op_names_target or op_names_draft:
            self._target_names = [s.strip() for s in op_names_target.split(',') if s.strip()] if op_names_target else []
            self._draft_names = [s.strip() for s in op_names_draft.split(',') if s.strip()] if op_names_draft else []
            self._target_count = len(self._target_names)
            self._op_names = self._target_names + self._draft_names
            self._model_aware = True
        else:
            op_names = op_names.strip()
            self._op_names = op_names.split(',') if op_names else []

        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._json_filename = output or os.path.join(data_dir, f"mk_profile_{now}.json")
        self._source_label = source_label
        self._pid_offset = pid_offset
        self._heads = ["ph", "cat", "name", "pid", "tid", "ts", "dur"]
        self._ns_to_us = 1000
        # AICore sys_cnt frequency in MHz → microseconds.
        # A3 = 50MHz, A5 = 1000MHz (both confirmed).
        # host_to_json --merge only shifts the timeline, it does NOT convert units.
        self._aicore_time_factor = 1000 if platform.upper() == "A5" else 50

    def _resolve_aicore_name(self, op_id: int, graph_id: int, original_name: str) -> str:
        """Resolve an AICore event name to a human-readable op name.

        Resolution priority:
          1. graph_id_map (Plan C): if graph_id maps to "target"/"draft",
             use that model's op_names[op_id] with T_/D_ prefix.
          2. target_count heuristic (Plan B fallback): op_id < target_count
             → target, else → draft.
          3. Flat op_names (legacy): single list, no prefix.
          4. No op_names: return original numeric name unchanged.
        """
        if self._graph_id_map and graph_id:
            tag = self._graph_id_map.get(graph_id, "")
            if tag == "target" and op_id < len(self._target_names):
                return f"T_{self._target_names[op_id]}_{original_name}"
            if tag == "draft" and op_id < len(self._draft_names):
                return f"D_{self._draft_names[op_id]}_{original_name}"
            # graph_id present but unmapped — fall through to heuristic
        if self._model_aware:
            if op_id < self._target_count and op_id < len(self._target_names):
                return f"T_{self._target_names[op_id]}_{original_name}"
            draft_idx = op_id - self._target_count
            if 0 <= draft_idx < len(self._draft_names):
                return f"D_{self._draft_names[draft_idx]}_{original_name}"
        if self._op_names and op_id < len(self._op_names):
            return f"{self._op_names[op_id]}_{original_name}"
        return original_name

    def convert_to_json(self):
        """
        将输入megakernel原始profile数据转换为JSON格式

        支持两种行格式:
          7字段 (legacy):  ph cat name pid tid ts dur
          8字段 (新):       ph cat name pid tid ts dur graph_id
        """
        # 获取原始数据文件列表
        path = Path(self._data_dir)
        data_file_list = sorted(path.rglob("raw_profile_*.data"))
        if not data_file_list:
            print("No raw data file found with name as raw_profile_*.data")
            return

        # Build graph_id → model_tag mapping from the model-aware op names.
        # When op_names_json carries explicit graph_ids, use them directly.
        # Otherwise fall back to the combined-list + target_count heuristic.
        graph_id_to_tag: dict[int, str] = {}
        if self._graph_id_map:
            graph_id_to_tag = dict(self._graph_id_map)

        # 解析数据
        data = []
        aicore_ids = set()
        process_names = {}
        capture_index = {}
        for metadata_path in path.rglob("profile_*.json"):
            if not metadata_path.name.startswith(("profile_dynamic_", "profile_static_")):
                continue
            capture = json.loads(metadata_path.read_text())
            for kind in ("aicore", "aicpu"):
                relative = capture.get("files", {}).get(kind)
                if relative:
                    capture_index[(metadata_path.parent / relative).resolve()] = (metadata_path, capture)
        for filename in data_file_list:
            is_aicore = filename.name.startswith("raw_profile_aicore_")
            capture = None
            capture_names = []
            indexed = capture_index.get(filename.resolve())
            if indexed:
                metadata, capture = indexed
                names = metadata.parent / capture["files"]["ops"]
                capture_names = names.read_text().splitlines()
            else:
                for mode in ("dynamic", "static"):
                    prefix = f"raw_profile_{'aicore' if is_aicore else 'aicpu'}_{mode}_"
                    if filename.name.startswith(prefix):
                        suffix = filename.name[len(prefix):].removesuffix(".data")
                        metadata = filename.with_name(f"profile_{mode}_{suffix}.json")
                        if metadata.exists():
                            capture = json.loads(metadata.read_text())
                            names = filename.with_name(f"{mode}_ops_{suffix}.txt")
                            capture_names = names.read_text().splitlines() if names.exists() else []
                        break
            factor = capture["clock_mhz"] if capture else self._aicore_time_factor
            if factor not in (50, 1000):
                raise ValueError(f"Unsupported AICore counter frequency: {factor}")
            with open(filename.absolute(), 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    split_line = line.split()
                    # Accept both 7-field (legacy) and 8-field (with graph_id)
                    if len(split_line) < 7:
                        continue
                    kvs = dict(zip(self._heads, split_line[:7]))
                    graph_id = int(split_line[7]) if len(split_line) >= 8 else 0
                    # pid/tid 统一转 int, 与 metadata 事件 (pid: 1234/5678) 类型一致,
                    # 否则 trace viewer 无法匹配 "AICPU"/"AICore" swimlane 标签
                    device_offset = int(capture.get("device_id", 0)) * 10000 if capture else 0
                    kvs["pid"] = int(kvs["pid"]) + self._pid_offset + device_offset
                    kvs["tid"] = int(kvs["tid"])
                    label = self._source_label or (f"device{capture['device_id']}" if capture else "")
                    process_names[kvs["pid"]] = (
                        ("AICore" if is_aicore else "AICPU") + (f" [{label}]" if label else "")
                    )
                    if is_aicore:
                        pos = kvs["name"].find("_")
                        if pos != -1:
                            op_id = int(kvs["name"][:pos])
                            kvs["name"] = self._resolve_aicore_name(
                                op_id, graph_id, kvs["name"])
                            if capture_names and 0 <= op_id < len(capture_names):
                                kvs["name"] = f"{capture_names[op_id]}_{split_line[2]}"
                            tile_id = int(split_line[2][pos + 1:])
                            phase = {7777: "dispatch", 8888: "wait", 9999: "notify"}.get(tile_id, "kernel")
                            if phase != "kernel":
                                kvs["name"] = kvs["name"].rsplit("_", 1)[0] + "_" + phase
                            kvs["args"] = dict(op_id=op_id,
                                               tile_id=tile_id if phase == "kernel" else None,
                                               phase=phase, graph_id=graph_id, core_type=split_line[1])
                            if phase != "kernel":
                                kvs["args"]["raw_marker_id"] = tile_id
                            # Keep phase and tile visible on the timeline.
                            # Chrome cname is independent of this label;
                            # Perfetto's default JSON tracks may ignore cname.
                            kvs["args"]["event_name"] = kvs["name"]
                            op_label = kvs["name"].rsplit("_", 1)[0]
                            stage_label = f"kernel tile={tile_id}" if phase == "kernel" else phase
                            kvs["name"] = f"{stage_label} | {op_label}"
                            kvs["cname"] = OP_COLORS[op_id % len(OP_COLORS)]
                            if capture:
                                kvs["cat"] = f"{capture['mode']}.{phase}"
                                kvs["args"]["device_id"] = capture["device_id"]
                        kvs["ts"] = int(kvs["ts"]) / factor
                        kvs["dur"] = int(kvs["dur"]) / factor
                        aicore_ids.add((kvs["pid"], kvs["tid"]))
                    else:
                        # AICPU work events: rename to target_work/draft_work
                        # when graph_id is available and mapped to a model tag.
                        if (graph_id and graph_id in graph_id_to_tag
                                and kvs["name"] == "work"):
                            tag = graph_id_to_tag[graph_id]
                            kvs["name"] = f"{tag}_work"
                        kvs["ts"] = int(kvs["ts"]) / self._ns_to_us
                        kvs["dur"] = int(kvs["dur"]) / self._ns_to_us
                    # Attach graph_id as a custom field for downstream tools
                    if graph_id:
                        kvs["graph_id"] = graph_id
                    data.append(kvs)
        
        # 添加标签
        for pid, name in sorted(process_names.items()):
            data.append(dict(name="process_name", pid=pid, tid=0, ph="M", args=dict(name=name)))
        base_pattern = {
            "name": "thread_sort_index",
            "ph": "M",
            "pid": 5678 + self._pid_offset,
            "tid": 0,
            "args": {"sort_index": 0}
        }
        for pid, tid in sorted(aicore_ids):
            sort_info = copy.deepcopy(base_pattern)
            sort_info["pid"] = pid
            sort_info["tid"] = tid
            sort_info["args"]["sort_index"] = tid
            data.append(sort_info)

        os.makedirs(os.path.dirname(os.path.abspath(self._json_filename)), exist_ok=True)
        with open(self._json_filename, 'w', encoding='utf-8') as json_file:
            json.dump(data, json_file, ensure_ascii=False, indent=2)

        print(f"  aicore_time_factor = {self._aicore_time_factor} MHz")
        if self._graph_id_map:
            print(f"  op_names: graph_id-aware ({len(self._graph_id_map)} mapping(s): "
                  f"{self._graph_id_map})")
        elif self._model_aware:
            print(f"  op_names: model-aware (target={self._target_count}, "
                  f"draft={len(self._draft_names)}, "
                  f"total={len(self._op_names)})")
        elif self._op_names:
            print(f"  op_names: {len(self._op_names)} entries (flat list)")
        else:
            print(f"  op_names: none (numeric IDs)")
        print(f"  output = {self._json_filename}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='./', type=str, help="Directory path of raw profile data")
    parser.add_argument('--op_names', default="", type=str, help="operator names joint with comma, e.g. matmul,topk,norm")
    parser.add_argument('--op_names_target', default="", type=str,
                        help="Comma-separated target model op names (from dag_nodes_target.txt)")
    parser.add_argument('--op_names_draft', default="", type=str,
                        help="Comma-separated draft/MTP model op names (from dag_nodes_draft.txt)")
    parser.add_argument('--op_names_json', default="", type=str,
                        help='JSON string: {"target": [...], "draft": [...], "target_count": N} '
                             'from get_opname.py directory mode')
    parser.add_argument('--platform', default="A3", choices=["A3", "A5", "a3", "a5"],
                        help="Platform: A3 (sys_cnt=50MHz, default) or A5 (sys_cnt=1000MHz)")
    parser.add_argument('--output', default="", help="Explicit output JSON path")
    parser.add_argument('--source-label', default="", help="Device/source label shown in trace lanes")
    parser.add_argument('--pid-offset', default=0, type=int,
                        help="Offset trace PIDs to keep multiple devices in separate lanes")
    args = parser.parse_args()

    if not os.path.exists(args.data_path):
        print(f"Directory {args.data_path} not exist.")
        return

    converter = ToJSONConverter(
        args.data_path, args.op_names, args.platform, args.output,
        args.source_label, args.pid_offset,
        op_names_target=args.op_names_target,
        op_names_draft=args.op_names_draft,
        op_names_json=args.op_names_json,
    )
    converter.convert_to_json()


if __name__ == "__main__":
    main()
