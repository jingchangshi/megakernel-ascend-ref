"""Host captures keep per-launch operator names and counter frequencies."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("profile_converter", ROOT / "tools/profile/to_json.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class HostProfileTests(unittest.TestCase):
    def test_mixed_modes_resolve_graph_names_and_clock_from_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, graph, frequency, name in [("dynamic", 3, 1000, "fused"), ("static", 7, 50, "norm")]:
                tag = f"{mode}_test{graph}"
                (root / f"profile_{tag}.json").write_text(json.dumps(dict(mode=mode, device_id=0, clock_mhz=frequency)))
                (root / f"{mode}_ops_test{graph}.txt").write_text(name + "\n")
                (root / f"raw_profile_aicore_{tag}.data").write_text(f"X aiv_op 0_8888 5678 32 {frequency*10} {frequency*2} {graph}\n")
                (root / f"raw_profile_aicpu_{tag}.data").write_text(f"X scheduler work 1234 0 10000 2000 {graph}\n")
            output = root / "trace.json"
            with patch("builtins.print"):
                converter.ToJSONConverter(directory, platform="A3", output=str(output)).convert_to_json()
            events = [event for event in json.loads(output.read_text()) if event["ph"] == "X"]
            self.assertEqual(len(events), 4)
            for event in events:
                self.assertEqual(event["ts"], 10)
                self.assertEqual(event["dur"], 2)
            core = {event["graph_id"]: event for event in events if event["pid"] == 5678}
            self.assertEqual(core[3]["name"], "wait | fused_0")
            self.assertEqual(core[7]["name"], "wait | norm_0")
            self.assertEqual(core[3]["args"]["phase"], "wait")
            self.assertEqual(core[7]["args"]["phase"], "wait")
            self.assertEqual(core[3]["cname"], core[7]["cname"])
            self.assertEqual(core[3]["cat"], "dynamic.wait")
            self.assertEqual(core[7]["cat"], "static.wait")

    def test_legacy_seven_field_profile_retains_cli_clock_and_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw_profile_aicore_legacy.data").write_text("X aic_op 0_0 5678 0 10000 2000\n")
            output = root / "trace.json"
            with patch("builtins.print"):
                converter.ToJSONConverter(directory, op_names="matmul", platform="A5", output=str(output)).convert_to_json()
            event = json.loads(output.read_text())[0]
            self.assertEqual(event["name"], "kernel tile=0 | matmul_0")
            self.assertEqual(event["args"]["event_name"], "matmul_0_0")
            self.assertEqual(event["dur"], 2)


class StaticProfileTests(unittest.TestCase):
    def test_platform_clock_and_legacy_a3_captures(self):
        spec = importlib.util.spec_from_file_location(
            "static_profile_converter", ROOT / "tools/profile/static_to_json.py"
        )
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)
        for frequency in (None, 50, 1000):
            with self.subTest(clock=frequency), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                raw = root / "raw_profile_aicore_static_test.data"
                clock = frequency or 50
                raw.write_text(f"X aic_op 0_0 5678 0 2000000 {clock * 2}\n")
                (root / "static_ops_test.txt").write_text("operator\n")
                if frequency:
                    (root / "static_clock_test.txt").write_text(str(frequency))
                with patch("builtins.print"):
                    trace = converter.convert(raw)
                self.assertEqual(trace["metadata"]["clock_mhz"], clock)
                self.assertEqual(trace["metadata"]["elapsed_us"], 2.0)
                self.assertEqual(trace["traceEvents"][0]["dur"], 2.0)
                self.assertEqual(trace["traceEvents"][0]["ts"], 0.0)


if __name__ == "__main__":
    unittest.main()
