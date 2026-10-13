"""CPU-only descriptor/address contract tests; no Ascend runtime required.

Execute the production methods with fake device objects so the tests can run
on development hosts without importing torch_npu or loading Ascend libraries.
"""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "python/blockrt/runtime/__init__.py"
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
runtime_class = next(
    node for node in tree.body
    if isinstance(node, ast.ClassDef) and node.name == "MegakernelRuntime"
)
methods = [
    node for node in runtime_class.body
    if isinstance(node, ast.FunctionDef) and node.name in {
        "_assemble_session_desc", "_validate_retained_output_addresses"
    }
]
namespace = {"Any": object, "_get_aicore_count": lambda _: 24}
exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"), namespace)


class TestRetainedOutputContract(unittest.TestCase):
    def setUp(self):
        self.runtime = SimpleNamespace(
            _nodes=[], _tensor_map={100: 1},
            _tensor_name_map={1: "final_norm_output"},
            _retained_outputs={100: SimpleNamespace(data_ptr=lambda: 0x1230)},
            _released_tensor_ids=set(), _mega_home="unused",
            _lib_so_path="unused", device_id=0, _num_experts=0,
            _skip_steps=0, _enable_static_fusion=False, _static_scheduling=False,
        )

    def assemble(self, addresses=(0x1000, 0x1230), supported=True):
        factory = lambda: SimpleNamespace(**(
            {"retainedOutputIndices": []} if supported else {}
        ))
        with patch.dict(sys.modules, {"ascendmk_rt": SimpleNamespace(SessionDesc=factory)}):
            return namespace["_assemble_session_desc"](
                self.runtime, [object(), object()], ["input", "output"], list(addresses)
            )

    def test_public_intermediate_is_explicitly_retained(self):
        self.assertEqual(self.assemble().retainedOutputIndices, [1])

    def test_released_retained_output_is_rejected(self):
        self.runtime._released_tensor_ids.add(100)
        with self.assertRaisesRegex(RuntimeError, "live captured storage"):
            self.assemble()

    def test_missing_address_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "live captured storage"):
            self.assemble(addresses=(0x1000, 0))

    def test_old_extension_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "clean-rebuild"):
            self.assemble(supported=False)

    def test_matching_planned_address_passes(self):
        self.runtime._session = SimpleNamespace(get_device_ptr_by_desc_index=lambda _: 0x1230)
        namespace["_validate_retained_output_addresses"](self.runtime)

    def test_relocated_public_output_is_rejected(self):
        self.runtime._session = SimpleNamespace(get_device_ptr_by_desc_index=lambda _: 0x4560)
        with self.assertRaisesRegex(RuntimeError, "address mismatch"):
            namespace["_validate_retained_output_addresses"](self.runtime)

    def test_python_name_is_not_used_for_graph_lookup(self):
        def by_index(index):
            self.assertEqual(index, 1)
            return 0x1230

        def by_name(name):
            raise IndexError("unordered_map::at")

        self.runtime._session = SimpleNamespace(
            get_device_ptr=by_name, get_device_ptr_by_desc_index=by_index
        )
        namespace["_validate_retained_output_addresses"](self.runtime)

    def test_old_session_lookup_api_is_rejected(self):
        self.runtime._session = SimpleNamespace(get_device_ptr=lambda _: 0x1230)
        with self.assertRaisesRegex(RuntimeError, "clean-rebuild"):
            namespace["_validate_retained_output_addresses"](self.runtime)


if __name__ == "__main__":
    unittest.main()
