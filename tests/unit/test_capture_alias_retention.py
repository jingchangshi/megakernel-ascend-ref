"""CPU-only tests of production capture methods using fake tensor storage."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "python/blockrt/runtime/tracer.py"
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DAGCapture")
methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
           and n.name in {"record", "retain_output"}]
module = ast.Module(body=[
    ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
    ast.ClassDef(name="Capture", bases=[], keywords=[], body=methods, decorator_list=[]),
], type_ignores=[])
namespace = {
    "_resolve_tensor": lambda t: t,
    "_resolve_tensor_id": id,
    "_get_layer_id": lambda: 0,
}
exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)


class Storage:
    def __init__(self):
        self._cdata = id(self)
        self.size = 656 * 16

    def nbytes(self):
        return self.size

    def resize_(self, size):
        self.size = size


class Tensor:
    def __init__(self, storage=None):
        self.storage = storage if storage is not None else Storage()

    def untyped_storage(self):
        return self.storage


class TestCaptureAliasRetention(unittest.TestCase):
    def capture(self, dump=False):
        cap = namespace["Capture"]()
        cap._release_intermediate_storage = not dump
        cap._releasable_outputs = {}
        cap._retained_outputs = {}
        cap._released_tensor_ids = set()
        cap._released_tensor_count = 0
        cap._released_storage_bytes = 0
        cap._nodes = []
        return cap

    def test_cache_alias_remains_bound_after_attention_consumes_it(self):
        for dump in (False, True):
            with self.subTest(dump=dump):
                cap = self.capture(dump)
                cache = Tensor()
                updated_cache = Tensor(cache.storage)
                cap.record(SimpleNamespace(inputs=[cache], outputs=[updated_cache]))
                cap.record(SimpleNamespace(inputs=[updated_cache], outputs=[Tensor()]))
                self.assertIs(cap._retained_outputs[id(updated_cache)], updated_cache)
                self.assertNotIn(id(updated_cache), cap._released_tensor_ids)
                self.assertGreater(cache.storage.nbytes(), 0)

    def test_recurrent_scatter_alias_chain_is_retained(self):
        cap = self.capture()
        data = Tensor()
        for _ in range(3):
            updated = Tensor(data.storage)
            cap.record(SimpleNamespace(inputs=[data], outputs=[updated]))
            self.assertIn(id(updated), cap._retained_outputs)
            data = updated
        self.assertEqual(len(cap._retained_outputs), 3)

    def test_ordinary_intermediate_still_releases_storage(self):
        cap = self.capture()
        intermediate = Tensor()
        cap.record(SimpleNamespace(inputs=[Tensor()], outputs=[intermediate]))
        cap.record(SimpleNamespace(inputs=[intermediate], outputs=[Tensor()]))
        self.assertEqual(intermediate.storage.nbytes(), 0)
        self.assertIn(id(intermediate), cap._released_tensor_ids)
        self.assertNotIn(id(intermediate), cap._retained_outputs)


if __name__ == "__main__":
    unittest.main()
