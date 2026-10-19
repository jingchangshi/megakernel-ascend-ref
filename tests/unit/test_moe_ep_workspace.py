"""Compile/run real EP host schemas + mainline planner without the Ascend SDK."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class EPWorkspaceTest(unittest.TestCase):
    def test_native_workspace_contract(self):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("C++17 compiler is unavailable")
        with tempfile.TemporaryDirectory(prefix="mk-ep-workspace-") as directory:
            work = Path(directory)
            # Production blade.h also includes device buffer/launch APIs. The
            # registrations tested here need only these two host interfaces.
            (work / "blade.h").write_text(
                '#pragma once\n#include "registry/op_builder.h"\n#include "registry/op_macros.h"\n')
            sources = ["tests/unit/test_moe_ep_workspace.cpp",
                       "blade/builder/src/registry/op_builder.cpp",
                       "blade/builder/src/registry/op_registry.cpp",
                       "blade/builder/src/registry/op_schema.cpp",
                       "blade/builder/src/memory_planner.cpp"]
            sources += [f"examples/operators/{op}/register/register_{op}.cpp" for op in
                        ("moe_dispatch", "moe_combine", "moe_metadata_exchange")]
            command = [compiler, "-std=c++17", "-O0", f"-I{work}"]
            command += [f"-I{ROOT / path}" for path in
                        ("blade/builder/include", "blade/builder/src", "blade/runtime/include",
                         "examples/operators")]
            command += [str(ROOT / source) for source in sources]
            executable = work / "test_ep_workspace"
            subprocess.run(command + ["-o", str(executable)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
            self.assertIn("PASS: EP2/4/8 workspace bounds", result.stdout)


if __name__ == "__main__":
    unittest.main()
