#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from setuptools import setup, find_packages, Extension
from setuptools.command.build_ext import build_ext
import os
import shutil


# ── Python packages (under python/ → blockrt.*) ────────────────────────────

sub_packages = find_packages(where="./python/blockrt", exclude=["test", "test.*"])
packages = ["blockrt"] + [f"blockrt.{pkg}" for pkg in sub_packages]

def _artifact_home(project_root):
    return os.environ.get("MEGA_KERNEL_HOME", os.path.join(project_root, "output"))

# ── Copy pre-built artifacts to package ──────────────────────────────────

class PrebuiltBuildExt(build_ext):
    """Custom build_ext that copies pre-built output/ artifacts into the package.

    CMake build is done separately via build.sh.  This step only packages
    the already-compiled artifacts so that ``pip install`` works.
    """

    def run(self):
        project_root = os.path.dirname(os.path.abspath(__file__))
        artifact_home = _artifact_home(project_root)
        lib_dir = os.path.join(artifact_home, "lib")

        if not os.path.isdir(lib_dir):
            raise FileNotFoundError(
                f"output lib directory not found at {lib_dir}. "
                "Run build.sh first."
            )

        # ── Copy .so files to blockrt/ops/ascendc/ ────────────────────
        pkg_dir = os.path.join(self.build_lib, "blockrt", "ops", "ascendc")
        os.makedirs(pkg_dir, exist_ok=True)

        for name in ["blockrt_ops", "ascendmk_rt", "libmega"]:
            for f in os.listdir(lib_dir):
                if f.startswith(name) and f.endswith(".so"):
                    self.copy_file(
                        os.path.join(lib_dir, f),
                        os.path.join(pkg_dir, f),
                    )
                    break

        # ── Copy kernel .o files to blockrt/ops/ascendc/operators/ ─────
        ops_src_dir = os.path.join(artifact_home, "examples", "operators")
        ops_pkg_dir = os.path.join(pkg_dir, "operators")
        if os.path.isdir(ops_src_dir):
            for op_name in os.listdir(ops_src_dir):
                op_dir = os.path.join(ops_src_dir, op_name)
                if os.path.isdir(op_dir):
                    dst_dir = os.path.join(ops_pkg_dir, op_name)
                    os.makedirs(dst_dir, exist_ok=True)
                    for f in os.listdir(op_dir):
                        if f.endswith(".o"):
                            self.copy_file(
                                os.path.join(op_dir, f),
                                os.path.join(dst_dir, f),
                            )

        # ── Copy callbacks to blockrt/callback/ ────────────────────────
        cb_pkg_dir = os.path.join(self.build_lib, "blockrt", "callback")
        os.makedirs(cb_pkg_dir, exist_ok=True)
        for cb_name in ("skip_inactive", "default_callback", "print_callback"):
            src = os.path.join(artifact_home, f"{cb_name}.so")
            if os.path.isfile(src):
                self.copy_file(src, os.path.join(cb_pkg_dir, f"{cb_name}.so"))


# Dummy extension — triggers build_ext, no actual source compilation by setuptools
dummy_ext = Extension("blockrt._dummy", sources=[])

setup(
    name="blockrt",
    version="0.1.0",
    description="TileRT: A high-performance tensor runtime",
    author="TileRT Authors",
    url="https://gitcode.com/weixin_43547608/TileRT.git",
    license="Apache 2.0",
    package_dir={"blockrt": "python/blockrt"},
    packages=packages,
    ext_modules=[dummy_ext],
    cmdclass={"build_ext": PrebuiltBuildExt},
    include_package_data=True,
    python_requires=">=3.8",
    install_requires=["torch"],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
    ],
)
