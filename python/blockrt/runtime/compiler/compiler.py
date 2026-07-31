from typing import Dict, List, Optional, Any, Tuple, Callable
from pathlib import Path
import logging
from datetime import datetime
from pathlib import Path
import json

from triton.compiler import compile, ASTSource
from triton.runtime import JITFunction

logger = logging.getLogger(__name__)


def compile_aicore_kernel(fn: Callable, binary_path: Path, metadata_path: Path, constexprs: Dict, signature: Dict | None = None, global_kernel: bool=False, mk_kernel: bool = True):
    """
    Compile a Triton kernel and save it to a binary file.

    Args:
        fn: The Python function implementing the Triton kernel.
        constexprs (dict): Constant values passed to the kernel at compile time.
        signature (str): Kernel argument signature (e.g., "*i64,i32,i32").
        file_path (str): Directory path where the compiled object file will be saved.
    """
    assert isinstance(fn, JITFunction)
    # Create AST source
    if signature is None:
        signature = {
            "io_tensors": "*i64",
            "tile_id": "i32",
            "tile_count": "i32"
            }
    src = ASTSource(
        fn=fn,
        constexprs=constexprs,
        signature=signature,
    )

    # Compile kernel (non-global, suitable for use in libraries)
    compiled_kernel = compile(src, options={"global_kernel": global_kernel, "mk_kernel": mk_kernel})

    # Determine binary content: prefer .npubin (standard), fallback to .kernel if needed
    kernel_binary = getattr(compiled_kernel, 'npubin', getattr(compiled_kernel, 'kernel', None))
    metadata = getattr(compiled_kernel, 'metadata', None)
    if kernel_binary is None or metadata is None:
        raise RuntimeError("Compiled kernel has neither 'npubin' nor 'metadata' attribute.")

    # Write binary to file
    if not binary_path.parent.exists():
        binary_path.parent.mkdir(parents=True, exist_ok=True)
    if not metadata_path.parent.exists():
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with open(binary_path, "wb") as f:
        f.write(kernel_binary)
    metadata = metadata._asdict() 
    metadata.pop('target')
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    return binary_path, metadata_path


class KernelCompiler:
    
    BINARY_NAME = "kernel.o"
    METADATA_NAME = "metadata.json"
    COMPILE_DATA_NAME = "compile.json"
    
    def __init__(
        self,
        backend: str = "ascend",
        compiler_path: Optional[Path] = None,
        compile_flags: Optional[List[str]] = None,
    ):
        self.backend = backend
        self.compiler_path = compiler_path
        self.compile_flags = compile_flags or []
        
        logger.info(f"KernelCompiler initialized (backend={backend})")
    
    def compile(
        self,
        cache_root: Path,
        triton_fn: Callable,
        config,
        compile_data: Optional[Dict[str, Any]] = None,
    ):
        cache_dir = cache_root / f"{config.kernel_name}" / f"{config.to_hash()}"
        binary_path = cache_dir / self.BINARY_NAME
        metadata_path = cache_dir / self.METADATA_NAME
        assert triton_fn is not None, f"No triton fn for kernel {config.kernel_name}"
        compile_aicore_kernel(triton_fn, binary_path, metadata_path, config.constexprs, mk_kernel=config.mk_kernel)
        binary_size = binary_path.stat().st_size
        # 准备元数据
        full_compile_data = {
            "kernel_id": f"{config.kernel_name}_{config.to_hash()}",
            "kernel_name": config.kernel_name,
            "config": config.to_dict(),
            "hash": config.to_hash(),
            "created_time": datetime.now().isoformat(),
            "size_bytes": binary_size,
            "constexprs": config.constexprs
        }
        if compile_data:
            full_compile_data.update(compile_data)
        compile_data_pathh = cache_dir / self.COMPILE_DATA_NAME
        
        # 保存元数据
        with open(compile_data_pathh, 'w', encoding='utf-8') as f:
            json.dump(full_compile_data, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"Saved binary: {binary_path} ({binary_size} bytes)")
        return binary_path