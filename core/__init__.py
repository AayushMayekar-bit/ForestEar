"""ForestEar core package initialization."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import sys


def ensure_torch_dlls() -> None:
    """Ensure PyTorch's bundled DLLs resolve before host-bundled runtime DLLs on Windows."""
    if sys.platform != "win32" or "torch" in sys.modules:
        return
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return
    torch_lib = Path(spec.origin).resolve().parent / "lib"
    if not torch_lib.is_dir():
        return
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(torch_lib))
    for dll_name in ("c10.dll", "torch_cpu.dll", "torch_python.dll"):
        dll_path = torch_lib / dll_name
        if dll_path.is_file():
            try:
                ctypes.CDLL(str(dll_path))
            except OSError:
                pass


ensure_torch_dlls()
