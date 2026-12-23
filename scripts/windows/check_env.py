"""Environment check for running nerfstudio natively on Windows.

Usage:
    python scripts/windows/check_env.py [--compile]

Prints a report of Python, PyTorch, GPU, MSVC toolchain, CUDA toolkit, ffmpeg and the
optional CUDA extensions. Exits with a non-zero status when something required is missing.

With ``--compile`` the script also imports nerfacc, which triggers its CUDA extension JIT
build (the first build can take several minutes).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple


def _run(cmd: List[str]) -> Tuple[int, str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=120, check=False)
        return out.returncode, (out.stdout or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true", help="Also import nerfacc to trigger its CUDA JIT build.")
    args = parser.parse_args()

    rows: List[Tuple[str, str, str]] = []

    def add(name: str, value: str, ok: bool, optional: bool = False) -> None:
        status = "ok" if ok else ("optional" if optional else "missing")
        rows.append((name, value, status))

    add("Platform", sys.platform, sys.platform == "win32")
    add("Python", f"{sys.version.split()[0]} ({sys.executable})", sys.version_info >= (3, 8))

    # Importing nerfstudio configures MSVC + CUDA_HOME on Windows (see nerfstudio/utils/windows.py).
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import nerfstudio  # noqa: F401
        from nerfstudio.utils import windows
    except Exception as exc:  # pragma: no cover - diagnostic script
        add("nerfstudio import", f"FAILED: {exc}", False)
        windows = None

    try:
        import torch

        add("PyTorch", torch.__version__, True)
        add("torch.cuda.is_available()", str(torch.cuda.is_available()), torch.cuda.is_available())
        if torch.cuda.is_available():
            add("GPU 0", f"{torch.cuda.get_device_name(0)} (cc {torch.cuda.get_device_capability(0)})", True)
    except Exception as exc:
        add("PyTorch", f"FAILED: {exc}", False)

    if sys.platform == "win32" and windows is not None:
        report = windows.get_windows_env_report()
        add("MSVC cl.exe", report.get("cl") or f"NOT FOUND (vcvars64: {report.get('vcvars64')})", bool(report.get("cl")))
        cuda_home = report.get("CUDA_HOME")
        nvcc = report.get("nvcc")
        nvcc_version = ""
        if nvcc:
            code, out = _run([nvcc, "--version"])
            if code == 0:
                for line in out.splitlines():
                    if "release" in line.lower():
                        nvcc_version = line.strip()
                        break
        detail = cuda_home or "NOT FOUND (install cuda-toolkit or the NVIDIA CUDA Toolkit)"
        if nvcc_version:
            detail = f"{cuda_home} [{nvcc_version}]"
        add("CUDA toolkit", detail, cuda_home is not None)

    for module_name, required in (("tinycudann", False), ("nerfacc", False), ("gsplat", False)):
        if module_name == "nerfacc" and not args.compile:
            try:
                spec = importlib.util.find_spec(module_name)
            except Exception:
                spec = None
            if spec is not None:
                add(module_name, "installed (import not attempted; pass --compile to test JIT build)", True)
            else:
                add(module_name, "not installed (optional)", False, optional=True)
            continue
        try:
            importlib.import_module(module_name)
            if args.compile and module_name in ("nerfacc", "gsplat"):
                backend = importlib.import_module(f"{module_name}.cuda._backend")
                if getattr(backend, "_C", None) is None:
                    raise RuntimeError("CUDA extension was not loaded")
            built = args.compile and module_name in ("nerfacc", "gsplat")
            add(module_name, "OK (CUDA extension loaded)" if built else "OK", True)
        except Exception as exc:
            if required:
                add(module_name, f"FAILED: {type(exc).__name__}: {exc}", False)
            else:
                add(module_name, f"not available (optional): {type(exc).__name__}: {exc}", False, optional=True)

    # ffmpeg: required for video processing / rendering.
    try:
        from nerfstudio.utils import install_checks

        ffmpeg_cmd = install_checks.get_ffmpeg_cmd()
        add("ffmpeg", ffmpeg_cmd or "NOT FOUND", ffmpeg_cmd is not None)
    except Exception as exc:
        add("ffmpeg", f"NOT CHECKED: {exc}", False)

    colmap = shutil.which("colmap") or shutil.which("COLMAP.bat")
    add("COLMAP (optional, for ns-process-data)", colmap or "not on PATH", True)

    width = max(len(name) for name, _, _ in rows) + 2
    marks = {"ok": "OK  ", "missing": "MISS", "optional": "OPT "}
    print()
    for name, value, status in rows:
        print(f"[{marks[status]}] {name.ljust(width)} {value}")

    required_missing = [name for name, _, status in rows if status == "missing"]
    if required_missing:
        print(f"\nMissing / failing: {', '.join(required_missing)}")
        return 1
    print("\nEnvironment looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
