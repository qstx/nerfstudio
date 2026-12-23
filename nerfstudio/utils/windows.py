# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Windows-specific build environment bootstrap.

Several nerfstudio dependencies (nerfacc, gsplat, tiny-cuda-nn) compile CUDA extensions
on first use through ``torch.utils.cpp_extension``. On Windows that requires two things to be
visible in the current process:

* The MSVC command line toolchain (``cl.exe`` and friends), normally set up by
  ``vcvars64.bat``.
* The CUDA toolkit (``nvcc``), normally exposed through ``CUDA_HOME``.

Instead of forcing users to launch nerfstudio from an "x64 Native Tools Command Prompt",
this module locates both and injects the required environment variables into
``os.environ``. It is a no-op on non-Windows platforms and never raises: if a toolchain
cannot be found, nerfstudio keeps its normal behavior and the underlying build error is
reported as usual.

Set ``NERFSTUDIO_DISABLE_WINDOWS_ENV=1`` to turn this off and
``NERFSTUDIO_WINDOWS_ENV_VERBOSE=1`` to log what was configured.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_configured = False


def _verbose_enabled() -> bool:
    return os.environ.get("NERFSTUDIO_WINDOWS_ENV_VERBOSE", "").lower() in ("1", "true", "yes", "on")


def _log(msg: str) -> None:
    if _verbose_enabled():
        print(f"[nerfstudio.windows] {msg}", file=sys.stderr)


def _program_files_dirs() -> List[Path]:
    dirs = []
    for env_name in ("ProgramFiles(x86)", "ProgramFiles", "ProgramW6432"):
        value = os.environ.get(env_name)
        if value and Path(value).is_dir() and Path(value) not in dirs:
            dirs.append(Path(value))
    return dirs


def _find_vswhere() -> Optional[Path]:
    for base in _program_files_dirs():
        candidate = base / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if candidate.is_file():
            return candidate
    return None


def find_vcvars64() -> Optional[Path]:
    """Locate ``vcvars64.bat`` for an installed Visual Studio C++ toolset.

    Newer Visual Studio releases ship MSVC standard libraries that require newer CUDA
    toolkits (e.g. the VS 2022 17.10+ STL requires CUDA >= 12.4 and the VS 2026 STL
    requires CUDA >= 13.4). Prefer the oldest installed toolset that supports C++ so the
    widest range of CUDA toolkits can build with it.

    Returns:
        Path to ``vcvars64.bat`` or ``None`` if Visual Studio Build Tools are not installed.
    """
    candidates: List[Tuple[int, Path]] = []
    vswhere = _find_vswhere()
    if vswhere is not None:
        try:
            result = subprocess.run(
                [
                    str(vswhere),
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-format",
                    "json",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                check=False,
            )
            installations = json.loads(result.stdout) if result.stdout.strip() else []
            for installation in installations:
                installation_path = installation.get("installationPath")
                if not installation_path:
                    continue
                candidate = Path(installation_path) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if not candidate.is_file():
                    continue
                try:
                    major = int(str(installation.get("installationVersion", "999")).split(".")[0])
                except ValueError:
                    major = 999
                candidates.append((major, candidate))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            _log(f"vswhere failed: {exc}")

    if not candidates:
        # Fall back to the well-known directory layout.
        for base in _program_files_dirs():
            vs_root = base / "Microsoft Visual Studio"
            if vs_root.is_dir():
                for p in vs_root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"):
                    if p.is_file():
                        try:
                            major = int(p.parents[4].name)
                        except (ValueError, IndexError):
                            major = 999
                        candidates.append((major, p))

    if not candidates:
        return None
    # Sort by Visual Studio major version ascending: 16 (2019) < 17 (2022) < 18 (2026).
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _parse_cmd_set_output(output: str) -> Dict[str, str]:
    """Parse the ``KEY=VALUE`` lines printed by ``set`` in a Windows command prompt."""
    env: Dict[str, str] = {}
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if not sep or not key or key != key.strip():
            continue
        # ``set`` prints ``=C:=C:\...`` style pseudo variables as well; keep only real names.
        if "=" in key:
            continue
        env[key] = value
    return env


def _load_vcvars_env(vcvars_path: Path) -> Dict[str, str]:
    """Run ``vcvars64.bat`` and return the environment variables it sets."""
    # Pass a single command line string: cmd.exe's /s /c quoting rules do not survive
    # subprocess's list2cmdline escaping when the bat path contains spaces.
    cmd = f'cmd.exe /d /s /c ""{vcvars_path}" >nul && set"'
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        _log(f"vcvars64.bat exited with code {result.returncode}: {result.stderr.strip()}")
        return {}
    return _parse_cmd_set_output(result.stdout)


def _apply_msvc_env(vcvars_path: Path) -> bool:
    msvc_env = _load_vcvars_env(vcvars_path)
    if not msvc_env:
        return False

    # Use the PATH produced by vcvars64.bat so the MSVC toolchain comes before tools with
    # conflicting names that commonly sit earlier on PATH (e.g. Git's usr/bin/link.exe).
    # Keep any entries of the current PATH that vcvars did not carry over, at the end.
    msvc_path = msvc_env.get("PATH", "")
    current_entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    msvc_entries = [entry for entry in msvc_path.split(os.pathsep) if entry]
    missing_entries = [entry for entry in current_entries if entry not in msvc_entries]
    merged_path = msvc_entries + missing_entries

    for key, value in msvc_env.items():
        if key.upper() == "PATH":
            continue
        os.environ[key] = value
    os.environ["PATH"] = os.pathsep.join(merged_path)

    # Tell setuptools/distutils that the compiler environment is already initialized so it
    # does not try to discover Visual Studio through the registry or launch vcvars again.
    os.environ["DISTUTILS_USE_SDK"] = "1"
    os.environ["MSSdk"] = "1"
    _log(f"Configured MSVC environment from {vcvars_path}")
    _maybe_allow_newer_msvc()
    return shutil.which("cl") is not None


def _append_nvcc_prepend_flag(flag: str) -> None:
    flags = os.environ.get("NVCC_PREPEND_FLAGS", "")
    if flag not in flags.split():
        os.environ["NVCC_PREPEND_FLAGS"] = (flags + " " + flag).strip()
        _log(f"Added NVCC_PREPEND_FLAGS flag: {flag}")


def _maybe_allow_newer_msvc() -> None:
    """Tune nvcc flags for the active MSVC toolset.

    * ``-Xcompiler=/bigobj`` works around MSVC error C1128 ("number of sections exceeded
      object file format limit") when compiling large CUDA translation units such as
      tiny-cuda-nn's ``encoding.cu``.
    * MSVC toolsets newer than 14.40 report an ``_MSC_VER`` that older CUDA toolkits
      reject in ``host_config.h``; opt in to ``-allow-unsupported-compiler`` for them.
    """
    _append_nvcc_prepend_flag("-Xcompiler=/bigobj")

    toolset_version = os.environ.get("VCToolsVersion", "")
    try:
        minor = int(toolset_version.split(".")[1])
    except (IndexError, ValueError):
        return
    if minor >= 41:
        _append_nvcc_prepend_flag("-allow-unsupported-compiler")
        _log(f"Enabled -allow-unsupported-compiler for MSVC toolset {toolset_version}")


def find_cuda_home() -> Optional[Path]:
    """Locate a CUDA toolkit directory containing ``bin/nvcc.exe``."""
    candidates: List[Path] = []
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value))

    # conda-forge and nvidia conda packages place the toolkit inside the environment.
    prefix = Path(sys.prefix)
    candidates.extend([prefix, prefix / "Library"])
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        conda_path = Path(conda_prefix)
        candidates.extend([conda_path, conda_path / "Library"])

    for base in _program_files_dirs():
        cuda_root = base / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if cuda_root.is_dir():
            versioned = sorted((p for p in cuda_root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)
            candidates.extend(versioned)

    for candidate in candidates:
        nvcc = candidate / "bin" / "nvcc.exe"
        if nvcc.is_file():
            return candidate
    return None


def _apply_cuda_env(cuda_home: Path) -> None:
    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDA_PATH"] = str(cuda_home)
    cuda_bins = [cuda_home / "bin", cuda_home / "libnvvp"]
    cupti_bin = cuda_home / "extras" / "CUPTI" / "lib64"
    if cupti_bin.is_dir():
        cuda_bins.append(cupti_bin)
    current_path = os.environ.get("PATH", "")
    entries = current_path.split(os.pathsep)
    new_entries = [str(p) for p in cuda_bins if p.is_dir() and str(p) not in entries]
    if new_entries:
        os.environ["PATH"] = os.pathsep.join(new_entries + entries)
    _log(f"Configured CUDA toolkit from {cuda_home}")


def configure_windows_stdio() -> None:
    """Make stdout/stderr tolerant of characters the console codepage cannot encode.

    On Windows Python encodes console output with the active codepage (e.g. cp936/gbk on
    Chinese systems), and rich prints emoji such as ``:person_running:``. Writing those to a
    legacy console or a redirected pipe raises ``UnicodeEncodeError``; replacing unencodable
    characters keeps logging and warnings working.
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # pragma: no cover - best effort
            pass


def setup_windows_build_env(force: bool = False) -> bool:
    """Make MSVC and the CUDA toolkit discoverable to CUDA extension JIT builds on Windows.

    Call this before importing/using packages that JIT-compile CUDA extensions (nerfacc, gsplat,
    tiny-cuda-nn). It is safe to call multiple times; work is only done on the first call.

    Args:
        force: Re-run detection even if the environment was already configured.

    Returns:
        True if a Windows environment was configured (or was already usable), False otherwise.
        Always False on non-Windows platforms.
    """
    global _configured
    if sys.platform != "win32":
        return False
    if os.environ.get("NERFSTUDIO_DISABLE_WINDOWS_ENV", "").lower() in ("1", "true", "yes", "on"):
        return False
    if _configured and not force:
        return True

    configured = False
    try:
        cuda_home = find_cuda_home()
        if cuda_home is not None:
            _apply_cuda_env(cuda_home)
            configured = True
        else:
            _log("CUDA toolkit (nvcc) not found; CUDA extensions may fail to build.")

        if shutil.which("cl") is None or force:
            vcvars_path = find_vcvars64()
            if vcvars_path is not None:
                configured = _apply_msvc_env(vcvars_path) or configured
            else:
                _log(
                    "Visual Studio C++ Build Tools not found. Install the "
                    "'Desktop development with C++' workload to build CUDA extensions."
                )
        _maybe_allow_newer_msvc()
    except Exception as exc:  # pragma: no cover - defensive: never break importing nerfstudio
        _log(f"Failed to configure Windows build environment: {exc}")

    _configured = True
    return configured


def get_windows_env_report() -> Dict[str, Optional[str]]:
    """Return a summary of the toolchain relevant to running nerfstudio on Windows."""
    if sys.platform != "win32":
        return {}
    cuda_home = find_cuda_home()
    vcvars = find_vcvars64()
    return {
        "python": sys.executable,
        "cl": shutil.which("cl"),
        "vcvars64": str(vcvars) if vcvars is not None else None,
        "CUDA_HOME": str(cuda_home) if cuda_home is not None else None,
        "nvcc": str(cuda_home / "bin" / "nvcc.exe") if cuda_home is not None else None,
    }
