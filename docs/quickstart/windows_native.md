# Native Windows Setup (PowerShell)

Nerfstudio officially targets Linux and its install docs recommend WSL2. This branch
(`windows-native`) makes the native Windows path work out of the box: the toolchain
problems that normally require an "x64 Native Tools Command Prompt" or manual fixes are
handled by the code and a setup script.

:::{admonition} Requirements
:class: note
- Windows 10/11 x64 with an NVIDIA GPU and driver (recent driver supporting CUDA 12.4).
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda.
- Visual Studio Build Tools with the **Desktop development with C++** workload (needed to compile CUDA extensions).
- Git for Windows.
:::

## Quick start

```powershell
git clone https://github.com/nerfstudio-project/nerfstudio.git
cd nerfstudio
# (or: git checkout windows-native, if you already have the repo)

# From a *regular* PowerShell prompt - no special developer prompt needed:
.\scripts\windows\setup.ps1
```

The script:

1. Creates (or reuses) the conda environment `nerfstudio` (Python 3.10 by default).
2. Installs `torch==2.4.1+cu124` and `torchvision==0.19.1+cu124`.
3. Installs the CUDA 12.4.1 toolkit from the `nvidia/label/cuda-12.4.1` conda channel.
4. Builds `tiny-cuda-nn` with the detected MSVC toolset and only your GPU's architecture
   (`TCNN_CUDA_ARCHITECTURES`, read from `nvidia-smi`). A failed build is only a warning:
   nerfstudio falls back to slower pure-PyTorch encodings.
5. Runs `pip install -e .` so the checkout is importable in editable/debug mode.
6. Runs `scripts/windows/check_env.py` and prints a toolchain report.

Useful switches:

| Switch | Effect |
| --- | --- |
| `-EnvName <name>` | Use a different conda environment name. |
| `-PythonVersion 3.8` | Python 3.8 is still supported (see the `pywinpty` pin in `pyproject.toml`) but 3.10 is recommended. |
| `-SkipTinyCudaNN` | Skip the tiny-cuda-nn build entirely (use the torch fallback). |
| `-SkipCudaToolkit` | Skip the conda CUDA toolkit install (e.g. you installed the NVIDIA CUDA Toolkit system-wide). |
| `-SkipInstall` | Only prepare the toolchain / environment. |
| `-TorchSpec` / `-TorchVisionSpec` / `-TorchIndexUrl` / `-CudaChannel` | Use a different PyTorch/CUDA combo, e.g. `-TorchSpec 2.1.2+cu118 -TorchVisionSpec 0.16.2+cu118 -TorchIndexUrl https://download.pytorch.org/whl/cu118 -CudaChannel nvidia/label/cuda-11.8.0` with Visual Studio 2019 or VS 2022 <= 17.9. |

:::{admonition} Why not the upstream PyTorch 2.1.2 + CUDA 11.8 combo by default?
:class: note
Visual Studio 2022 17.10+ ships an MSVC STL that refuses CUDA < 12.4 (`STL1002`), and Visual
Studio 2026 (toolset 14.5x) refuses anything older than CUDA 13.4. CUDA 11.8 also rejects
these toolsets in `host_config.h`. The script and the runtime bootstrap therefore default to
CUDA 12.4.1 + PyTorch 2.4.1, which work with the VS 2022 17.14 toolset (14.44) on a normal
machine, and pick the oldest installed Visual Studio toolset when several are present.
:::


After setup:

```powershell
conda activate nerfstudio
python scripts\windows\check_env.py --compile   # optional: also tests the nerfacc CUDA JIT build
ns-train nerfacto --data <path to dataset>
```

## What works differently on Windows (branch changes)

| Area | Change | Why |
| --- | --- | --- |
| Build toolchain discovery | `nerfstudio/utils/windows.py` (called from `nerfstudio/__init__.py`) finds `vcvars64.bat` via `vswhere`/known paths (preferring the oldest Visual Studio toolset) and the CUDA toolkit (`CUDA_HOME`/`CUDA_PATH`/conda env/`Program Files`), then injects `PATH`, `INCLUDE`, `LIB`, `CUDA_HOME` into `os.environ`. It also adds `-Xcompiler=/bigobj` (MSVC C1128 fix for tiny-cuda-nn) and, for MSVC toolsets newer than 14.40, `-allow-unsupported-compiler` to `NVCC_PREPEND_FLAGS`. | `nerfacc`/`gsplat`/`tiny-cuda-nn` JIT-compile through `torch.utils.cpp_extension` on first use; on Windows that needs `cl.exe` and `nvcc`. Now `ns-train` works from any terminal. Disable with `NERFSTUDIO_DISABLE_WINDOWS_ENV=1`; log details with `NERFSTUDIO_WINDOWS_ENV_VERBOSE=1`. |
| Dependency resolution | `pyproject.toml` pins `pywinpty<2.0.14` for Windows + Python < 3.10, and adds `imageio-ffmpeg` on Windows. | `pywinpty>=2.0.14` has no py<3.10 Windows wheels and its sdist cannot build there. `imageio-ffmpeg` bundles an `ffmpeg.exe` so video processing works without a manual install. |
| ffmpeg | `install_checks.get_ffmpeg_cmd()` falls back to the `imageio-ffmpeg` binary; path arguments are quoted in `process_data_utils.py`, `colmap_dataparser.py`, `render.py`. | Windows paths often contain spaces and ffmpeg is not on PATH by default. |
| COLMAP | Arguments/executable are quoted (`colmap_utils.py`), `check_colmap_installed` invokes the executable without a shell. | Same path-with-spaces issue; works with `--colmap-cmd "C:\Tools\COLMAP\COLMAP.bat"`. |
| Multi-GPU | `train.py` uses the `gloo` backend on Windows (NCCL does not exist there). | `--machine.num-devices > 1` previously failed to initialize the process group. |
| Console output | `run_command` decodes stdout/stderr with `errors="replace"`. | Windows shells emit cp936/cp1252 text; UTF-8 decoding could crash error handling. |
| `ns-install-cli` | Exits with a message on Windows. | Completion install only supports bash/zsh. |
| DataParser | `transforms.json` is opened as UTF-8. | Avoid locale-dependent decoding on non-English Windows. |

## Verified on

The branch was tested on Windows 11 x64 with Python 3.8.20 (conda), PyTorch 2.4.1+cu124,
CUDA toolkit 12.4.1 (conda `nvidia/label/cuda-12.4.1`), Visual Studio 2022 Professional
(MSVC 14.44, VS 2026 also installed) and an RTX 2060 SUPER (sm_75):

- `nerfacc` JIT build and `nerfacc.inclusive_sum` on GPU (first build ~75 s).
- `tiny-cuda-nn` build with `TCNN_CUDA_ARCHITECTURES=75` and a HashGrid encoding on GPU.
- `gsplat` JIT build through `splatfacto` (first build ~165 s).
- `ns-train nerfacto` and `ns-train splatfacto` for two iterations with the bundled
  `tests/data/lego_test` dataset, including Windows `spawn` DataLoader workers.

If your existing conda environment still has the older PyTorch 2.1.2+cu118, either rerun
`scripts\windows\setup.ps1` (it upgrades in place) or run:

```powershell
conda install -n nerfstudio -c "nvidia/label/cuda-12.4.1" cuda-toolkit=12.4.1 -y
pip install torch==2.4.1+cu124 torchvision==0.19.1+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
```

## Known limitations

- **tiny-cuda-nn** must compile CUDA + C++ with MSVC. A failed build is non-fatal:
  nerfstudio still trains with the torch hash-encoding fallback (a warning is printed at
  startup), just slower. If you need it, install the "MSVC v142 - VS 2019 C++ build tools"
  component; the toolchain bootstrap prefers older toolsets automatically.
- **`ns-process-data --sfm-tool hloc`** requires `pycolmap`, which has no Windows support in
  this setup. Use COLMAP 3.8+ installed separately
  (`ns-process-data images --data ... --colmap-cmd "C:\Path\COLMAP.bat"`).
- **ODS stereo rendering** in `ns-render` uses `ffmpeg -pattern_type glob`, which Windows
  ffmpeg builds do not support (use an image-sequence render instead).
- **`torch.compile`** is disabled on Windows by upstream; training is slightly slower.
- Multi-GPU training via `gloo` is functional but slower than NCCL and less tested.
- **No `ns-install-cli` shell completions** (bash/zsh only).

## Debugging in VS Code on Windows

Open the checkout in VS Code with the conda environment selected as the interpreter
(`Ctrl+Shift+P` → *Python: Select Interpreter* → the `nerfstudio` env), then add
`.vscode/launch.json`:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "ns-train (nerfacto)",
      "type": "debugpy",
      "request": "launch",
      "module": "nerfstudio.scripts.train",
      "args": ["nerfacto", "--data", "C:/path/to/dataset", "--vis", "tensorboard"],
      "console": "integratedTerminal",
      "justMyCode": true
    }
  ]
}
```

Breakpoints in `nerfstudio/scripts/train.py` / `nerfstudio/engine/trainer.py` hit directly
because the package is installed with `pip install -e .`. Set `justMyCode` to `false` to
step through third-party dependencies as well.

:::{tip}
If the first run stalls while compiling the CUDA extensions, run
`python scripts\windows\check_env.py --compile` once to see the compiler output, then
revoke/dismiss any Windows Defender prompt for `cl.exe`/`ninja`.
:::
