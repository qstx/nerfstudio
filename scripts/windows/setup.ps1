<#
.SYNOPSIS
    Sets up a native Windows environment for running nerfstudio (editable install).

.DESCRIPTION
    Creates (or reuses) a conda environment, installs PyTorch with CUDA, the CUDA toolkit,
    ninja + tiny-cuda-nn (optional, falls back to slower pure-torch encodings if the build
    fails) and finally installs this nerfstudio checkout in editable mode.

    Run from a regular PowerShell prompt - you do NOT need an "x64 Native Tools" prompt.
    nerfstudio itself detects MSVC and the CUDA toolkit at import time (see
    nerfstudio/utils/windows.py) so `ns-train` works from any terminal.

.EXAMPLE
    .\scripts\windows\setup.ps1

.EXAMPLE
    .\scripts\windows\setup.ps1 -EnvName nerfstudio -PythonVersion 3.10 -SkipTinyCudaNN
#>

[CmdletBinding()]
param(
    [string]$EnvName = "nerfstudio",
    [string]$PythonVersion = "3.10",
    [string]$TorchSpec = "2.4.1+cu124",
    [string]$TorchVisionSpec = "0.19.1+cu124",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu124",
    [string]$CudaChannel = "nvidia/label/cuda-12.4.1",
    [string]$CondaExe = "",
    [switch]$SkipCudaToolkit,
    [switch]$SkipTinyCudaNN,
    [switch]$SkipTorchInstall,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "=== $Message ===" -ForegroundColor Cyan
}

function Find-CondaExe([string]$Preferred) {
    if ($Preferred -and (Test-Path $Preferred)) { return $Preferred }
    $cmd = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:USERPROFILE "miniconda3\Scripts\conda.exe"),
        (Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"),
        (Join-Path $env:LOCALAPPDATA "miniconda3\Scripts\conda.exe"),
        (Join-Path $env:LOCALAPPDATA "anaconda3\Scripts\conda.exe"),
        (Join-Path $env:ProgramData "miniconda3\Scripts\conda.exe"),
        (Join-Path $env:ProgramData "anaconda3\Scripts\conda.exe")
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    return $null
}

function Find-Vcvars64 {
    # Prefer the oldest installed VS toolset: newer STLs require newer CUDA versions
    # (VS 2022 17.10+ needs CUDA >= 12.4, VS 2026 needs CUDA >= 13.4).
    $candidates = @()
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $json = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json 2>$null | Out-String
        if ($json.Trim()) {
            try {
                $installations = $json | ConvertFrom-Json
                foreach ($inst in @($installations)) {
                    $candidate = Join-Path $inst.installationPath "VC\Auxiliary\Build\vcvars64.bat"
                    if (Test-Path $candidate) {
                        $major = 999
                        try { $major = [int]($inst.installationVersion.Split(".")[0]) } catch { }
                        $candidates += [pscustomobject]@{ Major = $major; Path = $candidate }
                    }
                }
            } catch { }
        }
    }
    if ($candidates.Count -gt 0) {
        return ($candidates | Sort-Object Major | Select-Object -First 1).Path
    }
    $roots = @(
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio"),
        (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio")
    )
    foreach ($root in $roots) {
        if (Test-Path $root) {
            $match = Get-ChildItem -Path $root -Recurse -Filter "vcvars64.bat" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($match) { return $match.FullName }
        }
    }
    return $null
}

function Find-Nvcc([string]$EnvDir) {
    $candidates = @()
    if ($env:CUDA_HOME) { $candidates += (Join-Path $env:CUDA_HOME "bin\nvcc.exe") }
    if ($env:CUDA_PATH) { $candidates += (Join-Path $env:CUDA_PATH "bin\nvcc.exe") }
    $candidates += (Join-Path $EnvDir "Library\bin\nvcc.exe")
    $candidates += (Join-Path $EnvDir "bin\nvcc.exe")
    $cudaRoot = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $candidates += (Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName "bin\nvcc.exe" })
    }
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    return $null
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Write-Host "nerfstudio checkout: $repoRoot"

# ---------------------------------------------------------------------------
# 1. conda environment
# ---------------------------------------------------------------------------
Write-Step "Locating conda"
$conda = Find-CondaExe $CondaExe
if (-not $conda) {
    throw "conda not found. Install Miniconda/Anaconda or pass -CondaExe <path to conda.exe>."
}
Write-Host "conda: $conda"

$condaBase = (& $conda info --base).Trim()
$envDir = Join-Path $condaBase "envs\$EnvName"
$python = Join-Path $envDir "python.exe"

if (-not (Test-Path $python)) {
    Write-Step "Creating conda environment '$EnvName' (Python $PythonVersion)"
    & $conda create -n $EnvName "python=$PythonVersion" -y
    if ($LASTEXITCODE -ne 0) { throw "Failed to create conda environment '$EnvName'." }
} else {
    Write-Host "Reusing existing conda environment '$EnvName' at $envDir"
}
if (-not (Test-Path $python)) {
    throw "Could not find python.exe in conda environment '$EnvName' ($envDir)."
}

$pyVersion = (& $python -c "import sys; print('.'.join(map(str, sys.version_info[:3])))").Trim()
Write-Host "Python: $pyVersion ($python)"
$pyMinor = & $python -c "import sys; print(sys.version_info[1])"
if ([int]$pyMinor -lt 8) { throw "nerfstudio requires Python >= 3.8 (found $pyVersion)." }
if ([int]$pyMinor -lt 10) {
    Write-Warning "Python $pyVersion works, but Python 3.10 is recommended on Windows: many dependencies dropped 3.8 wheels."
}

# ---------------------------------------------------------------------------
# 2. pip + PyTorch
# ---------------------------------------------------------------------------
Write-Step "Upgrading pip"
& $python -m pip install --upgrade pip setuptools wheel

if (-not $SkipTorchInstall) {
    Write-Step "Installing PyTorch $TorchSpec"
    & $python -m pip install "torch==$TorchSpec" "torchvision==$TorchVisionSpec" --extra-index-url $TorchIndexUrl
    if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch $TorchSpec." }
} else {
    Write-Host "Skipping PyTorch install (-SkipTorchInstall)."
}

# ---------------------------------------------------------------------------
# 3. CUDA toolkit (needed by torch JIT extension builds: nerfacc, gsplat, tiny-cuda-nn)
# ---------------------------------------------------------------------------
$nvcc = Find-Nvcc $envDir
if ($nvcc) {
    Write-Host "Found CUDA toolkit: $nvcc"
} elseif ($SkipCudaToolkit) {
    Write-Warning "No CUDA toolkit found and -SkipCudaToolkit was set. CUDA extension JIT builds will fail."
} else {
    Write-Step "Installing CUDA toolkit from conda channel '$CudaChannel' (large download)"
    & $conda install -n $EnvName -c $CudaChannel cuda-toolkit -y
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Failed to install cuda-toolkit via conda. Install the CUDA Toolkit manually from NVIDIA if extension builds fail."
    }
    $nvcc = Find-Nvcc $envDir
    if ($nvcc) { Write-Host "Found CUDA toolkit: $nvcc" }
}

# ---------------------------------------------------------------------------
# 4. MSVC + tiny-cuda-nn (optional; nerfstudio falls back to torch encodings)
# ---------------------------------------------------------------------------
if (-not $SkipTinyCudaNN) {
    $vcvars = Find-Vcvars64
    if (-not $vcvars) {
        Write-Warning "Visual Studio C++ Build Tools not found (vcvars64.bat). Skipping tiny-cuda-nn; install 'Desktop development with C++' and rerun without -SkipTinyCudaNN to build it."
    } else {
        Write-Step "Building tiny-cuda-nn with MSVC ($vcvars)"
        # Build only for this machine's GPU architecture to keep the compile time reasonable.
        $computeCap = $null
        try {
            $computeCap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($computeCap) {
                $env:TCNN_CUDA_ARCHITECTURES = $computeCap.Trim().Replace(".", "")
                Write-Host "TCNN_CUDA_ARCHITECTURES=$($env:TCNN_CUDA_ARCHITECTURES)"
            }
        } catch { }
        # Allow nvcc to build with newer Visual Studio toolsets and work around MSVC's
        # object section limit (C1128) hit by tiny-cuda-nn's encoding.cu.
        $env:NVCC_PREPEND_FLAGS = "-allow-unsupported-compiler -Xcompiler=/bigobj"
        $cmdLine = "call `"$vcvars`" >nul && `"$python`" -m pip install ninja git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
        & cmd.exe /c $cmdLine
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "tiny-cuda-nn build failed. nerfstudio still runs using the slower pure-PyTorch encodings (a warning is printed at startup)."
        }
    }
} else {
    Write-Host "Skipping tiny-cuda-nn (-SkipTinyCudaNN)."
}

# ---------------------------------------------------------------------------
# 5. nerfstudio editable install
# ---------------------------------------------------------------------------
if (-not $SkipInstall) {
    Write-Step "Installing nerfstudio in editable mode"
    & $python -m pip install --prefer-binary -e $repoRoot
    if ($LASTEXITCODE -ne 0) { throw "Failed to install nerfstudio dependencies." }
} else {
    Write-Host "Skipping nerfstudio install (-SkipInstall)."
}

# ---------------------------------------------------------------------------
# 6. Verification
# ---------------------------------------------------------------------------
Write-Step "Verifying environment"
& $python (Join-Path $PSScriptRoot "check_env.py")
$checkExit = $LASTEXITCODE

Write-Host ""
if ($checkExit -eq 0) {
    Write-Host "Setup finished." -ForegroundColor Green
} else {
    Write-Host "Setup finished with warnings - see the report above." -ForegroundColor Yellow
}
Write-Host "Activate the environment with:"
Write-Host "    conda activate $EnvName" -ForegroundColor White
Write-Host "Then run:"
Write-Host "    ns-train nerfacto --data <path to dataset>" -ForegroundColor White
Write-Host ""
Write-Host "MSVC and the CUDA toolkit are detected automatically when nerfstudio is imported,"
Write-Host "so no 'x64 Native Tools Command Prompt' is needed."
