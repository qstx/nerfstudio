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

"""Helpers for checking if programs are installed"""

import shutil
import subprocess
import sys
from typing import Optional

from nerfstudio.utils.rich_utils import CONSOLE


def get_ffmpeg_cmd() -> Optional[str]:
    """Return the ffmpeg command to use on this machine.

    Uses an ``ffmpeg`` executable on PATH when available. On Windows, where ffmpeg is not
    installed by default, falls back to the binary bundled with ``imageio-ffmpeg``.

    Returns:
        The command string (quoted when it is a full path), or ``None`` if ffmpeg was not found.
    """
    if shutil.which("ffmpeg") is not None:
        return "ffmpeg"
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - optional dependency / platform specific
        ffmpeg_exe = None
    if ffmpeg_exe:
        return f'"{ffmpeg_exe}"'
    return None


def check_ffmpeg_installed():
    """Checks if ffmpeg is installed."""
    if get_ffmpeg_cmd() is None:
        CONSOLE.print("[bold red]Could not find ffmpeg. Please install ffmpeg.")
        print("See https://ffmpeg.org/download.html for installation instructions.")
        sys.exit(1)


def check_colmap_installed(colmap_cmd: str):
    """Checks if colmap is installed."""
    try:
        out = subprocess.run([colmap_cmd, "-h"], capture_output=True, check=False)
        returncode = out.returncode
    except OSError:
        returncode = 1
    if returncode != 0:
        CONSOLE.print("[bold red]Could not find COLMAP. Please install COLMAP.")
        print("See https://colmap.github.io/install.html for installation instructions.")
        sys.exit(1)


def check_curl_installed():
    """Checks if curl is installed."""
    curl_path = shutil.which("curl")
    if curl_path is None:
        CONSOLE.print("[bold red]Could not find [yellow]curl[red], Please install [yellow]curl")
        sys.exit(1)
