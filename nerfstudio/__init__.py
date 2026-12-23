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

import sys as _sys

if _sys.platform == "win32":
    # Make the MSVC toolchain and CUDA toolkit discoverable before any dependency
    # JIT-compiles a CUDA extension (nerfacc, gsplat, tiny-cuda-nn), and keep console
    # output from crashing on codepages that cannot encode emoji.
    # See nerfstudio/utils/windows.py for details.
    from nerfstudio.utils.windows import (
        configure_windows_stdio as _configure_windows_stdio,
        setup_windows_build_env as _setup_windows_build_env,
    )

    _configure_windows_stdio()
    _setup_windows_build_env()
    del _configure_windows_stdio, _setup_windows_build_env

del _sys
