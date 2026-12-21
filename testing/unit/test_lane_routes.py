# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""The route filter: ``DAVINCI_GPU_ROUTE`` offers the device lane only the routes it names.

The lane reaches devices by four device routes (1 OpenCL GPU, 2 CUDA, 3 CUDA
with unified memory, 5 OpenCL CPU device; ``src/kernel/checks/lane/
choice.hpp``, ``route_allowed``); route 6 is the native C++ kernels alone.
A filter that names no device route -- ``cpu``, or only names the lane does
not know -- must leave the lane off without opening any device library, on
any machine: what a CPU-path run that names its route relies on. (Each
device route's answers on a real device are ``testing/gpu/test_routes.py``.)
"""

import json
import os
import subprocess
import sys

import pytest

HANG_S = 300

SCRIPT = ("import json\nfrom davinci import _kernel\n"
          "ready, reason = _kernel.lane_configure(False, selector='', threads=1, deferred=False)\n"
          "maps = open('/proc/self/maps', encoding='utf-8').read()\n"
          "print(json.dumps({'ready': ready, 'reason': reason, "
          "'loaded': 'libOpenCL' in maps or 'libcuda' in maps or 'libnvrtc' in maps}))\n")


@pytest.mark.parametrize("named", ["cpu", "6", "CPU", " cpu , native-only ", "no-such-route"])
def test_a_filter_of_no_device_route_opens_nothing(tmp_path, named):
    """The lane stays off, says why, and no OpenCL or CUDA library is mapped."""
    env = dict(os.environ, DAVINCI_OPENCL_CACHE=str(tmp_path), DAVINCI_GPU_ROUTE=named)
    for name in ("DAVINCI_OPENCL_ANY_DEVICE", "DAVINCI_OPENCL_DEVICE", "DAVINCI_OPENCL_RECALIBRATE"):  # loop-ok
        env.pop(name, None)
    done = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True,
                          timeout=HANG_S, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert not report["ready"]
    assert "DAVINCI_GPU_ROUTE allows no device route" in report["reason"]
    assert not report["loaded"]
