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
"""The device suite: what proves the GPU actually did the work.

THIS TREE IS NOT COLLECTED IN A CPU RUN. Nothing here has a CPU
meaning -- every test asks "did the work happen on the GPU" -- so the
root conftest ignores the directory outright rather than letting it
skip. Run it with:

    pytest testing/gpu --device=gpu
    pytest testing/unit testing/gpu --device=gpu   # the whole suite too

WHAT IT IS FOR. The rest of the suite runs on the GPU by SELECTION:
``--device=gpu`` sets ``settings.device`` and sets the C++ route's OpenCL
device lane up on one GPU (``testing/_gpulane.py``), and the same
correctness tests execute against the same stored answers. That proves
the ANSWERS are right. It does not prove the GPU produced them, because
the C++ kernels answer every call the lane does not, with the same rows.
That is what these files are for: they read the lane's own counters
(``davinci._kernel.lane_counters``) and the route's per-command counts
(``davinci._cppgpu``) around each call, and hold the lane's rows to the
CPU kernels' rows exactly.

THE WORD IS "gpu". ``settings.device`` takes ``"cpu"`` or ``"gpu"``; which
GPU, and through which API, is the lane's business (OpenCL, opened at run
time), and the tests ask the lane rather than naming a vendor.
"""

import os
import sys

import pytest

# THE UNIT SUITE'S HELPERS, reused rather than copied: the layout
# writers, the oracle loaders and the fixture builders all live beside
# the correctness tests, and the device tests exercise the same geometry
# those answers were measured against. pytest only puts that directory
# on the path when it is collecting from it, and this tree can be run
# alone.
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unit"))


@pytest.fixture(scope="session")
def on_the_gpu():
    """Assert the session really runs with the lane on a GPU.

    Returns
    -------
    str
        The lane's description of its device (both operations share it).

    Notes
    -----
    A guard rather than a courtesy: this whole tree is meaningless in a
    CPU run, and the root conftest already refuses ``--device=gpu``
    without a lane on a GPU, so failing here means that rule changed
    underneath it.
    """
    from davinci import _kernel
    from davinci.settings import settings

    assert settings.device == "gpu", (
        f"the device suite ran with settings.device = {settings.device!r}")
    space, nets = _kernel.lane_device("space"), _kernel.lane_device("nets")
    assert space != "cpu" and nets != "cpu", (
        f"the lane is not on a GPU: space: {space}; nets: {nets}")
    assert _kernel.lane_ready("space") and _kernel.lane_ready("nets")
    return space


@pytest.fixture(scope="session", autouse=True)
def no_rejected_device_answers():
    """No device answer of the device suite failed the host's validation.

    Yields
    ------
    None
        Nothing; the assertion runs after the last test of the session.

    Notes
    -----
    A rejected answer is recomputed on the CPU, so the test that met it
    may pass on its own; the count is what keeps the device's error
    visible (the run-wide device trace also fails the very test).
    """
    yield
    from davinci import _kernel

    assert _kernel.lane_counters()["rejected_answers"] == 0
