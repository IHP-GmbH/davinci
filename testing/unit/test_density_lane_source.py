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
"""Density's window sums in the nets' lane program, for both device builds.

The three kernels (``net_density_rows``, ``net_density_columns``,
``net_density_sums``) live in the nets' OpenCL C source, so the OpenCL
route builds them at run time and the CUDA routes' build compiles them with
nvcc from the same text (``python/_cudabuild.py``). Read here without any
device: the program text declares them, the CUDA translation keeps them
kernels, the driver creates each by name, the launch parameters agree on
both sides, and the kernels' arithmetic -- a summed-area table and four
corners, all modulo 2**64 -- equals direct window sums, wrapping included.
"""

import importlib.util
import os
import re

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LANE = os.path.join(ROOT, "src", "kernel", "checks", "lane")
KERNELS = ("net_density_rows", "net_density_columns", "net_density_sums")


def _cudabuild():
    """The package build's CUDA module, loaded from its file (it builds nothing on import)."""
    spec = importlib.util.spec_from_file_location("_cudabuild_density", os.path.join(ROOT, "python", "_cudabuild.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(name):
    """One lane source file's text."""
    with open(os.path.join(LANE, name), encoding="utf-8") as handle:
        return handle.read()


def test_the_nets_program_declares_the_kernels():
    """The run time's nets program text holds each kernel, once."""
    nets = _cudabuild().program_sources()["nets"]
    for name in KERNELS:
        assert len(re.findall(r"__kernel void " + name + r"\(", nets)) == 1, name


def test_the_cuda_translation_keeps_them_kernels():
    """nvcc's text marks helpers device functions, never these kernels or their parameter type."""
    build = _cudabuild()
    text = build.cuda_text("", build.program_sources()["nets"])
    for name in KERNELS:
        assert re.search(r"^__kernel void " + name + r"\(", text, re.M), name
    assert "__device__ __kernel" not in text
    assert "__device__ typedef" not in text and "__device__ } WindowParams" not in text


def test_the_driver_creates_each_kernel_and_the_parameters_agree():
    """Each kernel is in the driver's table; both sides' WindowParams are eight 8-byte fields."""
    driver = _read("driver.cpp")
    for name in KERNELS:
        assert '"' + name + '"' in driver, name
    host = re.search(r"struct WindowParams \{\s*std::int64_t ([^;]*);", driver).group(1)
    device = re.search(r"typedef struct \{\s*long ([^;]*);\s*\} WindowParams;", _read("net_kernel_source.cpp")).group(1)
    fields = [f.strip() for f in host.split(",")]
    assert fields == [f.strip() for f in device.split(",")]
    assert fields == ["rows", "cols", "wr", "wc", "sr", "sc", "out_rows", "out_cols"]


def _kernels_in_numpy(cells, window, step):
    """The three kernels' arithmetic, step for step, in uint64 (wrapping like ulong)."""
    table = np.cumsum(np.cumsum(cells.astype(np.uint64), axis=1, dtype=np.uint64), axis=0, dtype=np.uint64)
    rows, cols = cells.shape
    out_rows, out_cols = (rows - window[0]) // step[0] + 1, (cols - window[1]) // step[1] + 1
    out = np.empty((out_rows, out_cols), np.uint64)
    with np.errstate(over="ignore"):  # ulong arithmetic wraps by design
        for i in range(out_rows):  # loop-ok: reference
            for j in range(out_cols):  # loop-ok: reference
                r0, c0 = i * step[0], j * step[1]
                r1, c1 = r0 + window[0] - 1, c0 + window[1] - 1
                total = table[r1, c1]
                if r0 > 0:
                    total -= table[r0 - 1, c1]
                if c0 > 0:
                    total -= table[r1, c0 - 1]
                if r0 > 0 and c0 > 0:
                    total += table[r0 - 1, c0 - 1]
                out[i, j] = total
    return out.view(np.int64)


@pytest.mark.parametrize("window,step", [((2, 2), (1, 1)), ((3, 2), (2, 1)), ((1, 4), (1, 3))])
def test_corner_sums_equal_direct_window_sums(window, step):
    """Four corners modulo 2**64 are the windows' exact sums -- also where partial sums wrap."""
    rng = np.random.default_rng(7)
    cells = rng.integers(0, 1 << 20, (9, 11)).astype(np.int64)
    # five cells of about 2**62, far enough apart that no window holds two: the table's sums wrap
    # past 2**64, every window's sum still fits int64
    for k, (i, j) in enumerate(((0, 0), (0, 10), (8, 0), (8, 10), (4, 5))):  # loop-ok: fixture
        cells[i, j] = (1 << 62) + 12345 * k
    got = _kernels_in_numpy(cells, window, step)
    want = np.array([[int(cells[i * step[0]:i * step[0] + window[0], j * step[1]:j * step[1] + window[1]].sum())
                      for j in range(got.shape[1])] for i in range(got.shape[0])], dtype=object)  # loop-ok: reference
    assert got.astype(object).tolist() == want.tolist()
