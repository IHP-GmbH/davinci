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
"""Density's window sums on the device answer the CPU scan exactly, and the device did it.

THE PATH (``port/p6/density_routed.hpp``): overlapping density windows cut
into cells, the cells' twice areas scanned on the host, the windows summed
from them on a device -- a summed-area table and four corners per window,
integers modulo 2**64 inside a bound the host proves, so exact by
construction. Two takers, in order:

the nets' lane
    (``net_density_rows`` / ``_columns`` / ``_sums`` in the lane's OpenCL C
    source, which the CUDA routes' build compiles too) wherever the lane is
    already open in the process -- the merges' rule, taken by ``"auto"``;
an installed math router
    (``machine/math_opencl.cpp``) where its calibration picks a device for
    that many cells.

HOW IT IS SHOWN. A scene of boxes is scanned with every taker held off (the
CPU scan) and again with the lane, then with a device router installed: the
windows and every measurement must be the same; the lane must have answered
its scan, and the router's scan must say a device answered exactly when the
router's own choice for that many cells is a device (asked of the router
directly on a grid of the same shape), declined otherwise.
"""

import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _kernel

OPTIONS = dict(tile_size=(2, 2), tile_step=(1, 1))
FLOOR = "DAVINCI_LANE_DENSITY_MIN_CELLS"


@pytest.fixture(scope="module")
def device_router():
    """A calibrated math router with the GPU on (its device forms measured and checked)."""
    text, _ = _kernel.machine_probe(cache_mode="skip")
    return _kernel.machine_math_router(text, gpu="on", max_threads=4)


def _scene(tmp_path, side_um):
    """Boxes of 0.3-1.2 um on a 1.6 um pitch over a square of `side_um` microns."""
    rng = np.random.default_rng(side_um)
    n = side_um * 1000 // 1600
    body = []
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            w, h = (int(v) for v in rng.integers(300, 1200, 2))
            x, y = 1600 * i, 1600 * j
            body.append(g.boundary(1, 0, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]))
    path = tmp_path / f"density_{side_um}.gds"
    path.write_bytes(g.library(g.structure("TOP", b"".join(body))))
    return str(path)


def _scan(path, monkeypatch, lane):
    """One unbounded scan: its windows' corners, its measurements and the routed counts it moved."""
    if lane:
        monkeypatch.delenv(FLOOR, raising=False)
    else:
        monkeypatch.setenv(FLOOR, str(1 << 62))
    before = _kernel.port_p6_routed_stats()
    got = davinci.Layout(path).read_layer(1, 0).with_density(**OPTIONS)
    after = _kernel.port_p6_routed_stats()
    x, y, sizes, _ = got.row_vertices()
    starts = np.concatenate([[0], np.cumsum(np.asarray(sizes, np.int64))[:-1]])
    corners = (np.minimum.reduceat(np.asarray(x), starts), np.minimum.reduceat(np.asarray(y), starts))
    columns = {name: np.asarray(got._props.column(name)) for name in ("density_num2", "density_den2")}
    return corners, columns, [b - a for a, b in zip(before, after)]


def _same(got, want):
    """Assert two scans' windows and measurements are the same arrays."""
    for a, b in zip(got[0], want[0]):  # loop-ok: two corner columns
        np.testing.assert_array_equal(a, b)
    for name, column in want[1].items():  # loop-ok: two measurement columns
        np.testing.assert_array_equal(got[1][name], column)


@pytest.mark.parametrize("side_um", [64, 512])
def test_the_lane_sums_the_windows(on_the_gpu, tmp_path, monkeypatch, side_um):
    """The open nets' lane answers the scan, with the CPU scan's windows and areas."""
    assert on_the_gpu
    path = _scene(tmp_path, side_um)
    *plain, moved = _scan(path, monkeypatch, lane=False)
    assert moved[:2] == [0, 0]
    *lane, moved = _scan(path, monkeypatch, lane=True)
    _same(lane, plain)
    assert moved == [1, 1, 0], moved


@pytest.mark.parametrize("side_um", [64, 512])
def test_a_device_router_sums_the_windows(tmp_path, monkeypatch, device_router, side_um):
    """The routed scan equals the CPU scan; a device answered iff the router chose one."""
    path = _scene(tmp_path, side_um)
    *plain, moved = _scan(path, monkeypatch, lane=False)
    assert moved[:2] == [0, 0]
    device_router.install()
    try:
        *routed, moved = _scan(path, monkeypatch, lane=False)
    finally:
        device_router.uninstall()
    _same(routed, plain)
    # the cells of 2 x 2 windows every cell: one more cell than windows per axis
    cells = (np.unique(plain[0][0]).size + 1, np.unique(plain[0][1]).size + 1)
    _, backend = device_router.window_sum_2d(np.zeros(cells, np.int64), (2, 2), (1, 1))
    if backend != "cpu":
        assert moved[:2] == [1, 1], (backend, moved)
    else:
        assert moved[:2] == [0, 0] and moved[2] >= 1, (backend, moved)
