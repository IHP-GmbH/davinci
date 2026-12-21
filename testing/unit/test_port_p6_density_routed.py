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
"""Density's window sums through an installed math router (``port/p6/density_routed.hpp``).

Overlapping windows (a step that is a fraction of the size) are cut into
cells, the cells' twice areas scanned in place, and the windows summed from
them by the run's math router (``WindowSum2D``). The path is exact by
construction -- rectilinear cells are exact integers, a window is the sum of
its cells, and the host proves no sum leaves int64 -- so every answer here
must equal the plain scan's byte for byte, and a run with no router (or one
whose measured choice is the CPU) must never take it.

These tests run on any machine: the router is built with the GPU off,
``DAVINCI_DENSITY_WINDOWS_HOST=1`` makes the path take the router's CPU form
(the host form), and ``DAVINCI_LANE_DENSITY_MIN_CELLS`` keeps the nets' device
lane out (a ``--device=gpu`` session opens it). The device's own equality --
the lane's and a device router's -- is ``testing/gpu/test_device_density.py``.
"""

import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _kernel
from davinci.settings import settings

HOST_FORM = "DAVINCI_DENSITY_WINDOWS_HOST"

# Overlapping windows (cells 1 x 1 um, 2 x 2 per window; then 1 x 1 um cells,
# 3 x 2 per window every 2 x 1) and non-overlapping ones (one cell a window).
OVERLAPPING = [dict(tile_size=(2, 2), tile_step=(1, 1)),
               dict(tile_size=(3, 2), tile_step=(2, 1))]
ONE_CELL = dict(tile_size=(2, 2), tile_step=(2, 2))


@pytest.fixture(autouse=True)
def no_lane(monkeypatch):
    """The nets' lane never sums a window here, open or not: these tests hold the router's path."""
    monkeypatch.setenv("DAVINCI_LANE_DENSITY_MIN_CELLS", str(1 << 62))


@pytest.fixture(scope="module")
def cpu_router():
    """A math router with the GPU off: its only backend is the CPU's (no device probed)."""
    text, _ = _kernel.machine_probe(accelerators=False, cache_mode="skip")
    return _kernel.machine_math_router(text, gpu="off", max_threads=2, scale=1 / 64)


def _layout(tmp_path, sloped):
    """Rectilinear boxes apart from each other (and a 45-degree triangle with a hole)."""
    body = b"".join(g.boundary(1, 0, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
                    for x, y, w, h in ((0, 0, 1500, 700), (2300, 400, 900, 2600),
                                       (4100, 3100, 3000, 1200), (700, 5200, 5300, 300)))
    if sloped:
        body += g.boundary(1, 0, [(9000, 0), (9000, 6000), (15000, 0), (9000, 0),
                                  (10000, 1000), (12000, 1000), (10000, 3000), (10000, 1000),
                                  (9000, 0)])
    path = tmp_path / "routed.gds"
    path.write_bytes(g.library(g.structure("TOP", body)))
    return str(path)


def _answer(layer):
    """The windows (as boxes) and their measurement columns, in report order."""
    x, y, sizes, _ = layer.row_vertices()
    boxes, off = [], 0
    for n in (int(n) for n in sizes):
        xs, ys = np.asarray(x[off:off + n]), np.asarray(y[off:off + n])
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        off += n
    return boxes, {name: layer._props.column(name).tolist() for name in layer._props.names()}


def _scan(path, options):
    """One unbounded scan (every window kept), and the routed counts it moved."""
    before = _kernel.port_p6_routed_stats()
    got = _answer(davinci.Layout(path).read_layer(1, 0).with_density(**options))
    after = _kernel.port_p6_routed_stats()
    return got, [b - a for a, b in zip(before, after)]


def _routed(router, path, options, monkeypatch, host_form=True):
    """The same scan with `router` installed (and the host form named or not)."""
    if host_form:
        monkeypatch.setenv(HOST_FORM, "1")
    else:
        monkeypatch.delenv(HOST_FORM, raising=False)
    router.install()
    try:
        return _scan(path, options)
    finally:
        router.uninstall()
        monkeypatch.delenv(HOST_FORM, raising=False)


@pytest.mark.parametrize("options", OVERLAPPING + [ONE_CELL])
def test_without_a_router_nothing_is_routed(tmp_path, monkeypatch, options):
    """A run with no router installed never reaches one, host form named or not.

    A host-only run (the CPU device or the gpu switch off) does not even
    plan the cells: nothing is counted at all -- unless a lane is open in the
    process. The lane's own tests open one explicitly, on any OpenCL device,
    in a CPU run as well (testing/README.md), and density takes an OPEN nets
    lane as the merges do (``merge_lane_open``); a worker that ran one of them
    first plans the cells and declines this layer, far below the lane's
    smallest call (one declined scan, nothing routed).
    """
    monkeypatch.setenv(HOST_FORM, "1")
    _, moved = _scan(_layout(tmp_path, sloped=False), options)
    assert moved[:2] == [0, 0]
    if (settings.device == "cpu" or settings.gpu == "off") and not _kernel.lane_ready("nets"):
        assert moved == [0, 0, 0]


@pytest.mark.parametrize("sloped", [False, True], ids=["rectilinear", "mixed"])
@pytest.mark.parametrize("options", OVERLAPPING, ids=["2x2", "3x2_step_2x1"])
def test_host_form_equals_the_scan(tmp_path, monkeypatch, cpu_router, options, sloped):
    """Cells summed by the router's CPU form give the plain scan's windows and areas.

    The mixed layer takes the in-place branch with its sloped polygon skipped,
    so the routed path answers the rectilinear part and the sloped one keeps
    its own scan; both layers end equal to the plain scan.
    """
    path = _layout(tmp_path, sloped)
    plain, moved = _scan(path, options)
    assert moved[:2] == [0, 0]
    routed, moved = _routed(cpu_router, path, options, monkeypatch)
    assert routed == plain
    assert moved[0] >= 1 and moved[1] == 0, moved


@pytest.mark.parametrize("options", OVERLAPPING, ids=["2x2", "3x2_step_2x1"])
def test_routed_areas_equal_a_numpy_reference(tmp_path, monkeypatch, cpu_router, options):
    """Every window's twice area through the router equals 2 x the boxes' area inside it."""
    path = _layout(tmp_path, sloped=False)
    (windows, columns), moved = _routed(cpu_router, path, options, monkeypatch)
    assert moved[0] == 1
    boxes = np.array([(0, 0, 1500, 700), (2300, 400, 3200, 3000),
                      (4100, 3100, 7100, 4300), (700, 5200, 6000, 5500)], np.int64)
    w = np.array(windows, np.int64)
    dx = np.clip(np.minimum(w[:, None, 2], boxes[None, :, 2]) - np.maximum(w[:, None, 0], boxes[None, :, 0]), 0, None)
    dy = np.clip(np.minimum(w[:, None, 3], boxes[None, :, 3]) - np.maximum(w[:, None, 1], boxes[None, :, 1]), 0, None)
    want = (2 * (dx * dy).sum(axis=1)).tolist()
    assert len(windows) > 20 and any(want)
    assert columns["density_num2"] == want


def test_the_routers_cpu_choice_declines_without_the_host_form(tmp_path, monkeypatch, cpu_router):
    """A router whose measured choice is the CPU leaves the scan to the CPU scan itself."""
    path = _layout(tmp_path, sloped=False)
    plain, _ = _scan(path, OVERLAPPING[0])
    routed, moved = _routed(cpu_router, path, OVERLAPPING[0], monkeypatch, host_form=False)
    assert routed == plain
    assert moved[0] == 0 and moved[1] == 0 and moved[2] >= 1, moved


def test_one_cell_windows_have_nothing_to_sum(tmp_path, monkeypatch, cpu_router):
    """Windows that do not overlap are one cell each: declined, the plain scan answers."""
    path = _layout(tmp_path, sloped=False)
    plain, _ = _scan(path, ONE_CELL)
    routed, moved = _routed(cpu_router, path, ONE_CELL, monkeypatch)
    assert routed == plain
    assert moved[0] == 0 and moved[2] >= 1, moved


def test_sloped_only_layer_never_reaches_the_router(tmp_path, monkeypatch, cpu_router):
    """A layer of one sloped polygon keeps the boolean scan: the router is never asked."""
    path = tmp_path / "sloped.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(
        1, 0, [(0, 0), (0, 6000), (6000, 0)]))))
    plain, _ = _scan(str(path), OVERLAPPING[0])
    routed, moved = _routed(cpu_router, str(path), OVERLAPPING[0], monkeypatch)
    assert routed == plain
    assert moved == [0, 0, 0]
