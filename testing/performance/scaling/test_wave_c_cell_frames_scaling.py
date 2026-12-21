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
"""The timing guards of ``testing/unit/test_wave_c_cell_frames.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import klayout.db as db
import davinci
from davinci._port_p1_cmds import cell_frame_rows
from hiercorpus.compare import kl_snapshot, snapshot

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as g  # noqa: E402
import test_wave_c_cell_frames as unit  # noqa: E402

_array_layout = unit._array_layout
_assert_same_geometry = unit._assert_same_geometry
_deep_reference = unit._deep_reference
_region = unit._region
_top_frame_forbidden = unit._top_frame_forbidden
native_route = unit.native_route


def _comb(tmp_path, teeth):
    """One spine with `teeth` long bars across it: a single touching group with many long edges."""
    shapes = g.boundary(1, 0, [(0, 0), (0, teeth * 400), (100, teeth * 400), (100, 0)])
    for i in range(teeth):
        shapes += g.boundary(1, 0, [(0, i * 400), (0, i * 400 + 200), (20000, i * 400 + 200), (20000, i * 400)])
    path = tmp_path / f"comb_{teeth}.gds"
    path.write_bytes(g.library(g.structure("TOP", shapes)))
    return path, davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)


@contextmanager
def _folder(parent):
    """A folder of its own for one fixture, removed after the sample."""
    folder = Path(tempfile.mkdtemp(dir=parent))
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


def test_smoothing_a_long_edged_group_scales_with_its_size(tmp_path):
    """N vs 10N teeth: the vertex re-insertion after the union reads each edge's own line, not every vertex.

    The union of one touching group can hide straight joints; the vertices that
    lie on its output edges are put back. Indexed both ways, a long horizontal
    edge reads the vertices on its own line only, where one x-ordered scan read
    all of them (O(edges x vertices)). The answer is exact against the deep reference.
    """
    path, small = _comb(tmp_path, 150)
    answer = small.smoothed(0.005)
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    want = _region(kl_snapshot(db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
                               .smoothed(5, False)))
    del store
    _assert_same_geometry(_region(snapshot(answer, properties=False)), want)

    @contextmanager
    def prepare(teeth):
        with _folder(tmp_path) as folder:
            layer = _comb(folder, teeth)[1]
            layer.smoothed(0.005)
            yield lambda: layer.smoothed(0.005)

    assert_scaling(prepare, 16, max_size=1600, cached=True)


def test_certificate_scales_with_the_images(tmp_path):
    """N vs 10N images: the joins are box-tree searches, not all pairs.

    The certificate is answered once per layer, so every timed call gets a layout of its own.
    """
    @contextmanager
    def prepare(columns):
        with _folder(tmp_path) as folder:
            layer = _array_layout(folder, columns)[1]
            yield lambda: cell_frame_rows(layer)

    assert_scaling(prepare, 5, fresh=True, max_size=500, minimum=5)


def test_a_huge_ring_among_many_images(tmp_path, monkeypatch):
    """One 8,000-vertex ring beside 400 bent images: certified, exact, bounded in time, and its cost grows with the images.

    The bound (20 s, an absolute wall-time bound kept from before the guards moved to the shared
    helper) is the check on the ring itself: the scaling guard varies the images, and beside the
    ring they are a small part of the cost.
    """
    @contextmanager
    def prepare(columns):
        with _folder(tmp_path) as folder:
            layer = _array_layout(folder, columns, huge=True)[1]
            yield lambda: cell_frame_rows(layer)

    assert_scaling(prepare, 1, fresh=True, max_size=100, minimum=1)
    path, layer = _array_layout(tmp_path, 100, huge=True)
    started = time.perf_counter()
    assert cell_frame_rows(layer) is not None
    assert time.perf_counter() - started < 20.0
    _top_frame_forbidden(monkeypatch)
    for command, args in (("extents", ()), ("non_rectangles", ())):
        _assert_same_geometry(_region(snapshot(getattr(layer, command)(*args), properties=False)),
                              _deep_reference(path, command, args))
