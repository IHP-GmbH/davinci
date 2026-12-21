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
"""The merged ``interacting`` selection runs on the device lane and answers the CPU's polygons.

THE PATH (``src/kernel/api/relation_lane.hpp``): ``interacting`` /
``not_interacting`` between two merged polygon layers -- the route's merged
form (``_port_p3_cmds._whole_layer_interacting``), which a counted call
always takes -- asks the device first, with the lane options a net
extraction of the same rings gets (``_cppgpu.relations_request``). Where
the join holds at least the nets' minimum of 16,384 rings, the nets' device
join finds the ring pairs sharing a point, the host re-derives every pair
the device decided and classes it (outlines meeting; one ring holding the
other's first vertex), and the polygon pairs follow: an outline meeting, or
a ring's first vertex inside an ODD number of the other polygon's rings (a
polygon lying in a hole has it inside two) -- so a layer with holes runs
there too; the pairs are counted per receiver polygon.

What re-running the suite on the GPU cannot show, shown here: on a GPU run
the lane's ``relation_calls`` grows (the device answered) and nothing was
rejected; the selected polygons equal a CPU run's (``gpu = "off"``) as
bytes, in the same order; a CPU run never asks; a layer with holes runs on
the lane and answers the same, in every placement a hole allows.
"""

import numpy as np
import pytest

import _gdsgen as g  # pylint: disable=import-error
import _layoutgen  # pylint: disable=import-error

import davinci
from davinci import _kernel
from davinci.settings import settings

#: Cells per side of the scene: 2 x 120 x 120 = 28,800 rings, past the 16,384 a device join needs.
GRID, PITCH = 120, 200

#: Counted forms of the command, as the decks call them: one count (at least), two (a window).
COUNTS = [(1,), (2,), (1, 1), (2, 3)]


def _rings(seed):
    """The scene's rings: per cell a box on 1/0 and a box or triangle half a pitch away on 2/0.

    Returns
    -------
    tuple
        ``(receivers, arguments)``, lists of rings of ``(x, y)`` corners.

    Notes
    -----
    Each shape stays inside its own cell's reach, so neither layer's
    polygons overlap or enclose a hole: both merge to the same rings, and an
    argument meets up to four receivers (edges, corners, overlap, both kinds
    of containment, gaps, at random).
    """
    rng = np.random.default_rng(seed)
    mine, theirs = [], []
    for i in range(GRID):  # loop-ok: fixture
        for j in range(GRID):  # loop-ok: fixture
            x, y = i * PITCH, j * PITCH
            w, h = (int(v) for v in rng.integers(20, 100, 2))  # loop-ok: two numbers
            dx, dy = (int(v) for v in rng.integers(0, 40, 2))  # loop-ok: two numbers
            mine.append([(x + dx, y + dy), (x + dx + w, y + dy), (x + dx + w, y + dy + h), (x + dx, y + dy + h)])
            a, b, s = x + 100 + int(rng.integers(0, 60)), y + 100 + int(rng.integers(0, 60)), int(rng.integers(10, 95))
            theirs.append([(a, b), (a + s, b), (a, b + s)] if rng.random() < 0.3
                          else [(a, b), (a + s, b), (a + s, b + s), (a, b + s)])
    return mine, theirs


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The scene as one flat GDS, plus frames and filler on 3/0.

    Returns
    -------
    str
        The file's path.

    Notes
    -----
    On 3/0 every 10th receiver of the diagonal gets a small frame (four bars
    that merge into one polygon with a hole) across its lower left corner,
    so some receivers meet a frame and some do not; 16,000 filler boxes far
    from the scene lift the join past the device's minimum, so only the hole
    keeps the call on the CPU.
    """
    mine, theirs = _rings(11)
    frames = []
    for i in range(0, GRID, 10):  # loop-ok: fixture
        x0, y0 = i * PITCH - 5, i * PITCH - 5
        frames += [[(x0, y0), (x0 + 35, y0), (x0 + 35, y0 + 3), (x0, y0 + 3)],
                   [(x0, y0 + 32), (x0 + 35, y0 + 32), (x0 + 35, y0 + 35), (x0, y0 + 35)],
                   [(x0, y0), (x0 + 3, y0), (x0 + 3, y0 + 35), (x0, y0 + 35)],
                   [(x0 + 32, y0), (x0 + 35, y0), (x0 + 35, y0 + 35), (x0 + 32, y0 + 35)]]
    far = GRID * PITCH + 1000
    frames += [[(far + 30 * i, 30 * j), (far + 30 * i + 10, 30 * j), (far + 30 * i + 10, 30 * j + 10),
                (far + 30 * i, 30 * j + 10)] for i in range(160) for j in range(100)]  # loop-ok: fixture
    body = b"".join(g.boundary(layer, 0, ring)
                    for layer, rings in ((1, mine), (2, theirs), (3, frames))  # loop-ok: fixture
                    for ring in rings)  # loop-ok: fixture
    path = str(tmp_path_factory.mktemp("devrelation") / "scene.gds")
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


@pytest.fixture()
def gpu_run(on_the_gpu):
    """The test's device settings, restored after.

    Yields
    ------
    str
        The lane's device.
    """
    before = settings.device, settings.gpu
    yield on_the_gpu
    settings.device, settings.gpu = before


def _selected(path, command, other, counts, device, switch):
    """One counted selection at one device, with the lane's relation counters around it.

    Returns
    -------
    tuple
        ``(x, y, sizes, relation calls, relation pairs, rejected answers)``.
    """
    settings.device, settings.gpu = device, switch
    layout = davinci.Layout(path)
    before = _kernel.lane_counters()
    answer = getattr(layout.read_layer(1, 0), command)(layout.read_layer(other, 0), *counts)
    x, y, sizes, _offsets = answer.row_vertices()
    after = _kernel.lane_counters()
    grown = [after[k] - before[k] for k in ("relation_calls", "relation_pairs", "rejected_answers")]  # loop-ok
    return (np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64), np.asarray(sizes, dtype=np.int64), *grown)


def _assert_same(on, off):
    """The two runs selected the same polygons, as bytes and in order."""
    for got, want in zip(on[:3], off[:3]):  # loop-ok: three columns
        assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("command", ["interacting", "not_interacting"])
def test_a_counted_interacting_runs_on_the_lane(gpu_run, scene, command, counts):
    on = _selected(scene, command, 2, counts, "gpu", "on")
    off = _selected(scene, command, 2, counts, "cpu", "off")
    _assert_same(on, off)
    assert len(off[2]) > 0, "the scene selects nothing: it shows nothing"
    assert on[3] == 1 and on[4] > 0 and on[5] == 0, f"the device did not answer ({gpu_run}): {on[3:]}"
    assert off[3] == off[4] == 0, "a CPU run asked the device"


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("command", ["interacting", "not_interacting"])
def test_a_layer_with_holes_runs_on_the_lane(gpu_run, scene, command, counts):
    """The frame layer (a hole each) argues: every counted form, both commands, the lane's rows the CPU's."""
    on = _selected(scene, command, 3, counts, "gpu", "on")
    off = _selected(scene, command, 3, counts, "cpu", "off")
    _assert_same(on, off)
    assert len(off[2]) < GRID * GRID or command == "not_interacting", "the frames should not meet every receiver"
    assert on[3] == 1 and on[5] == 0, f"the device did not answer the layer with holes ({gpu_run}): {on[3:]}"


def _frame(x, y, size, bar):
    """Four bars that merge into one frame: a polygon with one hole.

    Returns
    -------
    list of list
        The four rings.
    """
    return [[(x, y), (x + size, y), (x + size, y + bar), (x, y + bar)],
            [(x, y + size - bar), (x + size, y + size - bar), (x + size, y + size), (x, y + size)],
            [(x, y), (x + bar, y), (x + bar, y + size), (x, y + size)],
            [(x + size - bar, y), (x + size, y), (x + size, y + size), (x + size - bar, y + size)]]


def _box(x0, y0, x1, y1):
    """One box ring.

    Returns
    -------
    list
        Its four corners.
    """
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _holed_scene(side):
    """Frames (a polygon with a hole each) and, per frame, an argument in one of seven placements.

    Returns
    -------
    tuple
        ``(frames, arguments)`` as lists of rings. Per frame at (x, y), 100 wide with 10-wide bars,
        the argument is: a box in the hole, apart (meets nothing); a box in the hole on its edge
        (meets); a box across a bar (meets); a frame around the frame, which lies in its hole
        (nothing); a frame inside the hole (nothing); a box far from it (nothing); a box holding
        the whole frame (meets).
    """
    frames, arguments = [], []
    for i in range(side):  # loop-ok: fixture
        for j in range(side):  # loop-ok: fixture
            x, y = i * 300, j * 300
            frames += _frame(x, y, 100, 10)
            kind = (i * side + j) % 7
            if kind == 0:
                arguments.append(_box(x + 30, y + 30, x + 60, y + 60))
            elif kind == 1:
                arguments.append(_box(x + 10, y + 30, x + 40, y + 60))
            elif kind == 2:
                arguments.append(_box(x + 40, y - 20, x + 60, y + 30))
            elif kind == 3:
                arguments += _frame(x - 30, y - 30, 160, 10)
            elif kind == 4:
                arguments += _frame(x + 20, y + 20, 60, 5)
            elif kind == 5:
                arguments.append(_box(x + 150, y + 150, x + 170, y + 170))
            else:
                arguments.append(_box(x - 20, y - 20, x + 120, y + 120))
    return frames, arguments


def _region(rings):
    """A merged region of rings.

    Returns
    -------
    Region
        The region.
    """
    xs = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)  # loop-ok: fixture
    ys = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)  # loop-ok: fixture
    return _kernel.Region.from_rings(7 << 16, xs, ys, sizes, merge=True)


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("frames_receive", [True, False], ids=["frames receive", "frames argue"])
def test_polygons_with_holes_answer_the_cpu_rows(gpu_run, negate, frames_receive):
    """Every placement a hole allows: the device's selection is the CPU's, with the frames on either side.

    Three of the seven placements meet (a box on the hole's edge, across a bar, or holding the
    frame); the other four, among them a frame around the frame and a box or frame inside the
    hole, do not -- on the CPU and on the device alike, as receivers and as arguments.
    """
    frames, arguments = _holed_scene(40)
    a, b = (_region(frames), _region(arguments)) if frames_receive else (_region(arguments), _region(frames))
    before = _kernel.lane_counters()
    got = a.interacting_device(b, 1, (1 << 63) - 1, negate, 1 << 30, 1, 1)  # the join's minimum: 1 ring
    after = _kernel.lane_counters()
    assert got is not None and after["relation_calls"] - before["relation_calls"] == 1, gpu_run
    assert after["rejected_answers"] == before["rejected_answers"]
    want = a.interacting(b, 1, (1 << 63) - 1, negate)
    rows_got, rows_want = np.asarray(a.selection_rows(got)), np.asarray(a.selection_rows(want))
    assert rows_got.tobytes() == rows_want.tobytes()
    assert 0 < len(rows_want) < a.count(), "the scene should select some polygons, not all"


@pytest.mark.parametrize("negate", [False, True])
def test_the_region_call_answers_the_cpu_rows(gpu_run, negate):
    mine, theirs = _rings(23)

    def region(rings):
        xs = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)  # loop-ok: fixture
        ys = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)  # loop-ok: fixture
        sizes = np.array([len(ring) for ring in rings], dtype=np.int64)  # loop-ok: fixture
        return _kernel.Region.from_rings(7 << 16, xs, ys, sizes, merge=True)

    a, b = region(mine), region(theirs)
    before = _kernel.lane_counters()["relation_calls"]
    got = a.interacting_device(b, 1, (1 << 63) - 1, negate, 1 << 30, 1)
    assert got is not None and _kernel.lane_counters()["relation_calls"] - before == 1
    want = a.interacting(b, 1, (1 << 63) - 1, negate)
    assert np.asarray(a.selection_rows(got)).tobytes() == np.asarray(a.selection_rows(want)).tobytes()
