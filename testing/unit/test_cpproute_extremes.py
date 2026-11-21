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
"""The C++ route at the coordinate extremes: an answer or a refusal, never a crash.

EVERY GRID THE GEOMETRY CORE BUILDS IS SIZED FROM A COORDINATE SPAN -- the
boolean engine's tiles, the merger's spatial grid, the clustered union's
cells, the difference's clip-coverage grid -- and at the int32 extremes a
span is ~2**32, at the int64 ones more. Unchecked, the cell count's product
wrapped: a heap write far past a short table, or a table of 10**12 cells.
Here the geometry sits exactly there: two tiny boxes at -2**31 and
2**31 - 1 on both axes, a 10 dbu line across the whole range, and a bar
across it the other way. Every routed command runs on it, and so do the
geometry core's own grids by the binding's direct entries.

Each case runs in a CHILD interpreter, so a crash is this test's failure
and not the death of the worker that ran it. The answers asserted are
counted by hand from the shapes (the docstring of ``_SHAPES`` says which
polygon is which); a command the route hands to its interface may answer
with the interface's refusal of such coordinates, which is an answer
too -- what no command
may do is crash, or report a table it could not allocate.
"""

import json
import subprocess
import sys
import types

import numpy as np
import pytest

from davinci import cpproute

# THE ROUTE IS THE HOST: the C++ commands have no device path, so a device
# trace judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host

#: The child's program: build the layout, run every command on the C++
#: route, print one JSON line per command BEFORE (``begin``) and AFTER
#: (``end``) it runs, so a crash names the command it happened in.
_ROUTED = r'''
import json, os, sys
sys.path.insert(0, sys.argv[2])
import _gdsgen as g
import _layoutgen
import davinci
from davinci.settings import settings

LO, HI = -(1 << 31), (1 << 31) - 1
def box(layer, x0, y0, x1, y1):
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])
cells = b"".join([
    box(1, LO, LO, LO + 10, LO + 10), box(1, HI - 10, HI - 10, HI, HI),
    box(1, LO, -5, HI, 5), box(1, HI - 100, LO, HI, LO + 100),
    box(2, -1, LO, 1, HI), box(2, HI - 5, HI - 5, HI, HI),
    box(2, LO, LO, LO + 3, LO + 3),
    box(3, HI - 50, LO + 20, HI - 20, LO + 80)])
path = _layoutgen.write(os.path.join(sys.argv[1], "extreme.gds"),
                        g.library(g.structure("TOP", cells)))
settings.device = "cpu"
layout = davinci.Layout(path)
a, b, h = (layout.read_layer(n, 0) for n in (1, 2, 3))
commands = {
    "and": lambda: a & b, "not": lambda: a - b, "or": lambda: a | b,
    "xor": lambda: a ^ b, "join": lambda: a.join(b),
    "holes": lambda: (a - h).holes(),
    "with_holes": lambda: (a - h).with_holes(1),
    "without_holes": lambda: (a - h).without_holes(1),
    "ongrid": lambda: a.ongrid(0.005),
    "with_angle": lambda: a.with_angle(80, 100),
    "without_angle": lambda: a.without_angle(80, 100),
    "with_area_ratio": lambda: a.with_area_ratio(1, 2),
    "without_area_ratio": lambda: a.without_area_ratio(1, 2),
    "with_bbox_aspect_ratio": lambda: a.with_bbox_aspect_ratio(1, 2),
    "select": lambda: (a | b).select([0, 1]),
    "to_edges": lambda: a.to_edges(),
    "edge_with_angle": lambda: a.to_edges().with_angle(0, True),
    "interacting": lambda: a.interacting(b),
    "not_interacting": lambda: a.not_interacting(b),
    "interacting_edges": lambda: a.interacting(b.to_edges()),
}
for name, command in commands.items():
    print(json.dumps({"begin": name}), flush=True)
    try:
        got = command()
        line = {"end": name, "type": got.lay_type, "size": int(got.size)}
    except Exception as exc:
        line = {"end": name, "error": type(exc).__name__}
    print(json.dumps(line), flush=True)
'''

#: Per command, the answer counted from the shapes: (layer type, count).
#: a = A1 (10 x 10 at the low corner), A2 (10 x 10 at the high corner),
#: A3 (the line, y -5..5 across the range), A4 (100 x 100 at x high, y
#: low); b = B1 (the bar, x -1..1 across the range), B2 (5 x 5 inside A2),
#: B3 (3 x 3 inside A1); h is a 30 x 60 box inside A4, so a - h holds one
#: polygon with a hole. A selection is a reference into the rows it read.
_SHAPES = {
    "and": ("polygon", 3),             # A3*B1, A2*B2, A1*B3
    "not": ("polygon", 5),             # A3 cut in two, A1 and A2 notched, A4
    "or": ("polygon", 4),              # the cross A3+B1, A1, A2, A4
    "xor": ("polygon", 7),             # the five of `not`, B1 cut in two
    "join": ("polygon", 7),
    "holes": ("polygon", 1),
    "with_holes": ("polygon_ref", 1),
    "without_holes": ("polygon_ref", 3),
    "ongrid": ("edge_pair", 16),       # every vertex: +-2**31 are off the 5 dbu grid
    "with_angle": ("edge_pair", 16),   # the 16 right-angle corners
    "without_angle": ("edge_pair", 0),
    "with_area_ratio": ("polygon_ref", 4),
    "without_area_ratio": ("polygon_ref", 0),
    "with_bbox_aspect_ratio": ("polygon_ref", 3),  # not the 2**32 x 10 line
    "select": ("polygon_ref", 2),
    "to_edges": ("edge", 16),
    "edge_with_angle": ("edge_ref", 8),    # the horizontal edges
    "interacting": ("polygon_ref", 3),     # A1, A2, A3
    "not_interacting": ("polygon_ref", 1),  # A4
    "interacting_edges": ("polygon_ref", 3),
}

#: What a command's interface says to such coordinates when the route
#: hands the command to it: a refusal, raised before anything is computed.
_REFUSALS = {"OverflowError", "FrameOverflow"}


@pytest.fixture(scope="module")
def routed_answers(tmp_path_factory):
    """Every routed command on the extreme layout, from one child run.

    Returns
    -------
    tuple
        ``(answers, crashed_in, run)``: per command name the child's
        ``end`` line, the command a crash happened in (or None), and the
        finished process.
    """
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    tmp = tmp_path_factory.mktemp("extremes")
    run = subprocess.run([sys.executable, "-c", _ROUTED, str(tmp), here],
                         cwd=tmp, capture_output=True, text=True,
                         check=False)
    answers, begun = {}, None
    for line in run.stdout.splitlines():  # loop-ok: one line per command
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if "begin" in record:
            begun = record["begin"]
        else:
            answers[record["end"]] = record
            begun = None
    return answers, begun, run


class TestRoutedCommandsAtTheInt32Extremes:
    """Every routed command answers or refuses; none crashes."""

    @pytest.mark.parametrize("name", sorted(_SHAPES))
    def test_the_command_answers(self, routed_answers, name):
        answers, crashed_in, run = routed_answers
        assert name in answers, (
            f"the child died in {crashed_in!r} (rc {run.returncode}): "
            f"{run.stderr[-800:]}")
        got = answers[name]
        if "error" in got:
            # A TABLE THE ENGINE COULD NOT ALLOCATE is the old wrapped
            # cell count asking for 10**12 cells: never an answer.
            assert got["error"] in _REFUSALS, got
            return
        assert (got["type"], got["size"]) == _SHAPES[name]


#: The child for the geometry core's own grids, reached by the binding's
#: direct entries: each case prints ``answer:`` or ``refused:``, or dies.
_GRIDS = r'''
import sys
import numpy as np
from davinci import _kernel as fc

def region(boxes, merge=True, key=1):
    xs, ys = [], []
    for x0, y0, x1, y1 in boxes:
        xs += [x0, x0, x1, x1]; ys += [y0, y1, y1, y0]
    return fc.Region.from_rings(key << 16, np.array(xs, np.int64),
                                np.array(ys, np.int64),
                                np.full(len(boxes), 4, np.int64), merge)

case = sys.argv[1]
try:
    if case == "clip_coverage_int64":
        # A DIFFERENCE BY A CLIP WHOSE BOUNDS FAR EXCEED ITS MATERIAL: a
        # 1 dbu sliver from -2**62 to 2**62 over 3,000 boxes. Its span,
        # 2**63, overflowed int64 and sized a 12-cell coverage grid that
        # the edge walk wrote far past (a segmentation fault).
        subject = region([(20 * i, -5, 20 * i + 10, 5) for i in range(3000)])
        e = 1 << 62
        clip = region([(-e, 0, e, 1)], merge=False, key=2)
        got = subject.boolean_tiled(clip, "not")
    elif case == "clip_coverage_wide":
        # The same difference by a sliver across +-2**60, the widest
        # coordinates the engine takes: every box is cut in two.
        subject = region([(20 * i, -5, 20 * i + 10, 5) for i in range(3000)])
        e = 1 << 60
        clip = region([(-e, 0, e, 1)], merge=False, key=2)
        got = subject.boolean_tiled(clip, "not")
        assert got.count() == 6000 and got.area() == 3000 * 90, \
            (got.count(), got.area())
    elif case == "clip_coverage_line":
        # A CLIP PATH WITHOUT AREA beside two with it: a box over the first
        # five subjects, a thin L whose bounds hold every subject but whose
        # material touches none (so the coverage grid is built, ~30 dbu
        # cells), and a line from -2**60 to 2**60 far above them. The line
        # encloses nothing, so it is outside the grid's bounds; walked
        # anyway in steps of one cell it was ~10**17 steps -- a hang.
        subject = region([(20 * i, -5, 20 * i + 10, 5) for i in range(3000)])
        e = 1 << 60
        clip = fc.Region.from_rings(
            2 << 16,
            np.array([0, 0, 95, 95,
                      -100, -100, 60100, 60100, -50, -50,
                      -e, e, 0], np.int64),
            np.array([-100, 100, 100, -100,
                      -100, 2000, 2000, 1900, 1900, -100,
                      1000, 1000, 1000], np.int64),
            np.array([4, 6, 3], np.int64), False)
        got = subject.boolean_tiled(clip, "not")
        assert got.count() == 2995 and got.area() == 2995 * 100, \
            (got.count(), got.area())
    elif case == "xor_tiles_int32":
        # XOR TILES ITS INPUT WHATEVER ITS SIZE: over +-1.54e9 the tile
        # area's double product passed int64 and the int cols * rows
        # wrapped to a table 1.5e6 times too short for the tiles written.
        e = 1540096000
        a = region([(-e, -e, -e + 10, -e + 10), (e - 10, e - 10, e, e)])
        b = region([(-e, -e, -e + 5, -e + 5)], key=2)
        got = a.boolean_tiled(b, "xor")
        assert got.count() == 2 and got.area() == 100 + 75, \
            (got.count(), got.area())
    elif case == "merge_points_int32":
        # THE MERGER'S CELL SIZE FOLLOWS THE MEAN EXTENT: point-sized
        # rings at the two int32 corners gave a 1 dbu cell, a 2**32 x 2**32
        # cell count whose int64 product wrapped to 0, and a one-cell table.
        lo, hi = -(1 << 31), (1 << 31) - 1
        xs = [lo, lo, lo, hi, hi, hi, lo, lo, lo + 10, lo + 10]
        ys = [lo, lo, lo, hi, hi, hi, lo, lo + 10, lo + 10, lo]
        got = fc.Region.from_rings(1 << 16, np.array(xs, np.int64),
                                   np.array(ys, np.int64),
                                   np.array([3, 3, 4], np.int64), False)
        got.merged_tiled()
        assert got.count() == 1 and got.area() == 100, \
            (got.count(), got.area())
    else:
        raise SystemExit(f"unknown case {case}")
    print("answer:", got.count())
except (ValueError, OverflowError) as exc:
    print("refused:", type(exc).__name__, exc)
'''


class TestTheFlatEngineGridsAtTheExtremes:
    """The engine's grids, reached directly: an answer or a refusal."""

    @pytest.mark.parametrize("case,outcome", [
        ("clip_coverage_int64", "refused:"),
        ("clip_coverage_wide", "answer:"),
        ("clip_coverage_line", "answer:"),
        ("xor_tiles_int32", "answer:"),
        ("merge_points_int32", "answer:")])
    def test_the_grid_holds(self, tmp_path, case, outcome):
        # A TIME LIMIT, because a grid walk that never ends is a failure
        # too: each case answers in about a second.
        try:
            run = subprocess.run([sys.executable, "-c", _GRIDS, case],
                                 cwd=tmp_path, capture_output=True,
                                 text=True, check=False, timeout=120)
        except subprocess.TimeoutExpired:
            pytest.fail(f"{case}: no answer within 120 s")
        assert run.returncode == 0, run.stderr[-800:]
        assert run.stdout.startswith(outcome), run.stdout + run.stderr[-800:]


#: One int64 value past int32 at the end of each answer column.
_PAST = (1 << 31) + 89


def _stand_in(width):
    """A layer stand-in: identity and a layout of ``width`` coordinates.

    Parameters
    ----------
    width : str
        ``"int32"`` or ``"int64"``, the layout's ``coord_width``.

    Returns
    -------
    types.SimpleNamespace
        What the route's answer builders read before building.
    """
    return types.SimpleNamespace(
        _layer=1, _datatype=0,
        _layout=types.SimpleNamespace(coord_width=width))


class TestTheAnswerIsNeverNarrowedSilently:
    """A route answer past the run's int32 width is refused, not wrapped.

    The geometry core answers in int64 and the route stores its answers at
    the run's width. A value past int32 on an int32 run -- a layer whose
    columns are wider than its layout says -- wrapped in that cast and put
    the shape on the far side of the plane. Now each of the
    three answer builders refuses it before it builds anything.
    """

    @pytest.mark.parametrize("build", [
        pytest.param(lambda like: cpproute._polygon_layer(
            like, np.array([0, _PAST, _PAST, 0], np.int64),
            np.array([0, 0, 10, 10], np.int64), np.array([4], np.int64)),
            id="polygon"),
        pytest.param(lambda like: cpproute._edge_layer(
            like, np.array([[0, 0, _PAST, 0]], np.int64)), id="edge"),
        pytest.param(lambda like: cpproute.pair_layer(
            like, np.array([[0, 0, 10, 0]], np.int64),
            np.array([[0, 5, _PAST, 5]], np.int64)), id="edge_pair"),
    ])
    def test_a_value_past_int32_is_refused(self, build):
        """Each builder raises OverflowError on an int32 run.

        Parameters
        ----------
        build : callable
            Calls one builder on a stand-in layer.
        """
        with pytest.raises(OverflowError, match="int32 width"):
            build(_stand_in("int32"))

    def test_the_width_is_the_runs_when_every_value_fits(self):
        """In range on int32, past int32 on int64: the run's width."""
        fits = np.array([-(1 << 31), (1 << 31) - 1], np.int64)
        past = np.array([_PAST], np.int64)
        assert cpproute._answer_width(_stand_in("int32")._layout,
                                      fits) is np.int32
        assert cpproute._answer_width(_stand_in("int64")._layout,
                                      past) is np.int64
