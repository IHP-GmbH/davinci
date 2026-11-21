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
"""The C++ route's regressions, each against KLayout 0.30.9.

EVERY CASE HERE WAS WRONG ON THE C++ ROUTE ONCE, and none of the stored
oracle corpora held the shape that showed it: a circle, a polygon with
holes asked bare for the ones without, a hole sized outward, a join's
overlapping rows read by a preserved body, a coordinate past int32. Each
test builds that shape, runs the command on the C++ route, and holds it to
the answer KLayout 0.30.9 gives in deep mode -- the numbers quoted are its
``count`` and ``area`` (dbu^2) for the same file and the same call.
"""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci.settings import settings

# THE ROUTE IS THE HOST: the C++ commands have no device path, so a device
# trace judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    THE ROUTE'S CASES ARE CPU-RUN CASES whatever device the session
    chose; that a GPU run answers them the same, on the host, is
    ``test_cpproute_device.py``'s subject.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(params=["cpp"])
def route(request):
    """Each test on the C++ route.

    Returns
    -------
    str
        The route.
    """
    return request.param


def _box(layer, x0, y0, x1, y1):
    """A rectangle on ``layer``/0, dbu.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _circle(layer, cx, cy, r, n=64, grid=5):
    """A round pad: an ``n``-gon on a ``grid`` dbu grid.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    pts = [(round((cx + r * math.cos(2 * math.pi * k / n)) / grid) * grid,
            round((cy + r * math.sin(2 * math.pi * k / n)) / grid) * grid)
           for k in range(n)]
    return g.boundary(layer, 0, pts[::-1])


def _layout(tmp_path, name, body):
    """One top cell holding ``body``, opened.

    Returns
    -------
    davinci.Layout
        The layout.
    """
    path = _layoutgen.write(str(tmp_path / f"{name}.gds"),
                            g.library(g.structure("TOP", body)))
    return davinci.Layout(path)


def _host(column):
    """A column as a host int64 array.

    Returns
    -------
    numpy.ndarray
        The values.
    """
    return np.asarray(column, dtype=np.int64)


def _windings(layer):
    """The sign of every materialised ring's shoelace area.

    Returns
    -------
    set of int
        ``{-1}`` when every ring runs clockwise, the product's outers.
    """
    x, y, sizes = _host(layer.x), _host(layer.y), _host(layer.sizes)
    ends = np.cumsum(sizes)
    out = set()
    for start, end in zip(ends - sizes, ends):  # loop-ok: a few rings
        rx, ry = x[start:end], y[start:end]
        out.add(int(np.sign(np.sum(rx * np.roll(ry, -1)
                                   - np.roll(rx, -1) * ry))))
    return out


def _count_area(layer):
    """``(rows, area)`` the way KLayout's report states them.

    Returns
    -------
    tuple of int
        Row count and covered area in dbu^2.
    """
    return int(layer.size), int(layer.area().value) if layer.size else 0


class TestTheBareWithoutHoles:
    """``without_holes()`` keeps the polygons with NO hole.

    The C++ route once negated the bare form twice and kept the polygons
    WITH holes; the IHP deck's circle filter (``get_circle``,
    ``area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(1, 1)``)
    then found no circle, and every round pad's 64 edges came out as
    off-angle markers.
    """

    def test_the_bare_form(self, route, tmp_path):
        layout = _layout(tmp_path, "holecount", (
            _box(1, 0, 0, 10000, 10000) + _box(1, 20000, 0, 30000, 10000)
            + _box(1, 40000, 0, 50000, 10000) + _box(2, 2000, 2000, 3000, 3000)
            + _box(2, 22000, 2000, 23000, 3000)
            + _box(2, 25000, 5000, 26000, 6000)))
        cut = layout.read_layer(1, 0) - layout.read_layer(2, 0)
        assert _count_area(cut.without_holes()) == (1, 100_000_000)
        assert _count_area(cut.with_holes()) == (2, 197_000_000)

    def test_the_deck_circle_filter_finds_the_circle(self, route, tmp_path):
        layout = _layout(tmp_path, "circle", _circle(1, 50000, 50000, 10000)
                         + _box(1, 0, 0, 1000, 2000))
        pads = layout.read_layer(1, 0)
        circles = pads.area_ratio(1.270, 1.276).without_holes() \
            .bbox_aspect_ratio(1, 1)
        assert _count_area(circles) == (1, 313_675_000)
        off_angle = (pads - circles).to_edges().without_angle(0, True) \
            .without_angle(45, True).without_angle(90, True)
        assert off_angle.size == 0


def _ring(tmp_path):
    """A 10 x 10 um plate with two holes, and a frame inside it on 3/0.

    Returns
    -------
    tuple of Layer
        ``(plate with its holes cut, frame)``.
    """
    layout = _layout(tmp_path, "holes", (
        _box(1, 0, 0, 10000, 10000) + _box(2, 2000, 2000, 5000, 5000)
        + _box(2, 6000, 6000, 8000, 9000) + _box(3, 1000, 1000, 9000, 9000)))
    return layout.read_layer(1, 0) - layout.read_layer(2, 0), \
        layout.read_layer(3, 0)


class TestTheHolesArePolygons:
    """``holes()`` answers each hole as an ordinary, outward polygon.

    The C++ route once answered the hole paths as they stood -- negative
    rings owning themselves -- so ``holes().sized(+d)`` SHRANK, the rows
    materialised counter-clockwise, and a preserved body read them inside out.
    """

    def test_the_holes(self, route, tmp_path):
        holes = _ring(tmp_path)[0].holes()
        assert _count_area(holes) == (2, 15_000_000)
        assert _windings(holes) == {-1}

    def test_sizing_a_hole_grows_it(self, route, tmp_path):
        holes = _ring(tmp_path)[0].holes()
        assert _count_area(holes.sized(0.1)) == (2, 17_280_000)
        assert _count_area(holes.sized(-0.1)) == (2, 12_880_000)

    def test_a_selection_reads_them_as_polygons(self, route, tmp_path):
        plate, frame = _ring(tmp_path)
        assert plate.holes().inside(frame).size == 2


def _nested(tmp_path):
    """A 10 x 10 um ring whose 6 x 6 um hole holds a ring of its own.

    Returns
    -------
    Layer
        ``(1 - 2) | (3 - 4)``: two polygons, each with one hole, the
        second inside the first one's hole.
    """
    layout = _layout(tmp_path, "nest", (
        _box(1, 0, 0, 10000, 10000) + _box(2, 2000, 2000, 8000, 8000)
        + _box(3, 3000, 3000, 7000, 7000) + _box(4, 4000, 4000, 6000, 6000)))
    return (layout.read_layer(1, 0) - layout.read_layer(2, 0)) \
        | (layout.read_layer(3, 0) - layout.read_layer(4, 0))


def _kissing_holes(tmp_path):
    """A 10 x 10 um plate with two 3 x 3 um holes touching at one corner.

    Returns
    -------
    Layer
        One polygon with two holes.
    """
    layout = _layout(tmp_path, "kissholes", (
        _box(1, 0, 0, 10000, 10000) + _box(2, 2000, 2000, 5000, 5000)
        + _box(2, 5000, 5000, 8000, 8000)))
    return layout.read_layer(1, 0) - layout.read_layer(2, 0)


class TestEachHoleIsARow:
    """``holes()`` answers one row per hole, unmerged, as KLayout does.

    The C++ route once merged the holes it answered: the hole of a ring
    and the hole of the ring inside it were one row, and so were two holes
    touching at a corner, where KLayout 0.30.9 answers two. A merged-semantics command still reads them merged.
    """

    def test_a_hole_inside_a_hole(self, route, tmp_path):
        holes = _nested(tmp_path).holes()
        assert _count_area(holes) == (2, 36_000_000)  # raw 40,000,000
        assert _count_area(holes.sized(-0.1)) == (1, 33_640_000)
        assert _count_area(holes.with_area(30, None)) == (1, 36_000_000)

    def test_holes_touching_at_a_corner(self, route, tmp_path):
        holes = _kissing_holes(tmp_path).holes()
        assert _count_area(holes) == (2, 18_000_000)
        assert _count_area(holes.sized(0.1)) == (1, 20_440_000)


def _join_operands(tmp_path):
    """Two overlapping boxes on 1/0 and one overlapping them on 2/0.

    Returns
    -------
    tuple of Layer
        ``(a, b)``; merged, ``a`` and ``b`` cover 2 x 1 um together.
    """
    layout = _layout(tmp_path, "join", (
        _box(1, 0, 0, 1000, 1000) + _box(1, 500, 0, 1500, 1000)
        + _box(2, 1400, 0, 2000, 1000)))
    return layout.read_layer(1, 0), layout.read_layer(2, 0)


class TestAJoinIsReadMerged:
    """A command on a materialised ``join`` reads its rows merged.

    The C++ route once flagged every materialised layer merged-clean,
    the join's overlapping rows included, so a preserved body counted the
    overlaps: area 2.6 um^2 for 2.0, three extents for one.
    """

    def test_area(self, route, tmp_path):
        a, b = _join_operands(tmp_path)
        assert int(a.join(b).area().value) == 2_000_000
        assert int((a & a).join(b).area().value) == 2_000_000

    def test_a_filter_and_the_extents(self, route, tmp_path):
        a, b = _join_operands(tmp_path)
        assert a.join(b).with_area(1.5, None).size == 1
        assert a.join(b).extents().size == 1


def _past_int32(tmp_path, route):
    """A 4 x 4 um box at x = 2,199,996,000 dbu: an int64 run, past int32.

    Returns
    -------
    Layer
        The moved box, written under ``route``'s directory.
    """
    path = _layoutgen.write(str(tmp_path / route / "wide.gds"), g.wide_gds())
    return davinci.Layout(path).read_layer(11, 0).moved(200000, 0)


def _answer(call):
    """What a call answered, in comparable form.

    Returns
    -------
    tuple
        ``("refused", type name)`` or ``(kind, rows)``.
    """
    try:
        got = call()
    except Exception as refusal:  # noqa: BLE001 -- any refusal
        return "refused", type(refusal).__name__
    if got.lay_type.startswith("edge_pair"):
        pairs = got.edge_pair_array
        cols = (pairs.a_x1, pairs.a_y1, pairs.a_x2, pairs.a_y2)
    else:
        edges = got.edge_array
        cols = (edges.x1, edges.y1, edges.x2, edges.y2)
    return got.lay_type, sorted(zip(*(_host(c).tolist() for c in cols)))


class TestPastInt32:
    """An int64 run past int32: coordinates never wrap in native answers.

    The geometry core stores its EDGES as int32. Through it the C++ route
    once WRAPPED a coordinate (``to_edges`` x = -2,094,971,296 for
    2,199,996,000) and refused ``ongrid``. KLayout 0.30.9's coordinates are
    32-bit, so the referee is the frozen 1.2.0 answer.
    """

    @pytest.mark.parametrize("call", [
        lambda w: w.to_edges(),
        lambda w: w.ongrid(0.003),
        lambda w: w.with_angle(0, 91),
        lambda w: w.to_edges().with_angle(0),
        lambda w: w.interacting(w).to_edges(),
    ], ids=["to_edges", "ongrid", "corners", "edge_angle", "interacting"])
    def test_the_routes_agree(self, tmp_path, call, request):
        from klayout import db
        from davinci import cpproute

        from _frozen import Frozen

        count = cpproute.route_counts()["cpp"].get("interacting", 0)
        got = _answer(lambda: call(_past_int32(tmp_path, "cpp")))
        if request.node.callspec.id == "interacting":
            # (the 1.2.0 body refused this one: OverflowError)
            assert cpproute.route_counts()["cpp"].get("interacting", 0) > count
            # Materialized operands are independent in this command.
            # Translate their geometric contact to the integer oracle's
            # range, then restore the exact offset in the expected rows.
            region = db.Region(db.Box(0, 0, 4000, 4000))
            edges = region.interacting(region.dup()).edges()
            local_rows = sorted((e.x1, e.y1, e.x2, e.y2) for e in edges.each())
            local = _past_int32(tmp_path, "cpp").moved(-2_199_996, 0)
            assert _answer(lambda: call(local)) == ("edge", local_rows)
            offset = 2_199_996_000
            want = ("edge", [(x1 + offset, y1, x2 + offset, y2)
                             for x1, y1, x2, y2 in local_rows])
        else:
            # the referee past int32, frozen
            got, want = Frozen(__file__).expect(request, got)
        assert got == want

    def test_the_edges_are_not_wrapped(self, route, tmp_path):
        kind, rows = _answer(lambda: _past_int32(tmp_path, route).to_edges())
        assert kind == "edge" and len(rows) == 4
        assert {x for row in rows for x in row[::2]} \
            == {2_199_996_000, 2_200_000_000}


_OVERRUN = """
import numpy as np
from davinci import _kernel
z = np.zeros(4, np.int64)
try:
    _kernel.Region.from_rings(0, z, z, np.array([4, 50_000_000]),
                                merge=False)
except ValueError as exc:
    print("refused:", exc)
"""


def _short_y(layer):
    """Drop the last y, as a malformed carrier would."""
    layer._y = layer._y[:-1]


def _wide_y(layer):
    """Give y a second coordinate width."""
    layer._y = layer._y.astype(np.int64)


def _float_sizes(layer):
    """Make the size column floats."""
    layer._sizes = np.array([4.0])


def _flat_sizes(layer):
    """Make the size column two-dimensional."""
    layer._sizes = np.array([[4]], dtype=np.int64)


def _window_outside(layer):
    """Start a ring past the vertices."""
    layer._offsets = np.array([5, 9])


class TestAMalformedStream:
    """A ring stream is checked before the C++ side walks it.

    The bridge once trusted ``sizes``: four vertices with sizes
    ``[4, 50000000]`` were a segmentation fault, a ``y`` one short a
    garbage coordinate, and a malformed Layer carrier that its preserved
    body refuses was bridged and answered on the C++ route.
    """

    def test_sizes_past_the_vertices_refuse(self, tmp_path):
        run = subprocess.run([sys.executable, "-c", _OVERRUN], cwd=tmp_path,
                             capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr[-500:]
        assert run.stdout.startswith("refused:")

    @pytest.mark.parametrize("x,y,sizes,error", [
        ([0, 0, 10, 10], [0, 10, 10], [4], ValueError),
        ([0, 0, 10, 10, 0], [0, 10, 10, 0, 0], [-4, 9], ValueError),
        ([0.0, 0, 10, 10], [0.0, 10, 10, 0], [4], TypeError),
        (np.array([0, 0, 10, 10], np.int32), [0, 10, 10, 0], [4], TypeError),
        ([[0, 0, 10, 10]], [[0, 10, 10, 0]], [4], ValueError),
    ], ids=["y_short", "negative_size", "floats", "two_widths", "2d"])
    def test_an_inconsistent_stream_refuses(self, x, y, sizes, error):
        from davinci import _kernel

        with pytest.raises(error):
            _kernel.Region.from_rings(0, np.asarray(x), np.asarray(y),
                                      np.asarray(sizes))

    def test_sizes_whose_sum_wraps_refuse(self):
        # FOUR SIZES OF 2**62 AND A 4 sum to 2**64 + 4, which int64 wraps
        # to the vertex count: the check passed them, and only C++ failing
        # to allocate stopped the walk.
        from davinci import _kernel

        z = np.zeros(4, np.int64)
        sizes = np.array([1 << 62] * 4 + [4], np.int64)
        with pytest.raises(ValueError, match="a ring of"):
            _kernel.check_stream(z, z, sizes)
        with pytest.raises(ValueError, match="a ring of"):
            _kernel.Region.from_rings(0, z, z, sizes)

    @pytest.mark.parametrize("corrupt,error,words", [
        (_short_y, ValueError, "equal one-dimensional"),
        (_wide_y, TypeError, "share dynamic int32 or int64"),
        (_float_sizes, TypeError, "integer index/count"),
        (_flat_sizes, ValueError, "equal 1-D columns"),
        (_window_outside, ValueError, "outside"),
    ], ids=["y_short", "two_widths", "float_sizes", "2d_sizes", "outside"])
    def test_a_layer_refuses_as_its_body_does(self, route, corrupt, error,
                                              words):
        from test_cmd_edges import RINGS, _source

        source = _source((RINGS[0],))
        corrupt(source)
        with pytest.raises(error, match=words):
            source.to_edges()

    @pytest.mark.parametrize("corrupt", [
        None, _short_y, _wide_y, _float_sizes, _flat_sizes, _window_outside,
    ], ids=["sound", "y_short", "two_widths", "float_sizes", "2d_sizes", "outside"])
    def test_the_host_check_refuses_as_the_1_2_0_check(self, corrupt):
        # THE ROUTE CHECKS IN NUMPY (_cppcmds._check_ring_windows): it must
        # refuse exactly the carriers the 1.2.0 bodies' check refused, with
        # the same error, and pass the sound one. The bodies' errors are the
        # table of test_a_layer_refuses_as_its_body_does.
        from test_cmd_edges import RINGS, _source

        from davinci import _cppcmds

        source = _source((RINGS[0],))
        if corrupt is not None:
            corrupt(source)
        bodies = {None: None, _short_y: ValueError, _wide_y: TypeError,
                  _float_sizes: TypeError, _flat_sizes: ValueError,
                  _window_outside: ValueError}
        try:
            _cppcmds._check_ring_windows(*(  # loop-ok: four columns
                _cppcmds._host_column(c)
                for c in (source.x, source.y, source.sizes, source.starts)))
            outcome = None
        except (TypeError, ValueError) as exc:
            outcome = type(exc)
        assert outcome == bodies[corrupt]


def _corner_touching(tmp_path):
    """A plate, four bars framing it that touch only at their corners, two
    boxes kissing at one corner, and a cover over everything.

    Returns
    -------
    dict
        ``plate``, ``bars``, ``kiss``, ``cover``: the read layers.
    """
    layout = _layout(tmp_path, "kiss", (
        _box(1, 0, 0, 10000, 10000) + _box(2, 1000, 9000, 9000, 10000)
        + _box(2, 9000, 1000, 10000, 9000) + _box(2, 1000, 0, 9000, 1000)
        + _box(2, 0, 1000, 1000, 9000) + _box(5, 0, 0, 5000, 5000)
        + _box(5, 5000, 5000, 10000, 10000)
        + _box(3, -500, -500, 10500, 10500)))
    return {name: layout.read_layer(number, 0) for name, number in
            (("plate", 1), ("bars", 2), ("kiss", 5), ("cover", 3))}


class TestABooleanIsReadMerged:
    """A boolean keeps pieces touching at a point apart; readers merge them.

    KLayout 0.30.9: ``plate & kiss`` is two polygons and ``plate & bars``
    four -- but merged before a merged-semantics command reads them, so
    ``(plate & bars).holes()`` finds the hole the four bars frame and a
    count sees one kissing pair. The C++ route once flagged the pieces
    merged and answered no hole for ``holes()`` or ``with_holes()``.
    """

    def test_the_pieces_stay_apart(self, tmp_path):
        got = _corner_touching(tmp_path)
        assert _count_area(got["plate"] & got["kiss"]) == (2, 50_000_000)
        # KLayout counts `plate & bars` 4; Clipper2 answers one outer
        # whose hole touches it at the bars' corners, and the route
        # keeps that row: an open row-count convention. The area and the
        # merged view below are KLayout's.
        assert _count_area(got["plate"] & got["bars"])[1] == 32_000_000

    def test_holes_reads_them_merged(self, route, tmp_path):
        got = _corner_touching(tmp_path)
        assert _count_area((got["plate"] & got["bars"]).holes()) \
            == (1, 64_000_000)

    def test_a_count_reads_them_merged(self, route, tmp_path):
        got = _corner_touching(tmp_path)
        assert got["cover"].interacting(got["plate"] & got["kiss"], 2).size \
            == 0
        assert got["cover"].interacting(got["kiss"], 2).size == 0

    def test_with_holes_reads_them_merged(self, tmp_path):
        got = _corner_touching(tmp_path)
        assert _count_area((got["plate"] & got["bars"]).with_holes()) \
            == (1, 32_000_000)


def _three_boxes(tmp_path):
    """Three disjoint boxes, merged, as a hollow C++ answer on that route.

    Returns
    -------
    Layer
        ``layer & layer``.
    """
    layout = _layout(tmp_path, "three", (
        _box(1, 0, 0, 1000, 1000) + _box(1, 3000, 0, 5000, 1000)
        + _box(1, 7000, 0, 10000, 1000)))
    layer = layout.read_layer(1, 0)
    return layer & layer


def _select_outcome(layer, rows):
    """What ``select`` did with ``rows``.

    Returns
    -------
    tuple
        ``("refused", type name)`` or ``("rows", count, area)``.
    """
    try:
        got = layer.select(rows)
    except Exception as refusal:  # noqa: BLE001 -- any refusal
        return "refused", type(refusal).__name__
    return ("rows",) + _count_area(got)


class TestSelectRefusesAsItsBody:
    """``select`` refuses on the C++ route what its 1.2.0 body refused.

    The route once cast the rows straight to int64: a boolean mask became
    the indices ``[1, 0, 1]`` and two polygons, a repeated row was
    answered, and ``[-1]`` raised IndexError for the body's ValueError.
    """

    @pytest.mark.parametrize("rows,want", [
        (np.array([True, False, True]), ("refused", "TypeError")),
        ([0, 0], ("refused", "ValueError")),
        ([2, 0], ("refused", "ValueError")),
        ([-1], ("refused", "ValueError")),
        ([3], ("refused", "ValueError")),
        ([0, 2], ("rows", 2, 4_000_000)),
        (np.array([1], np.int32), ("rows", 1, 2_000_000)),
    ], ids=["mask", "repeat", "unsorted", "negative", "past",
            "rows", "int32"])
    def test_the_rows(self, route, tmp_path, rows, want):
        assert _select_outcome(_three_boxes(tmp_path), rows) == want


def _routed_public():
    """The public commands the C++ route answers.

    Returns
    -------
    list of str
        Sorted names.
    """
    from davinci._cppops import ROUTED_COMMANDS

    return sorted(n for n in ROUTED_COMMANDS if not n.startswith("_")
                  and n not in ("row_vertices", "vertices_of"))


def _ported_public():
    """Public extension commands, checked individually beside the base set."""
    from davinci._port_routes import commands

    return sorted(name for name in commands() if not name.startswith("_")
                  and name not in ("row_vertices", "vertices_of"))


class TestTheRefusalsAreTheBodys:
    """A routed command answers a bad call as its 1.2.0 body did.

    The dispatcher once copied only its name from the method it replaced,
    so the 22 routed public commands dropped out of the refusal tests
    (``test_refusals``) -- 44 tests no run collected -- and on the C++
    route a keyword or a wrong arity met Python's TypeError instead of the
    body's answer.
    """

    def test_every_routed_command_is_held_to_its_body(self):
        import test_refusals as refusals

        # 21, + `sized` routed again on the route's own sizer, + the nine
        # distance commands (width, space, notch, isolated, separation, sep,
        # overlap, enclosing, enclosed), + the two edge clips (inside_part,
        # outside_part), + the area meets (not_outside, outside, and the same
        # two sets as overlapping, not_overlapping), + the cover counts
        # (covering, not_covering), + the edge
        # length filters (with_length, without_length), + the edge containments
        # (inside, not_inside), + the eight bbox extent filters
        # (with_/without_bbox_min, _max, _width, _height), + the square pair
        # (squares, non_squares), + the edge-pair conversion (polygons).
        # The 1.3.0 port areas route their own commands through
        # davinci._port_routes; those are held to their bodies by each area's
        # own tests, so the count here is the 54 of the base plus theirs.
        from davinci import _port_routes

        port = {n for n in _port_routes.commands() if not n.startswith("_")}
        # A port area may route a base command again (its own native form);
        # the base never shrinks, and every routed name is a wrapped command.
        assert len(set(_routed_public()) - port) + len(port) >= 54
        assert set(_routed_public()) <= set(refusals._wrapped_commands())

    @pytest.mark.parametrize("name", _ported_public())
    def test_each_port_command_is_held_to_its_body(self, name):
        import test_refusals as refusals

        assert name in _routed_public()
        assert name in refusals._wrapped_commands()

    @pytest.mark.parametrize("kind", ["polygon", "edge"])
    # `is_empty` and `area` ARE NOT ROUTED BUT A CppLayer OVERRIDES THEM, so
    # they are held to their bodies' refusals on this route too.
    @pytest.mark.parametrize("name", _routed_public() + ["is_empty", "area"])
    def test_on_the_cpp_route(self, layouts, name, kind):
        import test_refusals as refusals

        refusals.test_a_refusal_is_the_commands_own(layouts, name, kind)


def _plates(tmp_path):
    """2,116 plates, every third with a hole, read.

    Returns
    -------
    Layer
        The plates with their holes cut: past the geometry core's 2,048-item
        threshold for tiling -- just past it, as the threshold is the only
        reason for the count (it was 3,000, a third more work for nothing).
    """
    body = b"".join(
        _box(1, 1500 * i, 1500 * j, 1500 * i + 1000, 1500 * j + 1000)
        + (_box(2, 1500 * i + 300, 1500 * j + 300, 1500 * i + 700,
                1500 * j + 700) if (i + j) % 3 == 0 else b"")
        for i in range(46) for j in range(46))
    layout = _layout(tmp_path, "plates", body)
    return layout.read_layer(1, 0) - layout.read_layer(2, 0)


def _edge_chain(plates):
    """Every routed command that makes flat-engine edges, as row counts.

    Returns
    -------
    list of int
        One count per command.
    """
    edges = plates.to_edges()
    framed = plates.with_holes()
    return [edges.size, edges.with_angle(0, 45).size,
            framed.to_edges().size,
            plates.area_ratio(1, 2).without_holes().with_angle(80, 100).size,
            plates.ongrid(0.003).size, plates.interacting(edges).size,
            plates.select(np.arange(plates.size)).to_edges().size,
            (plates - plates.holes()).with_angle(260, 280).size,
            framed.holes().not_interacting(framed.to_edges()).size]


class TestNothingSpillsToDisk:
    """The C++ route keeps its intermediates in memory: nothing spills.

    Every flat-engine edge set was a file under ``DAVINCI_TMPDIR`` or the
    system temp directory, and a filter's unflagged answer was merged again
    in place by the tiled engine, whose healer writes temp files too. Here
    both directories are one the run cannot write to.
    """

    def test_a_routed_chain_writes_no_file(self, request, tmp_path, monkeypatch):
        from _frozen import Frozen

        plates = _plates(tmp_path / "cpp")
        sealed = tmp_path / "sealed"
        sealed.mkdir()
        monkeypatch.setenv("DAVINCI_TMPDIR", str(sealed))
        monkeypatch.setenv("TMPDIR", str(sealed))
        sealed.chmod(0o500)
        try:
            got = _edge_chain(plates)
        finally:
            sealed.chmod(0o700)
        # the frozen answer is the 1.2.0 chain on the same plates
        got, want = Frozen(__file__).expect(request, got)
        assert got == want
        assert not list(sealed.iterdir())


_HELD = """
import json, os, resource, sys
resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
import davinci
from davinci import _kernel, cpproute
layer =davinci.Layout(sys.argv[1]).read_layer(1, 0)
held, refused = [], set()
for i in range(100):
    try:
        held.append(layer.sized(0.01 * (i % 7 + 1)).to_edges().with_angle(0, True))
    except OSError as exc:
        refused.add(str(exc).split(" (")[0])
print(json.dumps({"held": len(held),
                  "sizes": sorted({int(h.size) for h in held}),
                  "fds": len(os.listdir("/proc/self/fd")),
                  "caches": _kernel.memory_caches_open(),
                  "soft": resource.getrlimit(resource.RLIMIT_NOFILE)[0],
                  "refused": sorted(refused)}))
"""


_PLATE = (0, 0, 1000, 1000)
_SQUARE = (300, 300, 700, 700)  # the plate's hole
_BAR = (200, 400, 800, 600)     # across the hole: its middle is the island
_DOT = (450, 450, 550, 550)     # a hole in the island
_SPECK = (480, 480, 520, 520)   # an island in the island's hole


class TestAnIslandTouchingItsHole:
    """An xor's island that touches its hole at the corners is kept, holes and all.

    A plate with a square hole, xor a bar across the hole: the bar's middle
    inside the square is material, touching the square's cross-shaped
    remainder at its four corners. Clipper2 files that island as a positive
    "hole", which the route read as a loop turned inside out and dropped:
    800,000 dbu^2, the same as ``not``.

    Kept, the island's OWN holes came next: Clipper2 nests them one level
    too deep, where the route read them as inside-out outers and dropped
    them, so a dot cut from the bar answered 880,000 dbu^2 -- material
    where KLayout has none -- and a speck in that dot was lost with it.

    Each case pins KLayout 0.30.9's area (dbu^2) and merged polygon count
    for the same boxes, flat and deep alike. The merged view's hole count
    is NOT pinned: the holes meet at their corners, and the route's stitched
    view counts fewer -- the kissing-corner merge, still open.
    """

    @pytest.mark.parametrize("boxes, expression, want", [
        pytest.param((_PLATE, _SQUARE, _BAR),
                     lambda p, s, b: (p - s).xor(b),
                     (880000, 1), id="island"),
        pytest.param((_PLATE, _SQUARE, _BAR, _DOT),
                     lambda p, s, b, d: (p - s).xor(b - d),
                     (870000, 1), id="island_with_a_hole"),
        pytest.param((_PLATE, _SQUARE, _BAR, _DOT, _SPECK),
                     lambda p, s, b, d, k: (p - s).xor((b - d) | k),
                     (871600, 2), id="island_in_the_islands_hole"),
    ])
    def test_the_xor_keeps_the_island(self, tmp_path, boxes, expression,
                                      want):
        """The route gives KLayout's area and merged count.

        Parameters
        ----------
        boxes : tuple of tuple of int
            One rectangle per layer, layers 1, 2, ... in order.
        expression : callable
            The command over the layers read back.
        want : tuple of int
            KLayout 0.30.9's area and merged polygon count.
        """
        body = b"".join(_box(n, *box)
                        for n, box in enumerate(boxes, start=1))
        layout = _layout(tmp_path / "cpp", "island", body)
        layers = [layout.read_layer(n, 0)
                  for n in range(1, len(boxes) + 1)]
        answer = expression(*layers)
        got = (int(answer.area().value), int(answer.merged().size))
        assert got == want


class TestAForgottenReadIsDead:
    """A forgotten layer's adopted read refuses.

    The route's adopted read COPIES the read's column views. Forgetting
    the layer (``Layout._forget``, which ``Layout.extent`` uses on a read it
    made only to bound the design) invalidated the read the layout handed
    out and released the memory under both -- while the adopted copy stayed
    valid and went on reading it: a sum over its x changed from
    1,599,996,000,000 to 1,599,996,191,546 once the pages were reused.
    """

    def test_the_adopted_read_refuses_after_forget(self, tmp_path):
        layout = _layout(tmp_path, "forget",
                         _box(1, 0, 0, 10, 10) + _box(1, 20, 0, 30, 10))
        layer = layout.read_layer(1, 0)
        assert int(layer.size) == 2
        layout.core._forget(1, 0, "polygon")
        assert layer.valid is False
        with pytest.raises(RuntimeError, match="has been forgotten"):
            layer.vertices_of(0)


class TestTheEdgeCachesHaveABudget:
    """Edge caches take at most half the descriptor table, then refuse.

    Each live route edge set held two in-memory caches (edges, polygon
    ids), one descriptor each. At the soft RLIMIT_NOFILE the geometry core
    silently raised the limit for the whole process, and past the hard
    limit it threw: 400 edge layers held alive under a limit of 256 died
    after 123 with ``with_angle failed to open edge cache for reading``.

    The budget is half the SOFT limit, read at every cache opened, so the
    question needs only more edge layers than that half holds: 100 layers
    of two caches each under a limit of 128 (a budget of 64) ask it as 400
    under 256 did, on 30 plates rather than 300.
    """

    def test_a_hundred_edge_layers_under_a_limit_of_128(self, tmp_path):
        body = b"".join(_box(1, 1000 * i, 0, 1000 * i + 500, 1000)
                        for i in range(30))
        path = _layoutgen.write(str(tmp_path / "plates.gds"),
                                g.library(g.structure("TOP", body)))
        run = subprocess.run([sys.executable, "-c", _HELD, path],
                             cwd=tmp_path, capture_output=True, text=True,
                             check=False)
        assert run.returncode == 0, run.stderr[-800:]
        got = json.loads(run.stdout.splitlines()[-1])
        # EVERY ANSWER IS THE SAME: two horizontal edges a plate.
        assert got["held"] > 0 and got["sizes"] == [60]
        assert got["fds"] < 128 and got["caches"] <= 64
        assert got["soft"] == 128        # the limit is the process's own
        # PAST THE BUDGET A CALL IS REFUSED BY NAME, and the process lives on
        assert got["held"] < 100
        assert got["refused"] == ["no room for another in-memory cache"]


def _nets_of_derived(tmp_path):
    """Three metal boxes, two of them joined by a via box, all DERIVED.

    Returns
    -------
    Layer
        ``connectivity.nets(metal)``: three rows, the first two on one
        net. The connected layers are boolean answers -- hollow C++
        layers on that route, as in the deck's slit and nBuLay checks.
    """
    layout = _layout(tmp_path, "nets", (
        _box(1, 0, 0, 1000, 1000) + _box(1, 3000, 0, 4000, 1000)
        + _box(1, 6000, 0, 7000, 1000) + _box(2, 500, 200, 3500, 800)))
    drawn_metal, drawn_via = layout.read_layer(1, 0), layout.read_layer(2, 0)
    metal, via = drawn_metal & drawn_metal, drawn_via & drawn_via
    connectivity = layout.connectivity()
    connectivity.connect(metal, via)
    return connectivity.nets(metal)


class TestNetsSurviveTheRoute:
    """A net column set on a C++ answer is kept, read and selected.

    Found by the IHP unit-cell regression with the route on (40 testcases
    raised): ``nets()`` sets the net ids on its ``select`` answer, which
    on the C++ route is a hollow layer. Its materialisation copied the
    fresh owner's empty net column over them (nBuLay ``space(...,
    props_eq)``: "carries no net column"), and the route's ``select``
    answered without the column (``antenna_check``: no net to pick the
    values by).
    """

    def test_the_net_ids_are_read(self, route, tmp_path):
        ids = _host(_nets_of_derived(tmp_path).net_ids).tolist()
        assert sorted(ids.count(n) for n in set(ids)) == [1, 2]

    def test_a_select_keeps_them(self, route, tmp_path):
        nets = _nets_of_derived(tmp_path)
        picked = nets.select(np.array([0, 1, 2]))
        assert picked.net_ids is not None
        assert _host(picked.net_ids).tolist() == _host(nets.net_ids).tolist()

    def test_a_same_net_space_check(self, route, tmp_path):
        nets = _nets_of_derived(tmp_path)
        assert nets.space(2.5, prop_constraint=davinci.props_eq).size == 1


# THE OPERANDS OF rings_doublebus PH.SZ3, ``A.sized(0.15).sized(-0.15) - A``,
# cut down to the two polygons that still made the bridge refuse: the closing
# (the 1.2.0 sizing's answer) and the layer, both sloped.
_F7_CLOSED = [(67080, 196737), (67080, 197544), (67139, 197626),
              (67254, 197788), (67254, 196947), (67179, 196852),
              (67086, 196737)]
_F7_LAYER = [(67080, 196737), (67080, 197545), (67166, 197663),
             (67253, 197788), (67254, 197788), (67254, 196947),
             (67167, 196837), (67085, 196737)]


def _f7(tmp_path):
    """The closing on 2/0 and the layer on 1/0.

    Returns
    -------
    tuple
        ``(layout, closing, layer)``.
    """
    layout = _layout(tmp_path, "f7", g.boundary(2, 0, _F7_CLOSED)
                     + g.boundary(1, 0, _F7_LAYER))
    return layout, layout.read_layer(2, 0), layout.read_layer(1, 0)


def _within_a_dbu_of_klayout(path, layer):
    """Whether ``layer`` covers KLayout 0.30.9's ``closing - layer``.

    Returns
    -------
    bool
        True when the two differ by nothing wider than 2 dbu: their xor,
        opened by 1 dbu, is empty -- the photonics gate's tolerance.
    """
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.read(str(path))
    top = ly.top_cell()
    want = kdb.Region(top.begin_shapes_rec(ly.layer(2, 0))) \
        - kdb.Region(top.begin_shapes_rec(ly.layer(1, 0)))
    got = kdb.Region()
    x, y, sizes = _host(layer.x), _host(layer.y), _host(layer.sizes)
    for end, size in zip(np.cumsum(sizes), sizes):  # loop-ok: a few rings
        got.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in
                                zip(x[end - size:end], y[end - size:end])],
                               True))
    return (got ^ want).sized(-1).is_empty()


class _Refusing:
    """A region whose export refuses, as the bridge's did on rings_doublebus."""

    def __init__(self, region):
        self._region = region

    def exportable(self):
        """Whether the rings can be stitched: never.

        Returns
        -------
        bool
            False.
        """
        return False

    def rings(self):
        """The refusal.

        Raises
        ------
        RuntimeError
            Always, in the bridge's words.
        """
        raise RuntimeError("bridge: a hole has no contour edge to its left "
                           "-- the hole is not inside its hull")

    def __getattr__(self, name):
        return getattr(self._region, name)


class TestAnAnswerTheBridgeCouldNotStitch:
    """A boolean answer is exported, and a refusal stays its rule's.

    On rings_doublebus the C++ route answered PH.SZ3 with a hole outside its
    hull: Clipper2 cut a sliver's crossings to the grid and returned a loop
    of three vertices INSIDE OUT (area -0.5) beside a piece that touched
    itself; the topology rebuilt for that piece read the loop as a hole and
    gave it to a piece it only touched, and the export refused it --
    ``bridge: a hole has no contour edge to its left`` -- inside ``output``,
    from an attribute read. The deck caught the statement, and the failed
    output made ``report.save()`` raise it again: no report at all.
    KLayout 0.30.9 answers one sliver of 44 dbu^2; every difference from it
    is a sliver under a dbu wide.
    """

    def test_the_boolean_answers(self, route, tmp_path):
        _, closing, layer = _f7(tmp_path)
        cut = closing - layer
        assert cut.size >= 1
        assert _windings(cut) == {-1}
        assert _within_a_dbu_of_klayout(tmp_path / "f7.gds", cut)

    def test_the_rule_is_written_and_the_report_saved(self, route, tmp_path):
        import importlib

        report_module = importlib.import_module("davinci.report")
        layout, closing, layer = _f7(tmp_path)
        before = report_module.current()
        try:
            declared = report_module.report(str(tmp_path / "f7.lyrdb"),
                                            layout)
            (closing - layer).output("PH_SZ3", "gaps closed, minus the layer")
            closing.output("CLOSED", "the closing")
            declared.save()
            assert declared.layer_count == 2
        finally:
            report_module._current_report = before  # noqa: SLF001

    def test_a_refused_export_is_an_explicit_native_refusal(self, monkeypatch, tmp_path):
        """An injected export failure cannot send a native boolean to a body."""
        from davinci import _cppcmds, cpproute, _port_p2_cmds

        boolean_of = _cppcmds._boolean_of
        contour_boolean = _port_p2_cmds._contour_boolean

        def refusing(mine, theirs, op):
            pieces, merged = boolean_of(mine, theirs, op)
            return _Refusing(pieces), merged

        def refusing_contours(rows, mine, theirs, op):
            pieces, merged = contour_boolean(rows, mine, theirs, op)
            return _Refusing(pieces), merged

        def no_body(*args, **kwargs):
            raise AssertionError("a native export refusal entered a preserved body")

        _, closing, layer = _f7(tmp_path)
        monkeypatch.setattr(_cppcmds, "_boolean_of", refusing)
        monkeypatch.setattr(_port_p2_cmds, "_contour_boolean", refusing_contours)
        monkeypatch.setattr(_cppcmds.CppCommandsMixin, "_cpp_interface", no_body)
        fell = cpproute.route_counts()["fallback"].get("__sub__", 0)
        with pytest.raises(NotImplementedError, match="cannot be stitched"):
            closing - layer
        assert cpproute.route_counts()["fallback"].get("__sub__", 0) == fell


# THE PHOTONICS CUT: a piece of a circle and two sloped path pieces of
# edukit_rp_oas 6/0, all three overlapping, where truncated crossings failed
# the 1-dbu tolerance.
_PHOTONICS_SHAPES = (
    [(680487, -95000), (680487, -85637), (700000, -78515), (700000, -95000)],
    [(670487, -95000), (670487, -94004), (670871, -92072), (671625, -90252),
     (672719, -88614), (674112, -87221), (675750, -86127), (677570, -85373),
     (679502, -84989), (681472, -84989), (683404, -85373), (685224, -86127),
     (686862, -87221), (688255, -88614), (689349, -90252), (690103, -92072),
     (690487, -94004), (690487, -95000)],
    [(670000, -95000), (670000, -84989), (680487, -84989), (680487, -95000)])

# KLayout 0.30.9's union of the three (deep): one polygon. Its one computed
# vertex is the crossing of (681472,-84989)-(683404,-85373) with
# (680487,-85637)-(700000,-78515), exactly (681983.73, -85090.71), at its
# nearest grid point; the C++ route once truncated it to (681983,-85090).
_F9_UNION = ((670000, -95000), (670000, -84989), (681472, -84989),
             (681984, -85091), (700000, -78515), (700000, -95000))

_F9_STRIP = [(-100, 10), (-100, 50), (100, 50), (100, 10)]
_F9_POST = [(10, -100), (50, -100), (50, 100), (10, 100)]

# CROSSINGS EXACTLY HALF WAY BETWEEN GRID POINTS, and where KLayout 0.30.9
# (deep) puts them: on the LOWER coordinate, in x and in y, on both signs,
# in its merge and in all four booleans alike. Per case: the two operands
# and every vertex of the answer that is neither operand's -- its crossings.
_F9_TIES = {
    "diagonals": ([(0, 0), (21, 21), (21, 0)], [(0, 0), (0, 21), (21, 0)],
                  {(10, 10)}),
    "diagonals_negative": ([(-100, -100), (-79, -79), (-79, -100)],
                           [(-100, -100), (-100, -79), (-79, -100)],
                           {(-90, -90)}),
    "diagonals_mixed": ([(-100, 100), (-79, 121), (-79, 100)],
                        [(-100, 100), (-100, 121), (-79, 100)],
                        {(-90, 110)}),
    "x_only": ([(0, 0), (3, 4), (3, 0)], [(0, 4), (3, 0), (0, 0)], {(1, 2)}),
    "x_only_negative": ([(-10, -10), (-7, -6), (-7, -10)],
                        [(-10, -6), (-7, -10), (-10, -10)], {(-9, -8)}),
    "horizontal_10.5": ([(0, 0), (21, 20), (21, 0)], _F9_STRIP,
                        {(10, 10), (21, 10)}),
    "horizontal_11.5": ([(0, 0), (23, 20), (23, 0)], _F9_STRIP,
                        {(11, 10), (23, 10)}),
    "horizontal_-10.5": ([(0, 0), (-21, 0), (-21, 20)], _F9_STRIP,
                         {(-21, 10), (-11, 10)}),
    "horizontal_-11.5": ([(0, 0), (-23, 0), (-23, 20)], _F9_STRIP,
                         {(-23, 10), (-12, 10)}),
    "vertical_10.5": ([(0, 0), (20, 21), (0, 21)], _F9_POST,
                      {(10, 10), (10, 21)}),
    "vertical_-11.5": ([(0, 0), (0, -23), (20, -23)], _F9_POST,
                       {(10, -23), (10, -12)}),
}


def _rings(layer):
    """Every materialised ring, each read from its smallest vertex.

    Returns
    -------
    list of tuple
        The rings, sorted; each a tuple of ``(x, y)``.
    """
    x, y, sizes = _host(layer.x), _host(layer.y), _host(layer.sizes)
    out = []
    for end, size in zip(np.cumsum(sizes), sizes):  # loop-ok: a few rings
        ring = list(zip(x[end - size:end].tolist(), y[end - size:end].tolist()))
        first = ring.index(min(ring))
        out.append(tuple(ring[first:] + ring[:first]))
    return sorted(out)


def _two_operands(tmp_path, name, mine, theirs):
    """``mine`` on 1/0, ``theirs`` on 2/0, and both on 3/0.

    Returns
    -------
    tuple of Layer
        ``(mine, theirs, both)``.
    """
    layout = _layout(tmp_path, name, (
        b"".join(g.boundary(1, 0, p) for p in mine)
        + b"".join(g.boundary(2, 0, p) for p in theirs)
        + b"".join(g.boundary(3, 0, p) for p in mine + theirs)))
    return (layout.read_layer(1, 0), layout.read_layer(2, 0),
            layout.read_layer(3, 0))


# The five answers that compute crossings: KLayout's spelling -> the call.
# The route's MERGE is the one every routed command reads its operands
# through (``Region.from_rings(merge=True)``); ``both & both`` answers it
# as it is, as KLayout's ``both & both`` answers its merge.
_F9_OPS = {
    "or": lambda a, b, both: a | b,
    "and": lambda a, b, both: a & b,
    "not": lambda a, b, both: a - b,
    "xor": lambda a, b, both: a.xor(b),
    "merge": lambda a, b, both: both & both,
}

# The route's counter each of them is answered under.
_F9_ROUTED_AS = {"or": "__or__", "and": "__and__", "not": "__sub__",
                 "xor": "xor", "merge": "__and__"}


def _nearest_crossings(polygons):
    """Every point where two edges of ``polygons`` cross, at its nearest grid point.

    Parameters
    ----------
    polygons : list of list of tuple
        The operands' rings.

    Returns
    -------
    set of tuple
        Each crossing, exact (as a fraction) and then rounded once: to the
        nearest integer, a tie to the lower one -- KLayout's answer.

    Notes
    -----
    All pairs, O(E^2): the operands here are a few triangles.
    """
    import fractions

    half = fractions.Fraction(1, 2)
    edges = [(p[k], p[(k + 1) % len(p)])
             for p in polygons for k in range(len(p))]  # loop-ok: a few
    out = set()
    for i, ((ax, ay), (bx, by)) in enumerate(edges):  # loop-ok: a few edges
        for (cx, cy), (dx, dy) in edges[i + 1:]:  # loop-ok: a few edges
            ex, ey, fx, fy = bx - ax, by - ay, dx - cx, dy - cy
            det = ex * fy - ey * fx
            if det == 0:
                continue
            wx, wy = cx - ax, cy - ay
            t = fractions.Fraction(wx * fy - wy * fx, det)
            s = fractions.Fraction(wx * ey - wy * ex, det)
            if 0 <= t <= 1 and 0 <= s <= 1:
                out.add((math.ceil(ax + t * ex - half),
                         math.ceil(ay + t * ey - half)))
    return out


def _random_overlapping_triangles(rng):
    """Two random triangles in [-1000, 1000]^2 whose edges cross.

    Returns
    -------
    tuple of list
        The two rings, each of area over 1000 dbu^2.
    """
    def triangle():
        while True:  # loop-ok: a rejection draw, a few tries
            p = [tuple(int(v) for v in rng.integers(-1000, 1001, 2))
                 for _ in range(3)]
            twice_area = ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                          - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]))
            if abs(twice_area) > 2000:
                return p

    while True:  # loop-ok: a rejection draw, a few tries
        mine, theirs = triangle(), triangle()
        if _nearest_crossings([mine, theirs]) - set(mine) - set(theirs):
            return mine, theirs


def _by_the_route(route, op, before):
    """Whether the route answered ``op`` itself since ``before``.

    Returns
    -------
    bool
        True when the call was counted as the C++ route's and none fell
        back.
    """
    from davinci import cpproute

    name = _F9_ROUTED_AS[op]
    now = cpproute.route_counts()
    return (now["cpp"].get(name, 0) > before["cpp"].get(name, 0)
            and now["fallback"].get(name, 0) == before["fallback"].get(name, 0))


class TestASlopedCrossingIsRoundedToNearest:
    """A sloped crossing lands on its nearest grid point, ties down.

    The C++ route's booleans and merge (the vendored Clipper2) TRUNCATED a
    computed crossing toward zero, up to sqrt(2) dbu off the true boundary:
    on edukit_rp_oas four photonics gate rules failed at the 1-dbu
    tolerance where KLayout 0.30.9 passed, and on a
    sliver it turned a loop inside out (which is what made the export
    refuse rings_doublebus). KLayout rounds every
    crossing to the NEAREST grid point and an exact tie to the LOWER
    coordinate, the same in its merge and all four booleans (twin cases).
    Patch 0003 computes the crossing in exact integers and rounds it so.
    """

    @pytest.mark.parametrize("op", ["or", "merge"])
    def test_the_photonics_cut(self, route, tmp_path, op):
        from davinci import cpproute

        mine, theirs, both = _two_operands(
            tmp_path, "f9", [_PHOTONICS_SHAPES[1]],
            [_PHOTONICS_SHAPES[0], _PHOTONICS_SHAPES[2]])
        before = cpproute.route_counts()
        answer = _F9_OPS[op](mine, theirs, both)
        assert _rings(answer) == [_F9_UNION]
        assert _by_the_route(route, op, before)

    @pytest.mark.parametrize("op", sorted(_F9_OPS))
    @pytest.mark.parametrize("case", sorted(_F9_TIES))
    def test_a_tie_goes_down(self, tmp_path, case, op):
        from davinci import cpproute

        mine, theirs, want = _F9_TIES[case]
        a, b, both = _two_operands(tmp_path, "tie", [mine], [theirs])
        before = cpproute.route_counts()
        answer = _F9_OPS[op](a, b, both)
        crossings = {v for ring in _rings(answer) for v in ring} \
            - set(mine) - set(theirs)
        assert crossings == want
        assert _by_the_route("cpp", op, before)

    # FOUR DRAWS: the photonics cut and the ties above are the named cases,
    # the draws are breadth; later draws run in the performance tree
    # (testing/performance/breadth/).
    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("route", ["cpp"])
    def test_random_crossings_are_the_frozen_answer(self, request, tmp_path, route, seed):
        """Random sloped crossings: the frozen answer, exactly.

        Two random triangles per seed, one per operand, so every computed
        vertex is a crossing of two DRAWN edges: each must be that crossing
        at its nearest grid point (the exact oracle), and every answer the
        frozen one, ring for ring. (With several overlapping shapes per
        operand the route merges each operand first, which rounds its own
        crossings before the boolean meets them, so a later crossing can
        land a unit from KLayout's one-pass answer.)
        """
        rng = np.random.default_rng(20261020 + seed)
        mine, theirs = _random_overlapping_triangles(rng)
        a, b, both = _two_operands(tmp_path, f"random{seed}", [mine], [theirs])
        from _frozen import Frozen

        allowed = _nearest_crossings([mine, theirs])
        answers = {op: _rings(call(a, b, both)) for op, call in _F9_OPS.items()}
        frozen = Frozen(__file__)
        for op in _F9_OPS:  # loop-ok: five operations
            # the frozen answer, ring for ring
            got, want = frozen.expect(request, answers[op], op, route=route)
            assert got == want, op
            crossings = {v for ring in answers[op] for v in ring} \
                - set(mine) - set(theirs)
            assert crossings <= allowed, (op, crossings - allowed)


class TestASelectionNamesTheRowsItRead:
    """A selection of an unmerged reference names rows of its merged view.

    ``a.join(c).select([0, 1])`` names two overlapping rows of the join; a
    command reads them merged, as ONE polygon. The C++ route answers its
    selections as references, and composed the merged view's row 0 with
    the reference's own index -- naming the join's row 0, one of the two
    boxes: area 10,000 where the covered area is 15,000.
    """

    def test_interacting_over_a_select_of_a_join(self, route, tmp_path):
        layout = _layout(tmp_path / route, "joinsel", (
            _box(1, 0, 0, 100, 100) + _box(1, 50, 0, 150, 100)
            + _box(2, 300, 0, 400, 100) + _box(3, 140, 40, 200, 60)))
        a, c, d = (layout.read_layer(n, 0) for n in (1, 2, 3))
        got = a.join(c).select([0, 1]).interacting(d)
        assert _count_area(got) == (1, 15000)


def _kiss_numbers(tmp_path, route, boxes, expression):
    """One case on one route: KLayout's five numbers for its answer.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The run's temporary directory.
    route : str
        ``"cpp"``; the layout is written under its directory.
    boxes : dict
        Layer number -> rectangles ``(x0, y0, x1, y1)`` on it, dbu.
    expression : callable
        The command, over the layers read back in layer order.

    Returns
    -------
    tuple of int
        Area (dbu^2), rows, merged rows, merged holes, merged rows with a
        hole -- the order ``kiss_klayout.rb`` prints them in.
    """
    body = b"".join(_box(n, *box) for n, rects in boxes.items()
                    for box in rects)  # loop-ok: a few boxes
    layout = _layout(tmp_path / route, "kiss", body)
    answer = expression(*[layout.read_layer(n, 0) for n in boxes])
    merged = answer.merged()
    return (int(answer.area().value), int(answer.size), int(merged.size),
            int(merged.holes().size), int(merged.with_holes(1, None).size))


_BARS = [(0, 0, 1000, 100), (1000, 100, 1100, 1000), (100, 1000, 1100, 1100),
         (0, 100, 100, 1000)]  # a loop touching itself only at two corners


class TestAKissingLoopKeepsItsHole:
    """Material touching at a point is joined, and what it encloses is a hole.

    Four bars that touch only at their corners frame a square. KLayout
    0.30.9 merges them into ONE polygon with ONE hole; the C++ route's
    stitch joined them into one ring that ran round the hole as part of its
    own outline, so ``holes()`` and ``with_holes()`` found nothing.
    The numbers are KLayout's, from the KLayout 0.30.9 binary on the same
    boxes, flat and deep alike: area,
    rows, merged rows, merged holes, merged rows with a hole. A boolean's
    ROWS (``plate & bars``: KLayout 4) are not pinned -- only its merged
    view, which is what every merged-semantics command reads.
    """

    @pytest.mark.parametrize("boxes, expression, want", [
        pytest.param({1: _BARS}, lambda bars: bars.merged(),
                     (380000, 1, 1, 1, 1), id="bars_merged"),
        pytest.param({1: [(0, 0, 800, 200), (800, 200, 1000, 800),
                          (200, 800, 1000, 1000), (0, 200, 200, 1000)]},
                     lambda frame: frame.merged(),
                     (600000, 1, 1, 1, 1), id="notched_frame"),
        pytest.param({1: [(0, 0, 1000, 1000), (1000, 1000, 2000, 2000)]},
                     lambda kiss: kiss.merged(),
                     (2000000, 1, 1, 0, 0), id="two_kissing"),
        pytest.param({1: _BARS + [(400, 400, 700, 700)]},
                     lambda bars: bars.merged(),
                     (470000, 2, 2, 1, 1), id="bars_and_an_island"),
    ])
    def test_the_merge(self, route, tmp_path, boxes, expression, want):
        """The route gives KLayout's numbers for the merge."""
        assert _kiss_numbers(tmp_path, route, boxes, expression) == want

    def test_the_plate_and_the_bars(self, route, tmp_path):
        """The same loop cut out of a plate: one polygon, one hole, merged."""
        got = _kiss_numbers(tmp_path, route,
                            {1: [(0, 0, 1100, 1100)], 2: _BARS},
                            lambda plate, bars: plate & bars)
        assert (got[0],) + got[2:] == (380000, 1, 1, 1)


class TestAnXorKeepsItsHalvesApart:
    """An xor's rows are ``a - b`` and ``b - a``, never fused across the two.

    Two boxes sharing a full edge are two rows to KLayout 0.30.9's xor; one
    Clipper2 xor fused them into the rectangle they cover, so the C++ route
    answered one (the row count is part of the answer here).
    The rows are now the two halves; the merged view is the one xor, so the
    covered area never changes. The numbers are KLayout's in DEEP mode, the
    mode the decks run in: its flat mode fuses more
    (a pinched xor and a plug in its hole are one row there, two deep).
    """

    @pytest.mark.parametrize("boxes, want", [
        pytest.param({1: [(0, 0, 1000, 1000)], 2: [(1000, 0, 2000, 1000)]},
                     (2000000, 2, 1, 0, 0), id="abutting"),
        pytest.param({1: [(0, 0, 1000, 1000)], 2: [(1001, 0, 2001, 1000)]},
                     (2000000, 2, 2, 0, 0), id="one_dbu_apart"),
        pytest.param({1: [(0, 0, 1000, 1000)], 2: [(999, 0, 1999, 1000)]},
                     (1998000, 2, 2, 0, 0), id="one_dbu_overlap"),
        pytest.param({1: [(0, 0, 1000, 1000)], 2: [(500, 500, 1500, 1500)]},
                     (1500000, 2, 1, 1, 1), id="pinched"),
        pytest.param({1: [(0, 0, 1000, 1000), (2000, 0, 3000, 1000)],
                      2: [(1000, 0, 2000, 1000)]},
                     (3000000, 3, 1, 0, 0), id="three_in_a_row"),
    ])
    def test_the_xor(self, route, tmp_path, boxes, want):
        """The route gives KLayout's deep numbers for ``a.xor(b)``."""
        assert _kiss_numbers(tmp_path, route, boxes,
                             lambda a, b: a.xor(b)) == want

    def test_a_hole_and_its_plug(self, route, tmp_path):
        """The plate's hole xor the plug that fills it: two rows, one plate."""
        got = _kiss_numbers(tmp_path, route,
                            {1: [(0, 0, 1000, 1000)], 2: [(300, 300, 700, 700)],
                             3: [(300, 300, 700, 700)]},
                            lambda plate, hole, plug: (plate - hole).xor(plug))
        assert got == (1000000, 2, 1, 0, 0)


# A 45-degree rectangle drawn with a 1-dbu jog at each corner, as GF180's
# poly2 resistors are: the ring crosses itself just past two of the jogs,
# at (1131.5, 1697.5) and (1697.5, 1131.5), and the lobes beyond the
# crossings wind the other way.
_JOGGED = [(0, 567), (0, 566), (1132, 1698), (1131, 1698), (1698, 1131),
           (1698, 1132), (566, 0), (567, 0)]

# KLayout 0.30.9's `jogged & box` in deep mode, the box around the whole
# ring: the body and the two lobes, each a polygon of its own, and the
# deck's `width(0.8, euclidean)` on it.
_JOGGED_AND = [((0, 566), (1131, 1697), (1697, 1131), (566, 0)),
               ((1131, 1697), (1131, 1698), (1132, 1698)),
               ((1697, 1131), (1698, 1132), (1698, 1131))]
_JOGGED_WIDTH_PAIRS = 8

# The same ring in a child cell placed mirrored about the y axis (the
# GF180 lres testcase places every resistor so): KLayout computes in the
# child's frame, where the crossings' exact ties round the other way, and
# its lobes land at the other two jogs.
_JOGGED_AND_M90 = [((0, 566), (0, 567), (1, 566)),
                   ((1, 566), (1132, 1697), (1698, 1131), (567, 0)),
                   ((1131, 1698), (1132, 1698), (1132, 1697))]


def _jogged_layout(tmp_path, mirrored):
    """The jogged ring on 1/0 and a box around it on 2/0, opened.

    Parameters
    ----------
    mirrored : bool
        Put the ring in a child cell placed mirrored about the y axis
        (GDS: reflected, then rotated 180 degrees), its flat geometry the
        same ring.

    Returns
    -------
    tuple of Layer
        ``(ring, box)``.
    """
    box = _box(2, -1000, -1000, 3000, 3000)
    if mirrored:
        child = g.structure("CHILD", g.boundary(1, 0, [(-x, y) for x, y in _JOGGED]))
        top = g.structure("TOP", g.sref("CHILD", 0, 0, reflect=True, angle=180.0) + box)
        cells = child + top
    else:
        cells = g.structure("TOP", g.boundary(1, 0, _JOGGED) + box)
    name = "jogged_m90" if mirrored else "jogged"
    layout = davinci.Layout(_layoutgen.write(str(tmp_path / f"{name}.gds"), g.library(cells)))
    return layout.read_layer(1, 0), layout.read_layer(2, 0)


def _on(route, call):
    """``call()``; ``route`` names the C++ route, the only one.

    Returns
    -------
    object
        What ``call`` returns.
    """
    return call()


class TestASelfCrossingRingKeepsItsLobes:
    """A self-crossing ring's lobes survive a boolean as polygons of their own.

    Each lobe is a right triangle with 1-dbu legs once its crossing is
    rounded to the grid. The vendored Clipper2 dropped every three-point
    answer with two points a unit apart as rounding debris, so the C++
    route's ``jogged & box`` was the body alone; KLayout 0.30.9 keeps the
    lobes, and its euclidean ``width`` flags them. On the GF180 deck's
    poly2 resistors that lost 9 golden markers each of LRES.1 and PRES.1
    (``(poly2 & nplus) ... .width(0.8, euclidean)``). Patch 0004 drops a
    triangle only when its points are collinear.
    """

    @pytest.mark.parametrize("which", ["cpp"])
    def test_the_lobes_are_polygons(self, tmp_path, which):
        ring, box = _jogged_layout(tmp_path, mirrored=False)
        assert _rings(_on(which, lambda: ring & box)) == _JOGGED_AND

    @pytest.mark.parametrize("which", ["cpp"])
    def test_the_width_flags_the_lobes(self, tmp_path, which):
        ring, box = _jogged_layout(tmp_path, mirrored=False)
        pairs = _on(which, lambda: (ring & box).width(0.8, metric=davinci.euclidean))
        assert pairs.size == _JOGGED_WIDTH_PAIRS

    def test_a_mirrored_placement_flags_as_many(self, tmp_path):
        """The mirrored placement: the C++ route's width count is KLayout's."""
        ring, box = _jogged_layout(tmp_path, mirrored=True)
        pairs = _on("cpp", lambda: (ring & box).width(0.8, metric=davinci.euclidean))
        assert pairs.size == _JOGGED_WIDTH_PAIRS

    def test_a_mirrored_placement_rounds_in_its_own_frame(self, tmp_path):
        """KLayout's lobes at the other two jogs: the ring merged in its cell."""
        ring, box = _jogged_layout(tmp_path, mirrored=True)
        assert _rings(_on("cpp", lambda: ring & box)) == _JOGGED_AND_M90


# A ring crossing itself 0.009 dbu off a grid point, from a photonics
# waveguide end (Layout_UBC_ELEC413_TLDS_resonators.oas, moved to the
# origin): edge (-218,2)-(1,0) meets edge (0,1)-(0,-384) at (0, 0.0091), and
# the lobe (0,0) (1,0) (0,1) beyond it winds against the body. KLayout's
# snapping routes the lobe's short side (1,0)-(0,1) through the crossing's
# grid point (0,0) -- it passes through that point's pixel, by its (+1/2,
# +1/2) corner -- so the lobe cancels: no lobe in any answer.
_SNAPPED_LOBE = [(-300, 5), (-218, 2), (1, 0), (0, 1), (0, -384), (-300, -384)]

# The same ring turned 180 degrees: the short side now passes the pixel's
# (-1/2, -1/2) corner, which the half-open pixel leaves out, and KLayout
# KEEPS the lobe.
_KEPT_LOBE = [(-x, -y) for x, y in _SNAPPED_LOBE]

# Each lobe twin's operations: the ring on 1/0, a box around it (BIG, 2/0),
# a box far away (FAR, 3/0); KLayout's spelling -> ours.
_LOBE_OPS = {
    "and": (lambda a, big, far: a & big, lambda a, big, far: a & big),
    "not": (lambda a, big, far: a - far, lambda a, big, far: a - far),
    "merged": (lambda a, big, far: a.merged(), lambda a, big, far: a.merged()),
    "sized": (lambda a, big, far: a.sized(50), lambda a, big, far: a.sized(0.05)),
}


def _lobe_twin(tmp_path, name, ring):
    """``ring`` on 1/0, BIG on 2/0 and FAR on 3/0, written and opened.

    Returns
    -------
    tuple
        ``(path, ring, big, far)``: the GDS path and the three layers.
    """
    path = _layoutgen.write(str(tmp_path / f"{name}.gds"), g.library(g.structure(
        "TOP", g.boundary(1, 0, ring) + _box(2, -1000, -1000, 3000, 3000)
        + _box(3, 5000, 5000, 5010, 5010))))
    layout = davinci.Layout(path)
    return path, layout.read_layer(1, 0), layout.read_layer(2, 0), layout.read_layer(3, 0)


def _apart_from_klayout(path, layer, kl_call, layers=(1, 2, 3)):
    """How far ``layer`` is from KLayout 0.30.9's answer to the same call.

    Parameters
    ----------
    path : str
        The GDS both read.
    layer : Layer
        Our answer.
    kl_call : callable
        KLayout's call on the deep regions of ``layers`` (each on ``n``/0).

    Returns
    -------
    tuple of int
        ``(twice_area, pieces)``: the twice-area of the xor of the two
        answers, both read merged, and how many of its pieces survive a
        1-dbu opening (the gate's tolerance; 0 within it).
    """
    got, want = _with_klayouts_answer(path, layer, kl_call, layers)
    apart = got ^ want
    return sum(p.area2() for p in apart.each()), apart.sized(-1).count()


def _unmatched_against_klayout(path, layer, kl_call, layers=(1, 2, 3)):
    """The markers of each answer that touch nothing of the other's.

    The gate's first step: a polygon of ours interacting with no polygon of
    KLayout 0.30.9's answer is a false marker, one of KLayout's interacting
    with none of ours a missed one -- whatever their size.

    Parameters
    ----------
    path, layer, kl_call, layers
        As :func:`_apart_from_klayout`.

    Returns
    -------
    tuple of int
        ``(ours_alone, klayouts_alone)``, polygon by polygon (unmerged).
    """
    got, want = _with_klayouts_answer(path, layer, kl_call, layers)
    got.merged_semantics = want.merged_semantics = False
    return got.not_interacting(want).count(), want.not_interacting(got).count()


def _with_klayouts_answer(path, layer, kl_call, layers):
    """``layer`` and KLayout 0.30.9's answer to the same call, as regions.

    Returns
    -------
    tuple of klayout.db.Region
        ``(ours, klayouts)``, both flat, one polygon per answer row.
    """
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.read(str(path))
    top = ly.top_cell()
    store = kdb.DeepShapeStore()
    regions = [kdb.Region(top.begin_shapes_rec(ly.layer(n, 0)), store) for n in layers]
    deep = kl_call(*regions)
    deep.flatten()
    want = kdb.Region()
    for polygon in deep.each():  # loop-ok: a few polygons
        want.insert(polygon)
    got = kdb.Region()
    if layer.lay_type != "polygon":
        layer = layer.merged()
    x, y, sizes = _host(layer.x), _host(layer.y), _host(layer.sizes)
    for end, size in zip(np.cumsum(sizes), sizes):  # loop-ok: a few rings
        ring = kdb.Polygon()
        ring.assign_hull([kdb.Point(int(a), int(b)) for a, b in
                          zip(x[end - size:end], y[end - size:end])], False)
        got.insert(ring)
    return got, want


class TestASnappedCrossingDecidesTheLobe:
    """A lobe survives or vanishes as KLayout's snapping of its crossing says.

    KLayout 0.30.9 rounds a crossing to its nearest grid point V (a tie
    down) and routes EVERY edge passing through V's pixel -- the half-open
    square (V - 1/2, V + 1/2] -- through V, and an input vertex in the pixel
    of an edge already bent that way into that edge. A lobe left by a
    self-crossing vanishes when one of its corners is so routed onto the
    side opposite it; otherwise it stays, as a polygon of its own. Patch
    0004 kept every lobe with area; on the waveguide end below that was a
    0.5 dbu^2 triangle KLayout does not have, and ``sized(+50 dbu)`` grew it
    into 2,009 dbu^2 beyond the gate's 1 dbu. Patch 0005 decides each
    three-point answer by the snapping (measured against KLayout on 3,048
    twin lobes: every fraction class, eight orientations, both directions).
    """

    @pytest.mark.parametrize("op", sorted(_LOBE_OPS))
    @pytest.mark.parametrize("name,ring", [("snapped", _SNAPPED_LOBE),
                                           ("kept", _KEPT_LOBE),
                                           ("jogged", _JOGGED)])
    def test_the_answer_is_klayouts(self, request, route, tmp_path, name, ring, op):
        kl_call, our_call = _LOBE_OPS[op]
        path, a, big, far = _lobe_twin(tmp_path, name, ring)
        area2, pieces = _apart_from_klayout(path, our_call(a, big, far), kl_call)
        assert pieces == 0
        if op != "sized":
            assert area2 == 0  # a boolean and a merge: exact

    def test_the_snapped_lobe_is_gone(self, tmp_path):
        _, a, big, _ = _lobe_twin(tmp_path, "snapped", _SNAPPED_LOBE)
        rings = _rings(_on("cpp", lambda: a & big))
        assert len(rings) == 1 and (1, 0) not in rings[0]

    def test_the_kept_lobe_is_a_polygon(self, tmp_path):
        _, a, big, _ = _lobe_twin(tmp_path, "kept", _KEPT_LOBE)
        rings = _rings(_on("cpp", lambda: a & big))
        assert {(-1, 0), (0, 0), (0, -1)} in [set(r) for r in rings]

    def test_the_spike_triangle_is_kept(self, tmp_path):
        """An edge through two corners of a triangle carries two of its sides."""
        path = _layoutgen.write(str(tmp_path / "spike.gds"), g.library(g.structure(
            "TOP", b"".join(g.boundary(1, 0, p) for p in _SPIKE))))
        spike = davinci.Layout(path).read_layer(1, 0)
        grown = _on("cpp", lambda: spike.sized(0.037))
        _, pieces = _apart_from_klayout(path, grown, lambda a: a.sized(37), layers=(1,))
        assert pieces == 0


# A self-crossing spike (-9,1)-(19,11)-(-8,2) over a triangle whose edge
# crosses the spike's long edge at (-5,2): the merged spike's triangle
# (-7,2) (19,11) (-5,2) has that long edge running through two of its corners
# -- two of its sides -- while its third side lies along the spike's other
# edge. Read as that side's edge, the long edge put the corner (-5,2) in its
# own pixel and the triangle was dropped; the reference keeps it, and
# `sized(+37 dbu)` lost a region tens of dbu wide.
_SPIKE = [[(10, -22), (-15, 3), (13, 1)],
          [(16, -17), (-25, -15), (-9, 1), (19, 11), (-8, 2)]]


# A self-crossing quadrilateral and a triangle (layer 1) against a triangle
# (layer 2): three edges cross within one pixel of (-16,-5), and Clipper2
# left a hole corner there 0.24 dbu outside the hull edge (-14,-15)-(-17,2)
# that passes through the corner's pixel -- KLayout's snapping bends that
# edge through it. With patch 0004's kept triangles the export could not
# place the hole and the whole `a & b` fell back to the preserved body.
_STRANDED_A = [[(-4, -24), (-21, 10), (-21, -11), (-8, 5)],
               [(23, -30), (-30, -9), (19, 5)]]
_STRANDED_B = [[(-12, -28), (-19, 12), (16, -16)]]


class TestAHoleCornerOutsideItsHull:
    """A hole corner a pixel outside its hull is placed, not refused."""

    def test_the_route_answers_it(self, tmp_path):
        from davinci import cpproute

        a, b, _ = _two_operands(tmp_path, "stranded", _STRANDED_A, _STRANDED_B)
        before = cpproute.route_counts()
        _on("cpp", lambda: a & b)
        now = cpproute.route_counts()
        assert now["cpp"].get("__and__", 0) == before["cpp"].get("__and__", 0) + 1
        assert now["fallback"].get("__and__", 0) == before["fallback"].get("__and__", 0)

    def test_the_answer_is_klayouts(self, route, tmp_path):
        a, b, _ = _two_operands(tmp_path, "stranded", _STRANDED_A, _STRANDED_B)
        area2, pieces = _apart_from_klayout(tmp_path / "stranded.gds", a & b,
                                            lambda ka, kb: ka & kb, layers=(1, 2))
        assert pieces == 0
        assert area2 == 0  # exact


# Two triangles (layer 1) minus a triangle (layer 2). The big triangle's
# edge (-144,2)-(144,-13) passes 0.29 dbu above the small one's corner
# (100,-11); once the crossings there are rounded, the two outers touch at
# exactly that point, and layer 2's triangle -- its edge x = 100 running
# through the point -- lies across both. Clipper2 files it as a hole of the
# small outer, which does not contain its corner (100,-14): the export could
# not place it, and `a - b` and `a ^ b` fell back to the preserved body. KLayout
# answers two polygons.
_ACROSS_A = [[(-88, -106), (-144, 2), (144, -13)], [(100, -11), (90, 21), (129, 24)]]
_ACROSS_B = [[(100, -14), (100, -7), (101, -8)]]

_ACROSS_OPS = {
    "a-b": (lambda ka, kb: ka - kb, lambda a, b: a - b, "__sub__"),
    "xor": (lambda ka, kb: ka ^ kb, lambda a, b: a ^ b, "__xor__"),
}


class TestAHoleAcrossTwoHulls:
    """A hole across two outers that touch at a point is placed, not refused."""

    @pytest.mark.parametrize("op", sorted(_ACROSS_OPS))
    def test_the_route_answers_it(self, tmp_path, op):
        from davinci import cpproute

        a, b, _ = _on("cpp", lambda: _two_operands(tmp_path, "across", _ACROSS_A, _ACROSS_B))
        _, our_call, name = _ACROSS_OPS[op]
        before = cpproute.route_counts()
        _on("cpp", lambda: our_call(a, b))
        now = cpproute.route_counts()
        assert now["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1
        assert now["fallback"].get(name, 0) == before["fallback"].get(name, 0)

    @pytest.mark.parametrize("on,op", [("cpp", "a-b"), ("cpp", "xor")])
    def test_the_answer_is_klayouts(self, tmp_path, on, op):
        kl_call, our_call, _ = _ACROSS_OPS[op]
        a, b, _ = _on(on, lambda: _two_operands(tmp_path, "across", _ACROSS_A, _ACROSS_B))
        answer = _on(on, lambda: our_call(a, b))
        path = tmp_path / "across.gds"
        assert _unmatched_against_klayout(path, answer, kl_call, layers=(1, 2)) == (0, 0)
        assert _apart_from_klayout(path, answer, kl_call, layers=(1, 2))[1] == 0


# A ring (layer 1) whose edges (-7,3)-(2,-3) and (-1,1)-(-1,-4) cross each
# other -- and layer 2's edge (5,-21)-(-7,19) -- exactly at (-1,-1). Layer
# 2's other edge (-7,19)-(6,-20) runs exactly through the ring's vertex
# (-1,1) and through (0,-2), so it carries the side (-1,1)-(0,-2) of the
# triangle (0,-2) (-1,-1) (-1,1) that `a & b` leaves, and it passes the
# pixel of (-1,-1) by its (+1/2, +1/2) corner. KLayout's answer is empty.
# The C++ route merges each operand first, so in its boolean (-1,-1) is a
# vertex where the merged ring's two loops touch, not a crossing, and the
# carrier is bent off its line nowhere: patch 0005 keeps the triangle
# (patches/README.md, "Not covered").
_TOUCHED_A = [[(-1, -4), (-7, 0), (-7, 3), (2, -3), (-1, 1)]]
_TOUCHED_B = [[(5, -21), (-7, 19), (6, -20)]]

# Two cases where ANOTHER operand's edge passes through the pixel of a
# self-crossing's grid point (layer 2's triangle across the lobe): KLayout
# routes that edge through the point too, and the lobe the route keeps is not
# in KLayout's answer -- a marker that touches nothing of KLayout's, within
# 1 dbu of it. Patch 0005 tests a triangle against the edges recorded at its
# own corners only; it does not see the third edge (patches/README.md, "Not
# covered").
_INTRUDED = {
    "lobe_a-b": ([[(20, -9), (9, -7), (-1, -2), (0, -3), (12, -5)]],
                 [[(-6, -7), (10, 2), (11, 0)]],
                 lambda ka, kb: ka - kb, lambda a, b: a - b),
    "two_rings_b-a": ([[(167, -24), (-167, -3), (72, 144)], [(68, -56), (79, -18), (92, -55)]],
                      [[(109, -18), (50, -17), (51, -16)]],
                      lambda ka, kb: kb - ka, lambda a, b: b - a),
}


class TestAnEdgeThroughTheCrossingsPixel:
    """Triangles decided by edges through their corners' pixels, against KLayout."""

    def test_a_corner_that_was_a_crossing_before_the_merge(self, route, tmp_path):
        a, b, _ = _two_operands(tmp_path, "touched", _TOUCHED_A, _TOUCHED_B)
        path = tmp_path / "touched.gds"
        answer = a & b
        assert _unmatched_against_klayout(path, answer, lambda ka, kb: ka & kb,
                                          layers=(1, 2)) == (0, 0)
        assert _apart_from_klayout(path, answer, lambda ka, kb: ka & kb,
                                   layers=(1, 2)) == (0, 0)

    @pytest.mark.parametrize("name", sorted(_INTRUDED))
    def test_a_third_edge_through_the_pixel(self, route, tmp_path, name):
        mine, theirs, kl_call, our_call = _INTRUDED[name]
        a, b, _ = _two_operands(tmp_path, name, mine, theirs)
        path = tmp_path / f"{name}.gds"
        answer = our_call(a, b)
        assert _unmatched_against_klayout(path, answer, kl_call, layers=(1, 2)) == (0, 0)
        assert _apart_from_klayout(path, answer, kl_call, layers=(1, 2))[1] == 0


# The eight orientations of a placement, as GDS states them: (reflect about
# x first, then the angle). Named as KLayout names them: r<angle>, and
# m<axis angle> for a mirror about the axis at that angle.
_ORIENTATIONS = {"r0": (False, 0.0), "r90": (False, 90.0), "r180": (False, 180.0),
                 "r270": (False, 270.0), "m0": (True, 0.0), "m45": (True, 90.0),
                 "m90": (True, 180.0), "m135": (True, 270.0)}

# Where the child is placed, so that no orientation lands it on the origin.
_PLACED_AT = (10000, 20000)


def _placed_twin(tmp_path, name, ring, orientation, top_shapes=b""):
    """``ring`` on 1/0 of cell CHILD, placed once under ``orientation``.

    Parameters
    ----------
    ring : list of tuple
        The ring, in CHILD's frame.
    orientation : str
        A key of ``_ORIENTATIONS``.
    top_shapes : bytes, optional
        More elements of TOP (any layer).

    Returns
    -------
    tuple
        ``(path, ring, big, far)``: BIG a box on 2/0 over everything, FAR a
        box on 3/0 far away, both in TOP.
    """
    reflect, angle = _ORIENTATIONS[orientation]
    cells = (g.structure("CHILD", g.boundary(1, 0, ring))
             + g.structure("TOP", g.sref("CHILD", *_PLACED_AT, reflect=reflect, angle=angle)
                           + top_shapes + _box(2, -100000, -100000, 100000, 100000)
                           + _box(3, -90000, -90000, -89000, -89000)))
    path = _layoutgen.write(str(tmp_path / f"{name}_{orientation}.gds"), g.library(cells))
    layout = davinci.Layout(path)
    return path, layout.read_layer(1, 0), layout.read_layer(2, 0), layout.read_layer(3, 0)


def _placed(orientation, x, y):
    """CHILD's point ``(x, y)`` where the placement puts it (TOP's frame).

    Returns
    -------
    tuple of int
    """
    reflect, angle = _ORIENTATIONS[orientation]
    if reflect:
        y = -y
    for _ in range(int(angle) // 90):  # loop-ok: fixed
        x, y = -y, x
    return x + _PLACED_AT[0], y + _PLACED_AT[1]


class TestAPlacedCellDecidesItsCrossingsInItsFrame:
    """A placed cell's sloped crossings round in the cell's frame, as KLayout's.

    A crossing of two sloped edges rounds to the grid, an exact half unit
    going down. Under a rotation or mirror "down" points another way, so the
    C++ route, which merged every placed ring once in the top cell's frame,
    put a self-crossing ring's lobes on other grid points than KLayout 0.30.9
    deep, which decides them in the frame of the cell holding the ring --
    in all eight orientations, and also when a shape of the parent overlaps
    the ring or runs through the lobe's pixel. GF180's lres testcase places
    every poly2 resistor mirrored; LRES.1 failed the per-rule gate on three
    such lobes. The merged read now merges such a cell's rings in its own
    frame once (per cell, not per placement), and projects the merged rings.
    """

    @pytest.mark.parametrize("orientation", sorted(_ORIENTATIONS))
    @pytest.mark.parametrize("name,ring", [("snapped", _SNAPPED_LOBE), ("jogged", _JOGGED)])
    @pytest.mark.parametrize("op", ["and", "not"])
    def test_the_answer_is_klayouts(self, tmp_path, name, ring, orientation, op):
        """``&`` exactly; ``-`` of a far box within the gate's two steps.

        KLayout's deep ``a - FAR``, with nothing of FAR near the ring, answers
        the ring as it stands -- unmerged, crossing itself -- so there is no
        frame decision of its to match exactly: compared merged, its lobes
        are decided wherever the comparison merges it.
        """
        kl_call, our_call = _LOBE_OPS[op]
        path, a, big, far = _placed_twin(tmp_path, name, ring, orientation)
        answer = _on("cpp", lambda: our_call(a, big, far))
        if op == "and":
            assert _apart_from_klayout(path, answer, kl_call) == (0, 0)
        else:
            assert _unmatched_against_klayout(path, answer, kl_call) == (0, 0)
            assert _apart_from_klayout(path, answer, kl_call)[1] == 0

    @pytest.mark.parametrize("orientation", sorted(_ORIENTATIONS))
    def test_a_parent_box_over_the_ring(self, tmp_path, orientation):
        """A box of TOP on the ring's layer over its body: one cluster, two cells."""
        x0, y0 = _placed(orientation, -290, -380)
        x1, y1 = _placed(orientation, -240, -330)
        over = _box(1, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        path, a, big, far = _placed_twin(tmp_path, "over", _SNAPPED_LOBE, orientation, over)
        answer = _on("cpp", lambda: a & big)
        assert _apart_from_klayout(path, answer, lambda ka, kb, kc: ka & kb) == (0, 0)

    @pytest.mark.parametrize("orientation", sorted(_ORIENTATIONS))
    def test_a_parent_edge_through_the_crossing(self, tmp_path, orientation):
        """A box of TOP whose edge runs exactly through the ring's rounded crossing.

        The jogged ring's crossing (0, 566.5) rounds to (0, 566) in CHILD; the
        box's left edge runs through that point. KLayout merges CHILD first,
        so the box meets a vertex there -- also with no turn at all (r0),
        where the one merge over both used to route the ring otherwise.
        """
        vx, vy = _placed(orientation, 0, 566)
        through = _box(1, vx, vy - 20, vx + 40, vy + 20)
        path, a, big, far = _placed_twin(tmp_path, "through", _JOGGED, orientation, through)
        answer = _on("cpp", lambda: a & big)
        assert _apart_from_klayout(path, answer, lambda ka, kb, kc: ka & kb) == (0, 0)

    def test_several_cells_in_one_merge(self, tmp_path):
        """Three sloped cells, several rings each, under three placements: KLayout's ``&``.

        The cells' rings are merged in one pass, each cell in a band of its
        own; every ring must come back in its own cell, at its own place.
        """
        tri = [(0, 0), (40, 7), (3, 30)]
        cells = (g.structure("ONE", g.boundary(1, 0, _SNAPPED_LOBE)
                             + g.boundary(1, 0, [(x + 1000, y) for x, y in tri]))
                 + g.structure("TWO", g.boundary(1, 0, _JOGGED)
                               + g.boundary(1, 0, [(x + 2000, y) for x, y in tri]))
                 + g.structure("THREE", g.boundary(1, 0, [(x - 500, y + 900) for x, y in tri]))
                 + g.structure("TOP", g.sref("ONE", 10000, 20000, reflect=True, angle=90.0)
                               + g.sref("TWO", 30000, 20000, angle=180.0)
                               + g.sref("TWO", 50000, 20000)
                               + g.sref("THREE", 70000, 20000, reflect=True)
                               + _box(2, -100000, -100000, 100000, 100000)
                               + _box(3, -90000, -90000, -89000, -89000)))
        path = _layoutgen.write(str(tmp_path / "several.gds"), g.library(cells))
        layout = davinci.Layout(path)
        a, big = layout.read_layer(1, 0), layout.read_layer(2, 0)
        answer = _on("cpp", lambda: a & big)
        assert _apart_from_klayout(path, answer, lambda ka, kb, kc: ka & kb) == (0, 0)

    @pytest.mark.parametrize("orientation", sorted(_ORIENTATIONS))
    def test_two_layers_of_one_turned_cell(self, tmp_path, orientation):
        """Two layers of one singly placed cell decide crossings in that cell.

        The native admission proves that both streams share one identity
        frame and that the cell occurs once. It computes there before
        projecting, so all eight orientations retain the reference's exact
        half-grid crossing decisions.
        """
        reflect, angle = _ORIENTATIONS[orientation]
        child = (g.boundary(1, 0, [(0, 0), (400, 200), (0, 200)])
                 + _box(2, 1, -100, 301, 100)
                 + g.boundary(1, 0, [(1000, 0), (1200, 400), (1000, 400)])
                 + _box(2, 900, 1, 1100, 301))
        cells = (g.structure("CHILD", child)
                 + g.structure("TOP", g.sref("CHILD", *_PLACED_AT, reflect=reflect, angle=angle)
                               + _box(3, -90000, -90000, -89000, -89000)))
        path = _layoutgen.write(str(tmp_path / f"two_{orientation}.gds"), g.library(cells))
        layout = davinci.Layout(path)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        answer = _on("cpp", lambda: a & b)
        kl_call = lambda ka, kb, kc: ka & kb  # noqa: E731
        assert _unmatched_against_klayout(path, answer, kl_call) == (0, 0)
        assert _apart_from_klayout(path, answer, kl_call)[1] == 0
        assert _apart_from_klayout(path, answer, kl_call)[0] == 0

    @pytest.mark.parametrize("orientation", sorted(_ORIENTATIONS))
    def test_the_jogged_ring_mirrored_flags_as_many(self, tmp_path, orientation):
        """The deck's width on the jogged ring: KLayout's pairs in every orientation."""
        path, a, big, far = _placed_twin(tmp_path, "jogged", _JOGGED, orientation)
        answer = _on("cpp", lambda: (a & big).width(0.8, metric=davinci.euclidean))
        assert answer.size == _JOGGED_WIDTH_PAIRS

    def test_placed_cells_with_sloped_edges_are_chosen(self, tmp_path):
        """The cells the merged read resolves in their own frame, and why.

        TURNED (sloped, placed mirrored and also plainly) and PLAIN (sloped,
        placed only plainly) are chosen; SQUARE (mirrored, no sloped edge),
        SKEWED (sloped, mirrored but also turned 45 degrees) and TOP (the
        top's own ring) are not.
        """
        from davinci.placement import layout_tree

        square = [(0, 0), (0, 10), (10, 10), (10, 0)]
        cells = b"".join(g.structure(name, g.boundary(1, 0, ring)) for name, ring in (  # loop-ok: fixed
            ("TURNED", _SNAPPED_LOBE), ("PLAIN", [(0, 0), (10, 5), (0, 10)]), ("SQUARE", square),
            ("SKEWED", _JOGGED)))
        cells += g.structure("TOP", g.sref("TURNED", 0, 0, reflect=True)
                             + g.sref("TURNED", 5000, 0)
                             + g.sref("PLAIN", 0, 5000)
                             + g.sref("SQUARE", 9000, 0, reflect=True)
                             + g.sref("SKEWED", 0, 9000, reflect=True)
                             + g.sref("SKEWED", 5000, 9000, angle=45.0)
                             + g.boundary(1, 0, [(0, 0), (20, 0), (25, 10), (10, 20), (-5, 10)]))
        layout = davinci.Layout(_layoutgen.write(str(tmp_path / "chosen.gds"), g.library(cells)))
        layer = layout.read_layer(1, 0)
        tree = layout_tree(layer._layout)
        owner = np.asarray(_host(layer._polygon_array.cell_trans_id), dtype=np.uint32)
        sizes = np.asarray(_host(layer._sizes), dtype=np.int64)
        chosen = tree.own_frame_cells(
            np.asarray(_host(layer._x)), np.asarray(_host(layer._y)),
            np.asarray(_host(layer._offsets), dtype=np.int64)[:-1], sizes, owner)
        cell_of = np.asarray(layer._layout.cell_trans_columns()["cell"])[owner]
        # each cell holds one ring; tell them apart by their vertex counts
        turned = int(cell_of[sizes == len(_SNAPPED_LOBE)][0])
        plain = int(cell_of[sizes == 3][0])
        skewed = int(cell_of[sizes == len(_JOGGED)][0])
        top = int(cell_of[sizes == 5][0])
        frames = tree.cell_frames()
        assert chosen.nonzero()[0].tolist() == sorted([turned, plain])
        assert int(frames[turned]) == 1 | 2
        assert int(frames[plain]) == 1
        assert int(frames[skewed]) == 2 | 4
        assert int(frames[top]) == 1 and not chosen[top]
