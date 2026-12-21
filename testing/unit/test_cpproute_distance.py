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
"""The distance checks on the C++ route, against frozen answers.

THE STORED KLAYOUT 0.30.9 ANSWERS are replayed on this route by the
commands' own modules (``test_cmd_<command>.py``, ``test_flatoracle_*``).
This module holds what those cannot show:

* the route is TAKEN -- every command, both spellings (bare markers and the
  decks' keywords), counted as a C++ call;
* on scenes the stored corpus does not have -- curved rings with holes,
  45-degree and near-parallel bars, a near-miss rounded to the rule,
  corner-touching boxes, nested enclosures -- the route's pairs ARE the
  frozen answer (``data/frozen``, the 1.2.0 answer), pair for pair, for
  every metric, angle limit, projection window, ``whole_edges``,
  shielding on and off and zero-distance mode;
* what the route does not answer exactly FALLS BACK, counted, with the
  frozen answer;
* the two schedule changes inside the kernels (a big polygon split across
  a thread team; a hollow polygon's pool gathered near its edges) change
  nothing: the rows are identical, in order, at 1 and at many threads.
"""

import math

import numpy as np
import pytest

import _cmdpairs as cp

import davinci
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the C++ checks have no device path.
pytestmark = pytest.mark.host

# Layer numbers of the scenes.
_A, _B = (1, 0), (2, 0)


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _circle(cx, cy, r, n, clockwise=False):
    """A regular n-gon on integer vertices -- a stroked circle.

    Returns
    -------
    list of tuple
        The vertices.
    """
    pts = [(cx + round(r * math.cos(2 * math.pi * k / n)),
            cy + round(r * math.sin(2 * math.pi * k / n))) for k in range(n)]  # loop-ok: fixture
    return pts[::-1] if clockwise else pts


def _box(x1, y1, x2, y2):
    """An axis-aligned box.

    Returns
    -------
    list of tuple
        Four vertices.
    """
    return [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]


def _scene_rings():
    """The scenes, as ``{layer: [ring, ...]}`` in dbu (1 nm).

    Returns
    -------
    dict
        Layer A: Manhattan wires and notches, a framed plate (a hole),
        corner-touching boxes, 45-degree bars 499.92 dbu apart (the
        rounded near miss), a near-parallel needle, an acute triangle, a
        64-gon ring with a 48-gon hole. Layer B: boxes around and beside
        some of A's shapes, offset by 0 / 50 / 120 dbu, a sloped bar.
    """
    a = [
        _box(0, 0, 2000, 400), _box(0, 1000, 2000, 1600),            # wires
        [(3000, 0), (3000, 2000), (3400, 2000), (3400, 400),           # a U: its slot is a notch
         (3800, 400), (3800, 2000), (4200, 2000), (4200, 0)],
        _box(5000, 0, 6000, 1000), _box(6000, 1000, 7000, 2000),      # corner-touching
        _box(5000, 1300, 5800, 2000),
        [(8000, 0), (11000, 3000), (11000, 2000), (9000, 0)],          # 45-degree bars
        [(8000, 1707), (10000, 3707), (11000, 3707), (8000, 707)],
        [(12000, 0), (12000, 3000), (12300, 3000), (12301, 0)],        # near-parallel needle
        [(13000, 0), (13600, 3000), (14200, 0)],                       # acute triangle
        _circle(18000, 2000, 1800, 64),                                # a curved ring ...
        _box(21000, 0, 26000, 300), _box(21000, 3700, 26000, 4000),    # a frame around ...
        _box(21000, 300, 21300, 3700), _box(25700, 300, 26000, 3700),
        _box(22000, 1000, 22500, 3000), _box(24800, 1000, 25500, 1500),  # ... boxes inside it
    ]
    b = [
        _box(-50, -50, 2050, 450),          # A's first wire, enclosed by 50
        _box(-120, 880, 2120, 1720),        # the second, by 120
        _box(5000, 0, 6000, 1000),          # coincident with an A box
        _box(6100, 0, 6900, 900),           # beside the corner pair
        [(13700, 0), (14400, 2800), (14800, 2800), (14100, 0)],         # a sloped bar by the triangle
        _box(21900, 900, 22600, 3100),      # around a box inside the frame
    ]
    return {_A: a, _B: b}


def _hole():
    """The curved ring's hole, clockwise (so the merged layer holds a hole).

    Returns
    -------
    list of tuple
        A 48-gon, radius 1200.
    """
    return _circle(18000, 2000, 1200, 48, clockwise=True)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The scenes written once as GDS; reads are made per test.

    Returns
    -------
    str
        The file's path.
    """
    return write_scene(str(tmp_path_factory.mktemp("cppdist") / "scene.gds"))


def write_scene(path):
    """Write the scenes (layers 1/0, 2/0, and the holed ring on 3/0) as GDS.

    Parameters
    ----------
    path : str
        The file to write.

    Returns
    -------
    str
        The path written.
    """
    import _gdsgen as g
    import _layoutgen

    rings = _scene_rings()
    body = b""
    for (layer, dt), shapes in rings.items():                  # loop-ok: fixture
        for ring in shapes:                                     # loop-ok: fixture
            body += g.boundary(layer, dt, ring)
    # the ring with its hole as ONE keyholed boundary: cut from the
    # hole's leftmost vertex to the outer's leftmost one
    outer = _circle(18000, 2000, 1800, 64)
    inner = _hole()
    o = min(range(len(outer)), key=lambda k: outer[k])        # loop-ok: fixture
    i = min(range(len(inner)), key=lambda k: inner[k])        # loop-ok: fixture
    keyhole = outer[o:] + outer[:o + 1] + inner[i:] + inner[:i + 1]
    body += g.boundary(3, 0, keyhole)
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _reads(path):
    """The scene's two layers, merged.

    Returns
    -------
    tuple
        ``(a, b, ring)``: layers 1/0 and 2/0, and 3/0 (the holed ring) on
        its own.
    """
    layout = davinci.Layout(path)
    return (layout.read_layer(*_A).merged(), layout.read_layer(*_B).merged(),
            layout.read_layer(3, 0).merged())


@pytest.mark.parametrize("command", ["notch", "isolated"])
@pytest.mark.parametrize("keyword", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_unsupported_rectangle_filter_is_refused(scene, command, keyword, empty):
    """Both spellings are refused, including empty inputs."""
    layer = _reads(scene)[0]
    if empty:
        layer = layer.select([])
    args = () if keyword else (davinci.one_side_allowed,)
    kwargs = {"rect_filter": "one_side_allowed"} if keyword else {}
    with pytest.raises(TypeError, match="rectangle error filter"):
        getattr(layer, command)(0.5, *args, **kwargs)


def _rows(layer):
    """A check's answer as comparable rows, whatever it holds.

    Returns
    -------
    list
        Edge pairs as the stored corpus spells them, or -- for the
        expression forms, which answer edges -- the sorted edge rows.
    """
    import _cmdedges

    if layer.lay_type.removesuffix("_ref") == "edge_pair":
        return cp.pairs_of(layer)
    return _cmdedges.edges_of(layer)


def _both_routes(path, call, request):
    """One call on the C++ route against its frozen answer.

    Parameters
    ----------
    path : str
        The scene.
    call : callable
        ``call(a, b, ring) -> Layer``.
    request : pytest.FixtureRequest
        The calling test's request: keys the frozen answer in the CALLING
        module's ``data/frozen/<module>.json`` (see ``_frozen``).

    Returns
    -------
    tuple
        ``(body_rows, cpp_rows, cpp_calls, fallbacks)``: the 1.2.0 answer
        as frozen and the C++ route's, both as the stored corpus spells
        them (``_cmdpairs.pairs_of``) in comparable form, and the route
        counters' growth during the C++ call.
    """
    from _frozen import Frozen

    before = cpproute.route_counts()
    cpp_rows = _rows(call(*_reads(path)))
    after = cpproute.route_counts()
    grew = {kind: sum(value for name, value in after[kind].items() if name != "merged")
            - sum(value for name, value in before[kind].items() if name != "merged")
            for kind in ("cpp", "fallback")}                   # loop-ok: two
    got, want = Frozen(request.module.__file__).expect(request, cpp_rows)
    return want, got, grew["cpp"], grew["fallback"]


#: Every option the route answers, per command: (id, call).
_ANSWERED = [
    ("rect-filter", lambda a, b, r: a.enclosed(b, 0.1, rect_filter=("one_side_allowed",))),
    ("width", lambda a, b, r: a.width(0.5)),
    ("width-keyword-metric", lambda a, b, r: a.width(0.5, metric=davinci.euclidean)),
    ("width-square", lambda a, b, r: a.width(0.5, davinci.square)),
    ("width-projection", lambda a, b, r: a.width(0.5, metric=davinci.projection)),
    ("width-angle-180", lambda a, b, r: a.width(0.5, angle_limit=180)),
    ("width-whole-edges", lambda a, b, r: a.width(0.5, davinci.whole_edges)),
    ("width-transparent", lambda a, b, r: a.width(0.5, transparent=True)),
    ("width-projection-window", lambda a, b, r: a.width(0.5, projection_limits=(0.2, 1.0))),
    ("width-ring", lambda a, b, r: r.width(0.7)),
    ("space", lambda a, b, r: a.space(0.5)),
    ("space-le-rounded-tie", lambda a, b, r: a.space(0.501)),
    ("space-square", lambda a, b, r: a.space(0.6, metric=davinci.square)),
    ("space-projection", lambda a, b, r: a.space(0.6, davinci.projection)),
    ("space-angle-135", lambda a, b, r: a.space(0.6, davinci.angle_limit(135))),
    ("space-transparent", lambda a, b, r: a.space(1.0, transparent=True)),
    ("space-shielded", lambda a, b, r: a.space(1.0)),
    ("space-without-touching-corners", lambda a, b, r: a.space(0.5, davinci.without_touching_corners)),
    ("space-without-touching-edges", lambda a, b, r: a.space(0.5, davinci.without_touching_edges)),
    ("space-zero-distance-always", lambda a, b, r: a.space(0.5, zero_distance="always")),
    ("space-projecting", lambda a, b, r: a.space(0.6, davinci.projecting >= 0.3)),
    ("space-ring", lambda a, b, r: r.space(0.9)),
    ("notch", lambda a, b, r: a.notch(0.5)),
    ("isolated", lambda a, b, r: a.isolated(0.6)),
    # (the three two-layer separations hold one pair more than the 1.2.0 answer since shielding
    # amendment A2: B's box coincident with an A box no longer hides that A box against the B box
    # beside it -- its edge runs along the A edge with the material behind it; test_separation_twin_edge)
    ("separation", lambda a, b, r: a.separation(b, 0.3)),
    ("separation-keyword", lambda a, b, r: a.separation(b, 0.3, metric=davinci.euclidean)),
    ("sep-square", lambda a, b, r: a.sep(b, 0.3, davinci.square)),
    ("overlap", lambda a, b, r: a.overlap(b, 0.2)),
    ("enclosing", lambda a, b, r: b.enclosing(a, 0.1)),
    ("enclosed", lambda a, b, r: a.enclosed(b, 0.1)),
    ("enclosed-projection-whole",
     lambda a, b, r: a.enclosed(b, 0.1, davinci.projection, davinci.whole_edges)),
    ("enclosed-transparent", lambda a, b, r: a.enclosed(b, 0.1, transparent=True)),
    ("enclosed-ring", lambda a, b, r: r.enclosed(a, 0.3)),
    # the EDGE receiver is rebuilt from frozen rows: the route's own to_edges
    # answers the same edges in another row order (ba7c94d9 already), and an
    # edge receiver's pairs are ordered by row -- that is to_edges' question,
    # not this module's
    ("edge-receiver", lambda a, b, r: _frozen_edges(a).width(0.5)),
    ("edge-receiver-square", lambda a, b, r: _frozen_edges(a).width(0.5, davinci.square)),
    ("edge-receiver-projection", lambda a, b, r: _frozen_edges(a).width(0.5, metric=davinci.projection)),
    ("edge-receiver-whole-edges", lambda a, b, r: _frozen_edges(a).width(0.5, davinci.whole_edges)),
    ("edge-receiver-angle-180", lambda a, b, r: _frozen_edges(a).width(0.5, angle_limit=180)),
    ("edge-receiver-ring", lambda a, b, r: _frozen_edges(r).width(0.7)),
    # an EDGE receiver against an EDGE partner, every two-layer check
    ("edges-separation", lambda a, b, r: _frozen_edges(a).separation(_frozen_edges(b), 0.3)),
    ("edges-sep-square", lambda a, b, r: _frozen_edges(a).sep(_frozen_edges(b), 0.3, davinci.square)),
    ("edges-overlap", lambda a, b, r: _frozen_edges(a).overlap(_frozen_edges(b), 0.2)),
    ("edges-enclosing", lambda a, b, r: _frozen_edges(b).enclosing(_frozen_edges(a), 0.1)),
    ("edges-enclosed", lambda a, b, r: _frozen_edges(a).enclosed(_frozen_edges(b), 0.1)),
    ("edges-enclosed-projection",
     lambda a, b, r: _frozen_edges(a).enclosed(_frozen_edges(b), 0.1, metric=davinci.projection)),
    ("edges-enclosed-projection-whole",
     lambda a, b, r: _frozen_edges(a).enclosed(_frozen_edges(b), 0.1, davinci.projection, davinci.whole_edges)),
    ("edges-enclosed-projection-window",
     lambda a, b, r: _frozen_edges(a).enclosed(_frozen_edges(b), 0.3, projection_limits=(0.05, 0.4))),
    # (at 0.3: at 0.6 the scene's two crossing sloped edges reach the kernels' known
    # one-unit cut, test_cpproute_edgechecks.TestKnownDifferences)
    ("edges-separation-projecting",
     lambda a, b, r: _frozen_edges(a).separation(_frozen_edges(b), 0.3, davinci.projecting >= 0.1)),
    ("edges-separation-angle-135",
     lambda a, b, r: _frozen_edges(a).separation(_frozen_edges(b), 0.3, davinci.angle_limit(135))),
    ("edges-separation-without-touching-corners",
     lambda a, b, r: _frozen_edges(a).separation(_frozen_edges(b), 0.3, davinci.without_touching_corners)),
    ("edges-overlap-zero-distance-always",
     lambda a, b, r: _frozen_edges(a).overlap(_frozen_edges(b), 0.2, zero_distance="always")),
    ("edges-enclosed-ring", lambda a, b, r: _frozen_edges(r).enclosed(_frozen_edges(a), 0.3)),
]


class TestTheRouteAnswers:
    """The route takes every routed form, and answers the frozen answer."""

    @pytest.mark.parametrize("case", _ANSWERED, ids=lambda c: c[0])
    def test_the_pairs_are_the_1_2_0_answer(self, request, scene, case):
        frozen_rows, cpp_rows, cpp_calls, fallbacks = _both_routes(scene, case[1], request)
        assert cpp_calls == 1 and fallbacks == 0
        assert cpp_rows == frozen_rows, (
            f"{case[0]}: {len(cpp_rows)} C++ pairs against {len(frozen_rows)}")

    @pytest.mark.parametrize("route", ["cpp"])
    def test_the_scenes_fire(self, scene, route):
        """The comparison means something only where the checks find pairs."""
        a, b, ring = _reads(scene)
        assert a.width(0.5).size > 0 and a.space(0.5).size > 0
        assert a.notch(0.5).size > 0 and a.isolated(0.6).size > 0
        assert a.separation(b, 0.3).size > 0 and a.enclosed(b, 0.1).size > 0
        assert ring.width(0.7).size > 0 or ring.space(0.9).size > 0

    def test_the_rounded_near_miss_is_no_violation(self, scene):
        """The 45-degree bars are 499.92 dbu apart: clean at 0.5, a pair at 0.501."""
        a = _reads(scene)[0]
        bars = [r for r in cp.pairs_of(a.space(0.5)) if 8000 <= r[0] <= 11000]
        assert bars == []
        assert [r for r in cp.pairs_of(a.space(0.501)) if 8000 <= r[0] <= 11000]


def _frozen_edges(layer):
    """``layer.to_edges()`` as release 1.2.0's body answered it, rebuilt from data.

    Parameters
    ----------
    layer : davinci.layer.Layer
        One of the scene's three merged layers.

    Returns
    -------
    Layer
        An owning edge layer over ``layer``: the 1.2.0 body's ``to_edges``
        rows in its own row order, frozen once in
        ``data/frozen/cpproute_distance_receivers.json``.

    Notes
    -----
    ROW ORDER IS THE POINT. The route's own ``to_edges`` answers the same
    edges in another row order, and an edge receiver's pairs are ordered
    by row -- that is ``to_edges``' question, not this module's -- so the
    receivers keep the order these checks were first proven against.
    """
    import json
    import os

    from davinci.arrays import EdgeArray
    from davinci.layer import Layer

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "frozen",
                        "cpproute_distance_receivers.json")
    with open(path, encoding="utf-8") as fh:
        cols = json.load(fh)["receivers"][f"{layer.layer}/{layer.datatype}"]
    width = np.asarray(layer.x).dtype
    array = EdgeArray(np.asarray(cols["poly_id"], dtype=np.int64),
                      *(np.asarray(cols[k], dtype=width) for k in ("x1", "y1", "x2", "y2")))
    # (checked equal, row for row, to release 1.2.0's own to_edges of the
    # same merged layer when this module's answers were frozen)
    return Layer.from_edge_array(layer, array)


#: The forms the route does NOT answer, each falling back or refused.
_FALLING = [
    ("negative", lambda a, b, r: a.width(0.5, davinci.negative)),
    ("filtering-option-ge", lambda a, b, r: a.width(0.5, filtering_option=">=")),
    ("filtering-option-eq", lambda a, b, r: a.space(0.5, filtering_option="==")),
    # an EDGE receiver's `width` is routed (_ANSWERED); its `space` is not
    ("edge-receiver-space", lambda a, b, r: _frozen_edges(a).space(0.5)),
    # an edge receiver against POLYGONS, and shielding asked of two edge layers:
    # the body's refusals, on both routes
    ("edges-against-polygons", lambda a, b, r: _frozen_edges(a).enclosed(b, 0.1)),
    ("edges-shielded", lambda a, b, r: _frozen_edges(a).enclosed(_frozen_edges(b), 0.1, davinci.shielded)),
    ("edges-negative", lambda a, b, r: _frozen_edges(a).enclosed(_frozen_edges(b), 0.1, davinci.negative)),
    ("raw-receiver", lambda a, b, r: a.raw().width(0.5) if hasattr(a, "raw") else a.width(0.5)),
]


class TestWhatFallsBack:
    """Every form the kernels do not answer exactly: the frozen answer."""

    @pytest.mark.parametrize("case", _FALLING, ids=lambda c: c[0])
    def test_it_is_the_1_2_0_answer(self, request, scene, case):
        try:
            frozen_rows, cpp_rows, _calls, fallbacks = _both_routes(scene, case[1], request)
        except (TypeError, NotImplementedError, ValueError) as exc:
            # a refused form: the frozen answer is the refusal's type
            from _frozen import Frozen

            got, want = Frozen(__file__).expect(request, type(exc).__name__, "refusal")
            assert got == want
            return
        if case[0] in ("negative", "filtering-option-ge", "filtering-option-eq", "edge-receiver-space"):
            assert fallbacks == 0
        else:
            assert fallbacks >= 1
        assert cpp_rows == frozen_rows


#: The facing sides of the receiver's and the partner's edge per check.
_FACES = {"width": ("material", "material"), "space": ("empty", "empty"),
          "enclosed": ("empty", "material")}


def _scene_regions(n_teeth):
    """Flat-engine regions for the schedule cases, merged.

    Returns
    -------
    dict of davinci._kernel.Region
        ``comb``: one polygon of ~4 n edges, its teeth 450 wide and 550
        apart, each top slightly sloped -- a subject a thread team runs.
        ``frame``: a 100 um square frame, 300 wide, its inner side 400 from
        a grid of 600 x 600 boxes -- a hollow subject -- with the boxes.
        ``ring``: the frame alone. ``boxes``: the boxes alone.
    """
    from davinci import _kernel

    def stream(rings):
        """Rings as the product's ragged stream.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)``.
        """
        x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)  # loop-ok: fixture
        y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)  # loop-ok: fixture
        return x, y, np.array([len(r) for r in rings], dtype=np.int64)  # loop-ok: fixture

    comb = [(0, 0)]
    for k in range(n_teeth):                                    # loop-ok: fixture
        x0 = 1000 * k
        comb += [(x0, 3000), (x0 + 450, 3000 + (k % 7)), (x0 + 450, 600), (x0 + 1000, 600)]
    comb += [(1000 * n_teeth, 0)]
    ring = [_box(-700, -700, 100300, -400), _box(-700, 100000, 100300, 100300),
            _box(-700, -400, -400, 100000), _box(100000, -400, 100300, 100000)]
    boxes = [_box(3000 * i, 3000 * j, 3000 * i + 600, 3000 * j + 600)
             for i in range(34) for j in range(34)]             # loop-ok: fixture
    plates = [_box(3000 * i - 200, 3000 * j - 200, 3000 * i + 800, 3000 * j + 800)
              for i in range(34) for j in range(34)]            # loop-ok: fixture
    # a strip 3 um high whose top is a serration of 16,500 45-degree 1 x 1 dbu steps: at a
    # 0.6 um rule every top edge sees ~1,800 candidates (30 M visits: the team runs on
    # its own estimate), and no two face each other (consecutive steps are perpendicular,
    # the others parallel), so the pairs stay few
    zigzag = [(0, 0), (16500, 0)] + [(16500 - k, 3000 + (k % 2)) for k in range(16501)]  # loop-ok: fixture
    return {"comb": _kernel.Region.from_rings(1, *stream([comb])),
            "frame": _kernel.Region.from_rings(2, *stream(ring + boxes)),
            "ring": _kernel.Region.from_rings(3, *stream(ring)),
            "boxes": _kernel.Region.from_rings(4, *stream(boxes)),
            "plates": _kernel.Region.from_rings(5, *stream(plates)),
            "zigzag": _kernel.Region.from_rings(6, *stream([zigzag])),
            # the same strip 3,500 dbu lower: its serration faces the first's straight
            # bottom edge across a 500 dbu gap -- one pair per serration edge
            "zigzag_below": _kernel.Region.from_rings(
                7, *stream([[(x, y - 3501) for x, y in zigzag]]))}      # loop-ok: fixture


@pytest.fixture(scope="module")
def schedule_regions():
    """The schedule cases' regions, built once for the module.

    Returns
    -------
    dict of davinci._kernel.Region
        ``_scene_regions(4000)``.

    Notes
    -----
    SHARED, because building them is most of what a case costs: about 3 s
    for the merges, against 0.01 to 1 s for a case's four runs, and there
    are twenty-four cases. Sharing changes no case: ``distance_pairs``
    collects its edges from the merged handles on every call and releases
    them before it returns, so a region carries nothing from one call into
    the next.
    """
    return _scene_regions(4000)


class TestTheScheduleChangesNothing:
    """The team split and the near-edge pools leave the rows as they were."""

    # 1: no team at all; 4: a team (the 16,503-edge serration is past both
    # the 16,384-edge team minimum and the per-thread share of the subject
    # edges). A larger team runs the same split and merge again,
    # oversubscribed under xdist.
    @pytest.mark.parametrize("threads", [1, 4])
    @pytest.mark.parametrize("check", [
        ("width", "intra", "zigzag", None, 600),      # a team, intra pool
        ("space", "two_layer", "zigzag", "zigzag_below", 600),  # a team, edge grid
        ("width", "intra", "comb", None, 500),        # a big subject, intra pool
        ("space", "self", "comb", None, 700),         # a big subject, self pool
        ("space", "self", "frame", None, 450),        # a hollow subject, self pool
        ("space", "two_layer", "ring", "boxes", 450),  # a hollow subject, edge grid
        ("space", "two_layer", "comb", "boxes", 450),  # a big subject, edge grid
        ("enclosed", "two_layer", "boxes", "plates", 450)])
    def test_rows_are_identical_in_order(self, schedule_regions, threads, check):
        from davinci import _kernel

        kind, pool, subject_name, intruder_name, d = check
        faces = _FACES[kind]
        regions = schedule_regions
        subject = regions[subject_name]
        intruder = None if intruder_name is None else regions[intruder_name]
        before = _kernel.max_threads()
        _kernel.set_threads(threads)
        try:
            runs = [subject.distance_pairs(
                intruder, *faces, pool, d, False, pool == "two_layer", "euclidian", 90.0,
                "touching", 0, -1, True, False, False,
                # 0: every subject past the size threshold runs on a team, whatever
                # its estimated work -- the team's own path is what is proven here
                split_big_subjects=split, near_edge_pools=near, team_min_candidates=0)
                for split, near in ((False, False), (True, False), (False, True), (True, True))]  # loop-ok: four
        finally:
            _kernel.set_threads(before)
        assert runs[0].shape[1] > 0, "the case must find pairs"
        for got in runs[1:]:                                    # loop-ok: three
            assert np.array_equal(got, runs[0])
