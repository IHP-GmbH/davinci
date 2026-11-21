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
"""`with_angle` ON A POLYGON, which is a CORNER filter returning pairs.

The decks flag an acute corner with

    non_circular.with_angle(0.0, 87.0)

on a POLYGON layer, and the answer is an edge pair per corner. That is
a different command from the edge filter of the same name: the angle is
the corner's, measured between the incoming edge REVERSED and the
outgoing one, so 180 is a straight continuation, a right-angle convex
corner of a clockwise outline is 90 and a concave one is 270.

The reference still has it in 0.30.9 -- the DRC prose calls the polygon
form deprecated, the generated method accepts a `RBA::Region` and routes
it to `Region#with_angle`, which is `Region::angle_check` and returns
`EdgePairs`.

EVERY NUMBER BELOW IS KLAYOUT 0.30.9'S, taken by running
`reg.with_angle(lo, hi, inverse)` over the same shapes through RBA.
"""

import math

import davinci
import pytest

import _gdsgen


DBU = 1000                      # one nm, the decks' own


def _team_angle_design(path, circles):
    """Write mixed, overlapping polygons and optional drawn circles."""
    rings = []
    for i in range(65):  # loop-ok: fixture
        x = i * 100000
        rings.extend([
            [(x, 0), (x + 20000, 0), (x + 20000, 20000)],
            [(x, 30000), (x + 10000, 30000),
             (x + 10000, 40000), (x, 40000)],
            [(x + 5000, 35000), (x + 15000, 35000),
             (x + 15000, 45000), (x + 5000, 45000)],
        ])
        if circles and i % 7 == 0:
            rings.append([
                (x + 50000 + round(10000 * math.cos(k * math.tau / 64)),
                 50000 + round(10000 * math.sin(k * math.tau / 64)))
                for k in range(64)])  # loop-ok: fixture
    body = b"".join(_gdsgen.boundary(1, 0, r) for r in rings)
    path.write_bytes(_gdsgen.library(_gdsgen.structure("TEAM", body)))


def _team_angle_answers(path, circles):
    """The deck's circle subtraction and angle forms, in stored row order."""
    import numpy as np

    source = davinci.Layout(str(path)).read_layer(1, 0)
    maybe = source.area_ratio(1.270, 1.276).without_holes()
    maybe = maybe.bbox_aspect_ratio(1, 1)
    selected = maybe.select(np.nonzero(np.asarray(maybe.sizes) >= 16)[0])
    assert selected.size == (10 if circles else 0)
    non_circular = source - selected
    answers = []
    for lo, hi in ((0.0, 87.0), (90.0, 90.0001), (0.0, 360.0)):
        result = non_circular.with_angle(lo, hi)
        assert result.size > 0
        pairs = result.edge_pair_array
        answers.append(tuple(np.asarray(getattr(pairs, name)).tobytes()
                             for name in ("a_x1", "a_y1", "a_x2", "a_y2",
                                          "b_x1", "b_y1", "b_x2", "b_y2")))
    # The later deck rules reuse the source after an empty subtraction.
    reused = source - selected if selected else source
    for diagonal in (False, True):
        edges = reused.to_edges().without_angle(0, True)
        if diagonal:
            edges = edges.without_angle(45, True)
        edges = edges.without_angle(90, True).edge_array
        answers.append(tuple(np.asarray(getattr(edges, name)).tobytes()
                             for name in ("x1", "y1", "x2", "y2")))
    return answers


@pytest.mark.parametrize("circles", [False, True])
def test_angle_table_rows_are_identical_across_threads(
        tmp_path, monkeypatch, circles):
    """Circle subtraction and angle scans retain every byte and row order."""
    from davinci import _kernel

    path = tmp_path / "team.gds"
    _team_angle_design(path, circles)
    before = _kernel.max_threads()
    try:
        answers = []
        for threads in (1, 2, 4, 12):  # loop-ok: four team sizes
            monkeypatch.setattr(davinci.settings, "threads", threads)
            _kernel.set_threads(threads)
            answers.append(_team_angle_answers(path, circles))
            assert _kernel.max_threads() == threads
        assert all(answer == answers[0] for answer in answers[1:])
    finally:
        _kernel.set_threads(before)


def test_a_large_last_polygon_joins_the_first_stage(tmp_path, monkeypatch):
    """100 small squares, then one 8,000-vertex sawtooth: at 16 threads the
    first stage's share (8,400 / 16 = 525 vertices) is not reached by the
    squares, so the stage takes the sawtooth too and holds the whole answer;
    the corners and their order are the single thread's."""
    import numpy as np

    from davinci import _kernel

    rings = [[(x, 0), (x + 1000, 0), (x + 1000, 1000), (x, 1000)]
             for x in range(0, 200000, 2000)]  # loop-ok: fixture
    teeth = [(400000 - 10 * k, 3000 if k % 2 == 0 else 2100) for k in range(7998)]  # loop-ok: fixture
    rings.append([(320000, 2000), (400000, 2000)] + teeth)
    path = tmp_path / "stage.gds"
    path.write_bytes(_gdsgen.library(_gdsgen.structure(
        "STAGE", b"".join(_gdsgen.boundary(1, 0, r) for r in rings))))
    before = _kernel.max_threads()
    try:
        answers = []
        for threads in (1, 16):  # loop-ok: two team sizes
            monkeypatch.setattr(davinci.settings, "threads", threads)
            _kernel.set_threads(threads)
            layer = davinci.Layout(str(path)).read_layer(1, 0)
            pairs = layer.with_angle(0.0, 87.0).edge_pair_array
            answers.append(tuple(np.asarray(getattr(pairs, name)).tobytes()
                                 for name in ("a_x1", "a_y1", "a_x2", "a_y2",
                                              "b_x1", "b_y1", "b_x2", "b_y2")))
        assert len(answers[0][0]) > 0
        assert answers[1] == answers[0]
    finally:
        _kernel.set_threads(before)


def _wedge(ox, degrees, arm=20.0):
    """An isoceles-free wedge whose apex angle is ``degrees``.

    Parameters
    ----------
    ox : float
        Left corner's x, in microns.
    degrees : float
        The apex angle at ``(ox, 0)``.
    arm : float, optional
        Both arms' length, in microns.

    Returns
    -------
    list of tuple
        Three ``(x, y)`` pairs at ``DBU`` resolution.
    """
    return [(round(DBU * ox), 0),
            (round(DBU * (ox + arm)), 0),
            (round(DBU * (ox + arm * math.cos(math.radians(degrees)))),
             round(DBU * arm * math.sin(math.radians(degrees))))]


@pytest.fixture
def corners(tmp_path):
    """A layer of shapes with known corner angles.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    davinci.layer.Layer
        Layer 1/0: a rectangle (four 90s), an L (five 90s and a 270),
        a right triangle (two 45s and a 90), and three wedges whose
        apex brackets 87 degrees.
    """
    rings = [
        [(0, 0), (10000, 0), (10000, 6000), (0, 6000)],
        [(20000, 0), (32000, 0), (32000, 6000),
         (26000, 6000), (26000, 12000), (20000, 12000)],
        [(40000, 0), (50000, 0), (50000, 10000)],
        _wedge(60.0, 86.0), _wedge(90.0, 87.0), _wedge(120.0, 88.0),
    ]
    body = b"".join(_gdsgen.boundary(1, 0, r) for r in rings)
    path = tmp_path / "corners.gds"
    path.write_bytes(_gdsgen.library(_gdsgen.structure("CORNERS", body)))
    return davinci.Layout(str(path)).read_layer(1, 0)


class TestTheCornerAngle:
    """The convention, against KLayout's own counts."""

    def test_every_corner_is_in_the_full_circle(self, corners):
        """KLayout: 22 corners -- 4 + 6 + 3 + 3 x 3."""
        assert corners.with_angle(0.0, 360.0).size == 22

    def test_a_right_angle_convex_corner_reads_ninety(self, corners):
        """KLayout: 10 -- the rectangle's 4, the L's 5, the triangle's 1."""
        assert corners.with_angle(90.0, 90.1).size == 10

    def test_a_concave_corner_reads_two_seventy(self, corners):
        """KLayout: 1 -- the L's inner corner, and nothing else."""
        assert corners.with_angle(269.0, 271.0).size == 1

    def test_the_halves_partition_the_circle(self, corners):
        """No corner here is exactly 180, so the two halves are all of
        them: KLayout 21 below and 1 above."""
        low = corners.with_angle(0.0, 180.0).size
        high = corners.with_angle(180.0, 360.0).size
        assert (low, high) == (21, 1)
        assert low + high == corners.with_angle(0.0, 360.0).size


class TestTheAcuteRule:
    """`with_angle(0, 87)`, which is the rule three PDK decks write."""

    def test_the_acute_window(self, corners):
        """KLayout: 10. The triangle's two 45s, and eight of the nine
        wedge corners -- every wedge's two base corners plus the apex
        of the 86 and 87 ones. The 88 wedge's apex is not below 87."""
        assert corners.with_angle(0.0, 87.0).size == 10

    def test_the_window_is_half_open_at_the_top(self, corners):
        """KLayout: 10 at 87.5 and 11 at 88.5, so the 88 wedge's apex
        is what the widening takes -- and taking it ALONE is a window
        that starts at 87."""
        assert corners.with_angle(0.0, 87.5).size == 10
        assert corners.with_angle(0.0, 88.5).size == 11
        assert corners.with_angle(87.0, 88.5).size == 1

    def test_the_lower_bound_admits_everything_below_it(self, corners):
        """`cos_a > 1 + 1e-10` holds for no corner, so a lower bound of
        zero excludes none -- the reference's own saturating case, and
        KLayout answers 10 for a bound of -5 as well."""
        assert corners.with_angle(-5.0, 87.0).size == 10


class TestTheAnswerShape:
    """An edge PAIR per corner, incoming edge first."""

    def test_the_pair_shares_the_corner(self, corners):
        """The first edge ENDS at the corner and the second BEGINS
        there, which is what makes the pair reportable."""
        pairs = corners.with_angle(90.0, 90.1).edge_pair_array
        assert pairs.size == 10
        assert (pairs.a_x2 == pairs.b_x1).all()
        assert (pairs.a_y2 == pairs.b_y1).all()

    def test_the_single_angle_form_is_a_sliver(self, corners):
        """`angle_check1` answers `with_angle(a)` as `[a, a + 1e-4)`.
        KLayout: 10 at 90, 2 at 45, 1 at 270."""
        assert corners.with_angle(90.0).size == 10
        assert corners.with_angle(45.0).size == 2
        assert corners.with_angle(270.0).size == 1


class TestTheComplement:
    """`without_angle` on a polygon is the complement over CORNERS."""

    def test_the_two_halves_add_up(self, corners):
        """KLayout: 10 and 12, and 22 together."""
        assert corners.with_angle(0.0, 87.0).size == 10
        assert corners.without_angle(0.0, 87.0).size == 12

    def test_the_full_circle_leaves_nothing_out(self, corners):
        assert corners.without_angle(0.0, 360.0).size == 0


class TestAgainstCorners:
    """The same test `corners` makes, at ``turn + 180``."""

    @pytest.mark.parametrize("turn", [-135.0, -90.0, -45.0, 0.0, 45.0,
                                      90.0, 135.0])
    def test_the_two_commands_select_the_same_corners(self, corners, turn):
        """`corners` merges its markers and this does not, so the counts
        are compared as SETS of coordinates rather than as sizes."""
        pairs = corners.with_angle(turn + 180.0).edge_pair_array
        here = {(int(pairs.a_x2[i]), int(pairs.a_y2[i]))
                for i in range(pairs.size)}
        marks = corners.corners(turn)
        x, y, sizes, _ = marks.row_vertices()
        off, centres = 0, set()
        for n in [int(v) for v in sizes]:              # loop-ok: args
            xs = [int(v) for v in x[off:off + n]]
            ys = [int(v) for v in y[off:off + n]]
            off += n
            centres.add(((min(xs) + max(xs)) // 2,
                         (min(ys) + max(ys)) // 2))
        assert here == centres


class TestTheRefusals:
    """What the reference refuses on a Region receiver."""

    def test_absolute_is_refused(self, corners):
        """The reference raises *"'absolute' keyword is only available
        for edge or edge pair layers"* for a Region."""
        with pytest.raises(TypeError, match="EDGE option"):
            corners.with_angle(87.0, True)

    def test_a_family_word_is_refused(self, corners):
        with pytest.raises(TypeError, match="EDGE option"):
            corners.with_angle("ortho")

    def test_the_arity_is_one_or_two(self, corners):
        with pytest.raises(TypeError, match="one angle or two"):
            corners.with_angle(0.0, 87.0, 90.0)

    def test_the_dispatch_is_on_the_receiver(self, corners):
        """The same name, two commands: the polygon form answers with
        PAIRS and the edge form with a reference over edge rows."""
        assert corners.with_angle(0.0, 87.0).lay_type == "edge_pair"
        assert corners.to_edges().with_angle(0).lay_type == "edge_ref"


def _written(tmp_path, name, polygons):
    """Write polygons to a GDS; return davinci's layer and the region.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    polygons : list of tuple
        ``(hull, holes)`` point lists, in dbu.

    Returns
    -------
    tuple
        ``(layer, region)`` -- davinci's layer read back from the file,
        and the same shapes as a KLayout region.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    lay = layout.layer(1, 0)
    top = layout.create_cell("TOP")
    region = kdb.Region()
    for hull, holes in polygons:
        poly = kdb.Polygon([kdb.Point(*p) for p in hull])
        for hole in holes:
            poly.insert_hole([kdb.Point(*p) for p in hole])
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _agree(layer, region, *window):
    """davinci's count and KLayout's, for one window, in that order.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    region : klayout.db.Region
        The same shapes for the reference.
    *window : float
        One angle -- the sliver form -- or two.

    Returns
    -------
    tuple of int
        ``(davinci, klayout)``.
    """
    lo = window[0]
    hi = lo + 1e-4 if len(window) == 1 else window[1]
    return layer.with_angle(*window).size, region.with_angle(lo, hi, False).count()


class TestTheDegenerateCases:
    """The cases the brief names, each measured against the reference
    IN PROCESS rather than transcribed: an empty receiver, a corner at
    exactly 90 degrees under a window that starts or ends there, a
    hole's corners, a collinear vertex, a merge seam, and a receiver
    whose rows overlap.
    """

    def test_an_empty_receiver_answers_nothing(self, tmp_path):
        layer, region = _written(tmp_path, "empty", [])
        for window in ((0.0, 360.0), (0.0, 87.0), (90.0,)):  # loop-ok: fixed
            assert _agree(layer, region, *window) == (0, 0)
        assert layer.without_angle(0.0, 87.0).size == 0

    def test_a_corner_at_exactly_ninety(self, tmp_path):
        """The window is half-open: ``[90, 90)`` is empty, ``[89, 91)``
        and the sliver ``with_angle(90)`` take the rectangle's four,
        and ``[0, 90)`` takes none of them."""
        layer, region = _written(tmp_path, "box",
                                 [(_rect(0, 0, 10 * DBU, 6 * DBU), [])])
        assert _agree(layer, region, 90.0, 90.0) == (0, 0)
        assert _agree(layer, region, 89.0, 91.0) == (4, 4)
        assert _agree(layer, region, 90.0) == (4, 4)
        assert _agree(layer, region, 0.0, 90.0) == (0, 0)
        assert _agree(layer, region, 90.0, 90.5) == (4, 4)

    def test_a_hole_reads_concave_from_the_material(self, tmp_path):
        """A square hole's four corners are 270, the outer's four are
        90, and the foot of the hole's cut line -- a straight joint on
        the outer ring in this engine's stored form -- is NOT a ninth
        corner: the reference has eight."""
        layer, region = _written(
            tmp_path, "hole", [(_rect(0, 0, 20 * DBU, 20 * DBU),
                                [_rect(5 * DBU, 5 * DBU, 15 * DBU,
                                       15 * DBU)])])
        assert _agree(layer, region, 0.0, 360.0) == (8, 8)
        assert _agree(layer, region, 90.0) == (4, 4)
        assert _agree(layer, region, 270.0) == (4, 4)
        assert _agree(layer, region, 180.0) == (0, 0)
        assert _agree(layer, region, 180.0, 360.0) == (4, 4)
        assert layer.without_angle(0.0, 87.0).size == \
            region.with_angle(0.0, 87.0, True).count() == 8

    def test_a_triangular_hole_has_no_acute_corner(self, tmp_path):
        """Every corner of a hole is reflex from the material's side,
        so a hole with a 22-degree tip has NO acute corner -- the
        reference reports its three at 338 and the rule stays quiet."""
        layer, region = _written(
            tmp_path, "trihole", [(_rect(0, 0, 20 * DBU, 20 * DBU),
                                   [[(5 * DBU, 5 * DBU), (15 * DBU, 5 * DBU),
                                     (10 * DBU, 7 * DBU)]])])
        assert _agree(layer, region, 0.0, 87.0) == (0, 0)
        assert _agree(layer, region, 180.0, 360.0) == (3, 3)
        assert _agree(layer, region, 0.0, 360.0) == (7, 7)

    def test_a_collinear_vertex_is_not_a_corner(self, tmp_path):
        layer, region = _written(
            tmp_path, "collinear",
            [([(0, 0), (10 * DBU, 0), (10 * DBU, 6 * DBU), (5 * DBU, 6 * DBU),
               (0, 6 * DBU)], [])])
        assert _agree(layer, region, 0.0, 360.0) == (4, 4)
        assert _agree(layer, region, 180.0) == (0, 0)
        assert layer.without_angle(0.0, 87.0).size == 4

    def test_a_merge_seam_is_not_a_corner(self, tmp_path):
        """Two abutting boxes merge into one rectangle whose stored
        outline keeps the two seam joints; the reference, which
        compresses, has four corners, and so does this."""
        layer, region = _written(
            tmp_path, "abut", [(_rect(0, 0, 10 * DBU, 10 * DBU), []),
                               (_rect(10 * DBU, 0, 20 * DBU, 10 * DBU), [])])
        assert _agree(layer, region, 0.0, 360.0) == (4, 4)
        assert _agree(layer, region, 180.0) == (0, 0)
        assert _agree(layer, region, 180.0, 360.0) == (0, 0)
        assert layer.without_angle(0.0, 87.0).size == 4

    def test_overlapping_rows_are_merged_first(self, tmp_path):
        """Two overlapping squares are one L-ish octagon after the
        merge: six convex corners and two concave, the reference's."""
        layer, region = _written(
            tmp_path, "overlap", [(_rect(0, 0, 10 * DBU, 10 * DBU), []),
                                  (_rect(5 * DBU, 5 * DBU, 15 * DBU,
                                         15 * DBU), [])])
        assert _agree(layer, region, 0.0, 360.0) == (8, 8)
        assert _agree(layer, region, 90.0) == (6, 6)
        assert _agree(layer, region, 270.0) == (2, 2)

    def test_a_corner_just_under_the_limit(self, tmp_path):
        """A right triangle whose base angle is 86.998 degrees -- the
        nearest the integer grid comes to 87 on a 20 um base -- is
        below the limit; its apex is 3 degrees and its third corner 90.
        The reference agrees on both counts."""
        layer, region = _written(
            tmp_path, "near87",
            [([(0, 0), (20 * DBU, 0), (20 * DBU, 381440)], [])])
        assert _agree(layer, region, 0.0, 87.0) == (2, 2)
        assert _agree(layer, region, 87.0, 91.0) == (1, 1)
        assert layer.without_angle(0.0, 87.0).size == \
            region.with_angle(0.0, 87.0, True).count() == 1


class TestTheTwoConventionsBridge:
    """One holed fixture, both corner spellings, both oracles.

    Two phantom defects were manufactured in one session by asking the
    two corner surfaces the same question in each other's convention:
    ``with_angle`` speaks the interior 0..360 (a hole's corner is 270)
    and ``corners`` speaks the turn's (-180, 180] (the same corner is
    -90). This class states the bridge as one test so the next
    cross-convention probe fails HERE, by name, instead of reading a
    vacuous zero as a missing feature.
    """

    def test_the_bridge_on_a_holed_plate(self, tmp_path):
        """with_angle(270) rows == corners(-90) markers == both
        KLayout counterparts, on the plain square donut.

        The KLayout ``with_angle`` calls pass ``inverse`` EXPLICITLY:
        its two-argument form silently binds the window's upper bound
        as the inverse flag and answers every window with every corner
        -- the documented filter-overload trap, measured returning 8
        for the impossible window (91, 269). Never call it with two
        arguments.
        """
        layer, region = _written(
            tmp_path, "bridge", [(_rect(0, 0, 20 * DBU, 20 * DBU),
                                  [_rect(5 * DBU, 5 * DBU, 15 * DBU,
                                         15 * DBU)])])
        reflex = layer.with_angle(270.0)
        assert reflex.size == 4
        assert region.with_angle(270.0, False).count() == 4
        assert region.with_angle(269.0, 271.0, False).count() == 4
        markers = layer.corners(-90.0)
        assert markers.size == 4
        assert region.corners(-90.0, -90.0).count() == 4
        # the same four corners under both spellings: identical marker
        # positions, read as the corner vertices
        got = {(int(x), int(y)) for x, y in zip(
            reflex.edge_pair_array.a_x2.tolist(),
            reflex.edge_pair_array.a_y2.tolist())}
        want = {(5 * DBU, 5 * DBU), (5 * DBU, 15 * DBU),
                (15 * DBU, 5 * DBU), (15 * DBU, 15 * DBU)}
        assert got == want
        # and the convention really is a convention: the same window
        # asked in the wrong spelling sees only the outer corners
        assert layer.with_angle(0.0, 180.0).size == 4      # outer only
        assert region.with_angle(0.0, 180.0, False).count() == 4
