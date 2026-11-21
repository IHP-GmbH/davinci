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
"""``find_polygon_interactions``: which stored polygons interact, found hierarchically.

THE ORACLE IS INDEPENDENT, and it has to be. The thing under test walks
levels and pushes polygons DOWN into cells; asserting it against
anything that shares that idea would be asserting it against itself. So
``_flat_pairs`` below does the opposite: it expands every placement path
in plain python -- a recursion, a quarter-turn table written out, no
davinci transform code -- lays every image in the top cell's frame, and
asks which images touch. Mapping the touching images back to the STORED
polygons they came from is the same question the walk answers, arrived
at with nothing in common.

The one piece it borrows decides whether two flat images touch: KLayout
0.30.9 (``klayout.db.Region.interacting`` of one image against another,
overlap or contact), on a FLAT set with no groups and no hierarchy --
nothing the walk uses. (It used to be the engine's own flat interaction
kernel; KLayout's answer was checked equal to it on every fixture here.)

THE ORACLE IS AN EQUALITY, on every fixture here including the two real
photonics designs. It was not always: a walk that only pushes a cell's
geometry into its own CHILDREN cannot see two subtrees of one parent
whose geometry abuts, and until sibling promotion landed the oracle was
an upper bound -- ``phot_mzi`` 3 of 14, ``phot_heater`` 0 of 3. Both are
now exact, and they are asserted that way, because an equality against
an independently built answer is the strongest statement available and a
containment is what you assert when you cannot make it.
"""

import numpy as np
import pytest

from _interactions130 import recorded_interactions  # noqa: F401


# Quarter-turn table: index by the rotation in units of 90 degrees, get
# the (x, y) of the rotated point as signed picks of (x, y). Written out
# rather than derived, because a table nobody can misread is the point
# of having an oracle at all.
_QUARTER = ((1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0))


def _place(step, xs, ys):
    """One placement applied to points, in plain python.

    Parameters
    ----------
    step : tuple
        ``(angle, mag, mirror, dx, dy)``.
    xs, ys : numpy.ndarray
        Point coordinates.

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        The placed points.

    Notes
    -----
    KLayout's operator order, which is also the engine's: MIRROR at the
    x axis first, then the rotation, then the magnification, then the
    displacement added as integers.
    """
    angle, mag, mirror, dx, dy = step
    ym = -ys if mirror else ys
    a, b, c, d = _QUARTER[int(round(angle / 90.0)) % 4]
    rx, ry = a * xs + b * ym, c * xs + d * ym
    return (np.rint(mag * rx).astype(np.int64) + dx,
            np.rint(mag * ry).astype(np.int64) + dy)


def _steps_of(layout):
    """Every placement, as ``parent cell -> (child cell, step)`` rows.

    Parameters
    ----------
    layout : davinci.layout.Layout
        The opened layout.

    Returns
    -------
    dict
        Parent cell id to a list of ``(child cell, step)``. An AREF is
        expanded here, one entry per lattice site.
    """
    ct = layout.cell_trans_columns()
    out = {}

    def add(par, ref, dx, dy):
        """Record one placement under its parent cell."""
        out.setdefault(int(ct["cell"][par]), []).append(
            (int(ct["cell"][ref]), (float(ct["angle"][ref]),
                                    float(ct["mag"][ref]),
                                    bool(ct["mirror"][ref]), dx, dy)))

    ins = layout.instance_columns()
    for k in range(len(ins["x"])):
        add(ins["parent_cell_trans_id"][k], ins["ref_cell_trans_id"][k],
            int(ins["x"][k]), int(ins["y"][k]))
    arr = layout.array_instance_columns()
    for k in range(len(arr["x"])):
        for j in range(int(arr["rows"][k])):
            for i in range(int(arr["columns"][k])):
                add(arr["parent_cell_trans_id"][k],
                    arr["ref_cell_trans_id"][k],
                    int(arr["x"][k]) + i * int(arr["col_step_x"][k])
                    + j * int(arr["row_step_x"][k]),
                    int(arr["y"][k]) + i * int(arr["col_step_y"][k])
                    + j * int(arr["row_step_y"][k]))
    return out


def _images(layout, layer):
    """Every polygon of every placement path, in the top cell's frame.

    Parameters
    ----------
    layout : davinci.layout.Layout
        The opened layout.
    layer : davinci.layer.Layer
        The polygon layer.

    Returns
    -------
    list of int
        The STORED polygon each image came from.
    numpy.ndarray, numpy.ndarray, numpy.ndarray
        Ragged image vertices and per-image vertex counts.

    Notes
    -----
    A plain recursion over placement paths. Exponential in principle and
    tiny in practice: these fixtures have tens of images, which is what
    makes an oracle affordable.
    """
    ct = layout.cell_trans_columns()
    own = {}
    for pid in range(layer.size):
        cell = int(ct["cell"][int(layer.polygon_array.cell_trans_id[pid])])
        own.setdefault(cell, []).append(pid)
    steps = _steps_of(layout)
    top = int(np.nonzero(np.asarray(
        [n == layout.top_cell for n in _cell_names(layout)]))[0][0])
    src, xs, ys, ns = [], [], [], []

    def go(cell, path):
        """Emit this cell's polygons under ``path``, then recurse."""
        for pid in own.get(cell, []):
            pts = layer.vertices_of(pid)          # (N, 2), not (x, y)
            px = pts[:, 0].astype(np.int64)
            py = pts[:, 1].astype(np.int64)
            for step in reversed(path):
                px, py = _place(step, px, py)
            src.append(pid)
            xs.append(px)
            ys.append(py)
            ns.append(px.size)
        for child, step in steps.get(cell, []):
            go(child, path + [step])

    go(top, [])
    if not src:
        return [], np.zeros(0, np.int64), np.zeros(0, np.int64), \
            np.zeros(0, np.int64)
    return (src, np.concatenate(xs), np.concatenate(ys),
            np.asarray(ns, dtype=np.int64))


def _cell_names(layout):
    """Cell names in cell-id order.

    Parameters
    ----------
    layout : davinci.layout.Layout
        The opened layout.

    Returns
    -------
    list of str
        One name per cell id.
    """
    return list(layout.cells.names)


def _flat_pairs(layout, layer):
    """The oracle: interacting STORED polygon pairs, via the flat images.

    Parameters
    ----------
    layout : davinci.layout.Layout
        The opened layout.
    layer : davinci.layer.Layer
        The polygon layer.

    Returns
    -------
    set of tuple
        ``(lo, hi)`` stored polygon indices.

    Notes
    -----
    Images of ONE stored polygon touching each other are dropped: that
    is one ring seen twice, not two rings meeting, and it is what the
    walk's own "no polygon pairs with itself" rule says too.
    """
    import klayout.db as kdb

    src, xs, ys, ns = _images(layout, layer)
    if not len(src):
        return set()
    images, at = [], 0
    for n in np.asarray(ns).tolist():                 # loop-ok: images
        points = [kdb.Point(int(x), int(y)) for x, y in zip(xs[at:at + n], ys[at:at + n])]
        images.append(kdb.Polygon(points, True))      # raw: the ring as written
        at += n
    boxes = [image.bbox() for image in images]        # loop-ok: images
    out = set()
    for a in range(len(images)):                      # loop-ok: image pairs
        alone = kdb.Region(images[a])
        for b in range(a + 1, len(images)):           # loop-ok: image pairs
            u, v = src[a], src[b]
            if u == v or not boxes[a].touches(boxes[b]):
                continue
            if not alone.interacting(kdb.Region(images[b])).is_empty():
                out.add((min(u, v), max(u, v)))
    return out


def _pairs(layer):
    """The walk's answer, as a set of tuples.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The polygon layer.

    Returns
    -------
    set of tuple
        ``(pid_1, pid_2)``.
    """
    ia = layer.find_polygon_interactions()
    return set(zip(ia.pid_1.tolist(), ia.pid_2.tolist()))


def _by_cell(layout, layer):
    """Stored polygon indices grouped by the name of the cell holding them.

    Parameters
    ----------
    layout : davinci.layout.Layout
        The opened layout.
    layer : davinci.layer.Layer
        The polygon layer.

    Returns
    -------
    dict
        Cell name to a list of stored polygon indices, in stored order.
    """
    ct = layout.cell_trans_columns()
    names = _cell_names(layout)
    out = {}
    for pid in range(layer.size):
        cell = int(ct["cell"][int(layer.polygon_array.cell_trans_id[pid])])
        out.setdefault(names[cell], []).append(pid)
    return out


@pytest.fixture
def nest(opened):
    """The three-level one-layer fixture, opened and read.

    Parameters
    ----------
    opened : callable
        The layout opener.

    Returns
    -------
    tuple
        ``(layout, layer, by_cell)``.
    """
    layout = opened("nest")
    layer = layout.read_layer(5, 0)
    return layout, layer, _by_cell(layout, layer)


class TestTheEmptyState:
    """Nothing is found until something asks."""

    def test_a_fresh_layer_reports_no_pairs(self, nest):
        _, layer, _ = nest
        assert layer.polygon_interactions_array.size == 0

    def test_the_columns_exist_before_the_walk(self, nest):
        """EMPTY, not absent: a caller may read the table before a
        merge has run and must get a table, not an exception."""
        _, layer, _ = nest
        ia = layer.polygon_interactions_array
        assert len(ia) == 0
        assert ia.pid_1.size == 0 and ia.pid_2.size == 0

    def test_the_walk_fills_it(self, nest):
        _, layer, _ = nest
        got = layer.find_polygon_interactions()
        assert got.size > 0
        assert layer.polygon_interactions_array is got

    def test_it_is_cached(self, nest):
        _, layer, _ = nest
        assert layer.find_polygon_interactions() is \
            layer.find_polygon_interactions()

    def test_a_forgotten_layer_refuses(self, nest):
        layout, layer, _ = nest
        layer.find_polygon_interactions()
        layout._forget(layer.layer, layer.datatype, "polygon")
        with pytest.raises(RuntimeError, match="forgotten"):
            _ = layer.polygon_interactions_array

    def test_a_flat_layer_has_no_cells_to_walk(self, nest):
        """A flattened layer's variant column is a placeholder, so its
        rows cannot be attributed to cells -- and they need not be, since
        its interactions are a plain self-interaction."""
        _, layer, _ = nest
        with pytest.raises(TypeError, match="already flat"):
            layer.flatten().find_polygon_interactions()

    def test_a_text_layer_refuses(self, opened):
        labels = opened("labels").read_labels(63, 0)
        with pytest.raises(TypeError, match="not 'polygon'"):
            labels.find_polygon_interactions()


class TestAgainstTheFlatOracle:
    """The walk against a flat expansion written from the other side."""

    def test_nest_matches_exactly(self, nest):
        """``nest`` HAS NO SIBLING INTERACTION, by construction, so the
        walk's answer and the flat projection's are the same set."""
        layout, layer, _ = nest
        assert _pairs(layer) == _flat_pairs(layout, layer)

    def test_nest_finds_five_pairs(self, nest):
        """The number is countable by hand from the fixture: NLEAF with
        the box that reaches it two levels up, NMID with each of the
        three boxes that reach it one level up, and NLEAF again with the
        strip that crosses the lattice."""
        _, layer, _ = nest
        assert len(_pairs(layer)) == 5

    def test_a_push_waits_for_the_level_that_consumes_it(self, opened):
        """A CELL AT TWO DEPTHS. XLEAF is placed directly by XTOP and
        again through XMID, so its level is the LONGER path -- 2 -- and
        the push into the direct placement leaves from level 0.

        The row has to be held for two levels. Handing it to "the next
        level" resolves it at level 1, against a cell that holds no
        geometry at all, and the pair is silently lost. That is the one
        thing this fixture is for, so the pair is asserted by name and
        not only through the oracle.
        """
        layout = opened("skiplev")
        layer = layout.read_layer(5, 0)
        by = _by_cell(layout, layer)
        got = _pairs(layer)
        assert got == {(min(by["XLEAF"][0], by["XTOP"][0]),
                        max(by["XLEAF"][0], by["XTOP"][0]))}
        assert got == _flat_pairs(layout, layer)

    def test_skew_is_within_the_oracle(self, opened):
        """A 30-degree placement rounds; the answer must still be sound.

        Only containment is asserted: an inverse through the authorised
        float can move a boundary point by a dbu, so demanding equality
        here would be demanding that rounding not happen.
        """
        layout = opened("skew")
        layer = layout.read_layer(5, 0)
        got = _pairs(layer)
        assert got <= _flat_pairs(layout, layer)
        assert len(got) == 1


class TestWhatIsFound:
    """Each interaction the fixture was built to produce, by name."""

    def test_a_polygon_reaches_two_levels_down(self, nest):
        """NTOP's first box overlaps NLEAF's, through NMID, which holds
        no geometry anywhere near either of them."""
        _, layer, by = nest
        assert (by["NLEAF"][0], by["NTOP"][0]) in _pairs(layer)

    def test_a_polygon_reaches_one_level_down(self, nest):
        _, layer, by = nest
        assert (by["NMID"][0], by["NTOP"][2]) in _pairs(layer)

    def test_a_partial_overlap_counts(self, nest):
        """NTOP's fourth box crosses NMID's corner rather than sitting
        inside it."""
        _, layer, by = nest
        assert (by["NMID"][0], by["NTOP"][3]) in _pairs(layer)

    def test_a_push_through_a_magnified_placement(self, nest):
        """The box that only reaches NMID through the 2x placement.

        It is the case the inverse magnification exists for: with the
        inverse mag pinned at 1 this polygon lands at twice its size in
        the wrong place and this pair is simply absent.
        """
        _, layer, by = nest
        assert (by["NMID"][0], by["NTOP"][4]) in _pairs(layer)

    def test_a_push_into_a_lattice_site(self, nest):
        """The strip crosses the bottom row of a 4x3 array of NLEAF."""
        _, layer, by = nest
        assert (by["NLEAF"][0], by["NTOP"][5]) in _pairs(layer)

    def test_the_lattice_pair_is_reported_once(self, nest):
        """FOUR SITES, ONE PAIR. The strip meets NLEAF's ring at four
        lattice points, so the walk proves the same pair four times --
        and a pair is a fact about two stored rings, not about how many
        paths prove it."""
        _, layer, by = nest
        pairs = list(zip(*[c.tolist() for c in
                           (layer.find_polygon_interactions().pid_1,
                            layer.find_polygon_interactions().pid_2)]))
        want = (by["NLEAF"][0], by["NTOP"][5])
        assert pairs.count(want) == 1


class TestWhatIsNotFound:
    """The misses, which are as much the answer as the hits."""

    def test_a_distant_polygon_pairs_with_nothing(self, nest):
        """NTOP's second box is 90 mm from everything. If it appears at
        all, the push-down is not pruning."""
        _, layer, by = nest
        far = by["NTOP"][1]
        assert not any(far in p for p in _pairs(layer))

    def test_two_polygons_pushed_into_one_cell_do_not_pair(self, nest):
        """THE FALSE PAIR THE DESIGN EXISTS TO PREVENT.

        Two placements of NMID share ONE stored frame, so NTOP's box 2
        (through the plain placement) and its box 4 (through the
        magnified one) both land in NMID's coordinates -- touching at
        exactly the corner (2500, 500), while being 100 mm apart in the
        design. Recording it would invent an interaction, which is why
        a pair needs an endpoint LOCAL to the level it is found at.
        """
        _, layer, by = nest
        a, b = by["NTOP"][2], by["NTOP"][4]
        assert (min(a, b), max(a, b)) not in _pairs(layer)

    def test_a_polygon_is_not_pushed_into_a_placement_it_misses(self,
                                                                nest):
        """NLEAF is placed four ways inside NMID and the reaching box
        overlaps exactly one of them. Nothing downstream can tell the
        difference -- one stored ring, one pair either way -- so the
        oracle equality above is what carries this, and the count is
        what carries it here."""
        layout, layer, _ = nest
        assert len(_pairs(layer)) == len(_flat_pairs(layout, layer)) == 5

    def test_siblings_that_abut_are_found(self, opened):
        """THE LIMIT THAT WAS CLOSED, pinned so it cannot reopen.

        SA and SB touch along x=1000 in the flat projection. Neither is
        an ancestor of the other, so no PUSH ever brings them into one
        frame -- the pair exists only because sibling promotion compares
        the two subtrees directly.

        THE TRAP THIS FIXTURE SETS. Both rings are stored at exactly
        (0,0)-(1000,1000) in their own cells' frames, so a walk that
        compared stored boxes without regard to cell would find this
        pair for entirely the wrong reason, and would go on finding it
        if the placements were moved a mile apart. The distance test
        below is what separates the two.
        """
        layout = opened("sibs")
        layer = layout.read_layer(5, 0)
        by = _by_cell(layout, layer)
        want = {tuple(sorted((by["SA"][0], by["SB"][0])))}
        assert _flat_pairs(layout, layer) == want
        assert _pairs(layer) == want

    def test_a_sibling_100_mm_away_is_not_paired(self, opened):
        """THE OTHER HALF OF THE SAME FIXTURE.

        SC's ring is stored at exactly the coordinates SA's and SB's are
        stored at, and placed 100 mm from both. It must appear in no
        pair. A promotion that compared subtrees without carrying the
        placement into the comparison would pair all three, and the
        equality above would still pass -- this is what makes it not.
        """
        layout = opened("sibs")
        layer = layout.read_layer(5, 0)
        by = _by_cell(layout, layer)
        assert layer.size == 3
        far = by["SC"][0]
        assert not any(far in p for p in _pairs(layer))


def _hollow_cells(tmp_path):
    """Six placements of a cell whose geometry sits at two far corners.

    HOLLOW holds two 1 x 1 um squares of 5/0, at (0, 0) and at (9, 9)
    um, so its subtree box is 10 x 10 um and EMPTY in the middle. TOP
    places it five times 20 um apart and once more turned 90 degrees,
    and draws one 2 x 2 um box over the empty middle of each placement:
    six rows pushed into HOLLOW whose boxes meet no polygon there.
    Over placement 0 TOP also draws a box overlapping the corner square
    -- the one true pushed pair -- and a triangle whose box meets that
    square's box while the triangle itself stays clear of it.

    Returns
    -------
    str
        The written GDS path.
    """
    import _gdsgen as G

    def square(x0, y0, x1, y1):
        return G.boundary(5, 0, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    hollow = square(0, 0, 1000, 1000) + square(9000, 9000, 10000, 10000)
    places = [G.sref("HOLLOW", k * 20000, 0) for k in range(5)]  # loop-ok: fixture
    places.append(G.sref("HOLLOW", 100000, 0, angle=90))
    middles = [square(k * 20000 + 4000, 4000, k * 20000 + 6000, 6000)
               for k in range(5)]                    # loop-ok: fixture
    # under the turned placement the middle lands at x 94..96 um
    middles.append(square(94000, 4000, 96000, 6000))
    touching = square(500, 500, 3000, 3000)
    # the hypotenuse x + y = 2900 passes the square's corner (1000, 1000)
    # by 900 dbu, while the triangle's box overlaps the square's
    decoy = G.boundary(5, 0, [(900, 2000), (3000, 2000), (3000, -100)])
    cells = (G.structure("HOLLOW", hollow)
             + G.structure("TOP", b"".join(places + middles)
                           + touching + decoy))
    path = str(tmp_path / "hollow_cells.gds")
    with open(path, "wb") as fh:
        fh.write(G.library(cells))
    return path


class TestBoxesFirst:
    """Pushed rows are materialised only where a box meets a box."""

    @pytest.mark.parametrize("route", ("cpp",))
    def test_rows_over_empty_space_are_not_materialised(
            self, tmp_path, monkeypatch, route):
        """THE FILTER RUNS. Eight rows are pushed into HOLLOW -- six over
        its empty middle, the touching box and the decoy over corner
        square 0 -- and only the two whose boxes meet a square's box may
        have their vertices made. Materialising all eight and leaving
        the decision to the exact tier gives the same pairs, so beside
        the oracle the test asserts that the native interaction map
        answered the walk. The decoy is materialised and still pairs with nothing there:
        the exact tier, not the box, decides."""
        import davinci

        from davinci import _kernel

        native = []
        real_native = _kernel.port_p5_interaction_map

        def native_counting(*args, **kwargs):
            result = real_native(*args, **kwargs)
            native.append(result is not None)
            return result

        monkeypatch.setattr(_kernel, "port_p5_interaction_map", native_counting)
        layout = davinci.Layout(_hollow_cells(tmp_path))
        layer = layout.read_layer(5, 0)
        by = _by_cell(layout, layer)
        assert layer.flatness_ratio <= 0.9, \
            "fixture stopped being deep; the walk is no longer tested"
        got = _pairs(layer)
        assert got == _flat_pairs(layout, layer)
        squares = set(by["HOLLOW"])
        assert sum(1 for p in got if squares & set(p)) == 1  # loop-ok: fixture
        assert native == [True]


class TestTheShapeOfTheAnswer:
    """Properties every row has, whatever the design."""

    @pytest.mark.parametrize("name", [
        "nest",
        "skew",
        "hier", "flat", "empty_cell",
        "frac_mag"])
    def test_the_pairs_are_ordered_and_distinct(self, opened, name):
        """``pid_1 < pid_2``, no repeats, and no polygon with itself --
        on every fixture that has a polygon layer at all."""
        layout = opened(name)
        for lay_no, dt in ((5, 0), (8, 0), (1, 0), (12, 0), (7, 0)):
            try:
                layer = layout.read_layer(lay_no, dt)
            except Exception:            # noqa: BLE001 - layer absent
                continue
            if layer.size == 0:
                continue
            ia = layer.find_polygon_interactions()
            a, b = ia.pid_1, ia.pid_2
            assert bool((a < b).all())
            rows = list(zip(a.tolist(), b.tolist()))
            assert len(rows) == len(set(rows))
            assert int(a.max()) < layer.size if a.size else True

    def test_the_columns_are_int64(self, nest):
        _, layer, _ = nest
        ia = layer.find_polygon_interactions()
        assert ia.pid_1.dtype == np.dtype(np.int64)
        assert ia.pid_2.dtype == np.dtype(np.int64)

    def test_the_answer_does_not_depend_on_thread_count(self, opened):
        """R6: the output is the run's, not the machine's.

        Every stage of the walk reduces or joins in parallel, and a
        scatter whose order is the thread schedule would produce a
        DIFFERENT ORDER of the same pairs -- which downstream is a
        different report. One thread against twenty, byte for byte.
        """
        from davinci import _kernel

        want = None
        before = _kernel.max_threads()
        try:
            for n in (1, 20):                           # loop-ok: fixed
                _kernel.set_threads(n)
                layout = opened("nest", top_cell=None)
                layer = layout.read_layer(5, 0)
                ia = layer.find_polygon_interactions()
                got = (ia.pid_1.tolist(), ia.pid_2.tolist())
                if want is None:
                    want = got
                assert got == want, f"{n} threads changed the answer"
                layout._forget(5, 0, "polygon")
        finally:
            _kernel.set_threads(before)

    def test_a_real_design_matches_the_flat_oracle_exactly(self, opened):
        """A tracked photonics design, against the flat oracle.

        EQUALITY, in both directions. Every pair the walk reports is one
        the flat projection agrees with -- a false pair merges two things
        that never touch -- and every pair the flat projection has, the
        walk finds. No fixture written for a test is as good at producing
        an awkward hierarchy as a design somebody shipped.

        THE COUNT IS PINNED so this cannot quietly become vacuous: an
        equality between two empty sets passes and measures nothing.

        IT USED TO BE 3 OF 14. The eleven missing were all sibling
        interactions; photonics abuts components end to end, so the
        geometry that meets is usually in two subtrees of one parent
        rather than in an ancestor and a descendant.
        """
        layout = opened("phot_mzi")
        layer = layout.read_layer(1, 0)
        got, flat = _pairs(layer), _flat_pairs(layout, layer)
        assert len(flat) == 14
        assert got == flat

    def test_a_design_of_nothing_but_siblings(self, opened):
        """``phot_heater``: 17 cells, 5 AREFs, entirely orthogonal.

        EVERY ONE of its interactions is a sibling one, so before
        promotion this design returned an EMPTY table against a flat
        projection with three pairs -- not a shortfall, the whole answer
        missing. It is kept for exactly that: a design where the walk
        alone scores zero is the one that proves promotion is carrying
        the result rather than decorating it.

        THE AREFs MATTER HERE. Five of them, so this is also the fixture
        that exercises promotion across LATTICE placements, where the
        touching pairs are two positions of one array.
        """
        layout = opened("phot_heater")
        layer = layout.read_layer(1, 0)
        assert layer.size == 5
        got, flat = _pairs(layer), _flat_pairs(layout, layer)
        assert len(flat) == 3
        assert got == flat

    def test_a_layer_with_one_polygon_has_no_pairs(self, opened):
        """One ring cannot interact with itself."""
        layout = opened("empty_cell")
        layer = layout.read_layer(12, 0)
        assert layer.size == 1
        assert layer.find_polygon_interactions().size == 0

    def test_a_zero_magnification_placement_is_not_descended_into(
            self, layouts):
        """SINGULAR, so there is no frame to push into.

        A placement magnified by zero collapses its cell to a point:
        the transform has no inverse, and ``invert_transform`` raises on
        one. The walk drops such placements before it gets there, which
        it is entitled to do because a subtree flattened to a point has
        no area for a merge to join. What must NOT happen is the
        exception -- so this asserts the walk completes.
        """
        from davinci.layout import Layout

        if "zero_mag" not in layouts:
            pytest.skip("zero_mag fixture unavailable")
        layout = Layout(layouts["zero_mag"])
        layer = layout.read_layer(9, 0)
        assert layer.find_polygon_interactions().size >= 0

    def test_the_repr_says_how_many(self, nest):
        _, layer, _ = nest
        assert repr(layer.find_polygon_interactions()) == \
            "<InteractionArray pairs=5>"


class TestPromotionRegressions:
    """The ``promo`` fixture: every way promotion has lost a pair.

    Each trap in the fixture reproduces a loss measured on
    ``caravel_1800105a`` before it was fixed (2026-09-07) -- see
    ``_layoutgen._build_promo`` for the mechanics of each. The oracle
    equality is what carries the class; the named assertions below are
    so a reintroduced bug names the trap it sprang rather than only
    shrinking a count.
    """

    @pytest.fixture
    def promo(self, opened):
        """The promotion-regression fixture, opened and read."""
        layout = opened("promo")
        layer = layout.read_layer(5, 0)
        return layout, layer, _by_cell(layout, layer)

    def test_promo_matches_the_flat_oracle_exactly(self, promo):
        """EQUALITY, and the count pinned so it cannot go vacuous."""
        layout, layer, _ = promo
        got, flat = _pairs(layer), _flat_pairs(layout, layer)
        assert len(flat) == 4
        assert got == flat

    def test_a_pair_inside_a_rotated_placement_survives(self, promo):
        """The R180 descent: the child's content is offset from its
        origin, so the variant box and the child-frame box sit in
        different quadrants and a frame-mixed intersection empties the
        task. The pair is asserted by name."""
        _, layer, by = promo
        want = (min(by["PLEAF"][0], by["PNEI"][0]),
                max(by["PLEAF"][0], by["PNEI"][0]))
        assert want in _pairs(layer)

    def test_a_finished_side_still_counts_as_reachable(self, promo):
        """The asymmetric depth: QS emits in round zero and is gone;
        the ring it touches is three levels down the other side. A
        round-local mutual prune cuts the deep side's descent."""
        _, layer, by = promo
        want = (min(by["QC"][0], by["QS"][0]),
                max(by["QC"][0], by["QS"][0]))
        assert want in _pairs(layer)

    def test_a_cross_placement_pair_carries_its_junction(self, promo):
        """JC's two rings meet only ACROSS the two placements, so the
        junction (the top cell) must arrive with the pair -- the
        group's own dominator is JC, below where the contact exists."""
        layout, layer, by = promo
        r1, r2 = by["JC"]
        assert (min(r1, r2), max(r1, r2)) in _pairs(layer)
        lat = layer.lattice_interactions_array
        rows = set(zip(lat.pid_1.tolist(), lat.pid_2.tolist()))
        top = _cell_names(layout).index("PTOP")
        cells = set(lat.cell.tolist())
        assert (min(r1, r2), max(r1, r2)) in rows or \
            (max(r1, r2), min(r1, r2)) in rows
        assert top in cells

    def test_coincident_images_are_recorded(self, promo):
        """ML lands exactly on itself through two variants (R180 and
        R180+mirror): the self-image channel at delta zero. The row
        must appear as a ``(p, p)`` record."""
        _, layer, by = promo
        layer.find_polygon_interactions()
        lat = layer.lattice_interactions_array
        p = by["ML"][0]
        rows = set(zip(lat.pid_1.tolist(), lat.pid_2.tolist()))
        assert (p, p) in rows

    def test_a_rotated_lattice_still_touches_itself(self, promo):
        """AL's elements abut under a 90-degree AREF: the delta offsets
        and the overlap are parent-frame facts and the export works in
        the cell's own frame."""
        _, layer, by = promo
        layer.find_polygon_interactions()
        lat = layer.lattice_interactions_array
        p = by["AL"][0]
        self_rows = [(a, b) for a, b in zip(lat.pid_1.tolist(),
                                            lat.pid_2.tolist())
                     if a == p and b == p]
        assert self_rows
