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
"""The rectangle error filter -- ``one_side_allowed`` and kin on the two-layer checks.

The IHP endcap rules (``V4.c1``, ``M5.c1``) say a via at a metal corner
must have at least one side treated as an endcap, and the other sides
may sit at the plain enclosure. The reference states that as
``enclosed(metal, projection, whole_edges, one_side_allowed,
two_opposite_sides_allowed) < 0.05``: a box via whose under-endcap
sides are one side alone, or two opposite sides, is waived; two
adjacent sides are a corner and reported.

EVERY ANSWER HERE IS THE REFERENCE'S, taken from KLayout in process on
the same shapes and compared as the set of marker edge pairs, not as a
count. The sixteen side patterns of a box under every mode are the
truth table; the rest are the measured edges of the semantics -- a
partial marker counts for no side and survives, a subject that is not
a box is never filtered, the waiver is per polygon, and the negative
output is filtered like the positive one.
"""

import itertools

import klayout.db as kdb
import pytest

import davinci
from davinci import (euclidean, four_sides_allowed, negative,
                     one_side_allowed, projection, three_sides_allowed,
                     two_connected_sides_allowed, two_opposite_sides_allowed,
                     two_sides_allowed, whole_edges)

R = kdb.Region
VIA = 190                      # dbu: the V4.a via
OK, BAD, RULE = 100, 30, 50    # enclosures, and the endcap rule, in dbu
SIDES = "LBRT"
#: The reference's enum per mode name.
MODES = {"one_side_allowed": R.OneSideAllowed,
         "two_sides_allowed": R.TwoSidesAllowed,
         "two_connected_sides_allowed": R.TwoConnectedSidesAllowed,
         "two_opposite_sides_allowed": R.TwoOppositeSidesAllowed,
         "three_sides_allowed": R.ThreeSidesAllowed,
         "four_sides_allowed": R.FourSidesAllowed}
MARKERS = {"one_side_allowed": one_side_allowed,
           "two_sides_allowed": two_sides_allowed,
           "two_connected_sides_allowed": two_connected_sides_allowed,
           "two_opposite_sides_allowed": two_opposite_sides_allowed,
           "three_sides_allowed": three_sides_allowed,
           "four_sides_allowed": four_sides_allowed}
#: The deck's own combination, for the endcap rules.
DECK = ("one_side_allowed", "two_opposite_sides_allowed")
PATTERNS = list(itertools.product([False, True], repeat=4))


def _kl_filter(names):
    """The reference's filter value for one or more mode names.

    Parameters
    ----------
    names : tuple of str
        Mode names, combined as the reference's enum combines.

    Returns
    -------
    klayout.db.Region.RectFilter
        The enum value.
    """
    value = 0
    for name in names:                               # loop-ok: args
        value |= int(MODES[name])
    return R.RectFilter(value)


def _box(x0, y0, x1, y1):
    """A rectangle's corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _pattern_shapes(under, x0):
    """One via and its metal, under-enclosed on the sides ``under`` names.

    Parameters
    ----------
    under : tuple of bool
        Left, bottom, right, top: whether that side is under the rule.
    x0 : int
        Where the via's left edge sits, in dbu.

    Returns
    -------
    tuple of list
        ``(via, metal)`` corner lists.
    """
    e_l, e_b, e_r, e_t = [BAD if u else OK for u in under]
    via = _box(x0, 0, x0 + VIA, VIA)
    metal = _box(x0 - e_l, -e_b, x0 + VIA + e_r, VIA + e_t)
    return via, metal


def _written(tmp_path, name, layers):
    """Write polygons to a GDS; return davinci's merged layers and the regions.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    layers : dict
        ``{layer number: [corner lists]}``.

    Returns
    -------
    tuple of dict
        ``(davinci layers, klayout regions)``, both by layer number;
        the davinci layers are merged, as a deck merges its inputs.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    regions = {}
    for number, polygons in layers.items():          # loop-ok: fixtures
        lay = layout.layer(number, 0)
        region = R()
        for points in polygons:                      # loop-ok: fixtures
            poly = kdb.Polygon([kdb.Point(*p) for p in points])
            top.shapes(lay).insert(poly)
            region.insert(poly)
        regions[number] = region
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    opened = davinci.Layout(path)
    got = {n: opened.read_layer(n, 0).merged() for n in layers}
    return got, regions


def _pairs(layer):
    """A davinci edge-pair layer as a set of ``(first, second)`` edges."""
    a = layer.edge_pair_array
    return {((int(a.a_x1[i]), int(a.a_y1[i]), int(a.a_x2[i]), int(a.a_y2[i])),
             (int(a.b_x1[i]), int(a.b_y1[i]), int(a.b_x2[i]), int(a.b_y2[i])))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_pairs(pairs):
    """A KLayout ``EdgePairs`` as the same set."""
    return {((p.first.x1, p.first.y1, p.first.x2, p.first.y2),
             (p.second.x1, p.second.y1, p.second.x2, p.second.y2))
            for p in pairs.each()}                   # loop-ok: rows


@pytest.fixture(scope="module")
def sixteen(tmp_path_factory):
    """The sixteen side patterns of one via, five microns apart."""
    root = tmp_path_factory.mktemp("rect16")
    vias, metals = [], []
    for k, under in enumerate(PATTERNS):             # loop-ok: fixtures
        via, metal = _pattern_shapes(under, k * 5000)
        vias.append(via)
        metals.append(metal)
    return _written(root, "sixteen", {1: vias, 2: metals})


def _by_pattern(pairs):
    """How many markers each of the sixteen patterns received."""
    counts = [0] * len(PATTERNS)
    for first, _second in pairs:                     # loop-ok: rows
        counts[(min(first[0], first[2]) + 1000) // 5000] += 1
    return counts


class TestTheTruthTable:
    """Sixteen side patterns, every mode, against the reference."""

    @pytest.mark.parametrize("names", [(m,) for m in MODES] + [DECK],
                             ids=lambda n: "+".join(n))
    def test_enclosed_matches_the_reference(self, sixteen, names):
        """The marker set under each mode is the reference's, whole edges."""
        layers, regions = sixteen
        got = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                 *[MARKERS[n] for n in names])
        want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                         metrics=R.Projection,
                                         rect_filter=_kl_filter(names))
        assert _pairs(got) == _kl_pairs(want)

    def test_the_deck_combination_reads_as_the_rule_says(self, sixteen):
        """One side alone or two opposite sides waived; a corner reported."""
        layers, _regions = sixteen
        got = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                 rect_filter=DECK)
        counts = _by_pattern(_pairs(got))
        for under, n in zip(PATTERNS, counts):       # loop-ok: fixtures
            bad = sum(under)
            opposite = under == (True, False, True, False) or \
                under == (False, True, False, True)
            waived = bad == 1 or opposite
            assert n == (0 if waived else bad), (under, n)

    def test_without_whole_edges_a_full_side_still_counts(self, sixteen):
        """The euclidean near part of a wholly under-enclosed side IS the side."""
        layers, regions = sixteen
        got = layers[1].enclosed(layers[2], 0.05, euclidean,
                                 rect_filter=DECK)
        want = regions[1].enclosed_check(regions[2], RULE, whole_edges=False,
                                         metrics=R.Euclidian,
                                         rect_filter=_kl_filter(DECK))
        assert _pairs(got) == _kl_pairs(want)
        assert got.size == want.count() == 24


class TestTheEdgesOfTheSemantics:
    """What the reference does beyond the table, measured and matched."""

    def test_a_partial_marker_counts_for_no_side_and_survives(self, tmp_path):
        """A notch under part of the bottom side is not a bottom-side error."""
        via = _box(0, 0, VIA, VIA)
        metal = [_box(-BAD, -OK, VIA + OK, VIA + OK)]
        layers, regions = _written(tmp_path, "notch", {1: [via], 2: metal,
                                                       3: [_box(50, -OK, 80, -BAD)]})
        metal_l, metal_r = layers[2] - layers[3], regions[2] - regions[3]
        got = layers[1].enclosed(metal_l, 0.05, euclidean, one_side_allowed)
        want = regions[1].enclosed_check(metal_r, RULE, whole_edges=False,
                                         metrics=R.Euclidian,
                                         rect_filter=R.OneSideAllowed)
        assert _pairs(got) == _kl_pairs(want)
        # the left side's whole marker is waived; the partial one stays
        assert [f for f, _ in _pairs(got)] == [(120, 0, 10, 0)]

    def test_whole_edges_makes_the_partial_side_count(self, tmp_path):
        """The same notch under ``whole_edges`` is a second, adjacent side."""
        via = _box(0, 0, VIA, VIA)
        metal = [_box(-BAD, -OK, VIA + OK, VIA + OK)]
        layers, regions = _written(tmp_path, "notchw", {1: [via], 2: metal,
                                                        3: [_box(50, -OK, 80, -BAD)]})
        metal_l, metal_r = layers[2] - layers[3], regions[2] - regions[3]
        for names in (("one_side_allowed",),
                      ("two_connected_sides_allowed",)):  # loop-ok: fixtures
            got = layers[1].enclosed(metal_l, 0.05, euclidean, whole_edges,
                                     rect_filter=names)
            want = regions[1].enclosed_check(metal_r, RULE, whole_edges=True,
                                             metrics=R.Euclidian,
                                             rect_filter=_kl_filter(names))
            assert _pairs(got) == _kl_pairs(want)
        assert got.size == 0

    def test_a_subject_that_is_not_a_box_is_never_filtered(self, tmp_path):
        """An L and a rhombus keep every marker under every mode."""
        ell = [(0, 0), (300, 0), (300, 150), (150, 150), (150, 300), (0, 300)]
        rhombus = [(1100, 0), (1200, 100), (1100, 200), (1000, 100)]
        metal = [_box(-BAD, -BAD, 330, 330), _box(980, -20, 1220, 220)]
        layers, regions = _written(tmp_path, "notbox",
                                   {1: [ell, rhombus], 2: metal})
        for name in MODES:                           # loop-ok: fixtures
            got = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                     MARKERS[name])
            want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                             metrics=R.Projection,
                                             rect_filter=MODES[name])
            assert _pairs(got) == _kl_pairs(want)
            assert got.size == 12

    def test_the_waiver_is_per_polygon(self, tmp_path):
        """Via A with one bad side and via B with a corner are judged apart."""
        vias = [_box(0, 0, VIA, VIA), _box(1000, 0, 1000 + VIA, VIA)]
        metal = [_box(-BAD, -OK, VIA + OK, VIA + OK),
                 _box(1000 - BAD, -BAD, 1000 + VIA + OK, VIA + OK)]
        layers, regions = _written(tmp_path, "two", {1: vias, 2: metal})
        got = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                 one_side_allowed)
        want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                         metrics=R.Projection,
                                         rect_filter=R.OneSideAllowed)
        assert _pairs(got) == _kl_pairs(want)
        assert {f[0] >= 1000 for f, _ in _pairs(got)} == {True}
        got = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                 two_connected_sides_allowed)
        assert {f[0] >= 1000 for f, _ in _pairs(got)} == {False}

    def test_the_negative_output_is_filtered_too(self, tmp_path):
        """The untouched sides are the pairs the filter then reads."""
        via = _box(0, 0, VIA, VIA)
        metal = [_box(-BAD, -OK, VIA + OK, VIA + OK)]
        layers, regions = _written(tmp_path, "neg", {1: [via], 2: metal})
        for name in ("one_side_allowed",
                     "three_sides_allowed"):         # loop-ok: fixtures
            got = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                     negative, MARKERS[name])
            want = regions[1].enclosed_check(regions[2], RULE, whole_edges=True,
                                             metrics=R.Projection,
                                             rect_filter=MODES[name],
                                             negative=True)
            assert _pairs(got) == _kl_pairs(want)
        assert got.size == 0


class TestTheOtherTwoLayerChecks:
    """The same machine under ``enclosing``, ``separation`` and ``overlap``."""

    def test_enclosing(self, tmp_path):
        """The metal box is the subject; its under-enclosing sides are counted."""
        via = _box(0, 0, VIA, VIA)
        metals = [_box(-BAD, -OK, VIA + OK, VIA + OK),
                  _box(1000 - BAD, -BAD, 1000 + VIA + OK, VIA + OK)]
        vias = [via, _box(1000, 0, 1000 + VIA, VIA)]
        layers, regions = _written(tmp_path, "encl", {1: vias, 2: metals})
        for names in (("one_side_allowed",), DECK,
                      ("two_connected_sides_allowed",)):  # loop-ok: fixtures
            got = layers[2].enclosing(layers[1], 0.05, projection, whole_edges,
                                      rect_filter=names)
            want = regions[2].enclosing_check(regions[1], RULE, whole_edges=True,
                                              metrics=R.Projection,
                                              rect_filter=_kl_filter(names))
            assert _pairs(got) == _kl_pairs(want)

    def test_separation(self, tmp_path):
        """Intruders on one side, then on two opposite sides."""
        box = _box(0, 0, VIA, VIA)
        others = [_box(-130, 0, -BAD, VIA), _box(VIA + BAD, 0, VIA + 130, VIA),
                  _box(1000 - 130, 0, 1000 - BAD, VIA)]
        subjects = [box, _box(1000, 0, 1000 + VIA, VIA)]
        layers, regions = _written(tmp_path, "sep", {1: subjects, 2: others})
        for names in (("one_side_allowed",), ("two_opposite_sides_allowed",),
                      DECK):                         # loop-ok: fixtures
            got = layers[1].separation(layers[2], 0.05, projection, whole_edges,
                                       rect_filter=names)
            want = regions[1].separation_check(regions[2], RULE,
                                               whole_edges=True,
                                               metrics=R.Projection,
                                               rect_filter=_kl_filter(names))
            assert _pairs(got) == _kl_pairs(want)
        assert got.size == 0

    def test_overlap(self, tmp_path):
        """A box overlapped by the other layer by less than the rule on one side."""
        box = _box(0, 0, VIA, VIA)
        other = [_box(-100, -100, BAD, VIA + 100)]
        layers, regions = _written(tmp_path, "ovl", {1: [box], 2: other})
        for names in (("one_side_allowed",),
                      ("two_connected_sides_allowed",)):  # loop-ok: fixtures
            got = layers[1].overlap(layers[2], 0.05, projection, whole_edges,
                                    rect_filter=names)
            want = regions[1].overlap_check(regions[2], RULE, whole_edges=True,
                                            metrics=R.Projection,
                                            rect_filter=_kl_filter(names))
            assert _pairs(got) == _kl_pairs(want)
        assert got.size == 1


class TestTheSpellings:
    """The deck's keyword, the reference's markers, and the expression form."""

    def test_keyword_and_markers_are_one_call(self, sixteen):
        """``rect_filter=("a", "b")`` is ``a, b`` is ``rect_filter=[marker, marker]``."""
        layers, _regions = sixteen
        by_keyword = layers[1].enclosed(layers[2], 0.05, projection,
                                        whole_edges, rect_filter=DECK)
        by_marker = layers[1].enclosed(layers[2], 0.05, projection,
                                       whole_edges, one_side_allowed,
                                       two_opposite_sides_allowed)
        mixed = layers[1].enclosed(layers[2], 0.05, metric=davinci.projection,
                                   whole_edges=True,
                                   rect_filter=[one_side_allowed,
                                                "two_opposite_sides_allowed"])
        assert _pairs(by_keyword) == _pairs(by_marker) == _pairs(mixed)
        assert by_keyword.size == 24

    def test_the_expression_form_takes_the_filter(self, sixteen):
        """The reference's ``drc(enclosed(...) < 0.05)`` spelling."""
        layers, _regions = sixteen
        plain = layers[1].enclosed(layers[2], 0.05, projection, whole_edges,
                                   rect_filter=DECK)
        expr = layers[1].drc(davinci.enclosed(layers[2], projection, whole_edges,
                                              one_side_allowed,
                                              two_opposite_sides_allowed)
                             < 0.05)
        assert _pairs(expr) == _pairs(plain)

    def test_an_unknown_mode_is_refused(self, sixteen):
        """A misspelt mode names the six that exist."""
        layers, _regions = sixteen
        with pytest.raises(TypeError, match="one_side_allowed"):
            layers[1].enclosed(layers[2], 0.05, rect_filter="one_side")

    def test_the_repr_is_the_deck_spelling(self):
        """The marker prints as a deck would write it."""
        assert repr(two_opposite_sides_allowed) == \
            "davinci.two_opposite_sides_allowed"


class TestThePolygonSurface:
    """The single-layer extension and the unsupported receiver combinations."""

    def test_width_accepts_the_filter(self, sixteen):
        """Width accepts the same polygon-side filter as the two-layer checks."""
        layers, _regions = sixteen
        assert layers[1].width(0.05, one_side_allowed).size == 0

    @pytest.mark.parametrize("command", ["isolated"])
    def test_the_single_layer_checks_refuse_it(self, sixteen, command):
        """Measured malformed on the reference; refused rather than copied."""
        layers, _regions = sixteen
        with pytest.raises(TypeError, match="malformed"):
            getattr(layers[1], command)(0.05, rect_filter=DECK)

    def test_an_edge_receiver_has_no_sides(self, sixteen):
        """The filter is a polygon question."""
        layers, _regions = sixteen
        edges, other = layers[1].to_edges(), layers[2].to_edges()
        with pytest.raises(TypeError, match="polygon receiver"):
            edges.enclosed(other, 0.05, one_side_allowed)


@pytest.mark.parametrize("mode", tuple(MODES))
def test_native_independent_side_geometry(tmp_path, mode):
    """Exact side geometry for every mode, with no live reference execution."""
    from test_rect_filter_rows import _check_pattern_truth

    _check_pattern_truth(tmp_path, False, mode)
