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
"""``with_distance`` / ``without_distance`` -- edge pairs by edge distance.

EVERY ANSWER IS THE REFERENCE'S, from ``EdgePairs.with_distance`` in
process on hand-built pairs chosen so every branch of the reference's
``EdgePair::distance`` fires somewhere: intersecting edges (zero),
endpoint-to-endpoint minima (a square root), the perpendicular foot (a
rational), and the degenerate point edge (the reference's own zero "for
safety"). The window is half-open and the distance is ROUNDED half up,
so the boundary cases sit one dbu around a rule and one row around a
rounding tie.
"""

import numpy as np
import klayout.db as kdb
import pytest

import davinci
from davinci.arrays import EdgePairArray
from davinci.layer import Layer


def _host(tmp_path):
    """A polygon layer to hang generated edge-pair layers off.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.

    Returns
    -------
    davinci.layer.Layer
        A polygon layer with one box, dbu 0.001.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 10, 10))
    path = str(tmp_path / "host.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0)


def _pairs(host, rows):
    """The same pairs as a davinci layer and a KLayout collection.

    Parameters
    ----------
    host : davinci.layer.Layer
        The layer whose layout the generated pairs join.
    rows : list of tuple
        ``((ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2))`` per pair,
        in dbu.

    Returns
    -------
    tuple
        ``(davinci layer, klayout.db.EdgePairs)``.
    """
    a = np.array([r[0] for r in rows], dtype=np.int32).reshape(-1, 4)
    b = np.array([r[1] for r in rows], dtype=np.int32).reshape(-1, 4)
    layer = Layer.from_edge_pairs(host, EdgePairArray(
        a[:, 0], a[:, 1], a[:, 2], a[:, 3],
        b[:, 0], b[:, 1], b[:, 2], b[:, 3]))
    kl = kdb.EdgePairs()
    for first, second in rows:                       # loop-ok: fixtures
        kl.insert(kdb.EdgePair(kdb.Edge(*[int(v) for v in first]),
                               kdb.Edge(*[int(v) for v in second])))
    return layer, kl


def _ids(layer):
    """A davinci edge-pair layer as a set of 8-tuples."""
    a = layer.edge_pair_array
    return {(int(a.a_x1[i]), int(a.a_y1[i]), int(a.a_x2[i]), int(a.a_y2[i]),
             int(a.b_x1[i]), int(a.b_y1[i]), int(a.b_x2[i]), int(a.b_y2[i]))
            for i in range(layer.size)}              # loop-ok: rows


def _kl_ids(pairs):
    """A KLayout ``EdgePairs`` as the same set."""
    return {(p.first.x1, p.first.y1, p.first.x2, p.first.y2,
             p.second.x1, p.second.y1, p.second.x2, p.second.y2)
            for p in pairs.each()}                   # loop-ok: rows


def _dv_kl(layer, kl, *bounds):
    """Both engines' ``with_distance`` and ``without_distance`` sets.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The davinci pairs.
    kl : klayout.db.EdgePairs
        The same pairs.
    *bounds
        The window, in MICRONS on the davinci side and dbu on the
        KLayout side (converted here).

    Returns
    -------
    tuple of tuple
        ``((dv_with, kl_with), (dv_without, kl_without))``.
    """
    dv_args = tuple(None if b is None else b / 1000 for b in bounds)
    if len(bounds) == 1:
        kw, kwo = (kl.with_distance(int(bounds[0]), inv)
                   for inv in (False, True))         # loop-ok: fixed
    else:
        kw, kwo = (kl.with_distance(bounds[0], bounds[1], inv)
                   for inv in (False, True))         # loop-ok: fixed
    return ((_ids(layer.with_distance(*dv_args)), _kl_ids(kw)),
            (_ids(layer.without_distance(*dv_args)), _kl_ids(kwo)))


#: One pair per branch of the reference's distance. Distances, in dbu:
#: 3 (perpendicular, parallel edges), 0 (edges sharing an endpoint),
#: 5 (endpoint-to-endpoint 3-4-5), 0 (crossing edges), and the
#: point-edge pair the reference measures at zero "for safety".
BRANCHES = [
    ((0, 0, 10, 0), (0, 3, 10, 3)),
    ((0, 0, 10, 0), (10, 0, 20, 0)),
    ((0, 0, 10, 0), (13, 4, 23, 4)),
    ((0, 0, 10, 10), (0, 10, 10, 0)),
    ((0, 0, 10, 0), (5, 7, 5, 7)),
]


class TestAgainstKLayout:
    """The reference's filter, replayed distance by distance."""

    @pytest.mark.parametrize("bounds", [(3,), (0,), (5,), (1, 4),
                                        (None, 5), (5, None), (4, 6),
                                        (0, 1)],
                             ids=lambda b: "-".join(str(v) for v in b))
    def test_every_branch_and_window(self, tmp_path, bounds):
        """All five branch pairs, through eight windows, both halves."""
        layer, kl = _pairs(_host(tmp_path), BRANCHES)
        (dw, kw), (dwo, kwo) = _dv_kl(layer, kl, *bounds)
        assert dw == kw
        assert dwo == kwo

    def test_the_windows_discriminate(self, tmp_path):
        """The five branch pairs land where their distances say."""
        layer, kl = _pairs(_host(tmp_path), BRANCHES)
        assert layer.with_distance(0.0).size == 3       # the three zeros
        assert layer.with_distance(0.003).size == 1     # the parallel pair
        assert layer.with_distance(0.005).size == 1     # the 3-4-5 pair
        assert layer.with_distance(0.001, 0.006).size == 2
        assert kl.with_distance(0, False).count() == 3

    def test_without_is_the_complement(self, tmp_path):
        """The two halves partition the rows at every arity."""
        layer, kl = _pairs(_host(tmp_path), BRANCHES)
        for bounds in ((0.003,), (0.001, 0.005)):    # loop-ok: fixed
            keep = layer.with_distance(*bounds)
            drop = layer.without_distance(*bounds)
            assert keep.size + drop.size == layer.size
            assert _ids(keep) | _ids(drop) == _ids(layer)


class TestRounding:
    """The reference rounds half up, and the minimum commutes with it."""

    def test_an_irrational_distance_rounds_to_the_nearest(self, tmp_path):
        """sqrt(8) reads 3: kept by (3), dropped by (2) -- both engines."""
        rows = [((0, 0, 10, 0), (12, 2, 22, 2))]     # corner gap sqrt(8)
        layer, kl = _pairs(_host(tmp_path), rows)
        for bounds in ((3,), (2,), (2, 3), (3, 4)):  # loop-ok: fixed
            (dw, kw), _ = _dv_kl(layer, kl, *bounds)
            assert dw == kw
        assert layer.with_distance(0.003).size == 1
        assert layer.with_distance(0.002).size == 0

    def test_a_rational_perpendicular_rounds_exactly(self, tmp_path):
        """13/5 = 2.6 reads 3; 12/5 = 2.4 reads 2 -- both engines."""
        rows = [((-2, 3, -1, 3), (0, 0, 3, 4)),      # perp 13/5
                ((33, 0, 32, 0), (33, 4, 36, 0))]    # perp 12/5
        layer, kl = _pairs(_host(tmp_path), rows)
        for bounds in ((3,), (2,), (0, 3), (3, None)):   # loop-ok: fixed
            (dw, kw), (dwo, kwo) = _dv_kl(layer, kl, *bounds)
            assert dw == kw
            assert dwo == kwo
        assert layer.with_distance(0.003).size == 1
        assert layer.with_distance(0.002).size == 1

    def test_the_exact_form_is_the_reference_bucket(self, tmp_path):
        """(v) means [v, v+1): 3.0 exactly is in (3) and not in (2)."""
        rows = [((0, 0, 10, 0), (0, 3, 10, 3))]
        layer, kl = _pairs(_host(tmp_path), rows)
        assert layer.with_distance(0.003).size == 1
        assert layer.with_distance(0.002).size == 0
        assert layer.with_distance(0.004).size == 0
        assert kl.with_distance(3, False).count() == 1
        assert kl.with_distance(4, False).count() == 0


class TestDegenerates:
    """Empty input, the point-edge quirk, and both-degenerate pairs."""

    def test_an_empty_layer_stays_empty(self, tmp_path):
        layer, _kl = _pairs(_host(tmp_path), BRANCHES)
        empty = layer.select(np.array([], dtype=np.int64))
        assert empty.with_distance(0.003).size == 0
        assert empty.without_distance(0.003).size == 0

    def test_a_point_edge_measures_zero(self, tmp_path):
        """The reference's degenerate ``distance`` is 0, mirrored."""
        rows = [((0, 0, 10, 0), (5, 7, 5, 7)),       # point off the edge
                ((0, 0, 10, 0), (5, 0, 5, 0))]       # point ON the edge
        layer, kl = _pairs(_host(tmp_path), rows)
        (dw, kw), _ = _dv_kl(layer, kl, 0)
        assert dw == kw
        assert layer.with_distance(0.0).size == 2

    def test_two_point_edges_measure_zero_too(self, tmp_path):
        """Both degenerate: the reference's contains() is equality."""
        rows = [((5, 5, 5, 5), (5, 5, 5, 5)),
                ((5, 5, 5, 5), (9, 5, 9, 5))]
        layer, kl = _pairs(_host(tmp_path), rows)
        (dw, kw), _ = _dv_kl(layer, kl, 0)
        assert dw == kw
        assert layer.with_distance(0.0).size == 2


class TestRefusals:
    """What the filter will not take."""

    def test_a_polygon_receiver_is_refused(self, tmp_path):
        host = _host(tmp_path)
        with pytest.raises(TypeError, match="edge_pair"):
            host.with_distance(0.003)

    def test_an_edge_receiver_is_refused(self, tmp_path):
        host = _host(tmp_path)
        with pytest.raises(TypeError, match="edge_pair"):
            host.to_edges().without_distance(0.003)

    def test_a_negative_bound_is_refused(self, tmp_path):
        layer, _kl = _pairs(_host(tmp_path), BRANCHES)
        with pytest.raises(ValueError, match="negative"):
            layer.with_distance(-0.003)
        with pytest.raises(ValueError, match="negative"):
            layer.without_distance(-0.001, 0.005)

    def test_a_wrong_arity_is_refused(self, tmp_path):
        layer, _kl = _pairs(_host(tmp_path), BRANCHES)
        with pytest.raises(TypeError):
            layer.with_distance()
        with pytest.raises(TypeError):
            layer.with_distance(0.001, 0.002, 0.003)
