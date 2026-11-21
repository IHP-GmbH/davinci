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
"""``with_internal_angle`` / ``without_internal_angle`` -- pairs by enclosed angle.

EVERY IN-DOMAIN ANSWER IS THE REFERENCE'S, from
``EdgePairs.with_internal_angle`` in process: parallel and
anti-parallel pairs at 0, the perpendicular at 90, a 45 and a 30-ish
pair between, through the exact form and the half-open window with both
halves. Two divergences are pinned rather than skipped, each davinci's
documented exact-angle stance:

* AN UPPER BOUND JUST PAST 90 -- mathematically no constraint at all,
  and davinci reads it so. The reference rotates a direction by the
  bound and ROUNDS it to integers, so for short edges its
  ``(45, 90.001)`` behaves like ``(45, 90)`` and drops a perpendicular
  pair that is inside the window. Measured here on both engines.
* THE POINT-EDGE QUIRK is mirrored, not diverged from: the reference's
  zero vector sits on every exact ray and inside no window, so the
  exact form keeps such a pair AT ANY VALUE and the window form never
  does -- pinned on both engines, both halves.
"""

import numpy as np
import klayout.db as kdb
import pytest

import davinci
from davinci.arrays import EdgePairArray
from davinci.layer import Layer


def _host(tmp_path):
    """A polygon layer to hang generated edge-pair layers off."""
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
        ``((ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2))`` per pair.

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


#: Angles, in order: 0 (parallel), 0 (anti-parallel), 45, 90, and
#: atan(1/2) = 26.565 (no rational cosine, a window-only citizen).
ANGLES = [
    ((0, 0, 10, 0), (0, 3, 10, 3)),
    ((0, 0, 10, 0), (10, 5, 0, 5)),
    ((0, 0, 10, 0), (0, 5, 10, 15)),
    ((0, 0, 10, 0), (5, 2, 5, 12)),
    ((0, 0, 10, 0), (0, 8, 10, 13)),
]


class TestAgainstKLayout:
    """The reference's filter, exact and windowed, both halves."""

    @pytest.mark.parametrize("bounds", [(0,), (45,), (90,), (0, 45),
                                        (45, 90), (0, 90), (26, 27),
                                        (30, 60)],
                             ids=lambda b: "-".join(str(v) for v in b))
    def test_every_angle_and_window(self, tmp_path, bounds):
        """Five pairs through eight specs, with and without."""
        layer, kl = _pairs(_host(tmp_path), ANGLES)
        for negate in (False, True):                 # loop-ok: fixed
            dv = (layer.without_internal_angle(*bounds) if negate
                  else layer.with_internal_angle(*bounds))
            if len(bounds) == 1:
                kw = kl.with_internal_angle(float(bounds[0]), negate)
            else:
                kw = kl.with_internal_angle(float(bounds[0]),
                                            float(bounds[1]), negate)
            assert _ids(dv) == _kl_ids(kw), (bounds, negate)

    def test_the_specs_discriminate(self, tmp_path):
        """Each fixture pair lands where its angle says."""
        layer, _kl = _pairs(_host(tmp_path), ANGLES)
        assert layer.with_internal_angle(0).size == 2
        assert layer.with_internal_angle(45).size == 1
        assert layer.with_internal_angle(90).size == 1
        assert layer.with_internal_angle(26, 27).size == 1
        assert layer.with_internal_angle(0, 90).size == 4
        assert layer.without_internal_angle(0, 90).size == 1

    def test_the_window_boundary_is_half_open(self, tmp_path):
        """[45, 90) holds the 45 pair and not the 90 pair."""
        layer, kl = _pairs(_host(tmp_path), ANGLES)
        got = layer.with_internal_angle(45, 90)
        assert _ids(got) == _kl_ids(kl.with_internal_angle(45.0, 90.0,
                                                           False))
        assert got.size == 1              # 45 in, 90 out
        wider = layer.with_internal_angle(45, 91)
        assert wider.size == 2            # now the 90 pair is in


class TestTheRoundedRotationDivergence:
    """The one measured disagreement, pinned on both engines."""

    def test_a_bound_just_past_ninety_on_short_edges(self, tmp_path):
        """(45, 90.001) holds 90 mathematically; the reference's
        rounded rotation drops it for these ten-dbu edges. Davinci
        keeps the mathematical reading -- the same stance the angle
        filters take against the reference's rotated-and-rounded
        vectors."""
        layer, kl = _pairs(_host(tmp_path), ANGLES)
        dv = layer.with_internal_angle(45, 90.001)
        kw = kl.with_internal_angle(45.0, 90.001, False)
        assert dv.size == 2               # 45 and 90
        assert kw.count() == 1            # the reference dropped 90
        assert _kl_ids(kw) < _ids(dv)     # and agrees on the rest


class TestThePointEdgeQuirk:
    """The reference's degenerate rule, mirrored exactly."""

    def test_exact_keeps_it_at_any_value(self, tmp_path):
        rows = [((0, 0, 10, 0), (5, 5, 5, 5))]
        layer, kl = _pairs(_host(tmp_path), rows)
        for value in (0, 45, 90):                    # loop-ok: fixed
            assert layer.with_internal_angle(value).size == 1
            assert kl.with_internal_angle(float(value), False).count() == 1

    def test_the_window_never_keeps_it(self, tmp_path):
        rows = [((0, 0, 10, 0), (5, 5, 5, 5))]
        layer, kl = _pairs(_host(tmp_path), rows)
        for bounds in ((0, 90), (0, 1), (89, 90)):   # loop-ok: fixed
            assert layer.with_internal_angle(*bounds).size == 0
            assert kl.with_internal_angle(float(bounds[0]),
                                          float(bounds[1]),
                                          False).count() == 0
            assert layer.without_internal_angle(*bounds).size == 1

    def test_without_exact_never_keeps_it(self, tmp_path):
        rows = [((0, 0, 10, 0), (5, 5, 5, 5))]
        layer, kl = _pairs(_host(tmp_path), rows)
        assert layer.without_internal_angle(45).size == 0
        assert kl.with_internal_angle(45.0, True).count() == 0


class TestDegenerates:
    """Empty layers and the empty result."""

    def test_an_empty_layer_stays_empty(self, tmp_path):
        layer, _kl = _pairs(_host(tmp_path), ANGLES)
        empty = layer.select(np.array([], dtype=np.int64))
        assert empty.with_internal_angle(45).size == 0
        assert empty.without_internal_angle(0, 90).size == 0

    def test_an_angle_nothing_has_returns_empty(self, tmp_path):
        rows = [((0, 0, 10, 0), (0, 3, 10, 3))]      # parallel: 0
        layer, kl = _pairs(_host(tmp_path), rows)
        assert layer.with_internal_angle(37, 38).size == 0
        assert kl.with_internal_angle(37.0, 38.0, False).count() == 0


class TestRefusals:
    """What the filter will not take."""

    def test_a_polygon_receiver_is_refused(self, tmp_path):
        host = _host(tmp_path)
        with pytest.raises(TypeError, match="edge_pair"):
            host.with_internal_angle(45)

    def test_an_edge_receiver_is_refused(self, tmp_path):
        host = _host(tmp_path)
        with pytest.raises(TypeError, match="edge_pair"):
            host.to_edges().without_internal_angle(45)

    def test_an_open_bound_is_refused(self, tmp_path):
        """The reference's two-bound form takes numbers only."""
        layer, _kl = _pairs(_host(tmp_path), ANGLES)
        with pytest.raises(TypeError, match="None"):
            layer.with_internal_angle(None, 45)
        with pytest.raises(TypeError, match="None"):
            layer.with_internal_angle(45, None)

    def test_a_wrong_arity_is_refused(self, tmp_path):
        layer, _kl = _pairs(_host(tmp_path), ANGLES)
        with pytest.raises(TypeError):
            layer.with_internal_angle()
        with pytest.raises(TypeError):
            layer.with_internal_angle(10, 20, 30)

    def test_an_exact_irrational_tangent_is_refused(self, tmp_path):
        """The same NotImplementedError the angle filters raise."""
        layer, _kl = _pairs(_host(tmp_path), ANGLES)
        with pytest.raises(NotImplementedError):
            layer.with_internal_angle(30)
