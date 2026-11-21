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
"""``notch`` -- the space check WITHIN one polygon only.

THE TRIO IS THE TEST. On a fixture holding both an intra-polygon slot
and an inter-polygon gap, ``notch`` must report the slot alone,
``isolated`` the gap alone, and ``space`` both -- each against
KLayout's ``notch_check`` / ``isolated_check`` / ``space_check`` in
process, compared as marker edge-pair SETS, not counts. The reference
implements notch as ``run_single_polygon_check(SpaceRelation)`` --
width's scanner with space's relation -- and refuses the rectangle
error filter and the net constraints on it exactly as on ``width``,
which is pinned here too.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import projection, whole_edges

R = kdb.Region


def _written(tmp_path, name, polygons):
    """Write polygons to a GDS; return davinci's MERGED layer and region.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    polygons : list of klayout.db.Polygon
        The shapes.

    Returns
    -------
    tuple
        ``(davinci layer, klayout region)``, both merged -- a check's
        receiver is merged by the caller under the invariant, and the
        reference merges its input itself.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = R()
    for poly in polygons:                            # loop-ok: fixtures
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0).merged(), region


def _pairs(layer):
    """A davinci edge-pair layer as a set of unordered edge pairs."""
    a = layer.edge_pair_array
    out = set()
    for i in range(layer.size):                      # loop-ok: rows
        first = (int(a.a_x1[i]), int(a.a_y1[i]),
                 int(a.a_x2[i]), int(a.a_y2[i]))
        second = (int(a.b_x1[i]), int(a.b_y1[i]),
                  int(a.b_x2[i]), int(a.b_y2[i]))
        out.add(frozenset((first, second)))
    return out


def _kl_pairs(pairs):
    """A KLayout ``EdgePairs`` as the same set of unordered pairs."""
    return {frozenset(((p.first.x1, p.first.y1, p.first.x2, p.first.y2),
                       (p.second.x1, p.second.y1,
                        p.second.x2, p.second.y2)))
            for p in pairs.each()}                   # loop-ok: rows


def _slotted_plate():
    """A 3 x 1 um plate with a STAGGERED slot in its top edge.

    The two walls have different depths and a step between them, so
    the metrics can disagree: euclidian sees the step corners that
    projection waives, and the near part of the deeper wall is not
    the whole wall -- which is what lets the option tests demand a
    CHANGED answer rather than a merely accepted keyword.
    """
    return kdb.Polygon([
        kdb.Point(0, 0), kdb.Point(3000, 0), kdb.Point(3000, 1000),
        kdb.Point(1800, 1000), kdb.Point(1800, 400),
        kdb.Point(1600, 400), kdb.Point(1600, 700),
        kdb.Point(1500, 700), kdb.Point(1500, 1000),
        kdb.Point(0, 1000)])


def _fixture(tmp_path):
    """The slotted plate plus a second plate 0.2 um above it."""
    return _written(tmp_path, "trio", [
        _slotted_plate(), kdb.Polygon(kdb.Box(0, 1200, 3000, 2000))])


class TestTheTrio:
    """notch, isolated and space, side by side on one fixture."""

    @pytest.mark.parametrize("rule", [250, 300, 350, 400])
    def test_notch_matches_the_reference(self, tmp_path, rule):
        """The marker set is notch_check's at every rule."""
        layer, region = _fixture(tmp_path)
        got = layer.notch(rule / 1000)
        want = region.notch_check(rule)
        assert _pairs(got) == _kl_pairs(want)

    def test_the_trio_splits_the_fixture(self, tmp_path):
        """At 0.4: the slot is notch's, the gap isolated's, space both."""
        layer, region = _fixture(tmp_path)
        notch = layer.notch(0.4)
        iso = layer.isolated(0.4)
        space = layer.space(0.4)
        assert notch.size == region.notch_check(400).count() == 2
        assert iso.size == region.isolated_check(400).count() == 2
        assert space.size == region.space_check(400).count() == 4
        assert _pairs(notch) | _pairs(iso) == _pairs(space)
        assert _pairs(notch) & _pairs(iso) == set()

    def test_the_boundary_one_dbu_either_side(self, tmp_path):
        """Both slot widths, one dbu either side: 200 fires at 201,
        300 at 301 -- the check is strict, gap < d."""
        layer, region = _fixture(tmp_path)
        for rule, n in ((199, 0), (200, 0), (201, 1),
                        (300, 1), (301, 2)):         # loop-ok: fixed
            got = layer.notch(rule / 1000)
            want = region.notch_check(rule)
            assert got.size == want.count() == n, rule


class TestTheOptions:
    """Each documented option, shown to change the answer."""

    def test_projection_metric_changes_the_markers(self, tmp_path):
        """euclidian sees the slot's corners; projection does not."""
        layer, region = _fixture(tmp_path)
        eu = layer.notch(0.4)
        pj = layer.notch(0.4, projection)
        want = region.notch_check(400, metrics=R.Projection)
        assert _pairs(pj) == _kl_pairs(want)
        assert _pairs(pj) != _pairs(eu)

    def test_whole_edges_grows_the_markers(self, tmp_path):
        """whole_edges reports the full slot walls, not the near part."""
        layer, region = _fixture(tmp_path)
        whole = layer.notch(0.4, whole_edges)
        want = region.notch_check(400, whole_edges=True)
        assert _pairs(whole) == _kl_pairs(want)
        assert _pairs(whole) != _pairs(layer.notch(0.4))

    def test_negative_answers_the_untouched_edges(self, tmp_path):
        """The negative form is the reference's, as edges."""
        layer, region = _fixture(tmp_path)
        got = layer.notch(0.4, davinci.negative)
        want = region.notch_check(400, negative=True)
        assert _pairs(got) == _kl_pairs(want)
        assert got.size > 0                # the fixture can fire


class TestDegenerates:
    """Empty input, a slotless plate, and merged-input dependence."""

    def test_a_plate_without_a_slot_reports_nothing(self, tmp_path):
        """The all-zeros trap has a baseline: the slotted twin fires."""
        layer, region = _written(tmp_path, "plain", [
            kdb.Polygon(kdb.Box(0, 0, 3000, 1000))])
        assert layer.notch(0.4).size == region.notch_check(400).count() \
            == 0

    def test_an_empty_layer_reports_nothing(self, tmp_path):
        layer, _region = _fixture(tmp_path)
        assert layer.select([]).notch(0.4).size == 0

    def test_two_abutting_rows_merge_into_one_subject(self, tmp_path):
        """The slot between two touching L's is a notch AFTER the
        caller's merge -- the same shapes unmerged are isolated's."""
        left = kdb.Polygon([kdb.Point(0, 0), kdb.Point(1500, 0),
                            kdb.Point(1500, 400), kdb.Point(1400, 400),
                            kdb.Point(1400, 1000), kdb.Point(0, 1000)])
        right = kdb.Polygon([kdb.Point(1500, 0), kdb.Point(3000, 0),
                             kdb.Point(3000, 1000), kdb.Point(1700, 1000),
                             kdb.Point(1700, 400), kdb.Point(1500, 400)])
        layer, region = _written(tmp_path, "abut", [left, right])
        got = layer.notch(0.4)
        want = region.notch_check(400)
        assert _pairs(got) == _kl_pairs(want)
        assert got.size == 1


class TestRefusals:
    """What the reference refuses on notch, refused here too."""

    def test_an_edge_receiver_is_refused(self, tmp_path):
        layer, _region = _fixture(tmp_path)
        with pytest.raises(TypeError, match="polygon"):
            layer.to_edges().notch(0.4)

    def test_the_rectangle_error_filter_is_refused(self, tmp_path):
        """The reference groups notch with width here."""
        layer, _region = _fixture(tmp_path)
        with pytest.raises(TypeError, match="rectangle error filter"):
            layer.notch(0.4, davinci.one_side_allowed)

    def test_net_constraints_are_refused(self, tmp_path):
        """props_eq / props_ne have no meaning within one polygon."""
        layer, _region = _fixture(tmp_path)
        with pytest.raises(TypeError, match="intra-polygon"):
            layer.notch(0.4, davinci.props_eq)

    def test_a_second_layer_is_refused(self, tmp_path):
        layer, _region = _fixture(tmp_path)
        with pytest.raises(TypeError):
            layer.notch(layer, 0.4)
