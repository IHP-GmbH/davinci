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
"""Point-edge checks and interval expressions against preserved bodies."""

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from davinci import cpproute
import test_port_p4_distance as shared

# Release 1.2.0's Python bodies' answers on these point scenes, frozen (see _frozen).
FROZEN = Frozen(__file__)


def _matches(request, got, suffix=""):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got, suffix)
    return got == want


edge_expression_scene = shared.edge_expression_scene
route_settings = shared.route_settings
scene = shared.scene


def _deep_edge_layer(source, array, variants):
    """An edge stream still in cell frames, as a registered deep owner.

    The fixture builder the 1.2.0 hierarchical package had, kept here
    because the engine builds such owners only inside its commands.

    Parameters
    ----------
    source : davinci.layer.Layer
        The receiver the result descends from -- its layer numbers,
        its layout.
    array : davinci.arrays.EdgeArray
        The edges, coordinates in their cells' frames.
    variants : numpy.ndarray
        int64 ``cell_trans_id`` per row.

    Returns
    -------
    davinci.layer.Layer
        A registered owning ``edge`` layer with ``deep_rows`` and the
        per-row variant column set.
    """
    from davinci.layer import Layer

    made = Layer("edge", source.layer, source.datatype,
                 edge_array=array, layout=source._layout)  # noqa: SLF001
    made._deep_rows = True                                 # noqa: SLF001
    made._edge_resolved = False                            # noqa: SLF001
    made._edge_variants = np.asarray(variants, dtype=np.int64)  # noqa: SLF001
    made._edge_owner_id = (source._edge_owner_id           # noqa: SLF001
                           if source.lay_type.removesuffix("_ref")
                           == "edge" else source.lay_id)
    if made._edge_owner_id is None:                        # noqa: SLF001
        made._edge_owner_id = getattr(source, "_ref_base_id", None)  # noqa: SLF001
    if source._layout is not None:                         # noqa: SLF001
        made._register(source._layout.store, is_original=False)  # noqa: SLF001
    return made


@pytest.fixture(scope="module", params=("owner", "reference"))
def point_edges(edge_expression_scene, request):
    """Points and stretches with real stored cell attribution."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer

    host = davinci.Layout(edge_expression_scene).read_layer(1, 0)
    owners = np.asarray(host._polygon_array.cell_trans_id)
    owner = int(owners[0])

    def edges(rows):
        values = np.array(rows, dtype=np.int32).reshape(-1, 4).T
        array = EdgeArray(np.zeros(values.shape[1], dtype=np.int64), *values)
        if host._layout.cell_count > 1:
            return _deep_edge_layer(host, array, np.full(values.shape[1], owner, dtype=np.int64))
        return Layer.from_edge_array(host, array)

    a = edges([(500, 500, 500, 500), (800, 500, 800, 500),
               (0, 0, 1000, 0),
               (1200, 300, 1700, 800), (2000, 0, 2000, 0)])
    b = edges([(1200, 100, 1200, 100), (0, 600, 1000, 600),
               (500, 500, 500, 500), (2100, 400, 2600, 900)])
    if request.param == "reference":
        a, b = a.select([0, 2, 4]), b.select([0, 2])
    # The old deep edge body refuses bounded checks. Its exact projected
    # columns provide a flat oracle without changing their scanner order.
    from davinci._port_p4_cmds import distance_edges

    ref = cpproute._edge_layer(a, np.asarray(distance_edges(a).rows()))
    other = cpproute._edge_layer(b, np.asarray(distance_edges(b).rows()))
    if host._layout.cell_count > 1:
        assert ref.size > a.size
        from davinci import flatness

        assert flatness._deep_edge_owner(a) and flatness._deep_edge_owner(b)
    return a, b, ref, other


@pytest.mark.parametrize("name", ("separation", "width", "enclosed", "space", "enclosing", "overlap"))
@pytest.mark.parametrize("metric", ("euclidian", "projection", "square"))
@pytest.mark.parametrize("options", [
    {}, {"whole_edges": True}, {"angle_limit": 0},
    {"zero_distance": "never"}, {"zero_distance": "always"},
    {"projection_limits": (0, 0.001)}, {"projection_limits": (0.001, None)},
    {"filtering_option": "=="}, {"filtering_option": "!="}])
def test_point_checks_native(request, point_edges, name, metric, options, monkeypatch):
    """Point receivers and partners reach native pair rules with every option."""
    from davinci.cpproute import CppLayer
    from test_cpproute_distance import _rows

    a, b, ref, other = point_edges

    def call(mine, partner):
        args = (0.6,) if name in ("width", "space") else (partner, 0.6)
        return getattr(mine, name)(*args, metric=metric, **options)

    def refused(*args, **kwargs):
        raise AssertionError("point check used a Python fallback")

    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()
    # the frozen answer is release 1.2.0's body's on the flat projected columns
    assert _matches(request, _rows(call(a, b)))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1


@pytest.mark.parametrize("name,check", [
    ("separation", "separation_check"), ("overlap", "overlap_check"),
    ("enclosing", "enclosing_check"), ("enclosed", "inside_check")])
@pytest.mark.parametrize("metric,reference_metric", [
    ("euclidian", "Euclidian"), ("square", "Square"), ("projection", "Projection")])
@pytest.mark.parametrize("whole", (False, True))
def test_point_reference_answers(point_edges, name, check, metric, reference_metric, whole):
    """The module oracle independently checks points and their metric clipping."""
    from davinci._port_p4_cmds import distance_edges
    from test_cpproute_edgechecks import _klayout, _ordered_pairs

    a, b, _ref, _other = point_edges
    first, second = np.asarray(distance_edges(a).rows()).tolist(), np.asarray(distance_edges(b).rows()).tolist()
    expected = _klayout(check, first, second, 600, whole, reference_metric)
    assert _ordered_pairs(getattr(a, name)(b, 0.6, metric=metric, whole_edges=whole)) == expected


@pytest.mark.parametrize("distance", (0, 1, 2, 5, 6))
@pytest.mark.parametrize("metric", ("euclidian", "projection", "square"))
@pytest.mark.parametrize("option", (None, "==", "!="))
def test_point_distance_rounding(request, scene, distance, metric, option):
    """Integer boundaries and rounded radicals agree at large signed coordinates."""
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer
    from test_cpproute_distance import _rows

    host = davinci.Layout(scene).read_layer(1, 0)
    for origin in (0, -(1 << 29) + 10, (1 << 29) - 10):
        def edges(rows):
            values = np.asarray(rows, dtype=np.int32).T + origin
            return Layer.from_edge_array(host, EdgeArray(np.zeros(values.shape[1], dtype=np.int64), *values))

        a = edges([(0, 0, 0, 0), (1, 1, 1, 1), (3, 4, 3, 4)])
        b = edges([(0, 1, 0, 1), (4, 4, 4, 4), (7, 2, 2, -3)])
        kwargs = {"metric": metric}
        if option is not None:
            kwargs["filtering_option"] = option
        before = cpproute.route_counts()
        assert _matches(request, _rows(a.separation(b, distance / 1000, **kwargs)), str(origin))
        assert cpproute.route_counts()["fallback"] == before["fallback"]


@pytest.mark.parametrize("name", ("width", "space", "separation", "overlap", "enclosing", "enclosed"))
@pytest.mark.parametrize("metric", ("euclidian", "projection", "square"))
def test_stored_point_checks_against_deep_body(request, point_edges, name, metric):
    """The preserved deep check itself agrees on placed, directed point markers."""
    from test_cpproute_distance import _rows

    a, b, _ref, _other = point_edges

    def call():
        args = (0.6,) if name in ("width", "space") else (b, 0.6)
        return getattr(a, name)(*args, metric=metric)

    before = cpproute.route_counts()
    # the frozen answer is the preserved deep check's own
    assert _matches(request, _rows(call()))
    assert cpproute.route_counts()["fallback"] == before["fallback"]
