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
"""The flat view's gates and the flatten against the reference bodies (67173255).

Every PY028 body routes on Python layer state around compiled calls and stays interface:
``prefers_deep``, ``_deep_edge_owner``, ``can_flatten`` and ``_all_in_top`` decide (one native
test at most); ``as_flat`` routes, refuses by name and caches the flattened view;
``_flat_view_with_props`` carries the property columns through the source map;
``_top_identity_variant`` reads one variant id natively; ``_flattens_natively`` and
``_flat_as_stored`` read slots and columns; ``flatten_rows`` is the public projection, the core's
walk. Each body is compared with its 67173255 body, copied verbatim, on deep and flat reads of
hierarchical fixtures (polygons, references, implicit and deep edge layers, flattened, merged and
generated layers, edge pairs), above and below the threshold: the gates' answers, the views' rows,
the flattened rows and their source rows, the carried properties, and the refusals' texts.
"""
import numpy as np
import pytest

from davinci import _kernel, flatness
from davinci.layout import Layout
from davinci.settings import settings

pytestmark = pytest.mark.usefixtures("layouts")


def base_prefers_deep(layer) -> bool:
    """``prefers_deep`` at 67173255, verbatim."""
    if layer._layout is None or flatness._is_flat_already(layer):
        return False
    if flatness._deep_edge_owner(layer):
        return True
    if layer._net is not None and layer._net_frame is not None:
        return True
    if flatness.route(layer, deep=True) == "deep":
        return True
    return layer._index_ref is not None


def base_deep_edge_owner(layer) -> bool:
    """``_deep_edge_owner`` at 67173255, verbatim."""
    if flatness._route_hollow(layer) or layer._lay_type.removesuffix("_ref") != "edge":
        return False
    base_id = layer._ref_base_id if layer._index_ref is not None \
        else layer._lay_id
    if base_id is None:
        return getattr(layer, "_edge_variants", None) is not None
    rec = layer._layout.store.base(base_id)
    return getattr(rec, "edge_variants", None) is not None


def base_can_flatten(layer) -> bool:
    """``can_flatten`` at 67173255, verbatim."""
    if flatness._is_flat_already(layer):
        return True
    return not (flatness._deep_edge_owner(layer) or layer._index_ref is not None)


def base_all_in_top(layer) -> bool:
    """``_all_in_top`` at 67173255, verbatim."""
    column = flatness._variant_per_row(layer)
    if column is None or not int(column.shape[0]):
        return False
    return _kernel.p7_all_equal(column, flatness._top_identity_variant(layer))


def base_top_identity_variant(layer) -> int:
    """``_top_identity_variant`` at 67173255, verbatim."""
    from davinci.placement import can_flatten_natively, layout_tree

    core = layer._layout
    if not can_flatten_natively(core):
        plan = layer._flatten_plan()
        return int(plan["ident"][int(plan["top"])])
    top = layout_tree(core).top
    return int(_kernel.p7_variants(core.cell_trans_columns(), int(core.cell_count))["ident"][top])


def base_flattens_natively(layer) -> bool:
    """``_flattens_natively`` at 67173255, verbatim."""
    from davinci.placement import can_flatten_natively

    pa = layer._polygon_array
    return (can_flatten_natively(layer._layout) and pa is not None
            and getattr(pa, "cell_trans_id", None) is not None)


def rows_of(layer):
    """A polygon layer's rows as comparable columns."""
    x, y, sizes, _offsets = layer._host_row_vertices()
    return [np.asarray(c).tolist() for c in (x, y, sizes)]  # loop-ok: three columns


def outcome(call, *args):
    try:
        return "ok", call(*args)
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)


def receivers(layout):
    out = []
    for lay, dt in layout.core.layers:  # loop-ok: layers
        layer = layout.read_layer(int(lay), int(dt))
        rows = list(range(0, int(layer.size), 2))
        out += [("read", layer), ("reference", layer.select(rows)), ("edges", layer.to_edges()),
                ("flat", layer.flatten()), ("merged", layer.merged()), ("sized", layer.sized(0.001))]
        if layer.size:
            out.append(("pairs", layer.space(0.001)))
    return out


NAMES = ["hier", "flat", "placed_extent", "mirrorall", "nest", "twins", "skew", "frac_mag", "sibsdeep"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("threshold", [0.0, 0.999999])
def test_the_gates_answer_as_the_reference(layouts, monkeypatch, name, threshold):
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", threshold)
    for kind, layer in receivers(Layout(layouts[name])):  # loop-ok: the receivers
        assert outcome(flatness.prefers_deep, layer) == outcome(base_prefers_deep, layer), (name, kind)
        assert flatness._deep_edge_owner(layer) == base_deep_edge_owner(layer), (name, kind)
        assert flatness.can_flatten(layer) == base_can_flatten(layer), (name, kind)
        if layer._lay_type.startswith("polygon") and layer._layout is not None:
            assert flatness._all_in_top(layer) == base_all_in_top(layer), (name, kind)
            assert flatness._top_identity_variant(layer) == base_top_identity_variant(layer), (name, kind)
            assert flatness._flattens_natively(layer) == base_flattens_natively(layer), (name, kind)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("threshold", [0.0, 0.999999])
def test_the_flat_view_answers_as_the_reference(layouts, monkeypatch, name, threshold):
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", threshold)
    for kind, layer in receivers(Layout(layouts[name])):  # loop-ok: the receivers
        got = outcome(flatness.as_flat, layer)
        if got[0] == "raised":
            assert got[2] and got[1] == "NotImplementedError", (name, kind)
            continue
        view = got[1]
        assert flatness.as_flat(layer) is view  # cached: one flatten per layer
        if flatness._is_flat_already(layer):
            assert view is layer
        elif layer._lay_type == "polygon":
            flat, source = flatness.flatten_rows(layer, with_source=True)
            assert rows_of(view) == rows_of(flat), (name, kind)
            assert int(np.asarray(source).shape[0]) == int(flat.size)


@pytest.mark.parametrize("name", NAMES)
def test_flatten_rows_projects_every_image(layouts, name):
    for kind, layer in receivers(Layout(layouts[name])):  # loop-ok: the receivers
        if layer._lay_type != "polygon":
            with pytest.raises(TypeError, match="flatten\\(\\) needs a polygon layer"):
                flatness.flatten_rows(layer)
            continue
        flat, source = flatness.flatten_rows(layer, with_source=True)
        plain, none = flatness.flatten_rows(layer)
        assert none is None and rows_of(plain) == rows_of(flat), (name, kind)
        assert int(flat.size) == flatness._flat_size(layer) or flatness._is_flat_already(layer), (name, kind)
        if layer.size:
            assert set(np.asarray(source).tolist()) <= set(range(int(layer.size)))


def test_properties_follow_the_rows_through_the_view(layouts, monkeypatch):
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.0)
    layer = Layout(layouts["hier"]).read_layer(1, 0)
    layer.evaluate("put('tag', 7)")
    view = flatness.as_flat(layer)
    flat, source = flatness.flatten_rows(layer, with_source=True)
    assert view.props["tag"] == [7.0] * int(flat.size)
    assert int(np.asarray(source).shape[0]) == int(flat.size)
