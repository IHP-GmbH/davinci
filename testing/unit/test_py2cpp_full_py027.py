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
"""The per-row variants, flat counts and route choice against the reference bodies (67173255).

``_variant_per_row`` cast the stored variant column, the reference's rows and the polygons'
vertex offsets to int64 in NumPy (``astype``); the casts now run natively (``port_netstack_int64``:
the column itself when it is int64 already, one native widening pass otherwise -- astype's answer).
The other PY027 bodies route around compiled calls and stay interface: ``host_variant_per_row``
and ``_cell_per_row`` gather natively, ``_attributed_variants`` refuses unattributed rows,
``_is_flat_already``, ``_flat_size``, ``projection_totals``, ``ratio`` and ``route`` read the
layer's state and native counts. Each body is compared with its 67173255 body, copied verbatim,
on deep and flat reads of hierarchical fixtures (polygons, their references, their implicit edge
streams and deep edge owners, edge pairs, generated layers), the native cast seen to run, the
threshold's equality and both sides of it, and the refusal's class and text.
"""
import numpy as np
import pytest

from davinci import _kernel, flatness
from davinci.layout import Layout
from davinci.settings import settings

pytestmark = pytest.mark.usefixtures("layouts")


def base_variant_per_row(layer):
    """``_variant_per_row`` at 67173255, verbatim."""
    kind = layer._lay_type.removesuffix("_ref")
    holder, is_stored = flatness._holder(layer)
    column = flatness._variant_column(holder, kind, is_stored)
    if column is None:
        return None
    rows = layer._index_ref
    variant = np.asarray(column).astype(np.int64, copy=False)
    rows = None if rows is None else np.asarray(rows).astype(np.int64, copy=False)
    if kind == "edge" and flatness._edge_own_variants(holder, is_stored) is None:
        offsets = np.asarray(holder.offsets if is_stored else holder._offsets,
                             dtype=np.int64)
        return _kernel.p7_edge_variants(variant, offsets, rows, count=int(layer.size))
    return variant if rows is None else _kernel.p7_take(variant, rows)


def base_host_variant_per_row(layer):
    """``host_variant_per_row`` at 67173255, verbatim."""
    kind = layer._lay_type.removesuffix("_ref")
    if kind != "polygon":
        return None
    holder, is_stored = flatness._holder(layer)
    column = flatness._variant_column(holder, kind, is_stored)
    if column is None:
        return None
    return _kernel.p7_take(column, layer._index_ref)


def base_attributed_variants(layer):
    """``_attributed_variants`` at 67173255, verbatim (its variants by the reference body)."""
    variant = base_variant_per_row(layer)
    if variant is None:
        raise TypeError(
            f"layer {layer._layer}/{layer._datatype} has no per-row cell "
            f"attribution, so its rows cannot be projected -- a flattened "
            f"layer is already flat and its multiplicity is one everywhere, "
            f"but this one views a layout that carries hierarchy")
    return variant


def base_flat_size(layer) -> int:
    """``_flat_size`` at 67173255, verbatim (its variants by the reference body)."""
    if flatness._is_flat_already(layer):
        return int(layer.size)
    from davinci.placement import can_flatten_natively, host_cell_counts

    variant = base_attributed_variants(layer)
    if can_flatten_natively(layer._layout):
        cell_of, mult = host_cell_counts(layer._layout, variant)
        return int(_kernel.p7_row_count(mult, _kernel.p7_take(cell_of, variant)))
    from davinci.flatweight import flat_multiplicity

    plan = layer._flatten_plan()
    cell = _kernel.p7_take(plan["cell_of"], variant)
    return int(_kernel.p7_row_count(flat_multiplicity(plan), cell))


def listed(column):
    if column is None:
        return None
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def receivers(layout):
    """Every receiver kind the bodies tell apart, from each polygon layer of ``layout``."""
    out = []
    for lay, dt in layout.core.layers:  # loop-ok: layers
        layer = layout.read_layer(int(lay), int(dt))
        rows = list(range(0, int(layer.size), 2))
        out += [("read", layer), ("reference", layer.select(rows)), ("edges", layer.to_edges()),
                ("edge reference", layer.to_edges().select(rows)), ("flat", layer.flatten()),
                ("merged", layer.merged())]
        if layer.size:
            out.append(("pairs", layer.space(0.001)))
    return out


@pytest.mark.parametrize("name", ["hier", "flat", "placed_extent", "mirrorall", "nest", "twins", "skew",
                                  "frac_mag", "sibsdeep", "deepnets"])
def test_the_row_variants_match_the_reference(layouts, monkeypatch, name):
    if name not in layouts:
        pytest.fail(f"fixture {name} unavailable")
    native, calls = _kernel.port_netstack_int64, []
    monkeypatch.setattr(_kernel, "port_netstack_int64", lambda *a, **k: calls.append(1) or native(*a, **k))
    for kind, layer in receivers(Layout(layouts[name])):  # loop-ok: the receivers
        got, want = flatness._variant_per_row(layer), base_variant_per_row(layer)
        assert listed(got) == listed(want), (name, kind)
        assert listed(flatness.host_variant_per_row(layer)) == listed(base_host_variant_per_row(layer)), (name, kind)
        if want is None:
            continue
        assert listed(flatness._attributed_variants(layer)) == listed(base_attributed_variants(layer))
        assert flatness._flat_size(layer) == base_flat_size(layer), (name, kind)
    assert calls or name == "flat", "the native cast did not run"


@pytest.mark.parametrize("name", ["hier", "nest", "flat"])
def test_ratio_and_route_answer_as_the_reference(layouts, monkeypatch, name):
    layout = Layout(layouts[name])
    for kind, layer in receivers(layout):  # loop-ok: the receivers
        got = flatness.ratio(layer)
        stored = int(layer.size)
        flat = base_flat_size(layer) if stored else 0
        assert got == (stored / flat if flat else 1.0), (name, kind)
        for limit in (got, np.nextafter(got, 0.0), np.nextafter(got, 2.0)):  # loop-ok: both sides and equality
            if not 0.0 <= limit < 1.0:
                continue  # the setting admits [0, 1) only
            monkeypatch.setattr(settings, "flat_ratio_force_flattening", float(limit))
            want = "flat" if got > limit else "deep"
            assert flatness.route(layer, deep=True) == want
            if want == "flat":
                assert flatness.route(layer) == "flat"
            else:
                with pytest.raises(NotImplementedError, match="flatness ratio of"):
                    flatness.route(layer)
        totals = flatness.projection_totals(layer)
        if not layer._lay_type.startswith("polygon"):
            assert totals == (base_flat_size(layer), None)


def test_unattributed_rows_are_refused_as_the_reference(layouts, monkeypatch):
    layer = Layout(layouts["hier"]).read_layer(1, 0)
    monkeypatch.setattr(flatness, "_variant_column", lambda *args: None)
    for body in (flatness._attributed_variants, base_attributed_variants):  # loop-ok: the pair
        with pytest.raises(TypeError, match="has no per-row cell attribution"):
            body(layer)
