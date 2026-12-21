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
"""The winding check, ``select`` and the row counts against their 67173255 bodies (PY110).

``Mixin.strange_polygon_check`` cast its deep markers' variant and count columns to
uint32 and their int64 coordinates to the layer's width in NumPy; it now casts them
natively (``generate_owner_columns``; ``frame_run_width``: the column itself at its width,
a wider one narrowed and checked). ``select``, ``_p3_count``, ``_p3_owners``,
``_p3_other_count`` and ``multiplicity_totals`` are interface: refusals in the base's words,
routing on the receiver's kind and state (hollow, flat already, a reference, the plan's
regularity), one compiled reduction per step; since 67173255 the owner columns are read
natively where the layer holds them (``_stored_column``, ``_reference_index``).

The counts and selections run on every ``_selection_scenes`` scene at int32 and int64, on
reads (merged, raw, with a payload), their edges, the 5/0 labels and selections of each
(references), then with the three private bodies of 67173255 patched in; the public bodies
(``select``, ``multiplicity_totals``, ``strange_polygon_check``) are compared bare, body
against body, on the same receiver. The winding check runs on a bow-tie, flat and placed.
"""
import functools
import inspect

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import kind
from davinci.cpproute import CppLayer

import _selection_scenes as scenes

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_strange_polygon_check(self):
    """Use the source-row winding kernel before any merging.

    Returns
    -------
    Layer
        Source polygon winding markers.
    """
    import numpy as np
    from davinci import flatness
    from davinci.cpproute import _polygon_layer, count_route
    from davinci.layer import Layer
    self._require_kind("polygon")
    deep = self._layout is not None and not flatness._is_flat_already(self)
    x, y, sizes, _offsets = self._host_row_vertices()
    owners = None
    if deep:
        from davinci.placement import _stored_rings
        owners = _stored_rings(self)[4]
    ox, oy, counts, variants = _kernel.strange_polygon_check(x, y, sizes, owners)
    count_route("strange_polygon_check")
    if not deep and self._layout is not None:
        return _polygon_layer(self, ox, oy, counts, clean=False)
    columns = None
    if deep:
        from davinci.arrays.polygon import PolygonArray
        columns = PolygonArray(np.asarray(variants).astype(np.uint32, copy=False),
                               np.asarray(counts).astype(np.uint32, copy=False))
    out = Layer.from_vertices(self.layer, self.datatype,
                              np.asarray(ox).astype(self.coord_dtype, copy=False),
                              np.asarray(oy).astype(self.coord_dtype, copy=False), counts,
                              polygon_array=columns, layout=self._layout)
    if deep:
        out._deep_rows, out._in_cells = True, True
        out._register(self._layout.store, is_original=False)
    return out


def ref_select(self, rows):
    """Construct a native row reference with one hop to its owner.

    Parameters
    ----------
    rows : array-like
        Ascending, distinct integer positions.

    Returns
    -------
    Layer
        Selected stored rows, retaining their payloads.
    """
    from davinci.cpproute import count_route
    from davinci._port_p8_cmds import select_rows
    if callable(rows):
        raise NotImplementedError("select takes row positions, not a callback")
    hollow = self._cpp_hollow()
    out = select_rows(self, rows)
    if not hollow:
        count_route("select")
    return out


def ref_p3_count(self):
    """Count native metadata without copying polygon or placement geometry.

    Returns
    -------
    int
        Projected raw row count.
    """
    from davinci import flatness
    from davinci.placement import host_plan
    if kind(self) != "polygon":
        return self._p3_other_count()
    if self._cpp_hollow():
        return self._cpp_rows_handle().count()
    if flatness._is_flat_already(self):
        return self.size
    plan = host_plan(self._layout)
    return _kernel.port_p3_weighted_count(self._p3_owners(), plan["cell_of"], plan["_flat_multiplicity"])


def ref_p3_owners(self):
    """Require cell attribution before a native deep reduction.

    Returns
    -------
    ndarray
        Stored row variants.
    """
    from davinci.placement import _stored_rings
    base = self._refbase() if self.is_ref else self
    column = base.polygon_array if self.is_ref else base._polygon_array
    if column is None:
        raise TypeError(f"layer {self.layer}/{self.datatype} has no per-row cell attribution, so its rows cannot be projected -- a flattened layer is already flat and its multiplicity is one everywhere, but this one views a layout that carries hierarchy")
    return _stored_rings(self)[4]


def ref_p3_other_count(self):
    """Reduce nonpolygon row multiplicities in compiled code.

    Returns
    -------
    int
        The exact projected row count.
    """
    from davinci import flatness
    from davinci.placement import host_plan
    self._check()
    if flatness._is_flat_already(self):
        return self.size
    base = self._refbase()
    if kind(self) == "text":
        owners = self._text_array.cell_trans_id if base is None else base.text_array.cell_trans_id
        if base is not None:
            owners = _kernel.port_p3_gather(owners, self.index_ref)
    else:
        owners = self._edge_variants if base is None else base.edge_variants
        if owners is not None and base is not None:
            owners = _kernel.port_p3_gather(owners, self.index_ref)
        if owners is None:
            polygons = self._polygon_array if base is None else base.polygon_array
            if polygons is None:
                return self.size
            offsets = self._offsets if base is None else base.offsets
            owners = _kernel.port_p3_indexed_owners(offsets, polygons.cell_trans_id,
                                                    None if base is None else self.index_ref)
    plan = host_plan(self._layout)
    return _kernel.port_p3_weighted_count(owners, plan["cell_of"], plan["_flat_multiplicity"])


def ref_multiplicity_totals(self):
    """Reduce projected raw rows and doubled area entirely in C++.

    Returns
    -------
    tuple
        Flat row count and doubled area, or None for nonpolygons.
    """
    from davinci.cpproute import count_route
    if kind(self) != "polygon":
        return self.count(), None
    from davinci import flatness
    from davinci.placement import host_plan
    count_route("multiplicity_totals")
    if not self._cpp_hollow() and not flatness._is_flat_already(self):
        owner = self._p3_owners()
        plan = host_plan(self._layout)
        if _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
            return _kernel.port_p3_weighted_totals(self._p3_stored_region(), owner, plan)
        region, _props, _original = self._p3_image_operand()
        return _kernel.port_p3_image_totals(region)
    region = self._p3_stored_region()
    return int(region.count()), _kernel.port_p3_total(region, "area2")


PRIVATE = {"_p3_count": ref_p3_count, "_p3_owners": ref_p3_owners, "_p3_other_count": ref_p3_other_count}
PUBLIC = {"select": ref_select, "multiplicity_totals": ref_multiplicity_totals,
          "strange_polygon_check": ref_strange_polygon_check}
CURRENT = {name: inspect.unwrap(vars(p3.Mixin)[name]) for name in PUBLIC}  # loop-ok: three bodies


# ----------------------------------------------------- the receivers and the comparison

def _read(layout, raw=False, payload=False):
    return scenes.dressed(layout.read_layer(1, 0), raw, payload)


RECEIVERS = {
    "read": _read,
    "raw read": functools.partial(_read, raw=True),
    "read with payload": functools.partial(_read, payload=True),
    "union": scenes.clean_union,
    "edges": lambda layout: _read(layout).to_edges(),
    "labels": lambda layout: layout.read_labels(5, 0),
    "selection": lambda layout: _read(layout).select([0, 1]),
    "raw selection": lambda layout: _read(layout, raw=True).select([0, 1]),
    "edge selection": lambda layout: _read(layout).to_edges().select([0, 1]),
    "label selection": lambda layout: layout.read_labels(5, 0).select([1]),
}


def _p3_count(layer):
    """``_p3_count`` as the mixin holds it at call time (current, spied, or the reference)."""
    return p3.Mixin._p3_count(layer)


def counts_of(path, make, public):
    """The counting commands on one receiver.

    ``count`` / ``hier_count`` take the public path and ``_p3_count`` is called directly
    (the private bodies under test are what the run patches); ``select`` and
    ``multiplicity_totals`` are called bare from ``public`` on the adopted receiver.

    Returns
    -------
    dict
        The outcomes.
    """
    layer = make(davinci.Layout(str(path), top_cell="TOP"))
    adopted = CppLayer.adopt(layer)
    calls = {"count": layer.count, "hier_count": layer.hier_count,
             "_p3_count": functools.partial(_p3_count, adopted),
             "multiplicity_totals": functools.partial(public["multiplicity_totals"], adopted),
             "select [0, 1]": functools.partial(public["select"], adopted, [0, 1]),
             "select []": functools.partial(public["select"], adopted, []),
             "select [1, 0]": functools.partial(public["select"], adopted, [1, 0]),
             "select callback": functools.partial(public["select"], adopted, len)}
    return {name: scenes.outcome(call) for name, call in calls.items()}  # loop-ok: the commands


@pytest.mark.parametrize("receiver", sorted(RECEIVERS))
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified", "rectilinear"])
def test_the_counts_answer_as_the_reference_bodies(tmp_path, monkeypatch, plan, width, receiver):
    path = scenes.write_scene(tmp_path, plan, width)
    make = RECEIVERS[receiver]
    with monkeypatch.context() as patch:
        spied = scenes.spy(patch, p3.Mixin, tuple(PRIVATE))
        mine = counts_of(path, make, CURRENT)
    with monkeypatch.context() as patch:
        for name, body in PRIVATE.items():  # loop-ok: three bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = counts_of(path, make, PUBLIC)
    assert mine == theirs
    assert mine["select callback"] == ("raised", "NotImplementedError", "select takes row positions, not a callback")
    assert mine["_p3_count"][0] == "value" and mine["_p3_count"][1] > 0, mine
    assert spied["_p3_count answered"] >= 1, spied
    if receiver in ("labels", "edges", "label selection", "edge selection"):
        assert spied["_p3_other_count answered"] >= 1, spied  # a non-polygon layer's count
    if plan != "flat" and receiver in ("read", "raw read", "selection"):
        assert spied["_p3_owners answered"] >= 1, spied  # a deep polygon layer's attribution


# ----------------------------------------------------- the winding check

BOWTIE = ((0, 0), (1000, 1000), (0, 1000), (1000, 0))


def strange_scene(tmp_path, plan, width):
    """A bow-tie (one winding marker) and a box (none) on 1/0, flat or placed as in the scenes."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    cell = top if plan == "flat" else layout.create_cell("LEAF")
    cell.shapes(layout.layer(1, 0)).insert(kdb.Polygon([kdb.Point(*p) for p in BOWTIE], True))
    cell.shapes(layout.layer(1, 0)).insert(kdb.Box(2000, 0, 3000, 1000))
    for trans, *array in scenes.PLACEMENTS.get(plan, ()):  # loop-ok: fixture placements
        top.insert(kdb.CellInstArray(cell.cell_index(), trans, *array))
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / (f"strange_{plan}.oas" if width == 64 else f"strange_{plan}.gds")
    layout.write(str(path))
    return path


def marker_columns(answer):
    """The markers' stored columns as (dtype, values): x, y, sizes, and variants / counts when attributed."""
    x, y, sizes = answer._host_row_vertices()[:3]
    columns = [x, y, sizes]
    arr = answer.polygon_array
    if arr is not None:
        columns += [arr.cell_trans_id, arr.vertex_count]
    return [(np.asarray(c).dtype.str, np.asarray(c).tolist()) for c in columns]  # loop-ok: the columns


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "magnified"])
def test_the_winding_markers_answer_as_the_reference_body(tmp_path, plan, width, raw):
    path = strange_scene(tmp_path, plan, width)

    def markers(body):
        layer = scenes.dressed(davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0), raw)
        answer = body(CppLayer.adopt(layer))
        return scenes.outcome(lambda: answer), marker_columns(answer), getattr(answer, "_deep_rows", False)
    _kernel.strange_polygon_stats(True)
    mine = markers(CURRENT["strange_polygon_check"])
    assert _kernel.strange_polygon_stats()["flagged"] >= 1  # the bow-tie was flagged
    theirs = markers(PUBLIC["strange_polygon_check"])
    assert mine == theirs
    assert mine[0][0] != "raised" and mine[0][1], mine  # markers came back
    if plan != "flat":
        run_width = np.dtype(np.int32 if width == 32 else np.int64).str
        assert mine[1][0][0] == mine[1][1][0] == run_width  # x / y at the layer's width
        assert mine[2] and len(mine[1]) == 5  # deep markers, attributed to their cells
        assert mine[1][3][0] == mine[1][4][0] == np.dtype(np.uint32).str


def test_the_winding_check_refuses_an_edge_layer_in_the_base_words(tmp_path):
    edges = scenes.receiver(scenes.write_scene(tmp_path, "flat", 32)).to_edges()
    mine = scenes.outcome(functools.partial(CURRENT["strange_polygon_check"], CppLayer.adopt(edges)))
    theirs = scenes.outcome(functools.partial(PUBLIC["strange_polygon_check"], CppLayer.adopt(edges)))
    assert mine == theirs and mine[0] == "raised", mine
