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
"""Deep ``inside`` and the scalar area / perimeter / emptiness against their 67173255 bodies (PY109).

``Mixin._p3_deep_inside_framed`` cast the gathered passing copies to the run width and
int64 counts in NumPy, and ``_p3_deep_inside`` cast the passing images' rings to the run
width and their counts to uint32 in NumPy. Both now go natively: ``frame_run_width`` (the
column itself at its width; a wider coordinate narrowed, a value past the run width refused
by name) and ``generate_owner_columns``. The rest of both, ``area``, ``perimeter``,
``_p3_cell_frame_total`` and ``is_empty`` are interface: the receiver's kind refused in the
base's words, routing on its state (clean deep owner, the resolve, the cell-frame
certificate), one compiled call per step.

``inside`` / ``not_inside`` and their selections run on every ``_selection_scenes`` scene
at int32 and int64 -- on the read (merged, raw, with a payload) and on the clean deep owner
the deep containment serves (``clean_union``: 1/0 grown by a dbu, united with 3/0) against
a plain argument or one carrying a payload -- then with the two deep bodies of 67173255
patched in: equal answers or errors. The union stays in its cells only where every row is
rectilinear (the deep union's domain): on the ``rectilinear`` scene a box in TOP over ONE
image's box makes that row's images disagree, so the generated-rows path runs: per
resolution frame (a plain argument) and in the top frame (the frame form declines an
argument with a payload); its columns are compared dtype by dtype. The scalars are
compared body against body on one receiver.
"""
import functools
import inspect

import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import _p3_combined_operand, _p3_no_copy_shares_area, kind
from davinci.cpproute import CppLayer

import _selection_scenes as scenes
from _selection_scenes import OTHER

pytestmark = pytest.mark.host

INSIDE = (("inside", (OTHER,)), ("not_inside", (OTHER,)), ("select_inside", (OTHER,)),
          ("select_not_inside", (OTHER,)))
SCALARS = (("area", ()), ("perimeter", ()), ("is_empty", ()), ("area", (1.0, None)), ("perimeter", (4.0, 7.0)))


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_p3_deep_inside_framed(self, source, other, negate):
    """Deep ``inside`` per resolution frame in one compiled call, or None.

    Parameters
    ----------
    source : Layer
        The clean deep receiver (stored or deep-generated owner).
    other : Layer
        The argument, on the same layout, without properties or nets.
    negate : bool
        ``not_inside``.

    Returns
    -------
    Layer or None
        The receiver's stored rows when every row's copies agree, else
        the passing copies as a deep-generated owner in their frames;
        None when the resolve does not take the pair (the caller then
        projects the images).

    Notes
    -----
    The release-1.2.0 algorithm (``hier.selects.deep_inside_select``):
    both layers' rows as one combined operand, resolved at the exact
    contact map (``_cppresolve.resolved``); then
    ``_kernel.port_p3_deep_inside`` merges the argument's copies per
    frame, joins them to the subject copies by frame and box and runs
    the exact containment predicate on those pairs. Memory: the combined
    columns, the resolved copies, the per-frame merge, 12 B per
    candidate pair.
    """
    import numpy as np
    from davinci.cpproute import CppLayer
    from davinci.placement import can_flatten_natively, host_plan
    from davinci._cppresolve import resolved
    from davinci._native_builders import host_deep_generated
    from davinci._runcontext import device_word

    argument = CppLayer.adopt(other)
    layout = self._layout
    if (device_word() != "cpu" or layout is None or argument._layout is not layout
            or not can_flatten_natively(layout) or argument._props is not None
            or getattr(argument, "_net", None) is not None or kind(argument) != "polygon"):
        return None
    plan = host_plan(layout)
    if _p3_no_copy_shares_area(source, other, argument):
        # nothing of the receiver meets the argument's area: no copy is inside
        empty = _kernel.port_p3_constant(0, 0)
        return source.select(_kernel.port_p3_complement(source.size, empty) if negate else empty)
    combined = _p3_combined_operand(source, argument, plan)
    got = None if combined is None else resolved(combined, 0)
    if got is None:
        return None
    x, y, sizes, frame, pid = got
    try:
        copies, passing = _kernel.port_p3_deep_inside(x, y, sizes, frame, pid, source.size, negate)
    except RuntimeError:
        return None
    agreed = np.asarray(_kernel.port_p3_agreed(source.size, _kernel.p7_take(pid, copies), passing))
    if not len(agreed) or agreed[0] != -1:
        return source.select(agreed)
    rows = _kernel.p7_take(copies, passing)
    stream = _kernel.facade_gather_rings(x, y, sizes, rows)
    widths = (self.coord_dtype, self.coord_dtype, np.int64)
    stream = tuple(np.asarray(c).astype(w, copy=False) for c, w in zip(stream, widths))  # loop-ok: three columns
    out = host_deep_generated(source, plan, stream, _kernel.p7_take(frame, rows))
    out._raw = source._raw
    return out


def ref_p3_deep_inside(self, name, source, other, negate):
    """Reduce native image verdicts while retaining agreeing stored rows.

    Returns
    -------
    Layer
        Stored selection, or the passing copies in their frames (per
        resolution frame, :meth:`_p3_deep_inside_framed`), or the passing
        images in the top frame when the resolve does not take the pair.
    """
    import numpy as np
    from davinci.cpproute import _key, CppLayer, count_route
    framed = self._p3_deep_inside_framed(source, other, negate)
    if framed is not None:
        count_route(name)
        return framed
    from davinci.placement import layout_tree, _stored_rings, host_plan
    from davinci._native_builders import top_variant
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer
    sizes, x, y, origins = layout_tree(self._layout).expand(*_stored_rings(source), with_source=True, host=True, threads=1)
    region = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
    theirs = CppLayer.adopt(other)._p3_region(lend=True).merged()
    rows = _kernel.port_p3_relation(region, theirs, "inside", negate=negate)
    agreed = np.asarray(_kernel.port_p3_agreed(source.size, origins, rows))
    count_route(name)
    if not len(agreed) or agreed[0] != -1:
        return source.select(agreed)
    x, y, sizes = region.select(rows).rings()
    owners = _kernel.port_p3_constant(len(sizes), top_variant(host_plan(self._layout)))
    columns = PolygonArray(np.asarray(owners).astype(np.uint32, copy=False), np.asarray(sizes).astype(np.uint32, copy=False))
    out = Layer.from_vertices(self.layer, self.datatype, x.astype(self.coord_dtype, copy=False),
                              y.astype(self.coord_dtype, copy=False), sizes, polygon_array=columns, layout=self._layout)
    out._deep_rows, out._in_cells, out._clean = True, True, True
    out._register(self._layout.store, is_original=False)
    return out


def ref_area(self, *bounds):
    """Measure area or select an area window in C++.

    Returns
    -------
    ScaledInteger or Layer
        Exact total or selected polygons.
    """
    from davinci.results import ScaledInteger
    from davinci.cpproute import count_route
    if bounds:
        out = self.with_area(*bounds)
        count_route("area")
        return out
    if kind(self) != "polygon":
        raise TypeError(f"area reduces a polygon layer; layer {self.layer}/{self.datatype} is a {self._lay_type!r} layer")
    value = self._p3_cell_frame_total("area")
    if value is None:
        value = self._p3_area_total()
    count_route("area")
    return ScaledInteger(value, 2, self._dbu())


def ref_perimeter(self, *bounds):
    """Measure the once-rounded perimeter of each polygon in C++.

    Returns
    -------
    ScaledInteger or Layer
        Exact total or selected polygons.
    """
    if bounds:
        return self.with_perimeter(*bounds)
    from davinci.results import ScaledInteger
    from davinci.cpproute import count_route
    if kind(self) != "polygon":
        raise TypeError(f"perimeter reduces a polygon layer; layer {self.layer}/{self.datatype} is a {self._lay_type!r} layer")
    value = self._p3_cell_frame_total("perimeter")
    if value is None:
        value = _kernel.port_p3_total(self._p3_region(), "perimeter")
    count_route("perimeter")
    return ScaledInteger(value, 1, self._dbu())


def ref_p3_cell_frame_total(self, measure):
    """Area or perimeter of the shapes as their cells hold them, once per image.

    Returns
    -------
    int or None
        The exact total when the layout turns a placement off the
        quarter turn without magnifying, and ``cell_frame_rows``
        certifies the receiver: the deep reference measures each cell's
        shapes in that cell's frame (a turned box keeps its area there,
        its rounded image does not). None otherwise.
    """
    if self._raw:
        return None
    from davinci._port_p1_cmds import cell_frame_rows
    from davinci.placement import host_plan
    variants = cell_frame_rows(self)
    if variants is None:
        return None
    plan = host_plan(self._layout)
    if not _kernel.port_p1_unmagnified(plan["ct_mag"]):
        return None
    return _kernel.port_p3_cell_frame_total(self._p3_stored_region(), variants, plan["cell_of"],
                                            plan["_flat_multiplicity"], measure)


def ref_is_empty(self):
    """Test native polygon row count without computing a measurement.

    Returns
    -------
    bool
        True when there are no rows.
    """
    self._check()
    if kind(self) != "polygon":
        raise TypeError("is_empty reduces a polygon layer")
    from davinci.cpproute import count_route
    count_route("is_empty")
    return self._p3_count() == 0


DEEP = {"_p3_deep_inside_framed": ref_p3_deep_inside_framed, "_p3_deep_inside": ref_p3_deep_inside}
SCALAR_BODIES = {"area": ref_area, "perimeter": ref_perimeter, "is_empty": ref_is_empty}


# ----------------------------------------------------- the comparisons

def compared(monkeypatch, run, references):
    """``run()`` with the current bodies (spied), then with ``references`` patched onto the mixin.

    Returns
    -------
    tuple
        ``(mine, theirs, counts)``.
    """
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, tuple(references))
        mine = run()
    with monkeypatch.context() as patch:
        for name, body in references.items():  # loop-ok: the bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = run()
    return mine, theirs, counts


@pytest.fixture(autouse=True)
def deep_layers(monkeypatch):
    """One thread, every layer deep (as test_wave_c_strict_deep_inside runs the deep containment)."""
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.99)


#: The receivers: a read (merged, raw, with a payload) and the clean deep union the deep
#: containment serves, against a plain argument (per resolution frame) or one carrying a
#: payload (the frame form declines: the images in the top frame decide).
RECEIVERS = {"read": {}, "raw read": {"raw": True}, "read with payload": {"payload": True},
             "union": {"make": scenes.clean_union},
             "union, argument with payload": {"make": scenes.clean_union, "other_payload": True}}


@pytest.mark.parametrize("receiver", sorted(RECEIVERS))
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified", "rectilinear"])
def test_inside_answers_as_with_the_reference_bodies(tmp_path, monkeypatch, plan, width, receiver):
    path = scenes.write_scene(tmp_path, plan, width)
    run = functools.partial(scenes.outcomes, path, INSIDE, **RECEIVERS[receiver])
    mine, theirs, counts = compared(monkeypatch, run, DEEP)
    assert mine == theirs
    assert any(got[0] != "raised" for got in mine.values()), mine  # loop-ok: not a comparison of refusals only
    # the union stays a clean deep owner only where every row is rectilinear (the deep union's domain)
    if plan == "rectilinear" and receiver == "union":
        assert counts["_p3_deep_inside_framed answered"] >= 1, counts  # per resolution frame
    if plan == "rectilinear" and receiver == "union, argument with payload":
        assert counts["_p3_deep_inside answered"] >= 1, counts  # the images in the top frame
        assert counts["_p3_deep_inside_framed answered"] == 0, counts


def columns_of(answer):
    """An owner's stored columns: x, y, sizes, variants, counts, each as (dtype, values)."""
    x, y, sizes = answer._host_row_vertices()[:3]
    arr = answer.polygon_array
    return [(np.asarray(c).dtype.str, np.asarray(c).tolist())
            for c in (x, y, sizes, arr.cell_trans_id, arr.vertex_count)]  # loop-ok: five columns


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("framed", [True, False])
def test_the_generated_inside_rows_carry_the_reference_columns(tmp_path, monkeypatch, framed, width):
    """The images of the union's box disagree: the passing copies are generated rows, column by column.

    ``framed``: a plain argument, decided per resolution frame (the gathered copies); else the
    argument carries a payload, the frame form declines and the placed images decide (their
    rings at the run width).
    """
    from davinci._cppfilters import deep_clean_owner

    path = scenes.write_scene(tmp_path, "rectilinear", width)

    def generated():
        layout = davinci.Layout(str(path), top_cell="TOP")
        other = scenes.dressed(layout.read_layer(2, 0), payload=not framed)
        union = scenes.clean_union(layout)
        assert deep_clean_owner(union) is not None, "the union did not stay in its cells"
        answer = union.inside(other)
        return answer.is_ref, columns_of(answer)
    mine, theirs, counts = compared(monkeypatch, generated, DEEP)
    assert mine == theirs
    assert not mine[0], "the stored rows answered: the generated path did not run"
    run_width = np.dtype(np.int32 if width == 32 else np.int64).str
    assert mine[1][0][0] == mine[1][1][0] == run_width  # x / y at the run width
    assert counts["_p3_deep_inside answered"] == 1, counts
    assert counts["_p3_deep_inside_framed answered"] == int(framed), counts


def scalar(layer, name, args, body):
    """``body(layer, *args)`` on the adopted receiver: the measure's own body, bare."""
    return body(CppLayer.adopt(layer), *args)


@pytest.mark.parametrize("payload", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified"])
def test_the_scalars_answer_as_the_reference_bodies(tmp_path, monkeypatch, plan, width, raw, payload):
    """area / perimeter / is_empty: the current bodies (unwrapped) against the base bodies on one receiver."""
    path = scenes.write_scene(tmp_path, plan, width)
    current = {name: inspect.unwrap(vars(p3.Mixin)[name]) for name in SCALAR_BODIES}  # loop-ok: three

    def run(bodies):
        layer = scenes.receiver(path, raw, payload)
        return {f"{n} {a}": scenes.outcome(functools.partial(scalar, layer, n, a, bodies[n]))
                for n, a in SCALARS}  # loop-ok: the scalar commands
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, ("_p3_cell_frame_total",))
        mine = run(current)
    with monkeypatch.context() as patch:
        patch.setattr(p3.Mixin, "_p3_cell_frame_total", ref_p3_cell_frame_total)
        theirs = run(SCALAR_BODIES)
    assert mine == theirs
    assert mine[f"is_empty {()}"] == ("value", False)
    if plan == "oblique" and not raw and not payload:
        assert counts["_p3_cell_frame_total answered"] == 2, counts  # area and perimeter in the cells' frames


@pytest.mark.parametrize("name", sorted(SCALAR_BODIES))
def test_a_scalar_of_an_edge_layer_is_refused_in_the_base_words(tmp_path, name):
    edges = scenes.receiver(scenes.write_scene(tmp_path, "flat", 32)).to_edges()
    mine = scenes.outcome(functools.partial(scalar, edges, name, (), inspect.unwrap(vars(p3.Mixin)[name])))
    theirs = scenes.outcome(functools.partial(scalar, edges, name, (), SCALAR_BODIES[name]))
    assert mine == theirs and mine[:2] == ("raised", "TypeError"), mine
