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
"""The polygon filters' selection bodies against their 67173255 copies (PY107).

``Mixin._p3_pick``, ``_p3_payloads``, ``_p3_filter`` and ``_p3_cell_frame_filter`` are
interface: routing on the receiver's state (raw, hollow, flat already, a hierarchical
view, the cell-frame certificate, its payloads) around one compiled call per step
(``port_p3_filter``, ``Region.select``, ``NumericProps``, ``port_p3_gather``,
``port_p3_payload_map``, ``port_p1_gather`` / ``port_p1_rings``). Since 67173255 they
differ only in keeping the kernels' row and net columns native (``_owned=True``).

Each public filter that reaches them (area, perimeter, bounding box, ratios, box /
square / rectilinear, holes) runs on every scene of ``_selection_scenes`` -- flat,
placed at unit quarter turns with mirrors and an array, and off the quarter turn
(where the cell-frame filter answers) -- merged and raw, with and without a property
and net payload, at int32 and int64; then again with the four 67173255 bodies patched
in. Every answer (its report markers in order, their properties, its net ids and
frame) or error (class and text) is equal, and a spy shows the current bodies ran:
the filter on every command, the cell-frame filter answering on the oblique scene,
the payload alignment on every payload.
"""
import math

import pytest

from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import window

import _selection_scenes as scenes

pytestmark = pytest.mark.host

BODIES = ("_p3_pick", "_p3_payloads", "_p3_filter", "_p3_cell_frame_filter")

COMMANDS = (
    ("with_area", (1.0, None)), ("without_area", (1.0,)), ("with_perimeter", (4.0, 7.0)),
    ("with_bbox_width", (0.9, 2.5)), ("without_bbox_height", (1.0,)), ("with_bbox_min", (1.0,)),
    ("with_area_ratio", (1.0, 2.0)), ("with_bbox_aspect_ratio", (1.0, 1.5)),
    ("with_relative_height", (0.4, 1.0)), ("rectangles", ()), ("non_rectangles", ()), ("squares", ()),
    ("non_squares", ()), ("rectilinear", ()), ("non_rectilinear", ()), ("with_holes", ()),
    ("without_holes", ()),
)


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_p3_pick(self, name, region, rows, merged=None):
    """Wrap a native row index and preserve aligned properties.

    Parameters
    ----------
    name, region, rows, merged : object
        Command name, source handle and passing positions.

    Returns
    -------
    Layer
        A reference owning only its index and native handle.
    """
    if self._raw and not self._cpp_hollow() and region.count() == self.size:
        from davinci import flatness
        if flatness._is_flat_already(self):
            from davinci.cpproute import count_route
            count_route(name)
            return self.select(rows)
    picked = region if len(rows) == region.count() else region.select(rows)
    out = self._cpp_reference(name, region, rows, picked,
                              merged=False if self._raw else merged)
    out._raw = False
    props, nets = self._p3_payloads(region)
    if props is not None:
        out._props = _kernel.NumericProps.from_props(props, region.count(), numeric_only=False).select(rows)
    if nets is not None:
        out._net = _kernel.port_p3_gather(nets, rows)
        out._net_frame = self._net_frame
    return out


def ref_p3_payloads(self, region):
    """Align stored properties and net ids with placed and merged polygon rows.

    Returns
    -------
    tuple
        Native property columns and net ids in the region's row order.
    """
    from davinci import flatness
    from davinci.cpproute import _key
    from davinci.placement import layout_tree, _stored_rings
    props, nets = self._props, self._net
    if props is None and nets is None:
        return None, None
    if not self._cpp_hollow() and not flatness._is_flat_already(self):
        sizes, x, y, source = layout_tree(self._layout).expand(*_stored_rings(self), with_source=True, host=True, threads=1)
        raw = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
        if props is not None:
            props = _kernel.NumericProps.from_props(props, self.size, numeric_only=False).select(source)
        if nets is not None:
            nets = _kernel.port_p3_gather(nets, source)
    else:
        raw = self._cpp_rows_region()
    if not self._raw:
        return _kernel.port_p3_payload_map(raw, region, props, nets)
    return props, nets


def ref_p3_filter(self, name, measure, bounds, negate=False, power=0, inclusive=None, hier=True):
    """Pass a complete polygon column and scalar window to C++.

    Parameters
    ----------
    name, measure, bounds, negate, power, inclusive, hier : object
        Command, native measure and scalar rule configuration.

    Returns
    -------
    Layer
        Whole polygons satisfying the rule.
    """
    self._require_kind("polygon")
    answer = self._p3_cell_frame_filter(name, measure, bounds, negate, power, inclusive)
    if answer is not None:
        return answer
    from davinci._cppfilters import hier_filter
    from davinci._cpphier import HierCppLayer
    if hier and measure in ("area_ratio", "aspect"):
        args = (name, bounds, negate, "area" if measure == "area_ratio" else "aspect")
        answer = self._cpp_ratio(*args) if isinstance(self, HierCppLayer) else hier_filter(self, "_cpp_ratio", args)
    elif hier and measure == "holes":
        args = (name, bounds, negate)
        answer = self._cpp_holes(*args) if isinstance(self, HierCppLayer) else hier_filter(self, "_cpp_holes", args)
    elif hier and measure in ("square", "area", "min", "max", "width", "height"):
        answer = hier_filter(self, "_p3_stored_filter", (name, measure, bounds, negate, power))
    else:
        answer = None
    if answer is not None:
        return answer
    if measure == "holes" and self._raw:
        measure = "zero"
    if measure in ("holes", "zero"):
        if len(bounds) not in (1, 2):
            window(bounds)
        bounds = tuple(v if v is None or isinstance(v, float) and math.isinf(v) else int(v)
                       for v in bounds)  # loop-ok: scalar count bounds
    lo, hi, exact = window(bounds, self._dbu() if power else 1, power)
    if self._raw and not self._cpp_hollow():
        from davinci import flatness
        if flatness.prefers_deep(self):
            from davinci.placement import layout_tree, _stored_rings
            frames = layout_tree(self._layout).frames_of_variants(_stored_rings(self)[4])
            if frames & ~3:
                return self._p3_raw_filter(name, measure, lo, hi, exact if inclusive is None else inclusive, negate)
    region = self._p3_region()
    rows = _kernel.port_p3_filter(region, measure, lo, hi,
                                  exact if inclusive is None else inclusive, negate)
    return self._p3_pick(name, region, rows)


def ref_p3_cell_frame_filter(self, name, measure, bounds, negate, power, inclusive):
    """Decide box / square / rectilinear on the shapes as their cells hold them.

    Returns
    -------
    Layer or None
        The selected shapes, each in its cell's frame with its row's
        variant, when the receiver's layout bends a placement and
        ``cell_frame_rows`` certifies it (under a placement off the
        quarter turn a placed box is not a box, and the deep reference
        decides on the stored shape); None otherwise. The shapes are the
        rows as the merge holds them (``port_p1_rings`` op 10: straight
        joints dropped), since a joint straight in the cell's frame is
        no longer straight once turned.
    """
    if measure not in ("box", "square", "rectilinear") or self._raw:
        return None
    from davinci._port_p1_cmds import _answer, _width, cell_frame_rows
    variants = cell_frame_rows(self)
    if variants is None:
        return None
    lo, hi, exact = window(bounds, 1, power)
    rows = _kernel.port_p3_filter(self._p3_stored_region(), measure, lo, hi,
                                  exact if inclusive is None else inclusive, negate)
    source = getattr(self, "_source", None) or self
    width = _width(source)
    picked = _kernel.port_p1_gather(source._host_row_vertices()[:3], rows, width=width)
    shapes = _kernel.port_p1_rings(picked, 10, width=width)
    return _answer(source, name, shapes, clean=True,
                   variants=_kernel.facade_column(variants, rows=rows))


REFERENCES = {"_p3_pick": ref_p3_pick, "_p3_payloads": ref_p3_payloads, "_p3_filter": ref_p3_filter,
              "_p3_cell_frame_filter": ref_p3_cell_frame_filter}


# ----------------------------------------------------- the comparison

@pytest.mark.parametrize("payload", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique"])
def test_the_filters_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, plan, width, raw, payload):
    path = scenes.write_scene(tmp_path, plan, width)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, BODIES)
        mine = scenes.outcomes(path, COMMANDS, raw, payload)
    with monkeypatch.context() as patch:
        for name, body in REFERENCES.items():  # loop-ok: four bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = scenes.outcomes(path, COMMANDS, raw, payload)
    assert mine == theirs
    assert any(got[0] != "raised" for got in mine.values()), mine  # loop-ok: not a comparison of refusals only
    # The current bodies ran. Off the quarter turn a raw read's commands mostly answer before the
    # filter (8 of 17 reach it), and a raw read flat already selects its own rows, whose payloads
    # travel with them (_p3_pick's first branch): no payload alignment there.
    assert counts["_p3_filter"] >= (1 if raw and plan == "oblique" else len(COMMANDS))
    if payload and (not raw or plan == "regular"):
        assert counts["_p3_payloads answered"] >= 1  # the payload was aligned to the answers
    if plan == "oblique" and not raw and not payload:
        assert counts["_p3_cell_frame_filter answered"] >= 1  # box / square / rectilinear in the cells' frames


def test_the_scenes_reach_the_paths_they_name(tmp_path):
    """The oblique scene is certified for the cell frames; the regular one is not bent; flat has no placements."""
    from davinci._port_p1_cmds import cell_frame_rows
    from davinci.cpproute import CppLayer

    for plan, certified in (("flat", False), ("regular", False), ("oblique", True)):  # loop-ok: three scenes
        layer = CppLayer.adopt(scenes.receiver(scenes.write_scene(tmp_path, plan, 32)))
        assert (cell_frame_rows(layer) is not None) is certified, plan
