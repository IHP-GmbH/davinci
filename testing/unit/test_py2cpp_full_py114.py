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
"""Edge-angle parsing, polygon corners and the area total against their 67173255 bodies (PY114).

``Mixin._p3_angle_rows``, ``_p3_corners``, ``_p3_corner_region`` and ``_p3_area_total`` are
interface: the angle arguments parsed and refused in the base's words and order (count,
the ``absolute`` marker, families, the [-90, 90] range, edge-only words on polygons),
converted once (``direction``, ``corner_bound``), and the rest routes on the receiver's
state (raw, a projection, hollow, flat already) around one compiled call per step
(``port_p3_edge_angle``, ``port_p3_corners`` / ``port_p3_merged_corners``,
``port_p3_raw_area``, ``exact_area``). Since 67173255 they differ only in keeping the
kernels' rows native and reading a flat owner's area columns where it holds them.

Angle filters on edges and polygons (merged and raw corner walks; every argument form and
refusal) and the area total run on every ``_selection_scenes`` scene at int32 and int64,
merged and raw, then with the four 67173255 bodies patched in: equal answers or errors;
spies show each body ran.
"""
import functools
import inspect

import pytest

from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import corner_bound, direction
from davinci.cpproute import CppLayer

import _selection_scenes as scenes

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_p3_angle_rows(self, edges, args, negate):
    """Parse numeric angle parameters without row arithmetic.

    Returns
    -------
    ndarray
        Native passing positions.
    """
    values = list(args)
    if not 1 <= len(values) <= 3:
        name = "without_angle" if negate else "with_angle"
        raise TypeError(f"{name} takes one angle, two, or either of those and 'absolute' -- got {len(args)} arguments")
    marker = values.pop() if len(values) == 3 else None
    if marker is not None and not isinstance(marker, bool) and marker != "absolute":
        raise TypeError("angle's third argument is 'absolute' or a bool")
    second = values[1] if len(values) == 2 else None
    if marker is not None:
        absolute = bool(marker)
    elif isinstance(second, bool) or second == "absolute":
        absolute, values = bool(second), values[:1]
    else:
        absolute = False
    if len(values) == 2 and values[1] is None:
        values.pop()
    if isinstance(values[0], str):
        if len(values) != 1:
            raise TypeError("an angle family takes no second bound")
        family = {"ortho": 1, "diagonal": 2, "diagonal_only": 3}
        if values[0] not in family:
            name = "without_angle" if negate else "with_angle"
            raise ValueError(f"{name} takes an angle in degrees or one of ('ortho', 'diagonal', 'diagonal_only'), got {values[0]!r}")
        return _kernel.port_p3_edge_angle(edges, (1, 0), (1, 0), negate=negate, family=family[values[0]])
    if len(values) == 2 and values[0] is None:
        values[0] = -90
    spelling = values[0]
    values = [float(v) for v in values]  # loop-ok: two scalar bounds
    if any(not -90 <= v <= 90 for v in values):  # loop-ok: scalar parameters
        raise ValueError("edge angles lie within [-90, 90]")
    limit = _kernel.port_p3_edge_angle_limit(edges)
    exact = len(values) == 1
    name = "without_angle" if negate else "with_angle"
    lower = direction(spelling, limit, exact, name)
    upper = lower if exact else direction(values[1], limit, where=name)
    return _kernel.port_p3_edge_angle(edges, lower, upper, exact, negate, absolute)


def ref_p3_corners(self, args, negate):
    """Dispatch a complete polygon column to the existing native corner kernel.

    A merged receiver is answered by the region's own corner walk over its
    stored merged rings (``operations/corner_operation.cpp``, one compiled
    call for the whole layer, the layer's merged region reused as it is);
    an explicitly raw receiver keeps the per-row raw walk.

    Returns
    -------
    Layer
        Edge-pair corner markers.
    """
    from davinci.cpproute import count_route, pair_layer
    name = "without_angle" if negate else "with_angle"
    if len(args) not in (1, 2):
        raise TypeError(f"{name} on polygons takes one angle or two, got {len(args)} arguments")
    if isinstance(args[0], (bool, str)):
        raise TypeError(f"{name}({args[0]!r}) is an EDGE option; a polygon receiver measures a CORNER angle over the whole circle and the reference refuses the word on a polygon layer too")
    lo = float(args[0])
    if len(args) == 2 and isinstance(args[1], (bool, str)):
        raise TypeError(f"{name}({args[1]!r}) is an EDGE option; a polygon receiver measures a CORNER angle over the whole circle and the reference refuses the word on a polygon layer too")
    hi = float(args[1]) if len(args) == 2 else lo + .0001
    if self._raw:
        incoming, outgoing = _kernel.port_p3_corners(self._p3_corner_region(), corner_bound(lo), corner_bound(hi), negate, True)
    else:
        incoming, outgoing = _kernel.port_p3_merged_corners(self._p3_region(), lo, hi, negate)
    count_route("without_angle" if negate else "with_angle")
    return pair_layer(self, incoming, outgoing)


def ref_p3_corner_region(self):
    """Read an explicitly raw receiver's unmerged source rings for the raw corner walk.

    Returns
    -------
    Region
        Native stored or placed rows before their merged view is built.
    """
    from davinci import flatness
    from davinci.cpproute import _key
    from davinci._cpphier import _projection_of
    from davinci.placement import layout_tree, _stored_rings
    projection = _projection_of(self)
    if projection is not None:
        base, rows = projection
        sizes, x, y = layout_tree(self._layout).expand(*_stored_rings(base.select(rows)), host=True, threads=1)
        return _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
    if self._cpp_hollow() or flatness._is_flat_already(self):
        return self._p3_stored_region()
    sizes, x, y = layout_tree(self._layout).expand(*_stored_rings(self), host=True, threads=1)
    return _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)


def ref_p3_area_total(self):
    """Apply raw scalar guards and use the native merged view where representable.

    Returns
    -------
    int
        Exact area in square database units.
    """
    from davinci import flatness
    if not self._cpp_hollow() and flatness._is_flat_already(self):
        value, wide = _kernel.port_p3_raw_area(*self._host_row_vertices(), guard_total=self._raw)
        if self._raw or wide:
            return value
    region = self._p3_region()
    exact = region.exact_area()
    return _kernel.port_p3_total(region, "area") if exact is None else exact


REFERENCES = {"_p3_angle_rows": ref_p3_angle_rows, "_p3_corners": ref_p3_corners,
              "_p3_corner_region": ref_p3_corner_region, "_p3_area_total": ref_p3_area_total}
AREA = inspect.unwrap(vars(p3.Mixin)["area"])


# ----------------------------------------------------- the commands and the comparison

def _calls(raw, layout):
    """This package's commands on one opened scene."""
    layer = scenes.dressed(layout.read_layer(1, 0), raw)
    edges = functools.cache(layer.to_edges)
    return {
        "edges 0": lambda: edges().with_angle(0),
        "edges -45-45": lambda: edges().with_angle(-45, 45),
        "edges open below 0": lambda: edges().with_angle(None, 0),
        "edges open above 30": lambda: edges().with_angle(30, None),
        "edges not 90": lambda: edges().without_angle(90),
        "edges 45 absolute": lambda: edges().with_angle(45, "absolute"),
        "edges 45 True": lambda: edges().with_angle(45, True),
        "edges 0 60 absolute": lambda: edges().with_angle(0, 60, "absolute"),
        "edges ortho": lambda: edges().with_angle("ortho"),
        "edges not diagonal": lambda: edges().without_angle("diagonal"),
        "edges diagonal_only": lambda: edges().with_angle("diagonal_only"),
        "edges family and bound": lambda: edges().with_angle("ortho", 10),
        "edges bogus family": lambda: edges().with_angle("bogus"),
        "edges 100": lambda: edges().with_angle(100),
        "edges bad marker": lambda: edges().with_angle(0, 10, "relative"),
        "edges four": lambda: edges().with_angle(0, 10, 20, 30),
        "corners 90": lambda: layer.with_angle(90),
        "corners not 90": lambda: layer.without_angle(90),
        "corners 45-135": lambda: layer.with_angle(45, 135),
        "corners -90": lambda: layer.with_angle(-90),
        "corners 270-360": lambda: layer.with_angle(270, 360),
        "corners ortho": lambda: layer.with_angle("ortho"),
        "corners 90 absolute": lambda: layer.with_angle(90, "absolute"),
        "corners three": lambda: layer.with_angle(10, 20, 30),
        # area's own body (PY109) on the adopted receiver: a plain read keeps its Layer body
        "area": lambda: AREA(CppLayer.adopt(layer)),
        "area of a selection": lambda: AREA(CppLayer.adopt(layer.select([0, 2]))),
    }


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified", "rectilinear"])
def test_the_angles_corners_and_area_answer_as_the_reference(tmp_path, monkeypatch, plan, width, raw):
    path = scenes.write_scene(tmp_path, plan, width)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, tuple(REFERENCES))
        mine = scenes.calls_outcomes(path, functools.partial(_calls, raw))
    with monkeypatch.context() as patch:
        for name, body in REFERENCES.items():  # loop-ok: four bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = scenes.calls_outcomes(path, functools.partial(_calls, raw))
    assert mine == theirs
    if not (raw and plan == "oblique"):  # a raw read off the quarter turn refuses most commands
        assert mine["area"][0] == "value" and mine["area of a selection"][0] == "value", mine
        assert mine["corners 90"][0] != "raised" and mine["edges ortho"][0] != "raised", mine
        assert mine["corners ortho"][:2] == ("raised", "TypeError")
        assert mine["edges bogus family"][:2] == ("raised", "ValueError")
        assert counts["_p3_angle_rows answered"] >= 8, counts
        assert counts["_p3_corners answered"] >= 4, counts
        assert counts["_p3_area_total answered"] >= 1, counts
    if raw and plan != "oblique":
        assert counts["_p3_corner_region answered"] >= 1, counts  # the raw corner walk's rows
