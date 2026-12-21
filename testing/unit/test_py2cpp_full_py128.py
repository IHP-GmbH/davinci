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
"""The density scan and the fill against the reference bodies (67173255).

``density_scan`` built the windows' measurement columns in Python (a property store filled from
two returned columns); the scan now hands them back as the native property store
(``port_p6_density(_properties=True)``, ported earlier) and the body only adds the three scalar
bound columns. The scan's arguments are the interface; ``fill_scan`` converts its spelling once
and runs the native lattice; ``_density_input``, ``_remainder_rows`` and ``_fill_initial_box``
pick the region the kernel reads (merged, raw rows, or the deep subject's placed rows). The scan
is compared with its 67173255 body, copied verbatim, on the flat and the deep density layouts:
every scan form (inverse, padding ignored, explicit origin and count, open, exact and fractional
bounds, raw rows) -- windows and every measurement column -- and its refusals' classes and texts.
``fill_scan`` and the three region helpers are unchanged since 67173255; their answers are frozen
in test_port_p6_fill, and their spelling refusals are held here.
"""
import pytest

from davinci import _kernel, _port_p6_cmds as p6
from davinci.layout import Layout
from test_port_p6_density import _scan_options, answer, layout_path  # noqa: F401 -- the layouts fixture


def base_density_scan(layer, args, kwargs, inverse):
    """``density_scan`` at 67173255, verbatim."""
    from davinci.cpproute import CppLayer, count_route, _width
    from davinci.density import _parse, _dbu_pair
    from davinci.props import Props

    layer = CppLayer.adopt(layer)
    layer._require_kind("polygon")
    scan = _parse(args, kwargs)
    dbu = layer._dbu()
    size = _dbu_pair(scan.size, dbu)
    step = size if scan.step is None else _dbu_pair(scan.step, dbu)
    if step[0] > size[0] or step[1] > size[1]:
        raise ValueError("tile_step larger than the tile_size leaves gaps")
    if scan.padding == "ignore" and scan.boundary is None:
        raise TypeError("with_density(padding_ignore) needs tile_boundary")
    origin = None if scan.origin is None else _dbu_pair(scan.origin, dbu)
    count = None if scan.count is None else (int(scan.count[0]), int(scan.count[1]))
    boundary = None if scan.boundary is None else CppLayer.adopt(scan.boundary)._cpp_region()
    source, other, overlap = p6._density_input(layer)
    handle, num, den = _kernel.port_p6_density(
        source, boundary, size, step, origin, count,
        scan.lo, scan.hi, scan.padding == "ignore", inverse, _width(layer._layout)(0).itemsize * 8,
        other, overlap)
    out = CppLayer.born("polygon", layer, handle, merged=False)
    out._props = Props(len(num))
    out._props.put("density_num2", num)
    out._props.put("density_den2", den)
    out._props.put("density_lo_ppm", p6._ppm(scan.lo, 0))
    out._props.put("density_hi_ppm", p6._ppm(scan.hi, 1_000_000))
    out._props.put("density_mode", int(inverse))
    count_route("without_density" if inverse else "with_density")
    return out


def outcome(call, *args):
    try:
        got = call(*args)
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)
    if isinstance(got, tuple):
        return tuple(answer(g)[0] for g in got)  # loop-ok: placements and remainder
    return answer(got)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("ignore", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("bounds", [(0.1, 0.83), (None, None), (0.1234567, 0.9999999), (0.5,)])
def test_the_scan_matches_the_reference(layout_path, inverse, ignore, explicit, bounds):  # noqa: F811
    results = []
    for body in (p6.density_scan, base_density_scan):  # loop-ok: the pair
        layout = Layout(layout_path)
        native = layout.read_layer(1, 0)
        options = _scan_options(layout.read_layer(2, 0), ignore, explicit)
        results.append(outcome(body, native, bounds, options, inverse))
    assert results[0] == results[1]


@pytest.mark.parametrize("raw", [False, True])
def test_raw_rows_and_refusals_match_the_reference(layout_path, raw):  # noqa: F811
    cases = [((0.1, 0.9), dict(tile_size=(5, 5))), ((0.1,), dict(tile_size=(5, 5), tile_step=(6, 6))),
             ((0.1, 0.9), dict(tile_size=(5, 5), padding="ignore")), ((), dict(tile_size=(3, 4)))]
    for args, kwargs in cases:  # loop-ok: the cases
        results = []
        for body in (p6.density_scan, base_density_scan):  # loop-ok: the pair
            layout = Layout(layout_path)
            native = layout.read_layer(1, 0)
            results.append(outcome(body, native.raw() if raw else native, args, dict(kwargs), False))
        assert results[0] == results[1], (args, kwargs)


FILL_REFUSALS = (
    (dict(box=(0, 0, 0.5, 0.5), hstep=-0.6), ValueError, "the row step must have a positive x"),
    (dict(box=(0, 0, 0, 0.5)), ValueError, "fill's footprint must have area"),
    (dict(box=(0, 0, 0.5, 0.5), origin=(0, 0), multi=True), TypeError, "multi repeats the AUTO origin"),
    (dict(box=(0, 0, 0.5)), TypeError, "fill's box is \\(x0, y0, x1, y1\\)"),
)


@pytest.mark.parametrize("kwargs, error, text", FILL_REFUSALS)
def test_the_fill_refuses_as_the_base(layout_path, kwargs, error, text):  # noqa: F811
    """The fill's spelling refusals (unchanged since 67173255; its answers are frozen in test_port_p6_fill)."""
    native = Layout(layout_path).read_layer(1, 0)
    for left in (False, True):  # loop-ok: both forms
        with pytest.raises(error, match=text):
            p6.fill_scan(native, kwargs["box"], kwargs.get("hstep"), kwargs.get("vstep"), kwargs.get("origin"),
                         None, None, kwargs.get("multi", False), left)
