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
"""The C++ route's polygon ``inside`` / ``not_inside``: containment by area.

A merged receiver polygon lies in the argument's closure iff it shares no
area with ``receiver - argument``; the route answers that way when both
regions are rectilinear. The layout holds every case the test separates:
containment, a receiver flush with the argument's outline from inside, one
touching it from outside along an edge, a straddle, a receiver covered only
by the UNION of two abutting argument boxes, a receiver that exactly fills
a HOLE of the argument (every vertex and every edge on the outline, yet
outside), a holed receiver inside a plain argument and inside an argument
of the same holed shape drawn in other pieces, and a receiver whose cover
leaves one corner notch open. The cell is placed plain, rotated, mirrored
and as an array, and two argument boxes in the top cell cover one placed
copy's straddling receiver and its outside-touching one, so the copies
answer differently. A sloped pair on its own layers keeps the exact
predicate.

Each command is held to the flat count and the area
(dbu^2) KLayout 0.30.9 answers for the same file and the same calls in
deep mode (``_KLAYOUT``).
"""

import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

#: KLayout 0.30.9 on ``_write``'s file, deep mode: ``(flat count, area in
#: dbu^2)`` of ``r.inside(a)`` / ``r.not_inside(a)`` for receivers 1/0 and
#: arguments 2/0, and for the sloped pair 4/0 against 5/0. Seven copies of
#: nine merged receivers: five of them inside in every copy, and the plain
#: copy's straddler and outside-toucher made inside by the top's boxes (flat
#: mode answers the same).
_KLAYOUT = {
    "inside": (37, 33500000),
    "not_inside": (26, 26000000),
    "sloped_inside": (1, 500000),
    "sloped_not_inside": (1, 500000),
    # 6/0 against 7/0 (`_mixed`): the box well inside and the one with a
    # corner on the slope abut, one merged polygon; the one-dbu poke, the
    # straddler and the outside-toucher are not inside
    "mixed_inside": (2, 1050000),
    "mixed_not_inside": (3, 660500),
}


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(params=["cpp"])
def route(request):
    """Each test in deep mode, the session's mode afterwards.

    Yields
    ------
    str
        The route.
    """
    before = (settings.mode, settings.flat_ratio_force_flattening)
    settings.mode = "deep"
    settings.flat_ratio_force_flattening = 0.0
    yield request.param
    (settings.mode, settings.flat_ratio_force_flattening) = before


def _box(layer, x0, y0, x1, y1):
    """A rectangle on ``layer``/0, dbu.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _frame(layer, x0, y0, x1, y1, w):
    """A square frame of width ``w`` drawn as four abutting boxes.

    Returns
    -------
    bytes
        Its four BOUNDARY elements; merged, one polygon with one hole.
    """
    return b"".join((
        _box(layer, x0, y0, x1, y0 + w), _box(layer, x0, y1 - w, x1, y1),
        _box(layer, x0, y0 + w, x0 + w, y1 - w),
        _box(layer, x1 - w, y0 + w, x1, y1 - w),
    ))


def _cell():
    """The placed cell: receivers on 1/0, arguments on 2/0.

    Returns
    -------
    bytes
        Its elements.
    """
    return b"".join((
        # contained; flush from inside on three sides
        _box(1, 0, 0, 1000, 1000), _box(2, -100, -100, 1100, 1100),
        _box(1, 2000, 0, 3000, 1000), _box(2, 2000, 0, 3500, 1000),
        # touching from outside along an edge; straddling
        _box(1, 4000, 0, 5000, 1000), _box(2, 5000, 0, 5500, 1000),
        _box(1, 6000, 0, 7000, 1000), _box(2, 6500, 0, 7500, 1000),
        # covered only by the union of two abutting argument boxes
        _box(1, 8000, 0, 9000, 1000), _box(2, 7900, -100, 8500, 1100),
        _box(2, 8500, -100, 9100, 1100),
        # exactly filling the hole of an argument frame
        _frame(2, 10000, -250, 11500, 1250, 250),
        _box(1, 10250, 0, 11250, 1000),
        # a holed receiver inside a plain argument, and inside an argument
        # of its own holed shape drawn in other pieces
        _frame(1, 12000, 0, 13000, 1000, 250),
        _box(2, 11900, -100, 13100, 1100),
        _frame(1, 14000, 0, 15000, 1000, 250),
        _box(2, 14000, 0, 14250, 1000), _box(2, 14750, 0, 15000, 1000),
        _box(2, 14250, 0, 14750, 250), _box(2, 14250, 750, 14750, 1000),
        # a cover that leaves the top-right notch open
        _box(1, 16000, 0, 17000, 1000), _box(2, 15900, -100, 17100, 900),
        _box(2, 15900, 900, 16900, 1100),
    ))


def _sloped():
    """A sloped receiver pair on 4/0 and 5/0, in the top cell.

    Returns
    -------
    bytes
        A triangle inside a box, and a triangle crossing one.
    """
    return b"".join((
        g.boundary(4, 0, [(0, 90000), (1000, 90000), (0, 91000)]),
        _box(5, -100, 89900, 1100, 91100),
        g.boundary(4, 0, [(3000, 90000), (4000, 90000), (3000, 91000)]),
        _box(5, 3000, 90000, 3600, 91000),
    ))


def _mixed():
    """Boxes on 6/0 against an argument on 7/0 holding one sloped polygon.

    Returns
    -------
    bytes
        A quadrilateral cut at 45 degrees (``x - y <= -2000`` relative to
        its origin, 3000 <= y <= 5000) with four boxes: one well inside,
        one whose corner lies ON the slope, one whose corner pokes past it
        by one dbu (half a dbu^2 outside), one straddling it; and a plain
        argument box holding a fifth box and touching a sixth from outside.
    """
    base = 100000
    return b"".join((
        g.boundary(7, 0, [(base, base + 3000), (base + 1000, base + 3000),
                          (base + 3000, base + 5000), (base, base + 5000)]),
        _box(6, base + 100, base + 3100, base + 600, base + 3600),
        _box(6, base + 500, base + 3600, base + 1600, base + 4100),
        _box(6, base + 1800, base + 4200, base + 2201, base + 4700),
        _box(6, base + 1000, base + 3050, base + 1600, base + 3400),
        _box(7, base + 5000, base, base + 7000, base + 2000),
        _box(6, base + 5500, base + 500, base + 6000, base + 1000),
        _box(6, base + 7000, base + 500, base + 7500, base + 1000),
    ))


def _write(path):
    """Write the layout: the cell placed four ways, arguments in the top.

    Parameters
    ----------
    path : str
        The GDS file.

    Returns
    -------
    str
        ``path``.
    """
    top = b"".join((
        g.sref("A", 0, 0),
        g.sref("A", 40000, 0, angle=90.0),
        g.sref("A", 0, 20000, reflect=True),
        g.aref("A", 0, 40000, 2, 2, 20000, 5000),
        # the plain copy's straddler and outside-toucher covered from the top
        _box(2, 5900, -50, 7100, 1050), _box(2, 3950, -50, 5050, 1050),
        _sloped(), _mixed(),
    ))
    return _layoutgen.write(path, g.library(
        g.structure("A", _cell()) + g.structure("TOP", top)))


def _count_area(layer):
    """``(polygons, area)`` of a layer's flat projection.

    Returns
    -------
    tuple of int
        The flat rows' count and the area in dbu^2.
    """
    flat = layer.as_flat()
    return int(flat.size), int(layer.area().value) if flat.size else 0


def _layers(tmp_path, receivers=1, arguments=2):
    """A receiver and an argument layer.

    Returns
    -------
    tuple of Layer
        Receivers, arguments.
    """
    layout = davinci.Layout(_write(str(tmp_path / "inside.gds")))
    return layout.read_layer(receivers, 0), layout.read_layer(arguments, 0)


@pytest.mark.parametrize("name", ["inside", "not_inside"])
def test_the_rectilinear_containment(route, tmp_path, name):
    rec, arg = _layers(tmp_path)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    got = getattr(rec, name)(arg)
    assert _count_area(got) == _KLAYOUT[name]
    routed = cpproute.route_counts()["cpp"].get(name, 0) - before
    assert routed == 1


@pytest.mark.parametrize("name", ["inside", "not_inside"])
def test_a_sloped_pair_keeps_the_exact_predicate(route, tmp_path, name):
    rec, arg = _layers(tmp_path, 4, 5)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    got = getattr(rec, name)(arg)
    assert _count_area(got) == _KLAYOUT["sloped_" + name]
    assert cpproute.route_counts()["cpp"].get(name, 0) == before + 1


@pytest.mark.parametrize("name", ["inside", "not_inside"])
def test_a_sloped_argument_polygon_is_split_off(route, tmp_path, name):
    rec, arg = _layers(tmp_path, 6, 7)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    got = getattr(rec, name)(arg)
    assert _count_area(got) == _KLAYOUT["mixed_" + name]
    routed = cpproute.route_counts()["cpp"].get(name, 0) - before
    assert routed == 1


def test_the_answers_partition_the_receiver(route, tmp_path):
    rec, arg = _layers(tmp_path)
    yes, no = _count_area(rec.inside(arg)), _count_area(rec.not_inside(arg))
    merged = _count_area(rec.merged())
    assert (yes[0] + no[0], yes[1] + no[1]) == merged
