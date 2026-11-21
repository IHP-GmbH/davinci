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
"""The C++ route's ``covering`` / ``not_covering``, held to KLayout.

One cell holds every case the cover count separates -- a covered box, two
covered boxes (the count), a covered box beside an argument that overlaps
the receiver and sticks out (the veto), a covered box beside an argument
that only touches the receiver from outside (no veto), an argument inside a
receiver's hole, an argument flush with a receiver's edge, an argument equal
to its receiver, and a receiver no argument reaches -- placed plain, rotated
and mirrored, so the deep layers are answered as they are. Each call is
held to the count and area (dbu^2) KLayout 0.30.9 answers for the same
file and the same calls (``_KLAYOUT``).
"""

import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

#: KLayout 0.30.9 on ``_write``'s file, deep mode: ``(flatten.count, area in
#: dbu^2)`` of ``r.covering(a, *counts)`` / ``r.not_covering(a, *counts)``:
#: five of the cell's eight merged receivers cover (once, twice, beside a
#: touching argument, flush, equal), three do not (the veto, the hole, the
#: unreached), in each of the three placements.
_KLAYOUT = {
    ("covering", ()): (15, 15000000),
    ("covering", (2,)): (3, 3000000),
    ("covering", (2, 2)): (3, 3000000),
    ("covering", (1, 1)): (12, 12000000),
    ("not_covering", ()): (9, 7920000),
    ("not_covering", (2,)): (21, 19920000),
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
    settings.mode, settings.flat_ratio_force_flattening = before


def _box(layer, x0, y0, x1, y1):
    """A rectangle on ``layer``/0, dbu.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _cell():
    """The placed cell: receivers on 1/0, arguments on 2/0.

    Returns
    -------
    bytes
        Its elements.
    """
    return b"".join((
        # covered once
        _box(1, 0, 0, 1000, 1000), _box(2, 200, 200, 400, 400),
        # covered twice: the count
        _box(1, 2000, 0, 3000, 1000), _box(2, 2200, 200, 2400, 400),
        _box(2, 2600, 600, 2800, 800),
        # covered, beside an argument overlapping the receiver and sticking
        # out of it: the veto
        _box(1, 4000, 0, 5000, 1000), _box(2, 4200, 200, 4400, 400),
        _box(2, 4900, 400, 5100, 600),
        # covered, beside an argument touching the receiver's edge from
        # outside only: no veto
        _box(1, 6000, 0, 7000, 1000), _box(2, 6200, 200, 6400, 400),
        _box(2, 7000, 400, 7200, 600),
        # a frame (four boxes, one merged polygon with a hole) and an
        # argument inside the hole: not covered
        _box(1, 8000, 0, 9000, 200), _box(1, 8000, 800, 9000, 1000),
        _box(1, 8000, 200, 8200, 800), _box(1, 8800, 200, 9000, 800),
        _box(2, 8400, 400, 8600, 600),
        # an argument flush with the receiver's left edge: covered
        _box(1, 10000, 0, 11000, 1000), _box(2, 10000, 0, 10500, 1000),
        # an argument equal to its receiver: covered
        _box(1, 12000, 0, 13000, 1000), _box(2, 12000, 0, 13000, 1000),
        # a receiver no argument reaches
        _box(1, 14000, 0, 15000, 1000),
    ))


def _write(path):
    """Write the layout: the cell placed plain, rotated and mirrored.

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


def _layers(tmp_path):
    """The receivers and the arguments, read on the current route.

    Returns
    -------
    tuple of Layer
        Receivers, arguments.
    """
    layout = davinci.Layout(_write(str(tmp_path / "cover.gds")))
    return layout.read_layer(1, 0), layout.read_layer(2, 0)


@pytest.mark.parametrize("name,counts", sorted(_KLAYOUT), ids=lambda v: str(v))
def test_the_answer_is_klayouts(route, tmp_path, name, counts):
    rec, arg = _layers(tmp_path)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    got = getattr(rec, name)(arg, *counts)
    assert _count_area(got) == _KLAYOUT[(name, counts)]
    routed = cpproute.route_counts()["cpp"].get(name, 0) - before
    assert routed == 1


def test_covering_and_not_covering_split_the_receivers(route, tmp_path):
    rec, arg = _layers(tmp_path)
    merged = _count_area(rec.merged())
    kept, rest = _count_area(rec.covering(arg)), _count_area(rec.not_covering(arg))
    assert kept[0] + rest[0] == merged[0] and kept[1] + rest[1] == merged[1]


def test_a_bad_count_is_refused_by_the_native_interface(route, tmp_path):
    rec, arg = _layers(tmp_path)
    before = cpproute.route_counts()["fallback"].get("covering", 0)
    with pytest.raises(ValueError):
        rec.covering(arg, 0)
    fallen = cpproute.route_counts()["fallback"].get("covering", 0) - before
    assert fallen == 0


def test_an_edge_argument_is_refused(route, tmp_path):
    rec, arg = _layers(tmp_path)
    with pytest.raises(TypeError):
        rec.covering(arg.to_edges())
