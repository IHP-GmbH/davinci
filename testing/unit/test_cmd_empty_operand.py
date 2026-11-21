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
"""Every relation and boolean against an EMPTY operand, on the C++ route.

An empty operand is answered without the work the full path does for it
(``_cppcmds._boolean_of`` for the booleans), and that shortcut
must give the full path's answer EXACTLY -- the same rings, raw where the
full path keeps the subject's rows, merged where it merges them. So each
command runs four ways on a deep layout (a cell placed plain, rotated,
mirrored and as an array, plus the top's own box overlapping a copy):

* subject RAW (the read) or MERGED (``merged()``);
* the empty operand on the RIGHT (``s.inside(e)``) or the LEFT
  (``e.inside(s)``);
* the empty operand ABSENT from the file, or -- beside the raw subject --
  DERIVED (a selection that keeps nothing);

and is held to two oracles:

* THE FULL PATH: for an empty right operand, the same command against a
  FAR partner -- a box that meets nothing, so the kernel runs every stage
  and keeps all rows or none -- must answer the same multiset of rings;
* KLAYOUT 0.30.9 (flat ``Region``, merged semantics, computed here): the
  area the answer covers must be the one KLayout's answer covers, XOR
  empty. A selection keeps all of a merged polygon or none of it, and
  against an empty operand every form keeps all rows or none, so the
  covered area decides the answer whatever form the rows are in.

The subject holds what the output collapse and the cut search see: two
abutting boxes, two overlapping ones, a byte-identical pair, an L, a T,
a holed square (one keyhole ring) and a triangle (a sloped edge).
"""

import klayout.db as kdb
import pytest

import davinci
from davinci.settings import settings

pytestmark = [pytest.mark.host, pytest.mark.slow]

#: The selections that read an argument layer, deck spellings.
_SELECTIONS = ("inside", "not_inside", "outside", "not_outside",
               "overlapping", "not_overlapping", "interacting",
               "not_interacting", "covering", "not_covering",
               "select_inside", "select_not_inside", "select_overlapping",
               "select_not_overlapping", "select_interacting",
               "select_not_interacting")

#: The booleans, as ``f(a, b)`` on our layers and on KLayout regions.
_BOOLEANS = {
    "and": (lambda a, b: a & b, lambda a, b: a & b),
    "not": (lambda a, b: a - b, lambda a, b: a - b),
    "or": (lambda a, b: a | b, lambda a, b: a | b),
    "xor": (lambda a, b: a.xor(b), lambda a, b: a ^ b),
    "join": (lambda a, b: a.join(b), lambda a, b: a + b),
}

#: The forms whose answer against a far partner differs from the answer
#: against an empty one (the far box joins the union), so the full-path
#: oracle does not apply; KLayout does.
_FAR_CHANGES = ("or", "xor", "join")


@pytest.fixture(scope="module")
def gds(tmp_path_factory):
    """The layout: subject on 1/0 in a placed cell and the top, far box 5/0.

    Returns
    -------
    str
        The GDS path. Layer 9/0 is absent.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top, cell = ly.create_cell("TOP"), ly.create_cell("A")
    subject, far = ly.layer(1, 0), ly.layer(5, 0)
    for box in ((0, 0, 1000, 1000), (1000, 0, 2000, 1000),
                (3000, 0, 4000, 1000), (3500, 500, 4500, 1500),
                (5000, 0, 6000, 1000), (5000, 0, 6000, 1000)):
        cell.shapes(subject).insert(kdb.Box(*box))
    for pts in ([(7000, 0), (9000, 0), (9000, 500), (7500, 500), (7500, 2000),
                 (7000, 2000)],
                [(10000, 1500), (13000, 1500), (13000, 2000), (11800, 2000),
                 (11800, 4000), (11200, 4000), (11200, 2000), (10000, 2000)],
                [(20000, 0), (21000, 0), (20500, 800)]):
        cell.shapes(subject).insert(
            kdb.Polygon([kdb.Point(px, py) for px, py in pts]))
    donut = kdb.Polygon(kdb.Box(15000, 0, 18000, 3000))
    donut.insert_hole(kdb.Box(16000, 1000, 17000, 2000))
    cell.shapes(subject).insert(donut)
    for trans in (kdb.Trans(0, 0), kdb.Trans(1, False, 40000, 0),
                  kdb.Trans(0, True, 0, 30000)):
        top.insert(kdb.CellInstArray(cell.cell_index(), trans))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, 60000),
                                 kdb.Vector(25000, 0), kdb.Vector(0, 6000),
                                 2, 2))
    top.shapes(subject).insert(kdb.Box(500, 500, 1500, 1500))
    top.shapes(far).insert(kdb.Box(900000, 900000, 900100, 900100))
    path = str(tmp_path_factory.mktemp("empty") / "empty.gds")
    ly.write(path)
    return path


@pytest.fixture(params=["cpp"])
def route(request):
    """Each test on the C++ route, deep, the session's settings afterwards.

    Yields
    ------
    str
        The route.
    """
    before = (settings.mode, settings.device,
              settings.flat_ratio_force_flattening)
    settings.mode = "deep"
    settings.device = "cpu"
    # these cells are far too small to stay deep otherwise
    settings.flat_ratio_force_flattening = 0.0
    yield request.param
    (settings.mode, settings.device,
     settings.flat_ratio_force_flattening) = before


def _rings(layer):
    """A layer's flat answer as a sorted tuple of rings, each from its least
    vertex in its own direction -- equal exactly when the rows are."""
    flat = layer.as_flat()
    if int(flat.size) == 0:
        return ()
    x, y, sizes, off = (t.tolist() for t in flat.row_vertices())
    out = []
    for size, at in zip(sizes, off):
        pts = list(zip(x[at:at + size], y[at:at + size]))
        k = pts.index(min(pts))
        out.append(tuple(pts[k:] + pts[:k]))
    return tuple(sorted(out))


def _region(rings):
    """KLayout region of a ring tuple."""
    region = kdb.Region()
    for ring in rings:
        region.insert(kdb.SimplePolygon(
            [kdb.Point(px, py) for px, py in ring], False))
    return region


def _operands(gds, flavour, empty):
    """The subject, the empty operand and the far partner, read fresh.

    Returns
    -------
    tuple of Layer
        ``(subject, empty, far)``.
    """
    layout = davinci.Layout(gds)
    subject = layout.read_layer(1, 0)
    if flavour == "merged":
        subject = subject.merged()
    far = layout.read_layer(5, 0)
    gone = layout.read_layer(9, 0) if empty == "absent" else far.inside(subject)
    return subject, gone, far


#: KLayout layouts by path, kept alive: a region read through a shape
#: iterator reads the layout lazily and is empty once the layout is gone.
_KLAYOUTS = {}


def _klayout(gds, form, side, flavour):
    """KLayout 0.30.9's flat answer for the same call."""
    ly = _KLAYOUTS.get(gds)
    if ly is None:
        ly = _KLAYOUTS[gds] = kdb.Layout()
        ly.read(gds)
    subject = kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(1, 0)))
    if flavour == "merged":
        subject = subject.merged()
    a, b = (subject, kdb.Region()) if side == "right" \
        else (kdb.Region(), subject)
    if form in _BOOLEANS:
        return _BOOLEANS[form][1](a, b)
    return getattr(a, form.replace("select_", ""))(b)


def _call(form):
    """Our command as ``f(a, b)``."""
    if form in _BOOLEANS:
        return _BOOLEANS[form][0]
    return lambda a, b: getattr(a, form)(b)


@pytest.mark.parametrize("flavour,empty", [("raw", "absent"),
                                           ("raw", "derived"),
                                           ("merged", "absent")])
@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("form", _SELECTIONS + tuple(_BOOLEANS))
def test_the_empty_answer_is_the_full_paths_and_klayouts(
        route, gds, form, side, flavour, empty):
    subject, gone, far = _operands(gds, flavour, empty)
    call = _call(form)
    got = _rings(call(subject, gone) if side == "right"
                 else call(gone, subject))
    if side == "right" and form not in _FAR_CHANGES:
        subject2, _gone, far2 = _operands(gds, flavour, empty)
        assert got == _rings(call(subject2, far2)), \
            "the empty answer is the full path's, row for row"
    if side == "left" and form in _SELECTIONS:
        assert got == (), "an empty subject selects nothing"
    want = _klayout(gds, form, side, flavour)
    assert (_region(got).merged() ^ want.merged()).area() == 0
