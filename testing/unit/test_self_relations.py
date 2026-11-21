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
"""A layer related to itself, to its merged view, or to a selection of it.

Under merged semantics a polygon is its own partner: it interacts with,
overlaps, covers and lies inside itself. KLayout 0.30.9 in deep mode
answers so in every form below, and so does its flat mode except for one
form (an already-merged region related to the very same object, which
flat mode excludes); deep mode is the reference here, and it is also
the answer by hand. A form like ``a.not_interacting(a.interacting(b))``
depends on it: the inner answer's polygons are rows of ``a``'s merged
view, and each of them must be removed by the outer relation.

Only between two RAW operands is a stored row kept from being its own
partner (``test_cmd_covering.py``'s stored replay pins that). Raw forms
are not exercised here: the reference does not answer them one way --
in deep mode a raw layer counts itself as its own partner, yet a raw
lone box does not cover its own merged polygon, and flat mode excludes
self in every raw form.

The layout: a leaf with two boxes on 1/0, a box over one of them on 2/0,
a box with a box inside it and a lone box on 3/0 (one merged polygon and
a lone one), placed three times (one turned, one mirrored), and a probe
box on 9/0 over the first placement. Every answer is compared, as
merged geometry, with KLayout's deep answer on the same file.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci.settings import settings

RELATIONS = ("interacting", "not_interacting", "inside", "not_inside",
             "outside", "not_outside", "overlapping", "not_overlapping",
             "covering", "not_covering")


def _forms(a, probe, merged):
    """The pair forms, as ``name -> (receiver, argument)`` thunks.

    Parameters
    ----------
    a : object
        The layer (davinci) or region (KLayout).
    probe : object
        The probe layer or region.
    merged : callable
        ``x -> x merged``, in that engine's terms.

    Returns
    -------
    dict
        Form name -> zero-argument callable returning the operand pair.
    """
    def same(x):
        return x, x

    return {
        "self": lambda: (a, a),
        "self_vs_view": lambda: (a, merged(a)),
        "view_vs_self": lambda: (merged(a), a),
        "view_vs_view": lambda: (merged(a), merged(a)),
        "one_view_twice": lambda: same(merged(a)),
        "derived_vs_itself": lambda: same(a & a),
        "self_vs_selection": lambda: (a, a.interacting(probe)),
        "selection_vs_self": lambda: (a.interacting(probe), a),
    }


def _write(path, hier):
    """The layout, placed three times (``hier``) or drawn once in TOP."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    leaf = ly.create_cell("LEAF") if hier else top
    shapes = {1: [(0, 0, 100, 100), (300, 0, 400, 100)],
              2: [(50, 50, 200, 200)],
              3: [(0, 400, 100, 500), (20, 420, 40, 440), (600, 600, 620, 620)]}
    for ln, boxes in shapes.items():                 # loop-ok: fixture
        for box in boxes:                            # loop-ok: fixture
            leaf.shapes(ly.layer(ln, 0)).insert(kdb.Box(*box))
    if hier:
        for k in range(3):                           # loop-ok: fixture
            top.insert(kdb.CellInstArray(leaf.cell_index(),
                                         kdb.Trans(k, k == 1, k * 1000, 0)))
    top.shapes(ly.layer(9, 0)).insert(kdb.Box(-50, -50, 120, 650))
    ly.write(path)


def _kl_answers(path):
    """KLayout 0.30.9 deep: every (layer, form, relation) answer, merged."""
    ly = kdb.Layout()
    ly.read(path)
    dss = kdb.DeepShapeStore()
    top = ly.top_cell()

    def read(ln):
        return kdb.Region(top.begin_shapes_rec(ly.layer(ln, 0)), dss)

    out = {}
    probe = read(9)
    for ln in (1, 2, 3):                             # loop-ok: fixture
        for name, make in _forms(read(ln), probe, lambda r: r.merged()).items():
            for rel in RELATIONS:                    # loop-ok: fixture
                r, s = make()
                out[ln, name, rel] = getattr(r, rel)(s).merged()
    return out, dss


@pytest.fixture(scope="module", params=["hier", "flat"])
def case(request, tmp_path_factory):
    """The file, its form, and KLayout's answers."""
    path = str(tmp_path_factory.mktemp("selfrel") / f"{request.param}.gds")
    _write(path, request.param == "hier")
    answers, dss = _kl_answers(path)
    yield path, request.param, answers
    del dss


def _region_of(layer):
    """A davinci polygon layer's FLAT projection as a merged KLayout region.

    A deep answer's own rows are stored rows in their cells' frames, so the
    projection the route builds (``cpproute.region_of``) is what is compared.
    """
    from davinci.cpproute import region_of

    x, y, sizes = (v.tolist() for v in region_of(layer).rings())
    region, off = kdb.Region(), 0
    for n in sizes:                                  # loop-ok: rows
        region.insert(kdb.SimplePolygon([kdb.Point(x[off + i], y[off + i])
                                         for i in range(n)], True))
        off += n
    return region.merged()


@pytest.mark.parametrize("form", list(_forms(None, None, None)))
@pytest.mark.parametrize("ln", (1, 2, 3))
def test_a_polygon_is_its_own_partner(case, ln, form):
    """Every relation of every form, against KLayout deep, as geometry."""
    path, kind, answers = case
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99 if kind == "hier" else was
    try:
        layout = davinci.Layout(path)
        a, probe = layout.read_layer(ln, 0), layout.read_layer(9, 0)
        if kind == "hier":
            from davinci import flatness
            assert flatness.prefers_deep(a), "routed flat; the case tests nothing"
        make = _forms(a, probe, lambda x: x.merged())[form]
        wrong = []
        for rel in RELATIONS:                        # loop-ok: relations
            r, s = make()
            got = _region_of(getattr(r, rel)(s))
            want = answers[ln, form, rel]
            if not (got ^ want).is_empty():
                wrong.append(f"{rel}: {got.count()} polygons, KLayout {want.count()}")
        assert wrong == []
    finally:
        settings.flat_ratio_force_flattening = was
