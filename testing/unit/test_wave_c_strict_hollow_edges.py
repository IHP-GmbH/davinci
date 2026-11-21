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
"""A hollow route answer is declined by the deep-receiver gates without being built.

A C++ command's answer holds only its handle: its rows are flat top-frame
geometry, never a deep edge owner's and always their own flat projection. The
gates of ``flatness`` (``_deep_edge_owner``, ``_is_flat_already`` and their
callers ``prefers_deep`` / ``can_flatten`` / ``as_flat``) used to read Layer
slots such an answer has not set, and the first read built the whole layer and
kept it (GF180 V2.3c: +160-215 MiB per rule, for a distance check whose edges
were the handle all along). Counter test (W324): ``CppLayer._cpp_materialise``
is counted and must stay at zero for the hollow answers; every answer equals
klayout.db's on the same hierarchy.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import flatness
from davinci.cpproute import CppLayer
from davinci.settings import settings
from hiercorpus.compare import flat_difference

pytestmark = [pytest.mark.host]

#: Placements of one LEAF cell: identity, mirrored, mirrored quarter turn, three-quarter turn.
PLACEMENTS = [kdb.ICplxTrans(1, 0, False, 0, 0), kdb.ICplxTrans(1, 0, True, 0, 3000),
              kdb.ICplxTrans(1, 90, True, 4000, 0), kdb.ICplxTrans(1, 270, False, 8000, 3000)]

#: (engine call on the edge answer(s), reference call on klayout.db Edges); distances in um / dbu.
CHECKS = {
    "width": (lambda e, _o: e.width(0.15), lambda e, _o: e.width_check(150)),
    "space": (lambda e, _o: e.space(0.3), lambda e, _o: e.space_check(300)),
    "separation": (lambda e, o: e.separation(o, 0.25), lambda e, o: e.separation_check(o, 250)),
    "enclosed": (lambda e, o: e.enclosed(o, 0.2), lambda e, o: e.inside_check(o, 200)),
}


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    monkeypatch.setattr(settings, "threads", 1)


def _write(tmp_path):
    """LEAF (layers 1 and 3) placed four ways; a top-level layer-2 box cuts layer 1, layer 4 cuts layer 3."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("LEAF")
    one, three = leaf.shapes(layout.layer(1, 0)), leaf.shapes(layout.layer(3, 0))
    one.insert(kdb.Box(0, 0, 400, 200))
    one.insert(kdb.Box(500, 0, 620, 900))
    one.insert(kdb.Polygon([kdb.Point(*p) for p in
                            ((800, 0), (800, 500), (900, 500), (900, 100), (1200, 100), (1200, 0))]))
    three.insert(kdb.Box(-150, -150, 1400, 1100))
    for trans in PLACEMENTS:
        top.insert(kdb.CellInstArray(leaf.cell_index(), trans))
    top.shapes(layout.layer(2, 0)).insert(kdb.Box(-2000, -2000, 12000, 6000))
    top.shapes(layout.layer(4, 0)).insert(kdb.Box(-2000, -2000, 12000, 6000))
    path = tmp_path / "hollow.gds"
    layout.write(str(path))
    return path


def _reference(path):
    """klayout.db's ((1 & 2).edges(), (3 & 4).edges()) over the flattened design."""
    layout = kdb.Layout()
    layout.read(str(path))
    top = layout.top_cell()

    def region(layer):
        return kdb.Region(top.begin_shapes_rec(layout.layer(layer, 0)))

    return (region(1) & region(2)).edges(), (region(3) & region(4)).edges(), layout


def _hollow_answers(path):
    engine = davinci.Layout(str(path), top_cell="TOP")
    mine = engine.read_layer(1, 0) & engine.read_layer(2, 0)
    theirs = engine.read_layer(3, 0) & engine.read_layer(4, 0)
    return engine, mine, theirs


def _counting(monkeypatch):
    built = []
    materialise = CppLayer._cpp_materialise

    def counted(self):
        built.append(self)
        return materialise(self)

    monkeypatch.setattr(CppLayer, "_cpp_materialise", counted)
    return built


def _hollow(layer):
    return isinstance(layer, CppLayer) and layer._cpp_hollow()


@pytest.mark.parametrize("check", sorted(CHECKS))
def test_a_hollow_edge_answer_is_checked_unbuilt(tmp_path, monkeypatch, check):
    """``to_edges`` of a C++ boolean, then a distance check: the edges' handle answers, nothing is built."""
    path = _write(tmp_path)
    _engine, mine, theirs = _hollow_answers(path)
    edges, other = mine.to_edges(), theirs.to_edges()
    assert _hollow(edges) and _hollow(other)  # the case under test
    built = _counting(monkeypatch)
    got = CHECKS[check][0](edges, other)
    assert not [layer for layer in built if layer is edges or layer is other]
    want_edges, want_other, keep = _reference(path)
    assert flat_difference(got, CHECKS[check][1](want_edges, want_other), exact=False) is None
    assert keep.top_cell() is not None


@pytest.mark.parametrize("kind", ["polygon", "edge"])
def test_the_flatness_gates_build_nothing_for_a_hollow_answer(tmp_path, monkeypatch, kind):
    """Each gate's answer for a hollow layer, asked unbuilt, equals its answer once the rows exist."""
    path = _write(tmp_path)
    _engine, mine, _theirs = _hollow_answers(path)
    layer = mine if kind == "polygon" else mine.to_edges()
    assert _hollow(layer)
    built = _counting(monkeypatch)
    unbuilt = (flatness._deep_edge_owner(layer), flatness._is_flat_already(layer),
               flatness.prefers_deep(layer), flatness.can_flatten(layer))
    assert not any(b is layer for b in built)
    assert flatness.as_flat(layer) is layer
    assert not any(b is layer for b in built)
    layer._cpp_materialise()  # the rows now exist: the slot-reading answers
    full = (flatness._deep_edge_owner(layer), flatness._is_flat_already(layer),
            flatness.prefers_deep(layer), flatness.can_flatten(layer))
    assert unbuilt == full == (False, True, False, True)
