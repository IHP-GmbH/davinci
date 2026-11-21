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
"""A large union mostly apart from its partner, kept as parts on the C++ route.

``drawn | filler`` -- a metal's polygons and its fill squares -- is answered
as ``A``, less ``A``'s polygons near ``B``, plus their union with ``B``
(``davinci._cppparted``) until a command needs its polygons. Held here
against the union computed at once (the switch ``_PARTED_MIN`` None), on a
deep layout whose fill squares lie apart from the drawn polygons, beside
them along an edge, at a corner, overlapping them and inside a frame's
hole:

- ``area()`` and every density scan of the deck's forms, on the union and
  on the union less an empty layer, are the same numbers, and neither
  computes the union;
- the rows and the merged view, once a command reads them, are the same
  rows in the same order; so are ``- slit``, ``& other`` and ``| other``;
- only a qualifying union is parted: sloped operands, a partner near more
  than a quarter of the polygons, and a small union are computed at once;
- ``forget()`` drops the parts without computing the union.
"""

import numpy as np
import pytest

import klayout.db as kdb

import davinci
from davinci import _cppparted, _kernel
import _numpy_density_oracle as density
from davinci._cppparted import PartedUnion
from davinci.cpproute import _ROUTED
from davinci.settings import settings

pytestmark = pytest.mark.host

#: The deck's scans in microns, as ``test_cpproute_density`` runs them.
SCANS = [
    ((0.2, 0.6), dict(tile_size=(2.0, 2.0), tile_step=(1.0, 1.0), tile_origin=(-0.5, -0.5),
                      tile_count=(12, 12), padding="zero")),
    ((None, 0.35), dict(tile_size=(1.7, 2.3), tile_step=(0.85, 1.15))),
    ((0.1, None), dict(tile_size=(3.0, 3.0), tile_step=(1.5, 1.5), tile_origin=(0.0, 0.0),
                       tile_count=(1, 5))),
]


def _write_layout(path, sloped=False, crowded=False, touching=True):
    """A deep layout: drawn rows in a cell placed twice (8/0), fillers at top (8/22), a slit (8/24).

    The drawn rows are a frame and 60 small boxes (``sloped``: one
    slanted bar more). The fillers are 80 squares on a pitch apart from
    them, plus one beside a box along its edge, one at a box's corner, one
    across a box (left out when ``touching`` is False) and one in the frame's
    hole; ``crowded`` puts a filler on
    most boxes instead.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, fil, slt = layout.layer(8, 0), layout.layer(8, 22), layout.layer(8, 24)
    top, cell = layout.create_cell("TOP"), layout.create_cell("ROWS")
    frame = kdb.Polygon(kdb.Box(0, 0, 3000, 3000))
    frame.insert_hole(kdb.Box(400, 400, 2600, 2600))
    cell.shapes(drw).insert(frame)
    boxes = [kdb.Box(4000 + 300 * (k % 10), 200 + 300 * (k // 10), 4150 + 300 * (k % 10),
                     330 + 300 * (k // 10)) for k in range(60)]  # loop-ok: fixture
    for box in boxes:  # loop-ok: fixture
        cell.shapes(drw).insert(box)
    if sloped:
        cell.shapes(drw).insert(kdb.Polygon([kdb.Point(7600, 100), kdb.Point(7700, 100),
                                             kdb.Point(7900, 900), kdb.Point(7800, 900)]))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 9000)))
    for k in range(80):  # loop-ok: fixture
        x, y = 200 + 250 * (k % 40), 3800 + 300 * (k // 40)
        top.shapes(fil).insert(kdb.Box(x, y, x + 100, y + 100))
    if touching:
        top.shapes(fil).insert(kdb.Box(4150, 200, 4250, 330))   # along a box's right edge
        top.shapes(fil).insert(kdb.Box(4450, 330, 4550, 430))   # at a box's corner
        top.shapes(fil).insert(kdb.Box(4900, 230, 5000, 300))   # across a box
    top.shapes(fil).insert(kdb.Box(1000, 1000, 1500, 1500))  # in the frame's hole
    if crowded:
        for box in boxes[:40]:  # loop-ok: fixture
            top.shapes(fil).insert(kdb.Box(box.left + 20, box.bottom + 20, box.left + 60, box.bottom + 60))
    top.shapes(slt).insert(kdb.Box(4020, 220, 4060, 260))
    layout.write(str(path))


@pytest.fixture(name="routed")
def _routed(monkeypatch):
    """Deep, on the CPU; any union large enough to part."""
    before = settings.mode, settings.device
    settings.mode, settings.device = "deep", "cpu"
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", 0)
    monkeypatch.setattr(_cppparted, "_ONLY_WHEN_MEMORY_BINDS", False)
    monkeypatch.setattr(density.DensityMixin, "_density_scan", _no_python_scan)
    yield monkeypatch
    settings.mode, settings.device = before


def _no_python_scan(*args, **kwargs):
    """A parted scan must execute in the compiled density implementation."""
    raise AssertionError("preserved density execution reached")


def _rows(layer):
    """A layer's rows, in order: x, y and sizes as lists."""
    return tuple(np.asarray(c).astype(np.int64).tolist() for c in (layer.x, layer.y, layer.sizes))


def _scan(out):
    """A density scan's answer: its rows and every measurement beside them."""
    return _rows(out), {name: np.asarray(out._props.column(name)).tolist() for name in out._props.names()}


def _readings(layout):
    """Area and every scan of the union and of the union less an empty layer, before any settles."""
    drw, fil = layout.read_layer(8, 0), layout.read_layer(8, 22)
    empty = layout.read_layer(8, 99)
    union = drw | fil
    material = union - empty
    got = [union.area().value, material.area().value]
    before = _kernel.port_p6_stats()[0]
    for receiver in (union, material):  # loop-ok: two layers
        for bounds, options in SCANS:  # loop-ok: three scans
            got.append(_scan(receiver.with_density(*bounds, **options)))
            got.append(_scan(receiver.without_density(*bounds, **options)))
    assert _kernel.port_p6_stats()[0] == before + 12
    return union, material, got


@pytest.mark.parametrize("crowded,touching", [(False, True), (False, False), (True, True)])
def test_the_readings_are_the_unions(routed, tmp_path, crowded, touching):
    """Area and density scans: the same numbers as the union computed at once."""
    gds = tmp_path / "parted.gds"
    _write_layout(gds, crowded=crowded, touching=touching)
    answers = []
    for parted in (0, None):  # loop-ok: two settings
        routed.setattr(_cppparted, "_PARTED_MIN", parted)
        union, material, got = _readings(davinci.Layout(str(gds)))
        answers.append(got)
        if parted == 0 and not crowded:
            assert isinstance(union, PartedUnion) and isinstance(material, PartedUnion)
            assert union._pops is not None and material._pops is not None, "nothing settled"
            # only the square across a box shares area with the drawn polygons
            assert len(union._pparts.terms) == (1 if touching else 0)
        else:
            assert not isinstance(union, PartedUnion)
    assert answers[0] == answers[1]


def test_the_rows_and_the_booleans_are_the_unions(routed, tmp_path):
    """Once read, the rows and every boolean on them are the union's own."""
    gds = tmp_path / "parted.gds"
    _write_layout(gds)
    answers = []
    for parted in (0, None):  # loop-ok: two settings
        routed.setattr(_cppparted, "_PARTED_MIN", parted)
        layout = davinci.Layout(str(gds))
        drw, fil, slt = (layout.read_layer(8, d) for d in (0, 22, 24))  # loop-ok: three reads
        empty = layout.read_layer(8, 99)
        got = []
        for make in (lambda: drw | fil, lambda: (drw | fil) - empty):  # loop-ok: two forms
            got.append(_rows(make()))
            got.append(_rows(make().merged()))
            got.append(_rows(make() - slt))
            got.append(_rows(make() & slt))
            got.append(_rows(make() | slt))
            got.append(int(make().size))
        answers.append(got)
    assert answers[0] == answers[1]


@pytest.mark.parametrize("ceiling, parted", [(None, False), (1e6, False), (0.01, True)])
def test_a_union_is_parted_only_when_memory_binds(routed, tmp_path, ceiling, parted):
    """No ceiling, or room for the union: at once; a ceiling it would pass: parted."""
    gds = tmp_path / "parted.gds"
    _write_layout(gds)
    routed.setattr(_cppparted, "_ONLY_WHEN_MEMORY_BINDS", True)
    before = settings.max_memory_gb
    settings.max_memory_gb = ceiling  # 10 MB: below this process's own footprint, no headroom at all
    try:
        layout = davinci.Layout(str(gds))
        union = layout.read_layer(8, 0) | layout.read_layer(8, 22)
        assert isinstance(union, PartedUnion) is parted
    finally:
        settings.max_memory_gb = before


@pytest.mark.parametrize("why", ["sloped", "crowded", "small"])
def test_only_a_qualifying_union_is_parted(routed, tmp_path, why):
    """Sloped operands, a crowded partner and a small union are computed at once."""
    gds = tmp_path / "parted.gds"
    _write_layout(gds, sloped=why == "sloped", crowded=why == "crowded")
    if why == "small":
        routed.setattr(_cppparted, "_PARTED_MIN", 1 << 16)
    layout = davinci.Layout(str(gds))
    union = layout.read_layer(8, 0) | layout.read_layer(8, 22)
    assert not isinstance(union, PartedUnion)


def test_a_mesh_and_its_fill_squares(routed, tmp_path):
    """A mesh with holes whose box covers every fill square: squares along
    its edges, at its corners, across them, inside the material, in a hole's
    middle and 1 dbu off -- the parted area and windows are KLayout 0.30.9's
    ``(mesh | squares)`` and the union's computed at once, and the part
    beside A and B is their overlap alone."""
    mesh = kdb.Region(kdb.Box(0, 0, 10000, 10000))
    for i in range(4):  # loop-ok: fixture
        for j in range(4):  # loop-ok: fixture
            mesh -= kdb.Region(kdb.Box(500 + 2400 * i, 500 + 2400 * j, 2400 + 2400 * i, 2400 + 2400 * j))
    mesh = mesh.merged()
    squares = kdb.Region()
    for x0, y0 in ((2300, 1000),    # in a hole, along its edge: touches
                   (2299, 1300),    # in a hole, 1 dbu from its edge: apart
                   (2300, 2300),    # in a hole's corner: touches
                   (10000, 10000),  # at the mesh's outer corner: touches
                   (-101, -101),    # 1 dbu diagonally off that corner: apart
                   (2350, 1500),    # across a hole's edge: touches
                   (2500, 1000),    # inside the material: touches
                   (1000, 1000),    # in a hole's middle: apart
                   (-100, 5000),    # along the outer edge: touches
                   (-101, 6000)):   # 1 dbu off the outer edge: apart  # loop-ok: fixture
        squares.insert(kdb.Box(x0, y0, x0 + 100, y0 + 100))
    squares = squares.merged()
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    drw, fil = layout.layer(8, 0), layout.layer(8, 22)
    top.shapes(drw).insert(mesh)
    for k in range(40):  # loop-ok: fixture -- drawn polygons far from every square
        top.shapes(drw).insert(kdb.Box(20000 + 300 * k, 0, 20100 + 300 * k, 100))
    top.shapes(fil).insert(squares)
    gds = tmp_path / "mesh.gds"
    layout.write(str(gds))
    want = (mesh | squares).merged()
    for k in range(40):  # loop-ok: test oracle
        want.insert(kdb.Box(20000 + 300 * k, 0, 20100 + 300 * k, 100))
    answers = []
    for parted in (0, None):  # loop-ok: two settings
        routed.setattr(_cppparted, "_PARTED_MIN", parted)
        ours = davinci.Layout(str(gds))
        union = ours.read_layer(8, 0) | ours.read_layer(8, 22)
        assert isinstance(union, PartedUnion) == (parted == 0)
        if parted == 0:
            (overlap, sign), = union._pparts.terms
            assert sign == -1 and overlap.exact_area() == (mesh & squares).area()
        bounds, options = SCANS[1]
        answers.append((union.area().value, _scan(union.with_density(*bounds, **options))))
    assert answers[0] == answers[1]
    assert answers[0][0] == want.merged().area()


def test_forget_drops_the_parts_unsettled(routed, tmp_path):
    """``forget()`` releases the parts; the union is never computed."""
    gds = tmp_path / "parted.gds"
    _write_layout(gds)
    layout = davinci.Layout(str(gds))
    union = layout.read_layer(8, 0) | layout.read_layer(8, 22)
    assert isinstance(union, PartedUnion)
    before = _ROUTED["__or__"]
    assert union.forget() is True
    assert union._pops is None and union._pparts is None
    assert _ROUTED["__or__"] == before
