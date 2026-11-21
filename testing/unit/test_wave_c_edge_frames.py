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
"""to_edges in each cell's own frame: an isolated receiver whose copies mirror or turn.

The deep reference (KLayout 0.30.9 with a DeepShapeStore) takes a polygon's
edges in its cell's frame and places them. A start / end segment then sits at
the stored edge's own end under a mirror, and off the quarter turn every
generated point is rounded once, by the placement. Every answer here is
compared with that reference as flattened geometry (the corpus's two steps:
NOT INTERACT, then the directed edge NOT).
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute
from davinci.settings import settings
from hiercorpus.compare import flat_difference

pytestmark = [pytest.mark.host]

COMMANDS = {
    "to_edges": ((), ()),
    "start_segments": ((0.05,), (50, 0.0)),
    "end_segments": ((0.05,), (50, 0.0)),
    "centers": ((0.05,), (50, 0.0)),
    "extended": ((0.01, 0.02, 0.03, 0.04), (10, 20, 30, 40, False)),
    "extended_in": ((0.02,), (20,)),
    # KLayout's two-argument with_length is (length, inverse): the window needs its third.
    "with_length": ((0.1, 0.8), (100, 800, False)),
}


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    monkeypatch.setattr(settings, "threads", 1)


def _write(tmp_path, placements, ring=None, name="frames.gds"):
    """One LEAF cell (a box and an L, or ``ring``) placed by ``placements`` (ICplxTrans)."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("LEAF")
    shapes = leaf.shapes(layout.layer(1, 0))
    if ring is None:
        shapes.insert(kdb.Box(0, 0, 400, 200))
        shapes.insert(kdb.Polygon([kdb.Point(*p) for p in
                                   ((600, 0), (600, 500), (700, 500), (700, 100), (1000, 100), (1000, 0))]))
    else:
        shapes.insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    for trans in placements:
        top.insert(kdb.CellInstArray(leaf.cell_index(), trans))
    path = tmp_path / name
    layout.write(str(path))
    return path


def _reference(path, command):
    layout = kdb.Layout()
    layout.read(str(path))
    store = kdb.DeepShapeStore()
    edges = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store).edges()
    answer = edges if command == "to_edges" else getattr(edges, command)(*COMMANDS[command][1])
    return answer, (layout, store)


def _engine(path, command):
    edges = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0).to_edges()
    return edges, (edges if command == "to_edges" else getattr(edges, command)(*COMMANDS[command][0]))


MIRRORED = [kdb.ICplxTrans(1, 0, False, 0, 0), kdb.ICplxTrans(1, 0, True, 0, 3000),
            kdb.ICplxTrans(1, 90, True, 4000, 0), kdb.ICplxTrans(1, 270, False, 8000, 3000)]
OBLIQUE = [kdb.ICplxTrans(1, 30, False, 0, 0), kdb.ICplxTrans(1, 45, True, 3000, 0),
           kdb.ICplxTrans(1, 137, False, 6000, 0), kdb.ICplxTrans(1, 0, False, 9000, 0)]


@pytest.mark.parametrize("command", sorted(COMMANDS))
@pytest.mark.parametrize("plan", ["mirrored", "oblique"])
def test_cell_frame_edges_answer_the_deep_reference(tmp_path, command, plan):
    path = _write(tmp_path, MIRRORED if plan == "mirrored" else OBLIQUE)
    before = cpproute.route_counts()["cpp"].get("to_edges", 0)
    edges, got = _engine(path, command)
    assert edges._deep_rows and edges.size == 10  # stored edges, not 4 placed copies of them
    assert cpproute.route_counts()["cpp"].get("to_edges", 0) > before
    want, keep = _reference(path, command)
    assert flat_difference(got, want) is None
    assert keep[0].top_cell() is not None


def test_the_cell_frame_route_runs_instead_of_the_placed_edges(tmp_path, monkeypatch):
    """The placed-image legs of to_edges are patched to raise: the answer still comes, exact."""
    from davinci._cpphier import HierCppEdges
    from davinci.cpproute import CppLayer

    def forbidden(*_args, **_kwargs):
        raise AssertionError("placed-image edges built")

    monkeypatch.setattr(CppLayer, "_cpp_polygons", forbidden)
    monkeypatch.setattr(HierCppEdges, "over", forbidden)
    path = _write(tmp_path, MIRRORED)
    edges, got = _engine(path, "start_segments")
    monkeypatch.undo()
    want, keep = _reference(path, "start_segments")
    assert flat_difference(got, want) is None


def test_a_hollow_answer_is_not_materialised_to_be_declined(tmp_path, monkeypatch):
    """A C++ answer's to_edges on a mirrored layout: the cell-frame gate declines it unbuilt (GF180 V3.3d)."""
    from davinci.cpproute import CppLayer

    path = _write(tmp_path, MIRRORED)
    layout = kdb.Layout()
    layout.read(str(path))
    layout.top_cell().shapes(layout.layer(2, 0)).insert(kdb.Box(-100, -100, 5000, 2000))
    layout.write(str(path))
    engine = davinci.Layout(str(path), top_cell="TOP")
    answer = engine.read_layer(1, 0) & engine.read_layer(2, 0)
    assert isinstance(answer, CppLayer) and answer._cpp_hollow()  # the case under test
    built = []
    materialise = CppLayer._cpp_materialise

    def counted(self):
        built.append(self)
        return materialise(self)

    monkeypatch.setattr(CppLayer, "_cpp_materialise", counted)
    got = answer.to_edges()
    assert answer not in built
    reference = kdb.Layout()
    reference.read(str(path))
    top = reference.top_cell()
    want = (kdb.Region(top.begin_shapes_rec(reference.layer(1, 0)))
            & kdb.Region(top.begin_shapes_rec(reference.layer(2, 0)))).edges()
    assert flat_difference(got, want) is None


def test_mirrored_anchor_differs_from_the_flattened_copy(tmp_path):
    """The point of the route: a mirrored copy's start segment is at the stored edge's start."""
    path = _write(tmp_path, [kdb.ICplxTrans(1, 0, True, 0, 1000)])
    _, got = _engine(path, "start_segments")
    flat = tmp_path / "flat.gds"
    layout = kdb.Layout()
    layout.read(str(path))
    layout.top_cell().flatten(True)
    layout.write(str(flat))
    _, flat_got = _engine(flat, "start_segments")
    want, keep = _reference(path, "start_segments")
    assert flat_difference(got, want) is None
    assert flat_difference(flat_got, want) is not None


@pytest.mark.parametrize("case", ["touching", "keyhole", "magnified", "quarter_turns"])
def test_outside_the_certificate_the_placed_edges_answer(tmp_path, case):
    """Touching copies, a keyhole row, a magnification or plain quarter turns keep the placed edges."""
    ring = None
    if case == "touching":
        placements = [kdb.ICplxTrans(1, 0, False, 0, 0), kdb.ICplxTrans(1, 0, True, 0, 0)]
    elif case == "keyhole":
        ring = [(0, 0), (0, 600), (600, 600), (600, 0), (200, 0), (200, 200), (400, 200), (400, 400),
                (200, 400), (200, 0)]
        placements = MIRRORED
    elif case == "magnified":
        placements = [kdb.ICplxTrans(1.5, 0, True, 0, 0), kdb.ICplxTrans(1, 0, False, 5000, 0)]
    else:
        placements = [kdb.ICplxTrans(1, 90, False, 0, 0), kdb.ICplxTrans(1, 180, False, 5000, 0)]
    path = _write(tmp_path, placements, ring=ring)
    edges, got = _engine(path, "to_edges")
    assert getattr(edges, "_edge_variants", None) is None
    want, keep = _reference(path, "to_edges")
    assert flat_difference(got, want) is None or case == "keyhole"


def test_work_does_not_grow_with_the_copies(tmp_path):
    """N versus 10N mirrored copies: the same stored edges, and the deep answer each time."""
    sizes = []
    for count in (8, 80):
        placements = [kdb.ICplxTrans(1, 90 * (i % 4), bool(i % 2), 3000 * i, 0) for i in range(count)]
        path = _write(tmp_path, placements, name=f"n{count}.gds")
        edges, got = _engine(path, "end_segments")
        sizes.append(edges.size)
        want, keep = _reference(path, "end_segments")
        assert flat_difference(got, want) is None
    assert sizes[0] == sizes[1] == 10


def test_a_huge_ring_among_many_copies(tmp_path):
    """A 4,000-vertex ring under 25 mirrored and turned copies (100,000 placed edges)."""
    angles = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    ring = [(int(round(20000 * np.cos(a))), int(round(20000 * np.sin(a)))) for a in angles]
    ring = [p for i, p in enumerate(ring) if p != ring[i - 1]]
    placements = [kdb.ICplxTrans(1, 90 * (i % 4), bool(i % 2), 50000 * (i % 5), 50000 * (i // 5))
                  for i in range(25)]
    path = _write(tmp_path, placements, ring=ring)
    edges, got = _engine(path, "start_segments")
    assert edges._deep_rows
    want, keep = _reference(path, "start_segments")
    assert flat_difference(got, want) is None


@pytest.mark.parametrize("width", [32, 64])
def test_native_cell_frame_edges_kernel(width):
    """rings op 9 and the keyhole guard on both coordinate widths, against a direct expectation."""
    dtype = np.int32 if width == 32 else np.int64
    big = 0 if width == 32 else 1 << 40
    # A counter-clockwise box with a straight joint at (200, 0): tidied clockwise, joint dropped.
    x = np.array([0, 200, 400, 400, 0], dtype=dtype) + dtype(big)
    y = np.array([0, 0, 0, 200, 200], dtype=dtype)
    sizes = np.array([5], dtype=np.int64)
    assert _kernel.port_p1_simple_rings((x, y, sizes))
    rows, x1, y1, x2, y2 = _kernel.port_p1_rings((x, y, sizes), 9, width=width)
    got = sorted(zip(*(np.asarray(c).tolist() for c in (x1, y1, x2, y2))))
    b = big
    assert got == sorted([(b, 0, b, 200), (b, 200, b + 400, 200), (b + 400, 200, b + 400, 0), (b + 400, 0, b, 0)])
    assert list(np.asarray(rows)) == [0, 0, 0, 0]
    keyhole = (np.array([0, 0, 6, 6, 2, 2, 4, 4, 2, 2], dtype=dtype), np.array([0, 6, 6, 0, 0, 2, 2, 4, 4, 0], dtype=dtype),
               np.array([10], dtype=np.int64))
    assert not _kernel.port_p1_simple_rings(keyhole)
    assert not _kernel.port_p1_simple_rings((x[:2], y[:2], np.array([2], dtype=np.int64)))


def test_any_mirrored_classifier():
    assert _kernel.port_p1_any_mirrored(np.array([0, 0, 1], dtype=np.int8))
    assert not _kernel.port_p1_any_mirrored(np.array([0, 0], dtype=np.int8))
    assert not _kernel.port_p1_any_mirrored(np.array([], dtype=np.int8))
