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
"""A net-carrying merge stays deep: every frame merged and labelled in one compiled call.

A hierarchical receiver with a net column used to be projected to the top and
merged flat. These cases pin the deep form: the answer keeps its cells, no
flatten is built, the compiled per-frame merge answers (the flat projection is
trapped), the merged area equals KLayout's flat merge, and net-aware checks on
the answer equal the same checks on the flat labelled merge and on the
preserved flat body.
"""

import klayout.db as db
import numpy as np
import pytest

import davinci
import _gdsgen as g
from davinci import _kernel, _flatlog, _port_p2_cmds, cpproute, flatness
from davinci.cpproute import CppLayer
from davinci.settings import settings
from hiercorpus.compare import kl_snapshot, snapshot
from test_cpproute_distance import _rows
from test_cpproute_netdist import _nets, scene_gds


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """Keep the small fixtures deep on the CPU route and restore the settings afterwards."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)


def _box(x0, y0, x1, y1):
    """One rectangle's vertices."""
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _scene(path, form, wide, straps):
    """Reused wires merged inside a cell, across abutting array images and across a mirror.

    WIRE is an L of two overlapping boxes; MID abuts three WIRE images edge to
    edge (one merged comb per row); NEST abuts MID with its mirror. TOP places
    NEST in every orthogonal orientation. ``straps="one"``: one strap under all
    of them, so every image of a wire is on the same net and the extraction
    keeps the rows in their cells. ``straps="two"``: the first four on strap A,
    the next four on strap B and one more on none, so images of one wire carry
    different nets (the extraction resolves those rows in the top). ``wide``
    adds a far shape on layer 99 that promotes the run to int64 coordinates
    when read first.
    """
    wire = g.structure("WIRE", g.boundary(1, 0, _box(0, 0, 200, 3000)) + g.boundary(1, 0, _box(0, 2800, 900, 3000)))
    mid = g.structure("MID", g.aref("WIRE", 0, 0, 3, 2, 900, 4000))
    nest = g.structure("NEST", g.sref("MID", 0, 0) + g.sref("MID", 0, 0, reflect=True))
    top = b""
    for i, (quarter, mirror) in enumerate((q, m) for q in range(4) for m in (False, True)):  # loop-ok: fixture
        top += g.sref("NEST", i * 20000, 0, angle=quarter * 90, reflect=mirror)
    if straps == "one":
        top += g.boundary(2, 0, _box(-9000, -9000, 150000, 9000))
    else:
        top += g.sref("NEST", 200000, 50000)
        top += g.boundary(2, 0, _box(-9000, -9000, 69000, 9000)) + g.boundary(2, 0, _box(71000, -9000, 150000, 9000))
    if wide:
        top += g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000)
    library = g.library(wire + mid + nest + g.structure("TOP", top))
    if form == "flat":
        hier = path.with_suffix(".hier.gds")
        hier.write_bytes(library)
        flat = db.Layout()
        flat.read(str(hier))
        flat.flatten(flat.top_cell().cell_index(), -1, True)
        flat.write(str(path))
    else:
        path.write_bytes(library)


def _wire_nets(path, wide):
    """The wires connected to the straps: the net-carrying receiver."""
    layout = davinci.Layout(str(path))
    if wide:
        layout.read_layer(99, 0)
    wires, strap = (layout.read_layer(n, 0) for n in (1, 2))
    assert layout.core.coord_width == ("int64" if wide else "int32")
    conn = layout.connectivity()
    conn.connect(wires, strap)
    return conn.nets(wires)


def _kl_merged(path):
    """KLayout's flat merge of layer 1."""
    layout = db.Layout()
    layout.read(str(path))
    region = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)))
    return kl_snapshot(region.merged())


def _flat_labelled(receiver_of, monkeypatch):
    """The same receiver merged by the flat labelled merge (the deep form declined)."""
    with monkeypatch.context() as patch:
        patch.setattr(_port_p2_cmds, "_native_labelled_merge_in_cells", lambda layer: None)
        return receiver_of().merged()


def _net_checks(layer):
    """Net-aware answers of a merged receiver: different-net spacing, same-net spacing, copied nets."""
    return (_rows(layer.space(0.75, prop_constraint=davinci.props_ne)),
            _rows(layer.space(0.75, prop_constraint=davinci.props_eq)),
            _rows(layer.isolated(0.75, prop_constraint=davinci.props_ne)))


@pytest.mark.parametrize("straps", ("one", "two"))
@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize("form", ("hier", "flat"))
def test_labelled_merge_keeps_cells_and_nets(tmp_path, form, wide, straps, monkeypatch):
    """Deep in, deep out; area and net-aware checks equal the flat labelled merge and KLayout."""
    path = tmp_path / "wires.gds"
    _scene(path, form, wide, straps)
    receiver = _wire_nets(path, wide)
    assert receiver.net_ids is not None
    in_cells = form == "hier" and not flatness._all_in_top(receiver)
    assert in_cells == (form == "hier" and straps == "one")

    def projected(*args, **kwargs):
        raise AssertionError("the net-carrying merge projected its rows to the top")

    before_events, before = _flatlog.totals()[0], cpproute.route_counts()
    with monkeypatch.context() as patch:
        if form == "hier":
            patch.setattr(CppLayer, "_p2_rows_props", projected)
        merged = receiver.merged()
    assert _flatlog.totals()[0] == before_events
    assert cpproute.route_counts()["cpp"].get("merged", 0) == before["cpp"].get("merged", 0) + 1
    assert cpproute.route_counts()["fallback"] == before["fallback"]
    if form == "hier":
        assert not flatness._is_flat_already(merged)
        assert flatness._all_in_top(merged) == (not in_cells)
    labels = np.asarray(merged.net_ids)
    assert labels.shape == (merged.size,)
    assert snapshot(merged, properties=False, merged=True) == _kl_merged(path)
    reference = _flat_labelled(lambda: _wire_nets(path, wide), monkeypatch)
    assert snapshot(merged, properties=False, merged=True) == snapshot(reference, properties=False, merged=True)
    assert _net_checks(merged) == _net_checks(reference)


@pytest.mark.parametrize("form", ("hier", "flat"))
@pytest.mark.parametrize("key", ("a", "b"))
def test_labelled_merge_of_distance_scene(tmp_path, form, key, monkeypatch):
    """The distance scene's touching and shielded nets keep the same net-aware answers through the deep merge."""
    path = tmp_path / "scene.gds"
    path.write_bytes(scene_gds(form))
    before_events = _flatlog.totals()[0]
    merged = _nets(str(path))[key].merged()
    assert _flatlog.totals()[0] == before_events
    reference = _flat_labelled(lambda: _nets(str(path))[key], monkeypatch)
    assert snapshot(merged, properties=False, merged=True) == snapshot(reference, properties=False, merged=True)
    assert _net_checks(merged) == _net_checks(reference)


@pytest.mark.parametrize("dtype", (np.int32, np.int64))
def test_labels_come_from_the_lowest_contributor_of_each_frame(dtype):
    """Two frames, rings out of frame order: each merged ring takes its own frame's lowest row's label."""
    rings = [_box(0, 0, 10, 10), _box(100, 0, 110, 10), _box(10, 0, 20, 10), _box(0, 0, 10, 10),
             _box(5, 5, 15, 15), _box(50, 50, 60, 60)]
    frames = np.array([7, 7, 7, 3, 3, 3], dtype=np.int64)
    rows = np.array([4, 1, 2, 5, 0, 3], dtype=np.int64)
    row_label = np.array([10, 11, 12, 13, 14, 15], dtype=np.int64)
    x = np.array([p[0] for r in rings for p in r], dtype=dtype)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r], dtype=dtype)  # loop-ok: fixture
    sizes = np.full(len(rings), 4, dtype=np.int64)
    stream, frame, label, refusal = _kernel.port_p2_labelled_merge(1 << 16, x, y, sizes, frames, rows, row_label, 2)
    assert refusal == 0
    got = sorted(zip(frame.tolist(), label.tolist(), stream[2].tolist()))  # loop-ok: three columns
    # frame 3: rings 3 and 4 overlap, ring 3 is the lower (row 5 -> 15); ring 5 alone (row 3 -> 13).
    # frame 7: rings 0 and 2 abut, ring 0 is the lower (row 4 -> 14); ring 1 alone (row 1 -> 11).
    assert [(f, lab) for f, lab, _ in got] == [(3, 13), (3, 15), (7, 11), (7, 14)]
    assert list(frame) == sorted(frame)


def test_labelled_merge_refuses_a_row_outside_its_labels():
    """A ring naming a row past the label column is refused before any work."""
    x = np.array([0, 0, 10, 10], dtype=np.int64)
    y = np.array([0, 10, 10, 0], dtype=np.int64)
    one = np.ones(1, dtype=np.int64)
    with pytest.raises(ValueError, match="outside the label column"):
        _kernel.port_p2_labelled_merge(1 << 16, x, y, 4 * one, 0 * one, 3 * one, one, 1)
