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
"""An argument cut more than once keeps its cutters: the parts stop projecting its rows.

``a.to_edges().inside_part(comp)``, ``b.to_edges().inside_part(comp)`` ...:
everything the parts find in comp's rows (its cutting segments and the raw
vertices that can add a cut) is the same for every subject but the final
near-subject filter, so from comp's second cut on it is found once and kept
beside comp (weakly, within a share of the memory box). Counted; the pieces
are those of the cut that projects the rows; nothing the router reads
changes; the kept cutters go with the argument.
"""

import gc
import random

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _port_p2_cmds, cpproute
from davinci.settings import settings


@pytest.fixture(autouse=True)
def _deep_cpp(monkeypatch):
    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(settings, "device", "cpu")


def _write(path, seed=0, n=12):
    """1/0: a cell of overlapping boxes (seams inside, one sloped piece) placed n x n; 2/0 .. 5/0: random boxes."""
    rng = random.Random(seed)
    layout = kdb.Layout()
    layout.dbu = 0.001
    cell, top = layout.create_cell("C"), layout.create_cell("TOP")
    big = layout.layer(1, 0)
    cell.shapes(big).insert(kdb.Box(0, 0, 600, 400))
    cell.shapes(big).insert(kdb.Box(400, 200, 900, 700))
    cell.shapes(big).insert(kdb.Polygon([kdb.Point(100, 500), kdb.Point(300, 500), kdb.Point(200, 800)]))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(), kdb.Vector(1000, 0), kdb.Vector(0, 1000), n, n))
    for layer in range(2, 6):  # loop-ok: four subject layers
        target = layout.layer(layer, 0)
        for _ in range(30):  # loop-ok: a scene's boxes
            x0, y0 = rng.randrange(0, 1000 * n), rng.randrange(0, 1000 * n)
            top.shapes(target).insert(kdb.Box(x0, y0, x0 + rng.randrange(50, 2500), y0 + rng.randrange(50, 2500)))
    layout.write(path)
    return path


def _rows(out):
    arr = out.edge_array
    return sorted(zip(*(np.asarray(getattr(arr, n)).tolist() for n in ("x1", "y1", "x2", "y2"))))


def _cuts(path, operations, hold=True):
    """Every subject layer cut at 1/0 by each operation, in one layout; the pieces, and the cutter counts."""
    with pytest.MonkeyPatch.context() as patch:
        if not hold:
            patch.setattr(_port_p2_cmds, "_argument_cutters", lambda argument, material: None)
        layout = davinci.Layout(path)
        argument = layout.read_layer(1, 0)
        subjects = [layout.read_layer(layer, 0).to_edges() for layer in range(2, 6)]  # loop-ok: four reads
        before = dict(_port_p2_cmds.CUTTER_COUNTS)
        pieces = [_rows(getattr(subject, operation)(argument))
                  for operation in operations for subject in subjects]  # loop-ok: a handful of cuts
        after = dict(_port_p2_cmds.CUTTER_COUNTS)
    return pieces, {k: after[k] - before[k] for k in after}


@pytest.mark.parametrize("seed", range(6))
def test_kept_cutters_give_the_pieces_of_the_projected_rows(tmp_path, seed):
    """Eight cuts of one argument: one first, one finding the cutters, six taking them; the same pieces."""
    path = _write(str(tmp_path / f"scene{seed}.gds"), seed)
    kept, counts = _cuts(path, ("inside_part", "outside_part"))
    assert counts == {"first": 1, "built": 1, "held": 6, "too_large": 0, "refused": 0}
    projected, counts = _cuts(path, ("inside_part", "outside_part"), hold=False)
    assert not any(counts.values())
    assert kept == projected
    assert any(kept), "the subjects cross the argument: there are pieces"


def test_cutters_larger_than_the_budget_are_used_once_and_never_kept(tmp_path):
    """A budget of 0: the second cut finds the cutters and uses them; every later cut projects as before."""
    path = _write(str(tmp_path / "scene.gds"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_port_p2_cmds, "_cutter_budget", lambda: 0)
        kept, counts = _cuts(path, ("inside_part",))
    assert counts == {"first": 1, "built": 0, "held": 0, "too_large": 1, "refused": 0}
    projected, _ = _cuts(path, ("inside_part",), hold=False)
    assert kept == projected


def _sizes(path):
    """The cutters' bytes of 1/0 and of 5/0, each cut twice in one layout."""
    layout = davinci.Layout(path)
    subject = layout.read_layer(2, 0).to_edges()
    sizes = []
    for argument in (layout.read_layer(1, 0), layout.read_layer(5, 0)):  # loop-ok: two arguments
        subject.inside_part(argument)
        subject.inside_part(argument)
        sizes.append(_port_p2_cmds._CUTTERS[id(argument)][2])
    return sizes


def test_the_least_recently_used_cutters_go_past_the_budget(tmp_path, monkeypatch):
    """Room for one argument's cutters: keeping a second's releases the first's, found again on its next cut."""
    path = _write(str(tmp_path / "scene.gds"))
    first_size, second_size = _sizes(path)
    assert first_size > 0 and second_size > 0
    monkeypatch.setattr(_port_p2_cmds, "_cutter_budget", lambda: max(first_size, second_size))
    layout = davinci.Layout(path)
    first, second = layout.read_layer(1, 0), layout.read_layer(5, 0)
    subject = layout.read_layer(2, 0).to_edges()
    before = dict(_port_p2_cmds.CUTTER_COUNTS)
    subject.inside_part(first)
    subject.inside_part(first)
    subject.inside_part(second)
    subject.inside_part(second)
    assert _port_p2_cmds._CUTTERS[id(first)][1:] == [None, 0], "released for the second's"
    subject.inside_part(first)
    assert _port_p2_cmds._CUTTERS[id(second)][1:] == [None, 0], "released for the first's, found again"
    assert _port_p2_cmds._CUTTERS[id(first)][2] == first_size
    after = dict(_port_p2_cmds.CUTTER_COUNTS)
    assert {k: after[k] - before[k] for k in after} == {"first": 2, "built": 3, "held": 0, "too_large": 0,
                                                        "refused": 0}


def test_the_kept_cutters_go_with_the_argument(tmp_path):
    """Nothing is set on the argument, and its record is dropped when it goes."""
    path = _write(str(tmp_path / "scene.gds"))
    layout = davinci.Layout(path)
    argument = layout.read_layer(1, 0)
    subject = layout.read_layer(2, 0).to_edges()
    subject.inside_part(argument)
    # after its first cut (nothing kept): the slots the cut that keeps the cutters must leave as they are
    slots = {name: getattr(argument, name, None) for name in type(argument).__slots__}
    subject.inside_part(argument)
    key = id(argument)
    assert _port_p2_cmds._CUTTERS[key][1] is not None
    after = {name: getattr(argument, name, None) for name in type(argument).__slots__}
    assert all(after[name] is slots[name] for name in slots), "nothing is set on the argument"
    del argument
    gc.collect()
    assert key not in _port_p2_cmds._CUTTERS


def test_the_router_sees_nothing_of_the_kept_cutters(tmp_path, monkeypatch):
    """The commands after the cuts route the same with the cutters kept or not."""
    path = _write(str(tmp_path / "scene.gds"))

    def run():
        layout = davinci.Layout(path)
        argument = layout.read_layer(1, 0)
        others = [layout.read_layer(layer, 0) for layer in range(2, 6)]  # loop-ok: four reads
        before = dict(cpproute._ROUTED)
        for other in others[:3]:  # loop-ok: three cuts
            other.to_edges().inside_part(argument)
        later = [(argument & others[3]).count(), (argument - others[0]).count(),
                 argument.merged().count(), argument.sized(0.05).count()]
        return later, {k: v - before.get(k, 0) for k, v in cpproute._ROUTED.items() if v - before.get(k, 0)}

    held_before = _port_p2_cmds.CUTTER_COUNTS["held"]
    kept = run()
    assert _port_p2_cmds.CUTTER_COUNTS["held"] > held_before
    monkeypatch.setattr(_port_p2_cmds, "_argument_cutters", lambda argument, material: None)
    assert run() == kept
