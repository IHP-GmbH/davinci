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
"""The group selection, the column views and the interaction map entry points (PY126).

All of PY126 is unchanged since 67173255 and interface: ``_group_selection`` parses the
USER's ``select=`` argument (its NumPy calls convert that argument; the range check is two
compiled segment reductions), ``interface_view`` / ``PairTable.__repr__`` /
``_retain_group_merge`` expose and keep native columns as views, and
``InteractionMapMixin.polygon_interactions_array`` / ``find_polygon_interactions`` /
``_two_layer_halo_map`` check the receiver in the base's words and cache the one compiled
map on the layer (Python-object state). ``_two_layer_halo_map`` is reached only by the
two-layer distance checks, whose tests cover it.

``_group_selection`` is compared with its 67173255 body on every argument form (None,
scalars, lists, every integer width, 2-D, empty, negative, past the groups, floats,
strings, bytes, objects); the two map entry points with their 67173255 bodies patched in on
the PY124 scenes; the views by identity and element count.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p5_cmds as P5
from davinci._port_p5_cmds import host
from davinci.interactions import InteractionMapMixin

import _selection_scenes as scenes
from test_py2cpp_full_py124 import CURRENT_MERGE, _calls, interaction_scene

pytestmark = pytest.mark.host


def ref_group_selection(selected, groups):
    """``_group_selection`` at 67173255, verbatim."""
    import numpy as np

    if selected is None:
        return None
    if isinstance(selected, (str, bytes)):
        raise TypeError(f"new(): invalid data type '{type(selected).__name__}'")
    values = np.asarray(host(selected))
    if values.dtype.kind == "O":
        raise TypeError(f"'{type(selected).__name__}' object cannot be interpreted as an integer")
    values = np.ascontiguousarray(values, dtype=np.int64).reshape(-1)
    if len(values):
        ptr = [0, len(values)]
        low = int(_kernel.port_p5_segment(ptr, values, False, 2**63 - 1)[0])
        high = int(_kernel.port_p5_segment(ptr, values, True, -(2**63))[0])
        if low < 0 or high >= groups:
            raise IndexError(f"merge_groups: select names group {low if low < 0 else high}, "
                             f"and this layer has {groups} interaction groups (0..{groups - 1})")
    return values


def ref_polygon_interactions_array(self):
    """``InteractionMapMixin.polygon_interactions_array`` at 67173255, verbatim (its docstring cut)."""
    self._check()
    self._require("polygon")
    if self._interactions is None:
        from davinci.arrays import InteractionArray
        from davinci._kernel import facade_sequence
        return InteractionArray(facade_sequence(0), facade_sequence(0))
    return self._interactions


def ref_find_polygon_interactions(self, halo=0):
    """``InteractionMapMixin.find_polygon_interactions`` at 67173255, verbatim (its docstring cut)."""
    from davinci.interactions import _no_map

    self._check()
    self._require("polygon")
    # FLAT ROWS HAVE NO CELLS. A generated layer's variant column is a
    # zeroed placeholder (``flatness._generated``), and the walk would
    # read it as an attribution to cell zero; a flatten() answer is one.
    from davinci.flatness import _generated
    if self._polygon_array is None or _generated(self):
        raise TypeError(
            f"layer {self._layer}/{self._datatype} has no per-polygon "
            f"columns, so its rows cannot be attributed to cells -- a "
            f"flattened layer is already flat, and the interactions of "
            f"a flat layer are a plain self-interaction")
    halo = int(halo)
    if halo < 0:
        raise ValueError("halo must be a non-negative dbu distance")
    if halo:
        return self._find_halo_map(halo)
    if self._interactions is None:
        from davinci._port_p5_cmds import interaction_map
        native = interaction_map(self, halo)
        if native is None:
            raise _no_map(self, "find_polygon_interactions")
        from davinci._port_p5_cmds import PairTable, BufferTable
        pairs, lattice, frames = native
        self._interactions = PairTable(pairs)
        self._lattice = PairTable(lattice, lattice=True)
        self._pair_frame_map = BufferTable(frames)
    return self._interactions


SELECTIONS = [None, 0, 2, [0], [1, 0, 1], (2,), np.array([[0, 1], [2, 0]]), np.array([], dtype=np.int64),
              np.array([1], dtype=np.int8), np.array([2], dtype=np.uint16), np.array([1], dtype=np.uint64),
              np.array([2**63], dtype=np.uint64), -1, [3], [0, 99], 1.5, np.array([0.0, 1.0]), True, "0", b"0",
              [object()], np.array([None], dtype=object)]


@pytest.mark.parametrize("selected", SELECTIONS,
                         ids=[f"{k}-{type(s).__name__}" for k, s in enumerate(SELECTIONS)])  # loop-ok: stable ids
def test_the_group_selection_parses_as_the_reference(selected):
    mine = scenes.outcome(lambda: P5._group_selection(selected, 3))
    theirs = scenes.outcome(lambda: ref_group_selection(selected, 3))
    if mine[0] == "value" and mine[1] is not None:
        mine, theirs = ("value", mine[1].dtype.str, mine[1].tolist()), ("value", theirs[1].dtype.str, theirs[1].tolist())
    assert mine == theirs


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("kind", ["overlap", "abutting", "apart"])
def test_the_map_entry_points_answer_as_the_reference(tmp_path, monkeypatch, kind, width):
    path = interaction_scene(tmp_path, kind, width)

    def run():
        out = scenes.calls_outcomes(path, lambda layout: _calls(CURRENT_MERGE, layout))
        layout = davinci.Layout(str(path), top_cell="TOP")
        layer = layout.read_layer(1, 0)
        before = layer.polygon_interactions_array.size  # empty until the map is asked for
        out["before"] = ("value", before)
        out["halo -1"] = scenes.outcome(lambda: layer.find_polygon_interactions(-1))
        out["edges"] = scenes.outcome(lambda: layer.to_edges().find_polygon_interactions())
        return out
    mine = run()
    with monkeypatch.context() as patch:
        patch.setattr(InteractionMapMixin, "polygon_interactions_array", property(ref_polygon_interactions_array))
        patch.setattr(InteractionMapMixin, "find_polygon_interactions", ref_find_polygon_interactions)
        theirs = run()
    assert mine == theirs
    assert mine["before"] == ("value", 0)
    assert mine["halo -1"] == ("raised", "ValueError", "halo must be a non-negative dbu distance")


def test_the_views_keep_one_object_per_column_and_count_elements():
    column = np.arange(5, dtype=np.int64)
    first, second = P5.interface_view(column), P5.interface_view(column)
    assert first is second and first.numel() == 5 and np.shares_memory(first, column)
    assert P5.interface_view(first) is first
    table = P5.PairTable((np.array([0, 1]), np.array([1, 2])))
    assert repr(table) == "<InteractionArray pairs=2>" and len(table) == table.size == 2
    lattice = P5.PairTable(tuple(np.array([0, 0]) for _ in range(6)), lattice=True)  # loop-ok: six columns
    assert repr(lattice) == "<LatticeInteractionArray rows=2 arrays=1>"
