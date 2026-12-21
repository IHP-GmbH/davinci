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
"""The halo map, the lattice and frame tables, the groups and the cell lookups (PY127).

All of PY127 is unchanged since 67173255 and interface: ``_find_halo_map`` and
``find_interaction_groups`` check the receiver, keep the one compiled map or partition on
the layer (Python-object state) and refuse in the base's words; ``lattice_interactions_array``,
``_pair_frames`` and ``interaction_groups_csr`` read those caches (an empty lattice table
before the map). ``_poly_cell`` / ``_poly_level`` (one compiled gather each, no product
caller) are removed; the hierarchical merge's test computes the level by the same two gathers.

Each is compared with its 67173255 body, copied below and patched in, on the PY124 scenes
(overlapping arrays, images abutting, images apart; int32 and int64) and on four fixture
layouts (``promo``, ``skiplev``, ``sibs`` and the magnified ``nest``, whose halo map is
refused): the tables before and after the map, a larger halo serving a smaller one, the
groups, and the edge-layer refusals. Spies show the compiled calls answered and every
reference body ran.
"""
from collections import Counter

import pytest

import davinci
from davinci import _port_p5_cmds as P5, arrays
from davinci.interactions import InteractionMapMixin, _no_map

import _selection_scenes as scenes
from test_py2cpp_full_py124 import data_of, interaction_scene

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_find_halo_map(self, halo):
    """``InteractionMapMixin._find_halo_map`` at 67173255, verbatim (its docstring cut)."""
    from davinci._port_p5_cmds import interaction_map

    if self._halo_map is not None and self._halo_map[0] >= halo:
        return self._halo_map[1]
    native = interaction_map(self, halo)
    if native is not None:
        from davinci._port_p5_cmds import PairTable, BufferTable

        pairs, lattice, frames = native
        ia, lat = PairTable(pairs), PairTable(lattice, lattice=True)
        self._halo_map = (halo, ia, lat, BufferTable(frames))
        return ia
    from davinci._cppresolve import operand_plan
    from davinci import _kernel
    from davinci._port_p5_cmds import host

    plan = operand_plan(self)
    if not _kernel.port_p5_unit_magnification(host(plan["ct_mag"])):
        raise NotImplementedError(
            f"layer {self._layer}/{self._datatype}: a halo map on a "
            f"design with magnified placements needs per-class "
            f"margins (a halo is a flat-space distance and a "
            f"magnified frame rescales it) -- not built yet")
    raise _no_map(self, "a halo map")


def ref_lattice_interactions_array(self):
    """``InteractionMapMixin.lattice_interactions_array`` at 67173255, verbatim (its docstring cut)."""
    self._check()
    self._require("polygon")
    if self._lattice is None:
        from davinci.arrays import LatticeInteractionArray
        from davinci._kernel import facade_sequence

        return LatticeInteractionArray(*(facade_sequence(0) for _ in range(6)))
    return self._lattice


def ref_pair_frames(self):
    """``InteractionMapMixin._pair_frames`` at 67173255, verbatim (its docstring cut)."""
    self._check()
    self._require("polygon")
    return self._pair_frame_map


def ref_interaction_groups_csr(self):
    """``InteractionMapMixin.interaction_groups_csr`` at 67173255, verbatim (its docstring cut)."""
    self._check()
    self._require("polygon")
    return self._groups


def ref_find_interaction_groups(self):
    """``InteractionMapMixin.find_interaction_groups`` at 67173255, verbatim (its docstring cut)."""
    self._check()
    self._require("polygon")
    if self._groups is None:
        from davinci._port_p5_cmds import interaction_groups, BufferTable

        self._groups = BufferTable(interaction_groups(self))
    return self._groups


METHODS = {"_find_halo_map": ref_find_halo_map, "find_interaction_groups": ref_find_interaction_groups}
PROPERTIES = {"lattice_interactions_array": ref_lattice_interactions_array, "_pair_frames": ref_pair_frames,
              "interaction_groups_csr": ref_interaction_groups_csr}


# ----------------------------------------------------- the calls and the comparison

def data(value):
    """``data_of``, plus the empty pair tables a layer gives before its map and the halo cache's tuple."""
    if isinstance(value, arrays.InteractionArray):
        return {name: data_of(getattr(value, name)) for name in ("pid_1", "pid_2")}  # loop-ok: the schema
    if isinstance(value, arrays.LatticeInteractionArray):
        names = ("pid_1", "pid_2", "aref", "dcol", "drow", "cell")
        return {name: data_of(getattr(value, name)) for name in names}  # loop-ok: the schema
    if isinstance(value, tuple):
        return tuple(data(item) for item in value)  # loop-ok: a few items
    return data_of(value)


def _calls(layer):
    """This package's tables and lookups on one read, in the order a caller meets them."""
    def edges():
        return layer.to_edges()

    def served():
        smaller = layer.find_polygon_interactions(40)
        return smaller is layer._halo_map[1], layer._halo_map[0]
    return {
        "lattice before": lambda: data(layer.lattice_interactions_array),
        "frames before": lambda: data(layer._pair_frames),
        "groups before": lambda: data(layer.interaction_groups_csr),
        "halo 100": lambda: data(layer.find_polygon_interactions(100)),
        "halo 40 served": served,
        "halo cache": lambda: data(layer._halo_map),
        "pairs": lambda: data(layer.find_polygon_interactions()),
        "lattice": lambda: data(layer.lattice_interactions_array),
        "frames": lambda: data(layer._pair_frames),
        "groups": lambda: data(layer.find_interaction_groups()),
        "groups kept": lambda: layer.find_interaction_groups() is layer.interaction_groups_csr,
        "groups csr": lambda: data(layer.interaction_groups_csr),
        "edges lattice": lambda: edges().lattice_interactions_array,
        "edges frames": lambda: edges()._pair_frames,
        "edges groups csr": lambda: edges().interaction_groups_csr,
        "edges groups": lambda: edges().find_interaction_groups(),
        "edges halo": lambda: edges().find_polygon_interactions(7),
    }


def _outcomes(open_layout, key):
    """Every call's outcome on a fresh read of ``key``."""
    calls = _calls(open_layout().read_layer(*key))
    return {name: scenes.outcome(call) for name, call in calls.items()}  # loop-ok: the calls


def counted(body, name, ran):
    """``body``, counting its calls into ``ran``."""
    def call(*args, **kwargs):
        ran[name] += 1
        return body(*args, **kwargs)
    return call


def _compare(monkeypatch, open_layout, key):
    """The current bodies (spied) and the 67173255 bodies on the same scene: their outcomes and the spy counts."""
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, P5, ("interaction_map", "interaction_groups"))
        mine = _outcomes(open_layout, key)
    ran = Counter()
    with monkeypatch.context() as patch:
        for name, body in METHODS.items():  # loop-ok: four bodies
            patch.setattr(InteractionMapMixin, name, counted(body, name, ran))
        for name, body in PROPERTIES.items():  # loop-ok: three bodies
            patch.setattr(InteractionMapMixin, name, property(counted(body, name, ran)))
        theirs = _outcomes(open_layout, key)
    assert mine == theirs
    assert set(ran) == set(METHODS) | set(PROPERTIES), ran
    assert mine["frames before"] == ("value", None) and mine["groups before"] == ("value", None)
    assert all(not column[1] for column in mine["lattice before"][1].values())  # loop-ok: six columns
    return mine, counts


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("kind", ["overlap", "abutting", "apart"])
def test_the_tables_and_lookups_answer_as_the_reference(tmp_path, monkeypatch, kind, width):
    path = interaction_scene(tmp_path, kind, width)
    mine, counts = _compare(monkeypatch, lambda: davinci.Layout(str(path), top_cell="TOP"), (1, 0))
    assert mine["halo 40 served"] == ("value", (True, 100))
    for name in ("pairs", "lattice", "frames", "groups", "groups csr"):  # loop-ok
        assert mine[name][0] == "value" and mine[name][1] is not None, (name, mine[name])
    assert mine["groups kept"] == ("value", True)
    for name in ("edges lattice", "edges frames", "edges groups csr", "edges groups", "edges halo"):  # loop-ok
        assert mine[name][:2] == ("raised", "TypeError"), (name, mine[name])
    assert counts["interaction_map answered"] >= 2 and counts["interaction_groups answered"] == 1, counts
    if kind == "overlap":
        assert len(mine["pairs"][1]["pid_1"][1]) + len(mine["lattice"][1]["pid_1"][1]) > 0


@pytest.mark.parametrize("name", ["promo", "skiplev", "sibs", "nest"])
def test_the_fixture_layouts_answer_as_the_reference(layouts, monkeypatch, name):
    mine, counts = _compare(monkeypatch, lambda: davinci.Layout(layouts[name]), (5, 0))
    assert mine["groups"][0] == "value", mine
    if name == "nest":
        assert mine["halo 100"][:2] == ("raised", "NotImplementedError") and "magnified" in mine["halo 100"][2]
        assert mine["halo cache"] == ("value", None)
    else:
        assert mine["halo 40 served"] == ("value", (True, 100)), mine["halo 40 served"]


def test_the_uncalled_cell_lookups_are_gone():
    assert not hasattr(InteractionMapMixin, "_poly_cell") and not hasattr(InteractionMapMixin, "_poly_level")
