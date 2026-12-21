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
"""Conditional selection membership: ``if_all`` / ``if_any`` / ``if_none`` as row-set algebra.

The public commands run on the C++ route (``_port_p3_cmds``), as they did at 67173255; the preserved
``_command_bodies/splitsel.py`` bodies are not reached (they name a ``_merged_view`` no layer has).
The answers are checked against the algebra itself: a selection's own rows, a result layer's rows
attributed by contact (``interacting``; an edge pair through both its edge sides), combined by
intersection, union or complement.
"""

import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci._command_bodies import splitsel
from test_cpproute_distance import write_scene


def base_host_rows(index):
    """67173255 ``_command_bodies/splitsel.py:47-62``, verbatim."""
    import numpy as np

    return np.asarray(index).astype(np.int64, copy=False)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance differentials' scene."""
    return write_scene(str(tmp_path_factory.mktemp("sp06") / "scene.gds"))


@pytest.fixture
def unreached(monkeypatch):
    """Make the preserved bodies fail if a public path reaches them."""
    def refuse(*args, **kwargs):
        raise AssertionError("a preserved splitsel body ran")

    monkeypatch.setattr(splitsel, "_host_rows", refuse)
    monkeypatch.setattr(splitsel.SelectSplitMixin, "_if_rows", refuse)
    monkeypatch.setattr(splitsel.SelectSplitMixin, "_if_attributed", refuse)


def rows_of(layer):
    """A layer's rows as plain lists."""
    return [np.asarray(column).tolist() for column in layer.row_vertices()[:3]]


def contact(layer, cond):
    """The receiver rows a result layer touches, by contact."""
    if cond.lay_type.removesuffix("_ref") == "edge_pair":
        cond = cond.first_edges().join(cond.second_edges())
    hit = layer.interacting(cond)
    return set(np.asarray(hit.index_ref).tolist()) if hit.size else set()


MODES = ("if_all", "if_any", "if_none")


@pytest.mark.parametrize("where", MODES)
@pytest.mark.parametrize("case", ["none", "selections", "pairs", "polygons", "mixed", "edges"])
def test_membership_is_the_row_set_algebra(scene, where, case, unreached):
    layout = davinci.Layout(scene)
    # A raw receiver answers about its rows as drawn, so a selection of them is a condition.
    merged = layout.read_layer(1, 0)
    layer, other = merged.raw(), layout.read_layer(2, 0)
    picks = {"first": [0, 1, 2, 5], "second": [1, 2, 3, 9]}
    first, second = layer.select(picks["first"]), layer.select(picks["second"])
    # The checks run on the merged twin (a raw receiver refuses them); their pairs attribute by contact.
    conditions = {
        "none": lambda: (), "selections": lambda: (first, second), "pairs": lambda: (merged.space(2.0),),
        "polygons": lambda: (other,), "mixed": lambda: (first, merged.width(1.0), other),
        "edges": lambda: (other.to_edges(),),
    }[case]()
    sets = [set(picks["first"]) if cond is first else set(picks["second"]) if cond is second
            else contact(layer, cond) for cond in conditions]
    every = set(range(layer.size))
    if where == "if_all":
        kept = set.intersection(every, *sets)
    elif where == "if_any":
        kept = set().union(*sets)
    else:
        kept = every - set().union(*sets)
    got = getattr(layer, where)(*conditions)
    assert rows_of(got) == rows_of(layer.select(sorted(kept)))


@pytest.mark.parametrize("where", MODES)
def test_the_refusals_keep_their_class_and_text(scene, where, unreached):
    layout = davinci.Layout(scene)
    layer, other = layout.read_layer(1, 0).raw(), layout.read_layer(2, 0)
    with pytest.raises(TypeError) as got:
        getattr(layer, where)(layer.select([0]), 3)
    assert str(got.value) == (f"{where} takes selections from this layer or result layers to attribute by "
                              f"contact, got int")
    with pytest.raises(TypeError) as foreign:
        getattr(layer, where)(other.select([0]))
    assert str(foreign.value) == "condition rows are receiver-relative and name a different owner"


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint32, np.uint64])
def test_a_carrier_index_converts_as_astype_did(dtype):
    class Carrier:
        index_ref = np.array([0, 3, 7], dtype)

    got = splitsel._host_rows(Carrier())
    want = base_host_rows(Carrier.index_ref)
    assert np.asarray(got).dtype == np.int64 and np.asarray(got).tolist() == want.tolist()
    if dtype == np.int64:
        assert np.shares_memory(np.asarray(got), Carrier.index_ref)


def test_a_selection_index_stays_native(scene):
    layer = davinci.Layout(scene).read_layer(1, 0)
    rows = splitsel._host_rows(layer.select([1, 4]))
    plain = rows.export() if isinstance(rows, _kernel._PinnedColumn) else np.asarray(rows)
    assert plain.dtype == np.int64 and plain.tolist() == [1, 4]
