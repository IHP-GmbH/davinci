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
"""``connect`` -- the netter's declarations, and what they do to the nets.

WHAT IS PINNED HERE is the object, not the geometry: that a
``layout.connectivity()`` is fresh each time and the newest is the
default, that ``connect`` registers both operands by identity and
connects each to itself, that a later ``connect`` invalidates an
extraction and a ``clear_connections`` forgets everything, that the two
spellings the ported decks add (``extract``, ``cache_rule_pairs``) are
accepted and mean what their docstrings say, and that every wrong
operand is refused with a message naming the fix. The partition itself
is ``test_cmd_nets.py``'s.
"""

import numpy as np
import pytest

import _cmdnets as cn


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """The stack opened and read once per module: reading twice raises."""
    layout = cn.opened(str(tmp_path_factory.mktemp("connect")))
    return layout, cn.layers(layout)


class TestTheObject:
    """``layout.connectivity()`` and its lifecycle."""

    def test_a_connectivity_is_fresh_each_call_and_the_newest_is_the_default(self, stack):
        layout, (w, t, _v) = stack
        first = layout.connectivity()
        first.connect(w, t)
        second = layout.connectivity()
        assert second is not first
        assert repr(second) == "<davinci.Connectivity layers=0 pairs=0 not extracted>"
        second.connect(w, w)
        # the bare spelling resolves the NEWEST: no strap, so w0 and
        # w1 are two nets there and one net in the first
        assert w.nets().net_ids[0] != w.nets().net_ids[1]
        assert first.nets(w).net_ids[0] == first.nets(w).net_ids[1]
        assert w.nets(first).net_ids.tolist() == first.nets(w).net_ids.tolist()

    def test_connect_registers_both_operands_once_by_identity(self, stack):
        layout, (w, t, v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        c.connect(t, w)
        c.connect(w, w)
        assert repr(c) == "<davinci.Connectivity layers=2 pairs=2 not extracted>"
        c.connect(t, v)
        assert repr(c) == "<davinci.Connectivity layers=3 pairs=3 not extracted>"

    def test_a_registered_layer_is_connected_to_itself(self, stack):
        layout, (w, _t, v) = stack
        c = layout.connectivity()
        # V is named only as the OTHER operand of a pair with a layer it
        # never touches; its own rows must still be one net each
        c.connect(w, v)
        ids = c.nets(w).net_ids
        assert ids[4] == ids[5] and ids[6] == ids[7]
        assert c.nets(v).net_ids.tolist() == [int(ids[8])]

    def test_a_later_connect_invalidates_the_extraction(self, stack):
        layout, (w, t, v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        before = c.nets(w).net_ids
        assert "nets" in repr(c)
        assert before[8] != c.nets(t).net_ids[1]
        c.connect(t, v)
        assert "not extracted" in repr(c)
        assert c.nets(w).net_ids[8] != c.nets(t).net_ids[1], "W and V are not joined yet"
        c.connect(w, v)
        assert c.nets(w).net_ids[8] == c.nets(t).net_ids[1]

    def test_extract_runs_the_extraction_now_and_is_idempotent(self, stack):
        layout, (w, t, _v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        c.extract()
        assert "6 nets" not in repr(c) and " nets" in repr(c)
        held, labels = c.nets(w).net_ids, c._labels  # noqa: SLF001
        c.extract()
        # idempotent: the extraction's labels are kept, not recomputed (each
        # nets() answer is a fresh native column, so identity of the ids
        # column is not the test)
        assert c._labels is labels  # noqa: SLF001
        assert np.array_equal(c.nets(w).net_ids, held)

    def test_clear_connections_forgets_every_layer_and_pair(self, stack):
        layout, (w, t, _v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        c.nets(w)
        c.clear_connections()
        assert repr(c) == "<davinci.Connectivity layers=0 pairs=0 not extracted>"
        with pytest.raises(ValueError, match="not used in a connect"):
            c.nets(w)

    def test_cache_rule_pairs_is_an_accepted_no_op(self, stack):
        layout, (w, t, _v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        assert c.cache_rule_pairs(False) is None
        assert c.cache_rule_pairs(True) is None
        assert "no-op" in c.cache_rule_pairs.__doc__.lower().replace("no-op", "no-op")
        assert "IGNORED" in c.cache_rule_pairs.__doc__
        assert c.nets(w).size == w.size


class TestTheRefusals:
    """Every wrong operand names its fix."""

    def test_connect_refuses_what_is_not_a_polygon_layer(self, stack):
        layout, (w, _t, _v) = stack
        c = layout.connectivity()
        with pytest.raises(TypeError, match="polygon or text layers"):
            c.connect(w, 3)
        with pytest.raises(TypeError, match="polygon or text layers"):
            c.connect(w.to_edges(), w)
        with pytest.raises(TypeError, match="polygon or text layers"):
            c.connect(w.space(0.5), w)

    def test_nets_refuses_a_layer_that_took_part_in_no_connect(self, stack):
        layout, (w, t, v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        with pytest.raises(ValueError, match="not used in a connect"):
            c.nets(v)
        with pytest.raises(ValueError, match="not used in a connect"):
            c.nets(w & t)

    def test_a_derived_layer_is_not_its_source(self, stack):
        layout, (w, t, _v) = stack
        c = layout.connectivity()
        c.connect(w, t)
        with pytest.raises(ValueError, match="not used in a connect"):
            c.nets(w.with_area(0.5, 2.0))

    def test_the_bare_spelling_needs_a_connectivity_to_exist(self, tmp_path):
        layout = cn.opened(str(tmp_path))
        w, _t, _v = cn.layers(layout)
        with pytest.raises(RuntimeError, match="layout.connectivity"):
            w.nets()

    def test_net_ids_is_none_on_a_layer_that_carries_none(self, stack):
        layout, (w, _t, _v) = stack
        assert w.net_ids is None
        assert w.select(np.array([0, 1])).net_ids is None
