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
"""``or`` -- the MERGING union, spelled ``a | b``.

The reference draws the line here: ``|`` merges and ``+`` does not, and
the two decks use both. So this suite checks the merge as hard as the
coverage -- an ``or`` whose row count matched ``join``'s would be a
``join`` under another name.
"""

import pytest

import _cmdbuilders as cb


ORACLE = cb.load('or')
VARIANTS = ORACLE["variants"]


@pytest.fixture(params=cb.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its three receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    tuple
        ``(a, b, edges)``.
    """
    layout = cb.opened(ORACLE, str(tmp_path), request.param)
    return cb.receivers(ORACLE, layout)


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    def test_union_matches(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a | b, VARIANTS["18/0"])
        assert got == want

    def test_edge_union_matches(self, case):
        _a, b, edges = case
        got, want = cb.agrees(edges | b.to_edges(), VARIANTS["19/0"],
                              edges=True)
        assert got == want

    def test_the_named_alias_is_the_operator(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a.or_(b), VARIANTS["18/0"])
        assert got == want


class TestMerging:
    """What separates `or` from `join`."""

    def test_it_merges_where_join_concatenates(self, case):
        a, b, _edges = case
        assert (a | b).size < a.join(b).size

    def test_union_with_itself_is_the_merge(self, case):
        a, _b, _edges = case
        assert int((a | a).area().value) == int((a | a | a).area().value)

    def test_it_is_commutative(self, case):
        a, b, _edges = case
        assert int((a | b).area().value) == int((b | a).area().value)

    def test_inclusion_exclusion_holds(self, case):
        a, b, _edges = case
        left, right = int((a | a).area().value), int((b | b).area().value)
        assert int((a | b).area().value) == \
            left + right - int((a & b).area().value)

    def test_an_empty_operand_returns_the_other_merged(self, case):
        a, b, _edges = case
        assert int((a | b.select([])).area().value) == \
            int((a | a).area().value)

    def test_coincident_edges_collapse_in_an_edge_union(self, case):
        _a, _b, edges = case
        assert (edges | edges).size == edges.size


class TestRefusals:
    """What the union will not do."""

    def test_it_refuses_a_mixed_pair(self, case):
        a, _b, edges = case
        with pytest.raises(TypeError, match="same type on both sides"):
            a | edges

    def test_the_class_operator_is_not_the_instance_one(self, case):
        # `hasattr(Layer, "__or__")` is True on ANY class -- it resolves
        # to `type.__or__`, the PEP 604 annotation operator that makes
        # `Layer | None` a type. It was True before this group existed
        # and says nothing about whether an instance can be unioned.
        from davinci.builders import PolygonBuildMixin
        from davinci.layer import Layer
        assert "__or__" not in vars(Layer)
        assert "__or__" in vars(PolygonBuildMixin)
        assert hasattr(Layer, "__or__")          # the false positive
