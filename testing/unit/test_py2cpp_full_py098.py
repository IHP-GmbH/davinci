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
"""PY098 bodies are routing only: each has no loop over engine rows and calls only its named batched kernels."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from davinci import _port_p1_cmds as cmds

pytestmark = pytest.mark.host

#: body -> the compiled entry points it may call (batched, no per-row work).
KERNELS = {
    "from_rings": {"port_p1_rings", "port_p1_metadata", "port_p1_store_columns"},
    "Mixin._p1_pair": {"_p8_packed_pair_owner", "_p8_packed_pair_edges", "port_p1_pairs"},
    "Mixin._p1_extend": {"port_p1_edges"},
    "Mixin._p1_extents": {"port_p1_edges", "port_p1_rings"},
    "Mixin._p1_segments": {"port_p1_edges"},
}
#: the only iterations allowed: over a fixed handful of scalar names or column slots, never over rows.
ITERABLES = {
    "from_rings": set(),
    "Mixin._p1_pair": {"EdgePairArray.__slots__"},
    "Mixin._p1_extend": {"names"},
    "Mixin._p1_extents": set(),
    "Mixin._p1_segments": set(),
}
LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _function(name):
    owner = cmds
    for part in name.split("."):
        owner = getattr(owner, part)
    return owner


def _tree(name):
    return ast.parse(textwrap.dedent(inspect.getsource(_function(name))))


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_iterations_run_over_fixed_scalar_names_only(name):
    loops = [node for node in ast.walk(_tree(name)) if isinstance(node, LOOPS)]
    iterated = set()
    for node in loops:
        for generator in getattr(node, "generators", []):
            iterated.add(ast.unparse(generator.iter))
        if isinstance(node, (ast.For, ast.AsyncFor)):
            iterated.add(ast.unparse(node.iter))
        assert not isinstance(node, ast.While)
    assert iterated == ITERABLES[name]


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_only_the_named_kernels_are_called(name):
    called = {node.func.attr for node in ast.walk(_tree(name)) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
              and node.func.value.id == "_kernel"}
    assert called == KERNELS[name]


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_no_numpy_work(name):
    names = {node.id for node in ast.walk(_tree(name)) if isinstance(node, ast.Name)}
    assert not names & {"np", "numpy", "torch"}


def _layer(kind):
    return SimpleNamespace(lay_type=kind)


def _refusal(call):
    with pytest.raises(TypeError) as caught:
        call()
    return str(caught.value)


def test_extend_refusals_keep_text_and_order():
    extend = cmds.Mixin._p1_extend
    # two faults at once: the layer kind is checked before the distance count
    assert _refusal(lambda: extend(_layer("polygon"), "extended", (1, 2, 3, 4, 5), {})) == (
        "extended needs an edge layer, this one is 'polygon'")
    # the count before the names, the names before the duplicates
    assert _refusal(lambda: extend(_layer("edge"), "extended", (1, 2, 3, 4, 5), {"x": 1})) == (
        "extended takes at most 4 distances, got 5")
    assert _refusal(lambda: extend(_layer("edge"), "extended", (1,), {"x": 1, "begin": 2})) == (
        "extended got unknown distances ['x']; it takes ['begin', 'end', 'outside', 'inside']")
    assert _refusal(lambda: extend(_layer("edge"), "extended", (1,), {"begin": 2})) == (
        "extended got ['begin'] both positionally and by name")


def test_segments_refuse_a_non_edge_layer_before_reading_arguments():
    segments = cmds.Mixin._p1_segments
    assert _refusal(lambda: segments(_layer("polygon"), "centers", object(), object(), 0)) == (
        "centers needs an edge layer, this one is 'polygon'")
