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
"""PY100 bodies are routing only: each has no loop over engine rows and calls only its named batched kernels."""

import ast
import inspect
import textwrap

import numpy as np
import pytest

from davinci import _port_p1_cmds as cmds

pytestmark = pytest.mark.host

#: body -> the compiled entry points it may name (batched, no per-row work).
KERNELS = {
    "Mixin.rounded_corners": {"port_p1_generator_frames", "port_p1_curved"},
    "store_edges": {"_p1_field", "port_p1_edges"},
    "store_pairs": {"PairRows", "_p1_field", "port_p1_store_pairs"},
    "store_polygon": {"_p1_field", "port_p1_store_columns"},
}
#: the only iterations allowed: over fixed field-name lists (five, nine, four, two columns), never over rows.
ITERABLES = {
    "Mixin.rounded_corners": set(),
    "store_edges": {"EdgeArray.__slots__"},
    "store_pairs": {"EdgePairArray.__slots__"},
    "store_polygon": {"('cell_trans_id', 'vertex_count', '_ortho', '_ring')", "('_ortho', '_ring')"},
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
def test_only_the_named_kernels_are_used(name):
    named = {node.attr for node in ast.walk(_tree(name)) if isinstance(node, ast.Attribute)
             and isinstance(node.value, ast.Name) and node.value.id == "_kernel"}
    assert named == KERNELS[name]


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_no_numpy_work(name):
    names = {node.id for node in ast.walk(_tree(name)) if isinstance(node, ast.Name)}
    assert not names & {"np", "numpy", "torch"}


def test_polygon_store_of_nothing_is_nothing():
    assert cmds.store_polygon(None) is None


@pytest.mark.parametrize("dtype", ["int16", "uint32", "float64", "bool"])
def test_column_width_refuses_other_dtypes_with_its_text(dtype):
    with pytest.raises(TypeError) as caught:
        cmds._column_width(np.zeros(2, dtype))
    assert str(caught.value) == "coordinates must hold int32 or int64 values"


@pytest.mark.parametrize("dtype,bits", [("int32", 32), ("int64", 64)])
def test_column_width_reads_the_dtype(dtype, bits):
    assert cmds._column_width(np.zeros(2, dtype)) == bits
