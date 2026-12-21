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
"""PY096 bodies are routing only: each has no loop over engine rows and calls only its named batched kernels."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from davinci import _port_p1_cmds as cmds

pytestmark = pytest.mark.host

#: body -> the compiled entry points it may call (one batched call each, no per-row work).
KERNELS = {
    "_merged_operand": set(),
    "_local_generator": {"port_p1_generator_commutes", "port_p1_rings"},
    "_deep_moved": {"port_p1_regular"},
    "_deep_generator": {"port_p1_regular", "port_p1_generator_commutes", "regular_frame_operand",
                        "port_p1_generator_frames"},
    "_frame_source": set(),
    "cell_frame_rows": {"port_p1_regular", "port_p1_any_mirrored"},
}
LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _tree(name):
    return ast.parse(textwrap.dedent(inspect.getsource(getattr(cmds, name))))


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_no_loop_over_rows(name):
    assert not [node for node in ast.walk(_tree(name)) if isinstance(node, LOOPS)]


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


def test_frame_source_prefers_the_whole_then_the_source_then_itself():
    whole, source = object(), object()
    assert cmds._frame_source(SimpleNamespace(_hwhole=whole, _source=source)) is whole
    layer = SimpleNamespace(_hwhole=None, _source=source)
    assert cmds._frame_source(layer) is source
    layer = SimpleNamespace(_hwhole=None, _source=None)
    assert cmds._frame_source(layer) is layer
