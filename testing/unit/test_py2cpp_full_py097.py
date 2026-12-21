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
"""PY097 bodies are routing only: each has no loop over engine rows and calls only its named batched kernels."""

import ast
import inspect
import textwrap

import pytest

from davinci import _port_p1_cmds as cmds

pytestmark = pytest.mark.host

#: body -> the compiled entry points it may call (batched, no per-row work).
KERNELS = {
    "_certified_variants": {"port_p1_isolated_cell_rows", "port_p1_isolated_frames"},
    "_route_rows_unbuilt": set(),
    "_cell_frames": {"port_p1_unmagnified", "facade_column"},
    "_framed_receiver": set(),
    "cell_frame_edges": {"port_p1_unmagnified", "port_p1_simple_rings", "port_p1_rings", "port_p1_select"},
    "_cell_frame_extents": {"port_p1_unmagnified", "port_p1_quarter_turns", "port_p1_rings"},
    "_answer": set(),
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


def test_route_rows_unbuilt_reads_the_hollow_predicate_of_the_type():
    class Plain:
        pass

    class Hollow:
        def _cpp_hollow(self):
            return 1

    class Full:
        def _cpp_hollow(self):
            return 0

    assert cmds._route_rows_unbuilt(Plain()) is False
    assert cmds._route_rows_unbuilt(Hollow()) is True
    assert cmds._route_rows_unbuilt(Full()) is False
