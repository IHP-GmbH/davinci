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
"""PY099 bodies are routing only: each has no loop over engine rows and calls only its named batched kernels."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from davinci import _port_p1_cmds as cmds

pytestmark = pytest.mark.host

#: body -> the compiled entry points it may name (batched, no per-row work).
KERNELS = {
    "Mixin._p1_transform": {"port_p1_edges", "port_p1_rings"},
    "Mixin._p1_snap": {"port_p1_rings"},
    "Mixin.corners": {"port_p1_corner_frames", "port_p1_rings", "port_p1_region"},
    "Mixin.hulls": {"port_p1_hulls"},
    "Mixin.row_vertices": {"port_p1_metadata"},
    "Mixin.vertices_of": {"port_p1_gather", "port_p1_vertices"},
    "Mixin.edges": {"port_p1_rings"},
    "Mixin.smoothed": {"port_p1_curve_columns"},
}
#: the only iterations allowed: over the fixed scalar angle grammar, never over rows.
ITERABLES = {name: set() for name in KERNELS}
ITERABLES["Mixin.corners"] = {"range(-180, 181, 45)"}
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


def _refusal(call, kind=TypeError):
    with pytest.raises(kind) as caught:
        call()
    return str(caught.value)


def test_transform_checks_the_magnification_before_any_distance():
    transform = cmds.Mixin._p1_transform
    # two faults at once: a bad magnification and a bad distance; the receiver is never read
    assert _refusal(lambda: transform(SimpleNamespace(), "transformed", 0.0, 0, False, "x", "y")) == (
        "transformed needs a positive magnification, got 0")
    assert _refusal(lambda: transform(SimpleNamespace(), "transformed", 0.0, True)) == (
        "transformed needs a positive magnification, got True")
    assert _refusal(lambda: transform(SimpleNamespace(), "transformed", 0.0, -1.5)) == (
        "transformed needs a positive magnification, got -1.5")


@pytest.mark.parametrize("grids", [(), (1, 2, 3)])
def test_snap_refuses_the_grid_count_before_reading_the_layer(grids):
    assert _refusal(lambda: cmds.Mixin._p1_snap(SimpleNamespace(), "snap", grids)) == (
        f"snap takes one grid or two, got {len(grids)}")
