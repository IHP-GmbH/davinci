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
"""Every corpus family crosses the public Layer command inventory.

Marker equality and exported report content are separate assertions. Both edges retain
their direction; symmetric pairs use the report writer's lesser-edge order.
The independent oracle always receives the hierarchical file in deep mode, and
its answer is compared with the engine's as FLATTENED geometry: polygons by NOT
both ways (1-dbu opening), edges and edge pairs by NOT INTERACT both ways and,
except for the distance checks, the directed edge NOT both ways.
"""

import inspect

import davinci
import pytest

from hiercorpus import FAMILIES, write
from hiercorpus.commands import AREA_COMMANDS, COMMANDS, OPERATORS, run
from hiercorpus.compare import (assert_deep_geometry, assert_deep_reference, assert_equal, assert_flat_equal,
                                edge_frame_dependent, frame_dependent, report_snapshot, snapshot)
from hiercorpus.oracle import Oracle
from hiercorpus.runtime import corpus_runtime as corpus_runtime

pytestmark = [pytest.mark.host]
__all__ = ["corpus_runtime"]
ORACLES = [c for c in COMMANDS if c.oracle]


@pytest.fixture(scope="module", params=FAMILIES)
def corpus(request, tmp_path_factory):
    """One on-disk pair per family; commands read new handles each time."""
    family = request.param
    root = tmp_path_factory.mktemp("hier_" + family)
    hier, flat = write(root, family)
    yield family, root, (hier, flat), Oracle(hier)


def test_public_inventory_is_complete():
    names = {c.name for c in COMMANDS}
    public = {name for name in dir(davinci.Layer)
              if not name.startswith("_") and callable(getattr(davinci.Layer, name))}
    assert public <= names, f"add representative cases for: {sorted(public - names)}"
    assert set(OPERATORS) <= names
    assert len(COMMANDS) == len(names), "duplicate command cases need variant ids"
    assert all(inspect.isroutine(getattr(davinci.Layer, n)) for n in public)


def _run(command, path, root):
    layout = davinci.Layout(str(path), top_cell="TOP")
    return run(command, layout, root)


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: c.name)
def test_flat_equivalence(corpus, command, tmp_path):
    family, _, paths, _ = corpus
    if frame_dependent(family, command.name):
        assert_deep_geometry(_run(command, paths[0], tmp_path), Oracle(paths[0]), command)
        return
    if edge_frame_dependent(family, command.name):
        assert_deep_reference(_run(command, paths[0], tmp_path), paths[0], command)
        return
    answers = [_run(command, path, tmp_path) for path in paths]
    merged = command.name in AREA_COMMANDS
    assert_equal(snapshot(answers[0], merged=merged), snapshot(answers[1], merged=merged))


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: c.name)
def test_report_order(corpus, command, tmp_path):
    """Compare content across hierarchy changes; fixed-layout order has its own tests."""
    family, _, paths, _ = corpus
    if frame_dependent(family, command.name):
        assert_deep_geometry(_run(command, paths[0], tmp_path), Oracle(paths[0]), command)
        return
    if edge_frame_dependent(family, command.name):
        assert_deep_reference(_run(command, paths[0], tmp_path), paths[0], command)
        return
    answers = [_run(command, path, tmp_path) for path in paths]
    if all(hasattr(a, "lay_type") for a in answers):
        rows = [report_snapshot(a, tmp_path / f"report_{i}.lyrdb",
                                merged=command.name in AREA_COMMANDS)
                for i, a in enumerate(answers)]
        assert_equal(rows[0], rows[1])


@pytest.mark.parametrize("command", ORACLES, ids=lambda c: c.name)
def test_deep_reference(corpus, command, tmp_path):
    _, _, paths, _ = corpus
    # Deep queries can push resolved shapes into their shared store. Reimport
    # the original layout so earlier commands cannot change this oracle's rows.
    oracle = Oracle(paths[0])
    assert_flat_equal(_run(command, paths[0], tmp_path), oracle.run(command), command.name)
