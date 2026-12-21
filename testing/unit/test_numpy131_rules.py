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
"""The reached facade functions may use NumPy only at array interfaces."""
import ast
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2] / "python" / "davinci"
SITES = {
    "_cppbent.py": ("host_merged_in_clusters", "_bent_placements", "_array_members"),
    "_cppcmds.py": ("_host_deep_merged", "_host_rectilinear", "_cpp_selection"),
    "_cppfilters.py": ("_ring_boundary_edges",),
    "_cpphier_polygons.py": ("sizes",),
    "_native_builders.py": ("attributed_columns",),
    "_port_p2_cmds.py": ("_rows_near_subject",),
    "_port_p5_cmds.py": ("fork_owner", "attributed_rows", "split_totals"),
    "connectivity.py": ("_register_text", "_violating_metal", "_native_totals", "_native_primary"),
    "cppnets.py": ("_rows_and_forks", "_relabelled", "_copies_record"),
    "_port_hier_merge.pxi": ("relate_to",),
    "_port_p5.pxi": ("_p5_map_result",),
    "_port_p7.pxi": ("p7_box_rings",),
    "_native_payloads.pxi": ("put",),
    "layer.py": ("rows_with_vertices",),
    "layout.py": ("placed_points",),
    "_port_p8.pxi": ("facade_selection_rows", "facade_array_members", "facade_bent_placements",
                     "facade_edge_windows", "facade_split_masks", "facade_split_combine",
                     "facade_wanted_rows", "facade_prepare_queries", "facade_placed_points"),
}
INTERFACE_CALLS = {"asarray", "ascontiguousarray", "dtype", "empty", "frombuffer", "int64"}


def function_source(source, name):
    """Extract a Python or Cython function, including nested code."""
    lines = source.splitlines()
    pattern = re.compile(r"^( *)(?:def |cdef .*? )" + re.escape(name) + r"\(")
    start = next(i for i, line in enumerate(lines) if pattern.match(line))
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = start + 1
    while end < len(lines):
        line = lines[end]
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        end += 1
    return "\n".join(lines[start:end])


def computations(source, allowed):
    """Reject namespace math and reduction methods, including renamed imports."""
    aliases = {"np", "_np", "numpy"}
    aliases.update(re.findall(r"import numpy as (\w+)", source))
    calls = []
    for alias in aliases:
        calls += re.findall(r"\b" + re.escape(alias) + r"\.(\w+(?:\.\w+)*)\s*\(", source)
    imported = re.findall(r"from numpy import ([^\n]+)", source)
    calls += [part.strip().split()[0] for group in imported for part in group.split(",")]
    bad = [call for call in calls if call not in allowed]
    bad += re.findall(r"\.(sum|any|all|min|max|cumsum|nonzero|argsort)\s*\(", source)
    return bad


@pytest.mark.parametrize("filename,name", [(f, n) for f, names in SITES.items() for n in names])
def test_reached_functions_only_use_array_interfaces(filename, name):
    source = function_source((ROOT / filename).read_text(), name)
    allowed = INTERFACE_CALLS | ({"broadcast_to"} if name == "_copies_record" else set())
    assert computations(source, allowed) == []


def test_guard_rejects_reintroduced_computation():
    assert computations("np.ones(n); np.minimum(a, b); a.sum(); _np.arange(n)", INTERFACE_CALLS)
    assert computations("import numpy as arr; arr.full(n, 4)", INTERFACE_CALLS)
    assert computations("from numpy import zeros", INTERFACE_CALLS)
    assert computations("np.add.at(a, b, c)", INTERFACE_CALLS)
    assert not computations("np.asarray(a); np.empty(n); np.dtype('int64')", INTERFACE_CALLS)


def test_oracle_is_test_only():
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert "_numpy131_oracle" not in ast.unparse(node)
