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
"""The near projection's subject windows read from the edge set, against the reference (67173255).

``_rows_near_subject`` (67173255) copied the subject's edge rows into an int64 NumPy array and
handed it to the window kernel; ``port_p2_edge_windows`` reads the same rows from the set and
writes the same boxes. Compared on random and extreme edge sets, and the near projection and the
edge parts end to end with the reference body in place.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2
from davinci.settings import settings

import _gdsgen as g

pytestmark = pytest.mark.host
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def deep_cpp_route(monkeypatch):
    """The CPU run's deep route, small fixtures included (test_wave_c_deep_join's settings)."""
    from davinci import _cppcmds, _cppresolve

    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(_cppcmds, "_DEEP_PAIR_FLAT_FLOOR", 0)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    deep_cpp_route(monkeypatch)


def base_windows(edges):
    """The reference body's windows: the rows copied to int64, then the window kernel."""
    rows = np.asarray(edges.rows(), dtype=np.int64).reshape(-1, 4)
    return _kernel.facade_edge_windows(rows)


def base_rows_near_subject(source, edges):
    """``_rows_near_subject`` at 67173255, verbatim."""
    from davinci._cppcmds import _flat_row_count, projected_deep
    from davinci.placement import route_projection

    if source._lay_type != "polygon" or not projected_deep(source):
        return None
    count, placed = int(edges.count()), _flat_row_count(source)
    if placed is None or count * p2._NEAR_BREAK_EVEN > placed:
        return None
    rows = np.asarray(edges.rows(), dtype=np.int64).reshape(-1, 4)
    windows = _kernel.facade_edge_windows(rows)
    try:
        sizes, x, y = route_projection(source, own_frame=False, windows=windows)[:3]
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f"the flat projection is refused: {exc}") from exc
    return x, y, sizes


def edges_of(rows):
    return _kernel.Edges.from_rows(1 << 16, np.asarray(rows, dtype=np.int64).reshape(-1, 4))


def same(got, want):
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want, strict=True)


@pytest.mark.parametrize("seed", range(20))
def test_the_windows_match_the_reference_on_random_edges(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 80))
    a = rng.integers(-5000, 5000, (n, 2))
    b = a + rng.integers(-900, 900, (n, 2))
    b[(a == b).all(axis=1), 0] += 1
    edges = edges_of(np.hstack((a, b)))
    same(_kernel.port_p2_edge_windows(edges), base_windows(edges))


@pytest.mark.parametrize("rows", [
    [],
    [[0, 0, 100, 0]],
    [[100, 0, 0, 0], [0, 100, 0, 0], [5, 5, -5, -5]],
    [[INT32_MIN, INT32_MIN, INT32_MAX, INT32_MAX], [INT32_MAX, INT32_MIN, INT32_MIN, INT32_MAX]],
    [[0, 0, 10, 0], [0, 0, 10, 0], [10, 0, 0, 0]],
])
def test_the_windows_match_the_reference_on_edge_cases(rows):
    edges = edges_of(rows)
    same(_kernel.port_p2_edge_windows(edges), base_windows(edges))


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def layout_of(tmp_path):
    leaf = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, [(2000, 0), (2600, 0), (2000, 600)])
            + g.boundary(1, 0, _rect(3000, 0, 3500, 500)))
    top = (g.aref("LEAF", 0, 0, 8, 8, 10000, 10000) + g.sref("LEAF", 100000, 0, angle=90)
           + g.boundary(2, 0, _rect(500, -100, 2100, 300)) + g.boundary(2, 0, _rect(20500, 10200, 22100, 10300)))
    path = tmp_path / "near.gds"
    path.write_bytes(g.library(g.structure("LEAF", leaf) + g.structure("TOP", top)))
    return davinci.Layout(str(path))


def listed(columns):
    return None if columns is None else tuple(np.asarray(c).tolist() for c in columns)


def test_the_near_rows_match_the_reference(tmp_path):
    from davinci.cpproute import CppLayer

    layout = layout_of(tmp_path)
    argument = CppLayer.adopt(layout.read_layer(1, 0))
    subject = CppLayer.adopt(layout.read_layer(2, 0).to_edges())
    edges = subject._cpp_edges()
    want = listed(base_rows_near_subject(argument._source, edges))
    assert want is not None, "the fixture stopped taking the near projection"
    assert listed(p2._rows_near_subject(argument._source, edges)) == want


@pytest.mark.parametrize("command", ["inside_part", "outside_part"])
def test_the_edge_parts_answer_as_with_the_reference_body(tmp_path, monkeypatch, command):
    def run():
        layout = layout_of(tmp_path)
        before = dict(p2.CUTTING_PROJECTIONS)
        out = getattr(layout.read_layer(2, 0).to_edges(), command)(layout.read_layer(1, 0))
        ea = out.edge_array
        counts = {k: p2.CUTTING_PROJECTIONS[k] - before[k] for k in before}
        return out.size, tuple(np.asarray(getattr(ea, n)).tolist() for n in ("x1", "y1", "x2", "y2")), counts

    monkeypatch.setattr(p2, "_rows_near_subject", base_rows_near_subject)
    want = run()
    monkeypatch.undo()
    deep_cpp_route(monkeypatch)
    assert run() == want
    assert want[0] > 0
