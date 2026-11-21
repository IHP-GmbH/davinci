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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""Compiled scalar context and sloped hierarchical interaction-group unions."""

import os
from pathlib import Path
import subprocess
import sys

import klayout.db as db
import numpy as np
import pytest

from davinci import _kernel as core
from davinci import _native_guard as guard
from davinci import _runcontext as context
from davinci.settings import settings
from test_native_strict import operands


@pytest.fixture(autouse=True)
def native_settings(monkeypatch):
    """Run eager host commands under a one-thread ceiling."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "max_threads", 1)
    before = guard.set_mode("off")
    yield
    guard.set_mode(before)


def test_context_settings_are_resolved_in_cpp(monkeypatch):
    """Settings changes reach the one native context without legacy helpers."""
    monkeypatch.setattr(settings, "threads", 3)
    monkeypatch.setattr(settings, "max_threads", 1)
    monkeypatch.setattr(settings, "max_memory_gb", .125)
    monkeypatch.setattr(settings, "device", "gpu")
    assert context.resolve_threads() == 1
    assert context.memory_ceiling() == .125
    assert context.device_word() == "cpu"
    before = core.run_context_accelerated(True)
    try:
        assert context.device_word() == "gpu"
        assert core.run_context_accelerated()
    finally:
        core.run_context_accelerated(before)
    assert context.device_word() == "cpu"
    assert context.coord_width(np.dtype("int64"), "test") == np.dtype("int64")
    assert context.coord_width(np.dtype("int32"), "test") == np.dtype("int32")
    with pytest.raises(TypeError, match="coordinate width"):
        context.coord_width(np.float64, "test")


@pytest.mark.parametrize("kind", ["flat", "hier"])
def test_scalar_helpers_are_unreachable_on_native_commands(tmp_path, kind, monkeypatch):
    """Poison the old body after setup, then exercise native public forms."""
    data = operands(tmp_path, kind)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("legacy scalar helper reached")

    from davinci._command_bodies.layer import LayerBodies

    monkeypatch.setattr(LayerBodies, "size", property(forbidden))
    assert len(data.a) > 0
    assert data.a.coord_dtype == np.dtype("int32")
    assert data.a.width(.2).size >= 0
    assert (data.a & data.b).size >= 0
    assert data.a.to_edges().size > 0


def _region(result):
    """Convert ring columns to the geometry oracle without losing holes."""
    region = db.Region()
    offset = 0
    for size in result["sizes"]:
        stop = offset + int(size)
        points = [db.Point(int(x), int(y)) for x, y in
                  zip(result["x"][offset:stop], result["y"][offset:stop])]
        region.insert(db.Polygon(points))
        offset = stop
    return region.merged()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("overlap", [1, 2, 3])
def test_sloped_group_union_matches_geometry_oracle(dtype, overlap):
    """A multi-ring sloped group uses the exact compiled counted union."""
    rings = [[(0, 0), (0, 100), (100, 100), (100, 0)],
             [(0, 0), (0, 100), (100, 0)],
             [(0, 0), (100, 100), (100, 0)]]
    x = np.array([x for ring in rings for x, _ in ring], dtype=dtype)
    y = np.array([y for ring in rings for _, y in ring], dtype=dtype)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    got = core.port_p5_merge_groups(x, y, sizes, [0, 1, 2], [0, 0, 0], [0], [0], overlap=overlap, threads=1)
    source = db.Region()
    for ring in rings:
        source.insert(db.Polygon([db.Point(*point) for point in ring]))
    assert got is not None
    assert (_region(got) ^ source.merged(False, overlap)).is_empty()


@pytest.mark.parametrize("kind", ["flat", "hier"])
def test_public_group_merge_has_no_reference_fallback(tmp_path, kind, monkeypatch):
    """The full matrix fixture's sloped groups stay on the compiled route."""
    from davinci._command_bodies.layer import LayerBodies
    from davinci.cpproute import route_counts

    data = operands(tmp_path, kind)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("reference group merge reached")

    monkeypatch.setattr(LayerBodies, "merge_interaction_groups", forbidden)
    before = route_counts()["cpp"].get("merge_interaction_groups", 0)
    got = data.a.merge_interaction_groups()
    assert len(got["sizes"]) > 0
    assert route_counts()["cpp"]["merge_interaction_groups"] == before + 1


@pytest.mark.parametrize("kind", ["flat", "hier"])
def test_public_group_merge_cold_process_does_not_import_torch(tmp_path, kind):
    """Dependency absence is measured in a fresh process for both layouts."""
    script = f'''import sys
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_native_strict import operands, settings
settings.device = 'cpu'
settings.threads = 1
layer = operands(Path({str(tmp_path)!r}), {kind!r}).a
assert 'torch' not in sys.modules
assert len(layer.merge_interaction_groups()['sizes']) > 0
assert 'torch' not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                            text=True, timeout=60, cwd=tmp_path)
    assert result.returncode == 0, result.stderr


def test_strict_package_import_has_no_legacy_execution(tmp_path):
    """Strict mode starts at process import, before a deck reads its layout."""
    script = ("import sys, davinci; from davinci import _native_guard as guard; "
              "assert 'torch' not in sys.modules; assert guard.records() == {}")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                            text=True, timeout=30, cwd=tmp_path,
                            env=dict(os.environ, DAVINCI_NATIVE_STRICT="1"))
    assert result.returncode == 0, result.stderr


def test_fractional_counted_group_is_one_coverage_sweep():
    """A counted group with fractional crossings is answered by one sweep of the sources as drawn.

    The sources are not merged one by one first, so no crossing is snapped
    before the sweep; the answer is klayout's counted merge within the
    correctness gate's 1-dbu opening (each crossing lands on the grid once).
    """
    x = np.array([0, 0, 100, 100, 20, 30, 120, 0, 120, 30], dtype=np.int64)
    y = np.array([0, 100, 100, 0, -20, 130, 20, 30, 60, 120], dtype=np.int64)
    result = core.port_p5_merge_groups(x, y, [4, 3, 3], [0, 1, 2], [0, 0, 0], [0], [0], overlap=2, threads=1)
    assert result is not None
    got, at = db.Region(), 0
    for n in np.asarray(result["sizes"]).tolist():  # loop-ok: answer rows
        got.insert(db.Polygon([db.Point(int(result["x"][k]), int(result["y"][k])) for k in range(at, at + n)]))
        at += n
    sources, at = db.Region(), 0
    for n in (4, 3, 3):  # loop-ok: three sources
        sources.insert(db.Polygon([db.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
        at += n
    want = sources.merged(False, 2)
    assert not got.is_empty()
    assert (got ^ want).sized(-1).is_empty()
