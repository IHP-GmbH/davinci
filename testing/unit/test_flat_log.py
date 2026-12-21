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
"""Small layouts prove flatten attribution, costs, cache silence and summaries."""

import os
import re
import subprocess
import sys

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cpphier, _cpphier_cover, _kernel, _flatlog, cpproute
from davinci.settings import settings
from _deliberate import forking

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _route(monkeypatch):
    """Keep every layout and command small and deterministic."""
    before = settings.device, settings.threads
    settings.device, settings.threads = "cpu", 1
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "_ROUTE_MODE", "constants")
    was = _cpphier.set_enabled(True)
    yield
    _cpphier.set_enabled(was)
    settings.device, settings.threads = before


def _layout(tmp_path, copies=1, step=1000, crossing=False):
    """Create a tiny memory layout and open its engine read from GDS."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    leaf = top if copies == 1 else layout.create_cell("CONTACT")
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 200, 200))
    if copies == 1:
        top.shapes(layout.layer(1, 0)).insert(kdb.Box(1000, 0, 1200, 200))
    else:
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(),
                                     kdb.Vector(step, 0), kdb.Vector(0, 1000), copies, 1))
    if crossing:
        top.shapes(layout.layer(1, 0)).insert(kdb.Box(100, 0, 300, 200))
    path = str(tmp_path / "small.gds")
    layout.write(path)
    engine = davinci.Layout(path)
    return engine, engine.read_layer(1, 0)


def _lines(capfd, tag="FLAT"):
    """Read the engine's native stderr logging channel."""
    return [line for line in capfd.readouterr().err.splitlines() if f"[{tag}]" in line]


def test_plain_read_logs_once_and_cache_hit_is_silent(tmp_path, capfd):
    """The first routed build reports actual merged rows, the second is free."""
    _layout_owner, layer = _layout(tmp_path)
    _lines(capfd)
    layer.sized(0.01)
    lines = _lines(capfd)
    assert len(lines) == 1
    assert "layer=1/0 cmd=sized " in lines[0]
    assert "flat_rows=2 flat_points=8 bytes=256" in lines[0]
    assert "stored_rows=2 cells=1" in lines[0]
    assert re.search(r"seconds=[0-9.]+ rss_mib=-?[0-9.]+->-?[0-9.]+ pid=\d+", lines[0])
    layer.sized(0.02)
    assert _lines(capfd) == []


def test_hierarchical_answer_is_silent_then_refusal_names_command(tmp_path, capfd):
    """Repeated contacts stay stored until off-grid placements refuse hierarchy."""
    _layout_owner, layer = _layout(tmp_path, copies=20)
    layer.squares()
    assert _lines(capfd) == []
    layer.ongrid(0.003)
    lines = _lines(capfd)
    assert len(lines) == 1
    assert "cmd=ongrid why=ongrid: a placement off the grid" in lines[0]
    assert "stored_rows=1 cells=2 flat_rows=20" in lines[0]


def test_abutting_admission_reason_survives_cached_audit(tmp_path, capfd):
    """Two placed squares sharing an edge cannot answer as separate polygons."""
    _layout_owner, layer = _layout(tmp_path, copies=2, step=200)
    assert _cpphier.hier_view(layer) is None
    _lines(capfd)
    layer.ongrid(0.01)
    lines = _lines(capfd)
    assert len(lines) == 1
    assert "cmd=ongrid why=abutting: over MAX_FLAT_SHARE" in lines[0]
    assert "flat_rows=1" in lines[0]


def test_resolve_line_counts_the_copies_and_is_silent_without_them(tmp_path, capfd):
    """A resolve that copied rows logs the build line with its halo map's facts; one copy a row logs nothing."""
    _layout_owner, layer = _layout(tmp_path, copies=2, step=1000)
    _lines(capfd)
    why = "resolve at halo 0: rows copied into their groups' frames"
    xy, sizes = np.zeros(12, dtype=np.int64), np.full(3, 4, dtype=np.int64)
    pairs = (np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64), np.zeros((1, 3), dtype=np.int64))
    events = _flatlog.totals()[0]
    ticket = _flatlog.start(layer, why, force_reason=True)
    _flatlog.finish_resolve(ticket, (xy, xy, sizes, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64)),
                            pairs, 8, 0)
    lines = _lines(capfd)
    assert len(lines) == 1, lines
    assert _flatlog.totals()[0] == events          # a line, not a build event: the deep answer built no region
    assert f"layer=1/0 cmd=unknown why={why} stored_rows=1 cells=2 flat_rows=3 flat_points=12 bytes=" in lines[0]
    assert re.search(r"seconds=[0-9.]+ rss_mib=-?[0-9.]+->-?[0-9.]+ resolve_halo=0 resolve_pairs=2 "
                     r"resolve_lattice=1 pid=\d+$", lines[0]), lines[0]
    # a native lattice column is flat (three words a row): the same count
    _flatlog.finish_resolve(_flatlog.start(layer, why, force_reason=True),
                            (xy, xy, sizes, np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64)),
                            (pairs[0], pairs[1], np.zeros(6, dtype=np.int64)), 4, 3)
    assert "resolve_halo=3 resolve_pairs=2 resolve_lattice=2 " in _lines(capfd)[0]
    # one copy a stored row: nothing left its cell, nothing is logged
    one = (xy[:4], xy[:4], sizes[:1], np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))
    _flatlog.finish_resolve(_flatlog.start(layer, why, force_reason=True), one,
                            (np.zeros(0, dtype=np.int64),) * 2 + (np.zeros((0, 3), dtype=np.int64),), 8, 0)
    assert _lines(capfd) == []


def test_the_deep_resolve_logs_its_copies(tmp_path, capfd):
    """Twenty abutting placed squares resolve into one frame: the line says 1 stored row in, 20 copies out."""
    from davinci import _cppresolve

    _layout_owner, layer = _layout(tmp_path, copies=20, step=200)
    _lines(capfd)
    got = _cppresolve.resolved(layer, 0)
    assert got is not None and len(got[2]) == 20
    lines = _lines(capfd)
    assert len(lines) == 1, lines
    assert "layer=1/0 cmd=unknown why=resolve at halo 0: rows copied into their groups' frames " in lines[0]
    assert "stored_rows=1 cells=2 flat_rows=20 flat_points=80 " in lines[0]
    assert re.search(r"resolve_halo=0 resolve_pairs=\d+ resolve_lattice=\d+ pid=\d+$", lines[0]), lines[0]
    assert int(re.search(r"resolve_pairs=(\d+)", lines[0]).group(1)) \
        + int(re.search(r"resolve_lattice=(\d+)", lines[0]).group(1)) >= 1


def test_switch_silences_build_measurements(tmp_path, capfd, monkeypatch):
    """Disabled logging neither emits nor measures an actual build."""
    _layout_owner, layer = _layout(tmp_path)
    monkeypatch.setattr(_flatlog, "_ENABLED", False)
    monkeypatch.setattr(_flatlog, "_rss_mib", lambda: pytest.fail("disabled measurement"))
    layer.sized(0.01)
    assert _lines(capfd) == []


def test_command_profile_lines_name_each_outermost_command(tmp_path, capfd, monkeypatch):
    """With the profile switch on, each outermost command logs one [CMD] line: name, seconds, lane counters.

    The gpu switch is off (a CPU-path test), so every lane counter the line reports stays 0;
    a command's own nested commands add no line of their own.
    """
    _layout_owner, layer = _layout(tmp_path)
    monkeypatch.setattr(_flatlog, "_PROFILE", True)
    monkeypatch.setattr(settings, "gpu", "off")
    layer.sized(0.01).space(0.05)
    lines = _lines(capfd, "CMD")
    assert [re.search(r"cmd=(\S+)", line).group(1) for line in lines] == ["sized", "space"], lines
    for line in lines:  # loop-ok: the two lines
        assert re.search(r"seconds=\d+\.\d{6} lane_calls=0 lane_markers=0 net_joins=0 relation_calls=0 "
                         r"merge_clusters=0 lane_declined=0 lane_startup=0\.000000 "
                         rf"rss_mib=-?\d+\.\d{{3}}->-?\d+\.\d{{3}} hwm_mib=-?\d+\.\d{{3}} pid={os.getpid()}$", line), line
    # the memory fields read the process: resident before and after, and a high-water mark at least the after
    found = re.search(r"rss_mib=(-?[0-9.]+)->(-?[0-9.]+) hwm_mib=(-?[0-9.]+)", lines[0])
    assert float(found.group(3)) >= float(found.group(2)) > 0


def test_command_profile_is_off_by_default(tmp_path, capfd):
    """Without the switch no command is timed and no [CMD] line is written."""
    _layout_owner, layer = _layout(tmp_path)
    assert not _flatlog._PROFILE
    layer.space(0.05)
    assert _lines(capfd, "CMD") == []


def test_command_profile_switch_is_read_at_import(tmp_path):
    """A new process with DAVINCI_COMMAND_PROFILE=1 profiles its commands from the first one."""
    code = ("import os, sys; from davinci import _flatlog; assert _flatlog._PROFILE; "
            "import davinci; from davinci.settings import settings; settings.gpu = 'off'; "
            "davinci.Layout(sys.argv[1]).read_layer(1, 0).space(0.05)")
    layout = kdb.Layout()
    layout.dbu = 0.001
    layout.create_cell("TOP").shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 200, 200))
    path = str(tmp_path / "one.gds")
    layout.write(path)
    result = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True,
                            env=dict(os.environ, DAVINCI_COMMAND_PROFILE="1", DAVINCI_DEVICE="cpu",
                                     OMP_NUM_THREADS="1"))
    assert result.returncode == 0, result.stderr
    assert re.search(r"\[CMD\] cmd=space seconds=\d+\.\d{6} lane_calls=0 ", result.stderr), result.stderr


def test_switch_is_read_at_import():
    """A new process respects the environment before any package import."""
    code = ("import os; from davinci import _flatlog; "
            "assert not _flatlog._ENABLED; os.environ['DAVINCI_FLAT_LOG']='1'; "
            "assert _flatlog.start(None) is None")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=dict(os.environ, DAVINCI_FLAT_LOG="0", OMP_NUM_THREADS="1"))
    assert result.returncode == 0, result.stderr
    assert "[FLAT]" not in result.stderr


def test_summary_logs_counts_and_flat_costs(tmp_path, capfd):
    """On-demand summaries use the native logger, including hierarchy counters."""
    _layout_owner, layer = _layout(tmp_path, copies=20)
    before = _flatlog.totals()
    layer.squares()
    layer.ongrid(0.003)
    after = _flatlog.totals()
    assert after[0] == before[0] + 1
    assert after[1] == before[1] + 20 * 128
    assert after[2] >= before[2]
    _lines(capfd)
    cpproute.log_summary()
    lines = _lines(capfd, "ROUTE")
    assert any("cpp:" in line and "ongrid" in line for line in lines)
    assert any("fallback:" in line for line in lines)
    assert any("hier:" in line and "squares" in line for line in lines)
    assert any("refused:" in line and "ongrid: a placement off the grid" in line for line in lines)
    assert any(f"flat: {after[0]} events bytes={after[1]} seconds=" in line for line in lines)


def test_crossing_part_is_logged_only_on_first_read(tmp_path, capfd, monkeypatch):
    """A deferred flat part reports its subset and the crossing reason."""
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    _layout_owner, layer = _layout(tmp_path, copies=20, crossing=True)
    view = _cpphier.hier_view(layer)
    assert view is not None
    _lines(capfd)
    view.squares()
    lines = _lines(capfd)
    assert len(lines) == 1
    assert "cmd=squares why=crossing rows" in lines[0]
    assert "stored_rows=2" in lines[0]
    view.squares()
    assert _lines(capfd) == []


def test_subset_projection_and_cover_build_are_logged(tmp_path, capfd):
    """Both lazy view forms log their build once, never their handle cache."""
    _layout_owner, layer = _layout(tmp_path, copies=20)
    view = _cpphier.hier_view(layer)
    subset = view._hier_subset(np.array([0], dtype=np.int64), None)
    _lines(capfd)
    with _flatlog.command("with_area", subset):
        subset._cpp_region()
        subset._cpp_region()
    lines = _lines(capfd)
    assert len(lines) == 1 and "cmd=with_area" in lines[0]
    _layout_owner2, abutting = _layout(tmp_path, copies=2, step=200)
    table = _cpphier_cover._read_table(abutting._source)
    cover = _cpphier_cover.HierCoverLayer.over(abutting, abutting._layout, table, None)
    _lines(capfd)
    with _flatlog.command("ongrid", cover):
        cover._cpp_region()
        cover._cpp_region()
    lines = _lines(capfd)
    assert len(lines) == 1 and "cmd=ongrid why=abutting" in lines[0]


def test_command_context_restores_on_error_and_isolates_operands():
    """An unrelated refusal and an earlier command cannot explain a build."""
    class Operand:
        pass
    first, second = Operand(), Operand()
    with pytest.raises(RuntimeError), _flatlog.command("first", first):
        _flatlog.note(first, "first refusal")
        _flatlog.note(second, "second refusal")
        assert _flatlog.reason_for(first) == "first refusal"
        assert _flatlog.start(first, "derived / flat result")[2] == "first refusal"
        assert _flatlog.start(first, "crossing rows", force_reason=True)[2] == "crossing rows"
        assert _flatlog.reason_for(second) == "second refusal"
        raise RuntimeError("fixture")
    assert _flatlog._CURRENT.get() is None
    with _flatlog.command("second", first):
        assert _flatlog.reason_for(first) == "unknown"


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_span_build_counts_include_holes_without_export(dtype):
    """The existing native pass supplies O(1) diagnostic counts at either width."""
    x = np.array([0, 0, 100, 100, 20, 80, 80, 20], dtype=dtype)
    y = np.array([0, 100, 100, 0, 20, 20, 80, 80], dtype=dtype)
    region = _kernel.Region.from_spans(1 << 16, x, y, np.array([4, 4], dtype=np.int64), clockwise=True)
    assert region.build_counts() == (1, 8)
    assert region.count() == 1 and region.vertex_count() == 8


def test_forked_worker_summary_excludes_parent_events(tmp_path, capfd):
    """Workers report their own counters even when reads were made by a parent."""
    _layout_owner, layer = _layout(tmp_path)
    layer.sized(0.01)
    _lines(capfd)
    with forking():
        pid = os.fork()
    if pid == 0:
        try:
            assert _flatlog.totals() == (0, 0, 0.0)
            assert cpproute.route_counts() == {"cpp": {}, "fallback": {}}
            assert _cpphier.route_counts()["hier"] == {}
            assert _cpphier.route_counts()["refused"] == {}
            cpproute.log_summary()
        except BaseException:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    lines = _lines(capfd, "ROUTE")
    assert any(f"flat: 0 events bytes=0 seconds=0.000000 pid={pid}" in line for line in lines)


def test_reached_partner_logs_the_partner_layer(tmp_path, capfd):
    """A reach merge belongs to the partner, even though its output takes the receiver's key."""
    _layout_owner, partner = _layout(tmp_path)
    receiver = _layout_owner.read_layer(2, 0)
    x = np.array([0, 0, 200, 200], dtype=np.int64)
    y = np.array([0, 200, 200, 0], dtype=np.int64)
    sizes = np.array([4], dtype=np.int64)
    rings = _cpphier_cover._PlacedRings(sizes, x, y, source=partner)
    mine = _kernel.Region.from_spans(2 << 16, x, y, sizes, clockwise=True)
    _lines(capfd)
    with _flatlog.command("__sub__", receiver):
        assert rings.near(receiver, mine) is not None
    lines = _lines(capfd)
    assert len(lines) == 1
    assert "layer=1/0 cmd=__sub__ why=rows reached by partner stored_rows=2" in lines[0]
