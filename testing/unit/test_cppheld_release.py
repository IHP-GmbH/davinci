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
"""A read's merged region: released past the budget, built again by its next command.

A deck keeps its reads for the run, and each read kept the merged flat
region its first routed command built; :data:`davinci._cppheld.READ_REGION_BUDGET`
bounds how many stay. Held here: the least recently used region goes first and
the newest always stays; a rebuilt region is the same region; a region
something else holds, or whose rows a view or a reference names, is never
released; the switch keeps them all; and a run of commands answers alike
with every region released at each step and with none released. A forgotten read's region
goes at its ``forget()``, or with the last answer or reference that held it,
and comes back alike when the read is used again. The budget is a share of the
process's memory box unless a number is given, and a region the parent process
built before a fork is never released by the forked worker.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import os
import threading

import numpy as np
import pytest

import davinci
from davinci import _cppheld, _cpphier
from davinci.settings import settings
from _deliberate import forking

pytestmark = pytest.mark.host

LAYERS = ((1, 0), (2, 0), (3, 0))


@pytest.fixture(autouse=True)
def _cpp_route():
    """The C++ route on a CPU run, the release on.

    Yields
    ------
    None
        Nothing; the session's route, device and switch afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    was = _cppheld.set_region_release_enabled(True)
    yield
    _cppheld.set_region_release_enabled(was)
    settings.device = before


def _planted(path):
    """Three layers of overlapping boxes, each with a sloped triangle off the 5 nm grid."""
    import klayout.db as kdb

    rng = np.random.default_rng(7)
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for k, spec in enumerate(LAYERS):  # loop-ok: fixture
        shapes = top.shapes(layout.layer(*spec))
        for x, y, w, h in rng.integers(0, 400, size=(60, 4)).tolist():  # loop-ok: fixture
            shapes.insert(kdb.Box(x * 10, y * 10, x * 10 + 100 + w * 5, y * 10 + 100 + h * 5))
        shapes.insert(kdb.Polygon([kdb.Point(9000 + k * 7, 0), kdb.Point(9600, 0),
                                   kdb.Point(9000, 433 + k)]))
    layout.write(path)


def _held(layer):
    """The read's region slot, as it stands."""
    return object.__getattribute__(layer, "_handle")


def _rings(layer):
    """A polygon layer's merged polygons as plain lists."""
    x, y, sizes = davinci.cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    return x.tolist(), y.tolist(), sizes.tolist()


def _pairs(layer):
    """An edge-pair layer's pairs, sorted."""
    first, second = _cpphier._pair_columns(layer)
    return sorted(map(tuple, np.concatenate((first, second), axis=1).tolist()))


def test_the_least_recently_used_region_goes_first(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(*LAYERS[0]), layout.read_layer(*LAYERS[1])
    want = _rings(a)
    assert _held(a) is not None
    _rings(b)
    # nothing beyond the newest fits a budget of 0
    assert _held(a) is None and _held(b) is not None
    assert _rings(a) == want  # its next command builds it again, alike
    assert _held(a) is not None and _held(b) is None


def test_a_budget_keeps_what_fits(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    layout = davinci.Layout(path)
    a, b, c = (layout.read_layer(*spec) for spec in LAYERS)  # loop-ok: three reads
    _rings(a)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", _cppheld.region_bytes(_held(a)))
    _rings(b)
    assert _held(a) is not None and _held(b) is not None
    _rings(a)  # a read marks it used last: b is now the oldest
    _rings(c)
    assert _held(a) is not None and _held(b) is None and _held(c) is not None


def test_a_region_held_elsewhere_stays(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(*LAYERS[0]), layout.read_layer(*LAYERS[1])
    region = davinci.cpproute.CppLayer.adopt(a)._cpp_region()
    _rings(b)
    assert _held(a) is region, "dropping the read's reference would free nothing"


def test_a_read_whose_rows_are_named_stays(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(*LAYERS[0]), layout.read_layer(*LAYERS[1])
    view = a.merged()
    region = _held(a)
    assert region is not None
    _rings(b)
    assert _held(a) is region, "a view names the region's rows"
    assert view._valid


def test_a_live_selection_keeps_the_region_and_a_dead_one_does_not(tmp_path, monkeypatch):
    # the deck's get_circle selects from every read, and drops the answer
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    layout = davinci.Layout(path)
    a, b, c = (layout.read_layer(*spec) for spec in LAYERS)  # loop-ok: three reads
    picked = a.with_area(0.05, None)
    want = _rings(picked)
    _rings(b)
    assert _held(a) is not None, "a live reference names the region's rows"
    assert _rings(picked) == want
    del picked
    _rings(c)
    assert _held(a) is None and _held(b) is None
    assert object.__getattribute__(a, "_mview") is None
    assert _rings(a.with_area(0.05, None)) == want


def test_a_dead_selection_never_resolved_does_not_keep_the_region(tmp_path, monkeypatch):
    # get_circle's chain: its selections only count and filter rows, so the
    # owner's reserved id is never built and its builder still holds the
    # region when the chain's answers die
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(*LAYERS[0]), layout.read_layer(*LAYERS[1])
    want = _rings(a)
    maybe = a.area_ratio(0.5, 2.0).without_holes().bbox_aspect_ratio(1, 100)
    assert len(np.asarray(maybe.sizes)) > 0
    owner = object.__getattribute__(a, "_mview")
    lay_id = object.__getattribute__(owner, "_lay_id")
    assert layout.store.is_reserved(lay_id), "the chain never resolves the reference"
    del maybe, owner
    _rings(b)
    assert _held(a) is None, "the builder goes with the owner's last claim"
    assert not layout.store.is_reserved(lay_id)
    assert _rings(a) == want


def test_the_switch_keeps_every_region(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    _cppheld.set_region_release_enabled(False)
    layout = davinci.Layout(path)
    reads = [layout.read_layer(*spec) for spec in LAYERS]  # loop-ok: three reads
    for read in reads:  # loop-ok: three reads
        _rings(read)
    assert all(_held(read) is not None for read in reads)  # loop-ok: three reads


def test_a_forgotten_read_goes_at_once_and_comes_back_alike(tmp_path):
    # the default budget would keep it: the forget releases it
    path = str(tmp_path / "three.gds")
    _planted(path)
    layout = davinci.Layout(path)
    a = layout.read_layer(*LAYERS[0])
    want, spaces = _rings(a), _pairs(a.space(0.12))
    assert _held(a) is not None
    assert a.forget() is None
    assert _held(a) is None
    assert a._valid, "a forgotten read stays usable"
    assert _rings(a) == want and _pairs(a.space(0.12)) == spaces
    assert _held(a) is not None, "used again: a live read"
    other = layout.read_layer(*LAYERS[1])
    _rings(other)
    assert _held(a) is not None, "a read used after its forget is kept to the budget"


def test_a_forgotten_read_an_answer_holds_goes_with_the_answer(tmp_path):
    # `a | empty` hands a's region back as the answer's handle
    path = str(tmp_path / "three.gds")
    _planted(path)
    layout = davinci.Layout(path)
    a, empty = layout.read_layer(*LAYERS[0]), layout.read_layer(9, 0)
    want = _rings(a)
    union = a | empty
    region = _held(a)
    assert object.__getattribute__(union, "_handle") is region
    a.forget()
    assert _held(a) is region, "dropping the read's reference would free nothing"
    del region
    union.forget()
    assert _held(a) is None
    assert _rings(a) == want


def test_a_forgotten_read_a_selection_names_goes_before_the_next_merge(tmp_path):
    path = str(tmp_path / "three.gds")
    _planted(path)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(*LAYERS[0]), layout.read_layer(*LAYERS[1])
    picked = a.with_area(0.05, None)
    want = _rings(picked)
    a.forget()
    assert _held(a) is not None, "a live reference names the region's rows"
    assert _rings(picked) == want
    del picked
    _rings(b)
    assert _held(a) is None
    assert _rings(a.with_area(0.05, None)) == want


def test_the_forgotten_switch_leaves_it_to_the_budget(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "_RELEASE_FORGOTTEN", [False])
    layout = davinci.Layout(path)
    a = layout.read_layer(*LAYERS[0])
    _rings(a)
    a.forget()
    assert _held(a) is not None


def _commands(layout):
    """A deck's mix over the three reads, each answer as plain values."""
    a, b, c = (layout.read_layer(*spec) for spec in LAYERS)  # loop-ok: three reads
    circles = a.area_ratio(1.270, 1.276).without_holes().bbox_aspect_ratio(1, 1)
    return [
        _pairs(a.ongrid(0.005)),
        _rings(circles),
        _rings(a - b),
        _pairs(b.ongrid(0.005)),
        _rings(b & c),
        _pairs(a.space(0.12)),
        _rings(c.with_area(0.05, None)),
        _pairs(c.ongrid(0.005)),
        _rings(a.join(c)),
        _pairs(a.with_angle(0, 89)),
        _pairs(b.enclosed(a, 0.05)),
    ]


def test_commands_answer_alike_with_every_region_released(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    _cppheld.set_region_release_enabled(False)
    want = _commands(davinci.Layout(path))
    assert want[0], "the fixture plants off-grid vertices"
    _cppheld.set_region_release_enabled(True)
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    assert _commands(davinci.Layout(path)) == want


def test_the_budget_is_a_share_of_the_memory_box(monkeypatch):
    from davinci import _kernel
    from davinci.placement import _memory_box_bytes

    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", None)
    assert _cppheld.read_region_budget() == _memory_box_bytes() // _cppheld.READ_REGION_SHARE
    assert _cppheld.read_region_budget() > 0
    before = settings.max_memory_gb
    try:
        # the run's own ceiling tightens the box, and so the budget
        settings.max_memory_gb = 2.0
        assert _cppheld.read_region_budget() == min(_kernel._resource_memory_box(), 2 << 30) \
            // _cppheld.READ_REGION_SHARE
    finally:
        settings.max_memory_gb = before
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 12345)
    assert _cppheld.read_region_budget() == 12345, "a number given overrides the share"


def _fork_from_a_fresh_thread(child):
    """Fork from a thread that never ran a parallel region; the child runs ``child()`` and exits with its int."""
    box = {}

    def run():
        with forking():
            pid = os.fork()
        if pid == 0:
            code = 1
            try:
                code = int(child())
            finally:
                os._exit(code)
        box["pid"] = pid

    thread = threading.Thread(target=run, name="test-forker")
    thread.start()
    thread.join()
    return box["pid"]


def test_a_region_the_parent_built_stays_in_a_forked_worker(tmp_path, monkeypatch):
    path = str(tmp_path / "three.gds")
    _planted(path)
    layout = davinci.Layout(path)
    a, b, c = (layout.read_layer(*spec) for spec in LAYERS)  # loop-ok: three reads
    _rings(a)
    _rings(b)
    want = _rings(c)
    c.forget()  # c's region goes at once; c stays a usable read, built again by its next command
    assert _held(a) is not None and _held(b) is not None and _held(c) is None

    def worker():
        # the worker: no budget at all, one thread. The parent's regions are copy-on-write pages
        # that releasing would not free: they stay through the worker's build, forget and release
        # walk, while the worker's own region follows the rules as before.
        _cppheld.READ_REGION_BUDGET = 0
        settings.threads = 1
        if _rings(c) != want:
            return 2
        if _held(a) is None or _held(b) is None or _held(c) is None:
            return 3
        a.forget()
        _cppheld.release_forgotten()
        if _held(a) is None or _held(b) is None:
            return 4
        c.forget()
        if _held(c) is not None:
            return 5
        return 0

    pid = _fork_from_a_fresh_thread(worker)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    # the parent's own records are its own: released as before
    assert _held(a) is not None and _held(b) is not None
    monkeypatch.setattr(_cppheld, "READ_REGION_BUDGET", 0)
    assert _rings(c) == want
    assert _held(a) is None and _held(b) is None and _held(c) is not None
