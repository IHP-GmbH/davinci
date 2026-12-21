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
"""Kept parts, deferred parts and cutter records, against the base bodies.

The base bodies of ``_keep_region``, ``PendingPart`` and the projection helpers are written out
below as the oracle (an ordered dict for the kept parts and the cutters, ``__slots__`` for the part).
Each test plays one scenario on the oracle and on the shipped module and compares what can be seen,
including a setter, a finaliser or a collaborator that acts or raises in the middle of an eviction.
"""

from collections import OrderedDict
import random
import weakref

import numpy as np
import pytest

from davinci import _cpphier as hier
from davinci import _cpphier_parts as parts
from davinci import _kernel, cpproute, placement
from davinci import _port_p2_cmds as cuts
from davinci.settings import settings
from test_py2cpp_full_py038 import Payload, Read
from test_py2cpp_full_py039 import Audit, BaseParts, ModuleParts, _EVICTED, _parts_run, _parts_script
from test_py2cpp_full_py042 import read, rectangle


@pytest.mark.parametrize("seed", range(80, 160))
def test_kept_parts_scripts_match_the_base(monkeypatch, seed):
    script = _parts_script(seed, length=70)
    want = _parts_run(monkeypatch, "base", script)
    assert _parts_run(monkeypatch, "module", script) == want
    assert any(step[0] == "keep" for step in want)


def _promotion(monkeypatch, kind, action, budget):
    """Keep a, b, c under a budget that holds all; lower it; keep d; a's release does ``action``."""
    api = BaseParts() if kind == "base" else ModuleParts()
    if kind == "module":
        monkeypatch.setattr(parts, "_PARTS", _kernel._KeptParts())
    limit = [1 << 30]
    monkeypatch.setattr(parts, "_part_budget", lambda: limit[0])
    pool = {name: Audit(name) for name in "abcd"}
    ids = {id(audit): name for name, audit in pool.items()}
    log = []

    def evicted(name):
        log.append(("evicted", name))
        if name == "a":
            if action == "touch":
                api.kept_region(pool["b"])
            elif action == "keep":
                api.keep_region(pool["b"], Payload("b2", 1, 0))
            elif action == "raise":
                raise ValueError("setter failed")
            elif action == "kill":
                pool.pop("c")

    _EVICTED[0] = evicted
    for name in "abc":
        api.keep_region(pool[name], Payload(name, 1, 0))  # 16 bytes each
    limit[0] = budget
    error = None
    try:
        api.keep_region(pool["d"], Payload("d", 1, 0))
    except ValueError as exc:
        error = str(exc)
    _EVICTED[0] = None
    return (tuple(ids[k] for k in api.keys()), tuple(api.sizes()), tuple(log), error,
            tuple(pool[n].part_region is not None for n in "abcd" if n in pool))


@pytest.mark.parametrize("action", ["none", "touch", "keep", "raise", "kill"])
@pytest.mark.parametrize("budget", [0, 15, 16, 32, 47, 48, 63])
def test_release_time_promotion_and_the_oversized_survivor(monkeypatch, action, budget):
    want = _promotion(monkeypatch, "base", action, budget)
    assert _promotion(monkeypatch, "module", action, budget) == want
    if action == "touch" and budget == 32:
        # a goes first; its setter promotes b, so c is the next victim and b survives beside d
        assert want[0] == ("d", "b") and want[2] == (("evicted", "a"), ("evicted", "c"))
    if action == "none" and budget == 0:
        assert want[0] == ("d",)  # the newest alone stays, over the budget by itself


class BasePending:
    """The deferred part of the base revision, its collaborators looked up in the module."""

    __slots__ = ("_like", "_base", "_rows", "_built", "_audit")

    def __init__(self, like, base, rows, audit=None):
        self._like, self._base, self._rows, self._built = like, base, rows, None
        self._audit = audit

    def build(self):
        if self._built is None:
            from davinci._cpphier import _note_projection
            from davinci.cpproute import CppLayer

            region = parts._kept_region(self._audit)
            if region is None:
                region = parts._projected_region(self._like, self._base, self._rows, why="crossing rows")
                parts._COUNTS["merged"] += 1
                parts._keep_region(self._audit, region)
            else:
                parts._COUNTS["reused"] += 1
            self._built = _note_projection(CppLayer.born("polygon", self._like, region),
                                           self._base, self._rows)
            self._like = self._base = self._rows = self._audit = None
        return self._built


class Born:
    """A route layer's ``born``: what the part wraps."""

    @classmethod
    def born(cls, kind, like, handle):
        return ("born", kind, like, handle)


@pytest.mark.parametrize("case", ["merged", "reused", "projection_fails", "note_fails", "no_audit"])
def test_pending_part_builds_once_and_retries_after_a_refusal(monkeypatch, case):
    def run(factory):
        log = []
        monkeypatch.setattr(parts, "_COUNTS", {"merged": 0, "reused": 0})
        monkeypatch.setattr(cpproute, "CppLayer", Born)
        failures = {"projection_fails": ["projection"], "note_fails": ["note"]}.get(case, [])
        audit = None if case == "no_audit" else object()
        kept = "kept-region" if case == "reused" else None

        def note(part, base, rows):
            log.append(("note", part[3]))
            if failures and failures[0] == "note":
                failures.clear()
                raise ValueError("note refused")
            return ("noted", part)

        def projected(like, base, rows, why=None, log=True):
            log_.append(("projected", why, log))
            if failures and failures[0] == "projection":
                failures.clear()
                raise ValueError("projection refused")
            return "merged-region"

        log_ = log
        monkeypatch.setattr(hier, "_note_projection", note)
        monkeypatch.setattr(parts, "_kept_region", lambda a: log.append(("kept", a is audit)) or kept)
        monkeypatch.setattr(parts, "_projected_region", projected)
        monkeypatch.setattr(parts, "_keep_region", lambda a, r: log.append(("keep", a is audit, r)))
        part = factory("like", "base", np.array([3, 1]), audit)
        answers = []
        for _ in range(3):
            try:
                answers.append(part.build())
            except ValueError as exc:
                answers.append(("error", str(exc)))
        state = (part._like, part._base, part._rows is None, part._audit)
        return answers, log, dict(parts._COUNTS), state

    want = run(BasePending)
    got = run(parts.PendingPart)
    assert got == want
    assert want[0][-1] == want[0][-2]  # once built, the same object
    if case == "reused":
        assert want[2] == {"merged": 0, "reused": 1}


def test_pending_part_is_the_class_the_hierarchy_holds_and_can_be_subclassed():
    assert hier.PendingPart is parts.PendingPart is _kernel.PendingPart

    class Pending(parts.PendingPart):
        def build(self):
            return "built by the subclass"

    part = Pending("like", "base", np.array([0]))
    assert isinstance(part, parts.PendingPart) and part.build() == "built by the subclass"
    assert part._built is None and part._audit is None


@pytest.mark.parametrize("name,module", [("_part_budget", parts), ("_cutter_budget", cuts)])
def test_budgets_read_the_memory_box_at_each_call(monkeypatch, name, module):
    share = "PART_SHARE" if module is parts else "CUTTER_SHARE"
    assert getattr(module, name)() == placement._memory_box_bytes() // getattr(module, share)
    monkeypatch.setattr(module, share, placement._memory_box_bytes())
    assert getattr(module, name)() == 1


class BaseProjection:
    """The projection helpers of the base revision."""

    @staticmethod
    def rings(base, rows):
        from davinci.layer import Layer

        if isinstance(base, Layer):
            x, y, sizes = _kernel.hier_project_stream(base, rows)
            return sizes, x, y
        from davinci.cpproute import _host
        from davinci.placement import _memory_box_bytes, layout_tree

        get = object.__getattribute__
        owner = _host(get(base, "_polygon_array").cell_trans_id)
        table = {"x": _host(get(base, "_x")), "y": _host(get(base, "_y")),
                 "starts": _host(get(base, "_offsets"))[:-1], "sizes": _host(get(base, "_sizes")),
                 "cell": owner, "owner": owner}
        got = _kernel.p7_gather(table, rows)
        threads = int(settings.threads) if settings.threads is not None else 0
        return layout_tree(base._layout).project(got["x"], got["y"], got["starts"], got["sizes"],
                                                 got["owner"], threads=threads, budget=_memory_box_bytes())

    @classmethod
    def region(cls, like, base, rows, why=None, log=True):
        from davinci import _flatlog
        from davinci.cpproute import _key, _sync_threads

        _sync_threads()
        if rows.size == 0:
            return _kernel.Region.empty(_key(like))
        ticket = _flatlog.start(like, why, stored_rows=int(rows.size), force_reason=why is not None) if log else None
        flat_sizes, x, y = cls.rings(base, rows)
        region = _kernel.Region.from_spans(_key(like), x, y, flat_sizes, clockwise=True)
        _flatlog.finish(ticket, region)
        return region

    @classmethod
    def view_region(cls, view):
        from davinci import _flatlog
        from davinci.cpproute import region_of

        if view._hrows is None and view._hwhole is not None:
            return region_of(view._hwhole)
        rows = view._hier_rows()
        ticket = _flatlog.start(view, stored_rows=int(rows.size))
        region = cls.region(view, view._hbase, rows, log=False)
        if view._hpart is not None:
            part = region_of(view._hpart)
            if not part.is_empty():
                region = part if region.is_empty() else region.join_apart(part)
        _flatlog.finish(ticket, region)
        return region


@pytest.fixture
def hier_on(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")


def _region_facts(region):
    return int(region.count()), int(region.vertex_count()), region.area()


@pytest.mark.parametrize("positions", [[], [0], [1, 0, 1]])
def test_projection_helpers_match_the_base_bodies(tmp_path, hier_on, positions):
    _, like = read(tmp_path / "p.gds", [rectangle(), rectangle(20, 0, 30, 5)])
    view = hier.hier_view(like)
    rows = np.array(positions, np.int64)
    base = view._hbase
    got = parts._projected_rings(base, rows)
    want = BaseProjection.rings(base, rows)
    for have, expected in zip(got, want):
        np.testing.assert_array_equal(np.asarray(have), np.asarray(expected), strict=True)
    for why, log in ((None, True), ("crossing rows", True), (None, False)):
        assert _region_facts(parts._projected_region(view, base, rows, why=why, log=log)) == _region_facts(
            BaseProjection.region(view, base, rows, why=why, log=log))


def test_view_region_reads_the_whole_read_or_projects_the_subset(tmp_path, hier_on):
    _, like = read(tmp_path / "v.gds", [rectangle(), rectangle(20, 0, 30, 5)])
    view = hier.hier_view(like)
    assert _region_facts(parts._view_region(view)) == _region_facts(BaseProjection.view_region(view))
    subset = view._hier_subset(np.array([0], np.int64), None)
    assert _region_facts(parts._view_region(subset)) == _region_facts(BaseProjection.view_region(subset))


@pytest.mark.parametrize("seed", range(60))
def test_cutter_book_matches_an_ordered_dict(seed):
    rng = random.Random(seed)
    book, want = _kernel._CutterBook(), OrderedDict()
    owners = [Read(i) for i in range(6)]
    for _ in range(80):
        key = rng.randrange(8)
        op = rng.choice(["set", "set", "get", "contains", "touch", "del", "item", "mutate", "view"])
        outcomes = []
        for registry in (want, book):
            try:
                if op == "set":
                    registry[key] = [weakref.ref(owners[key % 6]), None, key]
                    answer = None
                elif op == "get":
                    answer = registry.get(key, (None,))[0] is not None
                elif op == "contains":
                    answer = key in registry
                elif op == "touch":
                    registry.move_to_end(key)
                    answer = None
                elif op == "del":
                    del registry[key]
                    answer = None
                elif op == "item":
                    answer = registry[key][2]
                elif op == "mutate":
                    registry[key][1:] = ["cutters", 5]
                    answer = None
                else:
                    answer = (list(registry), [e[1:] for e in registry.values()], len(registry),
                              [k for k, _ in registry.items()])
            except KeyError as exc:
                answer = ("KeyError", exc.args)
            outcomes.append(answer)
        assert outcomes[0] == outcomes[1], (op, key)
    assert list(book) == list(want) and len(book) == len(want)
