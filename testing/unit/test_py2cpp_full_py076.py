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
"""A deferred join's settling against the reference body (67173255).

``_DeferredHierJoin._settle_join`` relates the kept rows to every waiting layer at once and splits
them into the rows kept stored and the rows gone flat. The reference chose each side in its own
native pass; both now come from one pass (``hier_split_join``, the split the immediate join takes).
The deferred join's other bodies (the row and part slots, ``join``, ``separation`` and its near
form, ``_no_rows``, ``_hier_present_unrelated``) route on Python-held operands around one compiled
call each. Each settled answer -- kept rows, flat part, counters -- and the public commands that
settle it are compared with the reference body, copied verbatim, on chains of one to three layers,
plain and sloped, including a layer the relation refuses.
"""
import numpy as np
import pytest

from davinci import _cpphier, _cpphier_join, _kernel
from davinci.cpproute import CppLayer
from test_py2cpp_full_py075 import operands, outcome
from test_port_p7_near_join import _route  # noqa: F401 -- its autouse route fixture applies here

pytestmark = pytest.mark.host

_HROWS_SLOT = _cpphier.HierCppLayer.__dict__["_hrows"]
_HPART_SLOT = _cpphier.HierCppLayer.__dict__["_hpart"]


def base_settle_join(self):
    """``_DeferredHierJoin._settle_join`` at 67173255, verbatim."""
    others = self._waiting()
    if not others:
        return
    object.__setattr__(self, "_hwait", ())
    if self._hbase is None:
        return
    rows = _HROWS_SLOT.__get__(self, _cpphier.HierCppLayer)
    try:
        stored, flat = self._hier_join_classes(others, rows)
    except (NotImplementedError, ValueError):
        _cpphier._REFUSED["join: other not related"] += 1
        kept_rows, flat_rows = rows[:0], rows
    else:
        kept_rows = _kernel.p7_choose(rows, stored)
        flat_rows = _kernel.p7_choose(rows, flat)
    part = _cpphier_join.join_part(self, others, flat_rows, _HPART_SLOT.__get__(self, _cpphier.HierCppLayer))
    _HROWS_SLOT.__set__(self, kept_rows)
    _HPART_SLOT.__set__(self, part)
    _cpphier._ANSWERED["join rows flat"] += int(flat_rows.size)
    _cpphier._ANSWERED["join absorbed"] += 1


def listed(value):
    if value is None:
        return None
    return np.asarray(value.export() if hasattr(value, "export") else value).tolist()


def settled(joined):
    """Settle the join; its kept rows, its part's rows and the counters it moved."""
    keys = ("join rows flat", "join absorbed")
    before = [_cpphier._ANSWERED[k] for k in keys] + [_cpphier._REFUSED["join: other not related"]]
    joined._settle_join()
    after = [_cpphier._ANSWERED[k] for k in keys] + [_cpphier._REFUSED["join: other not related"]]
    part = _HPART_SLOT.__get__(joined, _cpphier.HierCppLayer)
    rings = None if part is None else tuple(listed(c) for c in CppLayer.adopt(part)._cpp_region().rings())  # loop-ok
    return (listed(_HROWS_SLOT.__get__(joined, _cpphier.HierCppLayer)), rings,
            [a - b for a, b in zip(after, before)], joined._waiting())  # loop-ok: three counters


@pytest.mark.parametrize("sloped", [True, False])
@pytest.mark.parametrize("extra", [1, 2, 3])
@pytest.mark.parametrize("refused", [False, True])
def test_settling_matches_the_reference(tmp_path, monkeypatch, sloped, extra, refused):
    def run(body):
        with monkeypatch.context() as patch:
            patch.setattr(_cpphier_join._DeferredHierJoin, "_settle_join", body)
            if refused:
                def refuse(self, others, rows):
                    raise ValueError("not related")

                patch.setattr(_cpphier.HierCppLayer, "_hier_join_classes", refuse)
            joined, _partner = operands(tmp_path, sloped, extra)
            return outcome(lambda: settled(joined))

    want = run(base_settle_join)
    assert run(_cpphier_join._DeferredHierJoin._settle_join) == want
    if not refused:
        assert not isinstance(want[0], type) and want[3] == () and want[2][2] == 0


@pytest.mark.parametrize("sloped", [True, False])
@pytest.mark.parametrize("extra", [1, 3])
@pytest.mark.parametrize("command", ["size", "area", "interacting", "separation"])
def test_the_public_commands_answer_as_with_the_reference_body(tmp_path, monkeypatch, sloped, extra, command):
    def run():
        joined, partner = operands(tmp_path, sloped, extra)
        if command == "size":
            return joined.size
        if command == "area":
            return CppLayer.adopt(joined)._cpp_region().area()
        if command == "interacting":
            return joined.interacting(partner).size
        return joined.separation(partner, 0.35).size

    with monkeypatch.context() as patch:
        patch.setattr(_cpphier_join._DeferredHierJoin, "_settle_join", base_settle_join)
        want = outcome(run)
    assert outcome(run) == want
    assert not isinstance(want, tuple)
