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
"""The timing guards of ``testing/unit/test_py2cpp_full_py017.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from davinci import _flatlog, _kernel, _runcontext, cmdscope, cpproute

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py017 as unit  # noqa: E402

TICKET = unit.TICKET
box = unit.box
columns = unit.columns
cpu = unit.cpu


def test_scope_and_route_scaling(monkeypatch):
    monkeypatch.setattr(_runcontext, "sync", lambda: None)
    monkeypatch.setattr(cmdscope, "after_command", lambda started: None)

    def prepare(n):
        names = tuple(f"command-{i}" for i in range(n))

        def run():
            started = cmdscope.enter()
            try:
                for name in names:
                    cpproute.count_route(name)
                    cmdscope.reading(name, int)
                    cmdscope.reading(name, None)
                cpproute.route_counts()
            finally:
                cmdscope.leave(started)
        return run

    assert_scaling(prepare, 256)


@pytest.mark.parametrize("kind", ["host", "recorded", "scan"])
def test_finish_scaling(kind, monkeypatch):
    monkeypatch.setattr(_flatlog, "log", lambda line: None)
    monkeypatch.setattr(_flatlog, "_rss_mib", lambda: 5.0)

    def prepare(n):
        cols = columns([box(i * 16) for i in range(n)], np.int32)
        if kind == "host":
            layer = SimpleNamespace(x=cols[0], y=cols[1], sizes=cols[2])
            return lambda: _flatlog.finish_host(TICKET, layer)
        if kind == "recorded":
            region = _kernel.Region.from_spans(1, *cols, clockwise=True)
        else:
            region = _kernel.Region.from_rings(1, *cols, merge=False)
        return lambda: _flatlog.finish(TICKET, region)

    assert_scaling(prepare, 256, constant=kind != "scan")
