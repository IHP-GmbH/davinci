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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy03.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager

import numpy as np
import pytest
from davinci import _core

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_cy03 as unit  # noqa: E402

KEY = unit.KEY
TRIANGLE = unit.TRIANGLE
_Listener = unit._Listener
_write = unit._write
pytestmark = unit.pytestmark


@contextmanager
def _dependent_call(path, n, name):
    db = _core.Layout(path)
    listener = _Listener()
    for _ in range(n):
        db._invalidate_with(*KEY, listener)

    def append():
        for _ in range(n):
            db._invalidate_with(*KEY, listener)

    if name == "append":
        yield append
    elif name == "count":
        yield lambda: db._dependent_count(*KEY)
    else:
        yield lambda: db._forget(*KEY)


@contextmanager
def _read_call(tmp_path, n):
    path = _write(tmp_path, [TRIANGLE] * n, f"read_{n}.gds")
    db = _core.Layout(path)
    result = []
    yield lambda: result.append(db.read_layer(1))
    assert result[0].size == n and db._forget(*KEY)


@contextmanager
def _promote_call(tmp_path, n):
    keys = [(3 + (i % 1024), i // 1024) for i in range(n)]
    extra = b"".join(gds.boundary(layer, datatype, TRIANGLE) for layer, datatype in keys)
    path = _write(tmp_path, [TRIANGLE], f"promote_{n}.gds", extra=extra)
    db = _core.Layout(path)
    handles = [db.read_layer(layer, datatype) for layer, datatype in keys]
    yield lambda: db.read_layer(2)
    assert all(handle.x.dtype == np.int64 for handle in handles)


@pytest.mark.parametrize("name", ["count", "append", "forget", "read", "promote"])
def test_layer_and_registry_scaling(tmp_path, name):
    path = _write(tmp_path, [])
    if name == "read":
        assert_scaling(lambda n: _read_call(tmp_path, n), 256, fresh=True)
    elif name == "promote":
        assert_scaling(lambda n: _promote_call(tmp_path, n), 16, fresh=True)
    elif name == "count":
        assert_access_scaling(lambda n: _dependent_call(path, n, name), 256, constant=True)
    else:
        assert_scaling(lambda n: _dependent_call(path, n, name), 256, fresh=True)
