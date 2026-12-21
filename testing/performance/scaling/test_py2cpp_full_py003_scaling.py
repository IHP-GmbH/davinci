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
"""The timing guards of ``testing/unit/test_py2cpp_full_py003.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from davinci.layer import Layer
from davinci.store import LayerStore

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py003 as unit  # noqa: E402

pytestmark = unit.pytestmark


@contextmanager
def _scale(n):
    store = LayerStore()
    readers = [Layer("polygon", 3, 4, layout=SimpleNamespace(store=store)) for _ in range(n)]

    def run():
        for layer in readers:
            lay_id = layer._register(store, is_original=False)
            layer._edge_owner_id = layer._ref_base_id = lay_id
            len(store)
        for layer in readers:
            layer._lay_id = None
        del layer
        readers.clear()
        assert len(store) == 0
        for _ in range(n):
            store.reserve(None)
        store.clear()

    yield run


def test_registration_transfers_finalization_and_clear_scale():
    assert_scaling(_scale, 256, fresh=True)


@contextmanager
def _store_call(n, operation):
    store = LayerStore()
    for _ in range(n):
        store.reserve(None)
    if operation == "length":
        yield lambda: len(store)
    else:
        yield store.clear


@pytest.mark.parametrize("operation", ["length", "clear"])
def test_length_stays_constant_and_clear_scales_with_live_entries(operation):
    if operation == "length":
        assert_access_scaling(lambda n: _store_call(n, operation), 512, constant=True)
    else:
        assert_scaling(lambda n: _store_call(n, operation), 512, fresh=True)
