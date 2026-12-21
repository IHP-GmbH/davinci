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
"""The timing guards of ``testing/unit/test_py2cpp_full_py002.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from davinci.store import LayerStore

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py002 as unit  # noqa: E402

_register = unit._register
pytestmark = unit.pytestmark


def _timed(n):
    store = LayerStore()
    for layer in range(n):
        _register(store, layer)

    def run():
        for layer in range(n):
            ident = store.id_of(layer, 0, "polygon")
            store.claim(ident)
            store.release(ident)
        assert len(store.originals("polygon")) == n

    return run


def test_lookup_claim_and_export_scale_linearly():
    """Lookups, claim changes and one ordered export touch O(N) records."""
    assert_scaling(_timed, 200)


def _mixed_timed(n):
    class PublicKind(str):
        pass

    store = LayerStore()
    kind = PublicKind("polygon")
    _register(store, 0, kind)
    for layer in range(1, n):
        _register(store, layer)
    assert store.id_of(0, 0, kind) == 0

    def run():
        for layer in range(n):
            assert store.id_of(layer, 0, kind) == layer

    return run


def test_lookup_after_foreign_kind_registration_scales_linearly():
    """A custom kind introduces equality calls only for matching key candidates."""
    assert_scaling(_mixed_timed, 600)
