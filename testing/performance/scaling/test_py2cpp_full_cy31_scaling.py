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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy31.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci._kernel import NumericProps, facade_props

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy31 as unit  # noqa: E402

Foreign = unit.Foreign
cpu_route = unit.cpu_route


def row_calls(size):
    store = NumericProps(size)
    numbers = np.arange(size, dtype=np.int32)
    words = np.resize(np.array(["t", None, "雪\0"], dtype=object), size)
    mask = np.resize(np.array([7, 1, 0], np.uint8), size)
    store.put("n", numbers, mask)
    store.put("s", words, mask)
    foreign = Foreign({"n": numbers, "s": words}, {"n": "number", "s": "string"}, size)
    return {
        "put_number": lambda: store.put("n", numbers, mask), "put_text": lambda: store.put("s", words, mask),
        "broadcast_number": lambda: store.put("n", 2, mask), "broadcast_text": lambda: store.put("s", "雪", mask),
        "column_number": lambda: store.column("n"), "column_text": lambda: store.column("s"),
        "missing": lambda: store.missing("z"), "cols": lambda: store._cols,
        "as_dict": store.as_dict, "from_props": lambda: NumericProps.from_props(foreign, numeric_only=False),
        "foreign_words": lambda: facade_props(foreign)}


@pytest.mark.parametrize("operation", ["put_number", "put_text", "broadcast_number", "broadcast_text",
                                       "column_number", "column_text",
                                       "missing", "cols", "as_dict", "from_props", "foreign_words"])
def test_property_row_scaling(operation):
    assert_scaling(lambda n: row_calls(n)[operation], 3000)


def test_property_name_scaling():
    def prepare(n):
        names = [str(i) for i in range(n)]

        def run():
            store = NumericProps(0)
            for name in names:
                store.put(name, 1)
            store.names()
            dict(store._kinds)
            for name in names:
                store.kind(name)
                store.drop(name)

        return run

    assert_scaling(prepare, 300)
