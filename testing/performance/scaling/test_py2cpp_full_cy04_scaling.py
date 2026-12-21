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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy04.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_cy04 as unit  # noqa: E402

HOLE = unit.HOLE
_layout = unit._layout
_text = unit._text
pytestmark = unit.pytestmark


@pytest.mark.parametrize("access", ["project", "match"])
def test_table_access_scales(tmp_path, access):
    def prepare(count):
        word = _text(4, b"\xe2\x82")
        leaf = gds.boundary(1, 0, HOLE)
        layout = _layout(tmp_path, [("LEAF", leaf + word * count), ("EMPTY", b""),
                                    ("TOP", (gds.sref("LEAF", 3, 0) + gds.aref("LEAF", 3, 2, 2, 3, 1, 1)) * count)])

        def project():
            return layout.instance_columns(), layout.array_instance_columns(), layout.variant_edges()

        def read_and_match():
            layer = layout.read_labels(7, 1)
            rows = _kernel._p3_matching_array(layer.text_array, "\ufffd", False, False)
            assert len(rows) == count
            assert layout._forget(7, 1, "text")

        return project if access == "project" else read_and_match

    if access == "project":
        assert_access_scaling(prepare, 200, constant=True)
    else:
        assert_scaling(prepare, 200)


def test_layer_key_export_scales(tmp_path):
    def prepare(count):
        keys = [(i // 1024, 2 * (i % 1024)) for i in range(count)]
        body = b"".join(gds.boundary(layer, dt, [(0, 0), (0, 4), (5, 4)])
                        + gds.text(layer, dt + 1, 0, 1, "a") for layer, dt in reversed(keys))
        layout = _layout(tmp_path, [("TOP", body)])
        assert layout.layers == keys
        assert layout.label_layers == [(layer, dt + 1) for layer, dt in keys]
        return lambda: (layout.layers, layout.label_layers)

    assert_scaling(prepare, 200)
