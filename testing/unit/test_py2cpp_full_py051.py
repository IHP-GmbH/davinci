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
"""The driver rows of a read in their cells, and the hierarchy acceptance."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier_tables, _kernel
from davinci._port_p7_cmds import variant_matrix
from test_py2cpp_full_py042 import read, rectangle
from test_py2cpp_full_py048 import cpu, outcome, same  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host


def ref_driver_rows(layer, kind, codes, top):
    """The 67173255 ``driver_rows`` body."""
    cell, _code, _ortho, ident = codes
    sizes = np.ascontiguousarray(layer.sizes, dtype=np.int64)
    if kind == "flat":
        owner = _kernel.p7_constant(sizes.shape[0], top)
    else:
        variant = np.ascontiguousarray(layer.polygon_array.cell_trans_id, dtype=np.int64)
        if not _kernel.p7_all_equal(_kernel.p7_take(ident, variant), 1):
            return None
        owner = _kernel.p7_take(cell, variant)
    return {"x": np.asarray(layer.x), "y": np.asarray(layer.y), "sizes": sizes, "cell": owner}


def stub(variants, sizes=None):
    n = len(variants)
    sizes = [4] * n if sizes is None else sizes
    return SimpleNamespace(sizes=np.array(sizes, dtype=np.int64), x=np.arange(4 * n, dtype=np.int32),
                           y=np.arange(4 * n, dtype=np.int32) + 1,
                           polygon_array=SimpleNamespace(cell_trans_id=np.array(variants, dtype=np.int64)))


CODES = (np.array([0, 2, 1, 3], dtype=np.int64), np.zeros(4, dtype=np.int64),
         np.ones(4, dtype=np.int64), np.array([1, 1, 0, 1], dtype=np.int64))


def same_rows(got, want):
    assert (got is None) == (want is None)
    if got is not None:
        assert list(got) == list(want)
        for key in want:
            np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(want[key]), strict=True)


@pytest.mark.parametrize("kind", ["deep", "flat"])
@pytest.mark.parametrize("variants", [[], [0], [3, 0, 0, 1], [0, 2], [2, 2], [1, 7], [9, 2], [-1], [0, 1, 3] * 5])
def test_driver_rows_match_the_stored_body(kind, variants):
    layer = stub(variants)
    got = outcome(_cpphier_tables.driver_rows, layer, kind, CODES, 6)
    want = outcome(ref_driver_rows, layer, kind, CODES, 6)
    assert got[0] == want[0]
    if got[0] == "value":
        same_rows(got[1], want[1])
    else:
        assert got[1] == want[1]


def test_a_missing_variant_raises_even_after_a_row_in_a_variant_frame():
    layer = stub([2, 99])  # variant 2 is not an identity frame; variant 99 does not exist
    got = outcome(_cpphier_tables.driver_rows, layer, "deep", CODES, 0)
    assert got[0] is IndexError
    same(got, outcome(ref_driver_rows, layer, "deep", CODES, 0))
    assert _cpphier_tables.driver_rows(stub([2]), "deep", CODES, 0) is None


@pytest.mark.parametrize("mirror", [False, True])
def test_driver_rows_of_a_stored_read(tmp_path, mirror):
    _, layer = read(tmp_path / "rows.gds", [rectangle(), rectangle(20, 0, 30, 5)], mirror=mirror)
    core = layer._layout
    codes = _cpphier_tables.variant_codes(core)
    top = int(core.chosen_top_cells[0])
    got = _cpphier_tables.driver_rows(layer, "deep", codes, top)
    want = ref_driver_rows(layer, "deep", codes, top)
    assert got is not None and want is not None
    same_rows(got, want)
    same_rows(_cpphier_tables.driver_rows(layer, "flat", codes, top), ref_driver_rows(layer, "flat", codes, top))


def test_level_check_and_variant_matrix_keep_their_answers(tmp_path):
    _, layer = read(tmp_path / "levels.gds", [rectangle()])
    core = layer._layout
    assert _cpphier_tables.level_check(core) is None
    columns = core.cell_trans_columns()
    info, matrix = variant_matrix(columns, int(core.cell_count))
    pins = _kernel.p7_variants(columns, int(core.cell_count))
    assert sorted(info) == sorted(pins)
    for key in pins:
        np.testing.assert_array_equal(info[key], pins[key])
    assert sorted(matrix) == ["a", "b", "c", "d", "m", "nvid", "ortho", "q"]
    np.testing.assert_array_equal(matrix["ortho"], pins["exact"])
