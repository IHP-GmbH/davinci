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
"""The timing guards of ``testing/unit/test_py2cpp_full_py117.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file.
"""

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling


def inputs(n):
    """One true row in sixteen and one skipped row in thirty-two, built without an index column."""
    truth, skipped = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    truth[::16] = True
    skipped[8::32] = True
    return truth, skipped


@pytest.mark.parametrize("kernel", [_kernel.port_expr_predicate_rows, _kernel.port_expr_split_rows],
                         ids=["predicate_rows", "split_rows"])
def test_row_selection_time_grows_linearly_with_the_rows(kernel):
    def prepare(n):
        truth, skipped = inputs(n)
        return lambda: kernel(truth, skipped)

    assert_scaling(prepare, 1 << 22)
