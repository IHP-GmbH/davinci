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
"""The C++ kernel that marks the corners of each frame's merge.

``_kernel.corner_marks_per_frame`` marks the corners of each frame of a
resolved receiver; release 1.2.0's deep ``corners`` on a CPU run resolved
the receiver at the markers' reach and called it per frame. Held here: the
kernel's markers on an L whose corners are written in the test, its
refusals, and its empty and mismatched columns.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.host


def test_the_kernel_marks_the_corners_of_one_frame():
    from davinci import _kernel

    # an L, clockwise: five convex corners (-90) and one concave (90)
    x = np.array([0, 0, 2000, 2000, 1000, 1000], dtype=np.int64)
    y = np.array([0, 2000, 2000, 1000, 1000, 0], dtype=np.int64)
    sizes = np.array([6], dtype=np.int64)
    frame = np.zeros(1, dtype=np.int64)
    (mx, _my, ms), m_frame, _ok = _kernel.corner_marks_per_frame(1 << 16, x, y, sizes, frame, [90.0])
    assert ms.tolist() == [4] and m_frame.tolist() == [0]
    assert sorted(set(mx.tolist())) == [999, 1001]
    (_mx, _my, ms), _f, _ok = _kernel.corner_marks_per_frame(1 << 16, x, y, sizes, frame, [-90.0])
    assert ms.shape[0] == 5
    with pytest.raises(ValueError):
        _kernel.corner_marks_per_frame(1 << 16, x, y, sizes, frame, [30.0])


def test_the_kernel_refuses_a_half_that_inverts_or_overflows_a_marker():
    from davinci import _kernel

    x = np.array([0, 0, 2000, 2000], dtype=np.int64)
    y = np.array([0, 2000, 2000, 0], dtype=np.int64)
    sizes, frame = np.array([4], dtype=np.int64), np.zeros(1, dtype=np.int64)
    for half in (-1, (1 << 40) + 1):                  # loop-ok: two
        with pytest.raises(ValueError):
            _kernel.corner_marks_per_frame(1 << 16, x, y, sizes, frame, [-90.0], half)
    (_mx, _my, ms), _f, _ok = _kernel.corner_marks_per_frame(1 << 16, x, y, sizes, frame, [-90.0], 1 << 40)
    assert ms.shape[0] >= 1


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_the_kernel_on_empty_and_mismatched_columns(width):
    from davinci import _kernel

    none = np.zeros(0, dtype=width)
    no_rings = np.zeros(0, dtype=np.int64)
    (mx, my, ms), m_frame, _ok = _kernel.corner_marks_per_frame(1 << 16, none, none, no_rings, no_rings, [90.0])
    assert mx.shape[0] == my.shape[0] == ms.shape[0] == m_frame.shape[0] == 0
    # rings but no vertices, and vertices but no rings: the sizes do not tile the vertices
    with pytest.raises(ValueError):
        _kernel.corner_marks_per_frame(1 << 16, none, none, np.array([4], dtype=np.int64),
                                       np.zeros(1, dtype=np.int64), [90.0])
    four = np.array([0, 0, 10, 10], dtype=width)
    with pytest.raises(ValueError):
        _kernel.corner_marks_per_frame(1 << 16, four, four, no_rings, no_rings, [90.0])
