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
"""``flatness.host_flatten_labels``: labels placed by the tree's walk, the reference points in their order.

The placed-label layout of ``test_cmd_texts_placed`` (a cell placed plain, translated, turned, mirrored, as a
lattice and inside a turned / mirrored parent; a label in the top cell): the host points and sources equal
the reference points, point for point and in order, for every label row and for a subset; and on a CPU run
``texts`` / ``texts_not`` answer the reference rows. The reference points and rows, release 1.2.0's, are frozen in
``data/frozen/test_texts_host.json`` (see ``_frozen``).
"""

import numpy as np
import pytest

import _layoutgen
import test_cmd_texts_placed as tp

import davinci
from davinci import flatness
from davinci.settings import settings
from _frozen import Frozen

pytestmark = pytest.mark.host

FROZEN = Frozen(__file__)


@pytest.fixture()
def labels(tmp_path):
    path = _layoutgen.write(str(tmp_path / "placed.gds"), tp.layouts()["quarter"])
    return path


@pytest.mark.parametrize("rows", [None, [0, 2]])
def test_the_host_points_are_the_1_2_0_points(request, labels, rows):
    t = davinci.Layout(labels, top_cell="TOP").read_labels(63, 0)
    sel = np.arange(int(t.size), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    got = flatness.host_flatten_labels(t, sel)
    assert got is not None
    got, want = FROZEN.expect(request, [np.asarray(mine).tolist() for mine in got])
    assert got == want


@pytest.mark.parametrize("call", [lambda t: t.texts("npn13G2", davinci.as_boxes),
                                  lambda t: t.texts_not("npn13G2", davinci.as_boxes),
                                  lambda t: t.texts("npn13G2")],
                         ids=["boxes", "not_boxes", "bare"])
@pytest.mark.parametrize("route", ["cpp"])
def test_the_command_on_a_cpu_run_is_the_1_2_0_answer(request, labels, route, call):
    before = settings.device
    try:
        settings.device = "cpu"
        out = call(davinci.Layout(labels, top_cell="TOP").read_labels(63, 0))
        if out.lay_type.startswith("text"):
            got = sorted(out.text_array.text)
        else:
            x, y, sizes, _off = out.row_vertices()
            got = (np.asarray(x).tolist(), np.asarray(y).tolist(), np.asarray(sizes).tolist())
    finally:
        settings.device = before
    # the reference rows, frozen (they were not empty)
    assert got
    got, want = FROZEN.expect(request, got, route=route)
    assert got == want
