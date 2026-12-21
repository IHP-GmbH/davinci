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
"""Ordered point and corner checks, placement images and registered ring streams."""

from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, flatness
from davinci._command_bodies import labels


BOUND = 2**29


def window(**fields):
    for name, column in fields.items():
        if column.shape[0] and (int(column.max()) > BOUND or int(column.min()) < -BOUND):
            raise OverflowError(f"texts(as_boxes): {name} leaves the +-2**29 window this "
                                "relation's integer products are proven inside -- a "
                                "coordinate that far out would wrap int64 without raising")


def ref_boxes(columns, grow, width):
    x, y, _ = (np.asarray(c).astype(np.int64) for c in columns)
    window(x=x, y=y)
    left, bottom, right, top = map(np.int64, (-grow, -grow, grow, grow))
    if x.ndim != 1 or y.ndim != 1:
        raise TypeError("expected a one-dimensional numeric column")
    if x.size != y.size:
        raise ValueError("column lengths differ")
    x0, x1, y0, y1 = x + left, x + right, y + bottom, y + top
    window(x0=x0, x1=x1, y0=y0, y1=y1)
    xs = np.column_stack((x0, x1, x1, x0)).astype(width)
    ys = np.column_stack((y0, y0, y1, y1)).astype(width)
    if xs.dtype not in (np.int32, np.int64):
        raise TypeError("tidy_rings: x and y must be int32 or int64, one width")
    # Rectangles have no compressible joint. A collapsed box keeps all four
    # coincident vertices. Tidy reverses the complete ring for positive area.
    for i, (xx, yy) in enumerate(zip(xs, ys)):
        area = sum(int(xx[j - 1]) * int(yy[j]) - int(yy[j - 1]) * int(xx[j]) for j in range(4))
        if area > 0:
            xs[i], ys[i] = xx[::-1].copy(), yy[::-1].copy()
    return xs.ravel(), ys.ravel(), np.full(x.size, 4, np.int64)


class Output:
    def __init__(self, width):
        self.text_array = SimpleNamespace(x=np.empty(0, width))

    def from_rings(self, x, y, sizes):
        assert all(type(col) is np.ndarray for col in (x, y, sizes))
        return x, y, sizes


def result(call):
    try:
        value = call()
    except Exception as error:
        return type(error), str(error)
    return None if value is None else [(c.dtype, c.shape, c.tolist()) for c in value]


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("x,y,source,grow", [
    ([], [], [], 3),
    ([0], [0], [0], 0),
    ([BOUND - 1, -BOUND + 1, 5, 5], [-BOUND + 1, BOUND - 1, 2, 2], [], 1),
    ([BOUND], [-BOUND], [0], 0),
    ([-BOUND], [BOUND], [0], 1),
    ([BOUND], [-BOUND], [0], 1),
    ([0], [BOUND], [0], 1),
    ([0], [-BOUND], [0], 1),
    ([BOUND, 0], [0, -BOUND - 1], [], 1),
    ([BOUND + 1], [-BOUND - 1], [], 2**80),
    ([2**31 - 1], [-(2**31)], [], 0),
    ([-2**63], [2**63 - 1], [], "bad"),
    ([2**63 - 1], [2**63 - 1], [None], 1),
    ([0], [0], ["bad source"], "bad"),
    (["bad x"], ["bad y"], ["bad source"], "bad"),
    (["7"], [True], [], 1),
    ([0], [0], [], 2**80),
    ([[0]], [[1]], [], 1),
    ([0, 1], [2], [], -2),
    (np.arange(9, dtype=">i4")[::-3], np.array([1, 5, -6], np.int64), [], -1),
    (np.array([2**64 - 1], np.uint64), np.array([5.75]), [], 1),
])
def test_placed_columns(monkeypatch, width, x, y, source, grow):
    columns = x, y, source
    monkeypatch.setattr(flatness, "flatten_labels", lambda *_: columns)
    assert result(lambda: labels.label_boxes(Output(width), [], grow)) == result(lambda: ref_boxes(columns, grow, width))


@pytest.mark.parametrize("fields", [
    {"unused": np.array([], np.int32), "right": np.array([BOUND + 1]), "left": np.array([-BOUND - 1])},
    {"first": np.array([-(2**63)], np.int64), "next": np.array(0)},
    {"first": np.array([np.nan]), "next": np.array([2**63], np.uint64)},
    {"both": np.array([BOUND, BOUND + 1, -BOUND], np.int32)[::-2]},
])
def test_named_window(fields):
    assert result(lambda: labels._require_window(**fields)) == result(lambda: window(**fields))


@pytest.mark.parametrize("x", [[1], [BOUND]])
def test_grown_side_before_invalid_width(monkeypatch, x):
    columns = x, [0], []
    monkeypatch.setattr(flatness, "flatten_labels", lambda *_: columns)
    assert result(lambda: labels.label_boxes(Output(np.float64), [], 1)) == result(
        lambda: ref_boxes(columns, 1, np.float64))


def test_growth_and_width_callbacks_follow_coordinate_checks(monkeypatch):
    def run(model):
        raw = np.array([9], np.int64)
        layer = Output(np.int32)
        events = []

        def placed():
            yield raw
            raw[:] = BOUND + 1
            yield [12]
            events.append("source")
            yield [0]

        class Grow(int):
            def __neg__(self):
                events.append("neg")
                layer.text_array.x = np.empty(0, np.int64)
                return -2

        if model:
            expected = ref_boxes(placed(), Grow(2), np.int64)
        else:
            monkeypatch.setattr(flatness, "flatten_labels", lambda *_: placed())
            expected = labels.label_boxes(layer, [], Grow(2))
        return result(lambda: expected), events

    assert run(False) == run(True)


@pytest.mark.parametrize("rows,grow", [([], 1), ([-1], 0), ([0, 0], 2), ([0], -3)])
def test_registered_boxes_per_image(tmp_path, rows, grow):
    hole = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
            (10, 10), (20, 10), (20, 20), (10, 20), (10, 10), (0, 0)]
    cell = gds.structure("CHILD", gds.boundary(5, 0, hole) + gds.text(5, 0, 7, -3, "word"))
    top = gds.structure("TOP", gds.aref("CHILD", 100, 20, 2, 1, 40, 0))
    path = tmp_path / "images.gds"
    path.write_bytes(gds.library(cell + top))
    layout = Layout(str(path), top_cell="TOP")
    layer = layout.read_labels(5)
    boxes = labels.label_boxes(layer, np.array(rows, np.int64), grow)
    px = [origin + 7 for origin in (100, 140) for _ in rows]
    expected = ref_boxes((px, [17] * len(px), []), grow, np.int32)
    assert boxes.lay_type == "polygon" and layout.core.store.base(boxes.lay_id).size == len(px)
    assert result(lambda: boxes.row_vertices()[:3]) == result(lambda: expected)


def test_invalid_selection_before_growth(tmp_path):
    path = tmp_path / "index.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.text(5, 0, 3, 4, ""))))
    layer = Layout(str(path)).read_labels(5)
    rows = np.array([-2, 1], dtype=np.int64)
    assert result(lambda: labels.label_boxes(layer, rows, "bad")) == result(lambda: np.array([3])[rows])
