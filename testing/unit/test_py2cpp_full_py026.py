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
"""Placed-row count: one fused gather-gather-sum pass in place of two intermediate columns."""

import os

import numpy as np
import pytest

import _gdsgen
import _layoutgen
from davinci import _kernel, _port_p8_cmds as commands
from davinci.layout import Layout
from davinci.settings import settings

pytestmark = pytest.mark.host

SQUARE = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


# ------------------------------------------------- the 67173255 body, as the oracle

def old_weighted_count(cells, variants, weights):
    gathered = _kernel.facade_column(cells, "int64", variants)
    return _kernel.facade_reduce(_kernel.facade_column(weights(), "int64", gathered))


def old_native_count(layer):
    from davinci.cpproute import CppLayer

    layer._check()
    if isinstance(layer, CppLayer) and layer._cpp_hollow():
        return layer.size
    if commands.is_flat_rows(layer):
        return layer.size
    variants = commands.row_variants(layer)
    if variants is None:
        return layer.size
    cells = _kernel.facade_column(layer._layout.cell_trans_columns()["cell"],
                                  "int64", variants)
    weights = _kernel.facade_column(commands.native_multiplicity(layer._layout),
                                    "int64", cells)
    return _kernel.facade_reduce(weights)


def outcome(fn):
    try:
        return "value", fn()
    except Exception as error:  # compared by class and text
        return type(error), str(error)


def both(cells, variants, weights):
    """The old and the new answer for one input, with the order the weights were asked in."""
    answers = []
    for run in (old_weighted_count, _kernel.flat_weighted_count):
        asked = []

        def provider():
            asked.append("weights")
            if isinstance(weights, Exception):
                raise weights
            return weights
        answers.append((outcome(lambda: run(cells, variants, provider)), asked))
    return answers


def same(cells, variants, weights):
    old, new = both(cells, variants, weights)
    assert new == old
    return old[0]


# ------------------------------------------------- kernel, against the two-gather pipeline

CELLS = np.array([2, 0, 1, 3], dtype=np.int64)
WEIGHTS = np.array([5, 7, 11, 13], dtype=np.int64)


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint8", "uint16", "uint64", "int16"])
def test_widths_of_every_column_give_the_old_sum(dtype):
    variants = np.array([0, 1, 2, 3, 3, 2, 0], dtype=dtype)
    for cells in (CELLS.astype(dtype), CELLS):
        for weights in (WEIGHTS, WEIGHTS.astype("int32"), WEIGHTS.astype("uint64")):
            kind, value = same(cells, variants, weights)
            assert kind == "value" and value == int(WEIGHTS[CELLS[variants.astype(np.int64)]].sum())


def test_empty_and_single_row():
    assert same(CELLS, np.zeros(0, dtype=np.int64), WEIGHTS) == ("value", 0)
    assert same(CELLS, np.array([2], dtype=np.int64), WEIGHTS) == ("value", int(WEIGHTS[1]))


def test_refused_rows_have_the_old_class_text_and_order():
    seen = []
    for variants in ([4], [-1], [0, 9], [1, -3, 99]):
        seen.append(same(CELLS, np.array(variants, dtype=np.int64), WEIGHTS))
    assert all(kind is IndexError for kind, _ in seen)
    bad_cells = np.array([0, 4, 1, 3], dtype=np.int64)
    assert same(bad_cells, np.array([0, 1], dtype=np.int64), WEIGHTS)[0] is IndexError
    assert same(np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64), WEIGHTS)[0] is IndexError
    # a bad variant and a bad cell together: the variant is refused first, the weights never asked
    old, new = both(bad_cells, np.array([1, 9], dtype=np.int64), WEIGHTS)
    assert old == new and old[1] == []


def test_weights_are_asked_after_the_variants_and_their_refusal_follows():
    boom = OverflowError("placement multiplicity exceeds int64")
    assert same(CELLS, np.array([0, 1], dtype=np.int64), boom) == (OverflowError, str(boom))
    assert same(CELLS, np.array([7], dtype=np.int64), boom)[0] is IndexError
    assert same(np.zeros(1, dtype=np.int64), np.array([0], dtype=np.int64), np.array([1.5, 2.5]))[0] is ValueError


def test_sum_overflow_and_unsigned_overflow():
    big = np.array([2 ** 62, 2 ** 62, 2 ** 62], dtype=np.int64)
    ids = np.zeros(3, dtype=np.int64)
    assert same(ids, ids, big)[0] is OverflowError
    assert same(ids, ids[:1], big) == ("value", 2 ** 62)
    assert same(ids, ids[:2], big)[0] is OverflowError
    huge = np.array([2 ** 63], dtype=np.uint64)
    assert same(huge, np.zeros(1, dtype=np.int64), WEIGHTS)[0] is OverflowError
    assert same(np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.uint64), huge)[0] is OverflowError


def test_float_columns_are_refused_alike():
    assert same(CELLS, np.array([0.0, 1.0]), WEIGHTS)[0] is ValueError
    assert same(CELLS.astype("float64"), np.array([0, 1]), WEIGHTS)[0] is ValueError


def test_many_rows_match_numpy_and_the_old_pipeline():
    rng = np.random.default_rng(25)
    cells = rng.integers(0, 50, 200, dtype=np.int64)
    weights = rng.integers(1, 10 ** 6, 50, dtype=np.int64)
    variants = rng.integers(0, 200, 400_000).astype(np.uint32)
    kind, value = same(cells, variants, weights)
    assert kind == "value" and value == int(weights[cells[variants]].sum())


def test_the_lowest_failing_row_decides_across_threads():
    n = 400_000
    variants = np.ones(n, dtype=np.uint64)
    early, late = 70_000, 330_000
    variants[early], variants[late] = 2 ** 63, 10 ** 6    # overflow of the column, then out of range
    assert same(CELLS, variants, WEIGHTS)[0] is OverflowError
    variants[early], variants[late] = 10 ** 6, 2 ** 63    # out of range, then overflow of the column
    assert same(CELLS, variants, WEIGHTS)[0] is IndexError
    bad_weights = np.zeros(4, dtype=np.int64)
    variants[:] = 1
    ids = np.zeros(n, dtype=np.int64)
    ids[early] = 9
    assert same(CELLS, ids.astype(np.uint32), bad_weights)[0] is IndexError


# ------------------------------------------------- the layer count, on real designs

@pytest.fixture(scope="module")
def layouts(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("py026"))
    child = _gdsgen.structure("CHILD", _gdsgen.boundary(1, 0, SQUARE))

    def row(n):
        return b"".join(_gdsgen.boundary(1, 0, [(x + 4000 * i, y) for x, y in SQUARE]) for i in range(n))
    placed = _gdsgen.sref("CHILD", 100_000, 0) + _gdsgen.sref("CHILD", 200_000, 0)
    files = {
        "flat": _gdsgen.structure("FLAT", row(3)),
        "deep": child + _gdsgen.structure("TOP", b"".join(
            _gdsgen.sref("CHILD", 9000 * i, 0) for i in range(10))),
        "above": child + _gdsgen.structure("TOP", row(18) + placed),
    }
    return {name: _layoutgen.write(os.path.join(root, f"{name}.gds"), _gdsgen.library(cells))
            for name, cells in files.items()}


@pytest.mark.parametrize("name,expected", [("flat", 3), ("deep", 10), ("above", 20)])
def test_native_count_of_real_layers(layouts, name, expected):
    layer = Layout(layouts[name]).read_layer(1, 0)
    assert commands.native_count(layer) == old_native_count(layer) == expected
    assert type(commands.native_count(layer)) is int


def test_native_count_error_order_with_a_bad_variant_and_a_refused_multiplicity(layouts, monkeypatch):
    layer = Layout(layouts["deep"]).read_layer(1, 0)
    asked = []

    def refused(core):
        asked.append(core)
        raise OverflowError("placement multiplicity exceeds int64")
    monkeypatch.setattr(commands, "native_multiplicity", refused)
    good = outcome(lambda: commands.native_count(layer))
    assert good == outcome(lambda: old_native_count(layer)) == (OverflowError, "placement multiplicity exceeds int64")
    assert len(asked) == 2
    asked.clear()
    monkeypatch.setattr(commands, "row_variants", lambda layer: np.array([99], dtype=np.int64))
    bad = outcome(lambda: commands.native_count(layer))
    assert bad == outcome(lambda: old_native_count(layer)) and bad[0] is IndexError
    assert len(asked) == 0


def test_ratio_totals_and_multiplicity_stay_as_they_were(layouts):
    layer = Layout(layouts["above"]).read_layer(1, 0)
    assert commands.native_ratio(layer) == 19 / 20
    count, area = commands.native_totals(layer)
    assert count == 20 and area == 20 * 2 * 1000 * 1000
    assert commands.native_multiplicity(layer._layout).dtype == np.int64
