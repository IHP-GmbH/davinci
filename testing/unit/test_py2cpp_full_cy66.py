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
"""Differential tests for formatter calibration, row builders and expression columns."""

from collections import Counter
from fractions import Fraction
from functools import partial

import numpy as np
import pytest

from davinci import _kernel, expressions
from davinci._native_builders import length_dbu
from davinci.settings import settings
from davinci.writer import lyrdb_calibration as cal


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def same_column(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def same_refusal(actual, reference, *args):
    with pytest.raises(Exception) as want:
        reference(*args)
    with pytest.raises(type(want.value)) as got:
        actual(*args)
    assert type(got.value) is type(want.value)
    assert str(got.value) == str(want.value)


def widths_ref(cap):
    cap = int(cap)
    if cap < 1:
        raise ValueError("LYRDB thread cap must be positive")
    return tuple(1 << bit for bit in range((cap - 1).bit_length())) + (cap,)


def orders_ref(widths):
    reverse = tuple(widths[i] for i in reversed(range(len(widths))))
    return widths, reverse, reverse, widths


def median_ref(values):
    ordered = sorted(map(int, values))
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) // 2


def availability_ref(values):
    counts = list(map(int, values))
    if not counts:
        raise ValueError("CPU counts must not be empty")
    return max(1, min(counts))


def select_ref(formatted, storage, tolerance):
    medians = formatted["median_ns"]
    widths = list(map(int, medians))
    times = list(map(int, medians.values()))
    delay = 0
    if storage.get("ok"):
        delay = int(formatted["bytes"]) * 10**9 // max(1, int(storage["durable_bytes_s"]))
    tolerance = int(tolerance)
    totals = [t + delay for t in times]
    best = min(totals)
    return min(w for w, t in zip(widths, totals) if 100 * t <= (100 + tolerance) * best)


@pytest.mark.parametrize("cap", [1, 2, 8, 9, 2**130 + 3])
def test_width_candidates(cap):
    assert cal.candidate_widths(cap) == widths_ref(cap)


@pytest.mark.parametrize("widths", [[], [object()], [object(), "x", "x", None]])
def test_order_identity_and_position(widths):
    got = cal.balanced_orders(widths)
    assert got == orders_ref(widths)
    assert got[0] is widths is got[3]
    assert got[1] is got[2]
    assert all(val is widths[-i - 1] for i, val in enumerate(got[1]))


@pytest.mark.parametrize("samples", [[True], [5, -8], [2**90, -(2**65), -(2**65)], ["1", -9, 0, 1]])
def test_median_and_cpu_availability(samples):
    assert cal._median_int(samples) == median_ref(samples)
    assert _kernel.facade_calibration_availability(samples) == availability_ref(samples)


@pytest.mark.parametrize("durable,rate,tolerance", [(False, 1, 5), (True, 0, 5), (True, 10**70, 0)])
def test_formatter_selection(durable, rate, tolerance):
    formatted = {"bytes": 10**67, "median_ns": {12: 10**68, 2: 10**68 * 105 // 100 + 1,
                                                7: 10**68 * 105 // 100, 13: 10**68}}
    storage = {"ok": durable, "durable_bytes_s": rate}
    assert cal.select_width(formatted, storage, tolerance) == select_ref(formatted, storage, tolerance)


@pytest.mark.parametrize("command,reference,args", [
    (_kernel.facade_calibration_widths, widths_ref, (-1,)),
    (cal._median_int, median_ref, ([],)),
    (_kernel.facade_calibration_availability, availability_ref, ([],)),
    (cal.select_width, select_ref, ({"median_ns": {"bad width": "bad time"}}, {}, "bad percent")),
    (cal.select_width, select_ref, ({"median_ns": {3: "bad time"}}, {"ok": True}, "bad percent")),
    (cal.select_width, select_ref, ({"median_ns": {}}, {"ok": True}, "bad percent")),
    (cal.select_width, select_ref, ({"median_ns": {1: 7}}, {}, -1)),
])
def test_policy_refusals_and_order(command, reference, args):
    same_refusal(command, reference, *args)


def measure_ref(widths, items, probe):
    probe(widths[0], min(1024, items))
    samples = {w: [] for w in widths}
    for order in orders_ref(widths):
        for width in order:
            elapsed, byte_count = probe(width, items)
            samples[width].append(elapsed)
    return {"items": items, "bytes": byte_count, "median_ns": {w: median_ref(v) for w, v in samples.items()},
            "samples_ns": samples}


class Probe:
    def __init__(self, failure=None):
        self.failure = failure
        self.calls = []

    def __call__(self, width, items):
        self.calls.append((width, items))
        at = len(self.calls)
        if at == self.failure:
            raise RuntimeError(f"probe {at} width {width}")
        return -(2**63) + at, width * 91 + items + at


@pytest.mark.parametrize("widths", [(7,), (8, 1, 8, 3)])
def test_measurement_bytes_samples_and_order(monkeypatch, widths):
    actual, expected = Probe(), Probe()
    got = cal.measure_formatter(widths, 4097, _probe=actual)
    want = measure_ref(widths, 4097, expected)
    assert actual.calls == expected.calls
    assert got == want
    for key in ("samples_ns", "median_ns"):
        assert list(got[key]) == list(want[key])


@pytest.mark.parametrize("widths,failure", [((), None), ((1, 3), 1), ((1, 3), 5)])
def test_measurement_stops_at_first_error(monkeypatch, widths, failure):
    actual, expected = Probe(failure), Probe(failure)
    same_refusal(partial(cal.measure_formatter, _probe=actual), partial(measure_ref, probe=expected), widths, 4097)
    assert actual.calls == expected.calls


class ExternalProperty:
    def __init__(self, values, size):
        self.values, self.size = values, size

    def names(self):
        return ["input"]

    def kind(self, name):
        return "number"

    def column(self, name):
        return self.values if name == "input" else None


def number_copy_ref(values, size):
    column = np.asarray(values)
    if column.ndim != 1 or column.dtype.name not in (
            "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float64"):
        raise TypeError("expected a one-dimensional numeric column")
    if column.size != size:
        raise ValueError("property column length differs")
    return column.astype(np.float64, copy=True)


def import_numbers(values, size):
    return _kernel.facade_props(ExternalProperty(values, size))


@pytest.mark.parametrize("values", [np.array([], np.int32), np.array([2**64 - 1], np.uint64),
                                    np.array([-2**31, 7, 2**31 - 1, 7], np.int32)[::-1],
                                    np.array([-0., np.nan, np.inf, -np.inf], np.float64)[::-1]])
def test_external_property_snapshot(values):
    values = values.copy(order="K")[::-1]
    expected = number_copy_ref(values, len(values))
    store = import_numbers(values, len(values))
    values[:] = 0
    actual = store.column("input")
    same_column(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


@pytest.mark.parametrize("values,size", [(np.ones(1), 2), (np.ones((3, 2)), 2), (["invalid"], 2)])
def test_external_property_admission_precedes_length_check(values, size):
    same_refusal(import_numbers, number_copy_ref, values, size)


def length_ref(value, dbu, where):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{where} needs a distance in microns, got {type(value).__name__}")
    try:
        units = Fraction(str(value)) * Fraction(str(dbu))
    except ValueError:
        raise ValueError(f"Invalid literal for Fraction: {str(value)!r}")
    return (-1 if units < 0 else 1) * int(abs(units) + Fraction(1, 2))


@pytest.mark.parametrize("value,dbu", [("-.25", 2), ("1.5e-3", 1000), ("39/7", "1/2"),
                                       ("1_234", "-0.5"), (2**100, 17), ("0", 99)])
def test_length_rounding(value, dbu):
    assert length_dbu(value, dbu, "polygons") == length_ref(value, dbu, "polygons")


@pytest.mark.parametrize("value,dbu", [("-12/0", "bad"), ("bad", "0/0"), ("3", "bad"),
                                       (False, "bad")])
def test_length_refusal_precedence(value, dbu):
    same_refusal(length_dbu, length_ref, value, dbu, "polygons")


def attributed_ref(sizes, variants, top):
    if variants is not None and len(sizes) != len(variants):
        raise ValueError("row attribution length differs")
    counts = np.empty(len(sizes), np.int64)
    owners = np.empty_like(counts)
    for i in range(len(sizes)):
        for column in [sizes] if variants is None else [sizes, variants]:
            if column.dtype.kind == "f":
                raise ValueError("expected an integer column")
            if int(column[i]) > 2**63 - 1:
                raise OverflowError("integer exceeds int64")
        counts[i] = sizes[i]
        owners[i] = top if variants is None else variants[i]
    return counts, owners


@pytest.mark.parametrize("size", [0, 1, 6])
@pytest.mark.parametrize("generated", [True, False])
def test_row_counts_and_owners(size, generated):
    top = -(2**31)
    sizes = np.resize(np.array([5, 0, 5], np.uint16), size)[::-1]
    variants = None if generated else np.resize(np.array([2**32, 91], np.int64), size)[::-1]
    expected = attributed_ref(sizes, variants, top)
    counts, owners = _kernel.facade_attributed_rows(sizes, variants, top)
    sizes[:] = 0
    if variants is not None:
        variants[:] = 0
    for column, want in zip((counts, owners), expected):
        same_column(column, want)


@pytest.mark.parametrize("sizes,variants", [
    (np.array([1.5]), np.array([2**63, 0], np.uint64)),
    (np.array([1., 1.]), np.array([2**63, 0], np.uint64)),
    (np.array([1, 2**63], np.uint64), np.array([0., 0.])),
])
def test_attribution_reports_first_bad_row_and_column(sizes, variants):
    same_refusal(_kernel.facade_attributed_rows, attributed_ref, sizes, variants, 4)


def tidy_ref(ring):
    repeated = Counter(ring)
    kept = []
    for i, (x, y) in enumerate(ring):
        px, py = ring[i - 1]
        nx, ny = ring[(i + 1) % len(ring)]
        ax, ay, bx, by = x - px, y - py, nx - x, ny - y
        if repeated[x, y] > 1 or ax * by != ay * bx or ax * bx + ay * by <= 0:
            kept.append((x, y))
    if len(kept) < 3:
        kept = ring
    area = sum(x * kept[i - 1][1] - y * kept[i - 1][0] for i, (x, y) in enumerate(kept))
    return kept[::-1] if area < 0 else kept


def generated_ref(x, y, sizes, ident, frames, threads):
    if len(x) != len(y) or x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise ValueError("coordinates must share int32 or int64")
    if len(frames) != len(sizes):
        raise ValueError("resolution frame length differs")
    owners = []
    for index in frames:
        if not 0 <= int(index) < len(ident):
            raise IndexError("column row outside bounds")
        owner = int(ident[index])
        if not 0 <= owner < 2**32:
            raise OverflowError("integer does not fit uint32")
        owners.append(owner)
    start, rings = 0, []
    for count in map(int, sizes):
        if count < 0 or count > len(x) - start:
            raise ValueError("invalid ring size")
        rings.append(tidy_ref(list(zip(x[start:start + count].tolist(), y[start:start + count].tolist()))))
        start += count
    if start != len(x):
        raise ValueError("ring sizes do not cover coordinates")
    points = np.array([pt for ring in rings for pt in ring], dtype=x.dtype).reshape(-1, 2)
    counts = np.array(list(map(len, rings)), np.int64)
    return points[:, 0], points[:, 1], counts, counts.astype(np.uint32), np.asarray(owners, np.uint32)


@pytest.mark.parametrize("dtype,offset", [(np.int32, 2**31 - 12), (np.int32, -2**31), (np.int64, 2**54)])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_generated_ring_order_and_resolution(dtype, offset, count):
    # The cutline visits (0, 0) and (2, 2) twice, even when other collinear joints disappear.
    hole = [(0, 0), (4, 0), (8, 0), (8, 8), (0, 8), (0, 0),
            (2, 2), (2, 5), (5, 5), (5, 2), (2, 2)]
    rings = [hole, [], [(0, 0), (0, 3), (3, 3), (3, 0)]][:count]
    coords = np.array([(x + offset, y) for ring in rings for x, y in ring], dtype=dtype).reshape(-1, 2)
    args = (coords[:, 0], coords[:, 1], np.array(list(map(len, rings)), np.uint32),
            np.array([2**32 - 1, 7], np.int64), np.array([1, 0, 1][:count], np.int16), 1)
    expected = generated_ref(*args)
    actual = _kernel.facade_generated_rows(*args)
    assert len(actual) == len(expected)
    for column, want in zip(actual, expected):
        same_column(column, want)


@pytest.mark.parametrize("ytype,sizes,ident,frames", [
    (np.int64, [-1], [-7], []), (np.int32, [-1], [-7], []), (np.int32, [-1], [-7], [1]),
    (np.int32, [-1], [-7], [0]), (np.int32, [-1], [7], [0]), (np.int32, [0], [7], [0]),
])
def test_generated_builder_first_error(ytype, sizes, ident, frames):
    args = (np.array([0], np.int32), np.array([0], ytype),
            np.asarray(sizes, np.int64), np.asarray(ident, np.int64), np.asarray(frames, np.int32), 1)
    same_refusal(_kernel.facade_generated_rows, generated_ref, *args)


def expression_ref(value):
    a = np.asarray(value)
    if a.ndim == 0:
        if value is None or isinstance(value, str):
            return value
        if a.dtype.kind == "b":
            return np.asarray(value, dtype=np.bool_)
        return float(value)
    if a.dtype.kind in "biuf":
        return a.astype(np.bool_ if a.dtype.kind == "b" else np.float64)
    return np.array([word.encode("utf-8").decode("utf-8") if isinstance(word, str)
                     else None if word is None else float(word) for word in a], dtype=object)


def truth_ref(value, rows):
    v = expression_ref(value)
    if isinstance(value, str):
        v = float(v)
    a = np.atleast_1d(v)
    if rows < 0 or (len(a) != 1 and len(a) != rows):
        raise ValueError("expression column has the wrong row count")
    if a.dtype.kind == "O":
        flags = [bool(x) if isinstance(x, str) else x is not None for x in a]
    else:
        flags = (a != 0) & ~np.isnan(a)
    return np.broadcast_to(flags, (rows,)).astype(np.bool_, copy=True)


class EncodedText(str):
    def encode(self, encoding):
        return b"custom\0text"


@pytest.mark.parametrize("value,rows", [
    (None, 4), (" -0.0 ", 2), (True, 0), (np.nan, 1), (np.array([], np.int16), 0),
    (np.array([False]), 4), (np.array([np.nan, 0, -1, 2**31 - 1]), 4),
    (np.array(["", "é", None, 0, np.nan, EncodedText("word"), "é"], object)[::-1], 7),
])
def test_truth_column(value, rows):
    same_column(expressions._truth(value, rows), truth_ref(value, rows))


@pytest.mark.parametrize("value,rows", [
    ("bad literal", -1), (np.array([None, object(), "\ud800"], object), 1),
    (np.array(["\ud800", object()], object), 0), (np.array([0, 1]), 3),
])
def test_truth_conversion_error_precedes_size_check(value, rows):
    same_refusal(expressions._truth, truth_ref, value, rows)


@pytest.mark.parametrize("value,rows", [
    (None, 4), (True, 0), ("hello", 1), (3, 5), (np.empty(0), 0),
    (np.array([np.int32(-2**31)]), 1), (np.array([False, True, False]), 3),
    (np.array([0, None, "élève", EncodedText("word"), 2**31 - 1], object)[::-1], 5),
])
def test_keyed_input_output_and_written_state(value, rows):
    ctx = expressions.Context(rows, keyed={"area": {"metal": value}})
    actual = expressions.compile_expression("var v = area(metal); put('saved', v)").run(ctx)
    want = expression_ref(value)
    for got in (actual, ctx.locals["v"], ctx.written["saved"]):
        if isinstance(want, np.ndarray):
            same_column(got, want)
        else:
            assert type(got) is type(want) and got == want


def test_expression_input_row_count_and_missing_variable():
    ctx = expressions.Context(3, keyed={"area": {"metal": np.array([1, 2])}})
    for source, msg in [("area(metal) + unknown", "expression column has the wrong row count"),
                        ("unknown", "'unknown' is not a variable, a property or anything this expression language provides")]:
        with pytest.raises(expressions.ExpressionError) as got:
            expressions.compile_expression(source).run(ctx)
        assert type(got.value) is expressions.ExpressionError and str(got.value) == msg


@pytest.mark.parametrize("counts", [[], [1], [3, 0, 3, 0]])
def test_native_row_handles_feed_expression_without_array_export(counts, monkeypatch):
    sizes = np.array(counts, np.uint32)
    counts_pin, owners_pin = _kernel.facade_attributed_rows(sizes, None, -7, _native=True)
    context = expressions.Context(len(counts), keyed={"area": {"metal": owners_pin}})
    original = np.asarray

    def guard(value, *args, **kwargs):
        assert not isinstance(value, _kernel._PinnedColumn)
        return original(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", guard)
        assert isinstance(counts_pin, _kernel._PinnedColumn)
        assert isinstance(owners_pin, _kernel._PinnedColumn)
        flags = _kernel.facade_expression_truth(counts_pin, len(counts), _native=True)
        result = expressions.compile_expression("area(metal)").run(context)
    del counts_pin, owners_pin, context
    assert isinstance(flags, _kernel._PinnedColumn)
    same_column(flags.export(), truth_ref(sizes, len(counts)))
    same_column(result, np.full(len(counts), -7, np.float64))


class ChangingArray:
    """Each user array admission may expose a different column or error."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __array__(self, dtype=None, copy=None):
        answer = self.answers[self.calls]
        self.calls += 1
        if isinstance(answer, Exception):
            raise answer
        return np.asarray(answer, dtype=dtype)


def test_foreign_array_admission_count_and_order():
    first = np.array([1, 1], np.int16)
    obj = ChangingArray(first, np.array([0, -3], np.int32))
    same_column(expressions._truth(obj, 2), truth_ref(obj.answers[1], 2))
    assert obj.calls == 2
    words = np.array([0, None, "word", ""], object)
    obj = ChangingArray(words, ValueError("unexpected repeat"))
    same_column(expressions._truth(obj, 4), truth_ref(words, 4))
    assert obj.calls == 1
    obj = ChangingArray(first, ValueError("second conversion"))
    with pytest.raises(ValueError) as caught:
        expressions._truth(obj, -1)
    assert str(caught.value) == "second conversion" and obj.calls == 2


def test_native_measure_record_selection_and_independent_exports():
    widths, items = (9, 2, 2, 4), 3777
    probe, expected_probe = Probe(), Probe()
    record = _kernel.facade_calibration_measure(widths, items, probe, _native=True)
    want = measure_ref(widths, items, expected_probe)
    assert probe.calls == expected_probe.calls
    first = record.export()
    assert first == want
    first["median_ns"][2] = -1
    first["samples_ns"][2].clear()
    first["bytes"] = 0
    assert record.export() == want
    storage = {"ok": True, "durable_bytes_s": 1}
    assert cal.select_width(record, storage, 0) == select_ref(want, storage, 0)


@pytest.mark.parametrize("values", [np.array([2**64 - 1, 2**63 + 5], np.uint64),
                                    np.array([-5, 2**31 - 1, -9], np.int32),
                                    np.array([], np.int16), np.array([True], np.bool_)])
def test_pinned_calibration_inputs(values):
    pinned = _kernel.facade_column(values, _native=True)
    if len(values):
        assert cal._median_int(pinned) == median_ref(values)
        assert _kernel.facade_calibration_availability(pinned) == availability_ref(values)
    else:
        with pytest.raises(IndexError) as median_error:
            cal._median_int(pinned)
        assert str(median_error.value) == "list index out of range"
        with pytest.raises(ValueError) as availability_error:
            _kernel.facade_calibration_availability(pinned)
        assert str(availability_error.value) == "CPU counts must not be empty"


def test_boolean_arithmetic_normalizes_storage_bytes():
    flags = np.array([0, 1, 7, 255], dtype=np.uint8).view(np.bool_)
    expected = flags.astype(np.float64) + 1
    for input_value in (flags, _kernel.facade_column(flags, _native=True)):
        ctx = expressions.Context(len(flags), keyed={"area": {"metal": input_value}})
        same_column(expressions.compile_expression("area(metal) + 1").run(ctx), expected)
