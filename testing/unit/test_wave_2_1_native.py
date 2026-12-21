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
"""Native expression and row builders against their preserved oracles."""

from fractions import Fraction
import gc

import klayout.db as db
import numpy as np
import pytest

from davinci import _native_guard as guard, expressions
from davinci._native_builders import length_dbu, host_attributed_rows, host_deep_generated
from davinci.settings import settings
from test_native_strict import CASES, operands


@pytest.fixture(autouse=True)
def native_settings(monkeypatch):
    """Use deterministic small host commands and restore the guard."""
    for name, value in (("device", "cpu"), ("threads", 1), ("max_threads", 1)):
        monkeypatch.setattr(settings, name, value)
    # Earlier tests' layers can still be waiting for the cycle collector; a
    # cache's weakref callback would then run inside
    # the guarded command and be counted as that command's Python work.
    gc.collect()
    before = guard.set_mode("off")
    yield
    guard.set_mode(before)


@pytest.mark.parametrize("kind", ["flat", "hier"])
@pytest.mark.parametrize("command", [
    "Connectivity.evaluate_nets", "evaluate", "selected_if", "select_if",
    "split_if", "polygons", "to_edges.pairs", "merged", "sized", "sized.square_limit",
])
def test_complete_command_is_strict(tmp_path, kind, command):
    """The complete public command reaches no preserved implementation."""
    data = operands(tmp_path, kind)
    guard.reset()
    guard.set_mode("strict")
    with guard.command(command):
        CASES[command](data)
    assert guard.records() == {}


@pytest.mark.parametrize("value", [
    0, 1, -1, .0005, -.0005, .0004999999999999, -.0004999999999999,
    "1/3", "-5/2", "1.2345678901234567890123456789", "3e-10",
    "-1.25E+4", "1_000.00_5", "  +2 / 4  ", ".5", "5.",
    "9007199254740993.0005", "1e40", "1e-40",
])
@pytest.mark.parametrize("dbu", [1, 1000, 2000])
def test_distance_exactly_matches_preserved_fraction(value, dbu):
    """Decimal digits and half-away rounding survive large and tiny inputs."""
    from davinci._hostforms import length_threshold

    assert length_dbu(value, dbu, "polygons") == length_threshold(value, dbu)


@pytest.mark.parametrize("value", [True, None, [], Fraction(1, 2)])
def test_distance_type_errors_match(value):
    """Invalid argument types retain the public builder's refusal."""
    with pytest.raises(TypeError, match="polygons needs a distance in microns"):
        length_dbu(value, 1000, "polygons")


@pytest.mark.parametrize("value", ["", ".", "1__0", "1e", "nan", "inf", "1/2/3", "2/-3"])
def test_distance_bad_literals_match(value):
    """Malformed decimal and fraction strings retain Fraction's error."""
    with pytest.raises(ValueError) as expected:
        Fraction(value)
    with pytest.raises(ValueError) as actual:
        length_dbu(value, 1000, "polygons")
    assert str(actual.value) == str(expected.value)


def _preserved_generated_columns(plan, stream, frame):
    """The preserved host builder's columns, kept here as the oracle.

    The 1.2.0 numpy form of the deep generated builder: ``tidy_rings``
    drops collinear joints and winds every ring, and each ring takes its
    resolution cell's identity variant.

    Parameters
    ----------
    plan : dict
        ``placement.host_plan``'s columns (``ident`` per cell).
    stream : tuple of numpy.ndarray
        ``(x, y, sizes)`` in resolution frames.
    frame : numpy.ndarray
        int64 resolution cell per ring.

    Returns
    -------
    tuple
        ``(x, y, sizes, ctid)``: the tidied stream and uint32 variants.
    """
    from davinci import _kernel

    threads = int(settings.threads) if settings.threads is not None else 0
    x, y, sizes = _kernel.tidy_rings(stream[0], stream[1], stream[2], threads=threads)
    ctid = np.asarray(plan["ident"])[np.asarray(frame, dtype=np.int64)]
    return x, y, sizes, ctid.astype(np.uint32)


def _preserved_deep_generated(layer, plan, stream, frame):
    """The preserved host builder: its columns as a registered deep owner.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver the result descends from.
    plan, stream, frame
        As :func:`_preserved_generated_columns` takes them.

    Returns
    -------
    davinci.layer.Layer
        The owner, ``deep_rows`` set, rows in their resolution cells.
    """
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer

    def host(column):
        export = getattr(column, "export", None)
        return np.asarray(export() if export is not None else column)

    # The engine hands native columns; the preserved oracle reads host arrays.
    stream, frame = tuple(host(column) for column in stream), host(frame)
    x, y, sizes, ctid = _preserved_generated_columns(plan, stream, frame)
    made = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes,
                               polygon_array=PolygonArray(ctid, np.asarray(sizes).astype(np.uint32)),
                               layout=layer._layout)  # noqa: SLF001
    made._deep_rows = True                             # noqa: SLF001
    made._in_cells = False                             # noqa: SLF001
    if layer._layout is not None:                      # noqa: SLF001
        made._register(layer._layout.store, is_original=False)  # noqa: SLF001
    return made


def _preserved_attributed_rows(layer, plan):
    """The preserved host attribution, kept here as the oracle.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon receiver on a layout that carries hierarchy.
    plan : dict
        ``placement.host_plan``'s columns.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, ctid)`` as numpy, int64 sizes and variants: a
        generated layer's rows all belong to the top's identity variant,
        anything else keeps its rows' own; None when the rows carry no
        attribution.
    """
    from davinci import flatness
    from davinci._native_builders import top_variant

    if layer._layout is None:                          # noqa: SLF001
        return None
    x, y, sizes, _off = layer._host_row_vertices()     # noqa: SLF001
    sizes = np.asarray(sizes).astype(np.int64, copy=False)
    if flatness._generated(layer):                     # noqa: SLF001
        return x, y, sizes, np.full(sizes.shape[0], top_variant(plan), dtype=np.int64)
    ctid = flatness.host_variant_per_row(layer)
    if ctid is None or ctid.shape[0] != sizes.shape[0]:
        return None
    return x, y, sizes, ctid


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("kind", ["flat", "hier"])
def test_generated_builder_matches_preserved(tmp_path, dtype, kind):
    """Tidying, winding and resolution-cell ownership match column for column."""
    from davinci.placement import host_plan

    data = operands(tmp_path, kind)
    plan = host_plan(data.layout)
    x = np.array([0, 5, 10, 10, 0, 30, 30, 40, 40], dtype=dtype)
    y = np.array([0, 0, 0, 10, 10, 0, 10, 10, 0], dtype=dtype)
    sizes = np.array([5, 4], dtype=np.int64)
    frames = np.array([0, plan["top"]], dtype=np.int64)
    expected = _preserved_deep_generated(data.a, plan, (x, y, sizes), frames)
    actual = host_deep_generated(data.a, plan, (x, y, sizes), frames)
    for got, want in zip(actual._host_row_vertices()[:3], expected._host_row_vertices()[:3]):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(actual.polygon_array.cell_trans_id,
                                  expected.polygon_array.cell_trans_id)
    assert actual.coord_dtype == dtype
    assert actual._deep_rows and not actual._in_cells


def _forbidden(*_args, **_kwargs):
    """Fail immediately if a preserved builder is reached."""
    raise AssertionError("preserved builder reached")


@pytest.mark.parametrize("kind", ["flat", "hier"])
@pytest.mark.parametrize("form", ["owner", "reference", "generated"])
def test_attributed_builder_matches_preserved(tmp_path, kind, form):
    """Owner, subset and generated-top attribution match the preserved builder."""
    from davinci.placement import host_plan
    from davinci.layer import Layer

    data = operands(tmp_path, kind)
    layer = data.a
    if form == "reference":
        layer = layer.select(np.array([0], dtype=np.int64))
    elif form == "generated":
        layer = Layer.from_rings(layer, *layer._host_row_vertices()[:3])
    plan = host_plan(data.layout)
    expected = _preserved_attributed_rows(layer, plan)
    actual = host_attributed_rows(layer, plan)
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("source", [
    "1 + 2 * 3", "var a = 1 / 3; put('fraction', a * 3)",
    "var a = -5; put('remainder', a % 2)", "put('missing', value('absent')); skip",
    "put('mixed', 1 > 0 ? 'text' : 2)", "put('nan', 0 / 0); skip(0 / 0)",
])
def test_expression_columns_equal_preserved(size, source, monkeypatch):
    """One compiled program preserves arithmetic, missing values and side effects."""
    from test_port_p4_evaluate import _same
    from _numpy_expressions_oracle import _eval

    program = expressions.compile_expression(source)
    reference, actual = expressions.Context(size), expressions.Context(size)
    expected = _eval(program.tree, reference)
    monkeypatch.setattr(expressions, "_eval", _forbidden)
    guard.reset()
    guard.set_mode("strict")
    with guard.command("expression"):
        result = program.run(actual)
    guard.set_mode("off")
    _same(result, expected)
    assert actual.written.keys() == reference.written.keys()
    for name in actual.written:
        _same(actual.written[name], reference.written[name])
    np.testing.assert_array_equal(actual.skipped, reference.skipped)


@pytest.mark.parametrize("kind", ["flat", "hier"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_public_merge_and_size_have_geometry_proof(tmp_path, kind, dtype):
    """Nested rotations, mirrors and arrays agree with an independent region."""
    from test_cpproute_deep_sized import _as_region

    from davinci.layer import Layer

    data = operands(tmp_path, kind)
    if dtype == np.int64:
        x, y, sizes, _ = data.a._host_row_vertices()
        source = Layer.from_vertices(1, 0, x.astype(dtype), y.astype(dtype), sizes,
                                     polygon_array=data.a.polygon_array, layout=data.layout)
        source._deep_rows = True
        source._register(data.layout.store, is_original=False)
        data.a = source
    layout = db.Layout()
    layout.read(str(data.directory / f"{kind}.gds"))
    want = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)))
    merged = data.a.merged()
    assert (_as_region(merged) ^ want.merged()).is_empty()
    rectangular = data.layout.read_layer(4)
    rect_want = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(4, 0)))
    sized = rectangular.sized(.1)
    assert (_as_region(sized) ^ rect_want.sized(100, 2).merged()).is_empty()


def test_reference_evaluator_remains_forbidden():
    """Moving the oracle cannot turn legacy execution into an interface call."""
    from davinci._command_bodies.expressions import _eval

    ctx = expressions.Context(1)
    guard.set_mode("strict")
    with pytest.raises(guard.NativeStrictError, match="_command_bodies.expressions"):
        _eval(("num", 1), ctx)


def test_zero_denominator_keeps_exception_kind():
    """Fraction's zero-denominator error crosses the compiled boundary."""
    with pytest.raises(ZeroDivisionError):
        length_dbu("1/0", 1000, "polygons")


@pytest.mark.parametrize("source", [
    "'x' + 1", "+'x'", "-'x'", "unknown(1)", "put(1, 2)", "put('a')",
    "value()", "skip(1, 2)", "unknown_name", "shape.unknown",
])
def test_expression_errors_match_preserved(source):
    """Compiled expression refusals retain the preserved error text."""
    from _numpy_expressions_oracle import _eval

    program = expressions.compile_expression(source)
    with pytest.raises(expressions.ExpressionError) as expected:
        _eval(program.tree, expressions.Context(4))
    with pytest.raises(expressions.ExpressionError) as actual:
        program.run(expressions.Context(4))
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("source", [
    "skip", "skip(5)", "skip(0)", "skip()", "skip(0 / 0)",
    "put('n', 2 + 3)", "put('b', 1 < 2)", "put('b', !0)",
    "var v = 1 > 0 ? 0 : 'x'; !v", "value('absent')",
])
def test_expression_result_shape_and_dtype_match(size, source):
    """Scalar arithmetic and boolean side effects retain their public shapes."""
    from _numpy_expressions_oracle import _eval

    program = expressions.compile_expression(source)
    reference, actual = expressions.Context(size), expressions.Context(size)
    expected = _eval(program.tree, reference)
    result = program.run(actual)
    assert np.asarray(result).shape == np.asarray(expected).shape
    assert np.asarray(result).dtype == np.asarray(expected).dtype
    np.testing.assert_equal(result, expected)


def test_expression_context_state_survives_multiple_programs():
    """Prior locals, mixed columns and skipped rows persist across programs."""
    from _numpy_expressions_oracle import _eval

    reference, actual = expressions.Context(4), expressions.Context(4)
    sources = ["var a = 1 > 0 ? 0 : 'x'; skip(1)",
               "put('a', a); skip(0); !a"]
    for source in sources:
        program = expressions.compile_expression(source)
        expected = _eval(program.tree, reference)
        result = program.run(actual)
        np.testing.assert_equal(result, expected)
        np.testing.assert_equal(actual.skipped, reference.skipped)
        for name in reference.locals:
            np.testing.assert_equal(actual.locals[name], reference.locals[name])


@pytest.mark.parametrize("source", ["!'0'", "!'1'", "!'nan'", "'0' && 1", "'1' || 0"])
def test_numeric_string_truth_matches(source):
    """Literal text follows the reference's numeric truth conversion."""
    from _numpy_expressions_oracle import _eval

    program = expressions.compile_expression(source)
    expected = _eval(program.tree, expressions.Context(4))
    np.testing.assert_equal(program.run(expressions.Context(4)), expected)


@pytest.mark.parametrize("value", ["1/0", "-3/0", "0/0", "10_0/00"])
def test_zero_denominator_error_text(value):
    """Zero denominators report the original signed integer numerator."""
    with pytest.raises(ZeroDivisionError) as expected:
        Fraction(value)
    with pytest.raises(ZeroDivisionError) as actual:
        length_dbu(value, 1000, "polygons")
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("source", ["put('a', 1); unknown_name", "var a = 2; a + 'x'"])
def test_context_effects_before_runtime_error_match(source):
    """An error retains preceding variable and property writes."""
    from _numpy_expressions_oracle import _eval

    program = expressions.compile_expression(source)
    reference, actual = expressions.Context(4), expressions.Context(4)
    with pytest.raises(expressions.ExpressionError) as expected:
        _eval(program.tree, reference)
    with pytest.raises(expressions.ExpressionError) as result:
        program.run(actual)
    assert str(result.value) == str(expected.value)
    assert actual.locals == reference.locals
    assert actual.written == reference.written


@pytest.mark.parametrize("kind", ["flat", "hier"])
def test_sloped_sizing_keeps_preserved_builder_answer(tmp_path, kind, monkeypatch):
    """The migrated builder preserves the existing sloped sizing geometry."""
    from davinci import _native_builders
    from test_cpproute_deep_sized import _as_region

    data = operands(tmp_path, kind)
    native = _native_builders.host_deep_generated
    monkeypatch.setattr(_native_builders, "host_deep_generated", _preserved_deep_generated)
    expected = _as_region(data.a.sized(.1))
    monkeypatch.setattr(_native_builders, "host_deep_generated", native)
    actual = _as_region(data.a.sized(.1))
    assert (actual ^ expected).is_empty()


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("source", ["a + 1", "a == 1", "skip(a > 1)"])
def test_existing_compiled_entry_keeps_all_input_rows(size, source):
    """The prior binding retains whole columns without scalar metadata."""
    from davinci import _kernel
    from _numpy_expressions_oracle import _eval
    from test_port_p4_evaluate import _same

    program = expressions.compile_expression(source)
    values = np.arange(size, dtype=np.float64)
    expected = _eval(program.tree, expressions.Context(size, variables={"a": values}))
    actual = _kernel.port_p4_program(
        program.tree, expressions.Context(size, variables={"a": values}))
    assert np.asarray(actual).size == size
    _same(actual, expected)
