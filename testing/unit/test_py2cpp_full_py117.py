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
"""Predicate row selection, the split and the stored put columns, against the preserved compositions."""


import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.evaluate import PropertyCommandsMixin, _column
from davinci.expressions import Context, Deferred, ExpressionError, _column as table_column, _keyed
from test_cpproute_distance import write_scene


def plain(column):
    """A kernel column as a NumPy array."""
    return column.export() if isinstance(column, _kernel._PinnedColumn) else np.asarray(column)


# ---------------------------------------------------------------- the preserved compositions (67173255)

def reference_kept(truth, skipped):
    rows = _kernel.p7_bit_rows(truth, 1)
    gathered = _kernel.facade_column(skipped, rows=rows)
    return _kernel.p7_choose(rows, gathered, negate=True)


def reference_rest(size, kept):
    return _kernel.port_p3_complement(size, kept, _owned=True)


def columns(size, seed, density=0.5):
    rng = np.random.default_rng(seed)
    return rng.random(size) < density, rng.random(size) < 0.3


@pytest.mark.parametrize("size", [0, 1, 2, 7, 64, 1000, 4099])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_rows_equal_the_preserved_composition(size, seed):
    truth, skipped = columns(size, seed)
    want = plain(reference_kept(truth, skipped))
    got = _kernel.port_expr_predicate_rows(truth, skipped)
    assert isinstance(got, np.ndarray) and got.dtype == want.dtype and got.tolist() == want.tolist()
    assert got.tolist() == np.flatnonzero(truth & ~skipped).tolist()
    kept, rest = _kernel.port_expr_split_rows(truth, skipped)
    assert plain(kept).tolist() == want.tolist()
    assert plain(rest).tolist() == plain(reference_rest(size, want)).tolist()
    assert plain(rest).tolist() == np.flatnonzero(~(truth & ~skipped)).tolist()
    assert plain(rest).dtype == plain(reference_rest(size, want)).dtype


@pytest.mark.parametrize("truth,skipped", [
    ([1, 1, 1], [0, 0, 0]), ([0, 0, 0], [0, 0, 0]), ([1, 1, 1], [1, 1, 1]), ([1, 0, 1, 0], [0, 1, 1, 0])])
def test_the_extremes(truth, skipped):
    truth, skipped = np.array(truth, dtype=bool), np.array(skipped, dtype=bool)
    assert _kernel.port_expr_predicate_rows(truth, skipped).tolist() == plain(reference_kept(truth, skipped)).tolist()
    kept, rest = _kernel.port_expr_split_rows(truth, skipped)
    assert sorted(plain(kept).tolist() + plain(rest).tolist()) == list(range(len(truth)))


def test_a_skip_mask_of_another_length_is_refused():
    for call in (_kernel.port_expr_predicate_rows, _kernel.port_expr_split_rows):
        with pytest.raises(ValueError, match="expression column has the wrong row count"):
            call(np.ones(4, dtype=bool), np.zeros(3, dtype=bool))


# ---------------------------------------------------------------- the stored put column

def test_a_boolean_put_is_stored_as_numbers():
    flags = np.array([True, False, True, True, False])
    got = _column(flags, 5)
    assert got.dtype == np.float64 and got.tolist() == flags.astype(np.float64).tolist() and got.flags.writeable
    got[0] = 5.0
    assert flags[0]
    assert _column(np.zeros(0, dtype=bool), 0).dtype == np.float64 and len(_column(np.zeros(0, dtype=bool), 0)) == 0


def test_other_put_values_are_stored_as_they_were():
    numbers, counts = np.array([1.5, 2.5]), np.array([1, 2], dtype=np.int32)
    assert _column(numbers, 2) is numbers and _column(counts, 2) is counts
    assert _column(np.array(3.5), 1) == 3.5 and type(_column(np.array(3.5), 1)) is float
    assert _column(np.array(True), 1) is True
    assert _column("text", 1) == "text" and _column(4, 1) == 4
    with pytest.raises(ValueError) as caught:
        _column(np.zeros((2, 2)), 4)
    with pytest.raises(ValueError) as base:
        np.zeros((2, 2)).item()
    assert str(caught.value) == str(base.value)


# ---------------------------------------------------------------- the commands on layers

@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance differentials' scene."""
    return write_scene(str(tmp_path_factory.mktemp("py117") / "scene.gds"))


def fresh(scene, number):
    return davinci.Layout(scene).read_layer(number, 0).merged()


def values(layer, name):
    """A property column; a layer of no rows may carry none."""
    return layer.props.get(name, [])


def measured(layer, key):
    return np.asarray(_kernel.port_p4_measure(layer, key))


@pytest.mark.parametrize("number", [1, 3])
def test_selected_if_and_split_if_keep_the_rows_an_oracle_keeps(scene, number):
    layer = fresh(scene, number).evaluate("put('v', shape.area); put('w', shape.perimeter)")
    area, perimeter = measured(layer, "area"), measured(layer, "perimeter")
    cut = float(np.median(area)) - 1e-9
    for source, mask in (("v > cut", area > cut), ("shape.perimeter > 0 && v >= cut", (perimeter > 0) & (area >= cut)),
                         ("skip(v > cut); w > 0", (area <= cut) & (perimeter > 0)),
                         ("skip; 1", np.zeros(len(area), dtype=bool))):
        kept = PropertyCommandsMixin.selected_if(layer, source, {"cut": cut})
        yes, no = PropertyCommandsMixin.split_if(layer, source, {"cut": cut})
        assert kept.size == yes.size == int(mask.sum()) and no.size == int((~mask).sum())
        assert values(yes, "v") == values(kept, "v") == area[mask].tolist()
        assert values(no, "v") == area[~mask].tolist() and values(no, "w") == perimeter[~mask].tolist()


def test_the_halves_of_an_empty_layer_are_empty(scene):
    layer = fresh(scene, 99)
    yes, no = PropertyCommandsMixin.split_if(layer, "shape.area > 1")
    assert (yes.size, no.size, PropertyCommandsMixin.selected_if(layer, "1").size) == (0, 0, 0)


def test_evaluate_stores_boolean_programs_as_numbers_and_returns_the_kept_view(scene):
    layer = fresh(scene, 1)
    area = measured(layer, "area")
    cut = float(np.median(area)) - 1e-9
    stored = layer.evaluate("put('b', shape.area > cut)", {"cut": cut})
    assert stored.props["b"] == (area > cut).astype(np.float64).tolist()
    again = fresh(scene, 1)
    view = again.evaluate("skip(shape.area > cut)", {"cut": cut})
    assert view.size == int((area <= cut).sum())


def test_the_layer_refusals_keep_their_class_and_text(scene):
    layer = fresh(scene, 1)
    with pytest.raises(TypeError, match="split_if takes variables as a dict, got list"):
        PropertyCommandsMixin.split_if(layer, "1", [1])
    with pytest.raises(ExpressionError, match="'zz' is not a variable, a property or anything this expression language provides"):
        PropertyCommandsMixin.split_if(layer, "zz > 1")
    with pytest.raises(ExpressionError, match=r"nope\(\) is not part of the expression language this engine implements"):
        PropertyCommandsMixin.selected_if(layer, "nope(1)")


# ---------------------------------------------------------------- the context, kept as it was

def test_the_context_copies_its_tables_and_holds_the_shape():
    variables, scalars, keyed, shape = {"a": 1}, {"area": 2.0}, {"area": {"m": 3}}, {"area": np.ones(3)}
    context = Context(3.0, variables=variables, scalars=scalars, keyed=keyed, shape=shape)
    variables["b"] = 2
    scalars.clear()
    assert context.size == 3 and context.variables == {"a": 1} and context.scalars == {"area": 2.0}
    assert context.shape is shape and context.written == {} and context.locals == {}
    skipped = np.asarray(context.skipped)
    assert skipped.dtype == bool and skipped.shape == (3,) and not skipped.any()
    assert Context(0).shape == {} and np.asarray(Context(0).skipped).shape == (0,)


def test_deferred_columns_compute_once_and_their_errors_pass_through():
    calls = []
    table = {"m": Deferred(lambda: calls.append(1) or np.ones(2)), "bad": Deferred(lambda: 1 / 0)}
    first = table_column(table, "m")
    assert table_column(table, "m") is first and calls == [1] and table["m"] is first
    with pytest.raises(ZeroDivisionError):
        table_column(table, "bad")
    assert isinstance(table["bad"], Deferred)
    with pytest.raises(KeyError):
        table_column(table, "missing")


def test_a_keyed_measurement_names_the_secondary_layers_it_has():
    context = Context(2, keyed={"area": {"m": np.ones(2), "n": Deferred(lambda: np.zeros(2))}})
    assert _keyed(context, "area", ("name", "m")).tolist() == [1.0, 1.0]
    assert _keyed(context, "area", ("str", "n")).tolist() == [0.0, 0.0]
    for argument, key in ((("name", "q"), "q"), (("num", 1.0), None)):
        with pytest.raises(ExpressionError) as caught:
            _keyed(context, "area", argument)
        assert str(caught.value) == f"area({key!r}): no secondary layer was given that name -- have ['m', 'n']"
