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
"""Direct API column preparation agrees with preserved array models."""

from types import SimpleNamespace
import inspect

import numpy as np
import pytest

import davinci
from davinci import _kernel, flatness
from davinci._native_builders import drawn_edges
from davinci._command_bodies.layer import _select_rows
from davinci._command_bodies.labels import label_boxes
from davinci._command_bodies.splitsel import SelectSplitMixin
from davinci.layer import Layer
from davinci.props import Props
from davinci.settings import settings
import _numpy_api_oracle as old
import _numpy_flatness_oracle as old_flatness
import _numpy_evaluate_oracle as old_evaluate
from _numpy_splitsel_oracle import SelectSplitMixin as OldSplit
from _numpy_density_oracle import _window_rings, _RowsMeasure
from test_port_p6_density import _Oracle, answer
from test_route_select import open_fixture
from _numpy_profile_oracle import assemble


@pytest.fixture(autouse=True)
def host_settings(monkeypatch):
    """Keep each test small and restore the caller's execution settings."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "max_threads", 1)


def columns_equal(actual, expected):
    """Compare values, widths, shape and row order at the array boundary."""
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert np.asarray(got).dtype == np.asarray(want).dtype
        np.testing.assert_array_equal(got, want)
        if np.asarray(got).dtype.kind != "O":
            assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


def geometry_equal(actual, expected):
    """Compare stored geometry and every attached property column."""
    columns_equal(actual.row_vertices()[:3], expected.row_vertices()[:3])
    left, right = actual._props, expected._props
    assert (left.names() if left else []) == (right.names() if right else [])
    if left:
        columns_equal([left.column(n) for n in left.names()],
                      [right.column(n) for n in right.names()])


def rows_layer(dtype, rows):
    """Build empty, repeated and mixed-count raw rows with a hole."""
    ring = [(0, 0), (0, 40), (40, 40), (40, 0), (0, 0),
            (10, 10), (30, 10), (30, 30), (10, 30), (10, 10), (0, 0)]
    shapes = [ring, [(50, 0), (50, 20), (70, 0)], ring]
    chosen = shapes[:rows]
    x = np.array([x for shape in chosen for x, _ in shape], dtype=dtype)
    y = np.array([y for shape in chosen for _, y in shape], dtype=dtype)
    sizes = np.array([len(shape) for shape in chosen], dtype=np.int64)
    from test_layer import Registry
    registry = Registry()
    layer = Layer.from_vertices(1, 0, x, y, sizes, layout=registry)
    layer._register(registry.store, is_original=False)
    return layer.raw()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_drawn_edges_and_flat_source_match_array_model(dtype, count):
    """Closing edges, cut lines and repeated raw owners retain their order."""
    layer = rows_layer(dtype, count)
    columns_equal(drawn_edges(layer), old.drawn_edges(layer))
    for source in (False, True):
        actual, index = flatness._flat_as_stored(layer, source)
        expected, refindex = old_flatness._flat_as_stored(layer, source)
        geometry_equal(actual, expected)
        if source:
            columns_equal((index,), (refindex,))
        else:
            assert index is refindex is None


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("counts", [[], [0], [0, 3, 0, 1, 0]])
def test_drawn_edges_zero_size_rings_and_reference_owners(dtype, counts):
    """Zero-sized rings and explicit flat references keep ultimate owner ids."""
    sizes = np.asarray(counts, dtype=np.int64)
    x = np.arange(int(sizes.sum()), dtype=dtype)
    flat = SimpleNamespace(_host_row_vertices=lambda: (x, x, sizes, None),
                           is_ref=True, index_ref=np.arange(len(sizes), dtype=np.int64) * 3)
    columns_equal(drawn_edges(None, flat), old.drawn_edges(None, flat))


@pytest.mark.parametrize("angle,mag", [([], []), ([0, 90, -180], [1, 1, 1]),
                                       ([45], [1]), ([180], [2]), ([np.nan], [1]),
                                       ([0], [np.nan])])
@pytest.mark.parametrize("need", [(), ("ortho",), ("norot",), ("unit",),
                                  ("ortho", "unit"), ("norot", "unit")])
def test_placement_invariance_matches_array_model(angle, mag, need):
    """Independent reductions preserve empty and nonfinite predicates."""
    plan = {"ct_angle": np.asarray(angle), "ct_mag": np.asarray(mag)}
    actual = _kernel.facade_invariant(
        plan["ct_angle"], plan["ct_mag"], "ortho" in need,
        "norot" in need, "unit" in need)
    assert actual == old.invariant(plan, need)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("points", [[], [(0, 0)], [(3, -5), (3, -5), (100, 200)]])
def test_density_window_columns_match_array_model(dtype, points):
    """Native point boxes preserve the old density window winding."""
    x = np.asarray([p[0] for p in points], dtype=dtype).astype(np.int64)
    y = np.asarray([p[1] for p in points], dtype=dtype).astype(np.int64)
    expected = _window_rings((x, y), (30, 40))
    actual = _kernel.facade_point_boxes(x, y, 0, 0, 30, 40)
    columns_equal(actual, expected)
    from davinci._cppcmds import _RegionMeasure
    measure = _RegionMeasure(rows_layer(dtype, 1), None)
    geometry_equal(measure.windows((x, y), (30, 40)),
                   old.region_windows(measure, (x, y), (30, 40)))
    if not points:
        geometry_equal(measure.windows(None, (30, 40)),
                       old.region_windows(measure, None, (30, 40)))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_density_direct_scan_matches_reference(dtype, count):
    """Old and native density scans agree on small explicit grids."""
    layer = rows_layer(dtype, count)
    options = dict(tile_size=(.02, .02), tile_step=(.02, .02),
                   tile_origin=(-.02, -.02), tile_count=(5, 4))
    for inverse in (False, True):
        expected = _Oracle(layer)._density_scan((.1, .8), options, inverse, _RowsMeasure(layer))
        actual = (layer.without_density if inverse else layer.with_density)(.1, .8, **options)
        assert answer(actual) == answer(expected)


@pytest.mark.parametrize("indices", [[], [0], [0, 2], [1, 1], [-1], [3], [2, 1], [0.0]])
def test_selection_composition_and_errors_match(indices):
    """Owner composition retains identity and user-index validation errors."""
    layer = rows_layer(np.int32, 3)
    # Register through the public dispatcher before directly checking the helper.
    reference = layer.select([0, 2])
    for receiver in (layer, reference):
        try:
            expected = old._select_rows(receiver, indices)
        except (TypeError, ValueError, IndexError) as exc:
            with pytest.raises(type(exc)) as actual:
                _select_rows(receiver, indices)
            assert str(actual.value) == str(exc)
        else:
            actual = _select_rows(receiver, indices)
            assert actual[0] == expected[0]
            columns_equal(actual[1:], expected[1:])


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("method,args", [
    ("selected_if", ("value('A') > 1",)), ("split_if", ("value('A') > 1",)),
    ("selected_if", ("skip(value('A') == 0); value('S')",)),
    ("split_if", ("skip(value('A') == 0); value('S')",)),
    ("select_props", (["A"],)), ("map_props", ({"A": "B"},)), ("remove_props", ())])
def test_property_helpers_match_preserved(count, method, args):
    """Public helpers preserve properties, skipped rows and empty answers."""
    layer = rows_layer(np.int32, count)
    layer._props = Props(count)
    values = np.arange(count, dtype=np.float64)
    if count > 1:
        values[1] = np.nan
    layer._props.put("A", values)
    layer._props.put("S", np.array(["x", None, ""][:count], dtype=object))
    expected = getattr(old_evaluate.PropertyCommandsMixin, method)(layer, *args)
    # Explicitly invoke the compatibility mixin as well as its normal dispatch.
    from davinci.evaluate import PropertyCommandsMixin
    actual = inspect.unwrap(getattr(PropertyCommandsMixin, method))(layer, *args)
    if method == "split_if":
        for got, want in zip(actual, expected):
            geometry_equal(got, want)
    else:
        geometry_equal(actual, expected)


@pytest.mark.parametrize("mode", ["and", "or", "none"])
@pytest.mark.parametrize("parts", [(), ([],), ([0],), ([0, 2], [1, 2])])
def test_condition_row_algebra_matches_array_model(mode, parts):
    """Condition membership stays native with exact row-set semantics."""
    layer = rows_layer(np.int32, 3)
    conditions = [layer.select(rows) for rows in parts]

    class Receiver:
        """Supply the preserved helper's former merged-view hook."""

        def __getattr__(self, name):
            return getattr(layer, name)

        def _merged_view(self):
            return self

    receiver = Receiver()
    if conditions:
        old_hits = OldSplit._if_attributed(layer, conditions[0], "if_" + mode, 0)
        hits = SelectSplitMixin._if_attributed(layer, conditions[0], "if_" + mode, 0)
        columns_equal((hits,), (np.asarray(sorted(old_hits), dtype=np.int64),))
    expected = OldSplit._if_rows(receiver, conditions, "if_" + mode, mode)
    actual = SelectSplitMixin._if_rows(receiver, conditions, "if_" + mode, mode)
    geometry_equal(actual, expected)


@pytest.mark.parametrize("rows", [[], [0], [0, 2], [0, 0], [-1], [-3]])
@pytest.mark.parametrize("grow", [-1, 0, 1])
def test_label_flatten_and_boxes_match_array_model(tmp_path, rows, grow):
    """Placed labels keep projection order, repeated rows and box winding."""
    from test_cmd_texts_placed import layouts
    import _layoutgen
    path = _layoutgen.write(str(tmp_path / "labels.gds"), layouts()["quarter"])
    layout = davinci.Layout(path, top_cell="TOP")
    layer = layout.read_labels(63, 0)
    idx = np.asarray(rows, dtype=np.int64)
    columns_equal(flatness.host_flatten_labels(layer, idx),
                  old_flatness.host_flatten_labels(layer, idx))
    geometry_equal(label_boxes(layer, idx, grow), old.label_boxes(layer, idx, grow))


@pytest.mark.parametrize("size", [0, 1, 7])
def test_missing_numeric_property_matches_array_model(size):
    """The directly callable base store retains its NaN missing column."""
    actual = _kernel.NumericProps(size).missing("absent")
    expected = np.full(size, np.nan, dtype=np.float64)
    columns_equal((actual,), (expected,))


@pytest.mark.parametrize("sizes", [[], [0], [4], [0, 4, 0, 3]])
def test_hole_loop_binding_preserves_empty_and_mixed_counts(sizes):
    """Native offsets and sequence handle empty rings and one row per ring."""
    x = np.array([0, 0, 10, 10, 20, 20, 30][:sum(sizes)], dtype=np.int64)
    y = np.array([0, 10, 10, 0, 0, 10, 0][:sum(sizes)], dtype=np.int64)
    actual = _kernel.port_row_hole_loops(x, y, np.asarray(sizes, dtype=np.int64))
    columns_equal((actual,), (np.zeros(len(sizes), dtype=np.int64),))


@pytest.mark.parametrize("keys", [[], [1 << 16], [2 << 16], [1 << 16, 2 << 16, 1 << 16]])
@pytest.mark.parametrize("reaches", [[], [0], [20, 0, 20]])
def test_profile_cache_assembly_matches_array_model(tmp_path, keys, reaches):
    """CSR, column widths and cache hits equal the old export assembler."""
    layout, tree = open_fixture(tmp_path, "tree")
    reference_layout, reference = open_fixture(tmp_path, "tree")
    options = dict(fill_min=.15, large_share=.2, grid_tiles=32)
    cost_names = ("rows_visited", "box_pairs_tested", "grids", "grid_bytes", "grid_shapes")
    for wanted in (keys, list(reversed(keys)), [1 << 16], keys):
        raw = reference.neighbour_checks(wanted, reaches, **options)
        cache = {}
        for i, key in enumerate(raw["keys"]):
            lo, hi = raw["lc_offsets"][i:i + 2]
            entry = {name: raw[name][int(lo):int(hi)]
                     for name in ("lc_cell", "lc_gap", "lc_class", "lc_sub_polygons")}
            entry.update({name: raw[name][i] for name in ("iso_flat_polygons", "unit_saving")})
            cache[(int(key), None)] = entry
        for key in wanted:
            cache.setdefault((key, None), None)
        expected = assemble(cache, sorted(set(wanted)), None, sorted(set(reaches)),
                            {name: raw[name] for name in cost_names}, raw["seconds"])
        actual = tree.neighbour_checks(wanted, reaches, **options)
        assert actual.keys() == expected.keys()
        for name in actual.keys() - {"seconds"}:
            if isinstance(actual[name], np.ndarray):
                columns_equal((actual[name],), (expected[name],))
            else:
                assert actual[name] == expected[name]
        assert (actual["seconds"] == 0) == (expected["seconds"] == 0)
    assert layout is not reference_layout


@pytest.mark.parametrize("rows", [[], [0], [0, 2]])
def test_text_registration_matches_array_defaults(tmp_path, rows):
    """Connectivity's one-point ring default preserves marker geometry and labels."""
    import _layoutgen
    from test_cmd_texts_placed import layouts
    from davinci.connectivity import Connectivity
    path = _layoutgen.write(str(tmp_path / "registered.gds"), layouts()["quarter"])
    layout = davinci.Layout(path, top_cell="TOP")
    layer = layout.read_labels(63, 0).select(rows)
    actual, expected = Connectivity(layout), Connectivity(layout)
    old._register_text(expected, layer, "connect")
    actual._register_text(layer, "connect")
    geometry_equal(actual._layers[0], expected._layers[0])
    assert actual._texts.keys() == expected._texts.keys()
    for key in actual._texts:
        assert list(actual._texts[key]) == list(expected._texts[key])


@pytest.mark.parametrize("method,args", [
    ("selected_if", ("unknown(1)",)), ("split_if", ("unknown(1)",)),
    ("selected_if", ("1", [])), ("split_if", ("1", [])),
    ("map_props", ([],)), ("selected_if", ("put(1, 2)",))])
def test_property_helper_errors_match_reference(method, args):
    """Unsupported forms retain the old exception class and exact message."""
    from davinci.evaluate import PropertyCommandsMixin
    layer = rows_layer(np.int32, 1)
    with pytest.raises(Exception) as expected:
        getattr(old_evaluate.PropertyCommandsMixin, method)(layer, *args)
    with pytest.raises(type(expected.value)) as actual:
        inspect.unwrap(getattr(PropertyCommandsMixin, method))(layer, *args)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("sizes", [[-1, 1], [3], [0, 1]])
def test_hole_loop_binding_validation_message(sizes):
    """Invalid ring tilings keep the old admission error before pointer access."""
    with pytest.raises(ValueError) as error:
        _kernel.port_row_hole_loops(
            np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.asarray(sizes))
    assert str(error.value) == "row_hole_loops: sizes do not tile the vertices"


def test_profile_cache_exports_detached_columns(tmp_path):
    """User mutation cannot corrupt a cached native profile or its offsets."""
    layout, tree = open_fixture(tmp_path, "tree")
    options = dict(layer_keys=[1 << 16], reaches_dbu=[0], fill_min=.15, large_share=.2)
    expected = tree.neighbour_checks(**options)
    actual = tree.neighbour_checks(**options)
    for name, value in actual.items():
        if isinstance(value, np.ndarray):
            value.fill(0)
    again = tree.neighbour_checks(**options)
    for name, value in expected.items():
        if isinstance(value, np.ndarray):
            columns_equal((again[name],), (value,))
    assert again["seconds"] == 0
    assert layout is not None


@pytest.mark.parametrize("point", [(1 << 29, 0), (-(1 << 29), 0), (0, 1 << 29),
                                   (0, -(1 << 29)), ((1 << 29) + 1, 0)])
def test_label_box_window_errors_match_reference(monkeypatch, point):
    """Point and grown-box validation keep the exact column-naming error."""
    values = (np.array([point[0]], dtype=np.int64), np.array([point[1]], dtype=np.int64),
              np.array([0], dtype=np.int64))
    layer = SimpleNamespace(text_array=SimpleNamespace(x=values[0]))
    monkeypatch.setattr(flatness, "flatten_labels", lambda *_args: values)
    monkeypatch.setattr(old_flatness, "flatten_labels", lambda *_args: values)
    with pytest.raises(OverflowError) as expected:
        old.label_boxes(layer, np.array([0]), 1)
    with pytest.raises(OverflowError) as actual:
        label_boxes(layer, np.array([0]), 1)
    assert str(actual.value) == str(expected.value)


def test_profile_options_and_concurrent_cache_hits(tmp_path):
    """Different profile settings remain distinct under simultaneous callers."""
    from concurrent.futures import ThreadPoolExecutor
    layout, tree = open_fixture(tmp_path, "tree")
    options = dict(layer_keys=[1 << 16, 2 << 16], reaches_dbu=[0, 20],
                   fill_min=.15, large_share=.2, grid_tiles=32)
    expected = tree.neighbour_checks(**options)
    different = tree.neighbour_checks(**dict(options, grid_tiles=64))
    assert different["seconds"] > 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: tree.neighbour_checks(**options), range(4)))
    for actual in results:
        assert actual["seconds"] == 0
        assert actual["rows_visited"] == 0
        for name, value in expected.items():
            if isinstance(value, np.ndarray):
                columns_equal((actual[name],), (value,))
    assert layout is not None


@pytest.mark.parametrize("setting", ["fill_min", "large_share"])
def test_profile_nonfinite_settings_do_not_alias_cache_keys(tmp_path, setting):
    """NaN options retain the old cache miss instead of aliasing finite settings."""
    layout, tree = open_fixture(tmp_path, "tree")
    options = dict(layer_keys=[1 << 16], reaches_dbu=[0], fill_min=.15, large_share=.2)
    expected = tree.neighbour_checks(**options)
    for _ in range(2):
        if setting == "large_share":
            with pytest.raises(ValueError) as error:
                tree.neighbour_checks(**dict(options, large_share=float("nan")))
            assert str(error.value) == "profile: large_share must be finite and nonnegative"
        else:
            special = tree.neighbour_checks(**dict(options, fill_min=float("nan")))
            assert special["seconds"] > 0
    again = tree.neighbour_checks(**options)
    assert again["seconds"] == 0
    for name, value in expected.items():
        if isinstance(value, np.ndarray):
            columns_equal((again[name],), (value,))
    assert layout is not None


def test_profile_input_scalar_spellings_match_integer_arguments(tmp_path):
    """Iterable arguments retain the original int conversion before native sorting."""
    layout, tree = open_fixture(tmp_path, "tree")
    options = dict(fill_min=.15, large_share=.2)
    expected = tree.neighbour_checks([1 << 16], [0, 20], **options)
    actual = tree.neighbour_checks((x for x in ["65536", 65536.9]),
                                   (x for x in ["20", 0.9, 20]), **options)
    assert actual["seconds"] == 0
    for name, value in expected.items():
        if isinstance(value, np.ndarray):
            columns_equal((actual[name],), (value,))
    assert layout is not None


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_hole_loop_binding_retains_holes_and_repeated_rows(dtype):
    """One-hole, triangular and repeated rings keep their original hole counts."""
    layer = rows_layer(dtype, 3)
    x, y, sizes, _offsets = layer._host_row_vertices()
    actual = _kernel.port_row_hole_loops(x, y, sizes)
    columns_equal((actual,), (np.array([1, 0, 1], dtype=np.int64),))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("rows", [[], [0], [0, 0], [0, 1], [-1], [-2, -1], [-3], [2],
                                  [[0, 1], [1, 0]], 0, None])
def test_flat_label_exports_preserve_input_width(dtype, rows):
    """Direct point exports retain coordinate width with empty and repeated rows."""
    arr = SimpleNamespace(x=np.array([10, 20], dtype=dtype),
                          y=np.array([-10, -20], dtype=dtype))
    layer = SimpleNamespace(text_array=arr, _layout=None)
    try:
        expected = old_flatness.host_flatten_labels(layer, rows)
    except (IndexError, TypeError, ValueError) as error:
        with pytest.raises(type(error)) as actual:
            flatness.host_flatten_labels(layer, rows)
        assert str(actual.value) == str(error)
    else:
        columns_equal(flatness.host_flatten_labels(layer, rows), expected)
