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
"""Stored-column native filters compared with preserved flat command bodies."""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, _kernel, cpproute
from davinci._cppfilters import length_window, square_rows
from davinci.settings import settings
from test_cpphier_polygon_rows import _open, _plant, _polygons
from test_cpphier_shapes import _edges, _planted
from test_port_p3_filters import refused

from _frozen import Frozen

# Release 1.2.0's Python bodies' answers on these scenes (on the flattened
# layer, the old scalar conversion), frozen: see _frozen.
FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


@pytest.fixture(autouse=True)
def native_host(monkeypatch):
    """Force the small stored adapters while restoring session settings."""
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device, settings.flat_ratio_force_flattening = "cpu", 0.0
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    enabled, partial = _cpphier.set_enabled(True), _cpphier.set_partial_enabled(True)
    yield
    _cpphier.set_enabled(enabled)
    _cpphier.set_partial_enabled(partial)
    settings.device, settings.flat_ratio_force_flattening = before


def scene(tmp_path, deep, part):
    """Flatten or add three ancestors to the transformed-ring reference fixture."""
    import klayout.db as kdb

    path = _plant(tmp_path, part=part)
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    if deep:
        for level in range(3):  # loop-ok: fixture hierarchy
            parent = layout.create_cell(f"WRAP{level}")
            parent.insert(kdb.CellInstArray(top.cell_index(), kdb.Trans()))
            top = parent
    else:
        top.flatten(-1, True)
    layout.write(path)
    return path


def track_native(monkeypatch):
    """Record actual compiled adapter calls and forbid preserved filter execution."""
    from davinci import _hostforms

    calls = []
    for name in ("port_p3_audited_filter", "port_p3_audited_ratio", "port_p3_filter",
                 "port_p3_audited_lengths_any", "port_p3_grids_aligned"):  # loop-ok: binding names
        function = getattr(_kernel, name)

        def tracked(*args, _function=function, _name=name, **kwargs):
            calls.append(_name)
            return _function(*args, **kwargs)

        monkeypatch.setattr(_kernel, name, tracked)
    for name in ("window_bounds", "area_threshold", "length_threshold"):
        monkeypatch.setattr(_hostforms, name, refused)
    monkeypatch.setattr(_cpphier.HierCppLayer, "_hier_measures", refused)
    monkeypatch.setattr(cpproute.CppLayer, "_cpp_fallback", refused)
    return calls


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("part", [False, True])
@pytest.mark.parametrize("name,bounds", [
    ("squares", ()), ("non_squares", ()),
    ("with_area", (0.5,)), ("without_area", (0.5,)),
    ("with_area", (None, 1.0)), ("without_area", (1.0, float("inf"))),
    ("with_bbox_min", (1.0,)), ("without_bbox_min", (1.0005, None)),
    ("with_bbox_max", (None, 1.5)), ("without_bbox_max", (0.9995, 1.5005)),
    ("with_bbox_width", (1.0,)), ("without_bbox_width", (None, 1.5)),
    ("with_bbox_height", (0.5, 1.5005)), ("without_bbox_height", (1.0,)),
    ("area_ratio", (1.270, 1.276)), ("without_area_ratio", (1.270, 1.276)),
    ("bbox_aspect_ratio", (0.9, 1.1)), ("without_bbox_aspect_ratio", (0.9, 1.1)),
    ("bbox_aspect_ratio", (1, 1)), ("area_ratio", (3, 2)),
])
def test_stored_filters_execute_compiled_columns(request, tmp_path, monkeypatch, deep, part, name, bounds):
    """Stored and mixed-frame filters equal the old body with native-call proof."""
    path = scene(tmp_path, deep, part)
    native = _open(path)
    if deep:
        assert isinstance(native, _cpphier.HierCppLayer)
    calls = track_native(monkeypatch)
    answer = getattr(native, name)(*bounds)
    assert calls
    assert _matches(request, _polygons(answer))
    if deep:
        binding = "port_p3_audited_ratio" if "ratio" in name else "port_p3_audited_filter"
        assert binding in calls


@pytest.mark.parametrize("name,bounds,reason", [
    ("with_bbox_width", (1.0,), "a row measures two ways"),
    ("bbox_aspect_ratio", (1, 1), "bbox_aspect_ratio: a row at a bound"),
])
def test_stored_filter_refusals_attribute_the_receiver(request, tmp_path, monkeypatch, name, bounds, reason):
    """Native continuations retain the refused operand's flatten-log reason."""
    from davinci import _flatlog

    path = scene(tmp_path, True, False)
    native = _open(path)
    assert isinstance(native, _cpphier.HierCppLayer)
    notes, note = [], _flatlog.note

    def traced(layer, detail, **kwargs):
        """Record attribution while preserving the real logger's behavior."""
        notes.append((layer, detail))
        return note(layer, detail, **kwargs)

    monkeypatch.setattr(_flatlog, "note", traced)
    calls = track_native(monkeypatch)
    answer = getattr(native, name)(*bounds)
    assert (native, reason) in notes
    assert calls
    assert _matches(request, _polygons(answer))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("bounds", [(), (0,), (1,), (0, 1), (1, None)])
@pytest.mark.parametrize("name", ["with_holes", "without_holes"])
def test_stored_holes_need_only_the_native_row_index(request, tmp_path, monkeypatch, deep, bounds, name):
    """Clean stored rings have zero holes without allocating a Python verdict column."""
    path = scene(tmp_path, deep, True)
    native = _open(path)
    track_native(monkeypatch)
    before = _cpphier._ANSWERED[name]
    answer = getattr(native, name)(*bounds)
    assert _matches(request, _polygons(answer))
    if deep:
        assert _cpphier._ANSWERED[name] > before
        assert isinstance(answer, _cpphier.HierCppLayer)


@pytest.mark.parametrize("bounds,negate", [((0.5, None), False), ((0.19, 0.381), True),
                                           ((0.07,), False), ((0.38,), False)])
def test_deferred_lengths_never_export_side_measurements(request, tmp_path, monkeypatch, bounds, negate):
    """The rectangle-side reduction runs in C++ and the edge answer matches the body."""
    path = str(tmp_path / "sides.gds")
    _planted(path)
    name = "without_length" if negate else "with_length"
    native = davinci.Layout(path).read_layer(1, 0).to_edges()
    assert isinstance(native, _cpphier.HierCppEdges)
    calls = track_native(monkeypatch)
    assert _matches(request, _edges(getattr(native, name)(*bounds)))
    assert "port_p3_audited_lengths_any" in calls


@pytest.mark.parametrize("bounds", [(0.0005,), (0.0015, None), (None, float("inf")),
                                    (0, 0.0005), (-0.0005,), (float("inf"),), (), (1, 2, 3), (1, "both")])
def test_length_interface_does_not_execute_preserved_helpers(request, monkeypatch, bounds):
    """Decimal rounding and adapter refusals match the preserved scalar conversion.

    The frozen answer is what the preserved conversion (``_both_word``,
    ``window_bounds`` and ``length_threshold``) gave: the dbu
    window and its exactness, or None for a refused form.
    """
    from davinci import _hostforms

    class Units:
        """Supply only the scalar database-unit setting."""
        def _dbu(self):
            """Return database units per micron."""
            return 1000

    monkeypatch.setattr(_hostforms, "window_bounds", refused)
    monkeypatch.setattr(_hostforms, "length_threshold", refused)
    assert _matches(request, length_window(Units(), bounds))


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("inclusive", [False, True])
@pytest.mark.parametrize("lo,hi", [(None, None), (0, 1), (2**53, 2**53 + 1), (-2**70, 2**70), (4, 1)])
def test_compiled_integer_window_equals_preserved_mask(lo, hi, inclusive, negate):
    """Empty, exact and wide integer windows preserve the scalar predicate."""
    values = np.array([-(2**63), -1, 0, 1, 2**53, 2**53 + 1, 2**63 - 1], dtype=np.int64)
    expected = [((lo is None or int(v) >= lo) and
                 (hi is None or int(v) <= hi if inclusive else hi is None or int(v) < hi)) != negate
                for v in values]  # loop-ok: independent scalar oracle
    assert _kernel.port_p3_window_mask(values, lo, hi, inclusive, negate).tolist() == expected


def test_square_ring_stream_keeps_degenerate_and_empty_rows(monkeypatch):
    """The helper calls the native stream predicate before polygon normalization."""
    square = [(0, 0), (0, 3), (3, 3), (3, 0)]
    degenerate = [(5, 5)] * 4
    diamond = [(10, 0), (13, 3), (16, 0), (13, -3)]
    rings = [[], square, degenerate, diamond, square + [(0, 0)]]
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int64)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int64)
    sizes = np.array([len(ring) for ring in rings], dtype=np.int64)
    binding, calls = _kernel.port_p3_square_rings, []

    def native(*args):
        calls.append(True)
        return binding(*args)

    monkeypatch.setattr(_kernel, "port_p3_square_rings", native)
    assert square_rows(x, y, sizes).tolist() == [False, True, True, False, False]
    assert calls == [True]


@pytest.mark.parametrize("columns,gx,gy,expected", [
    ([], 3, 5, True), ([[], [0, -30, 60]], 3, 5, True),
    ([[0, 30], [10]], 3, 5, False), ([[2**63 - 1]], 1, 1, True),
    ([[-2**63]], 2, 4, True), ([[-2**63]], 3, 4, False),
])
def test_native_grid_alignment(columns, gx, gy, expected):
    """Offsets and array steps obey both grids without widened Python arrays."""
    assert _kernel.port_p3_grids_aligned(columns, gx, gy) is expected


@pytest.mark.parametrize("x,y,sizes", [([0], [], [1]), ([0], [0], [-1]),
                                       ([0], [0], [2]), ([0], [0], [])])
def test_native_square_stream_rejects_bad_columns(x, y, sizes):
    """Malformed stream metadata cannot reach a native out-of-bounds access."""
    with pytest.raises(ValueError):
        _kernel.port_p3_square_rings(x, y, sizes)


@pytest.mark.parametrize("grid", [(0.005,), (0.005, 0.010), (0.003,)])
@pytest.mark.parametrize("offset", [0, 1])
def test_stored_grid_offsets_execute_the_native_guard(request, tmp_path, monkeypatch, grid, offset):
    """Grid invariance and directed marker pairs agree with the old body."""
    from test_port_p3_continuation import pairs

    path = _plant(tmp_path, part=True, offset=offset)
    native = _open(path)
    assert isinstance(native, _cpphier.HierCppLayer)
    calls = track_native(monkeypatch)
    assert _matches(request, pairs(native.ongrid(*grid)))
    assert "port_p3_grids_aligned" in calls


@pytest.mark.parametrize("whole", [False, True])
def test_stored_select_validates_in_native_code(tmp_path, monkeypatch, whole):
    """All-or-none stored selections never run the preserved index checker."""
    from davinci import _hostforms

    native = _open(_plant(tmp_path, part=True))
    assert isinstance(native, _cpphier.HierCppLayer)
    rows = list(range(native.size)) if whole else []
    monkeypatch.setattr(_hostforms, "host_check_rings", refused)
    calls, binding = [], _kernel.port_p3_checked

    def checked(*args, **kwargs):
        calls.append(True)
        return binding(*args, **kwargs)

    monkeypatch.setattr(_kernel, "port_p3_checked", checked)
    answer = native.select(rows)
    assert calls == [True]
    assert isinstance(answer, _cpphier.HierCppLayer)
    assert answer.size == (native.size if whole else 0)


@pytest.mark.parametrize("bad", ["rows", "owners", "owner_count", "measure"])
def test_audited_filter_checks_column_metadata(tmp_path, bad):
    """Binding metadata is checked before parallel indexed reads."""
    native = _open(_plant(tmp_path))
    audit = native._haudit
    owners, rows, measure = np.asarray(audit.cells).copy(), native._hier_rows(), "width"
    if bad == "rows":
        rows = [-1]
    elif bad == "owners":
        owners[rows[0]] = 2**63 - 1
    elif bad == "owner_count":
        owners = []
    else:
        measure = "unknown"
    with pytest.raises(ValueError):
        _kernel.port_p3_audited_filter(audit.impl, owners, rows, measure, "1", "2")


@pytest.mark.parametrize("independent", [False, True])
def test_counted_covering_handles_a_serialized_nested_team(independent):
    """Nested tile bins read only initialized worker rows, independent of the maximum."""
    from test_port_p3_filters import region

    receiver = region([[(0, 0), (0, 2000), (2000, 2000), (2000, 0)],
                       [(3000, 0), (3000, 2000), (5000, 2000), (5000, 0)]])
    argument = region([[(100, 100), (100, 1000), (1000, 1000), (1000, 100)],
                       [(3100, 100), (3100, 1000), (4000, 1000), (4000, 100)]])
    before = _kernel.max_threads()
    try:
        _kernel.set_threads(2)
        rows = _kernel.port_p3_relation(receiver, argument, "covering", 1, 1,
                                        independent_argument=independent)
        assert rows.tolist() == [0, 1]
    finally:
        _kernel.set_threads(before)
