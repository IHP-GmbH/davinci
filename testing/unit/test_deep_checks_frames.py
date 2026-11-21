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
"""Retained plans and local check patches agree with each route's flat twin."""

import numpy as np
import pytest

import _gdsgen as G
import davinci
from davinci import _cppresolve
# the frame columns are the native interface's (``_port_p7_cmds.frame_columns``,
# what ``_cppresolve`` hands the compiled kernels); ``deep_owner`` is the
# native owner builder, used by two tests below only
from davinci._native_builders import deep_owner as _deep_owner
from davinci._port_p7_cmds import frame_columns as frame_row_columns
from davinci.layer import Layer, _host_array
from davinci.placement import layout_tree

_CASES = ("elsewhere", "mag2", "mag1.2", "r45", "m135", "cancel", "different", "mixed", "array", "turn_cancel")
_NAMES = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")


def _box(layer, x0, y0, x1, y1):
    """One synthetic rectangular boundary, in database units."""
    return G.boundary(layer, 0, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def _layout(tmp_path, case):
    """A small bent patch, cross-cell neighbours and a repeated safe remainder."""
    a = _box(1, 1, 3, 2001, 1003) + _box(1, 2301, 3, 4301, 1003)
    b = _box(2, -199, -197, 2201, 1203) + _box(2, 2501, 103, 4501, 1103)
    leaf = G.structure("LEAF", a + (b if case != "different" else b""))
    partner = G.structure("PARTNER", b)
    remote = G.structure("REMOTE", a + b)
    decoy = G.structure("DECOY", _box(9, 0, 0, 1000, 1000))
    opts = {"mag2": {"mag": 2.0}, "mag1.2": {"mag": 1.2},
            "r45": {"angle": 45.0}, "m135": {"angle": 135.0, "reflect": True},
            "different": {"mag": 2.0}, "mixed": {"mag": 2.0},
            "array": {"mag": 2.0}}.get(case, {})
    name, middle = "LEAF", b""
    if case in ("cancel", "turn_cancel"):
        inner = {"mag": 0.5} if case == "cancel" else {"angle": 315.0}
        middle = G.structure("MIDDLE", G.sref("LEAF", 0, 0, **inner))
        name, opts = "MIDDLE", ({"mag": 2.0} if case == "cancel" else {"angle": 45.0})
    places = b"".join(G.sref(name, k * 20000, 0, **opts) for k in range(4))
    if case in ("unit", "safe_turns"):
        places = b"".join(
            G.sref("LEAF", k * 20000, 0, angle=90.0 * k, reflect=bool(k % 2)) for k in range(4))
    if case == "mixed":
        places += G.sref("LEAF", 100000, 0)
    if case == "array":
        places = G.aref("LEAF", 0, 0, 4, 1, 20000, 20000, mag=2.0)
    if case == "different":
        places += b"".join(G.sref("PARTNER", k * 20000, 0, mag=1.2) for k in range(4))
    places += G.aref("REMOTE", -1000000, -1000000, 4, 4, 10000, 10000)
    places += G.sref("DECOY", 1000000, 1000000, mag=None if case == "unit" else 2.0)
    # A plain top row near the first bent image must join its patch.
    places += _box(1, 4401, 3, 5401, 1003) + _box(2, 4201, -197, 5601, 1203)
    path = tmp_path / "checks.gds"
    path.write_bytes(G.library(leaf + partner + remote + decoy + middle + G.structure("TOP", places)))
    layout = davinci.Layout(str(path), top_cell="TOP")
    return layout.read_layer(1, 0), layout.read_layer(2, 0)


def _flat(layer):
    """Generated flat twin on the same layout, using its native projection."""
    rows = layer.flatten()
    return Layer.from_rings(layer, rows.x, rows.y, rows.sizes)


def _pairs(layer):
    """Sorted endpoint tuples, symmetric pairs ordered by their two edges."""
    pairs = layer.edge_pair_array
    cols = [_host_array(getattr(pairs, name)).tolist() for name in _NAMES]
    symmetric = _host_array(pairs.symmetric).tolist()
    answer = []
    for row, sym in zip(zip(*cols), symmetric):
        first, second = row[:4], row[4:]
        if sym and second < first:
            first, second = second, first
        answer.append(first + second)
    return sorted(answer)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("name,metric", [
    ("width", "euclidian"), ("space", "euclidian"),
    ("notch", "euclidian"), ("isolated", "euclidian"),
    ("separation", "euclidian"), ("enclosed", "euclidian"),
    ("enclosing", "euclidian"), ("overlap", "euclidian"),
    ("width", "square"), ("space", "square"),
    ("width", "projection"), ("space", "projection")])
def test_frame_checks_equal_flat(tmp_path, case, name, metric):
    """Each route checks bending rows in flat space and keeps remote rows deep."""
    first, second = _layout(tmp_path, case)
    assert first.flatness_ratio <= 0.9
    two = name in ("separation", "enclosed", "enclosing", "overlap")
    lead = (second,) if two else ()
    flat_lead = (_flat(second),) if two else ()
    got = getattr(first, name)(*lead, 1.3, metric=metric)
    want = getattr(_flat(first), name)(*flat_lead, 1.3, metric=metric)
    assert _pairs(got) == _pairs(want)
    assert len(_pairs(got)) == len(set(_pairs(got)))


@pytest.mark.parametrize("case", _CASES)
def test_native_partition_keeps_remote_rows_stored(tmp_path, case):
    """No remote image is flattened; a cancelling path still seeds its rows."""
    first, second = _layout(tmp_path, case)
    got = _cppresolve.check_partition(first, second, 1300, "square")
    assert got is not None
    a, b, pa, pb = got
    if case == "elsewhere":
        assert not pa["generated"]
        assert _cppresolve.operand_plan(a, b)["_regular"]
    else:
        assert pa["generated"] and pb["generated"]
        assert 2 <= pa["positions"].size <= 3
        assert 2 <= pb["positions"].size <= 3
        assert pa["sizes"].size < 16
        assert _cppresolve.operand_plan(a, b)["_regular"] is False
        regular = _cppresolve.regular_remainder(a, pa)
        assert _cppresolve.operand_plan(regular)["_regular"]


def test_nonidentity_own_variants_remain_unsupported(tmp_path):
    """An unbuilt own-variant composition cannot silently enter a regular index."""
    first, _second = _layout(tmp_path, "mag2")
    source = _cppresolve.check_source(first)
    columns = list(frame_row_columns(source))
    plan = source._flatten_plan()                    # noqa: SLF001
    columns[4] = columns[4].copy()
    columns[4][0] = int(np.flatnonzero(np.asarray(plan["ct_mag"]) != 1)[0])
    tree = layout_tree(source._layout)               # noqa: SLF001
    assert tree.check_partition(tuple(columns), None, 1300) is None
    owner = _deep_owner(source, columns[4], (columns[0], columns[1], columns[3]),
                        compress=False, orient=False)
    assert not _cppresolve.operand_plan(owner)["_regular"]


@pytest.mark.parametrize("case", ["mag2", "r45"])
@pytest.mark.parametrize("name", ["width", "space", "separation", "enclosed", "enclosing", "overlap"])
@pytest.mark.parametrize("options", [{"whole_edges": True}, {"transparent": True},
                                     {"angle_limit": 135, "projection_limits": (0.05, 0.8)}])
def test_patch_options_equal_flat(tmp_path, case, name, options):
    """Whole edges, unshielded checks and projection windows keep route semantics."""
    first, second = _layout(tmp_path, case)
    two = name not in ("width", "space")
    got = getattr(first, name)(*((second,) if two else ()), 1.3, **options)
    want = getattr(_flat(first), name)(*((_flat(second),) if two else ()), 1.3, **options)
    assert _pairs(got) == _pairs(want)


def test_deep_union_ignores_the_unrelated_magnified_macro(tmp_path):
    """The union gate resolves only the generated operands' retained paths."""
    from davinci import _kernel

    first, _second = _layout(tmp_path, "safe_turns")
    base = _cppresolve.check_source(first)
    x, y, _starts, sizes, owners = frame_row_columns(base)
    generated = _deep_owner(base, owners, (x, y, sizes), compress=False, orient=False)
    got = generated | first
    want = _flat(generated) | _flat(first)
    source = _cppresolve.check_source(got)
    assert source is not None and source._deep_rows   # noqa: SLF001
    a, b = got.flatten(), want.flatten()
    mine = _kernel.Region.from_rings(1 << 16, a.x, a.y, a.sizes)
    theirs = _kernel.Region.from_rings(1 << 16, b.x, b.y, b.sizes)
    assert mine.boolean(theirs, "xor").area() == 0


@pytest.mark.parametrize("both_widened", [False, True])
def test_union_keeps_the_flat_fallback_for_mixed_carrier_widths(tmp_path, both_widened):
    """A widened sizing carrier cannot enter the narrow deep transform path."""
    from davinci import _kernel

    first, _second = _layout(tmp_path, "safe_turns")
    grown = first.sized(0.05)
    partner = first.sized(0.08) if both_widened else first
    got = grown | partner
    want = _flat(grown) | _flat(partner)
    a, b = got.flatten(), want.flatten()
    mine = _kernel.Region.from_rings(1 << 16, a.x, a.y, a.sizes)
    theirs = _kernel.Region.from_rings(1 << 16, b.x, b.y, b.sizes)
    assert mine.boolean(theirs, "xor").area() == 0


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_regular_marker_expansion_obeys_budget(tmp_path, monkeypatch, dtype):
    """Regular check frames refuse a small memory box before copying rows."""
    from davinci import _kernel
    from davinci._cppchecks import plan_distance_check
    from davinci.settings import settings

    first, _second = _layout(tmp_path, "elsewhere")
    plan = _cppresolve.operand_plan(first)
    columns = list(frame_row_columns(first))
    columns[:2] = [np.asarray(c, dtype=dtype) for c in columns[:2]]
    spec = plan_distance_check(first, "width", (1.3,), {})
    answer = _kernel.regular_distance(plan, columns, None, spec, 1 << 16, 1300)
    assert answer.dtype == dtype
    assert answer.shape[1] > 0
    monkeypatch.setattr(settings, "max_memory_gb", 0.000001)
    with pytest.raises(MemoryError):
        _kernel.regular_distance(plan, columns, None, spec, 1 << 16, 1300)


def test_regular_markers_check_run_range(tmp_path):
    """A regular plan placing an int32 marker out of range cannot wrap it."""
    from davinci import _kernel
    from davinci._cppchecks import plan_distance_check

    first, _second = _layout(tmp_path, "elsewhere")
    plan = dict(_cppresolve.operand_plan(first))
    plan["s_dx"] = np.asarray(plan["s_dx"], dtype=np.int64) + 2**32
    columns = frame_row_columns(first)
    spec = plan_distance_check(first, "width", (1.3,), {})
    with pytest.raises(OverflowError, match="run width"):
        _kernel.regular_distance(plan, columns, None, spec, 1 << 16, 1300)
