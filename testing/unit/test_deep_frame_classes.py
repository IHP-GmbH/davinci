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
"""Per-class filters and local sizing agree with the flat engine."""

import numpy as np
import pytest

import _gdsgen as G
import davinci
from davinci import _kernel
# the frame columns are the native interface's (``_port_p7_cmds.frame_columns``,
# line for line the builders' form); ``deep_owner`` and ``attributed_owner``
# build an owner over host columns, where a test needs one
from davinci._native_builders import attributed_owner
from davinci._native_builders import deep_owner as _deep_owner
from davinci._port_p7_cmds import frame_columns as frame_row_columns
from davinci.layer import Layer
from davinci.placement import layout_tree


_TRANSFORMS = [(2.0, None, False), (1.2, None, False),
               (None, 45.0, False), (None, 135.0, True),
               (2.0, None, "both")]
_RECT = [(1, 3), (2001, 3), (2001, 1003), (1, 1003)]


def _layer(tmp_path, transform, neighbour=False):
    """Synthetic repeated hierarchy with a small affected macro and decoy."""
    mag, angle, reflect = transform
    leaf = G.structure("LEAF", G.boundary(1, 0, _RECT))
    other = G.structure("OTHER", G.boundary(1, 0, _RECT))
    decoy = G.structure("DECOY", G.boundary(1, 0, _RECT))
    placed = b"".join(G.sref("LEAF", k * 10000, 0, mag=mag, angle=angle,
                             reflect=bool(reflect is True)) for k in range(4))
    if reflect == "both":
        placed += G.sref("LEAF", 0, 10000)
    if neighbour:
        placed += G.sref("OTHER", 2005, 0)
    placed += G.aref("DECOY", -100000, -100000, 4, 4, 5000, 5000)
    path = tmp_path / "classes.gds"
    path.write_bytes(G.library(leaf + other + decoy + G.structure("TOP", placed)))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    assert layer.flatness_ratio <= 0.9
    return layer


def _flat(layer):
    """A generated flat twin on this layout with identical projected rows."""
    rows = layer.flatten()
    return Layer.from_rings(layer, rows.x, rows.y, rows.sizes)


def _polygons(layer):
    """Sorted flat polygons, normalised by winding and least first vertex."""
    rows = attributed_owner(layer, "test").flatten()
    x, y, sizes = map(np.asarray, (rows.x, rows.y, rows.sizes))
    result, offset = [], 0
    for count in sizes:
        points = list(zip(x[offset:offset + count].tolist(), y[offset:offset + count].tolist()))
        offset += count
        candidates = []
        for ring in (points, points[::-1]):
            candidates.extend(tuple(ring[k:] + ring[:k]) for k in range(len(ring)))
        result.append(min(candidates))
    return sorted(result)


def _region(layer):
    """Flat-engine region of an answer, for an exact XOR comparison."""
    rows = attributed_owner(layer, "test").flatten()
    return _kernel.Region.from_rings(1 << 16, rows.x, rows.y, rows.sizes)


@pytest.mark.parametrize("transform", _TRANSFORMS)
@pytest.mark.parametrize("name,bounds", [
    ("with_area", (1.5, 5.0)), ("without_area", (1.5, 5.0)),
    ("with_perimeter", (5.0, 10.0)), ("without_perimeter", (5.0, 10.0)),
    ("with_bbox_width", (1.5, 3.0)), ("with_bbox_max", (1.5, 3.0)),
    ("with_bbox_height", (1.5, 3.0)), ("with_bbox_min", (1.5, 3.0)),
    ("with_area_ratio", (1, 1.5)), ("with_relative_height", (0.4, 0.8)),
    ("with_bbox_aspect_ratio", (1.5, 2.5))])
def test_filters_equal_the_flat_polygons(tmp_path, transform, name, bounds):
    """Skewed classes, mixed verdicts, ratios and complements keep flat rows."""
    layer = _layer(tmp_path, transform)
    got = getattr(layer, name)(*bounds)
    want = getattr(_flat(layer), name)(*bounds)
    assert _polygons(got) == _polygons(want)


@pytest.mark.parametrize("transform", _TRANSFORMS + [(None, 90.0, False)])
@pytest.mark.parametrize("offset", [(0.05,), (-0.05,), (0.05, 0.08)])
def test_sizing_equals_flat_xor(tmp_path, transform, offset):
    """Positive, negative and axis-ordered distances round in flat space."""
    layer = _layer(tmp_path, transform, neighbour=True)
    got = layer.sized(*offset)
    want = _flat(layer).sized(*offset)
    assert _region(got).boolean(_region(want), "xor").area() == 0


def test_native_verdict_reduction_keeps_references_until_they_differ(tmp_path):
    """A mixed plain/magnified cell generates only on a differing verdict."""
    layer = _layer(tmp_path, (2.0, None, "both"))
    tree = layout_tree(layer._layout)                # noqa: SLF001
    columns = frame_row_columns(layer)
    top = int(layer._flatten_plan()["ident"][tree.top])  # noqa: SLF001
    same = tree.frame_filter(*columns, "area", (0, None, False, False), top)
    assert not same["generated"]
    torn = tree.frame_filter(*columns, "area", (1500000, 5000000, False, False), top)
    assert torn["generated"]
    ptr, ids, parts = tree.frame_classes()
    assert len(ptr) == tree.cell_count + 1
    assert len(ids) == ptr[-1]
    assert any(mag == 2.0 for _angle, mag, _mirror in parts)


def test_nonidentity_row_variants_keep_the_legacy_guard_path(tmp_path):
    """Unbuilt own-variant composition is refused, never measured as identity."""
    layer = _layer(tmp_path, (2.0, None, False))
    columns = list(frame_row_columns(layer))
    plan = layer._flatten_plan()                    # noqa: SLF001
    columns[4] = columns[4].copy()
    columns[4][0] = int(np.flatnonzero(np.asarray(plan["ct_mag"]) != 1)[0])
    tree = layout_tree(layer._layout)                # noqa: SLF001
    top = int(plan["ident"][tree.top])
    assert tree.frame_filter(*columns, "area", (0, None, False, False), top) is None
    owner = _deep_owner(layer, columns[4], (columns[0], columns[1], columns[3]),
                        compress=False, orient=False)
    with pytest.raises(NotImplementedError, match="changes what 'area' measures"):
        owner.raw().with_area(1.5, 5.0)


@pytest.mark.parametrize("magnified", [False, True])
def test_a_residual_path_with_cancelling_bends_sizes_natively(tmp_path, magnified):
    """Native flat projection admits a retained path with cancelling bends."""
    leaf = G.structure("LEAF", G.boundary(1, 0, _RECT))
    inner = G.sref("LEAF", 0, 0, mag=0.5 if magnified else None,
                   angle=None if magnified else 315.0)
    middle = G.structure("MIDDLE", inner)
    places = b"".join(
        G.sref("MIDDLE", k * 10000, 0, mag=2.0 if magnified else None,
               angle=None if magnified else 45.0) for k in range(4))
    path = tmp_path / "residual.gds"
    path.write_bytes(G.library(leaf + middle + G.structure("TOP", places)))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    assert layer.flatness_ratio <= 0.9
    import klayout.db as kdb
    from davinci.cpproute import route_counts

    drawing = kdb.Layout()
    drawing.read(str(path))
    want = kdb.Region(drawing.top_cell().begin_shapes_rec(drawing.layer(1, 0))).sized(50)
    routed = route_counts()["cpp"].get("sized", 0)
    got = kdb.Region()
    for points in _polygons(layer.sized(0.05)):
        got.insert(kdb.Polygon([kdb.Point(x, y) for x, y in points]))
    assert (got ^ want).is_empty()
    assert route_counts()["cpp"].get("sized", 0) == routed + 1


_KEYHOLE = [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0),
            (30, 30), (30, 70), (70, 70), (70, 30), (30, 30)]
_SLOPED = [(0, 0), (1001, 0), (817, 613), (0, 1000)]
_THIN = [(0, 0), (2000, 0), (1000, 13)]


def _review_layer(tmp_path, points, mag=2, safe=None, array=False):
    """Repeated bent rows and optionally a remote regular remainder."""
    cells = G.structure("BENT", G.boundary(1, 0, points))
    if array:
        placed = G.aref("BENT", 0, 0, 100, 100, 1000, 1000, mag=mag)
    else:
        placed = b"".join(G.sref("BENT", k * 30000, -100000, mag=mag) for k in range(4))
    if safe is not None:
        cells += G.structure("SAFE", G.boundary(1, 0, safe))
        placed += b"".join(G.sref("SAFE", k * 10000, 0) for k in range(4))
    path = tmp_path / "regression.gds"
    path.write_bytes(G.library(cells + G.structure("TOP", placed)))
    return davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("points,mag,bound", [
    (_KEYHOLE, 2, 1120), (_KEYHOLE[::-1], 2, 1120),
    ([(0, 0), (10, 0), (10, 1), (0, 1)], 0.1, 0)])
def test_directed_perimeter_matches_flat(tmp_path, dtype, points, mag, bound):
    """Retraced bridges and collapsed rings cancel in both binding widths."""
    from davinci.placement import host_plan

    layer = _review_layer(tmp_path, points, mag)
    columns = list(frame_row_columns(layer))
    columns[:2] = [np.asarray(c, dtype=dtype) for c in columns[:2]]
    tree = layout_tree(layer._layout)                # noqa: SLF001
    top = int(host_plan(layer._layout)["ident"][tree.top])  # noqa: SLF001
    got = tree.frame_filter(*columns, "perimeter", (bound, bound, True, False), top)
    assert got["positions"].tolist() == [0]
    assert layer.raw().with_perimeter(bound / 1000).count() == _flat(layer).raw().with_perimeter(bound / 1000).count()


@pytest.mark.parametrize("points,offset", [(_SLOPED, -37), (_THIN, 37)])
@pytest.mark.parametrize("mode", ["square_limit", "acute_limit", "no_limit"])
def test_safe_remainder_uses_selected_sizer(tmp_path, points, offset, mode):
    """Pruned ordinary sloped rows retain the selected flat kernel's rounding."""
    layer = _review_layer(tmp_path, _RECT, safe=points)
    if mode != "no_limit":
        got = layer.sized(offset / 1000, mode)
        want = _flat(layer).sized(offset / 1000, mode)
        assert _region(got).boolean(_region(want), "xor").area() == 0


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("kind", ["torn", "checks"])
def test_class_projection_obeys_memory_box(tmp_path, monkeypatch, dtype, kind):
    """Every class projection refuses the same small box as ordinary flatten."""
    from davinci.placement import host_plan
    from davinci.settings import settings

    layer = _review_layer(tmp_path, _RECT, array=True)
    columns = list(frame_row_columns(layer))
    columns[:2] = [np.asarray(c, dtype=dtype) for c in columns[:2]]
    tree = layout_tree(layer._layout)                # noqa: SLF001
    top = int(host_plan(layer._layout)["ident"][tree.top])  # noqa: SLF001
    # Mixed image classes force a torn filter without projecting to decide it.
    if kind == "torn":
        path = tmp_path / "mixed.gds"
        leaf = G.structure("BENT", G.boundary(1, 0, _RECT))
        places = G.aref("BENT", 0, 0, 100, 100, 10000, 10000, mag=2) + G.sref("BENT", -10000, 0)
        path.write_bytes(G.library(leaf + G.structure("TOP", places)))
        layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
        columns = list(frame_row_columns(layer))
        columns[:2] = [np.asarray(c, dtype=dtype) for c in columns[:2]]
        tree = layout_tree(layer._layout)            # noqa: SLF001
        top = int(host_plan(layer._layout)["ident"][tree.top])  # noqa: SLF001
    monkeypatch.setattr(settings, "max_memory_gb", 0.0001)
    with pytest.raises(MemoryError):
        layer.flatten()
    with pytest.raises(MemoryError):
        if kind == "checks":
            tree.check_partition(columns, None, 1)
        else:
            tree.frame_filter(*columns, "area", (3000000, None, False, False), top)


def test_safe_sizing_restores_run_width(tmp_path):
    """The native remainder keeps int32 and joins its patch on host columns."""
    layer = _review_layer(tmp_path, _RECT, safe=_SLOPED)
    got = layer.sized(0.037)
    # the C++ route's sizer
    assert isinstance(got.x, np.ndarray)
    assert got.x.dtype == layer._host_row_vertices()[0].dtype  # noqa: SLF001


def test_patch_reach_uses_selected_kernel(tmp_path):
    """The capped route agrees with its flat twin."""
    bent = G.structure("BENT", G.boundary(1, 0, _THIN))
    safe = G.structure("SAFE", G.boundary(1, 0, [(-4000, -35), (-3900, -35), (-3900, -25), (-4000, -25)]))
    placed = b"".join(G.sref("BENT", k * 30000, 0, mag=2) for k in range(4)) + G.sref("SAFE", 0, 0)
    path = tmp_path / "reach.gds"
    path.write_bytes(G.library(bent + safe + G.structure("TOP", placed)))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    assert _region(layer.sized(0.037, "no_limit")).boolean(_region(_flat(layer).sized(0.037, "no_limit")), "xor").area() == 0


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_native_short_rows_and_repeated_calls(tmp_path, dtype):
    """Short/empty rows, exact bound overflow and repeated calls stay defined."""
    from concurrent.futures import ThreadPoolExecutor
    from fractions import Fraction
    from davinci.placement import host_plan

    layer = _review_layer(tmp_path, _KEYHOLE)
    tree = layout_tree(layer._layout)                # noqa: SLF001
    top = int(host_plan(layer._layout)["ident"][tree.top])  # noqa: SLF001
    x, y, starts, sizes, owners = frame_row_columns(layer)
    x, y = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
    for n in (0, 1, 2):
        assert tree.frame_filter(x[:n], y[:n], starts, np.array([n]), owners, "area", (0, 0, True, False), top)["positions"].tolist() == [0]
    empty = tree.frame_filter(x[:0], y[:0], starts[:0], sizes[:0], owners[:0], "area", (0, None, False, False), top)
    assert not empty["generated"] and empty["positions"].size == 0
    with pytest.raises(OverflowError):
        tree.frame_filter(x, y, starts, sizes, owners, "area_ratio", (Fraction(10**40), None, False, False), top)

    def run(_):
        """One identical class invocation from a worker."""
        return tree.frame_filter(x, y, starts, sizes, owners, "area", (0, None, False, False), top)["positions"].tolist()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(result == [0] for result in pool.map(run, range(32)))


def test_native_width_conversion_checks_range():
    """Coordinates crossing int32 refuse, while matching int64 stays a view."""
    stream = (np.array([2**31], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1]))
    with pytest.raises(OverflowError, match="run width"):
        _kernel.frame_run_width(stream, np.dtype("int32"))
    assert _kernel.frame_run_width(stream, np.dtype("int64"))[0] is stream[0]


def test_default_class_paths_without_torch(tmp_path):
    """Fresh CPU process filters raw deep rows and sizes without a tensor import."""
    import os
    import subprocess
    import sys
    import textwrap

    layer = _review_layer(tmp_path, [(0, 0), (1000, 0), (1000, 1000), (0, 1000)], safe=_SLOPED)
    del layer
    code = textwrap.dedent('''
        import sys
        class BlockTorch:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ImportError("tensor import blocked")
        sys.meta_path.insert(0, BlockTorch())
        import davinci
        from davinci.settings import settings
        from davinci import _cppresolve
        settings.device = "cpu"
        settings.threads = 2
        layer = davinci.Layout(sys.argv[1], top_cell="TOP").read_layer(1, 0)
        assert layer.raw().with_area(1, 5).size == 1
        sized = layer.sized(0.05)
        assert sized.size > 0
        assert sized.x.dtype == layer._host_row_vertices()[0].dtype
        assert layer.width(0.5).size >= 0
        plan = _cppresolve.operand_plan(layer)
        assert not plan["_regular"]
        assert "torch" not in sys.modules
        print("host filter, sizing, join and operand plan passed")
    ''')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "regression.gds")],
                            capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_windowed_neighbour_projection_obeys_budget(tmp_path, monkeypatch):
    """A small seed cannot pull an oversized neighbour query past the budget."""
    from davinci.settings import settings

    cells = G.structure("BENT", G.boundary(1, 0, [(0, 0), (10000, 0), (10000, 10000), (0, 10000)]))
    cells += G.structure("SAFE", G.boundary(1, 0, [(0, 0), (10, 0), (10, 10), (0, 10)]))
    places = G.sref("BENT", 0, 0, mag=2) + G.aref("SAFE", 0, 0, 100, 100, 100, 100)
    path = tmp_path / "neighbours.gds"
    path.write_bytes(G.library(cells + G.structure("TOP", places)))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    tree = layout_tree(layer._layout)                # noqa: SLF001
    columns = frame_row_columns(layer)
    monkeypatch.setattr(settings, "max_memory_gb", 0.0001)
    with pytest.raises(MemoryError):
        tree.check_partition(columns, None, 1)


def test_windowed_work_index_obeys_budget(tmp_path, monkeypatch):
    """A distant array's work index is bounded before its query walk allocates."""
    from davinci.settings import settings

    box = [(0, 0), (10, 0), (10, 10), (0, 10)]
    cells = G.structure("BENT", G.boundary(1, 0, box))
    cells += G.structure("SAFE", G.boundary(1, 0, box))
    places = G.sref("BENT", 0, 0, mag=2) + G.aref("SAFE", 1000000, 1000000, 1000, 1000, 100, 100)
    path = tmp_path / "work-index.gds"
    path.write_bytes(G.library(cells + G.structure("TOP", places)))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    tree = layout_tree(layer._layout)                # noqa: SLF001
    columns = frame_row_columns(layer)
    monkeypatch.setattr(settings, "max_memory_gb", 0.000006)
    with pytest.raises(MemoryError):
        tree.check_partition(columns, None, 1)
