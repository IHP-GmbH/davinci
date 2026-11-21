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
"""Native deep scalars agree with the flat rows.

The deep answer is the placement tree's own reduction of the stored rows
(``PlacementTree.scalar_reduce``, :func:`_native_deep_scalar`); the flat one
is the C++ route's reduction of the projected rows as they are, unmerged
(:func:`_reduced`).
"""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import _gdsgen as G
import davinci
from davinci import flatness
from davinci.layer import Layer
from davinci.placement import _stored_rings, layout_tree
from davinci.results import Box, ScaledInteger
from davinci.settings import settings

RECT = [(-100, -50), (100, -50), (100, 50), (-100, 50)]
ODD = [(0, 0), (1, 0), (0, 3)]
OPS = ("bbox", "is_empty", "area", "perimeter")


def _native_deep_scalar(layer, op):
    """The placement tree's reduction of a layer's stored rows, wrapped as the commands answer.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon owner with identity-owned stored rows.
    op : str
        One of :data:`OPS`.

    Returns
    -------
    Box or ScaledInteger or bool
        The tree's answer with the receiver's source, dbu and coordinate
        width. O(stored vertices); no projection.
    """
    layer._at_run_width()
    got = layout_tree(layer._layout).scalar_reduce(*_stored_rings(layer), op)
    if op == "is_empty":
        return got
    if op == "bbox":
        width = 64 if layer.coord_dtype.name == "int64" else 32
        return Box(got, layer._dbu(), width, source=(layer._layout, layer.layer, layer.datatype))
    return ScaledInteger(got, 2 if op == "area" else 1, layer._dbu())


def _reduced(layer, op):
    """The C++ route's reduction of a layer's rows as they are (raw, never merged).

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer; it is made raw.
    op : str
        One of :data:`OPS`.

    Returns
    -------
    Box or ScaledInteger or bool
        What ``bbox`` / ``is_empty()`` / ``area()`` / ``perimeter()`` answer.
    """
    layer._raw = True
    if op == "bbox":
        return layer.bbox
    return getattr(layer, op)()


@pytest.fixture(autouse=True)
def _force_deep(monkeypatch):
    """Route reused layers down the deep scalar branch, O(1) state.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the routing threshold after each small-layout test.
    """
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.9)


def _open(tmp_path, kind="quarter", wide=False):
    """Write/open a small GDS; inputs choose transforms and coordinate width.

    Returns
    -------
    davinci.Layout
        TOP selected explicitly so unplaced cells remain in the store.

    Notes
    -----
    Fixed-size fixture, O(1) work/memory. A wide stroked path on a spare
    layer promotes the run without changing the measured layer's rows.
    """
    leaf = G.structure("LEAF", G.boundary(1, 0, ODD if kind == "odd" else RECT))
    mid = G.structure("MID", G.sref("LEAF", 400, 200, reflect=True)
                      + G.aref("LEAF", -1000, 0, 2, 3, 300, 200,
                               angle=90.0, reflect=True))
    if kind == "fractional":
        places = G.sref("LEAF", 0, 0, mag=1.2) + G.sref("LEAF", 1000, 0)
    elif kind == "nested_mag":
        places = G.sref("MID", 0, 0, mag=2.0) + G.sref("MID", 5000, 0, mag=1.2)
    elif kind == "skew":
        places = G.sref("MID", 100, 200, angle=45.0) + G.sref("LEAF", 0, 0)
    elif kind == "odd":
        places = G.sref("LEAF", 0, 0, mag=2.0) + G.sref("LEAF", 100, 0, mag=3.0)
    else:
        places = b"".join(G.sref("MID", k * 5000, 0, angle=angle, reflect=mirror)
                          for k, (angle, mirror) in enumerate(
                              [(0., False), (90., False), (180., True), (270., True)]))
    places += G.sref("EMPTY", 0, 0)
    if wide:
        places += G.path(99, 0, [(2_000_000_000, 0), (2_000_000_000, 10)], 2_000_000_000)
    dead = G.structure("DEAD", G.boundary(2, 0, RECT))
    path = tmp_path / "scalars.gds"
    path.write_bytes(G.library(leaf + mid + dead + G.structure("EMPTY", b"")
                               + G.structure("TOP", places)))
    layout = davinci.Layout(str(path), top_cell="TOP")
    if wide:
        layout.read_layer(99, 0)
    assert layout.core.coord_width == ("int64" if wide else "int32")
    return layout


def _flat(layer):
    """Project a small layer once to an independent flat owner, O(flat vertices).

    Parameters
    ----------
    layer : davinci.layer.Layer
        Deep owner with reachable rows.

    Returns
    -------
    davinci.layer.Layer
        Generated flat rows retaining the layout's dbu.
    """
    projected = layer.flatten()
    flat = Layer.from_vertices(layer.layer, layer.datatype, projected.x,
                               projected.y, projected.sizes, layout=layer._layout)
    flat._register(layer._layout.store, is_original=False)
    return flat


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("kind", ["quarter", "odd", "fractional", "nested_mag", "skew"])
@pytest.mark.parametrize("op", OPS)
def test_native_tensor_and_flat_agree(tmp_path, kind, wide, op):
    """All carriers match exactly, using fixed small layouts and one projection.

    Parameters
    ----------
    tmp_path, kind, wide, op
        Fixture directory, placement case, run width and reduction name.
    """
    layer = _open(tmp_path, kind, wide).read_layer(1, 0)
    layer._raw = True  # Reduce the owner's rows without requesting a merge.
    assert flatness.route(layer, deep=True) == "deep"
    native = _native_deep_scalar(layer, op)
    flat = _reduced(_flat(layer), op)
    assert native == flat
    assert _reduced(layer, op) == native
    if op == "bbox":
        assert native.coord_width == (64 if wide else 32)
        assert native._source == (layer._layout, 1, 0)
    elif op != "is_empty":
        assert native.value == flat.value
        assert native.dbu == flat.dbu


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("layer_number", [2, 3], ids=["unplaced", "empty"])
@pytest.mark.parametrize("op", OPS)
def test_unplaced_and_empty_rows(tmp_path, layer_number, op, wide):
    """Zero multiplicity rows contribute nothing, O(stored vertices) at most.

    Parameters
    ----------
    tmp_path, layer_number, op, wide
        Fixture directory, unplaced/absent layer, operation and run width.
    """
    layer = _open(tmp_path, wide=wide).read_layer(layer_number, 0)
    native = _native_deep_scalar(layer, op)
    empty = Layer.from_vertices(layer_number, 0, np.array([], layer.coord_dtype),
                                np.array([], layer.coord_dtype), np.array([], np.int64),
                                layout=layer._layout)
    empty._register(layer._layout.store, is_original=False)
    assert native == _reduced(empty, op)


@pytest.mark.parametrize("op", OPS)
def test_native_rejects_invalid_windows(tmp_path, op):
    """The binding refuses an out-of-range row before reading, O(rows) validation.

    Parameters
    ----------
    tmp_path, op
        Small-layout directory and operation.
    """
    layer = _open(tmp_path).read_layer(1, 0)
    x, y, start, size, owner = _stored_rings(layer)
    with pytest.raises(ValueError, match="window"):
        layout_tree(layer._layout).scalar_reduce(x, y, start + len(x), size, owner, op)


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("kind", ["quarter", "odd", "fractional", "nested_mag", "skew"])
def test_default_deep_scalars_never_import_torch(tmp_path, kind, wide):
    """A fresh process blocks torch imports before opening each small layout.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the fixture and subprocess script; fixed small memory use.
    """
    _open(tmp_path, kind, wide)
    script = textwrap.dedent('''        import importlib.abc
        import sys
        class BlockTorch(importlib.abc.MetaPathFinder):
            # Refuse any torch import; inputs are module names, O(1), no state.
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise AssertionError("torch import attempted: " + fullname)
        sys.meta_path.insert(0, BlockTorch())
        import davinci
        from davinci import flatness
        from davinci.settings import settings
        settings.flat_ratio_force_flattening = 0.9
        layout = davinci.Layout(sys.argv[1], top_cell="TOP")
        if sys.argv[2] == "True":
            layout.read_layer(99, 0)
        layer = layout.read_layer(1, 0)
        layer._raw = True  # Exercise the polygon OWNER's scalar path.
        assert flatness.route(layer, deep=True) == "deep"
        assert not layer.bbox.empty
        assert not layer.is_empty()
        assert layer.area().value > 0
        assert layer.perimeter().value > 0
        assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
        print("deep scalars: no torch imported")
    ''')
    env = dict(os.environ, PYTHONPATH=str(Path(davinci.__file__).resolve().parent.parent),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path / "scalars.gds"), str(wide)],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no torch imported" in result.stdout


@pytest.mark.parametrize("count", [7, 15, 16, 31, 32, 100, 255, 256, 257, 1000])
def test_fractional_sum_preserves_tensor_addition_order(tmp_path, count):
    """Exercise scalar/vector tails and cascades using at most 4,000 vertices.

    Parameters
    ----------
    tmp_path, count
        Fixture directory and stored ring count; O(count) fixture storage.

    Notes
    -----
    The retained floating sum differs from the exact flat total at 255
    and 1,000 rows. Preserve that arithmetic instead of silently
    changing the answer when moving it to native code.
    """
    shapes = b""
    for row in range(count):
        width, height = 5 * (2_000_000 + 3 * row), 5 * (2_000_000 + 7 * row)
        shapes += G.boundary(1, 0, [(0, 0), (width, 0), (width, height), (0, height)])
    path = tmp_path / "weighted.gds"
    path.write_bytes(G.library(G.structure("LEAF", shapes) + G.structure(
        "TOP", G.sref("LEAF", 0, 0, mag=1.2) + G.sref("LEAF", 0, 0, mag=1.2))))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    native = _native_deep_scalar(layer, "area")
    flat = _reduced(_flat(layer), "area")
    if count in (255, 1000):
        assert flat.value == {255: 73_486_642_707_918_360,
                              1000: 288_719_783_244_252_000}[count]
    else:
        assert native == flat


@pytest.mark.parametrize("op", OPS)
def test_fractional_rounding_keeps_the_existing_deep_contract(tmp_path, op):
    """Record the deep/flat distinction for two tiny 1.2x images.

    Parameters
    ----------
    tmp_path, op
        Small GDS directory and reduction name; fixed work/memory.

    Notes
    -----
    Deep bbox rounds corners outward; projected vertices round to nearest.
    Deep area/perimeter weight stored integer measures and round the total.
    Those existing definitions cannot equal projection in every case.
    """
    path = tmp_path / "rounding.gds"
    path.write_bytes(G.library(G.structure("LEAF", G.boundary(
        1, 0, [(1, 0), (2, 0), (2, 1), (1, 1)])) + G.structure(
            "TOP", G.sref("LEAF", 0, 0, mag=1.2) + G.sref("LEAF", 0, 0, mag=1.2))))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    native = _native_deep_scalar(layer, op)
    flat = _reduced(_flat(layer), op)
    if op == "bbox":
        assert native.record()["coords_dbu"] == ["1", "0", "3", "2"]
        assert flat.record()["coords_dbu"] == ["1", "0", "2", "1"]
    elif op == "is_empty":
        assert native is flat is False
    else:
        assert (native.value, flat.value) == ((3, 2) if op == "area" else (10, 8))


@pytest.mark.parametrize("op", OPS)
def test_keyhole_boundary_cancels_its_retraced_cut(tmp_path, op):
    """Measure two placed keyhole rows, including the inner boundary once.

    Parameters
    ----------
    tmp_path, op
        Fixture directory and reduction, fixed work/memory.
    """
    ring = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0), (2, 2),
            (2, 8), (8, 8), (8, 2), (2, 2), (0, 0)]
    path = tmp_path / "keyhole.gds"
    path.write_bytes(G.library(G.structure("LEAF", G.boundary(1, 0, ring)) + G.structure(
        "TOP", G.sref("LEAF", 0, 0) + G.sref("LEAF", 30, 0, reflect=True))))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    native = _native_deep_scalar(layer, op)
    assert native == _reduced(_flat(layer), op)


def test_large_exact_area_keeps_the_odd_image_deficit(tmp_path):
    """Whole weights retain integer bits above 2^53 before the odd deficit.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds one three-vertex row and two placements, fixed work/memory.
    """
    path = tmp_path / "integer.gds"
    path.write_bytes(G.library(G.structure("LEAF", G.boundary(
        1, 0, [(0, 0), (50_000_001, 0), (0, 30_000_001)])) + G.structure(
            "TOP", G.sref("LEAF", 0, 0, mag=2.0) + G.sref("LEAF", 0, 0, mag=3.0))))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    native = _native_deep_scalar(layer, "area")
    assert native.value == 9_750_000_520_000_006
    assert native == _reduced(_flat(layer), "area")


def test_wide_area_guard_runs_before_forming_products(tmp_path):
    """Refuse a full-width row before even int128 cross products could overflow.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds a promoted small layout; three synthetic coordinates, O(1) memory.
    """
    layer = _open(tmp_path, wide=True).read_layer(1, 0)
    tree = layout_tree(layer._layout)
    owner = layer.polygon_array.cell_trans_id[:1]
    x = np.array([-(1 << 63), (1 << 63) - 1, (1 << 63) - 1], np.int64)
    y = np.array([0, -(1 << 63), (1 << 63) - 1], np.int64)
    with pytest.raises(OverflowError, match="shoelace budget"):
        tree.scalar_reduce(x, y, [0], [3], owner, "area")


def test_fractional_total_retains_the_oracles_unbounded_integer(tmp_path):
    """Native rounding returns one integer even when the float total exceeds int64.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds 100 stored squares and two placements, 400 stored vertices.
    """
    square = G.boundary(1, 0, [(0, 0), (200_000_000, 0),
                               (200_000_000, 200_000_000), (0, 200_000_000)])
    path = tmp_path / "large_fractional.gds"
    path.write_bytes(G.library(G.structure("LEAF", square * 100) + G.structure(
        "TOP", G.sref("LEAF", 0, 0, mag=1.2) + G.sref("LEAF", 0, 0, mag=1.2))))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    native = _native_deep_scalar(layer, "area")
    assert isinstance(native.value, int) and native.value > (1 << 63) - 1
    with pytest.raises(OverflowError):
        _reduced(_flat(layer), "area")
