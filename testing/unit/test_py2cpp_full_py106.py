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
"""The selection command's operand helpers against the 67173255 bodies (PY106).

``fits_int32`` (one bounding box, four scalars) and ``_raw`` (three attribute reads) are interface.
``_p3_no_copy_shares_area``, ``_whole_layer_interacting``, ``_edges_meeting``, ``Mixin._p3_region``
and ``Mixin._p3_raw_region`` are unchanged since 67173255: routing on the layer's state, one
compiled call per step. ``_p3_combined_operand`` and ``_cell_frame_edge_rows`` cast their owner,
count and edge columns natively (``_p2_registry_ids``, ``_p2_array_edge_table``) where the base
cast them in NumPy. Each is compared with its 67173255 body, copied verbatim: ``fits_int32`` on
regions inside, at and past the int32 limits and empty; ``_raw`` on every combination of its three
flags; the two changed bodies on flat and placed (turned, mirrored, arrayed) layouts at int32 and
int64, directly and through the public ``inside`` / ``not_inside`` / ``with_length`` answers with
the reference bodies patched in. ``_cell_frame_edge_rows`` answers on a merged deep edge owner:
``to_edges`` of a layout whose placements mirror or turn, no two images touching, unmagnified
(:func:`frames_layout`); on the edge-meeting fixtures it declines, as its base did.
"""
from collections import Counter
from types import SimpleNamespace

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cppops, _kernel, _port_p3_cmds as p3

import test_wave_vtx_edge_meet as meet

pytestmark = pytest.mark.host

_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


def ref_fits_int32(region):
    """``fits_int32`` at 67173255, verbatim."""
    box = region.bbox()
    return box is None or (min(box) >= _INT32_MIN and max(box) <= _INT32_MAX)


def ref_raw(layer):
    """``_raw`` at 67173255, verbatim."""
    return bool(object.__getattribute__(layer, "_raw")) or any(
        object.__getattribute__(layer, name) is not None
        for name in ("_props", "_net"))  # loop-ok: two


def ref_p3_combined_operand(source, argument, plan):
    """``_p3_combined_operand`` at 67173255, verbatim."""
    import numpy as np
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer
    from davinci._native_builders import host_attributed_rows

    mine, theirs = host_attributed_rows(source, plan), host_attributed_rows(argument, plan)
    if mine is None or theirs is None:
        return None
    join = _kernel.port_p2_join_column
    counts = join(mine[2], theirs[2])
    owners = np.asarray(join(mine[3], theirs[3])).astype(np.uint32, copy=False)
    return Layer.from_vertices(
        source.layer, source.datatype,
        join(mine[0], theirs[0]), join(mine[1], theirs[1]), counts,
        polygon_array=PolygonArray(owners, np.asarray(counts).astype(np.uint32, copy=False)),
        layout=source._layout)


def ref_cell_frame_edge_rows(layer):
    """``_cell_frame_edge_rows`` at 67173255, verbatim."""
    from davinci.cpproute import _host, _key, _set_slot
    from davinci.layer import edges_known_merged
    from davinci.placement import host_plan

    if _set_slot(layer, "_edge_variants") is None:
        return None
    if p3.kind(layer) != "edge" or layer._layout is None or layer.is_ref:
        return None
    if (not edges_known_merged(layer)
            or not _kernel.port_p1_unmagnified(host_plan(layer._layout)["ct_mag"])):
        return None
    ea = layer.edge_array
    rows = _kernel.port_p2_edge_columns(*(_host(c) for c in (ea.x1, ea.y1, ea.x2, ea.y2)))
    return _kernel.Edges.from_rows(_key(layer), rows)


def region_of(x, y, sizes):
    return _kernel.Region.from_rings(1 << 16, np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64),
                                     np.asarray(sizes, dtype=np.int64))


@pytest.mark.parametrize("lo,hi", [(0, 10), (_INT32_MIN, _INT32_MAX), (_INT32_MIN - 1, 0), (0, _INT32_MAX + 1),
                                   (-(2**40), 2**40)])
def test_fits_int32_matches_the_reference(lo, hi):
    region = region_of([lo, lo, hi, hi], [lo, hi, hi, lo], [4])
    assert _cppops.fits_int32(region) is ref_fits_int32(region)
    empty = region_of([], [], [])
    assert _cppops.fits_int32(empty) is ref_fits_int32(empty) is True


@pytest.mark.parametrize("raw", [False, True, 0, 1])
@pytest.mark.parametrize("props", [None, object()])
@pytest.mark.parametrize("net", [None, np.zeros(1, dtype=np.int64)])
def test_raw_matches_the_reference(raw, props, net):
    layer = SimpleNamespace(_raw=raw, _props=props, _net=net)
    assert _cppops._raw(layer) == ref_raw(layer)


def listed(layer):
    """A layer's answer as sorted vertex or edge tuples."""
    flat = layer.as_flat()
    if flat._lay_type.removesuffix("_ref") == "edge":
        arr = flat.edge_array
        return sorted(zip(*(np.asarray(getattr(arr, k)).tolist() for k in ("x1", "y1", "x2", "y2"))))
    x, y, sizes, _offsets = flat._host_row_vertices()
    out, at = [], 0
    for n in np.asarray(sizes).tolist():  # loop-ok: the answer's rows
        out.append(tuple(zip(np.asarray(x)[at:at + n].tolist(), np.asarray(y)[at:at + n].tolist())))
        at += n
    return sorted(out)


def answers(path):
    layout = davinci.Layout(str(path))
    receiver, argument = layout.read_layer(1, 0), layout.read_layer(3, 0)
    edges = receiver.to_edges()
    return {"inside": listed(receiver.inside(argument)), "not_inside": listed(receiver.not_inside(argument)),
            "with_length": listed(edges.with_length(0.05, 0.1)),
            "without_length": listed(edges.without_length(0.05, 0.1))}


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("width", [32, 64])
def test_the_public_answers_match_with_the_reference_bodies(tmp_path, monkeypatch, deep, width):
    path, _klayout, _top = meet._write(tmp_path, deep, width)
    answered = Counter()

    def counted(name):
        real = getattr(p3, name)

        def call(*args, **kwargs):
            got = real(*args, **kwargs)
            answered[name] += got is not None
            return got
        return call
    with monkeypatch.context() as patch:
        for name in ("_p3_combined_operand", "_cell_frame_edge_rows"):  # loop-ok: two
            patch.setattr(p3, name, counted(name))
        got = answers(path)
    with monkeypatch.context() as patch:
        patch.setattr(p3, "_p3_combined_operand", ref_p3_combined_operand)
        patch.setattr(p3, "_cell_frame_edge_rows", ref_cell_frame_edge_rows)
        want = answers(path)
    assert got == want
    assert got["inside"] or got["not_inside"]
    # the bodies are asked (each answers or declines, as its base did); their native answers are
    # compared directly below
    assert set(answered) <= {"_p3_combined_operand", "_cell_frame_edge_rows"}


def frames_layout(tmp_path, width):
    """One LEAF (a box and an L, apart) placed plain, mirrored, turned, and as a mirrored 2 x 2 array.

    Eight images. No two share a point and nothing is magnified, so ``to_edges`` answers each stored row's
    edges in its own cell's frame: a merged deep edge owner. ``width`` 64 writes OASIS with a far
    box on 99/0, so the run's coordinates are int64.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("LEAF")
    shapes = leaf.shapes(layout.layer(1, 0))
    shapes.insert(kdb.Box(0, 0, 400, 200))
    shapes.insert(kdb.Polygon([kdb.Point(*p) for p in
                               ((600, 0), (600, 500), (700, 500), (700, 100), (1000, 100), (1000, 0))]))
    for trans in (kdb.ICplxTrans(1, 0, False, 0, 0), kdb.ICplxTrans(1, 0, True, 0, 3000),  # loop-ok: four
                  kdb.ICplxTrans(1, 90, True, 4000, 0), kdb.ICplxTrans(1, 270, False, 8000, 3000)):
        top.insert(kdb.CellInstArray(leaf.cell_index(), trans))
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(1, 180, True, 14000, 0),
                                 kdb.Vector(3000, 0), kdb.Vector(0, 3000), 2, 2))
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / ("frames.oas" if width == 64 else "frames.gds")
    layout.write(str(path))
    return path


def framed_edges(path):
    """``to_edges`` of the frames layout's 1/0: the cell-frame answer."""
    return davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0).to_edges()


def lengths(edges):
    """The public length windows of an edge layer (bounds inclusive below, exclusive above), listed placed.

    The answers are deep edge rows in their cells' frames, which ``as_flat`` refuses; each is
    listed through the report's projected markers (``hiercorpus.compare.marker_rows``).
    """
    from hiercorpus.compare import marker_rows

    got = {"with 0.25-0.45": edges.with_length(0.25, 0.45),
           "without 0.25-0.45": edges.without_length(0.25, 0.45),
           "with 0.1-0.25": edges.with_length(0.1, 0.25)}
    return {name: sorted(marker_rows(layer, properties=False)) for name, layer in got.items()}  # loop-ok: three


@pytest.mark.parametrize("width", [32, 64])
def test_the_cell_frame_edge_rows_answer_as_the_reference(tmp_path, monkeypatch, width):
    """A merged deep edge owner: the answering path, directly and through the public length windows."""
    path = frames_layout(tmp_path, width)
    edges = framed_edges(path)
    # the case under test: the cell-frame owner holds the 10 stored edges, not 8 placed copies of them
    assert getattr(edges, "_edge_variants", None) is not None and edges.size == 10
    assert np.asarray(edges.edge_array.x1).dtype == (np.int32 if width == 32 else np.int64)
    got, want = p3._cell_frame_edge_rows(edges), ref_cell_frame_edge_rows(edges)
    assert got is not None and want is not None  # both answer: the comparison cannot pass vacuously
    assert np.asarray(got.rows()).tolist() == np.asarray(want.rows()).tolist()
    assert got.count() == want.count() == 10
    answered = Counter()
    real = p3._cell_frame_edge_rows

    def counted(layer):
        out = real(layer)
        answered["native"] += out is not None
        return out
    with monkeypatch.context() as patch:
        patch.setattr(p3, "_cell_frame_edge_rows", counted)
        mine = lengths(framed_edges(path))
    with monkeypatch.context() as patch:
        patch.setattr(p3, "_cell_frame_edge_rows", ref_cell_frame_edge_rows)
        theirs = lengths(framed_edges(path))
    assert answered["native"] == 3  # every window measured the stored rows
    assert mine == theirs
    # eight images; per image 5 edges of length 0.4 or 0.3 in the first window, 4 of 0.1 or 0.2 in the last
    assert len(mine["with 0.25-0.45"]) == 8 * 5 and len(mine["without 0.25-0.45"]) == 8 * 5
    assert len(mine["with 0.1-0.25"]) == 8 * 4


@pytest.mark.parametrize("width", [32, 64])
def test_the_changed_bodies_match_the_reference_directly(tmp_path, width):
    from davinci.cpproute import CppLayer
    from davinci.placement import host_plan

    path, _klayout, _top = meet._write(tmp_path, True, width)
    layout = davinci.Layout(str(path))
    receiver, argument = layout.read_layer(1, 0), layout.read_layer(3, 0)
    plan = host_plan(receiver._layout)
    source, other = CppLayer.adopt(receiver), CppLayer.adopt(argument)
    got = p3._p3_combined_operand(source, other, plan)
    want = ref_p3_combined_operand(source, other, plan)
    assert (got is None) == (want is None)
    assert want is not None  # the placed fixture has per-row attribution on both layers
    if want is not None:
        for a, b in zip(got._host_row_vertices()[:3], want._host_row_vertices()[:3]):  # loop-ok: three columns
            a, b = np.asarray(a), np.asarray(b)
            assert a.dtype == b.dtype and a.tolist() == b.tolist()
        for name in ("cell_trans_id", "vertex_count"):  # loop-ok: two columns
            a = np.asarray(getattr(got.polygon_array, name))
            b = np.asarray(getattr(want.polygon_array, name))
            assert a.dtype == b.dtype and a.tolist() == b.tolist(), name
    edges = receiver.to_edges()
    got, want = p3._cell_frame_edge_rows(edges), ref_cell_frame_edge_rows(edges)
    assert (got is None) == (want is None)
    if want is not None:
        assert got.rows().tolist() == want.rows().tolist()
