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
"""The DEEP edge surface against the flat route, exactly.

Every gate here compares the deep answer's PROJECTION to the flat
route's own answer computed on a flat twin of the same rows -- never a
route against itself. Raw derivations (``to_edges``, the filters, the
segment commands) compare DIRECTION INCLUDED; the winding merge and
the booleans compare direction-canonicalised, because the merged
direction is the carrier-line convention of whatever frame the scan
ran in, and the flat scan
picks its convention after projecting where the deep scan picks it
before.
"""

import numpy as np
import pytest


def _flat_twin(layer):
    """The same rows as a FLAT generated layer, for the oracle side."""
    fl = layer.flatten()
    return type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes).astype(np.int64))


def _edge_set(layer):
    """Every edge as a ``(x1, y1, x2, y2)`` tuple, sorted."""
    arr = layer.edge_array
    return sorted((int(arr.x1[i]), int(arr.y1[i]),
                   int(arr.x2[i]), int(arr.y2[i]))
                  for i in range(int(layer.size)))


def _rows(layer):
    """An edge layer's rows in the top frame, whatever form it took:
    projected per image for a deep owner, as they are for a flat one."""
    return _projected(layer) if layer._deep_rows else _edge_set(layer)  # noqa: SLF001


def _projected(layer):
    """A deep edge layer's rows expanded per image, as sorted tuples.

    The transform maps both endpoints and SWAPS them under a mirror:
    the flat route's own ``flatten`` restores the store's winding
    after projecting (a mirror reverses the traversal), so a raw
    edge's mirrored image is the transformed edge reversed -- the
    projection the report export makes, read back here through it
    (``hiercorpus.compare.marker_rows``: every image in the top frame,
    duplicates kept, integer dbu).
    """
    from hiercorpus.compare import marker_rows

    return sorted(marker_rows(layer, properties=False))


def _canon(tuples):
    """Direction-blind form: each edge keyed from its lesser endpoint."""
    return sorted(t if (t[0], t[1]) <= (t[2], t[3])
                  else (t[2], t[3], t[0], t[1]) for t in tuples)


def _deep_pair(opened, name, lay, dt=0):
    """One deep layer and its flat twin, or a skip if the fixture moved."""
    layout = opened(name)
    layer = layout.read_layer(lay, dt)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    return layer, _flat_twin(layer)


@pytest.mark.parametrize("name,lay", [("edgemix", 5), ("promo", 5),
                                      ("skiplev", 5), ("twintop", 5)])
def test_to_edges_is_the_merged_boundaries_projected(opened, name, lay):
    """A deep receiver's edges are its MERGED polygons' boundaries.

    The merged owner keeps its rows in their cells, and the boundary is
    taken over the flat projection -- a deep edge owner built from a
    merged owner answered a spacing check wrongly -- so the answer is
    the flat command's own to the byte, direction included."""
    kw = {"top_cell": "WTOP"} if name == "twintop" else {}
    layout = opened(name, **kw)
    layer = layout.read_layer(lay, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    deep = layer.to_edges()
    assert deep.lay_type == "edge"
    flat = _flat_twin(layer).to_edges()
    got = _rows(deep)
    assert got == _edge_set(flat)
    assert len(got) > 0


def test_with_length_selects_the_flat_rows(opened):
    """Length is placement-invariant, so the selection commutes."""
    layer, twin = _deep_pair(opened, "edgemix", 5)
    deep = layer.to_edges().with_length(1.0, None)
    flat = twin.to_edges().with_length(1.0, None)
    assert deep.is_ref
    assert _projected(deep) == _edge_set(flat)
    assert int(flat.size) > 0
    # and the window's other side agrees too
    deep2 = layer.to_edges().without_length(1.0, None)
    flat2 = twin.to_edges().without_length(1.0, None)
    assert _projected(deep2) == _edge_set(flat2)


def test_with_angle_answers_where_every_image_agrees(opened):
    """The per-class kernel matches the flat filter on agreeing rows.

    promo's placements are identity/R180/mirror per cell (and the AREF
    cell wholly R90), so every row's images share one undirected-angle
    verdict and the deep filter answers them all."""
    layer, twin = _deep_pair(opened, "promo", 5)
    deep = layer.to_edges().with_angle(0)
    flat = twin.to_edges().with_angle(0)
    assert _projected(deep) == _edge_set(flat)
    assert int(flat.size) > 0
    deep2 = layer.to_edges().without_angle(45)
    flat2 = twin.to_edges().without_angle(45)
    assert _projected(deep2) == _edge_set(flat2)


def _klayout_deep_centers(path, layer, datatype, length_um, fraction):
    """KLayout's own DEEP ``centers`` over the fixture, flattened to a
    set of edges -- the second oracle, asked directly."""
    from klayout import db

    kl = db.Layout()
    kl.read(path)
    top = kl.top_cell()
    dss = db.DeepShapeStore()
    region = db.Region(top.begin_shapes_rec(kl.find_layer(layer, datatype)),
                       dss)
    region.merged_semantics = False
    edges = region.edges()
    edges.merged_semantics = False
    got = edges.centers(int(round(length_um / kl.dbu)), fraction)
    return set((e.p1.x, e.p1.y, e.p2.x, e.p2.y) for e in got.each())


@pytest.mark.parametrize("lay,length,fraction", [
    (6, 0.0, 0.95), (6, 0.0, 0.475), (5, 0.05, 0.0), (5, 0.0, 0.5),
    (6, 0.1, 0.5)])
def test_a_half_dbu_tie_rounds_in_the_frame(opened, layouts, lay,
                                            length, fraction):
    """edgemix's odd lengths put ``centers`` endpoints on exact halves.
    Away-from-zero rounding follows the SIGN of the coordinate, so the
    frame's answer and the top frame's differ by one dbu for an image
    that flips the sign (R180, mirror) -- and KLayout DEEP rounds IN
    THE FRAME. Asked directly here (0.30.9 DeepShapeStore over the same
    fixture): the deep route equals KLayout deep edge for edge, tie
    rows included; the flat route is the one that differs on them.

    The C++ route keeps such a read's edges in their cells' frames when
    its copies are isolated and some mirror (``to_edges`` of a certified
    receiver), so it rounds the tie in the frame too, exactly."""
    layer, _twin = _deep_pair(opened, "edgemix", lay)
    deep = layer.to_edges().centers(length, fraction)
    want = _klayout_deep_centers(layouts["edgemix"], lay, 0, length,
                                 fraction)
    assert set(_projected(deep)) == want
    assert len(want) > 0


@pytest.mark.parametrize("name,lay,top", [
    ("edgemix", 5, None), ("promo", 5, None), ("twintop", 5, "WTOP")])
def test_edge_merged_agrees_with_the_flat_merge(opened, name, lay, top):
    """The edge merge of a deep receiver's edges is the flat merge's.

    promo's ML cluster lands a ring exactly on itself through a mirror
    -- the anti-parallel coincident pair that exists only ACROSS
    placements -- and twintop's leaves abut across a placement seam;
    both cancel and join exactly as the flat scan does, whatever form
    the edges took. The comparison is direction-canonicalised (the
    merged direction is the carrier-line convention, recorded)."""
    kw = {"top_cell": top} if top else {}
    layout = opened(name, **kw)
    layer = layout.read_layer(lay, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    deep = layer.to_edges().merged()
    flat = _flat_twin(layer).to_edges().merged()
    assert _canon(_rows(deep)) == _canon(_edge_set(flat))
    assert int(flat.size) > 0


@pytest.mark.parametrize("op", ["and_", "not_", "or_", "xor"])
def test_edge_booleans_combine_where_the_rows_live(opened, op):
    """The two-winding scan per frame projects to the flat boolean."""
    layout = opened("promo2")
    subject = layout.read_layer(5, 0)
    other = layout.read_layer(6, 0)
    assert subject.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    de1, de2 = subject.to_edges(), other.to_edges()
    fe1 = _flat_twin(subject).to_edges()
    fe2 = _flat_twin(other).to_edges()
    deep = getattr(de1, op)(de2)
    flat = getattr(fe1, op)(fe2)
    assert _canon(_projected(deep)) == _canon(_edge_set(flat))
    if op == "and_":
        # TT abuts across the layers, so the AND is not vacuous.
        assert int(flat.size) > 0


def test_filters_chain_on_the_deep_reference(opened):
    """A select of a select stays a reference into the stored stream."""
    layer, twin = _deep_pair(opened, "promo", 5)
    deep = layer.to_edges().without_angle(45).with_length(0.05, None)
    flat = twin.to_edges().without_angle(45).with_length(0.05, None)
    assert deep.is_ref
    assert _projected(deep) == _edge_set(flat)
    assert int(flat.size) > 0


def test_a_deep_argument_to_the_clip_rides_the_walk(opened):
    """A flat edge receiver clipped by a DEEP region: either side's
    depth sends the clip deep, the region merges per frame, and the
    pieces are the flat route's own. (Before the deep clip existed the
    pre-merge refused the deep argument by name -- and before THAT it
    answered ZERO pieces, silently, on a 4-piece truth.)"""
    layout = opened("edgemix")
    deep_arg = layout.read_layer(5, 0)
    assert deep_arg.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    flat_edges = _flat_twin(deep_arg).to_edges()
    for want in ("inside_part", "outside_part"):     # loop-ok: fixed
        deep = getattr(flat_edges, want)(deep_arg)
        flat = getattr(flat_edges, want)(_flat_twin(deep_arg))
        assert _projected(deep) == _edge_set(flat), want
    # an edge on the outline is outside_part's, so that half has rows
    assert int(flat_edges.outside_part(_flat_twin(deep_arg)).size) > 0


def test_deep_edge_layers_report_their_flat_count(opened):
    """count() weighs the implicit stream by multiplicity, and the
    deep OWNER a segment command returns carries its own variants."""
    layer, twin = _deep_pair(opened, "edgemix", 5)
    e = layer.to_edges()
    assert int(e.count()) == int(twin.to_edges().size)
    c = e.centers(0, 0.5)
    assert int(c.count()) == int(twin.to_edges().size)
    assert int(c.size) == int(e.size)


def _report_items(report_mod, layout, layer, tmp_path, name, rows=None):
    """Write one layer to a fresh report and return its geometry values."""
    import re

    out = str(tmp_path / f"{name}.lyrdb")
    rep = report_mod.report(out, layout)
    rep.add_output(layer, rows=rows)
    rep.save()
    text = open(out, encoding="utf-8", errors="replace").read()
    return sorted(re.findall(r"<value>(.*?)</value>", text, re.S))


@pytest.mark.parametrize("call,canon", [
    (lambda e: e.to_edges(), False),
    (lambda e: e.to_edges().centers(0, 0.5), False),
    (lambda e: e.to_edges().merged(), True),
], ids=["to_edges", "centers", "emerged"])
def test_deep_edge_output_projects_like_the_flat_route(opened, tmp_path,
                                                       call, canon):
    """A deep edge layer written to a report lands the flat route's own
    markers -- one per placement, in the top frame -- not the stored
    edges at cell coordinates. The deep checks already project their
    markers; before this the raw edge surface wrote cell-frame edges
    (measured: three images wrote four edges where flat writes twelve)."""
    import davinci.report as report_mod

    layout = opened("edgemix")
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    deep = _report_items(report_mod, layout, call(layer), tmp_path, "d")
    flat = _report_items(report_mod, layout,
                         call(_flat_twin(layer)), tmp_path, "f")
    assert len(deep) == len(flat)
    assert len(deep) > 0
    # emerged canonicalises direction (the recorded frame convention);
    # the raw derivations are direction-exact.
    if canon:
        # emerged winds the direction in the resolution frame, so
        # compare the covered edge SET, direction folded out.
        assert set(deep) == set(flat)
    else:
        assert deep == flat


def test_a_torn_angle_window_forks_per_image(opened):
    """edgemix places EA at identity AND R90: the identity image's
    horizontals are the R90 image's verticals, so ``with_angle(0)`` is
    torn for those rows -- no row answer exists, and the deep filter
    answers the passing IMAGES in the top frame beside the rows every
    image keeps. Projected, that is the flat route's selection."""
    layer, twin = _deep_pair(opened, "edgemix", 5)
    for call in (lambda e: e.with_angle(0), lambda e: e.without_angle(0),
                 lambda e: e.with_angle(90), lambda e: e.with_angle(0, 46),
                 lambda e: e.without_angle(0).without_angle(90)):  # loop-ok: fixed
        deep = call(layer.to_edges())
        flat = call(twin.to_edges())
        assert sorted(_projected(deep)) == sorted(_edge_set(flat))
