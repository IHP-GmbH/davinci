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
"""Deep net extraction against the flat netter, collapsed to stored rows.

A deep ``nets`` names STORED rows -- one net id each -- while the flat
netter names FLAT rows, one per placement. The two are compared at the
granularity they share: the CONNECTIVITY RELATION over stored rows. Two
stored rows are one net in the deep answer iff, in the flat projection,
every image of the one is in a flat net with the corresponding image of
the other (torn rows are refused, so all images agree). The oracle
flattens the design, runs the flat netter, maps each flat row back to
its stored row, and closes the relation -- then asserts the deep
partition equals it.
"""

import numpy as np
import pytest

import davinci


def _flat_design(sources, tmp_path):
    """A one-cell design flattened from already-read layers.

    Returns the new Layout and, per registered layer, the stored-row
    index each of its flat rows came from -- so a flat net can be
    collapsed back to the stored rows it joins.
    """
    import _gdsgen as G

    from davinci.placement import host_cell_counts

    elems = []
    stored_of = {}
    for lay, dt, src in sources:
        # per flat row, which stored row it is an image of: the flatten
        # emits per image then per stored row in ascending order, so
        # replay that here from the multiplicity of each row's cell.
        var = np.asarray(src.polygon_array.cell_trans_id, dtype="int64")
        cell_of, per_cell = host_cell_counts(src._layout, var)   # noqa: SLF001
        mult = per_cell[cell_of[var]]
        fl = src.flatten()
        x = np.asarray(fl.x)
        y = np.asarray(fl.y)
        sizes = np.asarray(fl.sizes)
        off = 0
        rows = []
        for r, m in enumerate(mult.tolist()):
            for _ in range(int(m)):
                rows.append(r)
        stored_of[lay] = rows
        for s in sizes:
            pts = [(int(x[off + i]), int(y[off + i]))
                   for i in range(int(s))]
            elems.append(G.boundary(lay, dt, pts))
            off += int(s)
    path = str(tmp_path / "flat_oracle.gds")
    with open(path, "wb") as fh:
        fh.write(G.library(G.structure("FL", b"".join(elems))))
    return davinci.Layout(path), stored_of


def _relation(pairs):
    """The transitive closure of a set of same-net stored-row pairs."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        parent[find(a)] = find(b)
    return find


def _deep_relation(conn, keyed):
    """Which stored rows share a deep net, as a ``same(a, b)`` closure."""
    pairs = []
    by_net = {}
    for key, layer in keyed.items():
        for r, v in enumerate(conn.nets(layer).net_ids.tolist()):
            by_net.setdefault(int(v), []).append((key, r))
    for members in by_net.values():
        for other in members[1:]:
            pairs.append((members[0], other))
    return _relation(pairs), {(key, r)
                              for key, layer in keyed.items()
                              for r in range(int(layer.size))}


def _flat_relation(fconn, keyed_flat, stored_of):
    """The flat netter's relation, collapsed to (key, stored row)."""
    pairs = []
    by_net = {}
    for key, layer in keyed_flat.items():
        rows = stored_of[key]
        for fr, v in enumerate(fconn.nets(layer).net_ids.tolist()):
            by_net.setdefault(int(v), []).append((key, rows[fr]))
    for members in by_net.values():
        for other in members[1:]:
            pairs.append((members[0], other))
    return _relation(pairs)


@pytest.fixture
def stack(opened, tmp_path):
    """The deepnets fixture, its connectivity, and the flat oracle.

    Layers M/V/T on 1,2,3-0 are the vertical stack (V bridges M and T);
    the flat oracle is the same design flattened and netted flat.
    """
    layout = opened("deepnets")
    keyed = {i: layout.read_layer(i, 0) for i in (1, 2, 3)}
    assert all(v.flatness_ratio <= 0.9 for v in keyed.values()), \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(keyed[1], keyed[2])
    conn.connect(keyed[2], keyed[3])
    flat_layout, stored_of = _flat_design(
        [(1, 0, keyed[1]), (2, 0, keyed[2]), (3, 0, keyed[3])], tmp_path)
    keyed_flat = {i: flat_layout.read_layer(i, 0) for i in (1, 2, 3)}
    fconn = flat_layout.connectivity()
    fconn.connect(keyed_flat[1], keyed_flat[2])
    fconn.connect(keyed_flat[2], keyed_flat[3])
    return conn, keyed, fconn, keyed_flat, stored_of


def test_the_deep_partition_matches_the_flat_netter(stack):
    """Every pair of stored rows agrees deep and flat."""
    conn, keyed, fconn, keyed_flat, stored_of = stack
    deep_same, universe = _deep_relation(conn, {1: keyed[1], 2: keyed[2],
                                                3: keyed[3]})
    flat_same = _flat_relation(fconn, keyed_flat, stored_of)
    nodes = sorted(universe)
    for i, a in enumerate(nodes):                    # loop-ok: fixed
        for b in nodes[i + 1:]:
            assert (deep_same(a) == deep_same(b)) == \
                (flat_same(a) == flat_same(b)), (a, b)


def test_an_undeclared_touch_does_not_connect(opened):
    """A layer that merely abuts the stack, named in no connect, stays
    its own net."""
    layout = opened("deepnets")
    m = layout.read_layer(1, 0)
    v = layout.read_layer(2, 0)
    t = layout.read_layer(3, 0)
    nc = layout.read_layer(4, 0)
    assert m.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(m, v)
    conn.connect(v, t)
    conn.connect(nc, nc)
    assert set(conn.nets(nc).net_ids.tolist()).isdisjoint(
        conn.nets(m).net_ids.tolist())


def test_an_empty_layer_answers_without_extracting(opened):
    """``nets`` of a layer with no row is empty whatever the stack
    connects, so it must not pay for the stack's extraction -- the IHP
    deck asks for the well nets of designs that draw no well. The next
    query of a filled layer extracts as if the empty one was never
    asked."""
    layout = opened("deepnets")
    m, v = layout.read_layer(1, 0), layout.read_layer(2, 0)
    none = layout.read_layer(99, 0)
    assert int(none.size) == 0, "fixture gained a 99/0 shape"
    conn = layout.connectivity()
    conn.connect(m, v)
    conn.connect(v, none)
    got = conn.nets(none)
    assert int(got.size) == 0
    ids = np.asarray(got.net_ids)
    assert ids.size == 0 and ids.dtype == np.int64
    assert conn._labels is None, "the empty query ran the extraction"
    fresh = layout.connectivity()
    fresh.connect(m, v)
    fresh.connect(v, none)
    assert conn.nets(m).net_ids.tolist() == fresh.nets(m).net_ids.tolist()


def test_a_torn_net_forks_into_its_copies(opened, tmp_path):
    """deepnets 7/0 is one stored row placed twice; 8/0 covers only one
    image, so the row takes two nets across its placements -- no
    row-level net exists, and the answer is the FORK: the layer's
    copies, one net each, projecting to the flat netter's partition
    (two rows, two nets)."""
    layout = opened("deepnets")
    um = layout.read_layer(7, 0)
    ut = layout.read_layer(8, 0)
    assert um.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(um, ut)
    got = conn.nets(um)
    assert not got.is_ref and got._deep_rows           # noqa: SLF001
    assert got.net_ids is not None
    assert int(got.count()) == int(um.count())
    # the flat oracle: the flattened design netted flat
    flat_layout, _so = _flat_design([(7, 0, um), (8, 0, ut)], tmp_path)
    fum = flat_layout.read_layer(7, 0)
    fut = flat_layout.read_layer(8, 0)
    fconn = flat_layout.connectivity()
    fconn.connect(fum, fut)
    fnets = fconn.nets(fum).net_ids.tolist()
    # one image in the bridge's net, one alone: two distinct nets flat,
    # and the fork's copies carry two distinct ids as well
    assert len(set(fnets)) == len(set(got.net_ids.tolist())) == 2


def test_a_global_net_collapses_the_layer_deep(opened):
    """connect_global joins every shape of a layer into one net, deep
    -- a net-id relabelling after the components, so it needs no
    geometry."""
    layout = opened("deepnets")
    m = layout.read_layer(1, 0)
    v = layout.read_layer(2, 0)
    t = layout.read_layer(3, 0)
    assert m.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(m, v)
    conn.connect(v, t)
    conn.connect_global(t, "VDD")
    # M, V, T were already one net; the global does not split it
    assert conn.nets(m).net_ids.tolist() == conn.nets(t).net_ids.tolist()


def _marker_set(ep):
    a = ep.edge_pair_array
    cols = [np.asarray(getattr(a, k)).astype(np.int64).tolist() for k in
            ("a_x1", "a_y1", "a_x2", "a_y2",
             "b_x1", "b_y1", "b_x2", "b_y2")]
    return set(zip(*cols)) if cols[0] else set()


@pytest.mark.parametrize("mode", ["props_ne", "props_eq"])
def test_a_property_constrained_deep_check_matches_the_flat_one(stack,
                                                                mode):
    """The net column rides the resolution: ``nets(x).space(d,
    props_ne)`` deep is the flat netter's answer on the flattened
    design, to the marker."""
    conn, keyed, fconn, keyed_flat, _so = stack
    constraint = getattr(davinci, mode)
    deep = conn.nets(keyed[1]).space(0.6, prop_constraint=constraint)
    flat = fconn.nets(keyed_flat[1]).space(0.6, prop_constraint=constraint)
    assert _marker_set(deep) == _marker_set(flat)
    assert deep.size == flat.size


def test_a_deep_antenna_check_matches_the_flat_one(stack):
    """Per copy component, expanded per image: the violating metal
    shapes project to the flat check's own answer."""
    conn, keyed, fconn, keyed_flat, _so = stack
    deep = conn.antenna_check(keyed[1], keyed[3], 0.5)
    flat = fconn.antenna_check(keyed_flat[1], keyed_flat[3], 0.5)
    assert _rings(deep) == _rings(flat)
    deep2 = conn.antenna_check(keyed[1], keyed[3], 50.0)
    flat2 = fconn.antenna_check(keyed_flat[1], keyed_flat[3], 50.0)
    assert _rings(deep2) == _rings(flat2)


def _pairs_unordered(ep):
    """Symmetric pairs read either way round (a mirror renumbers a
    ring's edges, so the kernel's row order is not the flat route's)."""
    a = ep.edge_pair_array
    cols = [np.asarray(getattr(a, k)).astype(np.int64).tolist() for k in
            ("a_x1", "a_y1", "a_x2", "a_y2",
             "b_x1", "b_y1", "b_x2", "b_y2")]
    out = set()
    for row in zip(*cols):                            # loop-ok: fixed
        first, second = row[:4], row[4:]
        if second < first:
            first, second = second, first
        out.add(first + second)
    return out


def _netted_pair(opened, tmp_path, name, d, mode):
    """``nets(other).space(d, mode)`` deep and on the flattened design,
    with only the cross pair declared -- each layer's own touches are
    the extraction's to declare."""
    layout = opened(name)
    subject, other = layout.read_layer(5, 0), layout.read_layer(6, 0)
    assert subject.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(subject, other)
    flat_layout, _so = _flat_design(
        [(5, 0, subject), (6, 0, other)], tmp_path)
    fs, fo = flat_layout.read_layer(5, 0), flat_layout.read_layer(6, 0)
    fconn = flat_layout.connectivity()
    fconn.connect(fs, fo)
    constraint = getattr(davinci, mode)
    deep = {k: conn.nets(v).space(d, prop_constraint=constraint)
            for k, v in (("subject", subject), ("other", other))}
    flat = {k: fconn.nets(v).space(d, prop_constraint=constraint)
            for k, v in (("subject", fs), ("other", fo))}
    return deep, flat


@pytest.mark.parametrize("mode", ["props_ne", "props_eq"])
def test_two_abutting_rows_of_one_layer_are_one_net_deep(opened, tmp_path,
                                                         mode):
    """promo2's UC holds two ABUTTING rows of 6/0: one net, as the
    flat extraction declares every layer's own touches before the
    cross pairs. The deep filter once read the declared pair set alone
    and kept them two nets (dnwell's DN.2b: 20 pairs under props_ne
    the flat route holds as one net)."""
    deep, flat = _netted_pair(opened, tmp_path, "promo2", 0.7, mode)
    for k in deep:                                    # loop-ok: fixed
        assert _pairs_unordered(deep[k]) == _pairs_unordered(flat[k]), k


@pytest.mark.parametrize("mode", ["props_ne", "props_eq"])
def test_two_images_of_an_unconnected_row_are_two_nets(opened, tmp_path,
                                                       mode):
    """twins places TA three times, 5 um apart, its rows closed by
    nothing outside the cell: each image is a net of its own, and the
    space between two images is a DIFFERENT-net space. The row's one
    label named one net for all three until the check told a lifted
    image apart by its lift path."""
    deep, flat = _netted_pair(opened, tmp_path, "twins", 6.0, mode)
    for k in deep:                                    # loop-ok: fixed
        assert _pairs_unordered(deep[k]) == _pairs_unordered(flat[k]), k
    if mode == "props_ne":
        assert deep["subject"].size > 0


def _merged_netted_pair(opened, tmp_path, name, d, mode, pair=(5, 6)):
    """``nets(x).merged().space(d, mode)`` deep and on the flattened
    design, for both layers of a connected pair (``pair``: their layer
    numbers, datatype 0)."""
    layout = opened(name)
    subject, other = (layout.read_layer(n, 0) for n in pair)
    conn = layout.connectivity()
    conn.connect(subject, other)
    flat_layout, _so = _flat_design(
        [(pair[0], 0, subject), (pair[1], 0, other)], tmp_path)
    fs, fo = (flat_layout.read_layer(n, 0) for n in pair)
    fconn = flat_layout.connectivity()
    fconn.connect(fs, fo)
    constraint = getattr(davinci, mode)
    deep, flat = {}, {}
    for key, layer, flat_layer in (("subject", subject, fs),
                                   ("other", other, fo)):
        merged = conn.nets(layer).merged()
        assert merged.net_ids is not None, key
        assert len(merged.net_ids) == int(merged.size), key
        deep[key] = merged.space(d, prop_constraint=constraint)
        flat[key] = fconn.nets(flat_layer).merged().space(
            d, prop_constraint=constraint)
    return deep, flat


@pytest.mark.parametrize("threshold", [None, 0.99])
@pytest.mark.parametrize("name, d, pair", [("twins", 6.0, (5, 6)),
                                           ("promo2", 0.7, (5, 6)),
                                           ("deepnets", 2.0, (7, 8))])
@pytest.mark.parametrize("mode", ["props_ne", "props_eq"])
def test_the_merged_nets_keep_their_net_column_deep(opened, tmp_path,
                                                    monkeypatch, threshold,
                                                    name, d, pair, mode):
    """``nets(x).merged()`` keeps one net id per merged ring on the deep
    route as on the flat one, and a property-constrained check over it
    answers the flat netter's pairs on the flattened design. The merge
    of a deep answer used to take the flat projection, which carried
    the properties across and not the net column (a forced flatten
    threshold sent even the stored layers' answers there), so the check
    refused it. Both thresholds: the layout's own routing, and one that
    sends every layer it can to the flat projection."""
    if threshold is not None:
        from davinci.settings import settings

        monkeypatch.setattr(settings, "flat_ratio_force_flattening",
                            threshold)
    deep, flat = _merged_netted_pair(opened, tmp_path, name, d, mode, pair)
    for k in deep:                                    # loop-ok: fixed
        assert _pairs_unordered(deep[k]) == _pairs_unordered(flat[k]), k


def _strapped_wells(tmp_path, top_well=False):
    """Two wells in two sibling cells, strapped into one net above them.

    WA and WB each hold one 2 x 2 um box of 5/0; PAIR places them 1 um
    apart and straps both with one 6/0 box; TOP places PAIR twice, 10 um
    apart, so the wells are deep (two stored rows, four flat). Each
    image of PAIR is ONE net -- the strap is in PAIR -- and the two
    images are two nets too far apart to meet.

    With ``top_well``, TOP also holds one unconnected 2 x 2 um 5/0 box
    at (1500, 2500), 0.5 um above the first image's wells: a net of its
    own, drawn one level above the strap.
    """
    import _gdsgen as G

    well = G.boundary(5, 0, [(0, 0), (2000, 0), (2000, 2000), (0, 2000)])
    strap = G.boundary(6, 0, [(500, 500), (4500, 500), (4500, 1500),
                              (500, 1500)])
    top = G.sref("PAIR", 0, 0) + G.sref("PAIR", 0, 10000)
    if top_well:
        top += G.boundary(5, 0, [(1500, 2500), (3500, 2500), (3500, 4500),
                                 (1500, 4500)])
    cells = (G.structure("WA", well) + G.structure("WB", well)
             + G.structure("PAIR", G.sref("WA", 0, 0) + G.sref("WB", 3000, 0)
                           + strap)
             + G.structure("TOP", top))
    path = str(tmp_path / ("strapped_top_well.gds" if top_well
                           else "strapped_wells.gds"))
    with open(path, "wb") as fh:
        fh.write(G.library(cells))
    return path


#: KLayout 0.30.9, deep and flat alike (``-b``, twin deck: ``a =
#: polygons(5, 0)``, ``connect(a, polygons(6, 0))``, ``a.nets.space(1.8.um,
#: <mode>)``): the edge pairs in dbu, each read lesser edge first as
#: ``_pairs_unordered`` reads them. KLayout printed ``3000,0,3000,2000 /
#: 2000,2000,2000,0`` and its image 10 um up.
_STRAPPED_KLAYOUT = {
    "props_eq": {(2000, 2000, 2000, 0, 3000, 0, 3000, 2000),
                 (2000, 12000, 2000, 10000, 3000, 10000, 3000, 12000)},
    "props_ne": set(),
}


@pytest.mark.parametrize("mode", ["props_ne", "props_eq"])
def test_one_net_in_two_sibling_cells_is_one_net_deep(tmp_path, mode):
    """Two rows of one net that reach their junction by DIFFERENT lift
    paths are still one net there: the strap resolved them in PAIR, the
    frame the check pairs them in. The check once named every copy's net
    by its label and its lift path, read the two wells as two nets, and
    reported a false different-net space -- trident's 7 NBL.d and 2
    NW.b1 markers, where the well/substrate net resolves at the top.
    Expected: KLayout 0.30.9's own pairs."""
    layout = davinci.Layout(_strapped_wells(tmp_path))
    wells, strap = layout.read_layer(5, 0), layout.read_layer(6, 0)
    assert wells.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(wells, strap)
    got = conn.nets(wells).space(1.8, prop_constraint=getattr(davinci, mode))
    assert _pairs_unordered(got) == _STRAPPED_KLAYOUT[mode]


def _pairs_as_segments(ep):
    """Edge pairs as sets of segments: each edge's end points sorted, then
    the pair's two edges sorted -- the form the expected pairs below were
    written down in, which ignores which way an edge runs."""
    a = ep.edge_pair_array
    cols = [np.asarray(getattr(a, k)).astype(np.int64).tolist() for k in
            ("a_x1", "a_y1", "a_x2", "a_y2",
             "b_x1", "b_y1", "b_x2", "b_y2")]
    out = set()
    for row in zip(*cols):                            # loop-ok: fixed
        edges = []
        for x1, y1, x2, y2 in (row[:4], row[4:]):     # loop-ok: fixed
            start, end = sorted([(x1, y1), (x2, y2)])
            edges.append(start + end)
        out.add(tuple(sorted(edges)))
    return out


#: KLayout 0.30.9, deep and flat alike (twin deck as above, plus the TOP
#: well; ``a.nets.space(1.5.um, <mode>)``), each edge's end points sorted,
#: then the two edges sorted: one image's two wells are one net (the strap
#: in PAIR), the TOP well is another.
_STRAPPED_TOP_WELL_KLAYOUT = {
    "props_eq": {((2000, 0, 2000, 2000), (3000, 0, 3000, 2000)),
                 ((2000, 10000, 2000, 12000), (3000, 10000, 3000, 12000))},
    "props_ne": {((86, 2000, 2000, 2000), (1500, 2500, 3414, 2500)),
                 ((1586, 2500, 3500, 2500), (3000, 2000, 4914, 2000))},
}


@pytest.mark.parametrize("mode", ["props_ne", "props_eq"])
def test_a_net_resolved_between_a_copy_and_its_frame_is_one_net(
        tmp_path, mode):
    """The strapped wells plus one unconnected well in TOP within reach of
    the first image: the check pairs the copies in TOP, but their net was
    resolved in PAIR, one level below. Only the PAIR -> TOP part of a
    copy's lift path tells two images apart; keeping the WA / WB step too
    splits one image's net in two (no same-net pair, four different-net
    pairs instead of two). Expected: KLayout 0.30.9's own pairs.

    The C++ route extracts the nets flat, every net resolved in the top
    cell, and must answer KLayout's pairs."""
    layout = davinci.Layout(_strapped_wells(tmp_path, top_well=True))
    wells, strap = layout.read_layer(5, 0), layout.read_layer(6, 0)
    assert wells.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    conn = layout.connectivity()
    conn.connect(wells, strap)
    got = conn.nets(wells).space(1.5, prop_constraint=getattr(davinci, mode))
    right = _pairs_as_segments(got) == _STRAPPED_TOP_WELL_KLAYOUT[mode]
    assert right, "the C++ route's flat nets must answer KLayout's pairs"


def _canon_ring(xs, ys):
    """One ring as a tuple, started at its least vertex, direction-blind."""
    pts = list(zip(xs, ys))
    k = min(range(len(pts)), key=lambda i: pts[i])
    fwd = pts[k:] + pts[:k]
    rev = [fwd[0]] + fwd[1:][::-1]
    return tuple(min(fwd, rev))


def _rings(layer):
    """Every projected ring of `layer`, canonical, sorted -- a multiset.

    A REFERENCE projects through its attributed owner: the public
    ``flatten`` takes owners only, and the transient owner over the
    reference's rows carries exactly their frames.
    """
    from davinci._native_builders import attributed_owner

    if layer.is_ref:
        layer = attributed_owner(layer, "test")
    fl = layer.flatten()
    x = np.asarray(fl.x, dtype=np.int64).tolist()
    y = np.asarray(fl.y, dtype=np.int64).tolist()
    sizes = np.asarray(fl.sizes, dtype=np.int64).tolist()
    out, at = [], 0
    for n in sizes:                                   # loop-ok: rings
        out.append(_canon_ring(x[at:at + n], y[at:at + n]))
        at += n
    return sorted(out)
