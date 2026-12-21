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
"""The C++ net kernel (``_kernel.net_components``) and the route that uses it.

The kernel's partition is held to answers written in the tests: the
shapes whose answer is a corner case (a shared corner, a shape inside
another, a shape inside a hole and one touching the hole's rim), golden
labels over a dense synthetic stack, and the same answer at every thread
count and coordinate width.
"""

import numpy as np
import pytest

import davinci
from davinci import _kernel


def _canonical(labels):
    """Each element's label as the smallest element of its group."""
    labels = np.asarray(labels)
    first = {}
    out = np.empty(labels.shape[0], dtype=np.int64)
    for i, lab in enumerate(labels.tolist()):         # loop-ok: test
        out[i] = first.setdefault(lab, i)
    return out


def _rings(polys, dtype=np.int64):
    """A ring stream from a list of vertex lists."""
    x = np.array([p[0] for poly in polys for p in poly], dtype=dtype)  # loop-ok: test
    y = np.array([p[1] for poly in polys for p in poly], dtype=dtype)  # loop-ok: test
    sizes = np.array([len(poly) for poly in polys], dtype=np.int64)  # loop-ok: test
    return x, y, sizes


def _box(x0, y0, x1, y1):
    """A rectangle as four vertices."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _skyline(rng, x0, y0, columns, width):
    """A random rectilinear skyline: 2 * columns + 2 vertices, simple."""
    heights = rng.integers(1, 40, size=columns)
    pts = [(x0, y0), (x0 + columns * width, y0)]
    for i in range(columns - 1, -1, -1):              # loop-ok: test
        pts.append((x0 + (i + 1) * width, y0 + int(heights[i])))
        pts.append((x0 + i * width, y0 + int(heights[i])))
    return pts


def _random_layers(seed):
    """Three layers: boxes, long skylines (some turned), triangles."""
    rng = np.random.default_rng(seed)
    boxes = []
    for _ in range(300):                              # loop-ok: test
        x0, y0 = rng.integers(0, 400, size=2)
        w, h = rng.integers(1, 12, size=2)
        boxes.append(_box(int(x0), int(y0), int(x0 + w), int(y0 + h)))
    sky = []
    for i in range(24):                               # loop-ok: test
        x0, y0 = rng.integers(0, 380, size=2)
        poly = _skyline(rng, int(x0), int(y0), int(rng.integers(17, 60)), 2)
        if i % 2:
            poly = [(y, x) for x, y in poly]          # loop-ok: test
        sky.append(poly)
    tri = []
    for _ in range(120):                              # loop-ok: test
        x0, y0 = rng.integers(0, 400, size=2)
        dx = rng.integers(-15, 15, size=2)
        dy = rng.integers(-15, 15, size=2)
        tri.append([(int(x0), int(y0)), (int(x0 + dx[0]), int(y0 + dy[0])),
                    (int(x0 + dx[1]), int(y0 + dy[1]))])
    return [_rings(boxes), _rings(sky), _rings(tri)]


#: Every layer conducts within itself: the kernel joins exactly the pairs
#: it is given, so the self-pairs are passed, as the product passes them.
_SELF = [(0, 0), (1, 1), (2, 2)]


def test_a_layer_without_its_self_pair_does_not_conduct_within_itself():
    layers = [_rings([_box(0, 0, 5, 5), _box(5, 0, 9, 5)])]
    alone, _ = _kernel.net_components(layers, [], 1)
    joined, _ = _kernel.net_components(layers, [(0, 0)], 1)
    assert alone.tolist() == [0, 1] and joined.tolist() == [0, 0]


def test_the_labels_are_dense_in_the_order_of_each_nets_first_ring():
    layers = _random_layers(4)
    got, stats = _kernel.net_components(layers, _SELF + [(0, 2)], 3)
    first = _canonical(got)
    starts = np.flatnonzero(first == np.arange(got.shape[0]))
    assert np.array_equal(got[starts], np.arange(starts.shape[0]))
    assert stats["nets"] == starts.shape[0] == int(got.max()) + 1


def test_a_layer_past_the_parallel_sort_threshold_matches_the_relation():
    """A layer of 2**17 rings: its box tree is sorted by the whole team.

    Above 2**16 rings the tree's x order is sorted in parallel chunks and
    merged; the partition must be the same at one thread (the serial sort)
    and at several.
    """
    rng = np.random.default_rng(11)
    n = 1 << 17
    x0 = rng.integers(0, 20000, size=n)
    y0 = rng.integers(0, 20000, size=n)
    w = rng.integers(1, 40, size=n)
    h = rng.integers(1, 40, size=n)
    xs = np.stack([x0, x0 + w, x0 + w, x0], axis=1).ravel()
    ys = np.stack([y0, y0, y0 + h, y0 + h], axis=1).ravel()
    layer = (xs.astype(np.int64), ys.astype(np.int64), np.full(n, 4, dtype=np.int64))
    other = _random_layers(12)[1]
    layers = [layer, other]
    pairs = [(0, 0), (1, 1), (0, 1)]
    # the preparation's team is the OpenMP setting, the join's the argument
    saved = _kernel.max_threads()
    try:
        _kernel.set_threads(1)
        one, _ = _kernel.net_components(layers, pairs, 1)
        _kernel.set_threads(6)
        many, _ = _kernel.net_components(layers, pairs, 6)
    finally:
        _kernel.set_threads(saved)
    assert np.array_equal(one, many)


def test_the_answer_does_not_depend_on_the_threads():
    layers = _random_layers(5)
    one, _ = _kernel.net_components(layers, _SELF + [(0, 1), (0, 2)], 1)
    many, _ = _kernel.net_components(layers, _SELF + [(0, 1), (0, 2)], 4)
    assert np.array_equal(one, many)


def test_int32_and_int64_columns_answer_alike():
    layers = _random_layers(6)
    narrow = [(x.astype(np.int32), y.astype(np.int32), s)  # loop-ok: test
              for x, y, s in layers]
    a, _ = _kernel.net_components(layers, _SELF + [(0, 1)], 2)
    b, _ = _kernel.net_components(narrow, _SELF + [(0, 1)], 2)
    assert np.array_equal(a, b)


def _keyhole():
    """A 10 x 10 square with a 4 x 4 hole, the hole joined by a cut line."""
    return [(0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 7),
            (7, 7), (7, 3), (3, 3), (3, 5), (0, 5)]


def _dense_join_stack(dtype):
    """26 synthetic layers, with known dense labels in smallest-member order."""
    layers, expected, pairs = [], [], []
    net = 3
    previous = None
    for k in range(26):                              # loop-ok: test
        if k == 13:
            layers.append(_rings([], dtype))
            pairs.extend([(k, k), (k - 1, k), (k, k + 1)])
            continue
        if k % 8 == 0:
            polys = [_keyhole(), _box(4, 4, 6, 6), _box(10, 10, 20, 20)]
            labels = [0, 1, 0]
            polys += [_box(100 + i % 7, 100, 140, 140) for i in range(512)]  # loop-ok: test
            labels += [2] * 512
        else:
            polys = [_box(0, 0, 1, 1), _box(4, 4, 6, 6)]
            labels = [0, 1]
            polys += [_box(104 + i % 16, 104 + i // 16, 105 + i % 16, 105 + i // 16)
                      for i in range(128)]           # loop-ok: test
            labels += [2] * 128
        polys.append(_box(1000 + 20 * k, 0, 1002 + 20 * k, 2))
        layers.append(_rings(polys, dtype))
        expected.extend(labels + [net])
        net += 1
        pairs.append((k, k))
        if previous is not None:
            pairs.append((previous, k))
        previous = k
    # Cycles, reversed declarations and duplicates must leave numbering alone.
    pairs += [(0, 24), (24, 0), (8, 16), (0, 0)]
    return layers, pairs[::-1], np.asarray(expected, dtype=np.int64), net


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("threads", [1, 2, 4, 12])
def test_dense_stack_labels_and_counts_are_byte_identical(dtype, threads):
    """Golden labels also pass on the collecting kernel before streaming unions.

    Dense overlaps, many vias, a hole and its separate interior, touching
    corners, an empty layer, disconnected rings and cyclic declarations
    exercise both self and cross joins at each supported test team size.
    """
    layers, pairs, expected, nets = _dense_join_stack(dtype)
    if dtype == np.int64:
        # Exercise genuinely wide coordinates, preserving every relation.
        layers = [(x + (1 << 34), y - (1 << 34), s) for x, y, s in layers]  # loop-ok: test
    saved = _kernel.max_threads()
    try:
        _kernel.set_threads(threads)
        for _ in range(3):                           # loop-ok: test
            got, stats = _kernel.net_components(layers, pairs, threads)
            assert got.tobytes() == expected.tobytes()
            assert stats["nets"] == nets
    finally:
        _kernel.set_threads(saved)


@pytest.mark.parametrize("shape, joined", [
    (_box(10, 10, 20, 20), True),       # shares the corner (10, 10)
    (_box(2, 2, 8, 8), True),           # covers the hole and the rim
    (_box(4, 4, 6, 6), False),          # inside the hole, apart
    (_box(5, 5, 7, 6), True),           # inside the hole, on its rim
    (_box(1, 1, 2, 2), True),           # inside the material
    (_box(11, 0, 12, 10), False),       # one dbu away
    (_box(-3, 4, 0, 4), True),          # a flat box on the outline
])
def test_the_corner_cases_join_as_written(shape, joined):
    layers = [_rings([_keyhole()]), _rings([shape])]
    got, _ = _kernel.net_components(layers, [(0, 1)], 1)
    assert (got[0] == got[1]) == joined


def test_a_large_ring_inside_a_large_ring_is_found_by_its_vertex():
    rng = np.random.default_rng(7)
    outer = [(0, 0), (1000, 0)] + [(1000 - 10 * i, 1000 - (i % 2))  # loop-ok: test
                                   for i in range(60)] + [(0, 1000)]
    inner = _skyline(rng, 100, 100, 40, 3)
    layers = [_rings([outer]), _rings([inner])]
    got, _ = _kernel.net_components(layers, [(0, 1)], 1)
    assert got[0] == got[1]


def _grid(columns, rows, x0, y0, pitch=10, size=4):
    """``columns`` x ``rows`` squares of ``size`` on a ``pitch``, row by row."""
    return [_box(x0 + pitch * i, y0 + pitch * j, x0 + pitch * i + size, y0 + pitch * j + size)
            for j in range(rows) for i in range(columns)]      # loop-ok: test


def test_a_layers_box_tree_goes_after_its_last_searched_join():
    """A layer that only asks from some join on holds no more than one prepared alone."""
    big = _grid(200, 100, 0, 0)            # 20,000 squares: the asker of every cross join
    beside = _grid(50, 100, 4, 0)          # 5,000 squares, each on an edge of a square of `big`
    further = _grid(50, 100, 504, 0)       # 5,000 more, on the next 50 columns of `big`
    apart = _grid(50, 100, 100000, 0)      # 5,000 squares touching nothing
    layers = [_rings(big), _rings(beside), _rings(further), _rings(apart)]
    pairs = [(k, k) for k in range(4)] + [(0, 1), (0, 2), (0, 3)]  # loop-ok: test
    got, stats = _kernel.net_components(layers, pairs, 2)
    _, alone = _kernel.net_components(layers[:1], [(0, 0)], 2)
    assert stats["nets"] == 20000 + 5000 and stats["touching_pairs"] == 10000
    labels = got[:20000].reshape(100, 200)
    assert np.array_equal(got[20000:25000].reshape(100, 50), labels[:, :50])
    assert np.array_equal(got[25000:30000].reshape(100, 50), labels[:, 50:100])
    # `big` asks the three cross joins prepared without its tree (12 B a ring) and is
    # searched by its self join alone, which runs last: the peak is its own full
    # preparation, standing alone, not that plus a partner's
    assert stats["peak_prepared_bytes"] == alone["peak_prepared_bytes"] > 0


def test_an_asker_only_layers_self_join_runs_after_its_cross_joins():
    """A layer that asks every cross join has its self join where the least is live: here last."""
    beside = _grid(50, 100, 4, 0)          # 5,000 squares, each on an edge of a square of `big`
    further = _grid(50, 100, 504, 0)       # 5,000 more, on the next 50 columns of `big`
    big = _grid(200, 100, 0, 0)            # 20,000 squares, last in the stack: it asks both cross joins
    layers = [_rings(beside), _rings(further), _rings(big)]
    pairs = [(k, k) for k in range(3)] + [(0, 1), (0, 2), (1, 2)]  # loop-ok: test
    got, stats = _kernel.net_components(layers, pairs, 2)
    _, alone = _kernel.net_components(layers[2:], [(0, 0)], 2)
    assert stats["nets"] == 20000 and stats["touching_pairs"] == 10000
    labels = got[10000:30000].reshape(100, 200)
    assert np.array_equal(got[:5000].reshape(100, 50), labels[:, :50])
    assert np.array_equal(got[5000:10000].reshape(100, 50), labels[:, 50:100])
    # In stack order `big`'s self join would come before its first cross join, its tree
    # built while `beside` and `further` -- searched by the cross joins after -- stand
    # prepared with theirs: the three together. Last, after both partners are released,
    # the tree stands alone: the peak is `big` prepared alone.
    assert stats["peak_prepared_bytes"] == alone["peak_prepared_bytes"] > 0


def test_an_asker_only_layers_self_join_goes_before_a_partner_that_stays_on():
    """The self join goes first when its one partner lives on into a later join."""
    big = _grid(200, 100, 0, 0)            # 20,000 squares; asks the cross join with `beside`
    beside = _grid(50, 100, 4, 0)          # 5,000 squares, each on an edge of a square of `big`
    below = _grid(50, 1, 5, -2, size=2)    # 50 squares under `beside`'s first row, clear of `big`
    layers = [_rings(big), _rings(beside), _rings(below)]
    pairs = [(k, k) for k in range(3)] + [(0, 1), (1, 2)]  # loop-ok: test
    got, stats = _kernel.net_components(layers, pairs, 2)
    _, alone = _kernel.net_components(layers[:1], [(0, 0)], 2)
    assert stats["nets"] == 20000 and stats["touching_pairs"] == 5050
    labels = got[:20000].reshape(100, 200)
    assert np.array_equal(got[20000:25000].reshape(100, 50), labels[:, :50])
    assert np.array_equal(got[25000:], labels[0, :50])
    # After its one cross join `beside` is still live (its join with `below` follows), so
    # `big`'s tree would be built beside `beside`'s copies and offsets; before it, nothing
    # else is prepared: the peak is `big` prepared alone.
    assert stats["peak_prepared_bytes"] == alone["peak_prepared_bytes"] > 0


def test_undeclared_layers_do_not_conduct():
    layers = [_rings([_box(0, 0, 5, 5)]), _rings([_box(2, 2, 3, 3)])]
    got, _ = _kernel.net_components(layers, [], 1)
    assert got.tolist() == [0, 1]


def test_an_empty_layer_and_an_empty_ring_join_nothing():
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64),
             np.zeros(0, np.int64))
    hollow = (np.array([0, 4, 4, 0], np.int64), np.array([0, 0, 4, 4], np.int64),
              np.array([0, 4], np.int64))
    got, _ = _kernel.net_components([empty, hollow], [(0, 1)], 1)
    assert got.tolist() == [0, 1]


def test_malformed_input_is_refused():
    good = _rings([_box(0, 0, 1, 1)])
    with pytest.raises(ValueError):
        _kernel.net_components([(good[0], good[1], np.array([5]))], [], 1)
    with pytest.raises(ValueError):
        _kernel.net_components([(good[0], good[1], np.array([-1, 5]))], [], 1)
    with pytest.raises(IndexError):
        _kernel.net_components([good], [(0, 1)], 1)
    with pytest.raises(TypeError):
        _kernel.net_components(
            [(good[0].astype(np.int32), good[1], good[2])], [], 1)


def _tall_comb(half_height):
    """An 89-vertex comb from y = -half_height to +half_height.

    Its right side is drawn in three steps, its left side carries twenty
    10-dbu teeth near y = 0, and the ring starts at (0, 1000) so an OASIS
    point list's offsets from its first vertex stay inside int64 even when
    the ring's own span does not. More than 32 vertices: it takes the
    kernel's edge index, whose bands divide the ring's height.
    """
    low, high = -half_height, half_height
    pts = [(0, low), (1000, low), (1000, low // 3), (1000, high // 3),
           (1000, high), (0, high), (0, high // 3), (0, 1000)]
    y = 1000
    for _ in range(20):                               # loop-ok: test
        pts += [(-10, y), (-10, y - 50), (0, y - 50), (0, y - 100)]
        y -= 100
    pts.append((0, low // 3))
    k = pts.index((0, 1000))
    return pts[k:] + pts[:k]


# A box touching the comb's first tooth on its outer side, and one inside
# the comb's body: with the comb, one net.
_TOUCHING_TOOTH = _box(-30, 960, -10, 980)
_INSIDE_BODY = _box(400, 400, 600, 600)


def test_a_ring_past_the_coordinate_range_is_refused_not_overrun():
    """A ring whose y-span passes int64 is refused before the kernel.

    The kernel takes box heights and coordinate differences in int64; a
    comb from y = -3 * 2**61 to 3 * 2**61 wrapped its band height, so its
    edge index was written one slot past its end and the answer was three
    nets for one. The bound is the geometry core's +-2**60; the same comb
    inside it is one net with both boxes."""
    tall = [_rings([_tall_comb(3 << 61), _TOUCHING_TOOTH, _INSIDE_BODY])]
    with pytest.raises(OverflowError, match="2\\*\\*60"):
        _kernel.net_components(tall, [(0, 0)], 2)
    inside = [_rings([_tall_comb(1 << 60), _TOUCHING_TOOTH, _INSIDE_BODY])]
    got, stats = _kernel.net_components(inside, [(0, 0)], 2)
    assert got.tolist() == [0, 0, 0]
    assert stats["indexed_rings"] == 1
    past = [_rings([_box(0, 0, 1, (1 << 60) + 1)])]
    with pytest.raises(OverflowError):
        _kernel.net_components(past, [(0, 0)], 1)


def test_ring_sizes_whose_sum_wraps_are_refused():
    """Sizes [2**62] * 4 + [4] over four vertices sum to 4 in 64 bits; each
    size is held against the vertices left, so they are refused instead of
    read past the columns."""
    x, y, _ = _rings([_box(0, 0, 1, 1)])
    sizes = np.array([1 << 62] * 4 + [4], dtype=np.int64)
    with pytest.raises(ValueError):
        _kernel.net_components([(x, y, sizes)], [(0, 0)], 1)


# ------------------------------------------------------------ the route

def _deep_stack(tmp_path):
    """Two placements of a cell whose well is strapped in one image only."""
    import _gdsgen as G

    well = G.boundary(5, 0, [(0, 0), (2000, 0), (2000, 2000), (0, 2000)])
    strap = G.boundary(6, 0, [(500, 500), (6500, 500), (6500, 1500),
                              (500, 1500)])
    cells = (G.structure("W", well)
             + G.structure("TOP", G.sref("W", 0, 0) + G.sref("W", 3000, 0)
                           + G.sref("W", 0, 10000) + G.sref("W", 3000, 10000)
                           + strap))
    path = str(tmp_path / "strap_one_image.gds")
    with open(path, "wb") as fh:
        fh.write(G.library(cells))
    return path


@pytest.fixture()
def _a_cpu_run():
    """A CPU run for one test, the session's device afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    A TEST OF THE ROUTE'S BEHAVIOUR IS A CPU-RUN CASE whatever device the
    session chose; a GPU run answers it the same way, on the host
    (``test_cpproute_device.py``).
    """
    from davinci.settings import settings

    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


# THE ROUTE IS THE HOST: its extraction has no device path, so a device
# trace judges this test by design rather than as a dropped device.
@pytest.mark.host
@pytest.mark.usefixtures("_a_cpu_run")
def test_the_cpp_route_extracts_deep_stacks_flat_in_cpp(tmp_path):
    """On the C++ route a deep stack's nets are the flat netter's: the two
    strapped images are one net, the two others a net each, so the one
    stored well row is torn and its nets answer per copy."""
    from davinci import cpproute

    layout = davinci.Layout(_deep_stack(tmp_path))
    wells, strap = layout.read_layer(5, 0), layout.read_layer(6, 0)
    assert wells.flatness_ratio <= 0.9, "fixture stopped being deep"
    conn = layout.connectivity()
    conn.connect(wells, strap)
    counted = cpproute.route_counts()["cpp"].get("nets", 0)
    nets = conn.nets(wells)
    assert cpproute.route_counts()["cpp"]["nets"] == counted + 1
    ids = np.asarray(nets.net_ids).tolist()
    assert len(ids) == 4 and len(set(ids)) == 3
    x0 = np.asarray(nets.flatten().x).reshape(-1, 4).min(axis=1)
    y0 = np.asarray(nets.flatten().y).reshape(-1, 4).min(axis=1)
    by_corner = {(int(a), int(b)): n for a, b, n in zip(x0, y0, ids)}  # loop-ok: test
    assert by_corner[(0, 0)] == by_corner[(3000, 0)]
    assert len({by_corner[(0, 10000)], by_corner[(3000, 10000)],
                by_corner[(0, 0)]}) == 3


# THE ROUTE IS THE HOST (as above).
@pytest.mark.host
@pytest.mark.usefixtures("_a_cpu_run")
def test_a_layout_past_the_coordinate_range_never_reaches_the_kernel(tmp_path):
    """An OASIS file whose shapes open (every point offset fits int64) but
    whose comb spans more than int64 in y: on the C++ route its nets are a
    counted fallback, never the kernel, and the extraction then refuses
    the coordinates by name (the 2**29 layout safety limit). The kernel
    once took this file, wrote past an
    edge index and answered."""
    import _oasisgen as oas

    from davinci import cpproute

    body = (oas.cell(name="TOP") + oas.polygon(1, 0, _tall_comb(3 << 61))
            + oas.polygon(2, 0, _TOUCHING_TOOTH)
            + oas.polygon(2, 0, _INSIDE_BODY))
    path = tmp_path / "tall_comb.oas"
    path.write_bytes(oas.assemble(body))
    layout = davinci.Layout(str(path))
    comb, boxes = layout.read_layer(1, 0), layout.read_layer(2, 0)
    conn = layout.connectivity()
    conn.connect(comb, boxes)
    fell = cpproute.route_counts()["fallback"].get("nets", 0)
    routed = cpproute.route_counts()["cpp"].get("nets", 0)
    with pytest.raises(OverflowError, match="2\\*\\*29"):
        conn.nets(comb)
    assert cpproute.route_counts()["fallback"].get("nets", 0) == fell + 1
    assert cpproute.route_counts()["cpp"].get("nets", 0) == routed


def test_an_int32_layers_box_tree_holds_half_the_box_bytes():
    """The leaves of an int32 layer's box tree are 16 B boxes; the labels are the same."""
    squares = _grid(200, 100, 0, 0)        # 20,000 squares apart from each other: 20,000 nets
    wide = _rings(squares)
    narrow = _rings(squares, dtype=np.int32)
    got_wide, stats_wide = _kernel.net_components([wide], [(0, 0)], 2)
    got_narrow, stats_narrow = _kernel.net_components([narrow], [(0, 0)], 2)
    assert np.array_equal(np.asarray(got_wide), np.asarray(got_narrow))
    assert stats_wide["nets"] == stats_narrow["nets"] == 20000
    # the same tree (the same levels, the same slots): the leaves alone differ, 32 against 16 B a ring
    assert stats_wide["peak_prepared_bytes"] - stats_narrow["peak_prepared_bytes"] == 16 * 20000


def test_an_int32_layer_joins_a_wide_one_as_a_wide_layer_does():
    """Touching rings are found across the widths: the int32 tree answers the wide asker and the reverse."""
    big = _grid(200, 100, 0, 0)
    beside = _grid(50, 100, 4, 0)          # on an edge of a square of `big`
    pairs = [(0, 0), (1, 1), (0, 1)]
    want, want_stats = _kernel.net_components([_rings(big), _rings(beside)], pairs, 2)
    for layers in (([_rings(big, dtype=np.int32), _rings(beside)]),
                   ([_rings(big), _rings(beside, dtype=np.int32)]),
                   ([_rings(big, dtype=np.int32), _rings(beside, dtype=np.int32)])):
        got, stats = _kernel.net_components(layers, pairs, 2)
        assert np.array_equal(np.asarray(got), np.asarray(want))
        assert stats["nets"] == want_stats["nets"] == 20000
        assert stats["touching_pairs"] == want_stats["touching_pairs"] == 5000
