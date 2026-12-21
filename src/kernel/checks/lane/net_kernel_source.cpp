/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

// THE NET EXTRACTION'S DEVICE JOIN, as OpenCL C source built at run time with the
// shared integer grid helpers, prefix-sum kernels and counters. The program carries
// no space kernels and needs no double precision (lane/driver.cpp).
//
// One join of two layers' rings (or of one layer with itself) finds every ring pair that
// shares a point -- the relation connectivity/net_components.cpp joins into nets:
//   net_grid_count / net_grid_fill -- the tree side's ring boxes into a uniform grid (a ring
//                                     is listed in every cell its box meets);
//   net_candidates                -- one work-item per ring of the query side: the tree
//                                     rings listed in the cells its box meets whose boxes
//                                     meet its own, each pair taken once (in the cell of
//                                     the lower-left corner of the two boxes' common part);
//   net_decide                    -- one work-item per candidate pair: the exact test.
//
// THE DECISION IS A SECOND IMPLEMENTATION of net_components.cpp's rings_meet, step for
// step: two closed outlines meet when some pair of their closed edges shares a point (the
// exact turn tests), else they meet when one ring holds the other's first vertex (the
// half-open even-odd ray rule). The join runs only while every coordinate lies inside
// +-2^29 (the host checks it), so a coordinate difference stays inside +-2^30 and every
// turn product inside 2^60: a 64-bit `long` holds each test exactly, no rounding anywhere.
// A pair whose exact test would walk more than `max_product` edge pairs is not decided
// here: it is listed for the host (`back`), which decides it with the CPU's own code; so
// is a query ring whose box meets more than `max_walk` cells (the host asks the CPU's box
// tree for its candidates). Every pair is therefore decided by one of the two exact
// implementations, and the nets are the CPU kernel's (testing/unit/test_cppnetlane.py).
// A few WIDE tree rings (a long strap meets thousands of cells) are kept out of the grid --
// one work-item would list each in every cell it meets -- and every query ring tests their
// boxes directly instead.

namespace davinci::checks::lane {

extern const char kNetKernelSource[];

const char kNetKernelSource[] = R"NETS(
// ------------------------------------------------------------------ the nets' join

// The launch parameters of one join; every field 8 bytes (lane/driver.cpp, NetParams).
typedef struct {
    long query_base, n_query, tree_base, n_tree, same;
    long gx0, gy0, cs, nx, ny;
    long pair_capacity, back_capacity, max_walk, max_product;
    long wide_cells;  // a tree ring whose box meets more cells than this is not in the grid (0: none is wide)
    long n_wide;      // the wide tree rings, listed apart (`wide`)
} NetParams;

// The cells of the grid a box meets, as a count.
long net_box_cells(int4 b, const NetParams* P) {
    const int cs = (int)P->cs, nx = (int)P->nx, ny = (int)P->ny;
    return (long)(cell_of(b.z, P->gx0, cs, nx) - cell_of(b.x, P->gx0, cs, nx) + 1) *
           (cell_of(b.w, P->gy0, cs, ny) - cell_of(b.y, P->gy0, cs, ny) + 1);
}

// Whether tree ring box b is listed in the grid: not empty, and not wide.
bool net_in_grid(int4 b, const NetParams* P) {
    return b.x <= b.z && (P->wide_cells == 0 || net_box_cells(b, P) <= P->wide_cells);
}

// What one pair's exact test costs, in edge-pair steps: the walking ring's edges times the
// other's (or, when the other is banded, times a band's few edges).
long net_test_cost(int ci, int bandi, int cj, int bandj) {
    const int small = min(ci, cj);
    const bool large_banded = ci <= cj ? bandj >= 0 : bandi >= 0;
    return (long)small * (large_banded ? 16 : max(ci, cj));
}

// Lists candidate (gi, gj) -- or, when its exact test would cost more than max_product steps
// (net_test_cost), gives it to the host. counters[0] counts the candidates, counters[1] the
// host's rows; a full output keeps counting.
void net_offer(uint gi, int ci, uint gj, int cj, __global const int* band_slot, __global uint2* candidates,
               __global uint2* back, __global counter_t* counters, const NetParams* P) {
    const bool to_host = net_test_cost(ci, band_slot[gi], cj, band_slot[gj]) > P->max_product;
    const counter_t slot = COUNTER_NEXT(counters + (to_host ? 1 : 0));
    if (slot < (counter_t)(to_host ? P->back_capacity : P->pair_capacity)) {
        (to_host ? back : candidates)[slot] = LANE_UINT2(gi, gj);
    }
}

// The sign of the turn a -> b -> c: +1 left, -1 right, 0 collinear. Exact: each
// coordinate is inside +-2^29, so each product of differences is inside 2^60.
int net_turn(int2 a, int2 b, int2 c) {
    const long v = ((long)b.x - a.x) * ((long)c.y - a.y) - ((long)b.y - a.y) * ((long)c.x - a.x);
    return (v > 0) - (v < 0);
}

// For c collinear with segment ab: whether c lies on the closed segment.
bool net_on_segment(int2 a, int2 b, int2 c) {
    return min(a.x, b.x) <= c.x && c.x <= max(a.x, b.x) && min(a.y, b.y) <= c.y && c.y <= max(a.y, b.y);
}

// Whether the closed segments ab and cd share a point (a zero-length segment is a point).
bool net_segments_meet(int2 a, int2 b, int2 c, int2 d) {
    const int s1 = net_turn(a, b, c), s2 = net_turn(a, b, d);
    const int s3 = net_turn(c, d, a), s4 = net_turn(c, d, b);
    if (s1 * s2 < 0 && s3 * s4 < 0) {
        return true;
    }
    return (s1 == 0 && net_on_segment(a, b, c)) || (s2 == 0 && net_on_segment(a, b, d)) ||
           (s3 == 0 && net_on_segment(c, d, a)) || (s4 == 0 && net_on_segment(c, d, b));
}

// Whether two closed boxes (x0, y0, x1, y1) share a point.
bool net_boxes_meet(int4 a, int4 b) {
    return a.x <= b.z && b.x <= a.z && a.y <= b.w && b.y <= a.w;
}

// The closed box of segment ab.
int4 net_segment_box(int2 a, int2 b) {
    return LANE_INT4(min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y));
}

// Whether the ray from p towards +x crosses the edge ab (the half-open rule: the edge
// counts when exactly one end is above p.y). Precondition: p is not on the edge.
bool net_ray_crosses(int2 a, int2 b, int2 p) {
    if ((a.y > p.y) == (b.y > p.y)) {
        return false;
    }
    const int side = net_turn(a, b, p);
    return b.y > a.y ? side > 0 : side < 0;
}

// THE EDGE BANDS OF A LARGE RING (net_components.cpp's EdgeBands, built by the host for every
// ring past 32 vertices and uploaded with the stack): its edges grouped by the horizontal
// bands of its box they cross, so the edges near a box, or crossing a horizontal line, are
// read from a few bands. Per banded ring `meta` = (first band start, first listed edge, band
// count, lowest y) and `height` = its y extent plus one; band b lists band_edges[meta.y +
// band_starts[meta.x + b] ...] (edge numbers within the ring).
typedef struct {
    __global const int4* meta;
    __global const int* height;
    __global const int* starts;
    __global const int* edges;
} NetBands;

// The band holding y, clamped into [0, bands) -- the host's band_of, in 64 bits (an offset is
// below 2^31 and a band count at most 4,096).
int net_band_of(int4 meta, int height, int y) {
    const long offset = (long)y - meta.w;
    if (offset <= 0) {
        return 0;
    }
    if (offset >= height) {
        return meta.z - 1;
    }
    return (int)((offset * meta.z) / height);
}

// Whether point p is inside the ring of `count` vertices from `first` (even-odd), reading
// only the band of p.y when the ring has bands (`band` >= 0). Precondition: p is not on the
// ring's outline.
bool net_ring_holds(__global const int2* v, int first, int count, int4 box, int band, NetBands B, int2 p) {
    if (p.x < box.x || p.x > box.z || p.y < box.y || p.y > box.w) {
        return false;
    }
    bool inside = false;
    if (band >= 0) {
        const int4 meta = B.meta[band];
        const int b = net_band_of(meta, B.height[band], p.y);
        for (int s = B.starts[meta.x + b]; s < B.starts[meta.x + b + 1]; ++s) {
            const int e = B.edges[meta.y + s];
            inside ^= net_ray_crosses(v[first + e], v[first + (e + 1 == count ? 0 : e + 1)], p);
        }
        return inside;
    }
    for (int k = 0; k < count; ++k) {
        const int2 a = v[first + k];
        const int2 b = v[first + (k + 1 == count ? 0 : k + 1)];
        inside ^= net_ray_crosses(a, b, p);
    }
    return inside;
}

// Whether an edge of `walk` meets an edge of `other`; only walk's edges whose box meets
// `clip` (the two rings' common box) can meet anything, and of a banded `other` only the
// edges in the bands such an edge spans are tested.
bool net_outlines_meet(__global const int2* v, int walk_first, int walk_count, int other_first,
                       int other_count, int other_band, NetBands B, int4 clip) {
    for (int k = 0; k < walk_count; ++k) {
        const int2 a = v[walk_first + k];
        const int2 b = v[walk_first + (k + 1 == walk_count ? 0 : k + 1)];
        const int4 eb = net_segment_box(a, b);
        if (!net_boxes_meet(eb, clip)) {
            continue;
        }
        if (other_band >= 0) {
            const int4 meta = B.meta[other_band];
            const int height = B.height[other_band];
            const int last = net_band_of(meta, height, eb.w);
            for (int band = net_band_of(meta, height, eb.y); band <= last; ++band) {
                for (int s = B.starts[meta.x + band]; s < B.starts[meta.x + band + 1]; ++s) {
                    const int e = B.edges[meta.y + s];
                    const int2 c = v[other_first + e];
                    const int2 d = v[other_first + (e + 1 == other_count ? 0 : e + 1)];
                    if (net_boxes_meet(eb, net_segment_box(c, d)) && net_segments_meet(a, b, c, d)) {
                        return true;
                    }
                }
            }
            continue;
        }
        int2 c = v[other_first + other_count - 1];
        for (int e = 0; e < other_count; ++e) {
            const int2 d = v[other_first + e];
            // edge (c, d) of the other ring: its last edge first, then in order
            if (net_boxes_meet(eb, net_segment_box(c, d)) && net_segments_meet(a, b, c, d)) {
                return true;
            }
            c = d;
        }
    }
    return false;
}

// Whether rings p and q, whose boxes meet, share a point (net_components.cpp's rings_meet):
// the ring with fewer edges walks, the other is looked up (through its bands when it has them).
bool net_rings_meet(__global const int2* v, int pf, int pc, int4 pb, int pband, int qf, int qc, int4 qb,
                    int qband, NetBands B) {
    if (pc == 0 || qc == 0) {
        return false;
    }
    const int4 clip = LANE_INT4(max(pb.x, qb.x), max(pb.y, qb.y), min(pb.z, qb.z), min(pb.w, qb.w));
    const bool p_walks = pc <= qc;
    const int wf = p_walks ? pf : qf, wc = p_walks ? pc : qc, of = p_walks ? qf : pf, oc = p_walks ? qc : pc;
    const int4 wb = p_walks ? pb : qb, ob = p_walks ? qb : pb;
    const int wband = p_walks ? pband : qband, oband = p_walks ? qband : pband;
    if (net_outlines_meet(v, wf, wc, of, oc, oband, B, clip)) {
        return true;
    }
    return net_ring_holds(v, of, oc, ob, oband, B, v[wf]) || net_ring_holds(v, wf, wc, wb, wband, B, v[of]);
}


// Pass 1, one work-item per tree ring: how many rings each grid cell lists (cell c's count
// at counts[c + 1], so the prefix sum gives each cell's first slot). An empty ring (its box
// inverted) is listed nowhere, nor is a wide one (net_in_grid).
__kernel void net_grid_count(__global const int4* boxes, __global int* counts, const NetParams P) {
    const long r = get_global_id(0);
    if (r >= P.n_tree) {
        return;
    }
    const int4 b = boxes[P.tree_base + r];
    if (!net_in_grid(b, &P)) {
        return;
    }
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int cx1 = cell_of(b.x, P.gx0, cs, nx), cx2 = cell_of(b.z, P.gx0, cs, nx);
    const int cy1 = cell_of(b.y, P.gy0, cs, ny), cy2 = cell_of(b.w, P.gy0, cs, ny);
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            atomic_inc(counts + cy * nx + cx + 1);
        }
    }
}

// Pass 2, one work-item per tree ring: its local number into every cell its box meets.
__kernel void net_grid_fill(__global const int4* boxes, __global const int* starts, __global int* fill,
                            __global int* items, const NetParams P) {
    const long r = get_global_id(0);
    if (r >= P.n_tree) {
        return;
    }
    const int4 b = boxes[P.tree_base + r];
    if (!net_in_grid(b, &P)) {
        return;
    }
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int cx1 = cell_of(b.x, P.gx0, cs, nx), cx2 = cell_of(b.z, P.gx0, cs, nx);
    const int cy1 = cell_of(b.y, P.gy0, cs, ny), cy2 = cell_of(b.w, P.gy0, cs, ny);
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            const int cell = cy * nx + cx;
            items[starts[cell] + atomic_inc(fill + cell)] = (int)r;
        }
    }
}

// Pass 3, one work-item per query ring i: every tree ring j listed in a cell i's box meets,
// boxes meeting, j > i in a self join, taken in the one cell holding the lower-left corner
// of the boxes' common part -- the join's CANDIDATES (`candidates`), or, when the pair's exact
// test would walk more than max_product edge pairs, a pair for the host (`back`). A ring
// whose box meets more than max_walk cells goes to the host whole (`back` with j =
// 0xFFFFFFFF). Rows are global ring numbers; a full output keeps counting, so the host sees
// how much room the join needs and runs it again. Only box tests here: the exact tests are
// pass 4's, one work-item per candidate, so a ring with thousands of candidates does not hold
// its work-group for thousands of tests. The wide tree rings (not in the grid) are met by a
// box test against each of them (`wide`, local numbers).
__kernel void net_candidates(__global const int* count, __global const int4* boxes, __global const int* band_slot,
                             __global const int* starts, __global const int* items, __global const int* wide,
                             __global uint2* candidates, __global uint2* back, __global counter_t* counters,
                             const NetParams P) {
    const long i = get_global_id(0);
    if (i >= P.n_query) {
        return;
    }
    const uint gi = (uint)(P.query_base + i);
    const int4 bi = boxes[gi];
    const int ci = count[gi];
    if (ci == 0 || bi.x > bi.z) {
        return;
    }
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int cx1 = cell_of(bi.x, P.gx0, cs, nx), cx2 = cell_of(bi.z, P.gx0, cs, nx);
    const int cy1 = cell_of(bi.y, P.gy0, cs, ny), cy2 = cell_of(bi.w, P.gy0, cs, ny);
    if ((long)(cx2 - cx1 + 1) * (cy2 - cy1 + 1) > P.max_walk) {
        const counter_t slot = COUNTER_NEXT(counters + 1);
        if (slot < (counter_t)P.back_capacity) {
            back[slot] = LANE_UINT2(gi, 0xFFFFFFFFu);
        }
        return;
    }
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            const int cell = cy * nx + cx;
            for (int s = starts[cell]; s < starts[cell + 1]; ++s) {
                const int j = items[s];
                if (P.same && j <= i) {
                    continue;
                }
                const uint gj = (uint)(P.tree_base + j);
                const int4 bj = boxes[gj];
                if (!net_boxes_meet(bi, bj)) {
                    continue;
                }
                // the pair's one cell: where the lower-left corner of the common box lies
                if (cell_of(max(bi.x, bj.x), P.gx0, cs, nx) != cx || cell_of(max(bi.y, bj.y), P.gy0, cs, ny) != cy) {
                    continue;
                }
                net_offer(gi, ci, gj, count[gj], band_slot, candidates, back, counters, &P);
            }
        }
    }
    for (long w = 0; w < P.n_wide; ++w) {
        const int j = wide[w];
        if (P.same && j <= i) {
            continue;
        }
        const uint gj = (uint)(P.tree_base + j);
        if (net_boxes_meet(bi, boxes[gj])) {
            net_offer(gi, ci, gj, count[gj], band_slot, candidates, back, counters, &P);
        }
    }
}

// Pass 4, one work-item per candidate slot of pass 3 (launched over its capacity, so the host
// waits for nothing in between; the slots past counters[0] do nothing): the exact test; the
// pairs that share a point to `pairs` (room for every candidate, so it never fills), counted in
// counters[2].
__kernel void net_decide(__global const int2* v, __global const int* first, __global const int* count,
                         __global const int4* boxes, __global const int* band_slot, __global const int4* band_meta,
                         __global const int* band_height, __global const int* band_starts,
                         __global const int* band_edges, __global const uint2* candidates, __global uint2* pairs,
                         __global counter_t* counters, const NetParams P) {
    const long k = get_global_id(0);
    if (k >= min((long)counters[0], P.pair_capacity)) {
        return;
    }
    NetBands B;
    B.meta = band_meta;
    B.height = band_height;
    B.starts = band_starts;
    B.edges = band_edges;
    const uint2 c = candidates[k];
    if (net_rings_meet(v, first[c.x], count[c.x], boxes[c.x], band_slot[c.x], first[c.y], count[c.y], boxes[c.y],
                       band_slot[c.y], B)) {
        pairs[COUNTER_NEXT(counters + 2)] = c;
    }
}

// ------------------------------------------------------------------ the merges' box clusters

// THE BOX CLUSTERS OF A MERGE (bridge/exact_detail.hpp, cluster_boxes): each box labelled with
// the smallest index of its component of touching closed boxes. The boxes are listed in the
// join's grid (net_grid_count / net_grid_fill, the boxes as the tree side) and every pair that
// touches is united in a union-find over `parent`. A link only ever points from a root to a
// SMALLER root, so a cluster's root is its smallest box whatever order the work-items run in:
// the labels are the CPU's, by construction. `parent` is read volatile, so a work-item sees
// the links others made (a stale link is still an ancestor, never a wrong cluster).

// The root of box x's cluster, each link halved on the way.
int net_cluster_find(volatile __global int* parent, int x) {
    for (;;) {
        const int next = parent[x];
        if (next == x) {
            return x;
        }
        const int grand = parent[next];
        if (grand != next) {
            atomic_cmpxchg(parent + x, next, grand);
        }
        x = next;
    }
}

// Joins the clusters of boxes a and b at the smaller root, retrying a competing join (the
// CPU's ClusterRoots::unite, step for step).
void net_cluster_unite(volatile __global int* parent, int a, int b) {
    for (;;) {
        a = net_cluster_find(parent, a);
        b = net_cluster_find(parent, b);
        if (a == b) {
            return;
        }
        if (a < b) {
            const int t = a;
            a = b;
            b = t;
        }
        if (atomic_cmpxchg(parent + a, a, b) == a) {
            return;
        }
    }
}

// Every box its own cluster.
__kernel void net_cluster_init(__global int* parent, const NetParams P) {
    const long k = get_global_id(0);
    if (k < P.n_tree) {
        parent[k] = (int)k;
    }
}

// One work-item per box i: every wide box (kept out of the grid) and every box j > i listed in
// a cell its box meets -- each pair tested once, in the cell of the lower-left corner of the
// two boxes' common part -- united with i where the closed boxes touch.
__kernel void net_cluster_pairs(__global const int4* boxes, __global const int* starts, __global const int* items,
                                __global const int* wide, volatile __global int* parent, const NetParams P) {
    const long r = get_global_id(0);
    if (r >= P.n_tree) {
        return;
    }
    const int i = (int)r;
    const int4 a = boxes[i];
    for (long w = 0; w < P.n_wide; ++w) {
        const int j = wide[w];
        if (j != i && net_boxes_meet(a, boxes[j])) {
            net_cluster_unite(parent, i, j);
        }
    }
    if (!net_in_grid(a, &P)) {
        return;  // a wide box: the boxes in the grid test it, and it tested the wide ones above
    }
    const int cs = (int)P.cs, nx = (int)P.nx, ny = (int)P.ny;
    const int cx1 = cell_of(a.x, P.gx0, cs, nx), cx2 = cell_of(a.z, P.gx0, cs, nx);
    const int cy1 = cell_of(a.y, P.gy0, cs, ny), cy2 = cell_of(a.w, P.gy0, cs, ny);
    for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
            const int cell = cy * nx + cx;
            for (int s = starts[cell]; s < starts[cell + 1]; ++s) {
                const int j = items[s];
                if (j <= i) {
                    continue;
                }
                const int4 b = boxes[j];
                if (!net_boxes_meet(a, b) || cell_of(max(a.x, b.x), P.gx0, cs, nx) != cx ||
                    cell_of(max(a.y, b.y), P.gy0, cs, ny) != cy) {
                    continue;
                }
                net_cluster_unite(parent, i, j);
            }
        }
    }
}

// One work-item per box, once every union is done: its label, the root of its cluster.
__kernel void net_cluster_labels(volatile __global int* parent, const NetParams P) {
    const long k = get_global_id(0);
    if (k < P.n_tree) {
        parent[k] = net_cluster_find(parent, (int)k);
    }
}

// ------------------------------------------------------------------ the merges' Manhattan union

// THE UNION OF A CLUSTER OF RECTANGLES ON A COMPRESSED GRID (bridge/manhattan_union.cpp): the
// boxes arrive as vertex indices of the grid of their distinct x and y values (nx x ny
// vertices); a difference grid and its two running sums count the boxes over every cell, and
// the vertices where the union's boundary turns are listed for the host, which walks them into
// rings. Integers only: the union is exact.

// The launch parameters of one union; every field 8 bytes (lane/driver.cpp, UnionParams).
typedef struct {
    long n_boxes, nx, ny, corner_capacity;
} UnionParams;

// One work-item per box: +1 at its lower-left and upper-right vertex, -1 at the other two.
__kernel void net_union_mark(__global const int4* boxes, __global int* grid, const UnionParams P) {
    const long k = get_global_id(0);
    if (k >= P.n_boxes) {
        return;
    }
    const int4 b = boxes[k];
    atomic_add(grid + (long)b.y * P.nx + b.x, 1);
    atomic_add(grid + (long)b.y * P.nx + b.z, -1);
    atomic_add(grid + (long)b.w * P.nx + b.x, -1);
    atomic_add(grid + (long)b.w * P.nx + b.z, 1);
}

// One work-item per row of vertices: the running sum along x.
__kernel void net_union_rows(__global int* grid, const UnionParams P) {
    const long j = get_global_id(0);
    if (j >= P.ny) {
        return;
    }
    __global int* row = grid + j * P.nx;
    int sum = 0;
    for (long i = 0; i < P.nx; ++i) {
        sum += row[i];
        row[i] = sum;
    }
}

// One work-item per column: the running sum along y. Then grid[j * nx + i] counts the boxes
// over cell (i, j), between vertices i and i + 1 along x and j and j + 1 along y.
__kernel void net_union_columns(__global int* grid, const UnionParams P) {
    const long i = get_global_id(0);
    if (i >= P.nx) {
        return;
    }
    int sum = 0;
    for (long j = 0; j < P.ny; ++j) {
        sum += grid[j * P.nx + i];
        grid[j * P.nx + i] = sum;
    }
}

// Whether cell (i, j) is covered: a cell of the grid with a box over it (1) or not (0).
int net_union_covered(__global const int* grid, long i, long j, const UnionParams* P) {
    return i >= 0 && j >= 0 && i < P->nx - 1 && j < P->ny - 1 && grid[j * P->nx + i] > 0 ? 1 : 0;
}

// One work-item per vertex (i, j): listed where the union's boundary turns -- one or three of
// the four cells around it covered -- as (i, j, cells): bit 0 the cell below-left, 1
// below-right, 2 above-left, 3 above-right. Two cells covered diagonally (the union touching
// itself at a point) are counted in counters[1]; counters[0] counts the corners, and a full
// output keeps counting, so the host sees the room it needs.
__kernel void net_union_corners(__global const int* grid, __global int4* corners, __global counter_t* counters,
                                const UnionParams P) {
    const long v = get_global_id(0);
    if (v >= P.nx * P.ny) {
        return;
    }
    const long i = v % P.nx, j = v / P.nx;
    const int a = net_union_covered(grid, i - 1, j - 1, &P), b = net_union_covered(grid, i, j - 1, &P);
    const int c = net_union_covered(grid, i - 1, j, &P), d = net_union_covered(grid, i, j, &P);
    const int covered = a + b + c + d;
    if (covered == 2 && a == d) {
        COUNTER_NEXT(counters + 1);
        return;
    }
    if (covered != 1 && covered != 3) {
        return;
    }
    const counter_t slot = COUNTER_NEXT(counters);
    if (slot < (counter_t)P.corner_capacity) {
        corners[slot] = LANE_INT4((int)i, (int)j, a | (b << 1) | (c << 2) | (d << 3), 0);
    }
}

// DENSITY'S WINDOW SUMS (port/p6/density_routed.hpp): a grid of rows x cols int64 cells (row-major)
// summed over windows of wr x wc cells placed every sr x sc cells, all modulo 2^64 (the host
// proves no window's sum leaves int64, so the modular sums are the integer ones). Integers only:
// exact by construction.

// The launch parameters of one window sum; every field 8 bytes (lane/driver.cpp, WindowParams).
typedef struct {
    long rows, cols, wr, wc, sr, sc, out_rows, out_cols;
} WindowParams;

// One work-item per row of cells: the running sum along the row, in place.
__kernel void net_density_rows(__global ulong* table, const WindowParams P) {
    const long r = get_global_id(0);
    if (r >= P.rows) {
        return;
    }
    __global ulong* row = table + r * P.cols;
    ulong sum = 0;
    for (long c = 0; c < P.cols; ++c) {
        sum += row[c];
        row[c] = sum;
    }
}

// One work-item per column: the running sum down the column. Then table[r * cols + c] sums the
// cells of rows 0..r and columns 0..c (the summed-area table).
__kernel void net_density_columns(__global ulong* table, const WindowParams P) {
    const long c = get_global_id(0);
    if (c >= P.cols) {
        return;
    }
    ulong sum = 0;
    for (long r = 0; r < P.rows; ++r) {
        sum += table[r * P.cols + c];
        table[r * P.cols + c] = sum;
    }
}

// One work-item per window (out_rows x out_cols, row-major): its sum from the table's four
// corners, a row or column before the grid's first counting zero.
__kernel void net_density_sums(__global const ulong* table, __global ulong* out, const WindowParams P) {
    const long w = get_global_id(0);
    if (w >= P.out_rows * P.out_cols) {
        return;
    }
    const long r0 = (w / P.out_cols) * P.sr, c0 = (w % P.out_cols) * P.sc;
    const long r1 = r0 + P.wr - 1, c1 = c0 + P.wc - 1;
    ulong sum = table[r1 * P.cols + c1];
    if (r0 > 0) {
        sum -= table[(r0 - 1) * P.cols + c1];
    }
    if (c0 > 0) {
        sum -= table[r1 * P.cols + c0 - 1];
    }
    if (r0 > 0 && c0 > 0) {
        sum += table[(r0 - 1) * P.cols + c0 - 1];
    }
    out[w] = sum;
}
)NETS";

}  // namespace davinci::checks::lane
