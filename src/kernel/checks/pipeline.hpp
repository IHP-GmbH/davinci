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

// The per-subject-polygon pipelines of the distance checks and the subject
// drivers that gather a subject's local pool. One Scratch per thread, reused from
// subject to subject; a subject with very many edges is run by a team of threads
// (the *_team forms below), every other subject by one. The pipelines decide single
// edge pairs only through the pair rules (checks/pair_rules.hpp).

#pragma once

#include "checks/distance_checks.hpp"
#include "checks/grid.hpp"
#include "checks/pair_rules.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace davinci::checks::detail {

// The frame in which the order of a marker's two parts is read (pipeline.cpp, "which part
// leads"): the linear part (x' = a x + b y, y' = c x + d y; a rotation by a multiple of 90
// degrees, maybe after a mirror) of the map from the edges' frame to the layout's top frame.
// The identity for a flat run; a hierarchical pass that answers a cell in the cell's own
// frame passes the orientation of the cell's placements.
struct OrderFrame {
    int a = 1, b = 0, c = 0, d = 1;
    // whether the map mirrors (a contour then runs the other way in the top frame)
    bool mirrors() const { return a * d - b * c < 0; }
};

struct PipelineParams {
    bool return_edge_rows = false; // negative output carries exact source rows
    const PairRules* rules = nullptr;  // the check's pair rules, owned by the driver
    double d = 0.0;                    // the rule distance in dbu: the pools' and grids' reach
    i64 rule_reach = 0;                // the rule value d in whole dbu (the scan-set count's reach)
    // where the leading part is decided (see OrderFrame): one frame per orientation the
    // answer is placed in; a verdict on which they disagree throws
    OrderFrame order_frames[8];
    int order_frame_count = 1;
    bool different_polygons = false;
    bool with_shielding = true;
    bool near_edge_pools = true;  // hollow subjects gather their pool near their edges
    bool debug = false;           // phase lines for the subjects a thread team runs
    i64 team_min_candidates = static_cast<i64>(1) << 23;  // see CheckOptions
    // The net constraint (CheckOptions::net_match) and the net of every subject group and
    // every intruder group (the same array for the self pool); null under NetMatch::Any.
    NetMatch net_match = NetMatch::Any;
    const i64* subject_nets = nullptr;
    const i64* intruder_nets = nullptr;
};

// Whether a polygon of net `other` belongs to the pool of a subject of net `mine` under
// the constraint `match`. O(1).
inline bool nets_match(NetMatch match, i64 mine, i64 other) {
    switch (match) {
        case NetMatch::Same:
            return mine == other;
        case NetMatch::Different:
            return mine != other;
        default:
            return true;
    }
}

// One layer grouped per polygon: edges clockwise (interior to the right, int64), CSR
// offsets per polygon, the polygon bounding boxes.
struct Polys {
    const Edge* e = nullptr;
    const i64* off = nullptr;
    const BBox* bb = nullptr;
    i64 n = 0;  // polygons
};

// Where the pipeline of a self-pool subject finds its neighbours whole: the layer, its
// polygon-bbox grid, the subject's own index in it, and whether the subject's pool was
// gathered near its edges only (a hollow subject) and so may lack neighbour edges that lie
// in the subject's box grown by d but far from its edges. Read only by the scan-set count
// (pipeline.cpp); null for two-layer checks, whose parts' order never depends on it.
struct Neighbours {
    const Polys* layer = nullptr;
    const Grid* bbox_grid = nullptr;
    i64 subject = -1;
    bool pool_is_partial = false;
};

// A reported pair of pass 0: the marker, the subject edge it came from and the pool
// edge of its partner.
struct Pair {
    Marker m;
    i64 ei, lj;
};

// One contour of a subject polygon as the leading-part order reads it (pipeline.cpp): its
// edge range [lo, hi) in the polygon's edges; `first`, the edge the contour starts with in
// the order frame (from its lowest, then leftmost, vertex there, running with the material
// on the right) and `forward`, whether that run follows the stored edge order (false when
// the order frame mirrors); the start vertex (sx, sy) in the edges' own frame; and whether
// the contour is a hole.
struct ContourPlace {
    i64 lo = 0, hi = 0, first = 0;
    i64 sx = 0, sy = 0;
    bool forward = true;
    bool hole = false;
};

// The two contours of the current subject the leading-part order looked up last (in the
// first order frame), and the size of the subject's scan set (pipeline.cpp; -1 until
// counted). 112 B per thread, emptied at the start of every subject.
struct LeadCache {
    ContourPlace contours[2];
    int contours_known = 0, next_slot = 0;
    i64 scan_set = -1;
};

struct Scratch {
    // the leading-part order's lookups for the current subject (pipeline.cpp)
    LeadCache lead;
    // the subject's local pool
    std::vector<Edge> ledges;
    std::vector<i64> ltags, lown, lrow; // lrow populated only for negative output
    // pass-0 pairs and their shielding verdicts
    std::vector<Pair> pairs;
    std::vector<std::uint8_t> discarded;
    Grid lgrid, sgrid;
    std::vector<i64> lstamp, sstamp, lbuf, sbuf;
    i64 stamp_val = 0;
    // candidate polygons of the current subject, and the set that de-duplicates them
    std::vector<std::int32_t> cand;
    std::vector<std::int32_t> hash_keys;
    std::vector<std::size_t> hash_used;
    // edge-grid candidates of the current subject
    std::vector<i64> gcand;
};

// A delivered marker plus its original two global edge indices. Ordering validates
// only these pairs; returns the number absent from the CPU traversal. O(pool + rows).
using DeviceOrderRow = std::array<i64, 12>;
i64 key_device_subject(Scratch& sc, i64 si, const Polys& polys, const Grid& bbox_grid,
                         const PipelineParams& pp, const std::vector<DeviceOrderRow>& delivered,
                         std::array<std::uint64_t, 3>* keys);

// Positive pair pipeline of one subject against the polygon-bbox grid (SELF / INTRA).
// Appends 10-column rows (first edge, second edge, subject group, partner group).
// With return_edge_rows the last two columns are exact grouped source-edge rows.
void subject_run_pairs(Scratch& sc, i64 si, const Polys& subj, const Polys& intr,
                       const Grid& bbox_grid, const PipelineParams& pp, int pool,
                       std::vector<i64>& out10);

// Positive pair pipeline of one subject against a global intruder-edge grid
// (two-layer checks).
void subject_run_pairs_edge_grid(Scratch& sc, i64 si, const Polys& subj, const Edge* ie,
                                 const std::int32_t* edge_owners,
                                 const std::int32_t* subject_group_props,
                                 const std::int32_t* intruder_group_props,
                                 bool different_properties, const Grid& edge_grid,
                                 const PipelineParams& pp, std::vector<i64>& out10);

// THE SAME TWO PIPELINES FOR ONE BIG SUBJECT, RUN BY A THREAD TEAM: a polygon with
// tens of thousands of edges (a photonics ring, a chip-wide serpentine) used to be one
// serial task while the other threads idled. Here its pass 0 runs by subject-edge
// ranges and its shielding by pair ranges on `team[0 .. threads)` (one Scratch per
// thread; team[0] holds the pool and the grids). The rows appended are identical, in
// the same order, to the single-thread form's. Call from outside any parallel region.
void subject_run_pairs_team(std::vector<Scratch>& team, int threads, i64 si, const Polys& subj,
                            const Polys& intr, const Grid& bbox_grid, const PipelineParams& pp,
                            int pool, std::vector<i64>& out10);
void subject_run_pairs_edge_grid_team(std::vector<Scratch>& team, int threads, i64 si,
                                      const Polys& subj, const Edge* ie,
                                      const std::int32_t* edge_owners,
                                      const std::int32_t* subject_group_props,
                                      const std::int32_t* intruder_group_props,
                                      bool different_properties, const Grid& edge_grid,
                                      const PipelineParams& pp, std::vector<i64>& out10);

// How many threads a subject of `subject_edges` edges is worth (1 = run it alone, in a
// block with other subjects), out of `threads`.
i64 team_size_for(i64 subject_edges, int threads);

}  // namespace davinci::checks::detail
