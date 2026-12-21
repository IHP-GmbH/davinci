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

// Polygon distance checks (width, space, notch, isolated, separation, overlap,
// enclosing, enclosed): for every subject polygon, the pairs of its edges and its
// neighbours' edges that face each other closer than the rule value, cut to the
// parts that do, with the pairs another edge stands between dropped (shielding).
// This module finds the candidate pairs, offers the shields and assembles the answer;
// whether one pair violates, and whether one edge shields it, is decided by the pair
// rules alone (checks/pair_rules.hpp), whose answers are validated against the stored
// answers of the oracle (KLayout 0.30.9).
//
// A self-contained span API: edges as int32 or int64 (N, 4) row-major
// [x1 y1 x2 y2] with one polygon id per edge, counter-clockwise (polygon
// interior to the LEFT of each edge), in; pair arrays out. No Python objects, no
// files, no global state. It may be called for one cell or for a whole layer,
// from any thread; it uses OpenMP internally and its output is the same, row for
// row, for every thread count.
//
// BUILD REQUIREMENT. The sources of this module (src/checks/*.cpp) must be compiled with
//     -fwrapv -ffp-contract=off      and never with -ffast-math
// -fwrapv: int64 overflow wraps (an int32-extreme edge overflows its side products), and the
// answers were validated with wrapping arithmetic.
// -ffp-contract=off: every double product and sum is rounded on its own. -march=native enables FMA
// and GCC contracts a*b+c into one fused operation by default, which moves results by 1 dbu.
// python/setup.py adds
// both flags to these sources; any other build system that compiles them carries both.
//
// Errors are reported as exceptions (std::invalid_argument for a bad
// argument); none escapes an OpenMP region.

#pragma once

#include "bridge/cancellation.hpp"

#include "checks/pair_rules.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace davinci::checks {

// Where a subject's partner edges come from.
constexpr int POOL_TWO_LAYER = 0;  // the other layer (separation, overlap, enclosing, enclosed)
constexpr int POOL_SELF = 1;       // the same layer, any polygon (space, isolated)
constexpr int POOL_INTRA = 2;      // the subject's own polygon (width, notch)

// The comparison of a check: "<" or "<=" the rule value (the "<=" form adds one dbu).
enum class CompareOp { Lt, Le };

// Which polygons a subject meets under a net constraint. With Same or Different a
// subject's view holds only the polygons whose net is equal to (Same) or differs from
// (Different) the subject's own: the others neither pair with it nor shield its pairs
// there. The subject's own edges stay in its view either way -- they shield -- but its
// intra-polygon pairs are pairs of one net, so Different drops them. Under Different
// in a single-layer pool a pair of two nets is judged from both of its polygons' views
// and dropped only when shielded in both (detail::pair_is_shielded); a two-layer pair
// has one view, its subject's.
enum class NetMatch { Any, Same, Different };

// One side of a check: the edges of one layer.
struct EdgeSpan {
    const void* edges = nullptr;                // (n, 4) row-major; int32 or int64 per `coords64`
    const void* poly_ids = nullptr;             // (n,) int32 or int64 per `ids64`
    const std::int32_t* property_ids = nullptr; // (n,) optional, one property id per edge
    // Optional, read under a net constraint: the net of every polygon, indexed by the
    // polygon id the edges carry (so it holds at least max(poly_ids) + 1 values).
    const std::int64_t* polygon_nets = nullptr;
    std::int64_t polygon_net_count = 0;
    std::int64_t n = 0;
    bool coords64 = false;
    bool ids64 = false;
};

// One check: what it asks of every pair (the pair rules' query, checks/pair_rules.hpp)
// and how the pipeline finds and runs the pairs.
struct CheckOptions {
    // Stable layer handles for run-local output-density history; zero means anonymous.
    std::array<std::uint64_t, 2> lane_layers{};
    bridge::Cancellation cancel; // Borrowed attempt token; default leaves eager checks unchanged.
    // Across which side the subject's and the partner's edges face (DISTANCE_SPEC s.2).
    FacingSide subject_faces = FacingSide::Empty;
    FacingSide partner_faces = FacingSide::Empty;
    int pool = POOL_TWO_LAYER;
    double rule_dbu = 0.0;         // the rule value d, a whole number of dbu
    double one_dbu = 1.0;          // what "<=" adds to it
    bool different_polygons = false;
    Metric metric = Metric::Euclidean;
    double angle_limit_deg = 90.0;
    ZeroDistance zero_distance = ZeroDistance::Touching;
    std::int64_t min_proj_dbu = 0;
    std::int64_t max_proj_dbu = -1;
    bool with_shielding = true;
    bool whole_edges = false;
    unsigned rect_modes = 0; // bits in public mode order
    bool negative = false; // complement first, rectangle filter afterwards
    bool return_source_ids = false;
    bool return_edge_ids = false; // attributed expression subtraction: stable scanner edge rows
    bool drop_lonely = true; // negative two-layer output excludes subjects without a nearby partner
    bool different_properties = false; // two-layer: equal-property intruders are invisible
    // The receivers are polygon layers (shapes): a two-layer separation leaves a subject's own
    // boundary drawn on the other layer out of its pool (PipelineParams::twin_edge_owner). An
    // edge collection has no shapes: its checks set this false and pair every edge.
    bool polygon_shapes = true;
    // self and two-layer pools: the net constraint (both spans carry polygon_nets)
    NetMatch net_match = NetMatch::Any;
    int threads = 0;              // 0 = omp_get_max_threads()
    bool debug = false;            // phase lines on stdout (DAVINCI_DISTANCE_ENGINE_DEBUG)
    // Neither of the next two changes the answer -- only how the work is spread:
    // a subject polygon with very many edges is run by a thread team instead of one
    // thread, and a hollow subject (a frame, a ring) gathers its pool near its edges
    // instead of over its whole bounding box. Off reproduces the earlier schedule, for
    // measurement and for the tests that prove the answers identical.
    bool split_big_subjects = true;
    bool near_edge_pools = true;
    // Where a shield verdict that depends on the order of a marker's parts is decided: the
    // linear maps (x' = m[0] x + m[1] y, y' = m[2] x + m[3] y; an orthogonal rotation,
    // maybe after a mirror) from the edges' frame to the layout's top frame, one per
    // orientation the answer is placed in -- the identity alone for a flat run, a cell's
    // placement orientations for an answer computed in the cell's frame. When the frames
    // disagree on such a verdict for a pair of one polygon, the check throws
    // std::runtime_error (one answer cannot be right in all of them).
    int order_frames[8][4] = {{1, 0, 0, 1}};
    int order_frame_count = 1;
    // The estimated pass-0 candidate visits from which a big subject is worth a team
    // (below it the team's per-thread stamps cost more than the split saves). 0 forces
    // the team for every big subject -- for the tests that exercise it.
    std::int64_t team_min_candidates = static_cast<std::int64_t>(1) << 23;
    // The device lane (checks/lane/lane.hpp): the device bytes a self-pool check may use
    // there, 0 = the CPU pipeline alone. The answer is the same either way (a set): the
    // lane answers the subjects it can decide, the CPU pipeline the rest.
    std::int64_t lane_budget_bytes = 0;
    // ... and the fewest subject edges (after grouping) a check must hold to go there: a
    // caller that runs many problems of mixed size with one set of options (the
    // hierarchical pass) sends only the large ones.
    std::int64_t lane_min_edges = 0;
};

// Surviving violation pairs, or (edge, reversed edge) under negative output. `first` / `second` are
// (rows, 4) int64, clockwise (interior to the RIGHT of each edge): the near parts of
// the two edges, as the markers report them. With `return_source_ids` the polygon id
// of the subject and of the intruder body of every row.
struct PositiveResult {
    std::vector<std::int64_t> first;
    std::vector<std::int64_t> second;
    std::vector<std::int32_t> subject_source_ids;
    std::vector<std::int32_t> intruder_source_ids;
    std::int64_t rows = 0;
};

// Whether DAVINCI_DISTANCE_ENGINE_DEBUG asks for phase lines (and the check has at
// least DAVINCI_DISTANCE_ENGINE_DEBUG_MIN_EDGES edges): feed it to CheckOptions::debug.
bool distance_debug_enabled(std::int64_t edge_count);

// The positive check "<" / "<=" (op = Lt / Le): every violation pair of `subject`
// against `intruder` (the same span for the single-layer pools), in `result`.
// Cost: one grid build per side, then per subject polygon a pool gathered from the
// grid and one grid query per subject edge -- bounded by what lies within d.
void positive_check_pairs(CompareOp op, const EdgeSpan& subject, const EdgeSpan& intruder,
                          const CheckOptions& options, PositiveResult& result);

// Whether a two-layer raw-edge check has no possible marker (proof only: it
// neither groups nor widens the subject edges and materialises no marker).
// Edges here are int32 (n, 4), counter-clockwise. `op` is Lt or Le.
bool raw_positive_check_is_empty(CompareOp op, const EdgeSpan& subject, const EdgeSpan& intruder,
                                 const CheckOptions& options);

}  // namespace davinci::checks
