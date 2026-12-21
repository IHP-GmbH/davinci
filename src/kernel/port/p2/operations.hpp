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

#pragma once
#include "api/polygon_set.hpp"
#include "api/edge_set.hpp"
#include "hier/index.hpp"
#include <memory>
#include <string>
#include <utility>
#include <vector>
namespace davinci::connectivity {
struct RingSpan;
}
namespace davinci::bridge {
class PreparedEdgeClip;
struct ClipCutters;
}
namespace davinci::port::p2 {
// The split route and graph projections share this contract. The relation
// columns name the two native selections; their outputs reference those rows.
std::vector<std::string> split_contract(const std::string& command, const std::string& kind);
// A shared identity-owned cell occurring exactly once, or -1. Whole-column
// admission preserves source-frame crossing rounding without per-row interface work.
int64_t single_cell(const int64_t* first, size_t n_first, const int64_t* second, size_t n_second,
                    const int64_t* cells, size_t variants, const int64_t* identities,
                    const int64_t* multiplicity, size_t n_cells, int64_t top);
bool regular_sizing(const double* angles, const double* magnifications, size_t variants, bool anisotropic);
std::unique_ptr<api::PolygonSet> polygons(api::PolygonSet& a, api::PolygonSet& b,
                                        const std::string& op, int64_t lo, int64_t hi);
std::unique_ptr<api::EdgeSet> clip(api::EdgeSet& edges, api::PolygonSet& region, const std::string& op);
// The same clip with the parts' material supplied: `material` is `region`'s
// merge already held by the caller (null: merged here), so the parts do not
// merge the argument a second time.
std::unique_ptr<api::EdgeSet> clip(api::EdgeSet& edges, api::PolygonSet& region, const std::string& op,
                                   api::PolygonSet* material);
// The parts (`inside_part` / `outside_part`) with the argument's rows given as a ring stream
// beside its merge: no ring set is built over the rows (bridge::clip_edges_with_ring_cutters).
// nullptr for another operation or a stream past int32: the caller clips as above.
std::unique_ptr<api::EdgeSet> clip_ring_cutters(api::EdgeSet& edges, const connectivity::RingSpan& raw,
                                                const std::string& op, api::PolygonSet& material);
// The same in two calls (bridge::prepare_edge_clip): the stream may be freed before run().
// `outline`: `edges` are a merged polygon set's edges; `whole`: `raw` is all of the material's
// rows (bridge::prepare_edge_clip).
std::unique_ptr<bridge::PreparedEdgeClip> prepare_clip_ring_cutters(api::EdgeSet& edges,
                                                                    const connectivity::RingSpan& raw,
                                                                    const std::string& op,
                                                                    api::PolygonSet& material,
                                                                    bool outline = false, bool whole = false);
// The same with the argument's cutters found once for every subject (bridge::clip_cutters, from
// all of its rows) and kept by the caller: no stream is read (bridge::prepare_edge_clip_held).
std::unique_ptr<bridge::PreparedEdgeClip> prepare_clip_held_cutters(api::EdgeSet& edges,
                                                                    const bridge::ClipCutters& cutters,
                                                                    const std::string& op, bool outline = false);
std::unique_ptr<api::EdgeSet> edges(api::EdgeSet& a, api::EdgeSet& b,
                                   const std::string& op);
std::unique_ptr<api::PolygonSet> merge(api::PolygonSet& a, int64_t count);
// The region covered by at least `count` (>= 2) of a ring stream's sources (one
// ring per source, product convention, int64), merged, in ONE coverage sweep:
// every source winds 0 or 1 (a self-crossing ring is resolved into pieces with
// disjoint interiors; an ordinary ring is used as drawn), and count - 1
// negative bounding boxes lower the baseline, so the positive fill is exactly
// coverage >= count. `resolved_self_crossing` reports whether a source had to
// be resolved (its crossings may then have been snapped once). Empty when no
// ring has three vertices.
std::unique_ptr<api::PolygonSet> coverage_at_least(uint32_t layer_key, const int64_t* x, const int64_t* y,
                                                   const int64_t* sizes, size_t rings, int64_t count,
                                                   bool& resolved_self_crossing);
// Work counters of the counted sweeps since load: (vertices handed to all
// sweeps, the most vertices one sweep was handed) -- for scaling tests.
std::pair<int64_t, int64_t> coverage_work();
std::vector<int64_t> identity(api::PolygonSet& a, api::PolygonSet& b, bool negate);
// A MERGE'S CONTRIBUTOR GROUPS as one column: the source rows of merged
// polygon i are rows[start[i] .. start[i + 1]), ascending. Rows are int32,
// as the polygon relation numbers them.
struct ContributorGroups {
    std::vector<int64_t> start{0};
    std::vector<int32_t> rows;
};
// The groups by the whole-column interaction walk (touch included) of
// `result` against `source`.
ContributorGroups contributors(api::PolygonSet& source, api::PolygonSet& result);
// What one merge_with_groups did: its clusters, those whose rows were taken
// as they stand, those refined by the walk, and the rows of those.
struct MergeGroupWork {
    int64_t clusters = 0, shortcut = 0, refined = 0, refined_rows = 0;
};
// The merge (count 1; merge(source, 1) path for path) and its contributor
// groups (the walk's, row for row), from the merge's own clusters: a cluster
// whose rows all bound area and which wrote ONE polygon has exactly its rows
// as that polygon's contributors -- each lies inside it, and a row touching it
// has a box touching the cluster's -- so only the other clusters (several
// polygons, or a row of no area that may touch none) are walked, together, in
// one call over just their rows and polygons.
std::unique_ptr<api::PolygonSet> merge_with_groups(api::PolygonSet& source, ContributorGroups& groups,
                                                   MergeGroupWork& work);
std::unique_ptr<api::PolygonSet> raw_sized(api::PolygonSet& source,
                                         int64_t dx, int64_t dy, int32_t mode);
std::unique_ptr<api::PolygonSet> raw_holes(api::PolygonSet& source);
// How many raw sizings one per-frame sizer call has answered since load (tests).
int64_t raw_sized_frame_answer_count();
// How many whole-layer engine calls source_boolean has made since load (tests:
// the same for 10x the rows -- no per-row boolean).
int64_t source_boolean_engine_call_count();
std::unique_ptr<api::EdgeSet> edge_relation(api::EdgeSet& a, api::EdgeSet& b,
                                          const std::string& op, int64_t lo, int64_t hi);
std::unique_ptr<api::EdgeSet> edge_relation(api::EdgeSet& a, api::PolygonSet& b,
                                          const std::string& op, int64_t lo, int64_t hi);
std::unique_ptr<api::PolygonSet> sized(api::PolygonSet& source,
                                     int64_t dx, int64_t dy, int32_t mode);
std::unique_ptr<api::PolygonSet> source_boolean(api::PolygonSet& a, api::PolygonSet& b,
                                               const std::string& op, bool swap_and);
// Each edge's closed box (x0, y0, x1, y1), int64, in Edges.rows()' order: the subject windows of
// a near projection, read straight from the set.
std::vector<int64_t> edge_windows(api::EdgeSet& edges);
// (source_boolean(a, b, "and"), source_boolean(a, b, "not")) from one merge of each operand.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
source_andnot(api::PolygonSet& a, api::PolygonSet& b);
std::vector<int64_t> selected_rows(api::PolygonSet& source, api::PolygonSet& subset);
std::unique_ptr<api::PolygonSet> polygon_edge_relation(api::PolygonSet& a,api::EdgeSet& b,
                                                       const std::string& op,int64_t lo,int64_t hi);
ContributorGroups component_contributors(api::PolygonSet& source,api::PolygonSet& result);
}
