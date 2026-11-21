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

#include "geometry/types.hpp"

#include <atomic>
#include <cstdint>
#include <vector>
#include <utility>
#include <unordered_set>

namespace davinci::filtering {

struct RelationPathBBox {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    bool valid = false;
};

struct PreparedPolygonMembership {
    const geometry::LayerPolygons* layer = nullptr;
    std::vector<std::vector<int32_t>> groups;
    std::vector<uint64_t> group_hashes;
    mutable bool hash_set_ready = false;
    mutable std::unordered_set<uint64_t> hash_set;
};

struct PreparedPolygonRelation {
    const geometry::LayerPolygons* primary = nullptr;
    const geometry::LayerPolygons* secondary = nullptr;
    std::vector<std::vector<int32_t>> primary_groups;
    std::vector<RelationPathBBox> primary_bboxes;
    std::vector<int32_t> primary_ring_to_group;
    std::vector<std::vector<int32_t>> secondary_groups;
    std::vector<int32_t> secondary_ring_to_group;
    std::vector<uint64_t> relation_pairs;

    mutable bool primary_to_secondary_ready = false;
    mutable bool secondary_to_primary_ready = false;
    mutable std::vector<std::vector<int32_t>> primary_to_secondary;
    mutable std::vector<std::vector<int32_t>> secondary_to_primary;
};

PreparedPolygonRelation prepare_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

// All intersecting or touching secondary polygon groups per primary group.
// Reuses the exact streamed predicate and one index for the whole column.
// Both sides are numbered by the sets' own rows (hull order), also where a
// row of fewer than three vertices takes no part (it meets nothing).
std::vector<std::vector<int32_t>> interacting_polygon_groups(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

// Sparse row candidates over one argument index. Group numbers match the
// bridge's polygon rows; boundary contact is included in the closed boxes.
struct PolygonRelationCandidates {
    std::vector<std::vector<int32_t>> primary_groups, secondary_groups, rows;
};
PolygonRelationCandidates polygon_relation_candidates(
    const geometry::LayerPolygons& primary, const geometry::LayerPolygons& secondary);
// Copy only the requested groups, retaining path order and ring topology.
geometry::LayerPolygons polygon_relation_subset(const geometry::LayerPolygons& layer,
    const std::vector<std::vector<int32_t>>& groups, const std::vector<int32_t>& rows);
// Deterministic work accounting for regression tests, independent of timing.
inline std::atomic<int64_t> polygon_relation_work{0};
inline std::atomic<int64_t> polygon_relation_dense_queries{0};
inline int64_t polygon_relation_work_count() { return polygon_relation_work.load(); }
inline int64_t polygon_relation_dense_query_count() { return polygon_relation_dense_queries.load(); }

PreparedPolygonMembership prepare_polygon_membership(
    const geometry::LayerPolygons& layer
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_members_and_nonmembers_by_polygon_relation(
    const PreparedPolygonMembership& primary,
    const PreparedPolygonMembership& secondary
);

geometry::LayerPolygons select_members_by_polygon_relation(
    const PreparedPolygonMembership& primary,
    const PreparedPolygonMembership& secondary
);

geometry::LayerPolygons select_nonmembers_by_polygon_relation(
    const PreparedPolygonMembership& primary,
    const PreparedPolygonMembership& secondary
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_in_and_out_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_members_and_nonmembers_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

geometry::LayerPolygons select_members_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

geometry::LayerPolygons select_nonmembers_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_outside_and_not_outside_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_interacting_and_not_interacting_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_overlapping_and_not_overlapping_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_covering_and_not_covering_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_outside_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

geometry::LayerPolygons select_not_outside_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

geometry::LayerPolygons select_inside_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

geometry::LayerPolygons select_not_inside_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary
);

geometry::LayerPolygons select_overlapping_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_overlapping_by_polygon_relation(
    const PreparedPolygonRelation& relation,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_not_overlapping_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_not_overlapping_by_polygon_relation(
    const PreparedPolygonRelation& relation,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_interacting_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_interacting_by_polygon_relation(
    const PreparedPolygonRelation& relation,
    int64_t min_count,
    int64_t max_count
);

std::vector<uint8_t> compute_interacting_path_mask_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_not_interacting_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_not_interacting_by_polygon_relation(
    const PreparedPolygonRelation& relation,
    int64_t min_count,
    int64_t max_count
);

// A COUNTED interaction (`interacting(other, n..m)` and its negation) whose
// argument is much larger than its receiver is answered streamed: only the
// receiver is indexed, and each argument polygon is visited once
// (`select_interacting_streamed`). These bound when: the argument has at
// least kStreamedInteractingMinArgument rings and at least
// kStreamedInteractingRatio times the receiver's.
inline constexpr size_t kStreamedInteractingMinArgument = 1u << 16;
inline constexpr size_t kStreamedInteractingRatio = 8;

// Whether the streamed form is used where it applies. Only a test or an A/B
// measurement turns it off: the answers are the same either way.
inline std::atomic<bool> streamed_interacting_in_force{true};
// Turns it on or off for calls made from now on; returns the setting it
// replaces. For tests and A/B runs only.
inline bool set_streamed_interacting(bool on) {
    return streamed_interacting_in_force.exchange(on, std::memory_order_relaxed);
}
// How many selections the streamed form has answered since the process
// started (for tests and the route's report).
inline std::atomic<std::int64_t> streamed_interacting_calls{0};
inline std::int64_t streamed_interacting_count() {
    return streamed_interacting_calls.load(std::memory_order_relaxed);
}
// How many streamed attempts were abandoned past their work budget (the
// prepared relation answered them).
inline std::atomic<std::int64_t> streamed_interacting_abandoned{0};
inline std::int64_t streamed_interacting_abandoned_count() {
    return streamed_interacting_abandoned.load(std::memory_order_relaxed);
}

// The stream's work budget, in bin entries read and vertices tested: this
// many per argument vertex and per receiver edge, plus a slack; threads add
// their work to the shared total every kWorkFlush units.
inline constexpr std::int64_t kWorkPerArgumentVertex = 128;
inline constexpr std::int64_t kWorkPerReceiverEdge = 64;
inline constexpr std::int64_t kWorkSlack = std::int64_t{1} << 26;
inline constexpr std::int64_t kWorkFlush = std::int64_t{1} << 16;

// Whether `select_interacting_streamed` answers this receiver, argument and
// count window (both inclusive): a window other than [1, unlimited], an
// argument large as above and MERGED (merge_normalized, not sticky raw: the
// prepared relation counts overlapping argument polygons once), both layers
// with valid topology.
bool streamed_interacting_applies(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

// The receiver's polygons (hull with its holes) whose number of argument
// polygons sharing at least one point with them lies in [min_count,
// max_count] (`positive_mode`), or outside it (the negation) -- the same
// rows, in the same order, as the prepared relation's selection. Exact on
// integer coordinates. Memory: O(receiver edges + receiver polygons) and,
// when the argument has holes, 8 B per hole ring; nothing kept afterwards.
// Time: one pass over the argument, each polygon tested against the receiver
// polygons whose box meets its box.
//
// Returns false, `out` unspecified, when it declines: the receiver's index is
// DENSE (its edges or polygon boxes would fill more than 8 bin entries per
// edge or 4 per polygon -- a mesh, long sloped wires, nested corners), or the
// stream passed its work budget (kWorkPerArgumentVertex ...). The caller then
// answers through the prepared relation.
bool select_interacting_streamed(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    bool positive_mode,
    int64_t min_count,
    int64_t max_count,
    geometry::LayerPolygons& out
);

geometry::LayerPolygons select_covering_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_covering_by_polygon_relation(
    const PreparedPolygonRelation& relation,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_not_covering_by_polygon_relation(
    const geometry::LayerPolygons& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
);

geometry::LayerPolygons select_not_covering_by_polygon_relation(
    const PreparedPolygonRelation& relation,
    int64_t min_count,
    int64_t max_count
);

}
