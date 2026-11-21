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
#include "bridge/distance.hpp"
#include <memory>
#include "hier/resolve.hpp"

namespace davinci::port::p4 {
std::vector<std::int64_t> deep_edge_rows(const hier::ResolvePlan<std::int64_t>& plan,
    const std::vector<std::int64_t>& x1, const std::vector<std::int64_t>& y1,
    const std::vector<std::int64_t>& x2, const std::vector<std::int64_t>& y2,
    const std::vector<std::int64_t>& owners, const std::vector<std::int64_t>& cells,
    const std::vector<double>& angles, const std::vector<double>& magnifications,
    const std::vector<std::int64_t>& mirrors, const std::vector<std::int64_t>& multiplicity,
    std::uint64_t budget, bool placements_only = false);
struct NetRings {
    std::vector<std::int64_t> x, y, sizes, labels;
};
// Prove one owner per label across the concatenated operands. Scope -2 means
// multiple label owners; -1 means both operands are empty. The second value
// is the shared encoding stride. An empty vector declines the proof.
std::vector<std::int64_t> local_net_scope(const std::vector<std::int64_t>& owners,
    const std::vector<std::int64_t>& cells, const std::vector<std::int64_t>& labels);
// Both operands participate in this proof. A reused ancestor frame may use
// its row's full path only when one owner supplies that label and has exactly
// one placed path into the declared frame. False means the proof declined.
bool row_net_frames(const hier::ResolvePlan<std::int64_t>& plan,
    const std::vector<std::int64_t>& owners, const std::vector<std::int64_t>& cells,
    const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& frames,
    const std::vector<std::int64_t>& multiplicity, std::vector<std::int64_t>& out);
NetRings local_net_rings(const hier::ResolvePlan<std::int64_t>& plan,
    const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& y,
    const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& owners,
    const std::vector<std::int64_t>& cells, const std::vector<double>& angles,
    const std::vector<double>& magnifications, const std::vector<std::int64_t>& mirrors,
    const std::vector<std::int64_t>& multiplicity, const std::vector<std::int64_t>& labels,
    const std::vector<std::int64_t>& frames, std::uint64_t budget, bool narrow,
    std::int64_t scope_cell = -1, std::int64_t label_stride = 0);
std::unique_ptr<api::PolygonSet> merge_net_rings(std::uint32_t key,
    const std::vector<std::int64_t>& x, const std::vector<std::int64_t>& y,
    const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& labels,
    std::vector<std::int64_t>& polygon_labels);
// Work counter since load: the merge-engine calls merge_net_rings made (one
// per call, whatever the net count) -- for scaling tests.
std::int64_t net_merge_calls();
// Work counter since load: the placement-walk frames deep_edge_rows visited
// (one walk per distinct owner cell, not per row) -- for scaling tests.
std::int64_t projection_frame_count();
// Two-bound expressions run over a single collected edge stream. Output is
// clockwise edge rows, with every subtraction keyed by its scanner edge.
std::vector<std::int64_t> expression(api::PolygonSet& subject, api::PolygonSet* partner,
    checks::CheckOptions options, std::int64_t below, std::int64_t start,
    bool mode_or, bool both_edges, bool copy_props, const std::vector<std::int64_t>& subject_nets,
    const std::vector<std::int64_t>& partner_nets);
std::vector<std::int64_t> edge_expression(api::EdgeSet& subject, api::EdgeSet* partner,
    checks::CheckOptions options, std::int64_t below, std::int64_t start,
    bool mode_or, bool both_edges);
std::vector<std::int64_t> distance_rows(const std::int64_t* columns, std::int64_t n,
    std::int64_t lo, std::int64_t hi, bool negate);
std::vector<std::int64_t> edge_windows(api::PolygonSet& region,
    std::int64_t reach, std::int64_t sloped_reach);
std::vector<std::int64_t> edge_windows_rows(const std::int64_t* rows, std::int64_t n, std::int64_t reach);
std::vector<std::int64_t> ring_boxes(const std::int64_t* x, const std::int64_t* y,
    const std::int64_t* sizes, std::int64_t n);
std::unique_ptr<api::PolygonSet> grown_boxes(api::PolygonSet& region, std::int64_t reach);
std::vector<unsigned char> symmetry(std::int64_t n, bool flag);
bool top_net_labels(const std::vector<std::int64_t>& labels,
    const std::vector<std::int64_t>& frames, std::int64_t top);
bool singleton_net_labels(const std::vector<std::int64_t>& labels,
    const std::vector<std::int64_t>& frames, const std::vector<std::int64_t>& multiplicity);
}
