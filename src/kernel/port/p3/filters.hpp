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
#include "port/p3/column_owner.hpp"
#include "port/p4/pair_rows.hpp"
#include "port/p8/columns.hpp"
#include "bridge/rings.hpp"
#include <string>
#include <vector>

namespace davinci::hier { class MergeAudit; }
namespace davinci::bridge { class PairColumns; }

namespace davinci::port::p3 {
struct Window {
    std::string lo, hi;
    bool inclusive = false;
    bool negate = false;
};
struct WeightPlan {
    RowView cell, level, mult;
    RowView sp, sr, ap, ar, ac, an;
    p8::Column mag;
    void bind_magnitudes(const void* data, int64_t count, int64_t stride, int type) {
        mag = {data, count, stride, type};
    }
    int64_t top = 0;
};
struct CornerBound {
    bool upper = false;
    int constant = -1;
    int64_t p = 0, q = 0;
};
struct CornerRows {
    std::vector<int64_t> first, second;
};
void validate_select_index(RowView rows, int64_t size);
hierarchy::TypedSpan variant_constant(size_t count, int64_t value);
void marker_pairs(RowView first, RowView second, bool wide, bridge::PairColumns& out,
                  std::vector<uint8_t>& symmetric);
// Off-grid vertex markers (x, y, x, y a vertex). A merged layer (raw false)
// is read by the region's own vertex walk, PolygonSet::ongrid_points, over
// its merged rings; a raw layer row by row, a row with a cut line split alone.
std::vector<int64_t> grid_points(api::PolygonSet& rows, int64_t gx, int64_t gy, bool raw);
// The corners of a MERGED layer whose interior angle lies in [lo, hi)
// degrees (or outside it with negate), as KLayout's with_angle orders them:
// `first` runs into the corner, `second` leaves it, clockwise. Bounds are
// clamped to [0, 360]; hi below lo keeps nothing. One call to the region's
// corner walk (operations::build_corner_edge_columns) over its merged rings,
// read in place; 64 B a selected corner.
CornerRows merged_corners(api::PolygonSet& rows, double lo, double hi, bool negate);
// The corners of an explicitly RAW layer (raw must be true), row by row, with
// exact integer bounds.
CornerRows corners(api::PolygonSet& rows, const CornerBound& lo, const CornerBound& hi, bool negate, bool raw);
std::pair<std::string, std::string> weighted_totals(api::PolygonSet& rows,
    RowView owners, const WeightPlan& plan);
std::pair<std::string, std::string> image_totals(api::PolygonSet& rows);
std::vector<int64_t> payload_groups(api::PolygonSet& rows);
std::vector<int64_t> filter(api::PolygonSet& set, const std::string& measure, const Window& window);
std::vector<int64_t> audited_filter(const hier::MergeAudit& audit, RowView owners,
    RowView rows, const std::string& measure, const Window& window);
std::vector<int64_t> audited_ratio(const hier::MergeAudit& audit, RowView rows,
    bool area, double lo, double hi, bool empty, bool whole, bool negate);
bool audited_lengths_any(const hier::MergeAudit& audit, RowView rows, const Window& window);
std::vector<uint8_t> window_mask(RowView values, const Window& window);
std::vector<uint8_t> square_rings(RowView x, RowView y,
    RowView sizes);
bool grids_aligned(const std::vector<RowView>& columns, int64_t gx, int64_t gy);
std::string total(api::PolygonSet& set, const std::string& measure);
// Work counter since load: the keyhole-ring exports filter / total made (area, perimeter
// and holes of a set with hole ownership are measured from its own paths, none) -- tests.
int64_t p3_keyhole_exports();
// The total of a per-polygon measure ("area" or "perimeter") taken on each
// stored row in its own cell's frame and counted once per image of that cell
// (`owners`: the row's variant; `variant_cell`, `cell_multiplicity`: the
// plan's columns). The deep reference's answer for rows that are their own
// merged shapes in every image of an unmagnified plan. O(rows + vertices),
// parallel over rows; 16 B per row. Exact (128-bit), refusing past int64 area.
std::string cell_frame_total(api::PolygonSet& set, RowView owners,
                             RowView variant_cell,
                             RowView cell_multiplicity, const std::string& measure);
std::vector<double> measurements(api::PolygonSet& set, const std::string& measure);
std::vector<int64_t> relation(api::PolygonSet& primary, api::PolygonSet& secondary,
                            const std::string& mode, int64_t lo, int64_t hi, bool negate,
                            RowView subject_ids, RowView argument_ids,
                            bool independent_argument);
// relation() with the device lane's options for the area test `inside` starts from (its
// candidates, the receiver polygons sharing area with the argument's rectilinear part:
// bridge::rows_sharing_area_on_device first, the same rows as bridge::rows_sharing_area). The
// options are a relation's (davinci._cppgpu.relations_request): the host bytes the lane may pin,
// the smallest stack it takes (0 keeps the call on the CPU) and the smallest join. The answer is
// relation()'s, byte for byte.
std::vector<int64_t> relation_with_lane(api::PolygonSet& primary, api::PolygonSet& secondary,
                                        const std::string& mode, int64_t lo, int64_t hi, bool negate,
                                        RowView subject_ids, RowView argument_ids,
                                        bool independent_argument, int64_t lane_budget,
                                        int64_t lane_min_rings, int64_t lane_min_join_rings);
// How many (receiver, argument) pairs the exact containment predicate has
// tested for `inside` since load: with the area test it runs only on the
// receiver polygons touching a sloped argument polygon (scaling tests).
int64_t inside_exact_pair_count();
// Merged rings whose cut flags deep_inside_copies built (once per ring a
// candidate pair names, not once per pair); for tests.
int64_t inside_cut_flag_build_count();
// How many `inside` / not_inside relations the area test has answered since load.
int64_t inside_area_answer_count();
// How many covering / outside / overlapping relations of two merged operands one
// whole-layer relation call has answered since load (route proof in tests).
int64_t relation_whole_answer_count();
// Deep `inside` over the resolved copies of a combined operand (subject rows
// first: pid < subject_rows): the argument's copies merged per frame, one
// frame-scoped box join, the exact containment predicate on its pairs.
// Answers (the subject copies' positions, ascending; the positions in that
// list of the copies passing `inside`, or `not_inside` with negate).
std::pair<std::vector<int64_t>, std::vector<int64_t>> deep_inside_copies(
        RowView x, RowView y, RowView sizes, RowView frame, RowView pid, int64_t subject_rows, bool negate);
// Preserved whole-argument evaluation for oracle tests only.
std::vector<int64_t> relation_reference(api::PolygonSet& primary, api::PolygonSet& secondary,
                            const std::string& mode, int64_t lo, int64_t hi, bool negate,
                            RowView subject_ids, RowView argument_ids,
                            bool independent_argument);
std::pair<std::string, bool> raw_area(RowView x, RowView y, RowView starts, RowView sizes,
                                      int width, bool guard_total);
std::vector<int64_t> combine(RowView mine,
                            const std::vector<RowView>& conditions, int mode);
std::vector<int64_t> complement(int64_t size, RowView rows);
std::vector<int64_t> checked_rows(int64_t size, RowView rows);
std::vector<int64_t> agreed_rows(int64_t size, RowView source, RowView kept);
std::vector<int64_t> constant_column(int64_t size, int64_t value);
std::vector<int64_t> occurrence_ids(RowView rows, int64_t stride);
std::vector<int64_t> indexed_owners(RowView offsets, RowView owners, RowView rows, bool all_rows);
int64_t count_placements(RowView owners, RowView cells, RowView weights);
std::vector<int64_t> gather_values(RowView values, RowView rows);
void export_gather(RowView values, RowView rows, hierarchy::ColumnKind kind, void* dest);
hierarchy::TypedSpan gather_as(RowView values, RowView rows, hierarchy::ColumnKind kind);
hierarchy::TypedSpan take_as(std::vector<int64_t>& values, hierarchy::ColumnKind kind);
std::pair<std::vector<int64_t>, std::vector<int64_t>> point_metadata(size_t count);
bridge::RingStream label_boxes(RowView x, RowView y, int64_t grow);
void label_boxes32(RowView x, RowView y, int64_t grow, hierarchy::TypedSpan& boxed_x,
                   hierarchy::TypedSpan& boxed_y, hierarchy::TypedSpan& counts);
std::vector<int64_t> matching(const std::vector<std::string>& texts,
                              const std::string& pattern, bool all, bool glob, bool negate);
std::vector<int64_t> pair_length(const p4::PairView& pairs,
                                 const Window& window, bool both);
int64_t pair_angle_limit(const p4::PairView& pairs);
std::vector<int64_t> pair_angle(const p4::PairView& pairs,
                               int64_t lx, int64_t ly, int64_t hx, int64_t hy,
                               bool exact, bool negate, bool lower_all, bool upper_all,
                               bool lower_none, bool upper_none);
std::unique_ptr<api::EdgeSet> edge_relation(api::EdgeSet& primary, api::EdgeSet& secondary,
                                           int mode, int64_t lo, int64_t hi, bool negate);
std::unique_ptr<api::EdgeSet> edge_region_relation(api::EdgeSet& primary, api::PolygonSet& secondary,
                                                  int mode, int64_t lo, int64_t hi, bool negate);
std::vector<int64_t> region_edge_relation(api::PolygonSet& primary, api::EdgeSet& secondary,
                                         int64_t lo, int64_t hi, bool negate);
int64_t edge_angle_limit(api::EdgeSet& edges);
std::vector<int64_t> edge_angle(api::EdgeSet& edges, int64_t lx, int64_t ly, int64_t hx, int64_t hy,
                               bool exact, bool negate, bool absolute, int family);
}  // namespace davinci::port::p3
