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
#include "port/stream/columns.hpp"
#include <span>
#include "../core/hierarchy/owner_view.hpp"
#include <atomic>
#include <cstdint>
#include <vector>
#include <memory>
namespace davinci::hier { struct HierarchyView; }
namespace davinci::api { class PolygonSet; }
namespace davinci::connectivity { struct RingSpan; }
namespace davinci::port::p1 {
using Column = std::vector<int64_t>;
using Table = std::vector<Column>;
using Words = std::span<const int64_t>;
using TableView = std::span<const Words>;

// Bind each argument as it is parsed. Immutable int64 spans can be borrowed;
// mutable inputs retain the snapshot that preceded the next argument conversion.
class InputTable {
public:
    InputTable() = default;
    InputTable(const InputTable&) = delete;
    InputTable& operator=(const InputTable&) = delete;
    void resize(size_t fields);
    void set(size_t field, stream::StreamColumn source, const hierarchy::CheckedView* pin);
    void zeros(size_t field);
    Table take();
    TableView columns() const noexcept { return fields_; }
private:
    std::vector<Words> fields_;
    Table storage_;
    std::vector<hierarchy::CheckedView> pins_;
};

hierarchy::TypedSpan result_column(Column& values, int width);
std::vector<hierarchy::TypedSpan> result_columns(Table& data, int width, int kind);
Table generate_rings(InputTable& input, int op, const Column& args, const std::vector<double>& values);
Table generate_edges(InputTable& input, int op, const Column& args, const std::vector<double>& values);
std::unique_ptr<api::PolygonSet> region(uint32_t key, TableView input,
                                        bool merge, bool spans, bool clockwise);
hierarchy::TypedSpan vertices(TableView input, bool narrow);
Table stored_columns(InputTable& input, bool pairs);
bool isolated(const connectivity::RingSpan* images, const connectivity::RingSpan& stored,
              std::span<const int64_t> row_variant, std::span<const int64_t> variant_cell,
              std::span<const int64_t> cell_identity, int threads);
class IsolatedStream {
public:
    void coordinate(stream::StreamColumn input, bool x, bool narrow);
    connectivity::RingSpan finish(stream::StreamColumn sizes);
private:
    stream::StreamBuffer x_, y_;
    int64_t vertices_ = 0;
    bool narrow_ = false;
    Column sizes_;
};
struct VariantSelection {
    std::vector<uint8_t> orthogonal, quarter;
    Column nonorthogonal;
    std::vector<double> a, b, c, d;
};
// Classification and compact gathers; entries reuse the core's linear kernel.
VariantSelection variant_selection(const std::vector<double>& angles,
    const std::vector<double>& magnifications, const Column& mirrors);
// Whole-column interface. Coordinates, row sizes and indices cross once.
// A device lane can consume these same columns; this area has no existing lane.
// rings op 9: per row, the boundary edges of its ring tidied (straight joints
// dropped, wound clockwise) as (row, x1, y1, x2, y2), one edge per vertex --
// the cell-frame edges of rows that are their own merged shapes.
Table rings(TableView input, int op, const Column& args,
            const std::vector<double>& values);
Table edges(TableView input, int op, const Column& args,
            const std::vector<double>& values);
// Edges `edges` op 2 (extended) took with an exact integer length -- each offset one rounded division --
// and with an irrational one (the exact search), since load; for the tests.
inline std::atomic<int64_t> extend_exact_edges{0}, extend_searched_edges{0};
inline int64_t extend_edge_count(bool exact, bool reset) {
    auto& count = exact ? extend_exact_edges : extend_searched_edges;
    return reset ? count.exchange(0) : count.load();
}
Table pairs(TableView input, const Column& rows, int side);
Table gather(TableView input, const Column& rows);
Column parity(const hier::HierarchyView& h, const Column& cells);
bool regular(std::span<const double> angles,
             std::span<const double> magnifications);
Table corner_frames(uint32_t key, TableView input, const Column& frames,
                    const Column& identities, const std::vector<double>& angles);
// Ring tidies corner_frames has made in this process: one per call, however
// many frames it answers; for tests.
int64_t corner_frame_tidy_call_count();
// Evaluate merged shapes in resolved, independent cell frames. Output's last
// column retains the identity variant for each generated polygon.
Table generator_frames(uint32_t key, TableView input, const Column& frames,
                       const Column& identities, int op, const Column& args);
// Whether no variant magnifies (one parallel pass). A reference point of a
// box (extent_refs, middle) re-rounds under a magnification, and the deep
// reference keeps the magnification in its measuring frame, so the cell-frame
// form of those commands is taken only on an unmagnified plan.
bool unmagnified(std::span<const double> magnifications);
// Whether every variant turns by a multiple of 90 degrees (one parallel pass).
bool quarter_turns(std::span<const double> angles);
// Whether every polygon of a deep layer can be measured in its own cell's frame
// under ANY placement (magnified or off the quarter turn included): every
// stored row sits in its cell's identity variant, no two placed images share a
// point in the top frame, and no two rows of one cell share a point in that
// cell's frame. Then the per-cell merge is the stored rows themselves and no
// placement brings context into a cell, so a per-polygon measure taken on a
// stored row and placed is the deep answer of every image of it.
// Inputs: `images` the layer's projected rings (top frame), `stored` its
// stored rings, read in place; `row_variant` per stored row, `variant_cell`
// and `cell_identity` the plan's variant -> cell and cell -> identity-variant
// columns. One self join over the images and one join over the
// stored rows with every cell its own layer (self joins only), grouped by one
// key sort. False on any touch (also "one inside the other") or attribution
// the certificate cannot read, never an exception for a geometric reason.
// Complexity: the two joins (O(Q log T) box queries plus exact tests of the
// box candidates) and an O(n log n) sort of n stored rows. Temporary memory:
// 8 B per image (labels), 24 B per stored row (key, order, label) plus one
// gathered int64 copy of the stored vertices when rows of a cell are not
// already adjacent (16 B per vertex), plus the joins' preparation (~54 B per
// ring of the layer being joined).
bool isolated_frames(const connectivity::RingSpan& images, const connectivity::RingSpan& stored,
                     const int64_t* row_variant, const int64_t* variant_cell, int64_t variants,
                     const int64_t* cell_identity, int64_t cells, int threads);
// The stored-row half of isolated_frames: every row held in its cell's identity frame and the
// rows of each cell pairwise apart -- no projection read. isolated_frames is this AND the placed
// images pairwise apart, so a caller asks this first and projects the layer only when it holds
// (on real metal the rows of one cell touch, and the projection is the certificate's cost).
// Temporary memory: 24 B per stored row plus the gathered copy and the join's preparation.
bool isolated_cell_rows(const connectivity::RingSpan& stored, const int64_t* row_variant,
                        const int64_t* variant_cell, int64_t variants, const int64_t* cell_identity,
                        int64_t cells, int threads);
// Whether any variant of the plan mirrors (one parallel pass over its mirror
// column). A mirror at a unit quarter turn keeps every per-polygon measure but
// reverses an edge's direction along the placed boundary, so the commands that
// read that direction take the cell frame on such a plan too (with the
// isolated_frames certificate).
bool any_mirrored(std::span<const int64_t> mirrors);
// Whether every ring has three vertices or more and repeats no vertex: a
// keyhole (a hole stitched to its hull by a cut line) repeats its cut feet,
// and a cut line is no boundary edge. Inputs: x, y, sizes columns. One sort of
// one (ring, x, y) key per vertex and one parallel pass over the sorted keys:
// O(V log V) for V vertices; 16 B per vertex temporarily (key order and ring).
bool simple_rings(TableView rings);
// Exact sufficient certificate for applying a row generator without changing
// the placement tree. Failure selects the native image-frame leg.
bool generator_commutes(TableView placements, const std::vector<double>& angles,
                        const std::vector<double>& magnifications, int op,
                        const Column& args, const std::vector<double>& values);
Table select(TableView input, const Column& rows);
Table metadata(const Column& sizes);
std::unique_ptr<api::PolygonSet> curved(api::PolygonSet& input, uint32_t key, int op, const Column& args);
std::unique_ptr<api::PolygonSet> curved_columns(uint32_t key, TableView input, int op, const Column& args);
std::unique_ptr<api::PolygonSet> hulls(api::PolygonSet& input);
}
