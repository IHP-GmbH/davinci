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

#include "port/commands/operand.hpp"
#include "port/p7/rows.hpp"
#include "port/p2/owned_column.hpp"
#include "api/polygon_set.hpp"
#include "machine/column_ops.hpp"

#include <algorithm>

namespace davinci::port::commands {

hierarchy::TypedSpan CommandOperand::selection(std::vector<int64_t>& rows, bool& reordered) {
    if (std::any_of(rows.begin(), rows.end(), [](int64_t row) { return row < 0; })) {
        throw std::invalid_argument("a kept row is not one of the receiver's");
    }
    // Both subset kernels match each receiver row at most once.
    reordered = !std::is_sorted(rows.begin(), rows.end());
    if (reordered) {
        machine::math::ColumnOps ops;
        ops.sort_keys(rows.data(), rows.size());
    }
    return p2::take_column(rows);
}

hierarchy::TypedSpan CommandOperand::ring_sizes(api::PolygonSet& rows) {
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(rows, stream);
    return p2::take_column(stream.sizes);
}

bool CommandOperand::fits_table(p8::Column first, int64_t field_stride, int64_t fields, int width) {
    if (!first.size || width == p8::I64) return true;
    const auto* data = static_cast<const char*>(first.data);
    for (int64_t field = 0; field < fields; ++field) {
        first.data = data + field * field_stride;
        if (!p8::fits(first, width)) return false;
    }
    return true;
}

p8::Buffers CommandOperand::endpoints(const std::vector<int32_t>& packed, int width) {
    p8::Buffers columns;
    columns.reserve(4);
    const auto rows = static_cast<int64_t>(packed.size() / 4);
    for (int field = 0; field < 4; ++field) {
        const p8::Column column{rows ? packed.data() + field : nullptr, rows, 4 * sizeof(int32_t), p8::I32};
        columns.push_back(p8::convert(column, width, {}, false));
    }
    return columns;
}

std::unique_ptr<api::PolygonSet> CommandOperand::reached_part(const region_build::Columns& columns,
        uint32_t key, api::PolygonSet& partner, uint64_t limit, bool clockwise,
        bool& full, bridge::FlatBuildCounts& counts) {
    std::unique_ptr<api::PolygonSet> rows, view;
    bool unmerged = false;
    constexpr int reached_only = 3;
    full = !columns.split(key, clockwise, partner, reached_only, limit, true, rows, view, unmerged);
    return full ? columns.from_spans(key, clockwise, counts) : std::move(rows);
}

OperandRelease CommandOperand::release(void* layer, Probe probe) {
    int read = probe(layer, OperandProbe::AdoptedRead);
    if (read < 0) return OperandRelease::Error;
    if (read) return OperandRelease::Read;
    int hollow = probe(layer, OperandProbe::Hollow);
    if (hollow < 0) return OperandRelease::Error;
    if (!hollow) return OperandRelease::Product;
    int indexed = probe(layer, OperandProbe::Indexed);
    if (indexed < 0) return OperandRelease::Error;
    return indexed ? OperandRelease::Reference : OperandRelease::Owner;
}

int CommandOperand::pending_read(void* source, Probe probe) {
    const int read = probe(source, OperandProbe::SourceRead);
    if (read <= 0) return read;
    const int polygon = probe(source, OperandProbe::PolygonSource);
    if (polygon <= 0) return polygon;
    const int raw = probe(source, OperandProbe::RawSource);
    if (raw != 0) return raw < 0 ? -1 : 0;
    return probe(source, OperandProbe::CheckedCarrier);
}

bool CommandOperand::small_beside(int64_t rows, int64_t partner, int64_t share, int64_t maximum) noexcept {
    return rows <= maximum && static_cast<__int128>(rows) * share <= partner;
}

CommandOperand::CountField CommandOperand::count_field(OperandKind kind) noexcept {
    if (kind == OperandKind::PolygonRef || kind == OperandKind::EdgeRef) return CountField::Index;
    if (kind == OperandKind::Polygon) return CountField::Sizes;
    return CountField::Absent;
}

std::vector<hierarchy::TypedSpan> CommandOperand::rings(api::PolygonSet& rows) {
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(rows, stream);
    return {p2::take_column(stream.x), p2::take_column(stream.y), p2::take_column(stream.sizes)};
}

bool CommandOperand::polygon(OperandKind kind) noexcept {
    return kind == OperandKind::Polygon || kind == OperandKind::PolygonRef;
}

FlatRead CommandOperand::flat_read(OperandKind kind, void* layer, Probe probe) {
    const int flat = probe(layer, OperandProbe::Flat);
    if (flat < 0) return FlatRead::Error;
    if (!polygon(kind)) return FlatRead::Refuse;
    if (flat) return FlatRead::Stored;
    if (kind == OperandKind::PolygonRef) {
        const int core = probe(layer, OperandProbe::CoreLayout);
        if (core < 0) return FlatRead::Error;
        return core ? FlatRead::Project : FlatRead::Refuse;
    }
    const int top = probe(layer, OperandProbe::Top);
    if (top < 0) return FlatRead::Error;
    if (top) return FlatRead::Stored;
    const int native = probe(layer, OperandProbe::NativeFlatten);
    if (native < 0) return FlatRead::Error;
    return native ? FlatRead::Project : FlatRead::Compose;
}

int CommandOperand::flat_edges(OperandKind kind, void* layer, Probe probe) {
    if (kind != OperandKind::Edge && kind != OperandKind::EdgeRef) return 0;
    const int flat = probe(layer, OperandProbe::Flat);
    if (flat <= 0) return flat;
    const int deep = probe(layer, OperandProbe::DeepEdges);
    return deep < 0 ? -1 : !deep;
}

LiftRead CommandOperand::lift(bool subtract_or_intersect, void* pair, Probe probe) {
    if (!subtract_or_intersect) return LiftRead::Skip;
    const int fresh = probe(pair, OperandProbe::FreshPair);
    if (fresh < 0) return LiftRead::Error;
    if (fresh) return LiftRead::Fresh;
    const int cover = probe(pair, OperandProbe::Cover);
    if (cover < 0) return LiftRead::Error;
    if (!cover) return LiftRead::Skip;
    const int built = probe(pair, OperandProbe::BuiltPair);
    if (built < 0) return LiftRead::Error;
    return built ? LiftRead::Built : LiftRead::Skip;
}

RowOrigin CommandOperand::row_origin(bool edge, void* layer, Probe probe) {
    const int hollow = probe(layer, OperandProbe::Hollow);
    if (hollow < 0) return RowOrigin::Error;
    if (hollow) return RowOrigin::Hollow;
    if (!edge) return RowOrigin::View;
    const int deep = probe(layer, OperandProbe::DeepEdgeRows);
    if (deep < 0) return RowOrigin::Error;
    return deep ? RowOrigin::View : RowOrigin::StoredEdges;
}

ViewOwner CommandOperand::view_owner(bool merged_view, bool cached, bool same_rows) noexcept {
    if (!cached || !same_rows) return ViewOwner::New;
    return merged_view ? ViewOwner::Delegate : ViewOwner::Cached;
}

ViewState CommandOperand::view(bool pending, bool merged, bool rows) noexcept {
    if (pending) return ViewState::Pending;
    if (merged) return ViewState::Merged;
    return rows ? ViewState::Rows : ViewState::Source;
}

int CommandOperand::join_order(api::PolygonSet& left, api::PolygonSet& right, double share) {
    const auto a = bridge::polygon_count(left);
    const auto b = bridge::polygon_count(right);
    if (std::min(a, b) > std::max(a, b) * share) return 0;
    return a <= b ? 1 : -1;
}

bool CommandOperand::stitchable(api::PolygonSet& region, std::unique_ptr<api::PolygonSet>& repaired) {
    if (bridge::rings_exportable(region)) return true;
    repaired = bridge::with_stranded_holes_placed(region);
    return repaired && bridge::rings_exportable(*repaired);
}

std::unique_ptr<api::PolygonSet> CommandOperand::merge_rows(api::PolygonSet& pieces, uint32_t key,
                                                           bridge::FlatBuildCounts& counts, size_t& rings) {
    bridge::RingStream stream;
    bridge::hull_and_hole_rings_from_polygon_set(pieces, stream);
    rings = stream.sizes.size();
    const region_build::Columns cols{stream.x.data(), stream.y.data(), stream.sizes.data(),
                                     rings, stream.x.size(), false};
    return cols.from_spans(key, true, counts);
}

std::unique_ptr<api::PolygonSet> CommandOperand::concatenate(api::PolygonSet& first,
                                                            const std::vector<api::PolygonSet*>& rest) {
    return first.join_many(rest, false);
}

bool CommandOperand::near_cover(api::PolygonSet& partner, int64_t most_polygons, int64_t most_vertices,
                                std::vector<int64_t>& boxes) {
    const auto polygons = bridge::polygon_count(partner);
    if (most_polygons < 0 || polygons > static_cast<size_t>(most_polygons)) return false;
    const auto vertices = bridge::vertex_count(partner);
    if (most_vertices < 0 || vertices > static_cast<size_t>(most_vertices)) return false;
    bridge::RingStream rings;
    bridge::hull_and_hole_rings_from_polygon_set(partner, rings);
    boxes = grown_cover(rings.x.data(), rings.y.data(), rings.x.size(), rings.sizes.data(), rings.sizes.size());
    return true;
}

std::vector<int64_t> CommandOperand::grown_cover(const int64_t* x, const int64_t* y, size_t vertices,
                                                  const int64_t* counts, size_t rows) {
    auto boxes = p7::cover_boxes(x, y, vertices, counts, rows);
    // The public int64 box columns wrap at the ends of their range.
    #pragma omp parallel for schedule(static) if(boxes.size() >= 32768)
    for (size_t i = 0; i < boxes.size(); ++i) {
        boxes[i] = static_cast<uint64_t>(boxes[i]) + (i % 4 < 2 ? -1 : 1);
    }
    return boxes;
}

}  // namespace davinci::port::commands
