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

#include "port/stream/region_build.hpp"
#include "port/p8/columns.hpp"

namespace davinci::port::commands {

enum class OperandKind { Other, Polygon, PolygonRef, Edge, EdgeRef };
enum class OperandProbe {
    Flat, Top, CoreLayout, NativeFlatten, DeepEdges, Hollow, DeepEdgeRows, FreshPair, Cover, BuiltPair,
    SourceRead, PolygonSource, RawSource, CheckedCarrier, AdoptedRead, Indexed
};
enum class OperandRelease { Error = -1, Read, Reference, Owner, Product };
using Probe = int (*)(void*, OperandProbe);
enum class FlatRead { Error = -1, Stored, Project, Compose, Refuse };

enum class ViewState { Pending, Merged, Rows, Source };
enum class RowOrigin { Error = -1, Hollow, StoredEdges, View };
enum class ViewOwner { New, Cached, Delegate };
enum class LiftRead { Error = -1, Skip, Fresh, Built };
enum class JoinHandle { Built, Concatenate, Forgotten };
enum class JoinForget { Route, Release };
enum class OwnerPlan { Held, Polygon, Edge };
enum class NetRows { Cover, Same, Parts };
enum class PairRows { Markers, Columns };
enum class OwnerShape { PolygonColumns, EdgeColumns, EdgeRows };

class CommandOperand {
public:
    static hierarchy::TypedSpan selection(std::vector<int64_t>& rows, bool& reordered);
    static hierarchy::TypedSpan ring_sizes(api::PolygonSet& rows);
    static bool fits_table(p8::Column first, int64_t field_stride, int64_t fields, int width);
    static p8::Buffers endpoints(const std::vector<int32_t>& packed, int width);
    static std::unique_ptr<api::PolygonSet> reached_part(const region_build::Columns& columns, uint32_t key,
                                                         api::PolygonSet& partner, uint64_t limit, bool clockwise,
                                                         bool& full, bridge::FlatBuildCounts& counts);
    static OperandRelease release(void* layer, Probe query);
    static uint64_t reach_limit(uint64_t rows, uint64_t share) noexcept { return rows / share; }
    static int pending_read(void* source, Probe probe);
    static bool near_partner(int64_t rows, int64_t minimum) noexcept { return rows >= minimum; }
    static bool small_beside(int64_t rows, int64_t partner, int64_t share, int64_t maximum) noexcept;
    static FlatRead flat_read(OperandKind kind, void* layer, Probe probe);
    enum class CountField { Absent, Index, Sizes };
    static CountField count_field(OperandKind kind) noexcept;
    static std::vector<hierarchy::TypedSpan> rings(api::PolygonSet& rows);
    static bool polygon(OperandKind kind) noexcept;
    static int flat_edges(OperandKind kind, void* layer, Probe probe);
    static LiftRead lift(bool subtract_or_intersect, void* pair, Probe probe);
    static RowOrigin row_origin(bool edge, void* layer, Probe probe);
    static ViewOwner view_owner(bool merged_view, bool cached, bool same_rows) noexcept;
    static ViewState view(bool pending, bool merged, bool rows) noexcept;
    static int join_order(api::PolygonSet& left, api::PolygonSet& right, double share);
    static bool stitchable(api::PolygonSet& region, std::unique_ptr<api::PolygonSet>& repaired);
    static std::unique_ptr<api::PolygonSet> merge_rows(api::PolygonSet& pieces, uint32_t key,
                                                       bridge::FlatBuildCounts& counts, size_t& rings);
    static std::vector<int64_t> grown_cover(const int64_t* x, const int64_t* y, size_t vertices,
                                            const int64_t* counts, size_t rows);
    // A join answer's rows: built already, built from its operands now, or gone.
    static JoinHandle joined_handle(bool built, bool has_operands) noexcept {
        return built ? JoinHandle::Built : has_operands ? JoinHandle::Concatenate : JoinHandle::Forgotten;
    }
    static bool joined_pending(bool built, bool valid) noexcept { return !built && valid; }
    static JoinForget joined_forget(bool kept, bool built) noexcept {
        return kept || built ? JoinForget::Route : JoinForget::Release;
    }
    // The operands' rows, in order, unmerged: the first set joined with every later one at once.
    static std::unique_ptr<api::PolygonSet> concatenate(api::PolygonSet& first,
                                                        const std::vector<api::PolygonSet*>& rest);
    static OwnerPlan owner_plan(bool held, bool edge) noexcept {
        return held ? OwnerPlan::Held : edge ? OwnerPlan::Edge : OwnerPlan::Polygon;
    }
    static OwnerShape owner_shape(bool edge, bool edge_rows) noexcept {
        return !edge ? OwnerShape::PolygonColumns : edge_rows ? OwnerShape::EdgeRows : OwnerShape::EdgeColumns;
    }
    // Which layer the net extraction reads: a cover's own rows, the layer, or its split parts.
    static NetRows net_rows(bool cover, bool route_layer, bool split) noexcept {
        return cover ? NetRows::Cover : (route_layer && split) ? NetRows::Parts : NetRows::Same;
    }
    static PairRows pair_rows(bool marker_columns) noexcept {
        return marker_columns ? PairRows::Markers : PairRows::Columns;
    }
    // A generated ring stream with no ring has no answer.
    static bool stream_answers(int64_t rings) noexcept { return rings != 0; }
    static bool near_cover(api::PolygonSet& partner, int64_t most_polygons, int64_t most_vertices,
                           std::vector<int64_t>& boxes);
};

}  // namespace davinci::port::commands
