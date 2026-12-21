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

#include "port/hier/read_view.hpp"

#include "port/geom/geometry_columns.hpp"

#include "bridge/rings.hpp"
#include "hier/image_relation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace davinci::port::hier {

void ReadLinks::remember(uintptr_t key, uintptr_t reference, Handle handles, bool verdict_only) {
    // Release a displaced binding only after publication. Its destructor may
    // reenter this registry and publish another entry using the same key.
    auto& entry = entries_[key];
    Handle previous = std::move(entry.handles);
    entry = {reference, std::move(handles), verdict_only};
}

ReadLinks::Handle ReadLinks::find(uintptr_t key, bool full) const {
    const auto it = entries_.find(key);
    if (it == entries_.end() || (full && it->second.verdict_only)) return {};
    return it->second.handles;
}

void ReadLinks::forget(uintptr_t key, uintptr_t reference) {
    const auto it = entries_.find(key);
    if (it != entries_.end() && it->second.reference == reference) {
        auto retired = entries_.extract(it);
    }
}

void ReadLinks::clear() {
    decltype(entries_) retired;
    entries_.swap(retired);
}

int deep_read(void* context, ReadProbe probe) {
    for (auto gate : {ReadFact::Polygon, ReadFact::Plain, ReadFact::Layout, ReadFact::Live, ReadFact::OriginalRows}) {
        const int result = probe(context, gate);
        if (result != 1) return result;
    }
    return 1;
}

int read_boolean(bool has_view, bool has_lift, void* context, BooleanCall call) {
    if (has_view) {
        const int answer = call(context, BooleanStep::Stored);
        return answer || !has_lift ? answer : call(context, BooleanStep::Lift);
    }
    if (has_lift) {
        const int answer = call(context, BooleanStep::Lift);
        if (answer) return answer;
    }
    return call(context, BooleanStep::Cover);
}

StoredAnswer stored_answer(bool overlap, bool partial, bool subtract) noexcept {
    if (overlap) return partial ? StoredAnswer::Partial : StoredAnswer::Refuse;
    return subtract ? StoredAnswer::Subtract : StoredAnswer::Intersect;
}

std::vector<hierarchy::TypedSpan> untied_fields(const std::vector<const int64_t*>& fields, int64_t rows) {
    const auto kept = p7::unique_records(fields, rows);
    if (kept.size() == static_cast<size_t>(rows)) return {};
    std::vector<hierarchy::TypedSpan> result(fields.size());
    std::transform(fields.begin(), fields.end(), result.begin(), [&](const int64_t* column) {
        auto gathered = p7::take(column, rows, kept.data(), kept.size());
        return stream::take_result(gathered);
    });
    return result;
}

p7::PairTables edge_tables(const p4::PairView& pairs) {
    const size_t count = pairs.columns[0].size();
    p7::PairTables result;
    result.first.resize(4 * count);
    result.second.resize(4 * count);
    #pragma omp parallel for schedule(static) if(count >= 4096)
    for (size_t row = 0; row < count; ++row) {
        for (size_t column = 0; column < 4; ++column) {
            result.first[row * 4 + column] = pairs.columns[column][row];
            result.second[row * 4 + column] = pairs.columns[column + 4][row];
        }
    }
    return result;
}

void ReadView::bind(const p7::Rows& rows, size_t count, bool abutting) {
    auto selected = rows.clean(false);
    clean_ = stream::take_result(selected);
    count_ = count;
    abutting_ = abutting;
}

std::vector<uint8_t> ReadView::relate(davinci::hier::MergeAudit& audit, bridge::RingStream& rings,
                                      const uint8_t* mask, size_t count, int threads, bool touching) {
    const davinci::hier::RowsView input{rings.x.data(), rings.y.data(), true, rings.sizes.data(),
                                       nullptr, static_cast<int64_t>(rings.sizes.size())};
    const davinci::hier::EdgeGrid grid(input, threads, true);
    rings = {};
    if (count != audit.row_kinds().size())
        throw std::invalid_argument("relate_images: one keep value per row");
    return davinci::hier::relate_images(*audit.index(), mask, grid, threads, touching);
}

namespace {
template<class T>
hierarchy::TypedSpan take_relations(const uint8_t* bits, size_t count, const int64_t* rows, size_t selected) {
    std::vector<T> result(selected);
    if (selected) {
        std::transform(rows, rows + selected, result.begin(), [&](int64_t row) {
            if (row < 0 || static_cast<size_t>(row) >= count) throw std::out_of_range("row outside column");
            return bits[row];
        });
    }
    return stream::take_result(result);
}
}  // namespace

hierarchy::TypedSpan ReadView::relation_rows(const uint8_t* bits, size_t count,
                                            const int64_t* rows, size_t selected, bool words) {
    return words ? take_relations<int64_t>(bits, count, rows, selected)
                 : take_relations<uint8_t>(bits, count, rows, selected);
}

SizeSelection ReadView::sized(const p7::Rows& audit, const int64_t* rows, int64_t count,
                              int64_t dx, int64_t dy) {
    if (!count) return {SizeRoute::Empty, {}};
    if (dx >= 0 || dy >= 0) return {SizeRoute::Whole, {}};
    auto kept = audit.shrink_survivors(rows, count, dx, dy);
    if (kept.size() == static_cast<size_t>(count)) return {SizeRoute::Whole, {}};
    const auto route = kept.empty() ? SizeRoute::Empty : SizeRoute::Survivors;
    return {route, stream::take_result(kept)};
}

p7::SpanPair ReadView::split_join(const int64_t* rows, int64_t count, const uint8_t* flat, const uint8_t* stored) {
    auto projected = p7::choose(rows, count, flat, false);
    auto kept = p7::choose(rows, count, stored, false);
    return {stream::take_result(projected), stream::take_result(kept)};
}

WholeCount ReadView::whole_count(const davinci::hier::MergeAudit& audit, const p7::Rows& rows,
                                 const int64_t* ids, int64_t count) {
    const auto& stats = audit.stats();
    if (stats.twins != 0 || stats.ties != 0) return {false, 0};
    return {true, rows.images(ids, count)};
}

namespace {
int64_t floor_sqrt(unsigned __int128 value) {
    unsigned __int128 root = static_cast<unsigned __int128>(std::sqrt(static_cast<long double>(value)));
    while (root * root > value) --root;
    while ((root + 1) * (root + 1) <= value) ++root;
    return static_cast<int64_t>(root);
}
}  // namespace

TilePlan ReadView::tile_plan(const p7::Rows& rows, const int64_t* ids, int64_t count, int64_t d, bool square) {
    TilePlan plan{rows.rectangles(ids, count), false, 0, 0, 0};
    if (!plan.rectangles) return plan;
    // The square metric reaches d * sqrt(2) along an axis.
    const __int128 reach = square ? 2 * static_cast<__int128>(d) : d;
    const __int128 halo = reach + 1 + rows.max_span(ids, count);
    constexpr __int128 low = std::numeric_limits<int64_t>::min(), high = std::numeric_limits<int64_t>::max();
    plan.fits = halo >= low && halo <= high;
    plan.reach = static_cast<int64_t>(reach);
    plan.halo = static_cast<int64_t>(halo);
    plan.sloped = square ? floor_sqrt(2 * static_cast<unsigned __int128>(d) * static_cast<unsigned __int128>(d)) + 2
                         : d + 1;
    return plan;
}

bool ReadView::reaches_past(davinci::hier::MergeAudit& audit, const p7::Rows& rows, const int64_t* ids,
                            int64_t count, const int64_t* boxes, int64_t box_count, int64_t grow, int64_t cap) {
    const auto keep = rows.mask(ids, count);
    const auto grown = p7::grown_boxes(boxes, box_count, grow);
    std::vector<davinci::hier::Box> queries;
    geom::import_boxes(grown.data(), static_cast<size_t>(box_count), queries);
    const auto found = audit.placed_rows_touching(queries, keep.empty() ? nullptr : keep.data(), cap);
    return static_cast<int64_t>(found.size()) > cap;
}

RouteRequest ReadView::route_request(const std::string& mode) {
    if (mode.compare(0, 5, "fuzz:") == 0) return {"fuzz", mode.substr(5), false};
    return {mode, "0", true};
}

int64_t ReadView::route_key(int64_t layer, int64_t datatype) noexcept {
    if (layer < 0 || layer > 0xFFFF || datatype < 0 || datatype > 0xFFFF) return -1;
    return (layer << 16) | datatype;
}

int ReadView::narrow_axes(int axes, double angle, bool absolute, bool exact, bool negate) noexcept {
    if (!(absolute && exact) || (angle != 0.0 && angle != 90.0)) return -1;
    const int axis = angle == 0.0 ? 1 : 2;
    return negate ? axes & ~axis : axes & axis;
}

bool ReadView::keeps_zero_holes(int64_t low, int64_t high, bool empty, bool whole, bool negate) noexcept {
    if (empty || whole) return whole;
    return (low <= 0 && 0 <= high) != negate;
}

ReadView::Gate ReadView::constants(int64_t stored, int64_t flat, int64_t floor, int64_t reuse) noexcept {
    if (flat < floor) return Gate::Small;
    return flat < static_cast<__int128>(reuse) * stored ? Gate::LowReuse : Gate::Hierarchy;
}

ReadView::Take ReadView::take(const std::string& mode, int64_t stored, int64_t flat, int64_t floor, int64_t reuse) {
    if (mode == "force_flat") return Take::ForcedFlat;
    if (mode == "force_hier") return Take::ForcedHier;
    if (mode != "constants") return Take::Selector;
    switch (constants(stored, flat, floor, reuse)) {
        case Gate::Small: return Take::Small;
        case Gate::LowReuse: return Take::LowReuse;
        default: return Take::Hierarchy;
    }
}

bool ReadView::all_through(const int64_t* column, int64_t count, const int64_t* rows, int64_t n, int64_t value) {
    bool all = true;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t row = rows ? rows[i] : i;
        if (row < 0 || row >= count) throw std::out_of_range("row outside column");
        all &= column[row] == value;
    }
    return all;
}

bool ReadView::too_much_flat(const davinci::hier::MergeAudit& audit, int64_t flat, double share) {
    // The threshold is a double, while the row count is an exact Python integer.
    const double threshold = share * flat;
    if (!(threshold < 0x1p63)) return false;
    return threshold < 0 || audit.stats().dirty_flat_rows > static_cast<int64_t>(threshold);
}

int64_t ReadView::images(const p7::Rows& rows) const {
    const auto pin = clean_.view(hierarchy::ColumnKind::Int64, sizeof(int64_t), 0, clean_.length());
    return rows.images(static_cast<const int64_t*>(pin.data), pin.length);
}

}  // namespace davinci::port::hier
