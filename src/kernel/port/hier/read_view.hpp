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

#include "hier/merge_audit.hpp"
#include "port/p7/rows.hpp"
#include "port/p4/pair_rows.hpp"
#include "port/stream/result_column.hpp"

#include <string>
#include <unordered_map>

namespace davinci::bridge { struct RingStream; }

namespace davinci::port::hier {

// Object identities can be reused. The weak reference identifies the exact
// registration whose finalizer fired. The binding pins remain visible to GC.
class ReadLinks {
public:
    using Handle = std::shared_ptr<void>;
    void remember(uintptr_t key, uintptr_t reference, Handle handles, bool verdict_only);
    Handle find(uintptr_t key, bool full = false) const;
    void forget(uintptr_t key, uintptr_t reference);
    void clear();
    size_t size() const { return entries_.size(); }
private:
    struct Entry { uintptr_t reference; Handle handles; bool verdict_only; };
    std::unordered_map<uintptr_t, Entry> entries_;
};

// A command only invokes a later route after an earlier one declined it.
enum class BooleanStep { Stored, Lift, Cover };
using BooleanCall = int (*)(void*, BooleanStep);
int read_boolean(bool has_view, bool has_lift, void* context, BooleanCall call);

enum class ReadFact { Polygon, Plain, Layout, Live, OriginalRows };
using ReadProbe = int (*)(void*, ReadFact);
int deep_read(void* context, ReadProbe probe);

enum class StoredAnswer { Partial, Refuse, Subtract, Intersect };
StoredAnswer stored_answer(bool overlap, bool partial, bool subtract) noexcept;

std::vector<hierarchy::TypedSpan> untied_fields(const std::vector<const int64_t*>& fields, int64_t rows);
p7::PairTables edge_tables(const p4::PairView& pairs);

enum class SizeRoute { Empty, Whole, Survivors };
struct SizeSelection {
    SizeRoute route;
    hierarchy::TypedSpan rows;
};

// The merged polygons of the kept rows: their images when every image is its own polygon.
struct WholeCount {
    bool whole;
    int64_t images;
};

// The tile reach of a two-layer check over rectangle rows. `rectangles` is false when a kept row is
// not a rectangle; `fits` is false when the halo does not fit a 64-bit word.
struct TilePlan {
    bool rectangles;
    bool fits;
    int64_t reach;
    int64_t halo;
    int64_t sloped;
};

// The native route gate's mode and seed: a fuzz mode carries its seed, every other mode is priced.
struct RouteRequest {
    std::string mode;
    std::string seed;
    bool priced;
};

class ReadView {
public:
    void bind(const p7::Rows& rows, size_t count, bool abutting);
    const hierarchy::TypedSpan& clean() const { return clean_; }
    bool has_dirty() const { return clean_.length() < count_; }
    bool abutting() const { return abutting_; }
    int64_t images(const p7::Rows& rows) const;
    int64_t flat_partials = 0;
    static std::vector<uint8_t> relate(davinci::hier::MergeAudit& audit, bridge::RingStream& rings,
                                       const uint8_t* mask, size_t count, int threads, bool touching);
    static hierarchy::TypedSpan relation_rows(const uint8_t* bits, size_t count,
                                             const int64_t* rows, size_t selected, bool words);
    static p7::SpanPair split_join(const int64_t* rows, int64_t count, const uint8_t* flat, const uint8_t* stored);
    static SizeSelection sized(const p7::Rows& audit, const int64_t* rows, int64_t count,
                               int64_t dx, int64_t dy);
    static bool keeps_zero_holes(int64_t low, int64_t high, bool empty, bool whole, bool negate) noexcept;

    // Images of the kept rows when the audit met no twin and no tie (then `whole`), else `whole` is false.
    static WholeCount whole_count(const davinci::hier::MergeAudit& audit, const p7::Rows& rows,
                                  const int64_t* ids, int64_t count);
    // Reach, halo and sloped reach of a distance check of `d` (0 <= d < 2^40) over the kept rows.
    static TilePlan tile_plan(const p7::Rows& rows, const int64_t* ids, int64_t count, int64_t d, bool square);
    // Whether more than `cap` images of the kept rows touch a loose box grown by `grow`.
    static bool reaches_past(davinci::hier::MergeAudit& audit, const p7::Rows& rows, const int64_t* ids,
                             int64_t count, const int64_t* boxes, int64_t box_count, int64_t grow, int64_t cap);

    static RouteRequest route_request(const std::string& mode);
    // The layer key of a (layer, datatype) pair of 16 bits each, or -1 for any other pair.
    static int64_t route_key(int64_t layer, int64_t datatype) noexcept;
    // Deferred edge classes (bit 0 horizontal, bit 1 vertical) left by an angle filter, or -1 when the
    // filter is not an exact absolute 0 or 90 degree one and so does not narrow them.
    static int narrow_axes(int axes, double angle, bool absolute, bool exact, bool negate) noexcept;

    enum class Gate { Hierarchy, Small, LowReuse };
    // What a read's route mode decides before any selector runs: the constants gate, a forced route,
    // or the selector (Selector: the caller asks the placement tree's gate).
    enum class Take { Hierarchy, Small, LowReuse, ForcedFlat, ForcedHier, Selector };
    static Take take(const std::string& mode, int64_t stored, int64_t flat, int64_t floor, int64_t reuse);
    // Whether every column[rows[i]] equals value. Every index is range-checked, as a gather would.
    static bool all_through(const int64_t* column, int64_t count, const int64_t* rows, int64_t n, int64_t value);
    static Gate constants(int64_t stored, int64_t flat, int64_t floor, int64_t reuse) noexcept;
    static bool too_much_flat(const davinci::hier::MergeAudit& audit, int64_t flat, double share);
private:
    hierarchy::TypedSpan clean_;
    size_t count_ = 0;
    bool abutting_ = false;
};

}  // namespace davinci::port::hier
