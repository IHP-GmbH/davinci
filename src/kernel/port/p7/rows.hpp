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
#include <cstdint>
#include <vector>
#include "hier/merge_audit.hpp"
#include "../core/hierarchy/owner_view.hpp"

namespace davinci::port::p7 {
using i64 = std::int64_t;
using u8 = std::uint8_t;
struct Split {
    std::vector<i64> stored, flat;
    bool refused = false;
};
// No placement expansion: all decisions are over the audit's stored rows.
class Rows {
public:
    Rows(std::shared_ptr<const hier::MergeAudit> audit, const i64* cells, i64 n);
    std::vector<i64> clean(bool dirty) const;
    std::vector<i64> present(const i64* rows, i64 n) const;
    std::vector<u8> mask(const i64* rows, i64 n) const;
    std::vector<i64> measures(const i64* rows, i64 n) const;
    i64 images(const i64* rows, i64 n) const;
    bool has_images(const i64* rows, i64 n) const;
    bool rectangles(const i64* rows, i64 n) const;
    std::vector<u8> squares(const i64* rows, i64 n, bool negate) const;
    std::vector<u8> window(const i64* rows, i64 n, int which,
                          bool has_lo, i64 lo, bool has_hi, i64 hi,
                          bool exact, bool negate, bool& ambiguous) const;
    Split decide(const i64* rows, i64 n, const u8* bits, i64 nb,
                 int mode, bool negate, double share) const;
    std::vector<u8> join_flags(const i64* rows, i64 n, const u8* states, i64 pieces) const;
    std::vector<u8> join_flags(const i64* rows, i64 n, const std::vector<const u8*>& columns) const;
    bool lengths_kept(const i64* rows, i64 n, bool has_lo, i64 lo,
                      bool has_hi, i64 hi, bool exact, bool negate) const;
    std::vector<i64> shrink_survivors(const i64* rows, i64 n, i64 dx, i64 dy) const;
    i64 max_span(const i64* rows, i64 n) const;
private:
    std::shared_ptr<const hier::MergeAudit> audit_;
    std::vector<i64> cells_;
    void check(const i64* rows, i64 n) const;
    void close(const i64* rows, i64 n, std::vector<u8>& flags) const;
};
std::vector<i64> ring_boxes(const i64* x, const i64* y, i64 nv,
                            const i64* sizes, i64 n);
std::vector<i64> cover_boxes(const i64* x, const i64* y, i64 nv,
                             const i64* sizes, i64 n);
std::vector<i64> box_rings(const i64* boxes, i64 n);
using SpanPair = std::pair<hierarchy::TypedSpan, hierarchy::TypedSpan>;
SpanPair halves(std::vector<i64>& packed);
SpanPair halves(std::vector<u8>& packed);
struct Tiles { std::vector<i64> offsets, ids; };
Tiles boxes_by_tile(const i64* boxes, i64 n, const i64* xs, i64 nx,
                    const i64* ys, i64 ny, i64 halo);
std::vector<i64> reached_cells(const i64* boxes, i64 n, const i64* tile,
                               i64 halo, i64 grow, i64 cell_halos, i64 grid_side);
std::vector<std::int32_t> narrow(const i64* values, i64 n);
std::vector<std::int32_t> narrow(const std::vector<i64>& values);
// Narrowings since load long enough for a thread team (131,072 values on), whatever threads -- tests.
int64_t narrow_teams();
std::vector<i64> starts(const i64* sizes, i64 n);
std::vector<i64> take(const i64* column, i64 nc, const i64* rows, i64 n);
std::vector<i64> choose(const i64* rows, i64 n, const u8* mask, bool negate);
i64 row_count(const i64* mult, i64 nm, const i64* cells, i64 n);
struct Rings { std::vector<i64> x, y, sizes, cell, owner; };
Rings gather(const i64* x, const i64* y, i64 nv, const i64* starts,
             const i64* sizes, const i64* cells, const i64* owners, i64 nr,
             const i64* rows, i64 n, std::vector<i64>* offsets = nullptr);
std::vector<u8> window_mask(const i64* values, i64 n, bool has_lo, i64 lo,
                             bool has_hi, i64 hi, bool exact, bool negate);
bool all_equal(const i64* values, i64 n, i64 value);
std::vector<i64> edge_variants(const i64* variants, i64 nv, const i64* offsets,
                                i64 no, const i64* rows, i64 n, bool implicit);
i64 median_box_area(const i64* x, const i64* y, i64 nv, const i64* first,
                     const i64* sizes, i64 n);
struct Variants {
    std::vector<i64> cell, code, ident, nvid;
    std::vector<u8> ortho, identity, exact, quarter, mirror;
    std::vector<double> angle, mag;
    std::vector<u8> nonmirror;
};
Variants variants(const i64* cells, const double* angle, const double* mag,
                   const u8* mirror, i64 n, i64 nc);
void level_check(const i64* cells, i64 nv, i64 nc, const i64* parents,
                  const i64* children, i64 ne, i64 chosen);
// Classification and spatial selection of whole ring streams. Thresholds are
// supplied by the caller's route settings, rather than chosen by the kernel.
std::vector<i64> classified_boxes(const i64* x, const i64* y, i64 nv,
                                  const i64* sizes, i64 n, bool sloped,
                                  i64 vertices, i64 hollow);
struct Stream { std::vector<i64> x, y, sizes; };
class Zone {
public:
    Zone(const i64* boxes, i64 n, i64 grow, i64 grid_side);
    std::vector<u8> meets(const i64* boxes, i64 n) const;
    Stream select(const i64* x, const i64* y, i64 nv, const i64* sizes,
                  i64 n, const Zone* also) const;
private:
    __int128 x0_ = 0, y0_ = 0, side_ = 1;
    i64 nx_ = 0, ny_ = 0;
    std::vector<i64> table_;
    bool hit(const i64* box) const;
};
std::vector<i64> unique_records(const std::vector<const i64*>& columns, i64 n);
std::vector<i64> pack_columns(const std::vector<const i64*>& columns, i64 n);
std::vector<i64> concatenate(const std::vector<const i64*>& columns, const std::vector<i64>& sizes);
std::vector<i64> union_rows(const i64* a, i64 na, const i64* b, i64 nb);
struct PairTables { std::vector<i64> first, second; };
PairTables owned_pairs(const i64* first, const i64* second, i64 n, const i64* tile);
std::vector<i64> pair_result(const i64* first, const i64* second, i64 n);
std::vector<i64> near_boxes(const i64* boxes, i64 nb, const i64* rows, i64 n,
                            const i64* tile, i64 halo);
i64 owned_box_count(const i64* boxes, i64 n, const i64* tile);
std::vector<i64> grown_boxes(const i64* boxes, i64 n, i64 grow);
}  // namespace davinci::port::p7
