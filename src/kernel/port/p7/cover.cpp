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

#include "port/p7/command_columns.hpp"
#include "port/p7/partner.hpp"
#include "port/stream/result_column.hpp"
#include "bridge/rings.hpp"
#include "api/polygon_set.hpp"
#include <algorithm>
#include <bit>
#include <exception>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace davinci::port::p7 {
namespace {
void validate(const TableView& t) {
    auto offsets = starts(t.sizes, t.rows);
    __int128 end = 0;
    for (i64 r = 0; r < t.rows; ++r) {
        if (t.first[r] != offsets[r]) throw std::invalid_argument("cover table: noncontiguous starts");
        end += t.sizes[r];
    }
    if (end != t.vertices) throw std::invalid_argument("cover table: vertex count differs");
}
void check_rows(const i64* rows, i64 n, i64 nr) {
    for (i64 i = 0; i < n; ++i)
        if (rows[i] < 0 || rows[i] >= nr) throw std::out_of_range("cover row outside table");
}
void append(Rings& to, const Rings& from) {
    to.x.insert(to.x.end(), from.x.begin(), from.x.end());
    to.y.insert(to.y.end(), from.y.begin(), from.y.end());
    to.sizes.insert(to.sizes.end(), from.sizes.begin(), from.sizes.end());
    to.cell.insert(to.cell.end(), from.cell.begin(), from.cell.end());
    to.owner.insert(to.owner.end(), from.owner.begin(), from.owner.end());
}
std::unique_ptr<api::PolygonSet> region(uint32_t key, const TableView& t,
                                       const std::vector<i64>& rows) {
    auto rings = gather(t.x, t.y, t.vertices, t.first, t.sizes, t.cell, t.owner,
                         t.rows, rows.data(), rows.size());
    return bridge::polygon_set_from_rings(key, rings.x.data(), rings.y.data(),
                                          rings.sizes.data(), rings.sizes.size(), true);
}
bool pieces(api::PolygonSet& region, i64 cell, i64 owner, Rings& out) {
    bridge::RingStream stream;
    bridge::hull_and_hole_rings_from_polygon_set(region, stream);
    if (stream.sizes.size() != bridge::polygon_count(region)) return false;
    out.x = std::move(stream.x); out.y = std::move(stream.y); out.sizes = std::move(stream.sizes);
    out.cell.assign(out.sizes.size(), cell); out.owner.assign(out.sizes.size(), owner);
    return true;
}
}

RingColumns take_ring_columns(Rings& rings, bool wide) {
    auto coordinates = [wide](std::vector<i64>& values) {
        if (wide) return stream::take_result(values);
        auto words = narrow(values);
        stream::release64(values);
        return stream::take_result(words);
    };
    auto first = starts(rings.sizes.data(), rings.sizes.size());
    return {coordinates(rings.x), coordinates(rings.y), stream::take_result(rings.sizes),
            stream::take_result(first), stream::take_result(rings.cell), stream::take_result(rings.owner)};
}

void TableColumns::bind(const void* const* fields, const i64* lengths) {
    const i64 rows = lengths[3];
    if (lengths[0] != lengths[1] || lengths[2] != rows || lengths[4] != rows || lengths[5] != rows)
        throw std::invalid_argument("cover table column counts differ");
    std::copy_n(fields, fields_.size(), fields_.begin());
    vertices_ = lengths[0];
    rows_ = rows;
}

TableView TableColumns::read(std::vector<stream::StreamBuffer>& aligned) const {
    std::array<const i64*, 6> words;
    for (size_t i = 0; i < fields_.size(); ++i) {
        const void* data = fields_[i];
        if (reinterpret_cast<uintptr_t>(data) % alignof(i64)) {
            // Each reader owns its alignment copy, including simultaneous reads.
            auto& copy = aligned.emplace_back();
            stream::StreamColumn source{static_cast<const unsigned char*>(data),
                                        i < 2 ? vertices_ : rows_, sizeof(i64), sizeof(i64)};
            copy.assign(source, sizeof(i64));
            data = copy.data();
        }
        words[i] = static_cast<const i64*>(data);
    }
    return {words[0], words[1], words[2], words[3], words[4], words[5], vertices_, rows_};
}

std::vector<i64> constant(i64 count, i64 value) {
    if (count < 0) throw std::invalid_argument("column count must be nonnegative");
    return std::vector<i64>(count, value);
}

std::vector<i64> nonempty_positions(const std::vector<api::PolygonSet*>& regions) {
    // Serial and in order: each region is asked once, as its own emptiness
    // test asks it (a held region may load on that first count).
    std::vector<i64> out;
    out.reserve(regions.size());
    for (std::size_t i = 0; i < regions.size(); ++i)
        if (regions[i]->path_count() != 0) out.push_back(static_cast<i64>(i));
    return out;
}

std::vector<u8> relation_union(const std::vector<const u8*>& columns, i64 n) {
    if (columns.empty() || n < 0) throw std::invalid_argument("cover relation: no columns");
    std::vector<u8> out(n);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < n; ++r) {
        bool inside = false, outside = true, placed = false;
        for (const auto* c : columns) {
            inside |= c[r] == 1; outside &= (c[r] | 2) == 2; placed |= c[r] != 0;
        }
        out[r] = !placed ? 0 : inside ? 1 : outside ? 2 : 4;
    }
    return out;
}
std::vector<u8> covered_bits(const u8* bits, i64 n, const i64* rows, i64 nr) {
    check_rows(rows, nr, n);
    std::vector<u8> out;
    if (n) out.assign(bits, bits+n);
    for (i64 r = 0; r < nr; ++r) out[rows[r]] = 1;
    return out;
}
bool coordinates_fit(const i64* x, const i64* y, i64 n, i64 lo, i64 hi) {
    if (n < 0 || lo > hi) throw std::invalid_argument("invalid coordinate range");
    int fits = 1;
    #pragma omp parallel for schedule(static) reduction(&:fits)
    for (i64 i = 0; i < n; ++i)
        fits &= x[i] >= lo && x[i] <= hi && y[i] >= lo && y[i] <= hi;
    return fits;
}

bool stream_needs_wide(const i64* x, const i64* y, i64 n, bool wide) {
    if (wide) return false;
    int needs = 0;
    #pragma omp parallel for schedule(static) reduction(|:needs)
    for (i64 i = 0; i < n; ++i) {
        // Match the old absolute-maximum test, including its symmetric
        // int32 range and modular int64 absolute value at INT64_MIN.
        auto magnitude = [](i64 v) {
            auto u = std::bit_cast<std::uint64_t>(v);
            return std::bit_cast<i64>(v < 0 ? std::uint64_t(0)-u : u);
        };
        needs |= magnitude(x[i]) > INT32_MAX || magnitude(y[i]) > INT32_MAX;
    }
    return needs;
}
bool all_outside(const u8* bits, i64 n, const i64* rows, i64 nr) {
    check_rows(rows, nr, n);
    int failed = 0;
    #pragma omp parallel for schedule(static) reduction(|:failed)
    for (i64 r = 0; r < nr; ++r) failed |= bits[rows[r]] != 2 && bits[rows[r]] != 0;
    return !failed;
}
std::vector<u8> byte_column(i64 n, u8 value) {
    if (n < 0) throw std::invalid_argument("cover column: negative count");
    return std::vector<u8>(n, value);
}
std::vector<i64> bit_rows(const u8* bits, i64 n, u8 value) {
    std::vector<i64> out;
    for (i64 i = 0; i < n; ++i) if (bits[i] == value) out.push_back(i);
    return out;
}
bool boxes_contained(const i64* boxes, i64 n, const i64* own, i64 no, const i64* rows) {
    check_rows(rows, n, no);
    int failed = 0;
    #pragma omp parallel for schedule(static) reduction(|:failed)
    for (i64 r = 0; r < n; ++r) {
        const auto* b = boxes + 4*r; const auto* a = own + 4*rows[r];
        failed |= b[0] < a[0] || b[1] < a[1] || b[2] > a[2] || b[3] > a[3];
    }
    return !failed;
}
std::vector<i64> signed_areas(const TableView& t) {
    validate(t);
    std::vector<i64> out(t.rows);
    #pragma omp parallel for schedule(static)
    for (i64 r = 0; r < t.rows; ++r) {
        std::uint64_t sum = 0;
        const i64 first = t.first[r], end = first + t.sizes[r];
        for (i64 i = first; i < end; ++i) {
            const i64 next = i+1 == end ? first : i+1;
            sum += std::uint64_t(t.x[i])*std::uint64_t(t.y[next]) -
                   std::uint64_t(t.x[next])*std::uint64_t(t.y[i]);
        }
        out[r] = std::bit_cast<i64>(sum); // array oracle's int64 wrap, without signed overflow
    }
    return out;
}
bool has_placed_area(const TableView& t, const i64* mult, i64 nm) {
    check_rows(t.cell, t.rows, nm);
    auto areas = signed_areas(t);
    int any = 0;
    #pragma omp parallel for schedule(static) reduction(|:any)
    for (i64 r = 0; r < t.rows; ++r) any |= mult[t.cell[r]] > 0 && areas[r] != 0;
    return any;
}
bool flat_share_exceeded(const i64* mult, i64 nm, const i64* cells, i64 n,
                         const i64* flat, i64 nf, double share) {
    check_rows(cells, n, nm); check_rows(flat, nf, n);
    // row_count preserves the original int64 reduction's modular arithmetic.
    const i64 total = row_count(mult, nm, cells, n);
    auto selected = take(cells, n, flat, nf);
    const i64 part = row_count(mult, nm, selected.data(), nf);
    return part > share * total;
}

CellCuts::CellCuts(uint32_t key, const TableView& t, const i64* cut, i64 n,
                    const TableView& partner, bool intersect) {
    validate(t); validate(partner); check_rows(cut, n, t.rows);
    if (n) cut_.assign(cut, cut+n);
    // Ordered cells and stable rows preserve the old argsort/unique traversal.
    std::map<i64, std::vector<i64>> by_cell, cuts;
    for (i64 r = 0; r < partner.rows; ++r) by_cell[partner.cell[r]].push_back(r);
    for (i64 i = 0; i < n; ++i) cuts[t.cell[cut[i]]].push_back(cut[i]);
    struct Group { i64 cell; const std::vector<i64> *mine, *other; };
    std::vector<Group> groups;
    for (const auto& [cell, rows] : cuts) {
        auto found = by_cell.find(cell);
        if (found != by_cell.end()) groups.push_back({cell, &rows, &found->second});
    }
    struct Result { i64 row; Rings q, answer; };
    std::vector<std::vector<Result>> results(groups.size());
    std::vector<std::exception_ptr> errors(groups.size());
    #pragma omp parallel for schedule(static)
    for (i64 g = 0; g < static_cast<i64>(groups.size()); ++g) {
        try {
            const auto& group = groups[g];
            auto theirs = region(key, partner, *group.other);
            const bridge::PolygonRows partners(*theirs, true);
            for (auto row : *group.mine) {
                auto mine = region(key, t, {row});
                const bridge::PolygonRows subjects(*mine);
                std::vector<i64> near;
                if (subjects.size()) {
                    auto bounds=subjects.box(0);
                    for (size_t r=1;r<subjects.size();++r) {
                        const auto b=subjects.box(r);
                        bounds.x0=std::min(bounds.x0,b.x0); bounds.y0=std::min(bounds.y0,b.y0);
                        bounds.x1=std::max(bounds.x1,b.x1); bounds.y1=std::max(bounds.y1,b.y1);
                    }
                    near=partners.meeting(bounds);
                }
                auto local=partners.select(near.data(),near.size());
                auto difference = bridge::boolean_exact(*mine, *local, 2);
                Rings q, answer;
                if (!pieces(*difference, group.cell, t.owner[row], q)) continue;
                if (intersect) {
                    auto intersection = bridge::boolean_exact(*mine, *local, 1);
                    if (!pieces(*intersection, group.cell, t.owner[row], answer)) continue;
                } else answer = q;
                results[g].push_back({row, std::move(q), std::move(answer)});
            }
        } catch (...) { errors[g] = std::current_exception(); }
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    for (auto& group : results) for (auto& result : group) {
        const i64 begin = queries.sizes.size();
        append(queries, result.q);
        const i64 end = queries.sizes.size();
        of_row.insert(of_row.end(), end-begin, result.row);
        tried_.push_back({result.row, begin, end, std::move(result.answer)});
    }
}
std::vector<i64> CellCuts::covered() const {
    std::vector<i64> out;
    for (const auto& tried : tried_) if (tried.qbegin == tried.qend) out.push_back(tried.row);
    return out;
}
CellResolution CellCuts::resolve(const u8* bits, i64 n) const {
    if (n != (tried_.empty() ? 0 : tried_.back().qend)) throw std::invalid_argument("cover pieces: bit count differs");
    // Repeated row IDs fail as a group, as in the old set-based verification.
    std::unordered_set<i64> failed, done;
    for (const auto& attempt : tried_)
        for (i64 q = attempt.qbegin; q < attempt.qend; ++q)
            if (bits[q] & 5) failed.insert(attempt.row);
    CellResolution out;
    for (const auto& attempt : tried_) {
        if (failed.count(attempt.row)) continue;
        done.insert(attempt.row); out.has_pieces = true;
        append(out.pieces, attempt.answer);
    }
    if (done.empty()) out.flat = cut_;
    else {
        for (auto row : cut_) if (!done.count(row)) out.flat.push_back(row);
        std::sort(out.flat.begin(), out.flat.end());
        out.flat.erase(std::unique(out.flat.begin(), out.flat.end()), out.flat.end());
    }
    return out;
}
}  // namespace davinci::port::p7
