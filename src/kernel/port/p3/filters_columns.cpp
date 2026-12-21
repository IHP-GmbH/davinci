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
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include "port/p3/filters_detail.hpp"

namespace davinci::port::p3 {

namespace filters_detail {

namespace {
size_t weight_index(size_t index, size_t count) {
    if (index >= count) {
#if defined(__GLIBCXX__)
        throw std::out_of_range("vector::_M_range_check: __n (which is " + std::to_string(index) +
                                ") >= this->size() (which is " + std::to_string(count) + ")");
#else
        std::vector<int64_t>().at(index);
#endif
    }
    return index;
}
int64_t weight_at(RowView column, size_t index) {
    return column[weight_index(index, column.size())];
}

}  // namespace

}  // namespace filters_detail
std::pair<std::string, std::string> weighted_totals(api::PolygonSet& set,
    RowView owners, const WeightPlan& p) {
    const Rows rows(set);
    if (owners.size() != rows.rings.sizes.size() || p.level.size() != p.mult.size() ||
        p.cell.size() != static_cast<size_t>(p.mag.size) || p.sp.size() != p.sr.size() || p.ap.size() != p.ar.size() ||
        p.ap.size() != p.ac.size() || p.ap.size() != p.an.size())
        throw std::invalid_argument("multiplicity totals: mismatched columns");
    std::vector<double> weights(p.level.size(), 0);
    weights.at(p.top) = 1;
    const int64_t depth = p.level.empty() ? -1 : *std::max_element(p.level.begin(), p.level.end());
    // Match the source's level sweep and accumulation order, with the
    // authorised magnification arithmetic confined to the cell weights.
    for (int64_t level = 0; level <= depth; ++level) {
        for (size_t j = 0; j < p.sp.size(); ++j) {
            if (weight_at(p.level, p.sp[j]) != level) continue;
            const auto ref = p.sr[j];
            const double mag = p.mag.real(weight_index(ref, p.mag.size));
            const double scale = mag * mag;
            weights.at(weight_at(p.cell, ref)) += weights.at(p.sp[j]) * scale;
        }
        for (size_t j = 0; j < p.ap.size(); ++j) {
            if (weight_at(p.level, p.ap[j]) != level) continue;
            const auto ref = p.ar[j];
            const double mag = p.mag.real(weight_index(ref, p.mag.size));
            const double scale = mag * mag;
            weights.at(weight_at(p.cell, ref)) += weights.at(p.ap[j]) * scale * (I(p.ac[j]) * p.an[j]);
        }
    }
    bool whole = true;
    for (auto w : weights) whole = whole && std::isfinite(w) && w == std::nearbyint(w);
    std::vector<I> areas(owners.size());
    keep_rows(owners.size(), [&](size_t r) { areas[r] = rows.area2(r); return false; });
    I count = 0, area = 0;
    double fractional = 0;
    for (size_t r = 0; r < owners.size(); ++r) {
        const auto cell = weight_at(p.cell, owners[r]);
        count += weight_at(p.mult, cell);
        if (whole) {
            if (weights.at(cell) > INT64_MAX) throw std::overflow_error("area weight exceeds int64");
            I contribution;
            if (__builtin_mul_overflow(I(static_cast<int64_t>(weights.at(cell))), areas[r], &contribution) ||
                __builtin_add_overflow(area, contribution, &area)) throw std::overflow_error("weighted area exceeds int128");
        } else fractional += weights.at(cell) * static_cast<double>(areas[r]);
    }
    if (whole) return {decimal(count), decimal(area)};
    if (!std::isfinite(fractional)) throw std::overflow_error("area weight is not finite");
    const int size = std::snprintf(nullptr, 0, "%.0f", std::nearbyint(fractional));
    std::string text(size + 1, '\0');
    std::snprintf(text.data(), text.size(), "%.0f", std::nearbyint(fractional));
    text.resize(size);
    return {decimal(count), text};
}
static void validate_rows(int64_t size, RowView rows) {
    if (std::adjacent_find(rows.begin(), rows.end(), std::greater_equal<int64_t>()) != rows.end())
        throw std::invalid_argument("select: a reference array must be sorted ascending with no repeats -- it is a SET of the referenced layer's rows");
    if (!rows.empty() && (rows.front() < 0 || rows.back() >= size))
        throw std::invalid_argument("select: reference names rows " + std::to_string(rows.front()) + ".." +
                                    std::to_string(rows.back()) + " of a layer with " + std::to_string(size) + " rows");
}
std::vector<int64_t> checked_rows(int64_t size, RowView rows) {
    validate_rows(size, rows);
    return {rows.begin(), rows.end()};
}
std::vector<int64_t> agreed_rows(int64_t size, RowView source, RowView kept) {
    validate_rows(source.size(), kept);
    std::vector<uint8_t> state(size, 0), selected(source.size(), 0);
    for (const auto r : kept) selected[r] = 1;
    for (size_t r = 0; r < source.size(); ++r) {
        if (source[r] < 0 || source[r] >= size) throw std::invalid_argument("image row outside stored owner");
        state[source[r]] |= selected[r] ? 1 : 2;
    }
    std::vector<int64_t> out;
    for (int64_t r = 0; r < size; ++r) {
        if (state[r] == 3) return {-1};
        if (state[r] == 1) out.push_back(r);
    }
    return out;
}
std::vector<int64_t> constant_column(int64_t size, int64_t value) {
    return std::vector<int64_t>(size, value);
}

std::vector<int64_t> occurrence_ids(RowView rows, int64_t stride) {
    if (stride < 0) throw std::invalid_argument("negative identity stride");
    std::unordered_map<int64_t, int64_t> next;
    std::vector<int64_t> out;
    out.reserve(rows.size());
    std::for_each(rows.begin(), rows.end(), [&](int64_t row) {
        if (row < 0 || row >= stride) throw std::invalid_argument("placed identity row out of range");
        const I value = I(next[row]++) * stride + row;
        if (value > INT64_MAX) throw std::overflow_error("placed identity exceeds int64");
        out.push_back(static_cast<int64_t>(value));
    });
    return out;
}

std::vector<int64_t> indexed_owners(RowView offsets, RowView owners, RowView rows, bool all_rows) {
    if (offsets.size() != owners.size() + 1 || offsets.front() != 0 ||
        !std::is_sorted(offsets.begin(), offsets.end()))
        throw std::invalid_argument("implicit edge owner windows are invalid");
    std::vector<int64_t> out(all_rows ? static_cast<size_t>(offsets.back()) : rows.size());
    if (all_rows) {
        // Contiguous windows expand in owner order, including empty windows.
        for (size_t r = 0; r < owners.size(); ++r)
            std::fill(out.begin() + offsets[r], out.begin() + offsets[r + 1], owners[r]);
    } else {
        const auto limit = offsets.back();
        if (std::any_of(rows.begin(), rows.end(), [=](int64_t row) { return row < 0 || row >= limit; }))
            throw std::out_of_range("implicit edge row outside owner");
        const int threads = checks::detail::threads_for(rows.size(), checks::detail::kTeamGrain, omp_get_max_threads());
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto end = std::upper_bound(offsets.begin() + 1, offsets.end(), rows[r]);
            out[r] = owners[end - offsets.begin() - 1];
        }
    }
    return out;
}

int64_t count_placements(RowView owners, RowView cells, RowView weights) {
    const auto aligned_words = [](RowView column) {
        return !column.narrow() && reinterpret_cast<uintptr_t>(column.data()) % alignof(int64_t) == 0;
    };
    if (aligned_words(owners) && aligned_words(cells) && aligned_words(weights)) {
        return p5::weighted_count({owners.data(), owners.size()}, {cells.data(), cells.size()},
                                  {weights.data(), weights.size()});
    }
    // A narrow or unaligned source is read byte-safely in the same ordered reduction.
    return std::accumulate(owners.begin(), owners.end(), int64_t{0}, [&](int64_t total, int64_t variant) {
        if (variant < 0 || static_cast<uint64_t>(variant) >= cells.size())
            throw std::invalid_argument("count: owner is no variant");
        const auto cell = cells[variant];
        if (cell < 0 || static_cast<uint64_t>(cell) >= weights.size())
            throw std::invalid_argument("count: variant is no cell");
        const auto weight = weights[cell];
        if (weight < 0 || weight > INT64_MAX - total) throw std::overflow_error("count exceeds int64");
        return total + weight;
    });
}

std::vector<int64_t> gather_values(RowView values, RowView rows) {
    // The geometry gather accepts wide arrays and already batches their copies.
    if (!values.narrow() && !rows.narrow()) {
        auto buffer = geom::gather_column(values.data(), values.size(), rows.data(), rows.size());
        buffer->words.resize(rows.size());
        return std::move(buffer->words);
    }
    if (rows.size() < checks::detail::kTeamGrain) {
        std::vector<int64_t> out(rows.size());
        std::transform(rows.begin(), rows.end(), out.begin(), [&](int64_t at) {
            if (at < 0 || static_cast<uint64_t>(at) >= values.size())
                throw std::invalid_argument("row index outside column");
            return values[at];
        });
        return out;
    }
    try {
        return p5::gather(values, rows);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("row index outside column");
    }
}

namespace filters_detail {

namespace {
template<class Operation>
auto typed_result(hierarchy::ColumnKind kind, Operation make) {
    using Kind = hierarchy::ColumnKind;
    switch (kind) {
        case Kind::Int64: return make.template operator()<int64_t>();
        case Kind::Int32: return make.template operator()<int32_t>();
        case Kind::Int16: return make.template operator()<int16_t>();
        case Kind::Int8: return make.template operator()<int8_t>();
        case Kind::UInt16: return make.template operator()<uint16_t>();
        case Kind::UInt32: return make.template operator()<uint32_t>();
        case Kind::UInt64: return make.template operator()<uint64_t>();
        case Kind::UInt8: return make.template operator()<uint8_t>();
        case Kind::Bool: return make.template operator()<bool>();
        case Kind::Float64: return make.template operator()<double>();
    }
    throw std::invalid_argument("unknown result column kind");
}

}  // namespace

}  // namespace filters_detail

hierarchy::TypedSpan take_as(std::vector<int64_t>& values, hierarchy::ColumnKind kind) {
    if (kind == hierarchy::ColumnKind::Int64) return take_column(values);
    return typed_result(kind, [&]<class T>() {
        return filled_column<T>(values.size(), [&](T* dest) {
            std::copy(values.begin(), values.end(), dest);
        });
    });
}

template<class T>
static void gather_into(RowView values, RowView rows, T* dest) {
    const int threads = checks::detail::threads_for(rows.size(), checks::detail::kTeamGrain, omp_get_max_threads());
    int invalid = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1) reduction(|:invalid)
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto row = rows[i];
        if (row < 0 || static_cast<uint64_t>(row) >= values.size()) invalid = 1;
        else dest[i] = static_cast<T>(values[row]);
    }
    if (invalid) throw std::invalid_argument("row index outside column");
}

hierarchy::TypedSpan gather_as(RowView values, RowView rows, hierarchy::ColumnKind kind) {
    return typed_result(kind, [&]<class T>() {
        return filled_column<T>(rows.size(), [&](T* dest) { gather_into(values, rows, dest); });
    });
}

void export_gather(RowView values, RowView rows, hierarchy::ColumnKind kind, void* dest) {
    typed_result(kind, [&]<class T>() { gather_into(values, rows, static_cast<T*>(dest)); });
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> point_metadata(size_t count) {
    std::pair<std::vector<int64_t>, std::vector<int64_t>> out;
    out.first.resize(count);
    out.second.resize(count);
    geom::point_windows(out.first.data(), out.second.data(), count);
    return out;
}

template<class T>
static void fill_label_boxes(RowView x, RowView y, int64_t grow, std::vector<T>& xs,
                             std::vector<T>& ys, std::vector<int64_t>& sizes) {
    const size_t count = x.size();
    if (count != y.size()) throw std::invalid_argument("label columns differ in length");
    constexpr int64_t bound = int64_t{1} << 29;
    if (grow < 0 || grow > bound)
        throw std::overflow_error("texts: box enlargement outside coordinate window");
    xs.resize(count * 4);
    ys.resize(count * 4);
    sizes.assign(count, 4);
    int outside = 0;
    const int threads = checks::detail::threads_for(count, checks::detail::kTeamGrain, omp_get_max_threads());
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1) reduction(|:outside)
    for (size_t k = 0; k < count; ++k) {
        const auto px = x[k], py = y[k];
        if (px < -bound + grow || px > bound - grow || py < -bound + grow || py > bound - grow) {
            outside = 1;
            continue;
        }
        const auto ax = px - grow, bx = px + grow;
        const auto ay = py - grow, by = py + grow;
        // Keep the builder's clockwise ring and starting vertex.
        xs[4*k] = ax; xs[4*k+1] = bx; xs[4*k+2] = bx; xs[4*k+3] = ax;
        ys[4*k] = by; ys[4*k+1] = by; ys[4*k+2] = ay; ys[4*k+3] = ay;
    }
    if (outside) throw std::overflow_error("texts: point or box outside coordinate window");
}

bridge::RingStream label_boxes(RowView x, RowView y, int64_t grow) {
    bridge::RingStream out;
    fill_label_boxes(x, y, grow, out.x, out.y, out.sizes);
    return out;
}

void label_boxes32(RowView x, RowView y, int64_t grow, hierarchy::TypedSpan& boxed_x,
                   hierarchy::TypedSpan& boxed_y, hierarchy::TypedSpan& counts) {
    std::vector<int32_t> xs, ys;
    std::vector<int64_t> sizes;
    fill_label_boxes(x, y, grow, xs, ys, sizes);
    boxed_x = take_column(xs);
    boxed_y = take_column(ys);
    counts = take_column(sizes);
}

std::vector<int64_t> complement(int64_t size, RowView rows) {
    validate_rows(size, rows);
    std::vector<int64_t> out;
    size_t k = 0;
    for (int64_t r = 0; r < size; ++r) {
        if (k < rows.size() && rows[k] == r) ++k;
        else out.push_back(r);
    }
    return out;
}
std::vector<int64_t> combine(RowView mine,
                            const std::vector<RowView>& conditions, int mode) {
    std::vector<std::unordered_set<int64_t>> sets;
    for (const auto& c : conditions) sets.emplace_back(c.begin(), c.end());
    return keep_rows(mine.size(), [&](size_t r) {
        bool hit = mode == 0;
        for (const auto& s : sets) {
            if (mode == 0) hit = hit && s.count(mine[r]);
            else hit = hit || s.count(mine[r]);
        }
        return mode == 2 ? !hit : hit;
    });
}
std::vector<int64_t> matching(const std::vector<std::string>& texts,
                              const std::string& pattern, bool all, bool glob, bool negate) {
    if (glob && !all && pattern.find_first_of("{}") != std::string::npos)
        throw std::invalid_argument("texts: brace alternation is unsupported");
    std::wstring_convert<std::codecvt_utf8<wchar_t>> convert;
    const std::wregex expression(glob && !all ? convert.from_bytes(pattern) : L"");
    return keep_rows(texts.size(), [&](size_t r) {
        // One matcher per row; the compiled Unicode expression is shared read-only.
        std::wstring_convert<std::codecvt_utf8<wchar_t>> decoder;
        const bool hit = all || (glob ? std::regex_match(decoder.from_bytes(texts[r]), expression)
                                     : pattern == texts[r]);
        return hit != negate;
    });
}

namespace filters_detail {

namespace {
size_t pair_size(const p4::PairView& pairs) {
    const size_t n = pairs.columns.front().size();
    for (const auto& col : pairs.columns) {
        if (col.size() != n) throw std::invalid_argument("edge-pair columns differ in length");
        if (std::any_of(col.begin(), col.end(), [](int64_t v) { return abs128(v) > (I{1} << 29); }))
            throw std::overflow_error("edge-pair coordinate outside proven window");
    }
    return n;
}
std::pair<int64_t, int64_t> pair_direction(const p4::PairView& pairs, size_t r) {
    const auto& c = pairs.columns;
    const int64_t ax = c[2][r] - c[0][r], ay = c[3][r] - c[1][r];
    const int64_t bx = c[6][r] - c[4][r], by = c[7][r] - c[5][r];
    const int64_t dot = static_cast<int64_t>(abs128(I(ax) * bx + I(ay) * by));
    const int64_t cross = static_cast<int64_t>(abs128(I(ax) * by - I(ay) * bx));
    const auto divisor = std::max<int64_t>(std::gcd(dot, cross), 1);
    return {dot / divisor, cross / divisor};
}

}  // namespace

}  // namespace filters_detail
std::vector<int64_t> pair_length(const p4::PairView& pairs,
                                 const Window& window, bool both) {
    const auto n = pair_size(pairs);
    const auto& c = pairs.columns;
    const Rational lo(window.lo), hi(window.hi);
    if (lo.num < 0 || hi.num < 0) throw std::invalid_argument("length bounds must be nonnegative");
    return keep_rows(n, [&](size_t r) {
        bool sides[2];
        for (size_t side = 0; side < 2; ++side) {
            const size_t k = 4 * side;
            const I dx = I(c[k + 2][r]) - c[k][r], dy = I(c[k + 3][r]) - c[k + 1][r];
            const U ell = dx * dx + dy * dy;
            const U q = root(ell);
            const I length = q + (ell - q * q > q);
            const bool hit = (!lo.present || compare(length, 1, lo) >= 0) &&
                (!hi.present || compare(length, 1, hi) < (window.inclusive ? 1 : 0));
            sides[side] = hit != window.negate;
        }
        return both ? sides[0] && sides[1] : sides[0] || sides[1];
    });
}
int64_t pair_angle_limit(const p4::PairView& pairs) {
    const auto n = pair_size(pairs);
    int64_t widest = 1;
    #pragma omp parallel for reduction(max:widest) schedule(static)
    for (size_t r = 0; r < n; ++r) {
        const auto [x, y] = pair_direction(pairs, r);
        widest = std::max({widest, x, y});
    }
    return (int64_t{1} << 62) / widest;
}
std::vector<int64_t> pair_angle(const p4::PairView& pairs,
                               int64_t lx, int64_t ly, int64_t hx, int64_t hy,
                               bool exact, bool negate, bool lower_all, bool upper_all,
                               bool lower_none, bool upper_none) {
    const auto n = pair_size(pairs);
    return keep_rows(n, [&](size_t r) {
        const auto [x, y] = pair_direction(pairs, r);
        const bool degenerate = x == 0 && y == 0;
        bool hit;
        if (exact) hit = degenerate || (!lower_none && I(lx) * y == I(ly) * x && I(lx) * x + I(ly) * y > 0);
        else hit = !degenerate && !lower_none && !upper_none &&
            (lower_all || I(lx) * y - I(ly) * x >= 0) &&
            (upper_all || I(hx) * y - I(hy) * x < 0);
        return hit != negate;
    });
}
std::unique_ptr<api::EdgeSet> edge_relation(api::EdgeSet& primary, api::EdgeSet& secondary,
                                           int mode, int64_t lo, int64_t hi, bool negate) {
    if (mode == 0)
        return bridge::edges_by_cover(primary, secondary, bridge::EdgeCover::kCovered, !negate);
    return filtering::select_by_edge_relation_mode(primary, secondary,
        static_cast<filtering::EdgeRelationMode>(mode),
        negate ? filtering::EdgeRelationSelection::Unmatched : filtering::EdgeRelationSelection::Matched, lo, hi);
}
std::unique_ptr<api::EdgeSet> edge_region_relation(api::EdgeSet& primary, api::PolygonSet& secondary,
                                                  int mode, int64_t lo, int64_t hi, bool negate) {
    return filtering::select_by_edge_polygon_relation_mode(primary, secondary.get_data(),
        static_cast<filtering::EdgeRelationMode>(mode),
        negate ? filtering::EdgeRelationSelection::Unmatched : filtering::EdgeRelationSelection::Matched, lo, hi);
}
std::vector<int64_t> region_edge_relation(api::PolygonSet& primary, api::EdgeSet& secondary,
                                         int64_t lo, int64_t hi, bool negate) {
    const auto& data = primary.get_data();
    const auto keep = filtering::compute_interacting_owner_keep_by_edge_relation(secondary, data, lo, hi);
    std::vector<int64_t> out;
    int64_t row = 0;
    for (size_t k = 0; k < data.paths.size(); ++k) {
        if (data.has_valid_topology() && data.owner_idx[k] != static_cast<int32_t>(k)) continue;
        const size_t index = keep.size() == data.paths.size() ? k : static_cast<size_t>(row);
        if ((index < keep.size() && keep[index] != 0) != negate) out.push_back(row);
        ++row;
    }
    return out;
}

namespace filters_detail {

namespace {
std::pair<int64_t, int64_t> edge_direction(const std::vector<int32_t>& c, size_t r) {
    int64_t x = int64_t(c[4 * r + 2]) - c[4 * r], y = int64_t(c[4 * r + 3]) - c[4 * r + 1];
    if (x < 0 || (x == 0 && y < 0)) { x = -x; y = -y; }
    const auto gcd = std::max<int64_t>(std::gcd(x, y), 1);
    return {x / gcd, y / gcd};
}

}  // namespace

}  // namespace filters_detail
int64_t edge_angle_limit(api::EdgeSet& edges) {
    std::vector<int32_t> c;
    bridge::edges_from_edge_set(edges, true, c);
    int64_t widest = 1;
    #pragma omp parallel for reduction(max:widest) schedule(static)
    for (size_t r = 0; r < c.size() / 4; ++r) {
        const auto [x, y] = edge_direction(c, r);
        widest = std::max({widest, x, std::abs(y)});
    }
    return (int64_t{1} << 62) / widest;
}
std::vector<int64_t> edge_angle(api::EdgeSet& edges, int64_t lx, int64_t ly, int64_t hx, int64_t hy,
                               bool exact, bool negate, bool absolute, int family) {
    std::vector<int32_t> c;
    bridge::edges_from_edge_set(edges, true, c);
    return keep_rows(c.size() / 4, [&](size_t r) {
        const auto [x, y] = edge_direction(c, r);
        bool hit;
        if (family) {
            const bool ortho = x == 0 || y == 0, diagonal = x == std::abs(y);
            hit = family == 1 ? ortho : family == 2 ? ortho || diagonal : diagonal;
        } else if (exact) {
            hit = I(lx) * y - I(ly) * x == 0 && I(lx) * x + I(ly) * y > 0;
            if (absolute && ly < 0) hit = false;
            else if (absolute) hit = hit || (I(lx) * y + I(ly) * x == 0 && I(lx) * x - I(ly) * y > 0);
        } else {
            hit = I(lx) * y - I(ly) * x >= 0 && I(hx) * y - I(hy) * x < 0;
            const auto reflected = x ? -y : y;  // vertical directions normalize to +90 again
            if (absolute) hit = hit || (I(lx) * reflected - I(ly) * x >= 0 && I(hx) * reflected - I(hy) * x < 0);
        }
        return (x || y) && (hit != negate);
    });
}

}  // namespace davinci::port::p3
