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

// What the parts of filters.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: filters.cpp, filters_inside.cpp, filters_relations.cpp, filters_columns.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "port/p3/filters.hpp"
#include "port/geom/geometry_columns.hpp"
#include "checks/parallel.hpp"
#include "port/ring_measures.hpp"
#include "machine/column_ops.hpp"
#include "bridge/edge_lines.hpp"
#include "bridge/distance.hpp"
#include "port/p5/stack_columns.hpp"
#include "bridge/edge_meet.hpp"
#include "bridge/region_probe.hpp"
#include "filtering/polygon_relation.hpp"
#include "filtering/edge_relation.hpp"
#include "api/edge_set.hpp"
#include "connectivity/net_components.hpp"
#include "hier/merge_audit.hpp"
#include "operations/corner_operation.hpp"
#include "bridge/rings.hpp"
#include "bridge/sizer.hpp"
#include <algorithm>
#include <utility>
#include <atomic>
#include <iterator>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <unordered_map>
#include <codecvt>
#include <locale>
#include <regex>
#include <numeric>
#include <ranges>
#include <set>
#include <cmath>
#include <cstdio>
#include <array>
#include <map>
#include <tuple>

namespace davinci::port::p3 {

namespace filters_detail {}
using namespace filters_detail;

namespace filters_detail {
template<class T, class Fill>
hierarchy::TypedSpan filled_column(size_t n, Fill fill) {
    auto store = std::make_shared<ColumnOwner<std::unique_ptr<T[]>>>();
    store->values = std::make_unique_for_overwrite<T[]>(n);
    fill(store->values.get());
    hierarchy::OwnerToken token({store, &store->generation});
    return hierarchy::TypedSpan::from_buffer(std::move(token), std::span(store->values.get(), n));
}
using I = __int128_t;
using U = __uint128_t;
inline I abs128(I v) { return v < 0 ? -v : v; }
inline I integer(const std::string& s) {
    if (s.empty()) return 0;
    size_t k = s[0] == '-' ? 1 : 0;
    I value = 0;
    for (; k < s.size(); ++k) {
        if (s[k] < '0' || s[k] > '9') throw std::invalid_argument("invalid integer bound");
        if (value > ((I{1} << 125) - 10) / 10) throw std::overflow_error("filter bound exceeds 125 bits");
        value = value * 10 + s[k] - '0';
    }
    return s[0] == '-' ? -value : value;
}
struct Rational {
    I num = 0, den = 1;
    bool present = false;
    explicit Rational(const std::string& s) : present(!s.empty()) {
        if (!present) return;
        const auto slash = s.find('/');
        num = integer(s.substr(0, slash));
        if (slash != std::string::npos) den = integer(s.substr(slash + 1));
        if (den <= 0) throw std::invalid_argument("nonpositive filter denominator");
    }
};
// Continued fractions compare without overflowing cross products.
inline int positive_compare(U a, U b, U c, U d) {
    bool reverse = false;
    for (;;) {
        const U q = a / b, r = c / d;
        if (q != r) return ((q > r) != reverse) ? 1 : -1;
        a %= b; c %= d;
        if (!a || !c) return a == c ? 0 : (((a > c) != reverse) ? 1 : -1);
        std::swap(a, b); std::swap(c, d); reverse = !reverse;
    }
}
inline int compare(I n, I d, const Rational& bound) {
    if (d == 0) { n = 0; d = 1; }  // a zero denominator denotes zero
    if ((n < 0) != (bound.num < 0)) return n < 0 ? -1 : 1;
    const int c = positive_compare(abs128(n), d, abs128(bound.num), bound.den);
    return n < 0 ? -c : c;
}
inline U root(U value) {
    U out = 0, bit = U{1} << 126;
    while (bit > value) bit >>= 2;
    while (bit) {
        if (value >= out + bit) { value -= out + bit; out = (out >> 1) + bit; }
        else out >>= 1;
        bit >>= 2;
    }
    return out;
}
inline std::string decimal(I value) {
    if (!value) return "0";
    const bool negative = value < 0;
    U u = abs128(value);
    std::string out;
    while (u) { out.push_back('0' + u % 10); u /= 10; }
    if (negative) out.push_back('-');
    std::reverse(out.begin(), out.end());
    return out;
}
struct Rows {
    bridge::RingStream rings;
    std::vector<size_t> off;
    // The set the rows were exported from (one row per hull); null for rows taken over from a
    // ring stream, whose hole counts are then read from their cuts.
    const geometry::LayerPolygons* source = nullptr;
    explicit Rows(api::PolygonSet& set) : source(&set.get_data()) {
        // A rounded hole landing changes area, perimeter and containment.
        // Reuse the lossless export already used by materialized layers.
        if (!bridge::vertex_keyhole_rings_from_polygon_set(set, rings))
            throw std::invalid_argument("polygon rows could not be exported without rounding");
        off.push_back(0);
        for (auto n : rings.sizes) off.push_back(off.back() + n);
    }
    // Rows over a ring stream already in the product's convention (clockwise
    // outers, holes keyholed in), taken over without a copy.
    explicit Rows(bridge::RingStream&& stream) : rings(std::move(stream)) {
        off.resize(rings.sizes.size() + 1, 0);
        std::inclusive_scan(rings.sizes.begin(), rings.sizes.end(), off.begin() + 1,
                            std::plus<>(), size_t{0});
    }
    I area2(size_t r) const {
        I sum = 0;
        const auto a = off[r], b = off[r + 1];
        for (size_t k = a; k < b; ++k) {
            const auto j = k + 1 == b ? a : k + 1;
            const I term = I(rings.x[k]) * rings.y[j] - I(rings.y[k]) * rings.x[j];
            if (__builtin_add_overflow(sum, term, &sum)) throw std::overflow_error("polygon area exceeds int128");
        }
        return abs128(sum);
    }
    // The measures computed for every row at once, never per row:
    //   "perimeter" -- port/ring_measures.hpp: the ring-scoped winding boundary, rounded once
    //                  from the exact total (whole-layer sorts, per-row sums).
    //   "holes"     -- port/ring_measures.hpp, THE hole counter of the row predicates (p2
    //                  split_if uses it too): the boundary loops of each row wound against it
    //                  (row_hole_loops) -- over the stored set's rows when it has hole ownership
    //                  (stored_hole_counts: a hull with the paths it owns), else over the
    //                  exported rows, one ring each.
    static bool whole_layer(const std::string& measure) { return measure == "perimeter" || measure == "holes"; }
    std::vector<I> whole_layer_column(const std::string& measure) const {
        machine::math::ColumnOps ops;
        const std::vector<int64_t> starts(off.begin(), off.end());
        if (measure == "holes" && source && source->has_valid_topology()) {
            const auto stored = stored_rows(*source);
            if (static_cast<size_t>(stored.rows) != rings.sizes.size())
                throw std::logic_error("hole count: rows do not follow the set's hulls");
            const auto values = stored_hole_counts(ops, stored);
            return std::vector<I>(values.begin(), values.end());
        }
        std::vector<int64_t> one_each(rings.sizes.size());
        std::iota(one_each.begin(), one_each.end(), int64_t{0});
        const auto values = measure == "perimeter"
            ? ring_perimeters(ops, rings.x.data(), rings.y.data(), starts)
            : row_hole_loops(ops, rings.x.data(), rings.y.data(), starts, one_each,
                             static_cast<int64_t>(one_each.size()));
        return std::vector<I>(values.begin(), values.end());
    }
    std::pair<I, I> value(size_t r, const std::string& measure) const {
        const auto a = off[r], b = off[r + 1], n = b - a;
        if (measure == "zero") return {0, 1};
        if (measure == "area") return {area2(r) / 2, 1};
        if (measure == "area2") return {area2(r), 1};
        if (whole_layer(measure)) throw std::logic_error("whole-layer measure asked per row");
        I w = 0, h = 0;
        if (n) {
            auto xmin = rings.x[a], xmax = xmin, ymin = rings.y[a], ymax = ymin;
            for (auto k = a + 1; k < b; ++k) {
                xmin = std::min(xmin, rings.x[k]); xmax = std::max(xmax, rings.x[k]);
                ymin = std::min(ymin, rings.y[k]); ymax = std::max(ymax, rings.y[k]);
            }
            w = I(xmax) - xmin; h = I(ymax) - ymin;
        }
        if (measure == "width") return {w, 1};
        if (measure == "height") return {h, 1};
        if (measure == "min") return {std::min(w, h), 1};
        if (measure == "max") return {std::max(w, h), 1};
        if (measure == "area_ratio") return {2 * w * h, area2(r)};
        if (measure == "aspect") return {std::max(w, h), std::min(w, h)};
        if (measure == "relative_height") return {h, w};
        bool box = n == 4 && (
            (rings.x[a] == rings.x[a + 1] && rings.y[a + 1] == rings.y[a + 2] &&
             rings.x[a + 2] == rings.x[a + 3] && rings.y[a + 3] == rings.y[a]) ||
            (rings.y[a] == rings.y[a + 1] && rings.x[a + 1] == rings.x[a + 2] &&
             rings.y[a + 2] == rings.y[a + 3] && rings.x[a + 3] == rings.x[a]));
        if (measure == "box") return {box, 1};
        if (measure == "square") return {box && w == h, 1};
        if (measure == "rectilinear") {
            bool ortho = n >= 2;
            for (auto k = a; k < b; ++k) {
                const auto j = k + 1 == b ? a : k + 1;
                ortho = ortho && (rings.x[k] == rings.x[j] || rings.y[k] == rings.y[j]);
            }
            return {ortho, 1};
        }
        throw std::invalid_argument("unknown polygon measure");
    }
};
template<class F> std::vector<int64_t> keep_rows(size_t n, F predicate) {
    std::vector<uint8_t> keep(n);
    std::exception_ptr error;
    size_t first_error = n;
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < n; ++r) {
        try { keep[r] = predicate(r); }
        catch (...) {
            #pragma omp critical(p3_filter_error)
            {
                if (r < first_error) {
                    first_error = r;
                    error = std::current_exception();
                }
            }
        }
    }
    if (error) std::rethrow_exception(error);
    std::vector<int64_t> out;
    for (size_t r = 0; r < n; ++r) if (keep[r]) out.push_back(r);
    return out;
}
inline std::vector<uint8_t> cuts(const Rows& rows, size_t row) {
    const auto first = rows.off[row], end = rows.off[row + 1];
    using Edge = std::array<int64_t, 4>;
    std::set<Edge> edges;
    for (size_t k = first; k < end; ++k) {
        const size_t n = k + 1 == end ? first : k + 1;
        edges.insert({rows.rings.x[k], rows.rings.y[k], rows.rings.x[n], rows.rings.y[n]});
    }
    std::vector<uint8_t> out(end - first);
    for (size_t k = first; k < end; ++k) {
        const size_t n = k + 1 == end ? first : k + 1;
        out[k - first] = edges.count({rows.rings.x[n], rows.rings.y[n], rows.rings.x[k], rows.rings.y[k]});
    }
    return out;
}

bool contained(const Rows& a, size_t ar, const Rows& b, size_t br, const uint8_t* cut);
inline bool contained(const Rows& a, size_t ar, const Rows& b, size_t br) {
    if (a.off[ar] == a.off[ar + 1] || b.off[br] == b.off[br + 1]) return false;
    const auto cut = cuts(b, br);
    return contained(a, ar, b, br, cut.data());
}

inline std::atomic<int64_t> inside_exact_pairs{0};
inline std::atomic<int64_t> inside_cut_flag_builds{0};
inline std::atomic<int64_t> inside_area_answers{0};
inline std::atomic<int64_t> relation_whole_answers{0};

bool relation_whole_layer(api::PolygonSet& primary, api::PolygonSet& secondary, const std::string& mode,
                          int64_t lo, int64_t hi, bool negate, std::vector<int64_t>& out);

// The device lane's options for an area test (bridge::rows_sharing_area_on_device); a
// `min_rings` of 0 keeps it on the CPU.
struct AreaLane {
    int64_t budget = 0;
    int64_t min_rings = 0;
    int64_t min_join_rings = 16384;
};

bool inside_by_area(api::PolygonSet& receiver, api::PolygonSet& argument, bool keep_inside,
                    std::vector<int64_t>& out, const AreaLane& lane = AreaLane{});

}  // namespace filters_detail

}  // namespace davinci::port::p3
