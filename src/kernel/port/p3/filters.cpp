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
#include "port/p3/filters.hpp"
#include "port/ring_measures.hpp"
#include "machine/column_ops.hpp"
#include "bridge/edge_lines.hpp"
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
#include <set>
#include <cmath>
#include <cstdio>
#include <array>
#include <map>
#include <tuple>

namespace davinci::port::p3 {
namespace {
using I = __int128_t;
using U = __uint128_t;
I abs128(I v) { return v < 0 ? -v : v; }
I integer(const std::string& s) {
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
int positive_compare(U a, U b, U c, U d) {
    bool reverse = false;
    for (;;) {
        const U q = a / b, r = c / d;
        if (q != r) return ((q > r) != reverse) ? 1 : -1;
        a %= b; c %= d;
        if (!a || !c) return a == c ? 0 : (((a > c) != reverse) ? 1 : -1);
        std::swap(a, b); std::swap(c, d); reverse = !reverse;
    }
}
int compare(I n, I d, const Rational& bound) {
    if (d == 0) { n = 0; d = 1; }  // a zero denominator denotes zero
    if ((n < 0) != (bound.num < 0)) return n < 0 ? -1 : 1;
    const int c = positive_compare(abs128(n), d, abs128(bound.num), bound.den);
    return n < 0 ? -c : c;
}
U root(U value) {
    U out = 0, bit = U{1} << 126;
    while (bit > value) bit >>= 2;
    while (bit) {
        if (value >= out + bit) { value -= out + bit; out = (out >> 1) + bit; }
        else out >>= 1;
        bit >>= 2;
    }
    return out;
}
std::string decimal(I value) {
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
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < n; ++r) {
        try { keep[r] = predicate(r); }
        catch (...) {
            #pragma omp critical(p3_filter_error)
            { if (!error) error = std::current_exception(); }
        }
    }
    if (error) std::rethrow_exception(error);
    std::vector<int64_t> out;
    for (size_t r = 0; r < n; ++r) if (keep[r]) out.push_back(r);
    return out;
}
struct Predicate {
    Rational lo, hi;
    bool inclusive, negate;
    explicit Predicate(const Window& w) : lo(w.lo), hi(w.hi), inclusive(w.inclusive), negate(w.negate) {}
    bool operator()(I n, I d = 1) const {
        const bool hit = (!lo.present || compare(n, d, lo) >= 0) &&
                         (!hi.present || compare(n, d, hi) < (inclusive ? 1 : 0));
        return hit != negate;
    }
};
void check_audited_rows(const hier::MergeAudit& audit, const std::vector<int64_t>& rows) {
    if (audit.refused()) throw std::invalid_argument("stored filter: audit refused");
    const auto count = audit.row_kinds().size();
    for (auto r : rows)
        if (r < 0 || static_cast<size_t>(r) >= count)
            throw std::invalid_argument("stored filter: row outside audit");
}
}  // namespace

std::vector<int64_t> audited_filter(const hier::MergeAudit& audit, const std::vector<int64_t>& owners,
    const std::vector<int64_t>& rows, const std::string& measure, const Window& window) {
    check_audited_rows(audit, rows);
    const auto& boxes = audit.row_boxes();
    const auto& kinds = audit.row_kinds();
    const auto& areas = audit.row_area2();
    const auto& axes = audit.axis_classes();
    if (measure != "area" && measure != "min" && measure != "max" && measure != "width" &&
        measure != "height" && measure != "square") throw std::invalid_argument("unknown stored measure");
    if (measure == "width" || measure == "height") {
        if (owners.size() != kinds.size()) throw std::invalid_argument("stored filter: owner count mismatch");
        for (auto r : rows)
            if (owners[r] < 0 || static_cast<size_t>(owners[r]) >= axes.size())
                throw std::invalid_argument("stored filter: owner outside audit");
    }
    const Predicate passes(window);
    std::vector<uint8_t> keep(rows.size());
    int disagreement = 0;
    #pragma omp parallel for schedule(static) reduction(|:disagreement)
    for (size_t k = 0; k < rows.size(); ++k) {
        const auto r = rows[k];
        if (kinds[r] != hier::MergeAudit::kRect && kinds[r] != hier::MergeAudit::kPlain) continue;
        const auto& b = boxes[r];
        const I w = I(b.x1) - b.x0, h = I(b.y1) - b.y0;
        if (measure == "area") keep[k] = passes(areas[r] / 2);
        else if (measure == "square") keep[k] = passes(kinds[r] == hier::MergeAudit::kRect && w == h);
        else if (measure == "min") keep[k] = passes(std::min(w, h));
        else if (measure == "max") keep[k] = passes(std::max(w, h));
        else {
            const bool upright = passes(measure == "width" ? w : h);
            const bool turned = passes(measure == "width" ? h : w);
            const auto frame = axes[owners[r]];
            disagreement |= frame == 3 && upright != turned;
            keep[k] = frame == 2 ? turned : upright;
        }
    }
    if (disagreement) return {-1};
    std::vector<int64_t> out;
    for (size_t k = 0; k < rows.size(); ++k) if (keep[k]) out.push_back(rows[k]);
    return out;
}

std::vector<int64_t> audited_ratio(const hier::MergeAudit& audit, const std::vector<int64_t>& rows,
    bool area, double lo, double hi, bool empty, bool whole, bool negate) {
    check_audited_rows(audit, rows);
    const auto& boxes = audit.row_boxes();
    const auto& kinds = audit.row_kinds();
    const auto& areas = audit.row_area2();
    int uncertain = 0;
    const auto positions = keep_rows(rows.size(), [&](size_t k) {
        const auto r = rows[k];
        if (kinds[r] != hier::MergeAudit::kRect && kinds[r] != hier::MergeAudit::kPlain) return false;
        if (empty || whole) return whole;
        const auto& b = boxes[r];
        const I w = I(b.x1) - b.x0, h = I(b.y1) - b.y0;
        const double value = area ? (kinds[r] == hier::MergeAudit::kRect ? 1.0 :
            2.0 * static_cast<double>(w) * static_cast<double>(h) / areas[r]) :
            static_cast<double>(std::max(w, h)) / static_cast<double>(std::min(w, h));
        // Preserve the adapter's existing uncertainty gate. Such windows
        // continue through the exact native ring filter, without a body call.
        const bool near = (std::isfinite(lo) && std::abs(value - lo) <= 1e-9 * std::max(1.0, std::abs(lo))) ||
                          (std::isfinite(hi) && std::abs(value - hi) <= 1e-9 * std::max(1.0, std::abs(hi)));
        if (near) {
            #pragma omp atomic write
            uncertain = 1;
        }
        return ((value >= lo) && (value <= hi)) != negate;
    });
    if (uncertain) return {-1};
    std::vector<int64_t> out;
    out.reserve(positions.size());
    for (auto k : positions) out.push_back(rows[k]);
    return out;
}

bool audited_lengths_any(const hier::MergeAudit& audit, const std::vector<int64_t>& rows, const Window& window) {
    check_audited_rows(audit, rows);
    const auto& boxes = audit.row_boxes();
    const Predicate passes(window);
    int any = 0;
    #pragma omp parallel for schedule(static) reduction(|:any)
    for (size_t k = 0; k < rows.size(); ++k) {
        const auto& b = boxes[rows[k]];
        any |= passes(I(b.x1) - b.x0) || passes(I(b.y1) - b.y0);
    }
    return any;
}

std::vector<uint8_t> window_mask(const std::vector<int64_t>& values, const Window& window) {
    const Predicate passes(window);
    std::vector<uint8_t> out(values.size());
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < values.size(); ++k) out[k] = passes(values[k]);
    return out;
}

std::vector<uint8_t> square_rings(const std::vector<int64_t>& x, const std::vector<int64_t>& y,
    const std::vector<int64_t>& sizes) {
    if (x.size() != y.size()) throw std::invalid_argument("square rings: coordinate count mismatch");
    std::vector<size_t> starts(sizes.size() + 1);
    for (size_t k = 0; k < sizes.size(); ++k) {
        if (sizes[k] < 0 || static_cast<uint64_t>(sizes[k]) > x.size() - starts[k])
            throw std::invalid_argument("square rings: invalid vertex count");
        starts[k + 1] = starts[k] + sizes[k];
    }
    if (starts.back() != x.size()) throw std::invalid_argument("square rings: unused vertices");
    std::vector<uint8_t> out(sizes.size());
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < sizes.size(); ++k) {
        if (sizes[k] != 4) continue;
        const auto a = starts[k];
        const bool box = (x[a] == x[a + 1] && y[a + 1] == y[a + 2] && x[a + 2] == x[a + 3] && y[a + 3] == y[a]) ||
                         (y[a] == y[a + 1] && x[a + 1] == x[a + 2] && y[a + 2] == y[a + 3] && x[a + 3] == x[a]);
        out[k] = box && abs128(I(x[a + 2]) - x[a]) == abs128(I(y[a + 2]) - y[a]);
    }
    return out;
}

bool grids_aligned(const std::vector<std::vector<int64_t>>& columns, int64_t gx, int64_t gy) {
    if (gx <= 0 || gy <= 0) throw std::invalid_argument("stored grid: grids must be positive");
    int misaligned = 0;
    for (const auto& values : columns) {
        #pragma omp parallel for schedule(static) reduction(|:misaligned)
        for (size_t k = 0; k < values.size(); ++k) misaligned |= values[k] % gx != 0 || values[k] % gy != 0;
    }
    return !misaligned;
}

namespace {
std::atomic<int64_t> keyhole_exports{0};   // Rows built over a keyhole export by filter / total, since load
// AREA, PERIMETER AND HOLES OF EVERY ROW FROM THE SET'S OWN PATHS -- no keyhole
// export. 1.2.0's C++ route measured a merged set as it holds it
// (PolygonSet::with_area over owner_idx: a hull's area less its holes'),
// never stitching: a field polygon with half a million holes stitched into one
// 3-million-vertex ring cost 2 s to export for an area filter that needs none
// of it (GF180 comp DF.10 on caravel_180014fb). Rows are the hulls in path
// order with the paths they own (port/ring_measures stored_rows), the order
// the export's rows follow. Area: |hull| - sum |holes| per row (the keyhole
// ring's shoelace); perimeter and holes: the one counters. False when the set
// has no hole ownership or the measure is another (the caller exports).
bool stored_column(api::PolygonSet& set, const std::string& measure, std::vector<I>& out) {
    const bool box = measure == "width" || measure == "height" || measure == "min" || measure == "max";
    if (!box && measure != "area" && measure != "area2" && measure != "perimeter" && measure != "holes") return false;
    const auto& data = set.get_data();
    if (!data.has_valid_topology()) return false;
    const auto stored = stored_rows(data);
    machine::math::ColumnOps ops;
    if (box) {                                       // the hull's box: a row's first ring
        std::vector<size_t> hull(static_cast<size_t>(stored.rows));
        for (size_t k = 0; k < stored.ring_row.size(); ++k)
            if (k == 0 || stored.ring_row[k - 1] != stored.ring_row[k]) hull[static_cast<size_t>(stored.ring_row[k])] = k;
        out.assign(hull.size(), 0);
        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < hull.size(); ++r) {
            const auto a = static_cast<size_t>(stored.off[hull[r]]), b = static_cast<size_t>(stored.off[hull[r] + 1]);
            if (a == b) continue;
            const auto [x0, x1] = std::minmax_element(stored.x.begin() + a, stored.x.begin() + b);
            const auto [y0, y1] = std::minmax_element(stored.y.begin() + a, stored.y.begin() + b);
            const I w = I(*x1) - *x0, h = I(*y1) - *y0;
            out[r] = measure == "width" ? w : measure == "height" ? h : measure == "min" ? std::min(w, h) : std::max(w, h);
        }
        return true;
    }
    if (measure == "perimeter" || measure == "holes") {
        const auto values = measure == "perimeter" ? stored_perimeters(ops, stored) : stored_hole_counts(ops, stored);
        out.assign(values.begin(), values.end());
        return true;
    }
    const size_t rings = stored.ring_row.size();
    std::vector<I> twice(rings);
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < rings; ++k) {
        I sum = 0;
        const auto a = static_cast<size_t>(stored.off[k]), b = static_cast<size_t>(stored.off[k + 1]);
        for (size_t j = a; j < b; ++j) {
            const size_t i = j + 1 == b ? a : j + 1;
            sum += I(stored.x[j]) * stored.y[i] - I(stored.y[j]) * stored.x[i];
        }
        twice[k] = abs128(sum);
    }
    out.assign(static_cast<size_t>(stored.rows), 0);
    for (size_t k = 0; k < rings; ++k) {            // the hull is a row's first ring
        const auto row = static_cast<size_t>(stored.ring_row[k]);
        out[row] += (k == 0 || stored.ring_row[k - 1] != stored.ring_row[k]) ? twice[k] : -twice[k];
    }
    if (measure == "area") for (auto& v : out) v /= 2;
    return true;
}
}  // namespace
int64_t p3_keyhole_exports() { return keyhole_exports.load(); }
std::vector<int64_t> filter(api::PolygonSet& set, const std::string& measure, const Window& window) {
    std::vector<I> stored;
    if (stored_column(set, measure, stored)) {
        const Predicate passes(window);
        return keep_rows(stored.size(), [&](size_t r) { return passes(stored[r], 1); });
    }
    keyhole_exports.fetch_add(1, std::memory_order_relaxed);
    const Rows rows(set);
    const Predicate passes(window);
    if (Rows::whole_layer(measure)) {
        const auto column = rows.whole_layer_column(measure);
        return keep_rows(column.size(), [&](size_t r) { return passes(column[r], 1); });
    }
    return keep_rows(rows.rings.sizes.size(), [&](size_t r) {
        const auto [n, d] = rows.value(r, measure);
        return passes(n, d);
    });
}
std::vector<int64_t> payload_groups(api::PolygonSet& set) {
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(set, stream);
    connectivity::RingSpan span;
    span.x = stream.x.data(); span.y = stream.y.data(); span.wide = true;
    span.sizes = stream.sizes.data(); span.rings = stream.sizes.size(); span.vertices = stream.x.size();
    std::vector<int64_t> groups(span.rings);
    connectivity::NetComponentStats stats;
    connectivity::net_components({span}, {{0, 0}}, 0, groups.data(), stats);
    return groups;
}
std::string total(api::PolygonSet& set, const std::string& measure) {
    std::vector<I> values;
    if (!stored_column(set, measure, values)) {
        keyhole_exports.fetch_add(1, std::memory_order_relaxed);
        const Rows rows(set);
        values.resize(rows.rings.sizes.size());
        if (Rows::whole_layer(measure)) values = rows.whole_layer_column(measure);
        else keep_rows(values.size(), [&](size_t r) { values[r] = rows.value(r, measure).first; return false; });
    }
    I sum = 0;
    for (auto v : values) {
        if (__builtin_add_overflow(sum, v, &sum)) throw std::overflow_error("polygon total exceeds int128");
    }
    if (measure == "area" && sum > INT64_MAX) throw std::overflow_error("total area exceeds int64");
    return decimal(sum);
}
std::string cell_frame_total(api::PolygonSet& set, const std::vector<int64_t>& owners,
                             const std::vector<int64_t>& variant_cell,
                             const std::vector<int64_t>& cell_multiplicity, const std::string& measure) {
    // Each stored row measured as its cell holds it (the per-polygon value
    // total() takes), counted once per image of its cell: one parallel pass
    // for the values and their weights, then one exact sum.
    if (measure != "area" && measure != "perimeter")
        throw std::invalid_argument("cell-frame total: area or perimeter");
    const Rows rows(set);
    const size_t n = rows.rings.sizes.size();
    if (owners.size() != n) throw std::invalid_argument("cell-frame total: one owner per row");
    // A whole-layer measure (perimeter: port/ring_measures, one value per stored
    // row) is taken for every row at once; the per-row ones row by row.
    std::vector<I> column;
    if (Rows::whole_layer(measure)) column = rows.whole_layer_column(measure);
    std::vector<I> values(n);
    keep_rows(n, [&](size_t r) {
        const int64_t v = owners[r];
        if (v < 0 || static_cast<size_t>(v) >= variant_cell.size())
            throw std::out_of_range("cell-frame total: owner variant outside the plan");
        const int64_t cell = variant_cell[v];
        if (cell < 0 || static_cast<size_t>(cell) >= cell_multiplicity.size())
            throw std::out_of_range("cell-frame total: owner cell outside the plan");
        const I value = column.empty() ? rows.value(r, measure).first : column[r];
        if (__builtin_mul_overflow(value, I(cell_multiplicity[cell]), &values[r]))
            throw std::overflow_error("cell-frame total exceeds int128");
        return false;
    });
    I sum = 0;
    for (auto v : values)
        if (__builtin_add_overflow(sum, v, &sum)) throw std::overflow_error("cell-frame total exceeds int128");
    if (measure == "area" && sum > INT64_MAX) throw std::overflow_error("total area exceeds int64");
    return decimal(sum);
}
std::vector<double> measurements(api::PolygonSet& set, const std::string& measure) {
    const Rows rows(set);
    std::vector<double> values(rows.rings.sizes.size());
    if (Rows::whole_layer(measure)) {
        const auto column = rows.whole_layer_column(measure);
        for (size_t r = 0; r < column.size(); ++r) values[r] = static_cast<double>(column[r]);
        return values;
    }
    keep_rows(values.size(), [&](size_t r) {
        const auto [n, d] = rows.value(r, measure);
        values[r] = d == 0 ? 0.0 : static_cast<double>(n) / static_cast<double>(d);
        return false;
    });
    return values;
}
namespace {
// The preserved containment predicate: classify vertices and doubled edge
// midpoints, reject proper crossings, exterior abutments and enclosed holes.
// RingStream supplies clockwise keyholes; retraced cuts are not walls.
struct RingPoint { I x, y; };
I product_sum(I ax, I ay, I bx, I by, bool subtract) {
    I first, second, result;
    if (__builtin_mul_overflow(ax, bx, &first) ||
        __builtin_mul_overflow(ay, by, &second) ||
        (subtract ? __builtin_sub_overflow(first, second, &result)
                  : __builtin_add_overflow(first, second, &result)))
        throw std::overflow_error("relation: integer product exceeds int128");
    return result;
}
I orient(RingPoint a, RingPoint b, RingPoint p) {
    return product_sum(b.x - a.x, b.y - a.y, p.y - a.y, p.x - a.x, true);
}
RingPoint point(const Rows& rows, size_t k, I scale = 1) {
    return {I(rows.rings.x[k]) * scale, I(rows.rings.y[k]) * scale};
}
int locate(const Rows& rows, size_t row, RingPoint p, I scale = 1) {
    bool parity = false;
    const auto first = rows.off[row], end = rows.off[row + 1];
    for (size_t k = first; k < end; ++k) {
        const auto a = point(rows, k, scale), b = point(rows, k + 1 == end ? first : k + 1, scale);
        const I cross = orient(a, b, p);
        if (!cross && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
                      std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y)) return 0;
        if ((a.y > p.y) != (b.y > p.y))
            parity ^= (b.y > a.y) == (cross > 0);
    }
    return parity ? 1 : -1;
}
std::vector<uint8_t> cuts(const Rows& rows, size_t row) {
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
// `cut`: b's ring br's cut flags (cuts(b, br)), one per vertex -- given by a
// caller that tests many rows against one ring, so they are built once.
bool contained(const Rows& a, size_t ar, const Rows& b, size_t br, const uint8_t* cut) {
    const auto af = a.off[ar], ae = a.off[ar + 1], bf = b.off[br], be = b.off[br + 1];
    if (af == ae || bf == be) return false;
    for (size_t k = af; k < ae; ++k) {
        const auto p = point(a, k), q = point(a, k + 1 == ae ? af : k + 1);
        if (locate(b, br, p) < 0 || locate(b, br, {p.x + q.x, p.y + q.y}, 2) < 0) return false;
        bool same = false, anti = false;
        for (size_t j = bf; j < be; ++j) {
            if (cut[j - bf]) continue;
            const auto u = point(b, j), v = point(b, j + 1 == be ? bf : j + 1);
            const I o1 = orient(p, q, u), o2 = orient(p, q, v), o3 = orient(u, v, p), o4 = orient(u, v, q);
            if (((o1 < 0 && o2 > 0) || (o1 > 0 && o2 < 0)) &&
                ((o3 < 0 && o4 > 0) || (o3 > 0 && o4 < 0))) return false;
            if (o1 || o2 || o3 || o4) continue;
            const bool span = p.x != q.x
                ? std::max(std::min(p.x, q.x), std::min(u.x, v.x)) < std::min(std::max(p.x, q.x), std::max(u.x, v.x))
                : std::max(std::min(p.y, q.y), std::min(u.y, v.y)) < std::min(std::max(p.y, q.y), std::max(u.y, v.y));
            const I dot = product_sum(q.x - p.x, q.y - p.y, v.x - u.x, v.y - u.y, false);
            same |= span && dot > 0;
            anti |= span && dot < 0;
        }
        if (anti && !same && a.area2(ar) > 0) return false;
    }
    for (size_t j = bf; j < be; ++j) {
        const size_t prev = j == bf ? be - 1 : j - 1;
        if ((!cut[j - bf] || !cut[prev - bf]) && locate(a, ar, point(b, j)) > 0) return false;
    }
    return true;
}
bool contained(const Rows& a, size_t ar, const Rows& b, size_t br) {
    if (a.off[ar] == a.off[ar + 1] || b.off[br] == b.off[br + 1]) return false;
    const auto cut = cuts(b, br);
    return contained(a, ar, b, br, cut.data());
}

// The rows (ring order, ascending) of a keyhole ring stream whose outline has
// a sloped edge. A keyhole cut is not outline: it is the one sloped edge its
// ring walks both ways, so a sloped edge whose reverse is an edge of the same
// ring does not count. Whole-column steps: one pass marks the sloped edges,
// one sort of their (ring, from, to) keys, one binary search per sloped edge
// for its reverse, one compaction. Memory: 40 B per sloped edge.
std::vector<int64_t> sloped_outline_rows(const Rows& rows) {
    using Key = std::array<int64_t, 5>;
    std::vector<Key> forward;
    const size_t n = rows.rings.sizes.size();
    for (size_t r = 0; r < n; ++r) {
        const auto first = rows.off[r], end = rows.off[r + 1];
        for (size_t k = first; k < end; ++k) {
            const size_t to = k + 1 == end ? first : k + 1;
            if (rows.rings.x[to] != rows.rings.x[k] && rows.rings.y[to] != rows.rings.y[k])
                forward.push_back({int64_t(r), rows.rings.x[k], rows.rings.y[k],
                                   rows.rings.x[to], rows.rings.y[to]});
        }
    }
    std::vector<Key> sorted = forward;
    std::sort(sorted.begin(), sorted.end());
    std::vector<int64_t> out;
    for (const auto& e : forward) {
        const Key reverse{e[0], e[3], e[4], e[1], e[2]};
        if (!std::binary_search(sorted.begin(), sorted.end(), reverse)) out.push_back(e[0]);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// The rows of `all` (ascending, 0..count-1) that are not in `drop` (ascending).
std::vector<int64_t> complement_rows(size_t count, const std::vector<int64_t>& drop) {
    std::vector<int64_t> out;
    out.reserve(count - std::min(count, drop.size()));
    size_t d = 0;
    for (size_t r = 0; r < count; ++r) {
        while (d < drop.size() && drop[d] < int64_t(r)) ++d;
        if (d < drop.size() && drop[d] == int64_t(r)) continue;
        out.push_back(int64_t(r));
    }
    return out;
}

std::atomic<int64_t> inside_exact_pairs{0};
std::atomic<int64_t> inside_cut_flag_builds{0};
std::atomic<int64_t> inside_area_answers{0};
std::atomic<int64_t> relation_whole_answers{0};

// `covering`, `outside` and `overlapping` of two MERGED operands as ONE
// whole-layer call of the geometry core's relation, mapped back to the
// receiver's rows (hull order, ascending), into `out`; false when the form is
// not taken here (an unmerged side) and the caller keeps the per-row form.
// The 1.2.0 algorithm (python/davinci/_cppfilters.py at 7e98fa4d):
// `_cpp_cover` 1732-1785 (`Region.covering`, one call), and the
// `sharing_area` fallback of `outside` / `overlapping` (`Region.sharing_area`
// in `_kernel.pyx`: the geometry core's outside / not_outside), with
// `Region.rows_of` (`bridge::subset_rows`) for the row positions.
bool relation_whole_layer(api::PolygonSet& primary, api::PolygonSet& secondary, const std::string& mode,
                          int64_t lo, int64_t hi, bool negate, std::vector<int64_t>& out) {
    auto merged = [](api::PolygonSet& s) {
        return s.get_data().paths.empty() || (s.is_merge_normalized() && !s.is_merge_sticky_raw());
    };
    if (!merged(primary) || !merged(secondary)) return false;
    std::unique_ptr<api::PolygonSet> picked;
    if (mode == "covering")
        picked = negate ? primary.not_covering(secondary, lo, hi) : primary.covering(secondary, lo, hi);
    else if (mode == "outside")
        picked = negate ? primary.not_outside(secondary) : primary.outside(secondary);
    else if (mode == "overlapping")
        picked = negate ? primary.not_overlapping(secondary, lo, hi) : primary.overlapping(secondary, lo, hi);
    else
        return false;
    out = bridge::subset_rows(primary, *picked);
    if (std::any_of(out.begin(), out.end(), [](int64_t r) { return r < 0; })) return false;
    std::sort(out.begin(), out.end());
    return true;
}

// `inside` (keep_inside) / `not_inside` of a MERGED RECTILINEAR receiver by the
// area test, into `out` (receiver rows, hull order, ascending); false when the
// form is not taken here and the caller keeps the pair predicate.
//
// The 1.2.0 algorithm (`_cppfilters.py` at 7e98fa4d: `_cpp_region_inside`
// 2098-2195, `_inside_rows_by_area` 318-365, `_with_exact_near_rows` 367-398,
// `_sloped_polygon_rows` 69-112), step for step:
//  1. a receiver polygon P lies in the closure of the merged argument A iff
//     P - A has no area; P is part of the merged receiver R, so P - A is
//     P & (R - A): one exact boolean and the whole-layer area test
//     (`bridge::rows_sharing_area`) replace a point location per pair;
//  2. only the CANDIDATES (rows sharing area with A) can be inside, so the
//     boolean runs over them alone; when that area test declines, the
//     boolean runs over the whole receiver, and when the area test declines
//     again the geometry core's outside / not_outside relation answers;
//  3. a crossing of a sloped edge can round off the grid, so sloped argument
//     polygons are split off: the receiver polygons touching one (`near`)
//     are answered by the exact point predicate against the argument
//     polygons they touch -- never against the whole argument.
// Work: the booleans and the area tests are bounded by what interacts; the
// exact predicate runs on the near rows' candidate pairs only (counted in
// `inside_exact_pairs`).
bool inside_by_area(api::PolygonSet& receiver, api::PolygonSet& argument, bool keep_inside,
                    std::vector<int64_t>& out) {
    // 1.2.0 took this form for a merged rectilinear receiver only; the rest
    // kept the exact predicate over box-pair candidates.
    if (!receiver.is_merge_normalized() || receiver.is_merge_sticky_raw()) return false;
    if (!argument.get_data().paths.empty() &&
        (!argument.is_merge_normalized() || argument.is_merge_sticky_raw())) return false;
    const size_t count = bridge::polygon_count(receiver);
    out.clear();
    if (count == 0) return true;
    if (bridge::polygon_count(*receiver.non_rectilinear()) != 0) return false;
    // 3. split the sloped argument polygons off
    const Rows whole_rows(argument);
    const auto sloped = sloped_outline_rows(whole_rows);
    api::PolygonSet* rectilinear = &argument;
    std::unique_ptr<api::PolygonSet> rectilinear_part, near;
    if (!sloped.empty()) {
        const auto kept = complement_rows(whole_rows.rings.sizes.size(), sloped);
        rectilinear_part = bridge::select_polygons(argument, kept.data(), kept.size());
        rectilinear = rectilinear_part.get();
        auto sloped_part = bridge::select_polygons(argument, sloped.data(), sloped.size());
        near = receiver.interacting(*sloped_part, 1, std::numeric_limits<int64_t>::max());
    }
    // 1-2. the area test over the candidates, else over the whole receiver
    std::vector<int64_t> rows, candidates;
    bool decided = false;
    if (bridge::rows_sharing_area(receiver, *rectilinear, false, candidates)) {
        std::vector<int64_t> inside;
        decided = true;
        if (!candidates.empty()) {
            auto chosen = bridge::select_polygons(receiver, candidates.data(), candidates.size());
            auto outside = bridge::boolean_exact(*chosen, *rectilinear, 2);
            std::vector<int64_t> found;
            decided = bridge::rows_sharing_area(*chosen, *outside, true, found);
            for (auto f : found) inside.push_back(candidates.at(size_t(f)));
        }
        if (decided) rows = keep_inside ? inside : complement_rows(count, inside);
    }
    if (!decided) {
        auto outside = bridge::boolean_exact(receiver, *rectilinear, 2);
        if (!bridge::rows_sharing_area(receiver, *outside, keep_inside, rows)) {
            auto selection = keep_inside ? receiver.outside(*outside) : receiver.not_outside(*outside);
            rows = bridge::subset_rows(receiver, *selection);
            if (std::any_of(rows.begin(), rows.end(), [](int64_t r) { return r < 0; })) return false;
            std::sort(rows.begin(), rows.end());
        }
    }
    if (!near || bridge::polygon_count(*near) == 0) {
        out = std::move(rows);
        return true;
    }
    // 3. the near rows' answers replaced by the exact predicate against the
    // argument polygons they touch
    auto near_rows = bridge::subset_rows(receiver, *near);
    if (std::any_of(near_rows.begin(), near_rows.end(), [](int64_t r) { return r < 0; })) return false;
    auto touching = argument.interacting(*near, 1, std::numeric_limits<int64_t>::max());
    const Rows near_stream(*near), touching_stream(*touching);
    const auto query = filtering::polygon_relation_candidates(near->get_data(), touching->get_data());
    // one parallel pass over the near rows' candidate pairs (keep_rows
    // carries a thrown overflow out of the parallel region)
    const auto inside_near = keep_rows(near_rows.size(), [&](size_t r) {
        for (int32_t j : query.rows.at(r)) {
            inside_exact_pairs.fetch_add(1, std::memory_order_relaxed);
            if (contained(near_stream, r, touching_stream, size_t(j))) return true;
        }
        return false;
    });
    std::vector<uint8_t> near_in(near_rows.size(), 0);
    for (auto r : inside_near) near_in[size_t(r)] = 1;
    std::vector<int64_t> replaced = near_rows;
    std::sort(replaced.begin(), replaced.end());
    std::set_difference(rows.begin(), rows.end(), replaced.begin(), replaced.end(), std::back_inserter(out));
    for (size_t r = 0; r < near_rows.size(); ++r)
        if (bool(near_in[r]) == keep_inside) out.push_back(near_rows[r]);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}
}
int64_t inside_exact_pair_count() { return inside_exact_pairs.load(); }
int64_t inside_cut_flag_build_count() { return inside_cut_flag_builds.load(); }
int64_t inside_area_answer_count() { return inside_area_answers.load(); }
int64_t relation_whole_answer_count() { return relation_whole_answers.load(); }

std::pair<std::vector<int64_t>, std::vector<int64_t>> deep_inside_copies(
        const int64_t* x, const int64_t* y, size_t vertex_capacity, const int64_t* sizes, size_t ring_count,
        const int64_t* frame, const int64_t* pid, int64_t subject_rows, bool negate) {
    // The 1.2.0 deep containment (python/davinci/hier/selects.py at 7e98fa4d,
    // deep_inside_select 597-660, _merged_turned 416-452), step for step:
    // the copies come resolved per frame (the caller's resolve of the
    // combined operand at the exact contact map); the argument's copies are
    // merged frame by frame; one frame-scoped spatial join pairs each
    // subject copy with the merged rings that can contain it; the exact
    // containment predicate runs on those pairs alone. Work: the per-frame
    // merge, one sort of each side's boxes by (frame, left), one sweep, then
    // the predicate on the candidate pairs (counted in inside_exact_pairs).
    std::vector<size_t> starts(ring_count + 1, 0);
    std::inclusive_scan(sizes, sizes + ring_count, starts.begin() + 1, std::plus<>(), size_t{0});
    const size_t vertex_count = starts[ring_count];
    if (vertex_count > vertex_capacity || std::any_of(sizes, sizes + ring_count, [](int64_t n) { return n < 0; }))
        throw std::invalid_argument("deep inside: ring sizes do not tile the vertex columns");
    // the two sides, each in copy order (one compaction pass)
    std::vector<int64_t> subject, argument;
    for (size_t r = 0; r < ring_count; ++r) {
        if (pid[r] < 0) throw std::invalid_argument("deep inside: a copy without a stored row");
        (pid[r] < subject_rows ? subject : argument).push_back(int64_t(r));
    }
    // the argument's copies merged frame by frame (a zero sizing is the merge)
    bridge::RingStream gathered;
    std::vector<int64_t> argument_frame(argument.size());
    gathered.sizes.resize(argument.size());
    for (size_t k = 0; k < argument.size(); ++k) {
        const size_t r = size_t(argument[k]);
        gathered.sizes[k] = sizes[r];
        argument_frame[k] = frame[r];
        gathered.x.insert(gathered.x.end(), x + starts[r], x + starts[r + 1]);
        gathered.y.insert(gathered.y.end(), y + starts[r], y + starts[r + 1]);
    }
    std::vector<bridge::RingStream> answers;
    std::vector<int64_t> answer_frames;
    if (!argument.empty() &&
        bridge::sized_rings_per_frame(0, gathered.x.data(), gathered.y.data(), gathered.sizes.data(),
                                      gathered.sizes.size(), gathered.x.size(), argument_frame.data(),
                                      0, 0, 2, answers, answer_frames) != 0)
        throw std::runtime_error("deep inside: the per-frame merge refused");
    gathered = {};
    bridge::RingStream merged;
    std::vector<int64_t> merged_frame;
    for (size_t k = 0; k < answers.size(); ++k) {
        merged.x.insert(merged.x.end(), answers[k].x.begin(), answers[k].x.end());
        merged.y.insert(merged.y.end(), answers[k].y.begin(), answers[k].y.end());
        merged.sizes.insert(merged.sizes.end(), answers[k].sizes.begin(), answers[k].sizes.end());
        merged_frame.insert(merged_frame.end(), answers[k].sizes.size(), answer_frames[k]);
        answers[k] = {};
    }
    const Rows rings(std::move(merged));
    bridge::RingStream copies;
    copies.x.assign(x, x + vertex_count);
    copies.y.assign(y, y + vertex_count);
    copies.sizes.assign(sizes, sizes + ring_count);
    const Rows copy_rows(std::move(copies));
    // boxes, one parallel pass per side
    using Box = std::array<int64_t, 4>;
    auto box_of = [](const Rows& rows, size_t r) {
        Box b{INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN};
        for (size_t k = rows.off[r]; k < rows.off[r + 1]; ++k) {
            b[0] = std::min(b[0], rows.rings.x[k]); b[1] = std::min(b[1], rows.rings.y[k]);
            b[2] = std::max(b[2], rows.rings.x[k]); b[3] = std::max(b[3], rows.rings.y[k]);
        }
        return b;
    };
    const size_t ring_total = rings.rings.sizes.size();
    std::vector<Box> subject_box(subject.size()), ring_box(ring_total);
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < subject.size(); ++k) subject_box[k] = box_of(copy_rows, size_t(subject[k]));
    #pragma omp parallel for schedule(static)
    for (size_t m = 0; m < ring_total; ++m) ring_box[m] = box_of(rings, m);
    // one frame-scoped sweep: a merged ring that contains a copy contains its box
    std::vector<int64_t> by_left(subject.size()), ring_order(ring_total);
    std::iota(by_left.begin(), by_left.end(), 0);
    std::iota(ring_order.begin(), ring_order.end(), 0);
    std::sort(by_left.begin(), by_left.end(), [&](int64_t a, int64_t b) {
        return std::make_pair(frame[subject[a]], subject_box[a][0]) <
               std::make_pair(frame[subject[b]], subject_box[b][0]); });
    std::sort(ring_order.begin(), ring_order.end(), [&](int64_t a, int64_t b) {
        return std::make_pair(merged_frame[a], ring_box[a][0]) < std::make_pair(merged_frame[b], ring_box[b][0]); });
    std::vector<size_t> pair_start(subject.size() + 1, 0);
    std::vector<int32_t> pair_ring;
    std::vector<int64_t> active;
    size_t next = 0;
    int64_t current = INT64_MIN;
    for (size_t p = 0; p < by_left.size(); ++p) {
        const auto& s = subject_box[by_left[p]];
        const int64_t f = frame[subject[by_left[p]]];
        if (f != current) {
            active.clear();
            current = f;
            while (next < ring_total && merged_frame[ring_order[next]] < f) ++next;
        }
        while (next < ring_total && merged_frame[ring_order[next]] == f && ring_box[ring_order[next]][0] <= s[0])
            active.push_back(ring_order[next++]);
        size_t kept = 0;
        for (int64_t m : active) {
            const auto& b = ring_box[m];
            if (b[2] < s[0]) continue;                       // left behind by every later copy
            active[kept++] = m;
            if (b[1] <= s[1] && b[2] >= s[2] && b[3] >= s[3]) pair_ring.push_back(int32_t(m));
        }
        active.resize(kept);
        pair_start[p + 1] = pair_ring.size();
    }
    // THE MERGED RINGS' CUT FLAGS, ONCE PER RING some pair names, before the
    // pass: 1.2.0 built them once per operand (hier/selects.py at 7e98fa4d,
    // _operand_of's cut_positions, read by every pair in inside_pairs);
    // built per pair, a ring of thousands of points met by thousands of copies
    // was sorted thousands of times (caravel_18100002's PL.6: 114 s for
    // 95,863 pairs). The same flags (`cuts`), so the same answers. Memory: one
    // byte per merged-ring vertex. Counted (inside_cut_flag_builds).
    std::vector<uint8_t> named(ring_total, 0);
    for (int32_t m : pair_ring) named[size_t(m)] = 1;
    std::vector<size_t> needed;
    for (size_t m = 0; m < ring_total; ++m)
        if (named[m]) needed.push_back(m);
    std::vector<uint8_t> cut_flags(rings.rings.x.size(), 0);
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t k = 0; k < needed.size(); ++k) {
        const auto flags = cuts(rings, needed[k]);
        std::copy(flags.begin(), flags.end(), cut_flags.begin() + static_cast<std::ptrdiff_t>(rings.off[needed[k]]));
    }
    inside_cut_flag_builds.fetch_add(static_cast<int64_t>(needed.size()), std::memory_order_relaxed);
    // the exact predicate on the candidate pairs, one parallel pass
    const auto inside = keep_rows(by_left.size(), [&](size_t p) {
        for (size_t k = pair_start[p]; k < pair_start[p + 1]; ++k) {
            inside_exact_pairs.fetch_add(1, std::memory_order_relaxed);
            const size_t m = size_t(pair_ring[k]);
            if (contained(copy_rows, size_t(subject[by_left[p]]), rings, m, cut_flags.data() + rings.off[m]))
                return true;
        }
        return false;
    });
    std::vector<uint8_t> hit(subject.size(), 0);
    for (auto p : inside) hit[size_t(by_left[size_t(p)])] = 1;
    std::vector<int64_t> passing;
    for (size_t k = 0; k < subject.size(); ++k)
        if (bool(hit[k]) != negate) passing.push_back(int64_t(k));
    return {std::move(subject), std::move(passing)};
}
static std::vector<int64_t> relation_impl(api::PolygonSet& primary, api::PolygonSet& secondary,
                            const std::string& mode, int64_t lo, int64_t hi, bool negate,
                            const std::vector<int64_t>& subject_ids, const std::vector<int64_t>& argument_ids,
                            bool independent_argument, bool reference) {
    // Work on geometry directly: API relation methods merge a raw receiver.
    // Each receiver row is independent, so overlapping raw rows retain identity.
    if (mode == "inside" && !reference) {
        std::vector<int64_t> by_area;
        if (inside_by_area(primary, secondary, !negate, by_area)) {
            inside_area_answers.fetch_add(1, std::memory_order_relaxed);
            return by_area;
        }
    }
    if (!reference && !independent_argument && subject_ids.empty() &&
        (mode == "covering" || mode == "outside" || mode == "overlapping")) {
        std::vector<int64_t> whole;
        if (relation_whole_layer(primary, secondary, mode, lo, hi, negate, whole)) {
            relation_whole_answers.fetch_add(1, std::memory_order_relaxed);
            return whole;
        }
    }
    const auto& argument = secondary.get_data();
    primary.get_data();
    const Rows source(primary), target(secondary);
    if (!subject_ids.empty() && (subject_ids.size() != source.rings.sizes.size() ||
                                argument_ids.size() != target.rings.sizes.size()))
        throw std::invalid_argument("covering: identity length mismatch");
    // Containment uses checked int128 products; the other relations use
    // the native widened contact predicates. The old tensor window is
    // not a limit on either kernel, including for a promoted GDS run.
    const bool bulk_contacts = mode == "interacting" && !independent_argument && !reference;
    filtering::PolygonRelationCandidates query;
    if (!bulk_contacts) query = filtering::polygon_relation_candidates(primary.get_data(), argument);
    // The reference evaluates the preserved whole-argument predicates. It is
    // test-only; polygon extraction still reads the once-grouped columns.
    std::vector<int32_t> all(query.secondary_groups.size());
    std::iota(all.begin(), all.end(), 0);
    std::vector<geometry::LayerPolygons> partners;
    std::vector<std::vector<std::pair<int64_t, int64_t>>> partner_keys;
    if (independent_argument && (mode == "interacting" || mode == "covering")) {
        for (size_t j = 0; j < target.rings.sizes.size(); ++j) {
            std::vector<std::pair<int64_t, int64_t>> key;
            for (size_t k = target.off[j]; k < target.off[j + 1]; ++k)
                key.emplace_back(target.rings.x[k], target.rings.y[k]);
            partner_keys.push_back(std::move(key));
            partners.push_back(filtering::polygon_relation_subset(argument, query.secondary_groups,
                                {static_cast<int32_t>(j)}));
        }
    }
    std::vector<std::vector<int32_t>> contacts;
    if (bulk_contacts) {
        // The ordinary interaction form has no per-source exclusion. Build
        // its relation once, rather than rebuilding the argument's spatial
        // index for every subject polygon (the pin-table regression).
        contacts = filtering::interacting_polygon_groups(primary.get_data(), argument);
    }
    auto selected = keep_rows(source.rings.sizes.size(), [&](size_t r) {
        if (bulk_contacts) {
            const int64_t count = static_cast<int64_t>(contacts.at(r).size());
            return (count >= lo && count <= hi) != negate;
        }
        const auto& candidates = reference ? all : query.rows.at(r);
        if (mode == "inside") {
            // the exact containment predicate reads the ring stream, not a copy of the row
            bool inside = false;
            for (int32_t j : candidates) {
                if (contained(source, r, target, j)) { inside = true; break; }
            }
            return inside != negate;
        }
        auto a = filtering::polygon_relation_subset(primary.get_data(), query.primary_groups,
                                                     {static_cast<int32_t>(r)});
        geometry::LayerPolygons found;
        using namespace filtering;
        if (independent_argument && (mode == "interacting" || mode == "covering")) {
            int64_t count = 0;
            bool veto = false;
            std::set<std::vector<std::pair<int64_t, int64_t>>> seen;
            for (int32_t j : candidates) {
                if (!subject_ids.empty() && subject_ids.at(r) == argument_ids.at(j)) continue;
                if (!seen.insert(partner_keys[j]).second) continue;
                const auto& b = partners[j];
                if (mode == "interacting") {
                    count += !select_interacting_by_polygon_relation(a, b, 1, INT64_MAX).paths.empty();
                } else if (!select_covering_by_polygon_relation(a, b, 1, INT64_MAX).paths.empty()) {
                    ++count;
                } else if (!select_overlapping_by_polygon_relation(a, b, 1, INT64_MAX).paths.empty()) {
                    veto = true;
                }
            }
            return ((!veto && count >= lo && count <= hi) != negate);
        }
        {
            std::vector<int32_t> eligible;
            for (int32_t j : candidates)
                if (mode != "covering" || subject_ids.empty() || subject_ids[r] != argument_ids[j])
                    eligible.push_back(j);
            // The original predicates see the same local geometry: no removed
            // polygon's closed box meets this row. Keep overlapping raw partners
            // together, since the boolean sweep's ownership affects counts.
            const auto subset = filtering::polygon_relation_subset(argument, query.secondary_groups, eligible);
            if (mode == "outside") found = select_outside_by_polygon_relation(a, subset);
            else if (mode == "interacting") found = select_interacting_by_polygon_relation(a, subset, lo, hi);
            else if (mode == "overlapping") found = select_overlapping_by_polygon_relation(a, subset, lo, hi);
            else if (mode == "covering") found = select_covering_by_polygon_relation(a, subset, lo, hi);
            else throw std::invalid_argument("unknown polygon relation");
        }
        return (!found.paths.empty()) != negate;
    });
    std::set<std::vector<std::pair<int64_t, int64_t>>> seen;
    std::vector<int64_t> out;
    for (auto r : selected) {
        std::vector<std::pair<int64_t, int64_t>> key;
        for (size_t k = source.off[r]; k < source.off[r + 1]; ++k)
            key.emplace_back(source.rings.x[k], source.rings.y[k]);
        if (seen.insert(std::move(key)).second) out.push_back(r);
    }
    return out;
}
std::vector<int64_t> relation(api::PolygonSet& primary, api::PolygonSet& secondary,
                            const std::string& mode, int64_t lo, int64_t hi, bool negate,
                            const std::vector<int64_t>& subject_ids, const std::vector<int64_t>& argument_ids,
                            bool independent_argument) {
    return relation_impl(primary, secondary, mode, lo, hi, negate, subject_ids, argument_ids,
                         independent_argument, false);
}
std::vector<int64_t> relation_reference(api::PolygonSet& primary, api::PolygonSet& secondary,
                            const std::string& mode, int64_t lo, int64_t hi, bool negate,
                            const std::vector<int64_t>& subject_ids, const std::vector<int64_t>& argument_ids,
                            bool independent_argument) {
    return relation_impl(primary, secondary, mode, lo, hi, negate, subject_ids, argument_ids,
                         independent_argument, true);
}

namespace {
bool corner_below(I cross, I dot, const CornerBound& bound) {
    if ((cross > 0) != bound.upper) return bound.upper;
    if (bound.constant >= 0) return bound.constant != 0;
    // Compare cross*p and dot*q without multiplying beyond int128.
    const int left = (!cross || !bound.p) ? 0 : ((cross < 0) == (bound.p < 0) ? 1 : -1);
    const int right = (!dot || !bound.q) ? 0 : ((dot < 0) == (bound.q < 0) ? 1 : -1);
    if (left != right) return left > right;
    if (!left) return false;
    const int comparison = positive_compare(abs128(cross), abs128(dot), abs128(bound.q), abs128(bound.p));
    return left * comparison > 0;
}
}
namespace {
// The outlines of an explicitly RAW layer: each stored row on its own, never
// merged with another. A row that retraces a vertex (a hole drawn with a cut
// line) is split into its hull and holes by a union of that row alone, so the
// cut's two sides are not read as corners; every other row is read in place.
// Returns one pointer a ring, into the layer's own paths or into `pieces`
// (which holds only the split rows' rings and is not resized afterwards).
// Memory: 8 B a ring, plus the split rows' rings.
std::vector<const Clipper2Lib::Path64*> raw_outlines(api::PolygonSet& rows, std::vector<Clipper2Lib::Paths64>& pieces) {
    const auto& paths = rows.get_data().paths;
    pieces.assign(paths.size(), {});
    std::vector<uint8_t> split(paths.size(), 0);
#pragma omp parallel
    {
        std::vector<std::pair<int64_t, int64_t>> points;  // one sort buffer a thread
#pragma omp for schedule(guided)
        for (size_t r = 0; r < paths.size(); ++r) {
            points.clear();
            for (const auto& p : paths[r]) points.emplace_back(p.x, p.y);
            std::sort(points.begin(), points.end());
            if (std::adjacent_find(points.begin(), points.end()) == points.end()) continue;
            split[r] = 1;
            Clipper2Lib::Clipper64 clipper;
            clipper.PreserveCollinear(true);
            clipper.AddSubject({paths[r]});
            clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero, pieces[r]);
        }
    }
    std::vector<const Clipper2Lib::Path64*> outlines;
    outlines.reserve(paths.size());
    for (size_t r = 0; r < paths.size(); ++r) {
        if (!split[r]) {
            outlines.push_back(&paths[r]);
            continue;
        }
        for (const auto& piece : pieces[r]) outlines.push_back(&piece);
    }
    return outlines;
}
}
std::vector<int64_t> grid_points(api::PolygonSet& rows, int64_t gx, int64_t gy, bool raw) {
    if (gx < 0 || gy < 0) throw std::invalid_argument("ongrid requires a positive grid value");
    if (!raw) {
        // A merged layer: the region's own vertex walk over its merged rings,
        // read in place (merging first only a region not yet merged).
        rows.ensure_merge_normalized();
        return rows.ongrid_points(gx, gy);
    }
    std::vector<Clipper2Lib::Paths64> pieces;
    const auto outlines = raw_outlines(rows, pieces);
    // Count then write contiguous markers. Most drawn polygons have no
    // off-grid vertices; a vector allocation per polygon retained 24 B per
    // row even when the answer was empty.
    const auto hit = [&](const auto& path, size_t k) {
        const auto& p = path[k];
        return !((!gx || p.x % gx == 0) && (!gy || p.y % gy == 0));
    };
    std::vector<size_t> offsets(outlines.size() + 1, 0);
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < outlines.size(); ++r)
        for (size_t k = 0; k < outlines[r]->size(); ++k) offsets[r + 1] += 4 * hit(*outlines[r], k);
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<int64_t> out(offsets.back());
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < outlines.size(); ++r) {
        size_t at = offsets[r];
        const auto& path = *outlines[r];
        for (size_t k = 0; k < path.size(); ++k) if (hit(path, k)) {
            const auto& p = path[k];
            out[at++] = p.x; out[at++] = p.y; out[at++] = p.x; out[at++] = p.y;
        }
    }
    return out;
}
CornerRows merged_corners(api::PolygonSet& rows, double lo, double hi, bool negate) {
    // The polygon angle window's argument reading: both bounds clamped to the
    // circle, an inverted window keeps no corner (its negation every corner).
    if (std::isnan(lo) || std::isnan(hi)) throw std::invalid_argument("with_angle: an angle bound is not a number");
    lo = std::clamp(lo, 0.0, 360.0);
    hi = std::max(lo, std::clamp(hi, 0.0, 360.0));
    operations::CornerOptions options;
    options.min_angle_deg = lo;
    options.max_angle_deg = hi;
    options.absolute = false;
    options.negative = negate;
    options.interior_angle_mode = true;
    options.half_open_max = true;
    // A merged layer: the region's own corner walk over its merged rings, read
    // in place (merging first only a region not yet merged).
    rows.ensure_merge_normalized();
    auto columns = operations::build_corner_edge_columns(rows.get_data(), false, false, 0, std::string(), options);
    CornerRows out;
    out.first = std::move(columns.first);
    out.second = std::move(columns.second);
    return out;
}
CornerRows corners(api::PolygonSet& rows, const CornerBound& lo, const CornerBound& hi, bool negate, bool raw) {
    if (!raw) throw std::invalid_argument("corners: a merged layer's corners are merged_corners'");
    std::vector<Clipper2Lib::Paths64> pieces;
    const auto outlines = raw_outlines(rows, pieces);
    // The empty acute-corner answer needs offsets, not two vectors per row.
    const auto hit = [&](const auto& path, size_t k) {
        const auto n = path.size();
        const auto j = n - 1 - k;  // read product winding without copying or mutating the owner
        const auto& prev = path[(j + 1) % n];
        const auto& here = path[j];
        const auto& next = path[j ? j - 1 : n - 1];
        const I ax = I(here.x) - prev.x, ay = I(here.y) - prev.y;
        const I bx = I(next.x) - here.x, by = I(next.y) - here.y;
        const I cross = ax * by - ay * bx, dot = ax * bx + ay * by;
        return cross && ((corner_below(cross, dot, hi) && !corner_below(cross, dot, lo)) != negate);
    };
    std::vector<size_t> offsets(outlines.size() + 1, 0);
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < outlines.size(); ++r) {
        const auto& path = *outlines[r];
        for (size_t k = 0; k < path.size(); ++k) offsets[r + 1] += 4 * hit(path, k);
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    CornerRows out;
    out.first.resize(offsets.back()); out.second.resize(offsets.back());
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < outlines.size(); ++r) {
        const auto& path = *outlines[r];
        const auto n = path.size();
        size_t at = offsets[r];
        for (size_t k = 0; k < n; ++k) if (hit(path, k)) {
            const auto j = n - 1 - k;
            const auto& prev = path[(j + 1) % n];
            const auto& here = path[j];
            const auto& next = path[j ? j - 1 : n - 1];
            out.first[at] = prev.x; out.second[at++] = here.x;
            out.first[at] = prev.y; out.second[at++] = here.y;
            out.first[at] = here.x; out.second[at++] = next.x;
            out.first[at] = here.y; out.second[at++] = next.y;
        }
    }
    return out;
}
std::pair<std::string, bool> raw_area(const int64_t* x, const int64_t* y, const int64_t* starts,
                                      const int64_t* sizes, size_t n, size_t vertices, int width, bool guard_total) {
    std::vector<I> values(n);
    std::vector<uint8_t> wide(n);
    keep_rows(n, [&](size_t r) {
        const auto a = starts[r], count = sizes[r];
        if (a < 0 || count < 0 || static_cast<U>(a) + count > vertices)
            throw std::invalid_argument("area: invalid ring window");
        if (!count) return false;
        int64_t xmin = x[a], xmax = x[a], ymin = y[a], ymax = y[a];
        for (int64_t k = a; k < a + count; ++k) {
            xmin = std::min(xmin, x[k]); xmax = std::max(xmax, x[k]);
            ymin = std::min(ymin, y[k]); ymax = std::max(ymax, y[k]);
        }
        const I extent = std::max(I(xmax) - xmin, I(ymax) - ymin);
        if (extent > (width == 32 ? INT32_MAX : I(INT64_MAX)))
            throw std::overflow_error("ring extent exceeds coordinate width");
        if (extent && I(count) > ((I{1} << 61) - 1) / extent / extent)
            throw std::overflow_error("ring exceeds the exact-area budget");
        wide[r] = extent >= (I{1} << 29) || abs128(xmin) > (I{1} << 60) || abs128(xmax) > (I{1} << 60) ||
                  abs128(ymin) > (I{1} << 60) || abs128(ymax) > (I{1} << 60);
        I sum = 0;
        for (int64_t k = a; k < a + count; ++k) {
            const int64_t j = k + 1 == a + count ? a : k + 1;
            sum += (I(x[k]) - x[a]) * (I(y[j]) - y[a]) - (I(y[k]) - y[a]) * (I(x[j]) - x[a]);
        }
        values[r] = abs128(sum) / 2;
        return false;
    });
    I sum = 0;
    for (auto value : values) {
        sum += value;
    }
    const bool force_raw = std::any_of(wide.begin(), wide.end(), [](auto v) { return v != 0; });
    if ((guard_total || force_raw) && sum > INT64_MAX) throw std::overflow_error("total area exceeds int64");
    return {decimal(sum), force_raw};
}
std::pair<std::string, std::string> image_totals(api::PolygonSet& set) {
    // Measure integer image vertices, rather than scaling local areas. Even
    // a unit oblique placement changes area when its vertices round to dbu.
    const Rows rows(set);
    std::vector<I> areas(rows.rings.sizes.size());
    keep_rows(areas.size(), [&](size_t r) { areas[r] = rows.area2(r); return false; });
    I area = 0;
    for (const auto value : areas)
        if (__builtin_add_overflow(area, value, &area))
            throw std::overflow_error("image area exceeds int128");
    return {decimal(areas.size()), decimal(area)};
}

std::pair<std::string, std::string> weighted_totals(api::PolygonSet& set,
    const std::vector<int64_t>& owners, const WeightPlan& p) {
    const Rows rows(set);
    if (owners.size() != rows.rings.sizes.size() || p.level.size() != p.mult.size() ||
        p.cell.size() != p.mag.size() || p.sp.size() != p.sr.size() || p.ap.size() != p.ar.size() ||
        p.ap.size() != p.ac.size() || p.ap.size() != p.an.size())
        throw std::invalid_argument("multiplicity totals: mismatched columns");
    std::vector<double> weights(p.level.size(), 0);
    weights.at(p.top) = 1;
    const int64_t depth = p.level.empty() ? -1 : *std::max_element(p.level.begin(), p.level.end());
    // Match the source's level sweep and accumulation order, with the
    // authorised magnification arithmetic confined to the cell weights.
    for (int64_t level = 0; level <= depth; ++level) {
        for (size_t j = 0; j < p.sp.size(); ++j) {
            if (p.level.at(p.sp[j]) != level) continue;
            const auto ref = p.sr[j];
            const double scale = p.mag.at(ref) * p.mag.at(ref);
            weights.at(p.cell.at(ref)) += weights.at(p.sp[j]) * scale;
        }
        for (size_t j = 0; j < p.ap.size(); ++j) {
            if (p.level.at(p.ap[j]) != level) continue;
            const auto ref = p.ar[j];
            const double scale = p.mag.at(ref) * p.mag.at(ref);
            weights.at(p.cell.at(ref)) += weights.at(p.ap[j]) * scale * (I(p.ac[j]) * p.an[j]);
        }
    }
    bool whole = true;
    for (auto w : weights) whole = whole && std::isfinite(w) && w == std::nearbyint(w);
    std::vector<I> areas(owners.size());
    keep_rows(owners.size(), [&](size_t r) { areas[r] = rows.area2(r); return false; });
    I count = 0, area = 0;
    double fractional = 0;
    for (size_t r = 0; r < owners.size(); ++r) {
        const auto cell = p.cell.at(owners[r]);
        count += p.mult.at(cell);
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
std::vector<int64_t> checked_rows(int64_t size, const std::vector<int64_t>& rows) {
    if (std::adjacent_find(rows.begin(), rows.end(), std::greater_equal<int64_t>()) != rows.end())
        throw std::invalid_argument("select: a reference array must be sorted ascending with no repeats -- it is a SET of the referenced layer's rows");
    if (!rows.empty() && (rows.front() < 0 || rows.back() >= size))
        throw std::invalid_argument("select: reference names rows " + std::to_string(rows.front()) + ".." +
                                    std::to_string(rows.back()) + " of a layer with " + std::to_string(size) + " rows");
    return rows;
}
std::vector<int64_t> agreed_rows(int64_t size, const std::vector<int64_t>& source, const std::vector<int64_t>& kept) {
    checked_rows(source.size(), kept);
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
std::vector<int64_t> occurrence_ids(const std::vector<int64_t>& rows, int64_t stride) {
    if (stride < 0) throw std::invalid_argument("negative identity stride");
    std::unordered_map<int64_t, int64_t> next;
    std::vector<int64_t> out;
    out.reserve(rows.size());
    for (const auto row : rows) {
        if (row < 0 || row >= stride) throw std::invalid_argument("placed identity row out of range");
        const I value = I(next[row]++) * stride + row;
        if (value > INT64_MAX) throw std::overflow_error("placed identity exceeds int64");
        out.push_back(static_cast<int64_t>(value));
    }
    return out;
}
std::vector<int64_t> indexed_owners(const std::vector<int64_t>& offsets, const std::vector<int64_t>& owners,
                                   const std::vector<int64_t>& rows, bool all_rows) {
    if (offsets.size() != owners.size() + 1 || offsets.front() != 0 ||
        !std::is_sorted(offsets.begin(), offsets.end()))
        throw std::invalid_argument("implicit edge owner windows are invalid");
    std::vector<int64_t> out(all_rows ? static_cast<size_t>(offsets.back()) : rows.size());
    keep_rows(out.size(), [&](size_t r) {
        const auto row = all_rows ? static_cast<int64_t>(r) : rows[r];
        if (row < 0 || row >= offsets.back()) throw std::out_of_range("implicit edge row outside owner");
        const auto at = std::upper_bound(offsets.begin() + 1, offsets.end(), row) - offsets.begin() - 1;
        out[r] = owners[at];
        return false;
    });
    return out;
}
bridge::RingStream label_boxes(const int64_t* x, const int64_t* y, size_t count, int64_t grow) {
    constexpr int64_t bound = int64_t{1} << 29;
    if (grow < 0 || grow > bound)
        throw std::overflow_error("texts: box enlargement outside coordinate window");
    bridge::RingStream out;
    out.x.resize(count * 4);
    out.y.resize(count * 4);
    out.sizes.assign(count, 4);
    keep_rows(count, [&](size_t k) {
        if (x[k] < -bound + grow || x[k] > bound - grow ||
            y[k] < -bound + grow || y[k] > bound - grow)
            throw std::overflow_error("texts: point or box outside coordinate window");
        const auto ax = x[k] - grow, bx = x[k] + grow;
        const auto ay = y[k] - grow, by = y[k] + grow;
        // Keep the preserved builder's clockwise ring and starting vertex.
        out.x[4*k] = ax; out.x[4*k+1] = bx; out.x[4*k+2] = bx; out.x[4*k+3] = ax;
        out.y[4*k] = by; out.y[4*k+1] = by; out.y[4*k+2] = ay; out.y[4*k+3] = ay;
        return false;
    });
    return out;
}
std::vector<int64_t> complement(int64_t size, const std::vector<int64_t>& rows) {
    checked_rows(size, rows);
    std::vector<int64_t> out;
    size_t k = 0;
    for (int64_t r = 0; r < size; ++r) {
        if (k < rows.size() && rows[k] == r) ++k;
        else out.push_back(r);
    }
    return out;
}
std::vector<int64_t> combine(const std::vector<int64_t>& mine,
                            const std::vector<std::vector<int64_t>>& conditions, int mode) {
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
namespace {
size_t pair_size(const std::vector<std::vector<int64_t>>& c) {
    if (c.size() != 8) throw std::invalid_argument("eight edge-pair columns required");
    const auto n = c[0].size();
    for (const auto& col : c) {
        if (col.size() != n) throw std::invalid_argument("edge-pair columns differ in length");
        for (auto v : col) if (abs128(v) > (I{1} << 29))
            throw std::overflow_error("edge-pair coordinate outside proven window");
    }
    return n;
}
std::pair<int64_t, int64_t> pair_direction(const std::vector<std::vector<int64_t>>& c, size_t r) {
    const int64_t ax = c[2][r] - c[0][r], ay = c[3][r] - c[1][r];
    const int64_t bx = c[6][r] - c[4][r], by = c[7][r] - c[5][r];
    const int64_t dot = static_cast<int64_t>(abs128(I(ax) * bx + I(ay) * by));
    const int64_t cross = static_cast<int64_t>(abs128(I(ax) * by - I(ay) * bx));
    const auto divisor = std::max<int64_t>(std::gcd(dot, cross), 1);
    return {dot / divisor, cross / divisor};
}
}
std::vector<int64_t> pair_length(const std::vector<std::vector<int64_t>>& c,
                                 const Window& window, bool both) {
    const auto n = pair_size(c);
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
int64_t pair_angle_limit(const std::vector<std::vector<int64_t>>& c) {
    const auto n = pair_size(c);
    int64_t widest = 1;
    #pragma omp parallel for reduction(max:widest) schedule(static)
    for (size_t r = 0; r < n; ++r) {
        const auto [x, y] = pair_direction(c, r);
        widest = std::max({widest, x, y});
    }
    return (int64_t{1} << 62) / widest;
}
std::vector<int64_t> pair_angle(const std::vector<std::vector<int64_t>>& c,
                               int64_t lx, int64_t ly, int64_t hx, int64_t hy,
                               bool exact, bool negate, bool lower_all, bool upper_all,
                               bool lower_none, bool upper_none) {
    const auto n = pair_size(c);
    return keep_rows(n, [&](size_t r) {
        const auto [x, y] = pair_direction(c, r);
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
namespace {
std::pair<int64_t, int64_t> edge_direction(const std::vector<int32_t>& c, size_t r) {
    int64_t x = int64_t(c[4 * r + 2]) - c[4 * r], y = int64_t(c[4 * r + 3]) - c[4 * r + 1];
    if (x < 0 || (x == 0 && y < 0)) { x = -x; y = -y; }
    const auto gcd = std::max<int64_t>(std::gcd(x, y), 1);
    return {x / gcd, y / gcd};
}
}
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
