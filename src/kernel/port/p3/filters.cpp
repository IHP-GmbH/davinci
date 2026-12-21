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

hierarchy::TypedSpan take_flags(std::vector<uint8_t>& flags) {
    return filled_column<bool>(flags.size(), [&](bool* dest) {
        std::copy(flags.begin(), flags.end(), dest);
    });
}

hierarchy::TypedSpan projection_buffer(size_t count, bool wide) {
    // The allocating core command fills this buffer before publishing its handle.
    const auto deferred = [](auto*) {};
    return wide ? filled_column<int64_t>(count, deferred) : filled_column<int32_t>(count, deferred);
}

void InputColumn::sequence(size_t count) {
    wide_.resize(count);
    std::iota(wide_.begin(), wide_.end(), int64_t{0});
    rows = RowView(wide_);
}

bool InputColumn::bind_numeric(const hierarchy::CheckedView& view, bool coerce, bool snapshot) {
    using Kind = hierarchy::ColumnKind;
    stream::StreamColumn col;
    col.data = static_cast<const unsigned char*>(view.data);
    col.count = static_cast<int64_t>(view.length);
    col.stride = view.stride * static_cast<ptrdiff_t>(view.width);
    col.width = view.width;
    col.is_unsigned = view.kind == Kind::UInt32 || view.kind == Kind::UInt16 || view.kind == Kind::UInt8 ||
                      view.kind == Kind::UInt64 || view.kind == Kind::Bool;
    if (view.kind == Kind::Float64) {
        // Non-finite or unrepresentable inputs use the external conversion's
        // precise diagnostics, including the caller's NumPy invalid-cast mode.
        wide_.resize(view.length);
        const auto* values = static_cast<const double*>(view.data);
        bool invalid = false;
        const auto indices = std::views::iota(size_t{0}, view.length);
        std::ranges::transform(indices, wide_.begin(), [&](size_t i) -> int64_t {
            const double value = values[static_cast<ptrdiff_t>(i) * view.stride];
            if (value >= -0x1p63 && value < 0x1p63) return static_cast<int64_t>(value);
            invalid = true;
            return 0;
        });
        if (invalid) {
            std::vector<int64_t>().swap(wide_);
            return false;
        }
        rows = RowView(wide_);
    } else {
        if (view.kind == Kind::UInt64 && !coerce) {
            const auto* values = static_cast<const uint64_t*>(view.data);
            const auto indices = std::views::iota(size_t{0}, view.length);
            if (std::ranges::any_of(indices, [&](size_t i) {
                    return values[static_cast<ptrdiff_t>(i) * view.stride] > INT64_MAX;
                })) return false;
        }
        bind(col, snapshot);
    }
    return true;
}

void InputColumn::bind(stream::StreamColumn source, bool snapshot) {
    const auto n = static_cast<size_t>(source.count);
    const bool contiguous = !source.swapped &&
        (n < 2 || source.stride == static_cast<std::ptrdiff_t>(source.width));
    if (!source.is_unsigned && source.width == 4) {
        if (!snapshot && contiguous) {
            rows = RowView(reinterpret_cast<const int32_t*>(source.data), n);
        } else {
            narrow_.resize(n);
            source.copy_to(4, narrow_.data());
            rows = RowView(narrow_.data(), n);
        }
    } else if (source.width == 1 && source.is_unsigned && contiguous) {
        if (snapshot && n) {
            bytes_.assign(source.data, source.data + n);
            rows = RowView(bytes_.data(), n);
        } else {
            rows = RowView(source.data, n);
        }
    } else if (!snapshot && contiguous && source.width == 8) {
        rows = RowView(reinterpret_cast<const int64_t*>(source.data), n);
    } else {
        stream::fill64(wide_, source);
        rows = RowView(wide_);
    }
}

const int64_t* InputColumn::words() {
    static constexpr int64_t empty = 0;
    if (rows.empty()) return &empty;
    if (!rows.narrow() && reinterpret_cast<uintptr_t>(rows.data()) % alignof(int64_t) == 0)
        return rows.data();
    wide_ = rows.widened();
    rows = RowView(wide_);
    std::vector<int32_t>().swap(narrow_);
    std::vector<uint8_t>().swap(bytes_);
    return wide_.data();
}

hierarchy::TypedSpan variant_constant(size_t count, int64_t value) {
    std::vector<uint32_t> variants(count, static_cast<uint32_t>(value));
    return take_column(variants);
}

void validate_select_index(RowView rows, int64_t size) {
    int64_t last = -1;
    std::for_each(rows.begin(), rows.end(), [&](int64_t row) {
        if (row < 0 || row >= size) throw std::invalid_argument("rows must lie inside the layer");
        if (row <= last) throw std::invalid_argument("rows must be strictly ascending and unique");
        last = row;
    });
}

void marker_pairs(RowView first, RowView second, bool wide, bridge::PairColumns& out,
                  std::vector<uint8_t>& symmetric) {
    if (first.size() != second.size() || first.size() % 4)
        throw std::invalid_argument("corner edge columns differ in length");
    const auto n = first.size() / 4;
    out.allocate(n, wide);
    int overflow = 0;
    const auto write = [&]<class T>(T* dest) {
        #pragma omp parallel for if(n >= 65536) reduction(|:overflow) schedule(static)
        for (size_t r = 0; r < n; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                const int64_t a = first[4*r + c], b = second[4*r + c];
                if constexpr (sizeof(T) == 4)
                    overflow |= a < INT32_MIN || a > INT32_MAX || b < INT32_MIN || b > INT32_MAX;
                dest[c*n + r] = static_cast<T>(a);
                dest[(4+c)*n + r] = static_cast<T>(b);
            }
        }
    };
    if (wide) write(static_cast<int64_t*>(out.data()));
    else write(static_cast<int32_t*>(out.data()));
    if (overflow)
        throw std::overflow_error("the route's answer has a coordinate that does not fit the run's int32 width");
    symmetric.assign(n, 0);
}

namespace filters_detail {

namespace {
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
void check_audited_rows(const hier::MergeAudit& audit, RowView rows) {
    if (audit.refused()) throw std::invalid_argument("stored filter: audit refused");
    const auto count = audit.row_kinds().size();
    for (auto r : rows)
        if (r < 0 || static_cast<size_t>(r) >= count)
            throw std::invalid_argument("stored filter: row outside audit");
}

}  // namespace

}  // namespace filters_detail

std::vector<int64_t> audited_filter(const hier::MergeAudit& audit, RowView owners,
    RowView rows, const std::string& measure, const Window& window) {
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

std::vector<int64_t> audited_ratio(const hier::MergeAudit& audit, RowView rows,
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

bool audited_lengths_any(const hier::MergeAudit& audit, RowView rows, const Window& window) {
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

std::vector<uint8_t> window_mask(RowView values, const Window& window) {
    const Predicate passes(window);
    std::vector<uint8_t> out(values.size());
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < values.size(); ++k) out[k] = passes(values[k]);
    return out;
}

std::vector<uint8_t> square_rings(RowView x, RowView y,
    RowView sizes) {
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

bool grids_aligned(const std::vector<RowView>& columns, int64_t gx, int64_t gy) {
    if (gx <= 0 || gy <= 0) throw std::invalid_argument("stored grid: grids must be positive");
    int misaligned = 0;
    for (const auto& values : columns) {
        #pragma omp parallel for schedule(static) reduction(|:misaligned)
        for (size_t k = 0; k < values.size(); ++k) misaligned |= values[k] % gx != 0 || values[k] % gy != 0;
    }
    return !misaligned;
}

namespace filters_detail {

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

}  // namespace filters_detail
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
std::string cell_frame_total(api::PolygonSet& set, RowView owners,
                             RowView variant_cell,
                             RowView cell_multiplicity, const std::string& measure) {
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

}  // namespace davinci::port::p3
