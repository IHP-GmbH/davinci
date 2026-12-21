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

#include "hierarchy/frame_commands.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace davinci::hierarchy {
namespace {
using Integer = __int128;

// Checked scalar arithmetic: overflow refuses before a comparison could give
// the wrong answer. O(1), no allocation; inputs are signed 128-bit integers.
Integer multiply(Integer a, Integer b) {
    Integer out;
    if (__builtin_mul_overflow(a, b, &out)) throw std::overflow_error("frame measure product exceeds int128");
    return out;
}

// Accumulate an exact area or perimeter bracket, refusing int128 overflow.
// O(1), no allocation; both inputs are already exact integers.
Integer add(Integer a, Integer b) {
    Integer out;
    if (__builtin_add_overflow(a, b, &out)) throw std::overflow_error("frame measure sum exceeds int128");
    return out;
}

// Parse an integer bound without float conversion. O(digits), no allocation;
// invalid digits and values outside the supported exact width are refused.
Integer parse_integer(const std::string& text) {
    Integer out = 0;
    size_t k = !text.empty() && text[0] == '-' ? 1 : 0;
    const bool negative = k != 0;
    for (; k < text.size(); ++k) {
        if (text[k] < '0' || text[k] > '9') throw std::invalid_argument("invalid frame bound");
        out = add(multiply(out, 10), text[k] - '0');
    }
    return negative ? -out : out;
}

// Floor square root for nonnegative int128. A monotone binary search with
// divisions avoids overflowing a trial square. O(64), no allocation.
Integer integer_sqrt(Integer square) {
    unsigned __int128 lo = 0, hi = static_cast<unsigned __int128>(1) << 64;
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        if (mid <= static_cast<unsigned __int128>(square) / mid) lo = mid;
        else hi = mid;
    }
    return static_cast<Integer>(lo);
}

// Parse a supplied integer fraction once, not per row. Empty numerator is an
// open bound; denominator must be positive. O(digits), O(digits) memory.
struct Bound {
    bool present;
    Integer numerator, denominator;
    Bound(const std::string& p, const std::string& q) : present(!p.empty()) {
        if (!present) return;
        numerator = parse_integer(p);
        denominator = parse_integer(q);
        if (denominator <= 0) throw std::invalid_argument("frame window: nonpositive denominator");
    }
};

// Test exact num/den against a parsed window (zero denominator defines zero).
// Inputs nonnegative; O(integer digits), constant geometry memory.
bool verdict(Integer num, Integer den, const Bound& lo, const Bound& hi,
             const FrameWindow& window) {
    if (den == 0) { num = 0; den = 1; }
    bool keep = !lo.present || multiply(num, lo.denominator) >= multiply(lo.numerator, den);
    if (hi.present) {
        const Integer left = multiply(num, hi.denominator), right = multiply(hi.numerator, den);
        keep = keep && (window.inclusive ? left <= right : left < right);
    }
    return keep != window.negate;
}

// Account before allocation, including vector growth, binding copies and window
// indexes. Arithmetic is int128 so a count cannot wrap past the budget. O(1).
void require_memory(Integer needed, uint64_t budget) {
    if (needed > budget) throw std::bad_alloc();
}

// Reserve up to four simultaneous expansion indexes plus stored-row flags,
// subset metadata and reference capacity before constructing any index. The
// walk uses 64 B/cell, 104 B/placement row and at most 128 B/stored ring here,
// conservatively including capacity slack. O(cells), no occurrence allocation.
Integer frame_base(const PlacementTree& tree, uint64_t rings) {
    Integer placements = 0;
    for (uint32_t cell = 0; cell < tree.cell_count(); ++cell) {
        const auto first = tree.outgoing_begin(cell), last = tree.outgoing_end(cell);
        if (first != last) placements += last - first;
    }
    const Integer depth = Integer(tree.max_level()) + 1;
    return Integer(tree.cell_count()) * 256 + placements * 416 + Integer(rings) * 640 +
        depth * depth * 32 + 1024;
}

// Boundary length of a keyhole ring: collinear opposite traversals cancel.
// Group primitive integer supporting lines, sweep their directed intervals,
// then bracket each surviving segment's length with 16 fractional bits.
// Round only the total. O(vertices log vertices), ~128 B per edge plus allocation overhead, transient;
// refuses an undecided bracket, as the flat row-filter arithmetic does.
using PerimeterEvent = std::tuple<int64_t, int64_t, Integer, int64_t, int>;

// Sweep reusable events by supporting line and scalar position. Inputs are
// transformed ring columns; returns the flat integer boundary length.
template <typename T>
Integer perimeter(const std::vector<T>& x, const std::vector<T>& y,
                  std::vector<PerimeterEvent>& events) {
    events.clear();
    for (size_t k = 0; k < x.size(); ++k) {
        const size_t j = (k + 1) % x.size();
        int64_t dx = int64_t(x[j]) - x[k], dy = int64_t(y[j]) - y[k];
        if (dx == 0 && dy == 0) continue;
        const int64_t divisor = std::gcd(std::abs(dx), std::abs(dy));
        dx /= divisor; dy /= divisor;
        if (dx < 0 || (dx == 0 && dy < 0)) { dx = -dx; dy = -dy; }
        const Integer intercept = Integer(dx) * y[k] - Integer(dy) * x[k];
        const int64_t a = dx != 0 ? x[k] : y[k], b = dx != 0 ? x[j] : y[j];
        const int direction = a < b ? 1 : -1;
        events.emplace_back(dx, dy, intercept, std::min(a, b), direction);
        events.emplace_back(dx, dy, intercept, std::max(a, b), -direction);
    }
    std::sort(events.begin(), events.end());
    Integer lower = 0, upper = 0;
    int winding = 0;
    PerimeterEvent previous{};
    for (const auto& event : events) {
        const auto [dx, dy, intercept, position, delta] = event;
        const auto [px, py, pi, start, ignored] = previous;
        (void)ignored;
        if (dx != px || dy != py || intercept != pi) winding = 0;
        if (winding != 0 && position != start) {
            const Integer steps = Integer(position - start) / (dx != 0 ? dx : dy);
            const Integer square = steps * steps * (Integer(dx) * dx + Integer(dy) * dy);
            const Integer q = integer_sqrt(square);
            const Integer rem = square - q * q;
            Integer low = q << 16, high = low;
            if (rem != 0) {
                if (square < (Integer(1) << 94)) {
                    low = integer_sqrt(square << 32); high = low + 1;
                } else {
                    low += (rem << 16) / (2 * q + 1);
                    high += ((rem << 16) + 2 * q - 1) / (2 * q);
                }
            }
            lower = add(lower, low); upper = add(upper, high);
        }
        winding += delta;
        previous = event;
    }
    const Integer low = (lower + 32768) >> 16, high = (upper + 32768) >> 16;
    if (low != high) throw std::overflow_error("with_perimeter: the integer bracket does not decide the rounding of this outline -- too many sloped edges for a 16-bit scale");
    return low;
}

// One kernel for all scalar/ratio measures after a class transform. No
// translation: the walk adds an integer offset after its single rounding.
// O(row vertices), largest-row scratch only; checked int128 area and
// cross-products avoid overflow at the int64 geometry range.
template <typename T>
bool measure_row(const PlacementTree& tree, const T* sx, const T* sy, int64_t n,
                 const LinearPart& part, FrameMeasure measure, const FrameWindow& window,
                 const Bound& lo, const Bound& hi, std::vector<T>& x, std::vector<T>& y,
                 std::vector<PerimeterEvent>& events) {
    x.resize(n); y.resize(n);
    for (int64_t k = 0; k < n; ++k) tree.frame_point(part, sx[k], sy[k], x[k], y[k]);
    Integer width = 0, height = 0, area2 = 0;
    if (n) {
        const bool bbox = measure != FrameMeasure::Area && measure != FrameMeasure::Perimeter;
        if (bbox) {
            const auto [xmin, xmax] = std::minmax_element(x.begin(), x.end());
            const auto [ymin, ymax] = std::minmax_element(y.begin(), y.end());
            width = Integer(*xmax) - *xmin; height = Integer(*ymax) - *ymin;
        }
        if (measure == FrameMeasure::Area || measure == FrameMeasure::AreaRatio) {
        for (int64_t k = 1; k + 1 < n; ++k) {
            const Integer cross = (Integer(x[k]) - x[0]) * (Integer(y[k + 1]) - y[0]) -
                                  (Integer(y[k]) - y[0]) * (Integer(x[k + 1]) - x[0]);
            area2 = add(area2, cross);
        }
        if (area2 < 0) area2 = -area2;
        }
    }
    Integer num = 0, den = 1;
    switch (measure) {
        case FrameMeasure::Area: num = area2 >> 1; break;
        case FrameMeasure::Perimeter: num = perimeter(x, y, events); break;
        case FrameMeasure::Width: num = width; break;
        case FrameMeasure::Height: num = height; break;
        case FrameMeasure::Minimum: num = std::min(width, height); break;
        case FrameMeasure::Maximum: num = std::max(width, height); break;
        case FrameMeasure::AreaRatio: num = 2 * width * height; den = area2; break;
        case FrameMeasure::Aspect: num = std::max(width, height); den = std::min(width, height); break;
        case FrameMeasure::RelativeHeight: num = height; den = width; break;
        default: throw std::invalid_argument("unknown frame measure");
    }
    return verdict(num, den, lo, hi, window);
}

// A subset views original vertex buffers and holds only ring metadata and its
// source mapping, 28 B per selected ring. Input windows were validated first.
template <typename T>
struct Subset {
    LayerRings<T> rows;
    std::vector<int64_t> starts, sizes, source;
    std::vector<uint32_t> owners;
    Subset(const LayerRings<T>& input, const std::vector<uint8_t>& flags, bool wanted) {
        for (size_t r = 0; r < input.ring_count; ++r) {
            if (bool(flags[r]) != wanted) continue;
            starts.push_back(input.start[r]); sizes.push_back(input.size[r]);
            owners.push_back(input.owner_variant[r]); source.push_back(r);
        }
        rows = input;
        rows.start = starts.data(); rows.size = sizes.data(); rows.owner_variant = owners.data();
        rows.ring_count = sizes.size(); rows.hole = nullptr;
    }
};

// Conservative live projection allowance: two coordinates and two int64 row
// columns, doubled for capacity/copies, plus 608 B/image for window indexes
// (64 bin entries, box copies, bin starts/cursors and vector capacity).
// O(1), no allocation; the caller adds concurrently live projections.
template <typename T>
Integer projection_bytes(uint64_t vertices, uint64_t rings) {
    return Integer(vertices) * 4 * sizeof(T) + Integer(rings) * 640;
}

// Live native output capacity, with binding copies reserved. O(1), no allocation.
template <typename T>
Integer live_bytes(const FrameRows<T>& rows) {
    return Integer(rows.x.capacity() + rows.y.capacity()) * sizeof(T) * 2 +
        Integer(rows.sizes.capacity() + rows.positions.capacity()) * 16 +
        Integer(rows.owners.capacity()) * 8 + Integer(rows.sizes.size()) * 640;
}

// Project only these rows, optionally restricted to windows, using the native
// pruned walk. O(projected vertices + visited placements); no image table.
// Extent/count validation runs before allocating output buffers.
template <typename T>
FrameRows<T> project(const PlacementTree& tree, const LayerRings<T>& rows,
                     uint64_t budget, Integer live = 0, const WindowSet* windows = nullptr) {
    uint64_t largest = 0;
    for (size_t r = 0; r < rows.ring_count; ++r) largest = std::max(largest, uint64_t(rows.size[r]));
    require_memory(live + Integer(largest) * 4 * sizeof(T), budget);
    if (!windows) {
        const LayerExpansion<T> count(tree, rows, nullptr, 1, false);
        require_memory(live + projection_bytes<T>(count.vertex_total(), count.ring_total()), budget);
    }
    LayerExpansion<T> expansion(tree, rows, windows, 1, true, uint64_t(Integer(budget) - live));
    require_memory(live + expansion.work_bytes() +
        projection_bytes<T>(expansion.vertex_total(), expansion.ring_total()), budget);
    FrameRows<T> out;
    out.x.resize(expansion.vertex_total()); out.y.resize(expansion.vertex_total());
    out.sizes.resize(expansion.ring_total()); out.positions.resize(expansion.ring_total());
    expansion.fill(out.x.data(), out.y.data(), out.sizes.data(), out.positions.data(), 1);
    return out;
}

// Append one existing row, preserving its variant and winding. O(vertices),
// answer memory only; input start/size were checked by LayerExpansion.
template <typename T>
void append_row(FrameRows<T>& out, const T* x, const T* y, int64_t n, uint32_t owner) {
    out.x.insert(out.x.end(), x, x + n); out.y.insert(out.y.end(), y, y + n);
    out.sizes.push_back(n); out.owners.push_back(owner);
}

// Closed boxes of projected rows enlarged by reach, with saturated limits
// below the walk's unbounded sentinel. O(vertices), 32 B per projected row.
template <typename T>
std::vector<CoordBox> row_windows(const FrameRows<T>& rows, int64_t reach) {
    std::vector<CoordBox> boxes;
    size_t offset = 0;
    constexpr int64_t limit = int64_t(1) << 61;
    for (int64_t n : rows.sizes) {
        CoordBox box;
        for (int64_t k = 0; k < n; ++k) {
            const int64_t x = rows.x[offset + k], y = rows.y[offset + k];
            if (box.empty()) box = {x, y, x, y};
            else { box.x0 = std::min(box.x0, x); box.x1 = std::max(box.x1, x);
                   box.y0 = std::min(box.y0, y); box.y1 = std::max(box.y1, y); }
        }
        offset += n;
        if (box.empty()) continue;
        box.x0 = std::max(-limit, box.x0 - reach); box.y0 = std::max(-limit, box.y0 - reach);
        box.x1 = std::min(limit, box.x1 + reach); box.y1 = std::min(limit, box.y1 + reach);
        boxes.push_back(box);
    }
    return boxes;
}
}  // namespace

// Class verdicts collapse to a reference unless at least one row disagrees.
// Only disagreeing rows walk their occurrences; stable passing rows are copied
// into the generated owner so the result still has one honest attribution.
template <typename T>
FrameRows<T> filter_frame_rows(const PlacementTree& tree, const LayerRings<T>& rows,
                               FrameMeasure measure, const FrameWindow& window, uint32_t top_variant, uint64_t budget) {
    Integer base = frame_base(tree, rows.ring_count);
    require_memory(base, budget);
    const LayerExpansion<T> checked(tree, rows, nullptr, 1, false);
    if (top_variant >= tree.variant_count() || tree.cell_of_variant(top_variant) != tree.top_cell())
        throw std::invalid_argument("frame filter: top variant belongs to another cell");
    const Bound lo(window.lo_num, window.lo_den), hi(window.hi_num, window.hi_den);
    uint64_t largest = 0;
    for (size_t r = 0; r < rows.ring_count; ++r) largest = std::max(largest, uint64_t(rows.size[r]));
    const Integer scratch_bytes = Integer(largest) * (2 * sizeof(T) +
        (measure == FrameMeasure::Perimeter ? 2 * sizeof(PerimeterEvent) : 0));
    require_memory(base + scratch_bytes, budget);
    base += scratch_bytes;
    std::vector<T> scratch_x, scratch_y;
    scratch_x.reserve(largest); scratch_y.reserve(largest);
    std::vector<PerimeterEvent> events;
    if (measure == FrameMeasure::Perimeter) events.reserve(2 * largest);
    std::vector<uint8_t> torn(rows.ring_count, 0);
    FrameRows<T> out;
    for (size_t r = 0; r < rows.ring_count; ++r) {
        const uint32_t cell = tree.cell_of_variant(rows.owner_variant[r]);
        bool first = true, answer = false;
        bool measured[2] = {false, false}, ordinary[2] = {false, false};
        const bool axis = measure == FrameMeasure::Width || measure == FrameMeasure::Height ||
                          measure == FrameMeasure::RelativeHeight;
        for (uint64_t k = tree.frame_ptr()[cell]; k < tree.frame_ptr()[cell + 1]; ++k) {
            const auto& part = tree.frame_parts()[tree.frame_ids()[k]];
            const bool orthogonal = part.magnification == 1.0 && std::fmod(part.angle_degrees, 90.0) == 0.0;
            const int orientation = axis && std::fmod(part.angle_degrees, 180.0) != 0.0 ? 1 : 0;
            bool pass;
            if (orthogonal && measured[orientation]) pass = ordinary[orientation];
            else {
                // Ordinary frames share one measurement (two for an axis).
                // Only a bending class transforms another copy of the row.
                const auto transform = orthogonal ? LinearPart{orientation * 90.0, 1.0, false} : part;
                pass = measure_row(tree, rows.x + rows.start[r], rows.y + rows.start[r],
                                    rows.size[r], transform, measure, window, lo, hi, scratch_x, scratch_y, events);
                if (orthogonal) { measured[orientation] = true; ordinary[orientation] = pass; }
            }
            if (!first && pass != answer) torn[r] = 1;
            answer = pass; first = false;
        }
        if (!torn[r] && answer) out.positions.push_back(r);
        out.generated = out.generated || torn[r];
    }
    if (!out.generated) return out;
    const Subset<T> different(rows, torn, true);
    const LayerExpansion<T> count(tree, different.rows, nullptr, 1, false);
    Integer kept = 0;
    for (const int64_t r : out.positions) kept += rows.size[r];
    require_memory(base + projection_bytes<T>(count.vertex_total(), count.ring_total()) +
        kept * 4 * sizeof(T), budget);
    const uint64_t kept_vertices = static_cast<uint64_t>(kept);
    require_memory(base + projection_bytes<T>(count.vertex_total(), count.ring_total()) +
        projection_bytes<T>(kept_vertices + count.vertex_total(), out.positions.size() + count.ring_total()), budget);
    out.x.reserve(kept_vertices + count.vertex_total()); out.y.reserve(kept_vertices + count.vertex_total());
    out.sizes.reserve(out.positions.size() + count.ring_total()); out.owners.reserve(out.positions.size() + count.ring_total());
    for (const int64_t r : out.positions)
        append_row(out, rows.x + rows.start[r], rows.y + rows.start[r], rows.size[r], rows.owner_variant[r]);
    const auto images = project(tree, different.rows, budget, base + live_bytes(out));
    size_t offset = 0;
    for (int64_t n : images.sizes) {
        if (measure_row(tree, images.x.data() + offset, images.y.data() + offset, n,
                         LinearPart{}, measure, window, lo, hi, scratch_x, scratch_y, events))
            append_row(out, images.x.data() + offset, images.y.data() + offset, n, top_variant);
        offset += n;
    }
    return out;
}

// Mark every cell downstream of a local bend, even when later transforms
// cancel it. Use the tree's live graph only, in level order; 5 B per cell
// (flags and order), O(cells log cells + live placement rows). No occurrences.
std::vector<uint8_t> bending_paths(const PlacementTree& tree) {
    std::vector<uint32_t> order(tree.cell_count());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return tree.levels()[a] < tree.levels()[b];
    });
    std::vector<uint8_t> bent(tree.cell_count(), 0);
    for (uint32_t cell : order) {
        for (auto it = tree.outgoing_begin(cell); it != tree.outgoing_end(cell); ++it) {
            const auto local = tree.compose<int64_t>(*it, 0, tree.identity<int64_t>());
            const auto& part = local.linear;
            if (bent[cell] || part.magnification != 1.0 ||
                std::fmod(part.angle_degrees, 90.0) != 0.0)
                bent[tree.child_cell(*it)] = 1;
        }
    }
    return bent;
}

// Seed a side by retained path and composed classes. Validated identity row
// variants; O(rows * classes), one byte per stored row, no images.
template <typename T>
std::vector<uint8_t> check_seeds(const PlacementTree& tree, const LayerRings<T>& rows,
                                 const std::vector<uint8_t>& bent) {
    std::vector<uint8_t> flags(rows.ring_count, 0);
    for (size_t r = 0; r < rows.ring_count; ++r) {
        const uint32_t cell = tree.cell_of_variant(rows.owner_variant[r]);
        flags[r] = bent[cell];
        for (uint64_t k = tree.frame_ptr()[cell]; k < tree.frame_ptr()[cell + 1]; ++k) {
            const auto& part = tree.frame_parts()[tree.frame_ids()[k]];
            if (part.magnification != 1.0 || std::fmod(part.angle_degrees, 90.0) != 0.0) flags[r] = 1;
        }
    }
    return flags;
}

// Add every remaining stored row with an image in windows. O(windowed walk),
// subset metadata only; choosing a row always chooses all its occurrences.
template <typename T>
bool grow_check_side(const PlacementTree& tree, const LayerRings<T>& rows,
                     std::vector<uint8_t>& flags, const WindowSet& windows, uint64_t budget, Integer live) {
    const Subset<T> remaining(rows, flags, false);
    const auto neighbours = project(tree, remaining.rows, budget, live, &windows);
    bool changed = false;
    for (int64_t source : neighbours.positions) {
        const int64_t r = remaining.source[source];
        if (!flags[r]) { flags[r] = 1; changed = true; }
    }
    return changed;
}

// Return projected selected rows plus original positions of the remainder.
// O(rows + affected projection), no copies of unselected vertices.
template <typename T>
FrameRows<T> check_side(const PlacementTree& tree, const LayerRings<T>& rows,
                        const std::vector<uint8_t>& flags, uint64_t budget, Integer live) {
    const Subset<T> chosen(rows, flags, true);
    auto out = project(tree, chosen.rows, budget, live);
    out.generated = true;
    out.positions.clear();
    for (size_t r = 0; r < rows.ring_count; ++r) if (!flags[r]) out.positions.push_back(r);
    return out;
}

// Both sides grow together so neither a merge nor a shielding edge can cross
// the partition boundary. Full extent/count checks precede projection.
template <typename T>
std::pair<FrameRows<T>, FrameRows<T>> partition_frame_checks(
    const PlacementTree& tree, const LayerRings<T>& first, const LayerRings<T>& second,
    int64_t distance, bool square, uint64_t budget) {
    const Integer base = frame_base(tree, first.ring_count + second.ring_count);
    require_memory(base, budget);
    const LayerExpansion<T> checked_first(tree, first, nullptr, 1, false),
                            checked_second(tree, second, nullptr, 1, false);
    if (distance < 0 || distance > (int64_t(1) << 30))
        throw std::invalid_argument("check reach exceeds geometry range");
    const auto bent = bending_paths(tree);
    auto a = check_seeds(tree, first, bent), b = check_seeds(tree, second, bent);
    if (std::find(a.begin(), a.end(), 1) == a.end() && std::find(b.begin(), b.end(), 1) == b.end())
        return {};
    const int64_t reach = (square ? static_cast<int64_t>(std::ceil(std::sqrt(2.0L) * distance)) : distance) + 2;
    for (;;) {
        auto first_patch = check_side(tree, first, a, budget, base);
        auto second_patch = check_side(tree, second, b, budget, base + live_bytes(first_patch));
        const Integer live = base + live_bytes(first_patch) + live_bytes(second_patch);
        auto boxes = row_windows(first_patch, reach);
        const auto more = row_windows(second_patch, reach);
        boxes.insert(boxes.end(), more.begin(), more.end());
        const WindowSet windows(boxes.data(), boxes.size());
        const bool added_a = grow_check_side(tree, first, a, windows, budget, live);
        const bool added_b = grow_check_side(tree, second, b, windows, budget, live);
        if (!added_a && !added_b) return {std::move(first_patch), std::move(second_patch)};
    }
}

// Both run widths share identical arithmetic and validation; instantiate only
// those widths so bindings and standalone callers never compile the kernels.
#define INSTANTIATE(T) \
    template FrameRows<T> filter_frame_rows<T>(const PlacementTree&, const LayerRings<T>&, FrameMeasure, const FrameWindow&, uint32_t, uint64_t); \
    template std::pair<FrameRows<T>, FrameRows<T>> partition_frame_checks<T>(const PlacementTree&, const LayerRings<T>&, const LayerRings<T>&, int64_t, bool, uint64_t);
INSTANTIATE(int32_t)
INSTANTIATE(int64_t)
#undef INSTANTIATE

FrameColumns filter_frame_input(const PlacementTree& tree, const FrameInput& input, bool narrow,
                                FrameMeasure measure, const FrameWindow& window, uint32_t top,
                                uint64_t budget) {
    if (!input.identity(tree)) return {};
    FrameColumns result;
    if (narrow) {
        auto rows = filter_frame_rows(tree, input.rings<int32_t>(), measure, window, top, budget);
        result = detach_frame(rows, true);
    } else {
        auto rows = filter_frame_rows(tree, input.rings<int64_t>(), measure, window, top, budget);
        result = detach_frame(rows, true);
    }
    result.pruned = tree.has_nonorthogonal_parts();
    return result;
}

bool check_frame_owners(const PlacementTree& tree, const FrameInput& a, const FrameInput& b) {
    return a.identity(tree) && b.identity(tree);
}

template <class T>
static std::pair<FrameColumns, FrameColumns> checked_partition(
    const PlacementTree& tree, const FrameInput& a, const FrameInput& b,
    int64_t distance, bool square, uint64_t budget) {
    auto result = partition_frame_checks(tree, a.rings<T>(), b.rings<T>(), distance, square, budget);
    return {detach_frame(result.first, false), detach_frame(result.second, false)};
}

std::pair<FrameColumns, FrameColumns> check_frame_inputs(
    const PlacementTree& tree, const FrameInput& a, const FrameInput& b, bool narrow,
    int64_t distance, bool square, uint64_t budget) {
    return narrow ? checked_partition<int32_t>(tree, a, b, distance, square, budget)
                  : checked_partition<int64_t>(tree, a, b, distance, square, budget);
}

TypedSpan own_frame_column(const PlacementTree& tree, const FrameInput& input, bool narrow) {
    auto cells = narrow ? cells_resolved_in_own_frame(tree, input.rings<int32_t>())
                        : cells_resolved_in_own_frame(tree, input.rings<int64_t>());
    return take_tree_column(cells);
}

TreeMultiplicity frame_multiplicity(const PlacementTree& tree) {
    return {tree_multiplicity_column(tree), tree_levels_column(tree),
            tree.multiplicity_overflowed(), tree.max_level()};
}

TypedSpan copy_cell_frames(const PlacementTree& tree) {
    auto bits = tree.cell_frames();
    return take_tree_column(bits);
}

}  // namespace davinci::hierarchy
