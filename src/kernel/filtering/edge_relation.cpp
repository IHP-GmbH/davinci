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

#include "filtering/edge_relation.hpp"
#include "filtering/detail/edge_relation_dispatch.hpp"
#include "filtering/detail/edge_relation_primitives.hpp"
#include "filtering/detail/edge_spatial_index.hpp"

#include "api/edge_set.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

using davinci::filtering::detail::BBox64;
using davinci::filtering::detail::EdgeSpatialIndex;
using davinci::filtering::detail::EdgeRelationKnownResult;
using davinci::filtering::detail::I128;
using davinci::filtering::detail::Segment64;
using davinci::filtering::detail::SeenEpoch;
using davinci::filtering::detail::collinear_overlap_on_dominant_axis;
using davinci::filtering::detail::collect_edge_candidates;
using davinci::filtering::detail::count_in_range;
using davinci::filtering::detail::edge_bbox64;
using davinci::filtering::detail::edges_share_any_point_i64;
using davinci::filtering::detail::emit_edge_to_output;
using davinci::filtering::detail::flush_output_buffer;
using davinci::filtering::detail::orient_i64;
using davinci::filtering::detail::select_by_edge_relation;
using davinci::filtering::detail::split_by_edge_relation;
using davinci::filtering::detail::stream_each_edge;

struct LineKey {
    int64_t ux = 0;
    int64_t uy = 0;
    I128 intercept = 0;

    bool operator==(const LineKey& other) const {
        return ux == other.ux && uy == other.uy && intercept == other.intercept;
    }
};
// Hashes a LineKey; intercept goes through unsigned __int128 so the high-half shift is well-defined regardless of sign.
struct LineKeyHasher {
    size_t operator()(const LineKey& k) const noexcept {
        using U128 = unsigned __int128;
        const uint64_t a = static_cast<uint64_t>(k.ux);
        const uint64_t b = static_cast<uint64_t>(k.uy);
        const U128 u = static_cast<U128>(k.intercept);
        const uint64_t c_hi = static_cast<uint64_t>(u >> 64);
        const uint64_t c_lo = static_cast<uint64_t>(u);
        uint64_t h = a * 0x9E3779B97F4A7C15ULL;
        h ^= b + 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h ^= c_lo + 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
        h ^= c_hi + 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};
// Represents one edge as a projected interval [t_lo, t_hi] on its canonical infinite line.
struct EdgeInterval {
    LineKey line;
    I128 t_lo = 0;
    I128 t_hi = 0;
    int32_t sign = 0;
    bool valid = false; // false if the edge is (zero-length) and should be ignored in filtering.
};

I128 dot_coord(int64_t ux, int64_t uy, int32_t x, int32_t y) {
    return (static_cast<I128>(ux) * static_cast<I128>(x)) +
           (static_cast<I128>(uy) * static_cast<I128>(y));
}

I128 line_intercept(int64_t ux, int64_t uy, int32_t x, int32_t y) {
    return (-static_cast<I128>(uy) * static_cast<I128>(x)) +
           (static_cast<I128>(ux) * static_cast<I128>(y));
}
// convert edge to interval on its line where line (ux,uy,intercept) 
EdgeInterval edge_to_interval(int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
    EdgeInterval iv;
    int64_t dx = static_cast<int64_t>(x2) - static_cast<int64_t>(x1);
    int64_t dy = static_cast<int64_t>(y2) - static_cast<int64_t>(y1);
    if (dx == 0 && dy == 0) {
        return iv;
    }
    const int64_t g = std::gcd(std::llabs(dx), std::llabs(dy));
    dx /= g;
    dy /= g;
    if (dx < 0 || (dx == 0 && dy < 0)) {
        dx = -dx;
        dy = -dy;
    }

    const I128 t1 = dot_coord(dx, dy, x1, y1);
    const I128 t2 = dot_coord(dx, dy, x2, y2);
    iv.line.ux = dx;
    iv.line.uy = dy;
    iv.line.intercept = line_intercept(dx, dy, x1, y1);
    iv.t_lo = std::min(t1, t2);
    iv.t_hi = std::max(t1, t2);
    iv.sign = (t2 > t1) ? 1 : -1;
    iv.valid = iv.t_hi > iv.t_lo;
    return iv;
}

struct LineSpan {
    I128 lo; 
    I128 hi;
};

// Orders line spans by start coordinate, then end coordinate, for sorting and merging intervals.
struct LineSpanLess {
    bool operator()(const LineSpan& a, const LineSpan& b) const {
        if (a.lo != b.lo) return a.lo < b.lo;
        return a.hi < b.hi;
    }
};

struct LineCoverage {
    // Sorted, merged disjoint intervals on the line.
    std::vector<LineSpan> spans;
};
// Sorts and merges raw line spans into compact non-overlapping coverage intervals.
void merge_into(LineCoverage& coverage, std::vector<LineSpan>&& raw) {
    if (raw.empty()) {
        return;
    }
    std::sort(raw.begin(), raw.end(), LineSpanLess{});
    coverage.spans.reserve(coverage.spans.size() + raw.size());

    LineSpan current = raw.front();
    for (size_t i = 1; i < raw.size(); ++i) {
        const LineSpan& next = raw[i];
        if (next.lo <= current.hi) { // Overlaps or touches current span, merge it in.
            current.hi = std::max(current.hi, next.hi);
        } else {
            coverage.spans.push_back(current);
            current = next;
        }
    }
    coverage.spans.push_back(current);
}

// Returns intervals in `a` not covered by `b`. Inputs are sorted, disjoint span lists on the same line.
std::vector<LineSpan> interval_difference(
    const std::vector<LineSpan>& a,
    const std::vector<LineSpan>& b
) {
    if (a.empty()) return {};
    if (b.empty()) return a;
    std::vector<LineSpan> result;
    result.reserve(a.size());
    size_t j = 0;
    for (const auto& span : a) {
        while (j < b.size() && b[j].hi <= span.lo) ++j;
        size_t k = j;
        I128 cur = span.lo;
        while (k < b.size() && b[k].lo < span.hi) {
            if (b[k].lo > cur) {
                result.push_back({cur, std::min(b[k].lo, span.hi)});
            }
            cur = std::max(cur, b[k].hi);
            if (cur >= span.hi) break;
            ++k;
        }
        if (cur < span.hi) result.push_back({cur, span.hi});
    }
    return result;
}
// Returns true if the query interval [lo, hi] is fully contained in one merged coverage span.
bool span_is_inside_coverage(I128 lo, I128 hi, const LineCoverage& coverage) {
    const auto& spans = coverage.spans;
    if (spans.empty()) {
        return false;
    }
    // Binary search for the first span with hi >= lo.
    size_t left = 0;
    size_t right = spans.size();
    while (left < right) {
        const size_t mid = left + ((right - left) >> 1);
        if (spans[mid].hi < lo) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    if (left >= spans.size()) {
        return false;
    }
    const LineSpan& candidate = spans[left];
    return candidate.lo <= lo && candidate.hi >= hi;
}
// Searches sorted coverage spans for one whose [lo, hi] exactly matches `query`.
bool span_exactly_in_coverage(const LineSpan& query, const LineCoverage& coverage) {
    const auto& spans = coverage.spans;
    size_t left = 0;
    size_t right = spans.size();
    while (left < right) {
        const size_t mid = left + ((right - left) >> 1);
        if (spans[mid].hi < query.lo) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left < spans.size() &&
           spans[left].lo == query.lo &&
           spans[left].hi == query.hi;
}

struct DirectedLineKey {
    LineKey line;
    int32_t sign = 0;

    bool operator==(const DirectedLineKey& other) const {
        return sign == other.sign && line == other.line;
    }
};

struct DirectedLineKeyHasher {
    size_t operator()(const DirectedLineKey& key) const noexcept {
        size_t h = LineKeyHasher{}(key.line);
        const uint64_t sign_hash = static_cast<uint64_t>(key.sign + 2);
        h ^= sign_hash + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

using DirectedCoverageMap = std::unordered_map<DirectedLineKey, LineCoverage, DirectedLineKeyHasher>;

DirectedCoverageMap build_directed_edge_coverage(davinci::api::EdgeSet& source) {
    std::unordered_map<DirectedLineKey, std::vector<LineSpan>, DirectedLineKeyHasher> per_line;
    stream_each_edge(
        source,
        [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, size_t) {
            const EdgeInterval iv = edge_to_interval(x1, y1, x2, y2);
            if (!iv.valid) return;
            per_line[DirectedLineKey{iv.line, iv.sign}].push_back(LineSpan{iv.t_lo, iv.t_hi});
        }
    );

    std::unordered_map<DirectedLineKey, LineCoverage, DirectedLineKeyHasher> coverage;
    coverage.reserve(per_line.size());
    for (auto& kv : per_line) {
        LineCoverage merged;
        merge_into(merged, std::move(kv.second));
        if (!merged.spans.empty()) {
            coverage.emplace(kv.first, std::move(merged));
        }
    }
    return coverage;
}

// XOR-cancels antiparallel exact overlap between (line, +1) and (line, -1) buckets in place.
//  antiparallel coincident pieces cancel; surviving pieces keep their direction.
void cancel_antiparallel_intervals(
    DirectedCoverageMap& coverage
) {
    std::unordered_map<LineKey, std::pair<LineCoverage*, LineCoverage*>, LineKeyHasher> pairs;
    pairs.reserve(coverage.size());
    for (auto& kv : coverage) {
        auto& slot = pairs[kv.first.line];
        if (kv.first.sign > 0) slot.first = &kv.second;
        else                   slot.second = &kv.second;
    }
    for (auto& kv : pairs) {
        LineCoverage* pos = kv.second.first;
        LineCoverage* neg = kv.second.second;
        if (pos == nullptr || neg == nullptr) continue;
        auto new_pos = interval_difference(pos->spans, neg->spans);
        auto new_neg = interval_difference(neg->spans, pos->spans);
        pos->spans = std::move(new_pos);
        neg->spans = std::move(new_neg);
    }
    for (auto it = coverage.begin(); it != coverage.end(); ) {
        if (it->second.spans.empty()) it = coverage.erase(it);
        else ++it;
    }
}

DirectedCoverageMap build_membership_coverage(davinci::api::EdgeSet& source) {
    auto coverage = build_directed_edge_coverage(source);
    cancel_antiparallel_intervals(coverage);
    return coverage;
}

bool membership_span_matches(
    const DirectedCoverageMap& secondary_coverage,
    const DirectedLineKey& key,
    const LineSpan& span
) {
    const auto sec_it = secondary_coverage.find(key);
    return sec_it != secondary_coverage.end() &&
           span_exactly_in_coverage(span, sec_it->second);
}

// Flattens directed coverage to undirected coverage by unioning both signs per line.
// Used by Inside, which is direction-agnostic but should still operate on the cancelled merge.
std::unordered_map<LineKey, LineCoverage, LineKeyHasher>
flatten_to_unsigned_coverage(
    const std::unordered_map<DirectedLineKey, LineCoverage, DirectedLineKeyHasher>& coverage
) {
    std::unordered_map<LineKey, std::vector<LineSpan>, LineKeyHasher> per_line;
    per_line.reserve(coverage.size());
    for (const auto& kv : coverage) {
        auto& bucket = per_line[kv.first.line];
        bucket.insert(bucket.end(), kv.second.spans.begin(), kv.second.spans.end());
    }
    std::unordered_map<LineKey, LineCoverage, LineKeyHasher> result;
    result.reserve(per_line.size());
    for (auto& kv : per_line) {
        LineCoverage merged;
        merge_into(merged, std::move(kv.second));
        result.emplace(kv.first, std::move(merged));
    }
    return result;
}

int32_t checked_i128_to_i32(I128 value) {
    if (value < static_cast<I128>(std::numeric_limits<int32_t>::min()) ||
        value > static_cast<I128>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("edge membership output coordinate exceeds int32 range");
    }
    return static_cast<int32_t>(value);
}

int32_t divide_coord_exact(I128 numerator, I128 denominator) {
    if (denominator == 0) {
        throw std::runtime_error("edge membership encountered a degenerate line key");
    }
    if ((numerator % denominator) != 0) {
        throw std::runtime_error("edge membership failed to reconstruct an integral endpoint");
    }
    return checked_i128_to_i32(numerator / denominator);
}

void point_from_line_param(
    int64_t ux,
    int64_t uy,
    I128 intercept,
    I128 t,
    int32_t& out_x,
    int32_t& out_y
) {
    const I128 ux_i = static_cast<I128>(ux);
    const I128 uy_i = static_cast<I128>(uy);
    const I128 denom = (ux_i * ux_i) + (uy_i * uy_i);
    out_x = divide_coord_exact((ux_i * t) - (uy_i * intercept), denom);
    out_y = divide_coord_exact((uy_i * t) + (ux_i * intercept), denom);
}

void emit_directed_membership_span(
    davinci::api::EdgeSet& output,
    const DirectedLineKey& key,
    const LineSpan& span,
    std::vector<int32_t>& buffer
) {
    const I128 start_t = key.sign > 0 ? span.lo : span.hi;
    const I128 end_t = key.sign > 0 ? span.hi : span.lo;
    int32_t x1 = 0;
    int32_t y1 = 0;
    int32_t x2 = 0;
    int32_t y2 = 0;
    point_from_line_param(key.line.ux, key.line.uy, key.line.intercept, start_t, x1, y1);
    point_from_line_param(key.line.ux, key.line.uy, key.line.intercept, end_t, x2, y2);
    emit_edge_to_output(output, x1, y1, x2, y2, buffer);
}

inline bool edges_overlap_or_cross_interiors_i64(
    int64_t ax, int64_t ay,
    int64_t bx, int64_t by,
    int64_t cx, int64_t cy,
    int64_t dx, int64_t dy
) {
    if (ax == bx && ay == by) return false;
    if (cx == dx && cy == dy) return false;

    const I128 o1 = orient_i64(ax, ay, bx, by, cx, cy);
    const I128 o2 = orient_i64(ax, ay, bx, by, dx, dy);

    // Outside semantics: parallel edges are outside unless they are
    // coincident, i.e. collinear with more than a single shared endpoint.
    if (o1 == 0 && o2 == 0) {
        return collinear_overlap_on_dominant_axis(
            ax, ay, bx, by, cx, cy, dx, dy, /*allow_touch=*/false);
    }

    // For non-parallel edges, endpoint-only intersections are still outside.
    // Only a strict interior-interior crossing makes the edge not_outside.
    if (o1 == 0 || o2 == 0) return false;
    if ((o1 > 0) == (o2 > 0)) return false;

    const I128 o3 = orient_i64(cx, cy, dx, dy, ax, ay);
    const I128 o4 = orient_i64(cx, cy, dx, dy, bx, by);
    if (o3 == 0 || o4 == 0) return false;
    return (o3 > 0) != (o4 > 0);
}


struct InsideEdgeRelationPredicate {
    std::unordered_map<LineKey, LineCoverage, LineKeyHasher> coverage;

    explicit InsideEdgeRelationPredicate(davinci::api::EdgeSet& secondary) {
        auto directed = build_directed_edge_coverage(secondary);
        cancel_antiparallel_intervals(directed);
        coverage = flatten_to_unsigned_coverage(directed);
    }

    EdgeRelationKnownResult known_result() const {
        return coverage.empty() ? EdgeRelationKnownResult::NoMatch
                                : EdgeRelationKnownResult::Unknown;
    }
    // Returns true if the edge (x1,y1,x2,y2) is inside the secondary EdgeSet according to the precomputed coverage.
    bool operator()(int32_t x1, int32_t y1, int32_t x2, int32_t y2) const {
        const EdgeInterval iv = edge_to_interval(x1, y1, x2, y2);
        if (!iv.valid) {
            return false;
        }
        const auto it = coverage.find(iv.line);
        return it != coverage.end() && span_is_inside_coverage(iv.t_lo, iv.t_hi, it->second);
    }
};

// Spatial-grid predicate shared by Outside and Interacting filters. Outside is
// still a simple hit/no-hit test. Interacting counts distinct secondary edges
// that share any point with the primary edge, matching KLayout count semantics.
struct EdgeIntersectionPredicate {
    EdgeSpatialIndex index;
    SeenEpoch seen;
    std::vector<int32_t> candidates;
    bool match_on_hit;  // true => Interacting, false => Outside
    int64_t min_count;
    int64_t max_count;

    EdgeIntersectionPredicate(
        davinci::api::EdgeSet& secondary,
        bool match_on_hit_,
        int64_t min_count_,
        int64_t max_count_
    )
        : match_on_hit(match_on_hit_),
          min_count(min_count_),
          max_count(max_count_) {
        index.build(secondary);
        seen.reset_size(index.segments.size());
    }

    EdgeRelationKnownResult known_result() const {
        if (index.segments.empty()) {
            if (!match_on_hit) return EdgeRelationKnownResult::AllMatch;
            return count_in_range(0, min_count, max_count)
                ? EdgeRelationKnownResult::AllMatch
                : EdgeRelationKnownResult::NoMatch;
        }
        return EdgeRelationKnownResult::Unknown;
    }

    bool operator()(int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
        const BBox64 q = edge_bbox64(x1, y1, x2, y2);
        collect_edge_candidates(index, q, seen, candidates);
        const int64_t ax = x1, ay = y1, bx = x2, by = y2;
        int64_t hit_count = 0;
        for (int32_t candidate : candidates) {
            const auto& seg = index.segments[static_cast<size_t>(candidate)];
            if (!match_on_hit) {
                if (edges_overlap_or_cross_interiors_i64(
                        ax, ay, bx, by, seg.ax, seg.ay, seg.bx, seg.by)) {
                    return false;
                }
                continue;
            }

            if (edges_share_any_point_i64(
                    ax, ay, bx, by, seg.ax, seg.ay, seg.bx, seg.by)) {
                ++hit_count;
                if (hit_count > max_count) return false;
            }
        }
        return match_on_hit ? count_in_range(hit_count, min_count, max_count) : true;
    }
};

} // namespace

namespace davinci::filtering {

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
split_members_and_nonmembers_by_edge_relation(
    api::EdgeSet& primary,
    api::EdgeSet& secondary
) {
    primary.finalize_writes();
    secondary.finalize_writes();

    auto matched = std::make_unique<api::EdgeSet>(primary.layer_key(), false);
    auto unmatched = std::make_unique<api::EdgeSet>(primary.layer_key(), false);
    if (primary.size() == 0) {
        matched->finalize_writes();
        unmatched->finalize_writes();
        return {std::move(matched), std::move(unmatched)};
    }

    auto primary_coverage = build_membership_coverage(primary);
    auto secondary_coverage = build_membership_coverage(secondary);

    std::vector<int32_t> matched_buffer;
    std::vector<int32_t> unmatched_buffer;
    matched_buffer.reserve(davinci::filtering::detail::kEdgeFilterFlushEdges * 4u);
    unmatched_buffer.reserve(davinci::filtering::detail::kEdgeFilterFlushEdges * 4u);

    for (const auto& kv : primary_coverage) {
        for (const LineSpan& span : kv.second.spans) {
            const bool is_member = membership_span_matches(secondary_coverage, kv.first, span);
            if (is_member) {
                emit_directed_membership_span(*matched, kv.first, span, matched_buffer);
            } else {
                emit_directed_membership_span(*unmatched, kv.first, span, unmatched_buffer);
            }
        }
    }

    flush_output_buffer(*matched, matched_buffer);
    flush_output_buffer(*unmatched, unmatched_buffer);
    matched->finalize_writes();
    unmatched->finalize_writes();
    return {std::move(matched), std::move(unmatched)};
}

std::unique_ptr<api::EdgeSet> select_members_by_edge_relation(
    api::EdgeSet& primary,
    api::EdgeSet& secondary,
    EdgeRelationSelection selection
) {
    primary.finalize_writes();
    secondary.finalize_writes();

    auto output = std::make_unique<api::EdgeSet>(primary.layer_key(), false);
    if (primary.size() == 0) {
        output->finalize_writes();
        return output;
    }

    auto primary_coverage = build_membership_coverage(primary);
    auto secondary_coverage = build_membership_coverage(secondary);

    std::vector<int32_t> buffer;
    buffer.reserve(davinci::filtering::detail::kEdgeFilterFlushEdges * 4u);

    for (const auto& kv : primary_coverage) {
        for (const LineSpan& span : kv.second.spans) {
            const bool is_member = membership_span_matches(secondary_coverage, kv.first, span);
            if ((selection == EdgeRelationSelection::Matched) == is_member) {
                emit_directed_membership_span(*output, kv.first, span, buffer);
            }
        }
    }

    flush_output_buffer(*output, buffer);
    output->finalize_writes();
    return output;
}

std::unique_ptr<api::EdgeSet> select_by_edge_relation_mode(
    api::EdgeSet& primary,
    api::EdgeSet& secondary,
    EdgeRelationMode mode,
    EdgeRelationSelection selection,
    int64_t min_count,
    int64_t max_count
) {
    switch (mode) {
    case EdgeRelationMode::Inside: {
        InsideEdgeRelationPredicate predicate(secondary);
        return select_by_edge_relation(primary, predicate, selection);
    }
    case EdgeRelationMode::Outside: {
        EdgeIntersectionPredicate predicate(secondary, /*match_on_hit=*/false, 1, std::numeric_limits<int64_t>::max());
        return select_by_edge_relation(primary, predicate, selection);
    }
    case EdgeRelationMode::Interacting: {
        EdgeIntersectionPredicate predicate(secondary, /*match_on_hit=*/true, min_count, max_count);
        return select_by_edge_relation(primary, predicate, selection);
    }
    }
    throw std::runtime_error("unsupported edge relation mode");
}

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
split_by_edge_relation_mode(
    api::EdgeSet& primary,
    api::EdgeSet& secondary,
    EdgeRelationMode mode,
    int64_t min_count,
    int64_t max_count
) {
    switch (mode) {
    case EdgeRelationMode::Inside: {
        InsideEdgeRelationPredicate predicate(secondary);
        return split_by_edge_relation(primary, predicate);
    }
    case EdgeRelationMode::Outside: {
        EdgeIntersectionPredicate predicate(secondary, /*match_on_hit=*/false, 1, std::numeric_limits<int64_t>::max());
        return split_by_edge_relation(primary, predicate);
    }
    case EdgeRelationMode::Interacting: {
        EdgeIntersectionPredicate predicate(secondary, /*match_on_hit=*/true, min_count, max_count);
        return split_by_edge_relation(primary, predicate);
    }
    }
    throw std::runtime_error("unsupported edge relation mode");
}

} // namespace davinci::filtering
