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

std::pair<std::vector<int64_t>, std::vector<int64_t>> deep_inside_copies(
        RowView x, RowView y, RowView sizes, RowView frame, RowView pid, int64_t subject_rows, bool negate) {
    const size_t ring_count = sizes.size();
    if (x.size() != y.size() || frame.size() != ring_count || pid.size() != ring_count)
        throw std::invalid_argument("deep inside: column lengths disagree");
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
    size_t offset = 0;
    auto next_start = starts.begin() + 1;
    std::for_each(sizes.begin(), sizes.end(), [&](int64_t count) {
        if (count < 0 || static_cast<uint64_t>(count) > x.size() - offset)
            throw std::invalid_argument("deep inside: ring sizes do not tile the vertex columns");
        offset += static_cast<size_t>(count);
        *next_start++ = offset;
    });
    const size_t vertex_count = starts.back();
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
        gathered.x.insert(gathered.x.end(), x.begin() + starts[r], x.begin() + starts[r + 1]);
        gathered.y.insert(gathered.y.end(), y.begin() + starts[r], y.begin() + starts[r + 1]);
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
    copies.x.assign(x.begin(), x.begin() + vertex_count);
    copies.y.assign(y.begin(), y.begin() + vertex_count);
    copies.sizes.assign(sizes.begin(), sizes.end());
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
                            RowView subject_ids, RowView argument_ids,
                            bool independent_argument, bool reference,
                            const filters_detail::AreaLane& lane = filters_detail::AreaLane{}) {
    // Work on geometry directly: API relation methods merge a raw receiver.
    // Each receiver row is independent, so overlapping raw rows retain identity.
    if (mode == "inside" && !reference) {
        std::vector<int64_t> by_area;
        if (inside_by_area(primary, secondary, !negate, by_area, lane)) {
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
                if (!subject_ids.empty() && subject_ids[r] == argument_ids[j]) continue;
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
                            RowView subject_ids, RowView argument_ids,
                            bool independent_argument) {
    return relation_impl(primary, secondary, mode, lo, hi, negate, subject_ids, argument_ids,
                         independent_argument, false);
}
std::vector<int64_t> relation_with_lane(api::PolygonSet& primary, api::PolygonSet& secondary,
                                        const std::string& mode, int64_t lo, int64_t hi, bool negate,
                                        RowView subject_ids, RowView argument_ids,
                                        bool independent_argument, int64_t lane_budget,
                                        int64_t lane_min_rings, int64_t lane_min_join_rings) {
    filters_detail::AreaLane lane;
    lane.budget = lane_budget;
    lane.min_rings = lane_min_rings;
    lane.min_join_rings = lane_min_join_rings;
    return relation_impl(primary, secondary, mode, lo, hi, negate, subject_ids, argument_ids,
                         independent_argument, false, lane);
}
std::vector<int64_t> relation_reference(api::PolygonSet& primary, api::PolygonSet& secondary,
                            const std::string& mode, int64_t lo, int64_t hi, bool negate,
                            RowView subject_ids, RowView argument_ids,
                            bool independent_argument) {
    return relation_impl(primary, secondary, mode, lo, hi, negate, subject_ids, argument_ids,
                         independent_argument, true);
}

namespace filters_detail {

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

}  // namespace

}  // namespace filters_detail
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
std::pair<std::string, bool> raw_area(RowView x, RowView y, RowView starts, RowView sizes,
                                      int width, bool guard_total) {
    const size_t vertices = x.size(), n = sizes.size();
    if (vertices != y.size() || starts.size() < n)
        throw std::invalid_argument("area: mismatched columns");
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

}  // namespace davinci::port::p3
