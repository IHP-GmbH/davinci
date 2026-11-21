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

#include "bridge/edge_meet.hpp"

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "bridge/box_grid.hpp"
#include "bridge/region_probe.hpp"
#include "bridge/rings.hpp"
#include "geometry/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace davinci::bridge {

namespace {

// Below this many receiver edges the test runs on one thread.
constexpr std::int64_t kParallelEdges = std::int64_t{1} << 14;

// An edge's two ends, widened for exact products.
struct Segment {
    std::int64_t x1, y1, x2, y2;
};

Segment segment_at(const std::vector<std::int32_t>& rows, std::size_t e) {
    return {rows[4 * e], rows[4 * e + 1], rows[4 * e + 2], rows[4 * e + 3]};
}

// The side of point (px, py) from the line through (ax, ay) -> (bx, by): +1 left, -1 right,
// 0 on it. Exact: coordinates are 32-bit, so each product fits 2^66 and the difference 2^67.
int side_of(std::int64_t ax, std::int64_t ay, std::int64_t bx, std::int64_t by, std::int64_t px, std::int64_t py) {
    const __int128 cross =
        static_cast<__int128>(bx - ax) * (py - ay) - static_cast<__int128>(by - ay) * (px - ax);
    return (cross > 0) - (cross < 0);
}

// Whether (px, py), known to lie on the line of `s`, lies within `s`'s closed extent.
bool within_extent(const Segment& s, std::int64_t px, std::int64_t py) {
    return std::min(s.x1, s.x2) <= px && px <= std::max(s.x1, s.x2) && std::min(s.y1, s.y2) <= py &&
           py <= std::max(s.y1, s.y2);
}

// Whether two closed segments share at least one point. A zero-length segment is its
// point: every side test against it is 0, so it meets the other exactly when it lies on it.
bool segments_meet(const Segment& a, const Segment& b) {
    const int b1 = side_of(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1);
    const int b2 = side_of(a.x1, a.y1, a.x2, a.y2, b.x2, b.y2);
    const int a1 = side_of(b.x1, b.y1, b.x2, b.y2, a.x1, a.y1);
    const int a2 = side_of(b.x1, b.y1, b.x2, b.y2, a.x2, a.y2);
    if (b1 * b2 < 0 && a1 * a2 < 0) {
        return true;  // a proper crossing
    }
    // otherwise they meet only at an end lying on the other segment
    return (b1 == 0 && within_extent(a, b.x1, b.y1)) || (b2 == 0 && within_extent(a, b.x2, b.y2)) ||
           (a1 == 0 && within_extent(b, a.x1, a.y1)) || (a2 == 0 && within_extent(b, a.x2, a.y2));
}

// Whether `s` lies wholly on `a`: both its ends on a's line and within a's closed extent. For a
// zero-length `a` every side test is 0, so only a point equal to it passes the extent tests.
// Exact, O(1).
bool lies_on(const Segment& s, const Segment& a) {
    return side_of(a.x1, a.y1, a.x2, a.y2, s.x1, s.y1) == 0 && side_of(a.x1, a.y1, a.x2, a.y2, s.x2, s.y2) == 0 &&
           within_extent(a, s.x1, s.y1) && within_extent(a, s.x2, s.y2);
}

// Whether `a` shares more than a touch with `s`: it crosses `s` properly (each strictly on both
// sides of the other's line), or it lies on s's line and overlaps `s` over a positive length.
// An end on the other edge, two ends meeting and a zero-length `a` are touches. The overlap is
// measured along s's direction d: a's ends project to (p - s1) . d, clipped to [0, |d|^2].
// Exact in 128 bits (32-bit coordinates: each product below 2^67). O(1).
bool shares_length_or_crosses(const Segment& s, const Segment& a) {
    const int a_first = side_of(s.x1, s.y1, s.x2, s.y2, a.x1, a.y1);
    const int a_second = side_of(s.x1, s.y1, s.x2, s.y2, a.x2, a.y2);
    if (a_first * a_second < 0) {
        const int s_first = side_of(a.x1, a.y1, a.x2, a.y2, s.x1, s.y1);
        const int s_second = side_of(a.x1, a.y1, a.x2, a.y2, s.x2, s.y2);
        return s_first * s_second < 0;  // a proper crossing; otherwise a T touch
    }
    if (a_first != 0 || a_second != 0) return false;  // off s's line: at most a touch
    const __int128 dx = s.x2 - s.x1;
    const __int128 dy = s.y2 - s.y1;
    const __int128 span = dx * dx + dy * dy;
    if (span == 0) return false;  // a zero-length receiver edge has no length to share
    const __int128 t_first = static_cast<__int128>(a.x1 - s.x1) * dx + static_cast<__int128>(a.y1 - s.y1) * dy;
    const __int128 t_second = static_cast<__int128>(a.x2 - s.x1) * dx + static_cast<__int128>(a.y2 - s.y1) * dy;
    const __int128 low = std::max<__int128>(std::min(t_first, t_second), 0);
    const __int128 high = std::min(std::max(t_first, t_second), span);
    return high > low;
}

GridBox box_of(const Segment& s) {
    return {std::min(s.x1, s.x2), std::min(s.y1, s.y2), std::max(s.x1, s.x2), std::max(s.y1, s.y2)};
}

// One long axis-parallel argument edge in a line index: its constant coordinate (the row
// of a horizontal edge, the column of a vertical one) and its argument row.
struct LineEntry {
    std::int64_t at;
    std::uint32_t id;
};

// The argument's edges, indexed for "which of them can meet this box". Most sit in a box
// grid; the long axis-parallel ones the grid could not stamp (rails, which would sit on the
// list every query reads) sit instead in two sorted line indexes, horizontal edges by
// their row and vertical edges by their column, so a query reads only the rails whose row
// lies within its own y extent or whose column lies within its x extent.
class ArgumentIndex {
public:
    // Indexes the edges of `rows` (x1, y1, x2, y2 int32 rows). The caller has checked
    // box_grid_fits for their number. O(m) to build the grid, twice when rails are taken
    // out, plus O(r log r) for r rails.
    explicit ArgumentIndex(const std::vector<std::int32_t>& rows) : rows_(rows) {
        const std::size_t m = rows.size() / 4u;
        std::vector<GridBox> boxes(m);
        for (std::size_t j = 0; j < m; ++j) boxes[j] = box_of(segment_at(rows, j));
        auto first = std::make_unique<BoxGrid>(std::move(boxes));
        std::vector<std::uint8_t> rail(m, 0);
        for (const std::uint32_t id : first->wide_ids()) {
            const Segment s = segment_at(rows, id);
            if (s.y1 == s.y2 && s.x1 != s.x2) {
                rows_index_.push_back({s.y1, id});
                rail[id] = 1;
            } else if (s.x1 == s.x2 && s.y1 != s.y2) {
                columns_index_.push_back({s.x1, id});
                rail[id] = 1;
            }
        }
        if (rows_index_.empty() && columns_index_.empty()) {
            grid_ = std::move(first);  // nothing to take out: grid ids are argument rows
            return;
        }
        auto by_line = [](const LineEntry& l, const LineEntry& r) { return l.at < r.at; };
        std::sort(rows_index_.begin(), rows_index_.end(), by_line);
        std::sort(columns_index_.begin(), columns_index_.end(), by_line);
        std::vector<GridBox> rest;
        rest.reserve(m - rows_index_.size() - columns_index_.size());
        for (std::size_t j = 0; j < m; ++j) {
            if (rail[j] == 0) {
                grid_row_.push_back(static_cast<std::uint32_t>(j));
                rest.push_back(first->box(j));
            }
        }
        first.reset();  // the first grid goes before the second is built
        grid_ = std::make_unique<BoxGrid>(std::move(rest));
    }

    // Calls `visit(row)` for argument edges whose box meets `query` -- every such edge at
    // least once, never one whose box misses it -- until `visit` answers false; returns
    // false if it was stopped. Work: the grid's (the cells `query` covers plus its wide
    // list, now only sloped edges) plus the rails in the rows and columns `query` spans.
    // Safe to call from many threads at once.
    template <typename Visit>
    bool for_each_candidate(const GridBox& query, Visit&& visit) const {
        // grid ids are argument rows unless rails were taken out (then grid_row_ maps them;
        // an empty grid_row_ with rails means the grid is empty)
        const bool remapped = !grid_row_.empty();
        const bool whole = grid_->for_each_meeting(query, [&](std::size_t k) {
            return visit(remapped ? static_cast<std::size_t>(grid_row_[k]) : k);
        });
        if (!whole) return false;
        return rails_in(rows_index_, query.y0, query.y1, query, visit) &&
               rails_in(columns_index_, query.x0, query.x1, query, visit);
    }

private:
    // Visits the rails of `index` whose line lies in [lo, hi] and whose box meets `query`.
    template <typename Visit>
    bool rails_in(const std::vector<LineEntry>& index, std::int64_t lo, std::int64_t hi, const GridBox& query,
                  Visit& visit) const {
        auto at = std::lower_bound(index.begin(), index.end(), lo,
                                   [](const LineEntry& e, std::int64_t v) { return e.at < v; });
        for (; at != index.end() && at->at <= hi; ++at) {
            if (grid_boxes_meet(box_of(segment_at(rows_, at->id)), query) && !visit(at->id)) return false;
        }
        return true;
    }

    const std::vector<std::int32_t>& rows_;
    std::unique_ptr<BoxGrid> grid_;
    std::vector<std::uint32_t> grid_row_;  // grid id -> argument row, once rails are taken out
    std::vector<LineEntry> rows_index_;     // long horizontal edges, by row
    std::vector<LineEntry> columns_index_;  // long vertical edges, by column
};

// The edges of `subject` for which some argument edge whose box meets theirs is `related`
// (`keep_related`), or for which none is (otherwise), in `subject`'s order, as stored; a new set
// keyed like `subject`. `related(s, a)` is an exact test of receiver edge `s` against argument
// edge `a`; each receiver edge stops at the first argument edge it holds for. Only argument
// edges whose box meets the receiver edge's are asked, so a relation must be false for every
// other (each one here needs a shared point). Receiver edges run in parallel past
// kParallelEdges. Throws std::length_error past one box grid's capacity. O(n x candidates per
// edge) after the O(m) index.
template <typename Related>
std::unique_ptr<api::EdgeSet> select_by_argument(api::EdgeSet& subject, api::EdgeSet& argument, bool keep_related,
                                                 Related&& related) {
    auto answer = std::make_unique<api::EdgeSet>(subject.layer_key(), false);
    std::vector<std::int32_t> mine;
    edges_from_edge_set(subject, false, mine);  // as stored; the answer keeps that orientation
    const auto n = static_cast<std::int64_t>(mine.size() / 4u);
    std::vector<std::uint8_t> holds(static_cast<std::size_t>(n), 0);
    if (n > 0 && argument.size() > 0) {
        std::vector<std::int32_t> theirs;
        edges_from_edge_set(argument, false, theirs);
        const std::size_t m = theirs.size() / 4u;
        if (!box_grid_fits(m)) {
            throw std::length_error("edge relation: more argument edges than one box grid indexes");
        }
        const ArgumentIndex index(theirs);
#pragma omp parallel for schedule(dynamic, 1024) if (n >= kParallelEdges)
        for (std::int64_t i = 0; i < n; ++i) {
            const Segment s = segment_at(mine, static_cast<std::size_t>(i));
            // stopped (false) exactly when the relation holds for some argument edge
            const bool none = index.for_each_candidate(box_of(s), [&](std::size_t j) {
                return !related(s, segment_at(theirs, j));
            });
            holds[static_cast<std::size_t>(i)] = none ? 0 : 1;
        }
    }
    std::vector<std::int32_t> kept;
    for (std::int64_t i = 0; i < n; ++i) {
        if ((holds[static_cast<std::size_t>(i)] != 0) == keep_related) {
            kept.insert(kept.end(), mine.begin() + 4 * i, mine.begin() + 4 * i + 4);
        }
    }
    if (!kept.empty()) answer->append_raw_edges(kept.data(), kept.size() / 4u, nullptr);
    answer->finalize_writes();
    return answer;
}

// Whether edge `s` shares at least one point with polygon `p` of `probe`'s set: one of p's
// boundary edges near s's box meets it, or -- when none does, so that `s` lies wholly in p's
// material or wholly out of it -- s's first end lies in the material. Exact. O(p's edges near
// s's box, plus those near the shortest axis ray from s's first end).
bool edge_meets_polygon(const PolygonProbe& probe, const GridBox& polygon_box, std::uint32_t p, const Segment& s) {
    const bool boundary_met = !probe.for_each_edge_near(
        p, box_of(s), [&](const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b) {
            return !segments_meet(s, Segment{a.x, a.y, b.x, b.y});
        });
    if (boundary_met) return true;
    if (s.x1 < polygon_box.x0 || s.x1 > polygon_box.x1 || s.y1 < polygon_box.y0 || s.y1 > polygon_box.y1) {
        return false;  // beyond the polygon's box: outside its material
    }
    return probe.locate_doubled_shortest(p, 2 * static_cast<__int128>(s.x1), 2 * static_cast<__int128>(s.y1)) != 0;
}

}  // namespace

std::unique_ptr<api::EdgeSet> edges_meeting(api::EdgeSet& subject, api::EdgeSet& argument, bool keep_meeting) {
    return select_by_argument(subject, argument, keep_meeting, segments_meet);
}

std::unique_ptr<api::EdgeSet> edges_by_cover(api::EdgeSet& subject, api::EdgeSet& argument, EdgeCover relation,
                                             bool keep_related) {
    if (relation == EdgeCover::kCovered) {
        return select_by_argument(subject, argument, keep_related, lies_on);
    }
    return select_by_argument(subject, argument, keep_related, shares_length_or_crosses);
}

std::unique_ptr<api::EdgeSet> edges_meeting_region(api::EdgeSet& subject, api::PolygonSet& region,
                                                   bool keep_meeting) {
    auto answer = std::make_unique<api::EdgeSet>(subject.layer_key(), false);
    std::vector<std::int32_t> mine;
    edges_from_edge_set(subject, false, mine);  // as stored; the answer keeps that orientation
    const auto n = static_cast<std::int64_t>(mine.size() / 4u);
    std::vector<std::uint8_t> meets(static_cast<std::size_t>(n), 0);
    const geometry::LayerPolygons& rings = region.get_data();
    if (n > 0 && !rings.paths.empty()) {
        if (!box_grid_fits(rings.paths.size())) {
            throw std::length_error("edge meet: more region rings than one box grid indexes");
        }
        const PolygonGroups each_ring_alone{};  // empty: path k is "polygon" k
        std::vector<GridBox> boxes(rings.paths.size());
        std::vector<std::unique_ptr<EdgeIndex>> indexes(rings.paths.size());
        for (std::size_t k = 0; k < rings.paths.size(); ++k) {
            boxes[k] = box_of_path(rings.paths[k]);
            if (!index_polygon_edges(rings, each_ring_alone, static_cast<uint32_t>(k), indexes[k])) {
                throw std::length_error("edge meet: a region ring has more edges than one box grid indexes");
            }
        }
        const BoxGrid grid(std::move(boxes));
        const PolygonProbe probe(rings, each_ring_alone, indexes, grid);
#pragma omp parallel for schedule(dynamic, 1024) if (n >= kParallelEdges)
        for (std::int64_t i = 0; i < n; ++i) {
            const Segment s = segment_at(mine, static_cast<std::size_t>(i));
            // the outline first: a ring edge meeting this edge decides it
            const bool outline_met = !grid.for_each_meeting(box_of(s), [&](std::uint32_t r) {
                return probe.for_each_edge_near(r, box_of(s), [&](const Clipper2Lib::Point64& a,
                                                                  const Clipper2Lib::Point64& b) {
                    return !segments_meet(s, Segment{a.x, a.y, b.x, b.y});
                });
            });
            bool inside = false;
            if (!outline_met) {
                // off the outline, the edge lies wholly in the material or wholly out of it:
                // its first end decides, by the parity of the rings holding it
                const GridBox point{s.x1, s.y1, s.x1, s.y1};
                grid.for_each_meeting(point, [&](std::uint32_t r) {
                    inside = inside != (probe.locate_doubled_shortest(r, 2 * static_cast<__int128>(s.x1),
                                                                      2 * static_cast<__int128>(s.y1)) == 1);
                    return true;
                });
            }
            meets[static_cast<std::size_t>(i)] = (outline_met || inside) ? 1 : 0;
        }
    }
    std::vector<std::int32_t> kept;
    for (std::int64_t i = 0; i < n; ++i) {
        if ((meets[static_cast<std::size_t>(i)] != 0) == keep_meeting) {
            kept.insert(kept.end(), mine.begin() + 4 * i, mine.begin() + 4 * i + 4);
        }
    }
    if (!kept.empty()) answer->append_raw_edges(kept.data(), kept.size() / 4u, nullptr);
    answer->finalize_writes();
    return answer;
}

std::vector<uint8_t> polygons_meeting_edges(const geometry::LayerPolygons& polygons,
                                            const std::vector<int32_t>& edge_rows) {
    std::vector<uint8_t> by_path;
    if (polygons.paths.empty() || !polygons.has_valid_topology()) return by_path;
    PolygonGroups groups;
    std::vector<GridBox> boxes;
    if (!group_polygons(polygons, groups, boxes) || !box_grid_fits(boxes.size())) return by_path;
    const auto count = static_cast<std::int64_t>(boxes.size());
    std::vector<std::unique_ptr<EdgeIndex>> indexes(boxes.size());
    // the big polygons' edge indexes, built on the team (each polygon's alone)
    int indexed = 1;
#pragma omp parallel for schedule(dynamic, 64) reduction(&& : indexed) if (count >= kParallelEdges)
    for (std::int64_t p = 0; p < count; ++p) {
        indexed = index_polygon_edges(polygons, groups, static_cast<uint32_t>(p), indexes[static_cast<std::size_t>(p)])
                  && indexed;
    }
    if (!indexed) return by_path;
    const BoxGrid grid(std::move(boxes));
    const PolygonProbe probe(polygons, groups, indexes, grid);
    // one flag per polygon, set once by whichever thread finds a meeting edge first
    std::unique_ptr<std::atomic<std::uint8_t>[]> found(new std::atomic<std::uint8_t>[static_cast<std::size_t>(count)]);
    for (std::int64_t p = 0; p < count; ++p) found[p].store(0, std::memory_order_relaxed);
    const auto m = static_cast<std::int64_t>(edge_rows.size() / 4u);
#pragma omp parallel for schedule(dynamic, 1024) if (m >= kParallelEdges)
    for (std::int64_t e = 0; e < m; ++e) {
        const Segment s = segment_at(edge_rows, static_cast<std::size_t>(e));
        grid.for_each_meeting(box_of(s), [&](std::uint32_t p) {
            if (found[p].load(std::memory_order_relaxed) == 0 && edge_meets_polygon(probe, grid.box(p), p, s)) {
                found[p].store(1, std::memory_order_relaxed);
            }
            return true;
        });
    }
    by_path.assign(polygons.paths.size(), 0);
    for (std::int64_t p = 0; p < count; ++p) {
        if (found[p].load(std::memory_order_relaxed) != 0) by_path[groups.path_of[groups.start[p]]] = 1;
    }
    return by_path;
}

}  // namespace davinci::bridge
