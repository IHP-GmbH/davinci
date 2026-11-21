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

#include "geometry/edge_pair_marker.hpp"
#include "geometry/exact_predicates.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace davinci::geometry {
namespace {

struct MarkerEdgeI64 {
    int64_t x1 = 0;
    int64_t y1 = 0;
    int64_t x2 = 0;
    int64_t y2 = 0;

    bool degenerate() const noexcept {
        return x1 == x2 && y1 == y2;
    }

    void swap_points() noexcept {
        std::swap(x1, x2);
        std::swap(y1, y2);
    }
};

struct MarkerPointD {
    double x = 0.0;
    double y = 0.0;
};

struct MarkerEdgeD {
    MarkerPointD p1;
    MarkerPointD p2;

    void swap_points() noexcept {
        std::swap(p1, p2);
    }
};

int sprod_sign(const MarkerEdgeI64& first, const MarkerEdgeI64& second) noexcept {
    const __int128 dot =
        static_cast<__int128>(first.x2 - first.x1) * static_cast<__int128>(second.x2 - second.x1) +
        static_cast<__int128>(first.y2 - first.y1) * static_cast<__int128>(second.y2 - second.y1);
    return sign_i128(dot);
}

int side_of(const MarkerEdgeI64& edge, int64_t px, int64_t py) noexcept {
    return sign_i128(cross_i64(edge.x2 - edge.x1, edge.y2 - edge.y1, px - edge.x1, py - edge.y1));
}

void normalize_edge_pair(MarkerEdgeI64& first, MarkerEdgeI64& second) noexcept {
    __int128 a1 = cross_i64(
        first.x2 - second.x2,
        first.y2 - second.y2,
        first.x1 - second.x1,
        first.y1 - second.y1
    );
    __int128 a2 = cross_i64(
        first.x1 - second.x2,
        first.y1 - second.y2,
        first.x2 - second.x1,
        first.y2 - second.y1
    );

    if (abs_i128(a2) > abs_i128(a1)) {
        first.swap_points();
        std::swap(a1, a2);
    }

    if (a1 < 0) {
        first.swap_points();
        second.swap_points();
    } else if (a1 == 0) {
        if (sprod_sign(first, second) > 0) {
            first.swap_points();
        }
        if (side_of(first, second.x1, second.y1) > 0 ||
            side_of(second, first.x1, first.y1) > 0) {
            first.swap_points();
            second.swap_points();
        }
    }
}

MarkerEdgeD to_double_edge(const MarkerEdgeI64& edge) noexcept {
    return MarkerEdgeD{
        MarkerPointD{static_cast<double>(edge.x1), static_cast<double>(edge.y1)},
        MarkerPointD{static_cast<double>(edge.x2), static_cast<double>(edge.y2)},
    };
}

void extend_edge(MarkerEdgeD& edge, double amount) noexcept {
    const double dx = edge.p2.x - edge.p1.x;
    const double dy = edge.p2.y - edge.p1.y;
    const double length = std::hypot(dx, dy);
    double ex = amount;
    double ey = 0.0;
    if (length > 0.0) {
        ex = dx * amount / length;
        ey = dy * amount / length;
    }
    edge.p1.x -= ex;
    edge.p1.y -= ey;
    edge.p2.x += ex;
    edge.p2.y += ey;
}

void shift_edge_left(MarkerEdgeD& edge, double amount) noexcept {
    const double dx = edge.p2.x - edge.p1.x;
    const double dy = edge.p2.y - edge.p1.y;
    const double length = std::hypot(dx, dy);
    if (length <= 0.0) {
        return;
    }

    const double shift_x = -dy * amount / length;
    const double shift_y = dx * amount / length;
    edge.p1.x += shift_x;
    edge.p1.y += shift_y;
    edge.p2.x += shift_x;
    edge.p2.y += shift_y;
}

bool round_double_to_int64(double value, int64_t& out) noexcept {
    constexpr double kInt64Min = static_cast<double>(std::numeric_limits<int64_t>::min());
    constexpr double kInt64Max = static_cast<double>(std::numeric_limits<int64_t>::max());
    if (!std::isfinite(value) || value < (kInt64Min - 0.5) || value > (kInt64Max + 0.5)) {
        return false;
    }
    out = static_cast<int64_t>(std::llround(value));
    return true;
}

bool point_is_collinear(const Clipper2Lib::Point64& a,
                        const Clipper2Lib::Point64& b,
                        const Clipper2Lib::Point64& c) noexcept {
    return cross_i64(b.x - a.x, b.y - a.y, c.x - b.x, c.y - b.y) == 0;
}

void compress_marker_path(Clipper2Lib::Path64& path) {
    if (path.size() >= 2u && path.front() == path.back()) {
        path.pop_back();
    }

    Clipper2Lib::Path64 deduped;
    deduped.reserve(path.size());
    for (const auto& point : path) {
        if (deduped.empty() || deduped.back() != point) {
            deduped.push_back(point);
        }
    }
    if (deduped.size() >= 2u && deduped.front() == deduped.back()) {
        deduped.pop_back();
    }
    path = std::move(deduped);

    bool changed = true;
    while (changed && path.size() >= 3u) {
        changed = false;
        for (size_t i = 0; i < path.size() && path.size() >= 3u; ) {
            const size_t prev = (i + path.size() - 1u) % path.size();
            const size_t next = (i + 1u) % path.size();
            if (path[i] == path[prev] ||
                path[i] == path[next] ||
                point_is_collinear(path[prev], path[i], path[next])) {
                path.erase(path.begin() + static_cast<ptrdiff_t>(i));
                changed = true;
                if (i >= path.size()) {
                    i = 0;
                }
                continue;
            }
            ++i;
        }
    }

    if (path.size() >= 2u && path.front() == path.back()) {
        path.pop_back();
    }
}

void rotate_marker_path_to_anchor(Clipper2Lib::Path64& path) {
    if (path.empty()) {
        return;
    }

    size_t anchor = 0;
    for (size_t i = 1; i < path.size(); ++i) {
        if (path[i].y < path[anchor].y ||
            (path[i].y == path[anchor].y && path[i].x < path[anchor].x)) {
            anchor = i;
        }
    }
    if (anchor != 0) {
        std::rotate(path.begin(), path.begin() + static_cast<ptrdiff_t>(anchor), path.end());
    }
}

__int128 signed_area2_exact(const Clipper2Lib::Path64& path) noexcept {
    if (path.size() < 3u) {
        return 0;
    }

    __int128 area2 = 0;
    for (size_t i = 0; i < path.size(); ++i) {
        const auto& a = path[i];
        const auto& b = path[(i + 1u) % path.size()];
        area2 += static_cast<__int128>(a.x) * static_cast<__int128>(b.y) -
                 static_cast<__int128>(a.y) * static_cast<__int128>(b.x);
    }
    return area2;
}

} // namespace

bool build_edge_pair_marker_polygon(const int32_t* source_a,
                                    size_t source_a_count,
                                    const int32_t* source_b,
                                    size_t source_b_count,
                                    const int32_t* pair_indices,
                                    int64_t enlargement_dbu,
                                    Clipper2Lib::Path64& out_path) {
    out_path.clear();
    if (source_a == nullptr || source_b == nullptr || pair_indices == nullptr) {
        return false;
    }

    const int32_t idx_a = pair_indices[0];
    const int32_t idx_b = pair_indices[1];
    if (idx_a < 0 || idx_b < 0 ||
        static_cast<size_t>(idx_a) >= source_a_count ||
        static_cast<size_t>(idx_b) >= source_b_count) {
        return false;
    }

    const int32_t* a = source_a + static_cast<size_t>(idx_a) * 4u;
    const int32_t* b = source_b + static_cast<size_t>(idx_b) * 4u;

    MarkerEdgeI64 first{
        static_cast<int64_t>(a[0]),
        static_cast<int64_t>(a[1]),
        static_cast<int64_t>(a[2]),
        static_cast<int64_t>(a[3]),
    };
    MarkerEdgeI64 second{
        static_cast<int64_t>(b[0]),
        static_cast<int64_t>(b[1]),
        static_cast<int64_t>(b[2]),
        static_cast<int64_t>(b[3]),
    };
    normalize_edge_pair(first, second);

    MarkerEdgeD e1 = to_double_edge(first);
    MarkerEdgeD e2 = to_double_edge(second);

    const bool first_degenerate = first.degenerate();
    const bool second_degenerate = second.degenerate();
    if (enlargement_dbu != 0) {
        const double amount = static_cast<double>(enlargement_dbu);

        if (!first_degenerate) {
            extend_edge(e1, amount);
        }
        if (!second_degenerate) {
            extend_edge(e2, amount);
        }

        if (first_degenerate && second_degenerate) {
            if (first.x1 == second.x1 && first.y1 == second.y1) {
                extend_edge(e1, amount);
                extend_edge(e2, amount);
                e2.swap_points();
            } else {
                e1 = MarkerEdgeD{
                    MarkerPointD{static_cast<double>(first.x1), static_cast<double>(first.y1)},
                    MarkerPointD{static_cast<double>(second.x1), static_cast<double>(second.y1)},
                };
                e2 = MarkerEdgeD{
                    MarkerPointD{static_cast<double>(second.x1), static_cast<double>(second.y1)},
                    MarkerPointD{static_cast<double>(first.x1), static_cast<double>(first.y1)},
                };
            }
        }

        shift_edge_left(e1, amount);
        shift_edge_left(e2, amount);
    }

    out_path.reserve(4u);
    int64_t x = 0;
    int64_t y = 0;
    if (!round_double_to_int64(e1.p1.x, x) || !round_double_to_int64(e1.p1.y, y)) {
        out_path.clear();
        return false;
    }
    out_path.push_back(Clipper2Lib::Point64(x, y));
    if (!round_double_to_int64(e1.p2.x, x) || !round_double_to_int64(e1.p2.y, y)) {
        out_path.clear();
        return false;
    }
    out_path.push_back(Clipper2Lib::Point64(x, y));
    if (!round_double_to_int64(e2.p1.x, x) || !round_double_to_int64(e2.p1.y, y)) {
        out_path.clear();
        return false;
    }
    out_path.push_back(Clipper2Lib::Point64(x, y));
    if (!round_double_to_int64(e2.p2.x, x) || !round_double_to_int64(e2.p2.y, y)) {
        out_path.clear();
        return false;
    }
    out_path.push_back(Clipper2Lib::Point64(x, y));

    compress_marker_path(out_path);
    if (out_path.size() < 3u) {
        out_path.clear();
        return false;
    }

    const __int128 area2 = signed_area2_exact(out_path);
    if (area2 == 0) {
        out_path.clear();
        return false;
    }
    if (area2 < 0) {
        std::reverse(out_path.begin(), out_path.end());
    }
    rotate_marker_path_to_anchor(out_path);
    return out_path.size() >= 3u;
}

} // namespace davinci::geometry
