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

#include "operations/edge_extended_operation.hpp"

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "geometry/clipper_topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr size_t kExtendedChunkEdges = 262144;
constexpr size_t kExtendedFlushPaths = 32768;
constexpr long double kJoinEps = 1e-18L;

using Point64 = Clipper2Lib::Point64;
using Path64 = Clipper2Lib::Path64;
using Paths64 = Clipper2Lib::Paths64;

struct Vec2 {
    long double x = 0.0L;
    long double y = 0.0L;
};

struct SegmentGeom {
    Point64 a;
    Point64 b;
    Vec2 tangent;
    Vec2 normal_left;
};

struct OutputBatch {
    Paths64 paths;
    std::vector<int32_t> parent_idx;
    std::vector<int32_t> owner_idx;

    void reserve(size_t n) {
        paths.reserve(n);
        parent_idx.reserve(n);
        owner_idx.reserve(n);
    }

    void clear() {
        paths.clear();
        parent_idx.clear();
        owner_idx.clear();
    }

    bool empty() const {
        return paths.empty();
    }
};

inline long double cross(const Vec2& a, const Vec2& b) {
    return (a.x * b.y) - (a.y * b.x);
}

inline long double dot(const Vec2& a, const Vec2& b) {
    return (a.x * b.x) + (a.y * b.y);
}

inline int64_t round_i64(long double value) {
    const long double min_v = static_cast<long double>(std::numeric_limits<int64_t>::min());
    const long double max_v = static_cast<long double>(std::numeric_limits<int64_t>::max());
    if (value < min_v) {
        return std::numeric_limits<int64_t>::min();
    }
    if (value > max_v) {
        return std::numeric_limits<int64_t>::max();
    }
    return static_cast<int64_t>(std::llround(value));
}

Point64 make_point(long double x, long double y) {
    return Point64(round_i64(x), round_i64(y));
}

void cleanup_polygon_path(Path64& path) {
    if (path.empty()) {
        return;
    }

    size_t write_idx = 1;
    for (size_t i = 1; i < path.size(); ++i) {
        if (path[i] != path[write_idx - 1]) {
            path[write_idx++] = path[i];
        }
    }
    path.resize(write_idx);

    if (path.size() > 1 && path.front() == path.back()) {
        path.pop_back();
    }
}

bool finalize_simple_polygon(Path64& path) {
    cleanup_polygon_path(path);
    if (path.size() < 3) {
        return false;
    }
    if (std::abs(Clipper2Lib::Area(path)) < 0.5) {
        return false;
    }
    if (!Clipper2Lib::IsPositive(path)) {
        std::reverse(path.begin(), path.end());
    }
    return true;
}

bool build_single_point_box(
    const Point64& p,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    Path64& out
) {
    const long double x0 = static_cast<long double>(p.x) - static_cast<long double>(begin_dbu);
    const long double x1 = static_cast<long double>(p.x) + static_cast<long double>(end_dbu);
    const long double y0 = static_cast<long double>(p.y) - static_cast<long double>(inside_dbu);
    const long double y1 = static_cast<long double>(p.y) + static_cast<long double>(outside_dbu);

    if (std::abs(x1 - x0) < 0.5L || std::abs(y1 - y0) < 0.5L) {
        return false;
    }

    out.clear();
    out.reserve(4);
    out.push_back(make_point(x0, y0));
    out.push_back(make_point(x1, y0));
    out.push_back(make_point(x1, y1));
    out.push_back(make_point(x0, y1));
    return finalize_simple_polygon(out);
}

bool build_axis_aligned_edge_quad(
    const Point64& p1,
    const Point64& p2,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    Path64& out
) {
    out.clear();
    out.reserve(4);

    if (p1.y == p2.y) {
        const long double y = static_cast<long double>(p1.y);
        const long double dir = (p2.x >= p1.x) ? 1.0L : -1.0L;
        const long double sx =
            static_cast<long double>(p1.x) - (static_cast<long double>(begin_dbu) * dir);
        const long double ex =
            static_cast<long double>(p2.x) + (static_cast<long double>(end_dbu) * dir);
        const long double outer_y = y + (static_cast<long double>(outside_dbu) * dir);
        const long double inner_y = y - (static_cast<long double>(inside_dbu) * dir);

        if (std::abs(ex - sx) < 0.5L || std::abs(outer_y - inner_y) < 0.5L) {
            return false;
        }

        out.push_back(make_point(sx, inner_y));
        out.push_back(make_point(ex, inner_y));
        out.push_back(make_point(ex, outer_y));
        out.push_back(make_point(sx, outer_y));
    } else if (p1.x == p2.x) {
        const long double x = static_cast<long double>(p1.x);
        const long double dir = (p2.y >= p1.y) ? 1.0L : -1.0L;
        const long double sy =
            static_cast<long double>(p1.y) - (static_cast<long double>(begin_dbu) * dir);
        const long double ey =
            static_cast<long double>(p2.y) + (static_cast<long double>(end_dbu) * dir);
        const long double outer_x = x - (static_cast<long double>(outside_dbu) * dir);
        const long double inner_x = x + (static_cast<long double>(inside_dbu) * dir);

        if (std::abs(ey - sy) < 0.5L || std::abs(outer_x - inner_x) < 0.5L) {
            return false;
        }

        out.push_back(make_point(inner_x, sy));
        out.push_back(make_point(inner_x, ey));
        out.push_back(make_point(outer_x, ey));
        out.push_back(make_point(outer_x, sy));
    } else {
        return false;
    }

    cleanup_polygon_path(out);
    return out.size() >= 3;
}

bool build_edge_quad(
    const Point64& p1,
    const Point64& p2,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    Path64& out
) {
    if (p1.x == p2.x || p1.y == p2.y) {
        return build_axis_aligned_edge_quad(
            p1, p2, begin_dbu, end_dbu, outside_dbu, inside_dbu, out
        );
    }

    const long double dx = static_cast<long double>(p2.x) - static_cast<long double>(p1.x);
    const long double dy = static_cast<long double>(p2.y) - static_cast<long double>(p1.y);
    const long double len = std::hypotl(dx, dy);
    if (len <= 0.0L) {
        return build_single_point_box(p1, begin_dbu, end_dbu, outside_dbu, inside_dbu, out);
    }

    const long double tx = dx / len;
    const long double ty = dy / len;
    const long double nx = -ty;
    const long double ny = tx;

    const long double sx = static_cast<long double>(p1.x) - (static_cast<long double>(begin_dbu) * tx);
    const long double sy = static_cast<long double>(p1.y) - (static_cast<long double>(begin_dbu) * ty);
    const long double ex = static_cast<long double>(p2.x) + (static_cast<long double>(end_dbu) * tx);
    const long double ey = static_cast<long double>(p2.y) + (static_cast<long double>(end_dbu) * ty);

    out.clear();
    out.reserve(4);
    out.push_back(make_point(sx + (static_cast<long double>(outside_dbu) * nx),
                             sy + (static_cast<long double>(outside_dbu) * ny)));
    out.push_back(make_point(ex + (static_cast<long double>(outside_dbu) * nx),
                             ey + (static_cast<long double>(outside_dbu) * ny)));
    out.push_back(make_point(ex - (static_cast<long double>(inside_dbu) * nx),
                             ey - (static_cast<long double>(inside_dbu) * ny)));
    out.push_back(make_point(sx - (static_cast<long double>(inside_dbu) * nx),
                             sy - (static_cast<long double>(inside_dbu) * ny)));
    return finalize_simple_polygon(out);
}

bool build_segment_geom(const Point64& a, const Point64& b, SegmentGeom& out) {
    const long double dx = static_cast<long double>(b.x) - static_cast<long double>(a.x);
    const long double dy = static_cast<long double>(b.y) - static_cast<long double>(a.y);
    const long double len = std::hypotl(dx, dy);
    if (len <= 0.0L) {
        return false;
    }
    out.a = a;
    out.b = b;
    out.tangent = Vec2{dx / len, dy / len};
    out.normal_left = Vec2{-out.tangent.y, out.tangent.x};
    return true;
}

Point64 intersect_offset_lines(
    const Point64& pivot,
    const SegmentGeom& prev,
    const SegmentGeom& next,
    long double dist
) {
    const Vec2 p{
        static_cast<long double>(pivot.x) + (dist * prev.normal_left.x),
        static_cast<long double>(pivot.y) + (dist * prev.normal_left.y)
    };
    const Vec2 q{
        static_cast<long double>(pivot.x) + (dist * next.normal_left.x),
        static_cast<long double>(pivot.y) + (dist * next.normal_left.y)
    };

    const long double denom = cross(prev.tangent, next.tangent);
    if (std::abs(denom) <= kJoinEps) {
        const long double dir_dot = dot(prev.tangent, next.tangent);
        if (dir_dot >= 0.0L) {
            return make_point(q.x, q.y);
        }
        return make_point(
            static_cast<long double>(pivot.x) + (dist * next.normal_left.x),
            static_cast<long double>(pivot.y) + (dist * next.normal_left.y)
        );
    }

    const Vec2 diff{q.x - p.x, q.y - p.y};
    const long double t = cross(diff, next.tangent) / denom;
    return make_point(p.x + (t * prev.tangent.x), p.y + (t * prev.tangent.y));
}

bool build_offset_polyline(
    const std::vector<Point64>& points,
    long double dist,
    long double begin_ext,
    long double end_ext,
    bool closed,
    Path64& out
) {
    out.clear();

    if (points.size() < 2) {
        return false;
    }

    const size_t seg_count = closed ? points.size() : (points.size() - 1);
    std::vector<SegmentGeom> segs;
    segs.reserve(seg_count);
    for (size_t i = 0; i < seg_count; ++i) {
        const Point64& a = points[i];
        const Point64& b = points[(i + 1) % points.size()];
        SegmentGeom seg;
        if (build_segment_geom(a, b, seg)) {
            segs.push_back(seg);
        }
    }
    if (segs.empty()) {
        return false;
    }

    if (!closed) {
        out.reserve(points.size());

        const auto& first = segs.front();
        out.push_back(make_point(
            static_cast<long double>(points.front().x) +
                (dist * first.normal_left.x) -
                (begin_ext * first.tangent.x),
            static_cast<long double>(points.front().y) +
                (dist * first.normal_left.y) -
                (begin_ext * first.tangent.y)
        ));

        for (size_t i = 1; i + 1 < points.size(); ++i) {
            const auto& prev = segs[i - 1];
            const auto& next = segs[i];
            out.push_back(intersect_offset_lines(points[i], prev, next, dist));
        }

        const auto& last = segs.back();
        out.push_back(make_point(
            static_cast<long double>(points.back().x) +
                (dist * last.normal_left.x) +
                (end_ext * last.tangent.x),
            static_cast<long double>(points.back().y) +
                (dist * last.normal_left.y) +
                (end_ext * last.tangent.y)
        ));
        cleanup_polygon_path(out);
        return out.size() >= 2;
    }

    out.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& prev = segs[(i + segs.size() - 1) % segs.size()];
        const auto& next = segs[i % segs.size()];
        out.push_back(intersect_offset_lines(points[i], prev, next, dist));
    }
    cleanup_polygon_path(out);
    return out.size() >= 3;
}

bool is_axis_aligned_rectangle(
    const std::vector<Point64>& points,
    int64_t& min_x,
    int64_t& min_y,
    int64_t& max_x,
    int64_t& max_y
) {
    if (points.size() != 4) {
        return false;
    }
    min_x = max_x = points[0].x;
    min_y = max_y = points[0].y;
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& a = points[i];
        const auto& b = points[(i + 1) % points.size()];
        if (a == b) {
            return false;
        }
        if (a.x != b.x && a.y != b.y) {
            return false;
        }
        min_x = std::min<int64_t>(min_x, a.x);
        min_y = std::min<int64_t>(min_y, a.y);
        max_x = std::max<int64_t>(max_x, a.x);
        max_y = std::max<int64_t>(max_y, a.y);
    }

    const int64_t span_x = max_x - min_x;
    const int64_t span_y = max_y - min_y;
    if (span_x <= 0 || span_y <= 0) {
        return false;
    }

    const long double bbox_area = static_cast<long double>(span_x) * static_cast<long double>(span_y);
    const long double poly_area = std::abs(Clipper2Lib::Area(Path64(points.begin(), points.end())));
    return std::abs(poly_area - bbox_area) < 0.5L;
}

Path64 build_box_path(int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
    Path64 path;
    path.reserve(4);
    path.push_back(Point64(min_x, min_y));
    path.push_back(Point64(max_x, min_y));
    path.push_back(Point64(max_x, max_y));
    path.push_back(Point64(min_x, max_y));
    return path;
}

void flush_batch(davinci::api::PolygonSet& out, OutputBatch& batch) {
    if (batch.empty()) {
        return;
    }
    out.append_paths(batch.paths, &batch.parent_idx, &batch.owner_idx);
    batch.clear();
}

void add_simple_path(OutputBatch& batch, Path64&& path) {
    const int32_t local_idx = static_cast<int32_t>(batch.paths.size());
    batch.paths.push_back(std::move(path));
    batch.parent_idx.push_back(-1);
    batch.owner_idx.push_back(local_idx);
}

void append_batch(OutputBatch& dst, OutputBatch& src) {
    if (src.paths.empty()) {
        return;
    }

    const int32_t base_idx = static_cast<int32_t>(dst.paths.size());
    dst.paths.reserve(dst.paths.size() + src.paths.size());
    dst.parent_idx.reserve(dst.parent_idx.size() + src.parent_idx.size());
    dst.owner_idx.reserve(dst.owner_idx.size() + src.owner_idx.size());

    for (size_t i = 0; i < src.paths.size(); ++i) {
        dst.paths.push_back(std::move(src.paths[i]));
        const int32_t parent = (i < src.parent_idx.size()) ? src.parent_idx[i] : -1;
        const int32_t owner = (i < src.owner_idx.size()) ? src.owner_idx[i] : static_cast<int32_t>(i);
        dst.parent_idx.push_back(parent < 0 ? -1 : (base_idx + parent));
        dst.owner_idx.push_back(base_idx + owner);
    }
    src.clear();
}

void add_ring_paths(OutputBatch& batch, Path64&& a, Path64&& b) {
    double area_a = std::abs(Clipper2Lib::Area(a));
    double area_b = std::abs(Clipper2Lib::Area(b));
    if (area_a < area_b) {
        std::swap(a, b);
        std::swap(area_a, area_b);
    }
    if (area_a < 0.5 || area_b < 0.5) {
        if (finalize_simple_polygon(a)) {
            add_simple_path(batch, std::move(a));
        }
        return;
    }

    if (!Clipper2Lib::IsPositive(a)) {
        std::reverse(a.begin(), a.end());
    }
    if (Clipper2Lib::IsPositive(b)) {
        std::reverse(b.begin(), b.end());
    }

    const int32_t outer_idx = static_cast<int32_t>(batch.paths.size());
    batch.paths.push_back(std::move(a));
    batch.parent_idx.push_back(-1);
    batch.owner_idx.push_back(outer_idx);

    batch.paths.push_back(std::move(b));
    batch.parent_idx.push_back(outer_idx);
    batch.owner_idx.push_back(outer_idx);
}

void add_layer_paths(OutputBatch& batch, davinci::geometry::LayerPolygons&& layer) {
    const int32_t base_idx = static_cast<int32_t>(batch.paths.size());
    for (size_t i = 0; i < layer.paths.size(); ++i) {
        batch.paths.push_back(std::move(layer.paths[i]));
        const int32_t parent = (i < layer.parent_idx.size()) ? layer.parent_idx[i] : -1;
        const int32_t owner = (i < layer.owner_idx.size()) ? layer.owner_idx[i] : static_cast<int32_t>(i);
        batch.parent_idx.push_back(parent < 0 ? -1 : (base_idx + parent));
        batch.owner_idx.push_back(base_idx + owner);
    }
}

void emit_joined_chain_union_fallback(
    const std::vector<Point64>& points,
    bool closed,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    OutputBatch& batch
) {
    const size_t edge_count = closed ? points.size() : (points.size() - 1);
    Paths64 quads;
    quads.reserve(edge_count);
    for (size_t i = 0; i < edge_count; ++i) {
        const double edge_begin = (!closed && i == 0) ? begin_dbu : 0.0;
        const double edge_end = (!closed && (i + 1) == edge_count) ? end_dbu : 0.0;
        Path64 quad;
        if (!build_edge_quad(
                points[i],
                points[(i + 1) % points.size()],
                edge_begin,
                edge_end,
                outside_dbu,
                inside_dbu,
                quad)) {
            continue;
        }
        quads.push_back(std::move(quad));
    }
    if (quads.empty()) {
        return;
    }
    if (quads.size() == 1) {
        add_simple_path(batch, std::move(quads.front()));
        return;
    }

    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(quads);

    davinci::geometry::LayerPolygons union_layer;
    union_layer.layer_key = 0;
    if (!davinci::geometry::execute_clipper64_with_topology(
            clipper,
            Clipper2Lib::ClipType::Union,
            Clipper2Lib::FillRule::NonZero,
            union_layer)) {
        throw std::runtime_error("extended joined union fallback failed");
    }
    add_layer_paths(batch, std::move(union_layer));
}

void emit_extended_chain(
    const std::vector<Point64>& raw_points,
    bool closed,
    bool normalize_clockwise,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    OutputBatch& batch
) {
    std::vector<Point64> points = raw_points;
    if (points.size() < 2) {
        return;
    }
    if (closed && points.size() > 1 && points.front() == points.back()) {
        points.pop_back();
    }
    if (points.size() < 2) {
        return;
    }
    if (normalize_clockwise) {
        std::reverse(points.begin(), points.end());
    }
    if (!closed && points.size() == 2) {
        Path64 quad;
        if (build_edge_quad(
                points[0],
                points[1],
                begin_dbu,
                end_dbu,
                outside_dbu,
                inside_dbu,
                quad)) {
            add_simple_path(batch, std::move(quad));
        }
        return;
    }

    if (closed) {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        if (is_axis_aligned_rectangle(points, min_x, min_y, max_x, max_y)) {
            Path64 outer = build_box_path(
                round_i64(static_cast<long double>(min_x) - static_cast<long double>(outside_dbu)),
                round_i64(static_cast<long double>(min_y) - static_cast<long double>(outside_dbu)),
                round_i64(static_cast<long double>(max_x) + static_cast<long double>(outside_dbu)),
                round_i64(static_cast<long double>(max_y) + static_cast<long double>(outside_dbu))
            );
            if (!finalize_simple_polygon(outer)) {
                return;
            }

            const long double inner_min_x = static_cast<long double>(min_x) + static_cast<long double>(inside_dbu);
            const long double inner_min_y = static_cast<long double>(min_y) + static_cast<long double>(inside_dbu);
            const long double inner_max_x = static_cast<long double>(max_x) - static_cast<long double>(inside_dbu);
            const long double inner_max_y = static_cast<long double>(max_y) - static_cast<long double>(inside_dbu);

            if (inner_max_x - inner_min_x < 0.5L || inner_max_y - inner_min_y < 0.5L) {
                add_simple_path(batch, std::move(outer));
                return;
            }

            Path64 inner = build_box_path(
                round_i64(inner_min_x),
                round_i64(inner_min_y),
                round_i64(inner_max_x),
                round_i64(inner_max_y)
            );
            if (!finalize_simple_polygon(inner)) {
                add_simple_path(batch, std::move(outer));
                return;
            }
            add_ring_paths(batch, std::move(outer), std::move(inner));
            return;
        }
    }

    Path64 outer;
    Path64 inner;
    const long double begin_ext = closed ? 0.0L : static_cast<long double>(begin_dbu);
    const long double end_ext = closed ? 0.0L : static_cast<long double>(end_dbu);
    if (!build_offset_polyline(points, static_cast<long double>(outside_dbu), begin_ext, end_ext, closed, outer)) {
        return;
    }
    if (!build_offset_polyline(points, -static_cast<long double>(inside_dbu), begin_ext, end_ext, closed, inner)) {
        return;
    }

    if (closed) {
        cleanup_polygon_path(outer);
        cleanup_polygon_path(inner);
        if (outer.size() >= 3 && inner.size() >= 3) {
            bool inner_nested = true;
            for (const auto& pt : inner) {
                if (Clipper2Lib::PointInPolygon(pt, outer) != Clipper2Lib::PointInPolygonResult::IsInside) {
                    inner_nested = false;
                    break;
                }
            }
            if (inner_nested) {
                add_ring_paths(batch, std::move(outer), std::move(inner));
            } else {
                emit_joined_chain_union_fallback(points, true, 0.0, 0.0, outside_dbu, inside_dbu, batch);
            }
        }
        return;
    }

    Path64 poly;
    poly.reserve(outer.size() + inner.size());
    for (const auto& pt : outer) {
        poly.push_back(pt);
    }
    for (auto it = inner.rbegin(); it != inner.rend(); ++it) {
        poly.push_back(*it);
    }
    if (finalize_simple_polygon(poly)) {
        add_simple_path(batch, std::move(poly));
    }
}

void stream_unjoined_extended(
    davinci::api::EdgeSet& source,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    davinci::api::PolygonSet& out
) {
    std::ifstream edge_in(source.path(), std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("extended failed to open edge cache for reading");
    }

    const bool has_poly_ids = source.has_poly_ids();
    std::ifstream ids_in;
    if (has_poly_ids) {
        ids_in.open(source.poly_ids_path(), std::ios::binary);
        if (!ids_in) {
            throw std::runtime_error("extended failed to open polygon-id cache for reading");
        }
    }

    std::vector<int32_t> coords(kExtendedChunkEdges * 4u, 0);
    std::vector<int32_t> ids(kExtendedChunkEdges, -1);
    const std::streamsize chunk_bytes =
        static_cast<std::streamsize>(coords.size() * sizeof(int32_t));
    const std::streamsize record_bytes =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    OutputBatch batch;
    batch.reserve(kExtendedFlushPaths);

    std::vector<std::pair<Point64, Point64>> chain_edges;
    chain_edges.reserve(64);
    int32_t chain_poly_id = -1;

    while (edge_in) {
        edge_in.read(reinterpret_cast<char*>(coords.data()), chunk_bytes);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }
        if ((read_bytes % record_bytes) != 0) {
            throw std::runtime_error("extended encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / record_bytes);
        if (has_poly_ids) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            ids_in.read(reinterpret_cast<char*>(ids.data()), ids_bytes);
            if (ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("extended encountered truncated polygon-id cache");
            }
        }

        if (has_poly_ids) {
            auto flush_chain = [&]() {
                if (chain_edges.empty()) {
                    chain_poly_id = -1;
                    return;
                }

                // Always reverse polygon-derived edges (davinci CCW → CW
                // for build_edge_quad's right-side-inside convention).
                for (const auto& edge : chain_edges) {
                    Path64 path;
                    const Point64& p1 = edge.second;
                    const Point64& p2 = edge.first;
                    if (!build_edge_quad(p1, p2, begin_dbu, end_dbu, outside_dbu, inside_dbu, path)) {
                        continue;
                    }
                    add_simple_path(batch, std::move(path));
                }
                if (batch.paths.size() >= kExtendedFlushPaths) {
                    flush_batch(out, batch);
                }
                chain_edges.clear();
                chain_poly_id = -1;
            };

            for (size_t i = 0; i < edges_read; ++i) {
                const size_t off = i * 4u;
                const Point64 p1(coords[off], coords[off + 1u]);
                const Point64 p2(coords[off + 2u], coords[off + 3u]);
                const int32_t poly_id = ids[i];

                if (p1 == p2) {
                    flush_chain();
                    Path64 path;
                    if (build_single_point_box(
                            p1,
                            begin_dbu,
                            end_dbu,
                            outside_dbu,
                            inside_dbu,
                            path)) {
                        add_simple_path(batch, std::move(path));
                    }
                    continue;
                }

                if (chain_edges.empty()) {
                    chain_edges.emplace_back(p1, p2);
                    chain_poly_id = poly_id;
                    continue;
                }

                if (poly_id != chain_poly_id || chain_edges.back().second != p1) {
                    flush_chain();
                    chain_edges.emplace_back(p1, p2);
                    chain_poly_id = poly_id;
                    continue;
                }

                chain_edges.emplace_back(p1, p2);
                if (chain_edges.size() >= 3 && chain_edges.back().second == chain_edges.front().first) {
                    flush_chain();
                }
            }
            continue;
        }

#ifdef _OPENMP
        const int num_threads =
            (edges_read >= 32768u) ? std::max(1, omp_get_max_threads()) : 1;
#else
        const int num_threads = 1;
#endif
        std::vector<OutputBatch> thread_batches(static_cast<size_t>(num_threads));
        const size_t reserve_per_thread =
            std::max<size_t>(256u, (edges_read / static_cast<size_t>(num_threads)) + 16u);
        for (auto& thread_batch : thread_batches) {
            thread_batch.reserve(reserve_per_thread);
        }

#pragma omp parallel if(num_threads > 1) num_threads(num_threads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            auto& thread_batch = thread_batches[static_cast<size_t>(tid)];

#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(edges_read); ++i) {
                const size_t off = static_cast<size_t>(i) * 4u;
                const Point64 p1(coords[off], coords[off + 1u]);
                const Point64 p2(coords[off + 2u], coords[off + 3u]);

                Path64 path;
                const bool ok = (p1 == p2)
                    ? build_single_point_box(p1, begin_dbu, end_dbu, outside_dbu, inside_dbu, path)
                    : build_edge_quad(p1, p2, begin_dbu, end_dbu, outside_dbu, inside_dbu, path);
                if (!ok) {
                    continue;
                }
                add_simple_path(thread_batch, std::move(path));
            }
        }

        for (auto& thread_batch : thread_batches) {
            append_batch(batch, thread_batch);
            if (batch.paths.size() >= kExtendedFlushPaths) {
                flush_batch(out, batch);
            }
        }
    }
    if (has_poly_ids) {
        if (!chain_edges.empty()) {
            for (const auto& edge : chain_edges) {
                Path64 path;
                const Point64& p1 = edge.second;
                const Point64& p2 = edge.first;
                if (!build_edge_quad(p1, p2, begin_dbu, end_dbu, outside_dbu, inside_dbu, path)) {
                    continue;
                }
                add_simple_path(batch, std::move(path));
            }
        }
    }
    flush_batch(out, batch);
}

void stream_joined_extended(
    davinci::api::EdgeSet& source,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    davinci::api::PolygonSet& out
) {
    std::ifstream edge_in(source.path(), std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("extended failed to open edge cache for reading");
    }

    const bool has_poly_ids = source.has_poly_ids();
    std::ifstream ids_in;
    if (has_poly_ids) {
        ids_in.open(source.poly_ids_path(), std::ios::binary);
        if (!ids_in) {
            throw std::runtime_error("extended failed to open polygon-id cache for reading");
        }
    }

    std::vector<int32_t> coords(kExtendedChunkEdges * 4u, 0);
    std::vector<int32_t> ids(kExtendedChunkEdges, -1);
    const std::streamsize coord_chunk_bytes =
        static_cast<std::streamsize>(coords.size() * sizeof(int32_t));
    const std::streamsize record_bytes =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    OutputBatch batch;
    batch.reserve(kExtendedFlushPaths);

    std::vector<Point64> chain_points;
    chain_points.reserve(64);
    int32_t chain_poly_id = -1;

    auto flush_chain = [&]() {
        if (chain_points.size() >= 2) {
            const bool closed =
                chain_points.size() >= 3 &&
                chain_points.front() == chain_points.back();
            emit_extended_chain(
                chain_points,
                closed,
                has_poly_ids,
                begin_dbu,
                end_dbu,
                outside_dbu,
                inside_dbu,
                batch
            );
            if (batch.paths.size() >= kExtendedFlushPaths) {
                flush_batch(out, batch);
            }
        }
        chain_points.clear();
        chain_poly_id = -1;
    };

    while (edge_in) {
        edge_in.read(reinterpret_cast<char*>(coords.data()), coord_chunk_bytes);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }
        if ((read_bytes % record_bytes) != 0) {
            throw std::runtime_error("extended encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / record_bytes);
        if (has_poly_ids) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            ids_in.read(reinterpret_cast<char*>(ids.data()), ids_bytes);
            if (ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("extended encountered truncated polygon-id cache");
            }
        }

        for (size_t i = 0; i < edges_read; ++i) {
            const size_t off = i * 4u;
            const Point64 p1(coords[off], coords[off + 1u]);
            const Point64 p2(coords[off + 2u], coords[off + 3u]);
            const int32_t poly_id = has_poly_ids ? ids[i] : -1;

            if (p1 == p2) {
                flush_chain();
                Path64 path;
                if (build_single_point_box(p1, begin_dbu, end_dbu, outside_dbu, inside_dbu, path)) {
                    add_simple_path(batch, std::move(path));
                }
                continue;
            }

            if (chain_points.empty()) {
                chain_points.push_back(p1);
                chain_points.push_back(p2);
                chain_poly_id = poly_id;
                continue;
            }

            if ((has_poly_ids && poly_id != chain_poly_id) || chain_points.back() != p1) {
                flush_chain();
                chain_points.push_back(p1);
                chain_points.push_back(p2);
                chain_poly_id = poly_id;
                continue;
            }

            chain_points.push_back(p2);
            if (chain_points.size() >= 4 && chain_points.back() == chain_points.front()) {
                flush_chain();
            }
        }
    }

    flush_chain();
    flush_batch(out, batch);
}

}  // namespace

namespace davinci::operations {

std::unique_ptr<api::PolygonSet> build_extended_polygons(
    api::EdgeSet& source,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    bool joined
) {
    source.finalize_writes();

    auto out = std::make_unique<api::PolygonSet>(source.layer_key());
    if (source.size() == 0) {
        return out;
    }

    out->begin_streaming();
    if (joined) {
        stream_joined_extended(source, begin_dbu, end_dbu, outside_dbu, inside_dbu, *out);
    } else {
        stream_unjoined_extended(source, begin_dbu, end_dbu, outside_dbu, inside_dbu, *out);
    }
    out->end_streaming();
    return out;
}

}  // namespace davinci::operations
