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

#include "geometry/oasis_polygon_processor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "geometry/path_stroke.hpp"
#include "io/parsers/oasis_substrate.hpp"

using davinci::common::BBox;
using davinci::common::Transform;
using davinci::io::parsers::oasis::CellDescriptor;
using davinci::io::parsers::oasis::GeometryRecord;
using davinci::io::parsers::oasis::IndexedRecordKind;
using davinci::io::parsers::oasis::OasisByteReader;
using davinci::io::parsers::oasis::OasisLayoutIndex;
using davinci::io::parsers::oasis::PointListDescriptor;
using davinci::io::parsers::oasis::RawSpan;
using davinci::io::parsers::oasis::RepetitionDescriptor;
using davinci::io::parsers::oasis::RepetitionKind;
using davinci::io::parsers::oasis::kInvalidIndex;

namespace davinci::geometry {

namespace {

// SEVEN FILE-LOCAL HELPERS WERE REMOVED HERE on 2026-08-23:
// layer_key_matches_filter, transform_vector, compose_transform,
// transform_bbox, geometry_base_bbox, circle_segment_count and
// should_keep_polygon. Every one sat in the anonymous namespace with
// exactly one mention in the file -- its own definition -- and the
// compiler had been saying so on every build: `defined but not used`,
// six warnings that nothing was reading. gcov put this file at 46%,
// the worst in the tree, and roughly a fifth of that was these.
//
// transform_vector was the exception worth noting: it HAD a caller,
// compose_transform, which was itself dead. Dead code keeps dead code
// alive, which is why the audit has to follow the chain rather than
// trust a single reference count.

struct LayerSubjectBuffer {
    common::Rings paths;
    std::vector<uint8_t> precise_union_flags;
};

static thread_local std::unordered_map<uint32_t, LayerSubjectBuffer> tls_oasis_layer_paths;

using CommonPoint = davinci::common::Point;

constexpr double kPi = 3.14159265358979323846;
constexpr int kStrokePrecision = 4;

enum class Direction : uint8_t {
    E = 0,
    N = 1,
    W = 2,
    S = 3,
    NE = 4,
    NW = 5,
    SW = 6,
    SE = 7,
};

// A bbox-only precursor lived here: make_layer_key_checked,
// shifted_bbox, expanded_bbox, bbox_from_rectangle,
// bbox_from_trapezoid and bbox_from_ctrapezoid. All six were
// file-local with no caller in the file, which for an anonymous
// namespace means no caller anywhere. They computed the extent of a
// shape without building it -- bbox_from_ctrapezoid duplicated the
// whole 26-case type table that make_ctrapezoid_path below also
// carries. The processor decodes to a common::Ring and takes the
// extent from the ring, so the second table could only ever have
// drifted out of step with the first.

// Preserve integer isometries exactly, rejecting out-of-range integer results.
[[nodiscard]] common::Point transform_point(int64_t x, int64_t y, const Transform& t) {
    if (t.magnification == 1.0 &&
        ((std::abs(t.m_cos) == 1.0 && t.m_sin == 0.0) ||
         (t.m_cos == 0.0 && std::abs(t.m_sin) == 1.0))) {
        const __int128 yy = t.x_reflection ? -static_cast<__int128>(y) : y;
        const __int128 xx = static_cast<__int128>(x) * static_cast<int>(t.m_cos) -
                            yy * static_cast<int>(t.m_sin) + t.offset_x;
        const __int128 ry = static_cast<__int128>(x) * static_cast<int>(t.m_sin) +
                            yy * static_cast<int>(t.m_cos) + t.offset_y;
        if (xx < INT64_MIN || xx > INT64_MAX || ry < INT64_MIN || ry > INT64_MAX) {
            throw std::overflow_error("oasis transform: coordinate out of range");
        }
        return {static_cast<int64_t>(xx), static_cast<int64_t>(ry)};
    }
    const double dx = static_cast<double>(x) * t.magnification;
    double dy = static_cast<double>(y) * t.magnification;
    if (t.x_reflection) dy = -dy;

    // Rotation and magnification are floating point under R5; the coordinate
    // they produce is rounded to nearest exactly once (R4) and the integer
    // translation is then added exactly.
    return common::Point{
        static_cast<int64_t>(std::llround(dx * t.m_cos - dy * t.m_sin)) + t.offset_x,
        static_cast<int64_t>(std::llround(dx * t.m_sin + dy * t.m_cos)) + t.offset_y
    };
}

[[nodiscard]] common::Point transform_point(double x, double y, const Transform& t) {
    const double dx = x * t.magnification;
    double dy = y * t.magnification;
    if (t.x_reflection) dy = -dy;

    return common::Point{
        static_cast<int64_t>(std::llround(dx * t.m_cos - dy * t.m_sin)) + t.offset_x,
        static_cast<int64_t>(std::llround(dx * t.m_sin + dy * t.m_cos)) + t.offset_y
    };
}

// The full expansion (every copy, base first) is the index's
// for_each_repetition_offset, shared with the label reader.
using davinci::io::parsers::oasis::for_each_repetition_offset;

// Windowed variant of for_each_repetition_offset for tile-bounded work: only
// yields lattice instances whose world offset can land inside the acceptance
// window, instead of scanning the whole array once per covered tile. The
// window is inclusive, in world-offset space, and must already account for
// the instance bbox extent. `linear` supplies the linear map from local
// repetition offsets to world offsets (its translation is ignored). Yielded
// instances are candidates only — callers keep their exact per-instance bbox
// test, so the window may be conservative. Non-lattice kinds fall back to the
// full scan.
template <typename Fn>
void for_each_repetition_offset_in_window(const OasisLayoutIndex& index,
                                          const RepetitionDescriptor* repetition,
                                          const Transform& linear,
                                          double window_min_x,
                                          double window_max_x,
                                          double window_min_y,
                                          double window_max_y,
                                          Fn&& fn) {
    if (repetition == nullptr ||
        (repetition->kind != RepetitionKind::Rectangular &&
         repetition->kind != RepetitionKind::Regular)) {
        for_each_repetition_offset(index, repetition, std::forward<Fn>(fn));
        return;
    }

    fn(CommonPoint {0, 0});

    int64_t a_x = 0;
    int64_t a_y = 0;
    int64_t b_x = 0;
    int64_t b_y = 0;
    if (repetition->kind == RepetitionKind::Rectangular) {
        a_x = repetition->spacing_x;
        b_y = repetition->spacing_y;
    } else {
        a_x = repetition->v1_x;
        a_y = repetition->v1_y;
        b_x = repetition->v2_x;
        b_y = repetition->v2_y;
    }

    // World-space lattice steps. Per-instance offsets in the callers are
    // llround()ed, so pad the window instead of trusting exact doubles.
    const auto linear_map = [&](double x, double y) -> std::pair<double, double> {
        double dx = x * linear.magnification;
        double dy = y * linear.magnification;
        if (linear.x_reflection) dy = -dy;
        return {dx * linear.m_cos - dy * linear.m_sin, dx * linear.m_sin + dy * linear.m_cos};
    };
    const auto [step_a_x, step_a_y] = linear_map(static_cast<double>(a_x), static_cast<double>(a_y));
    const auto [step_b_x, step_b_y] = linear_map(static_cast<double>(b_x), static_cast<double>(b_y));

    constexpr double kWindowPad = 32.0;
    window_min_x -= kWindowPad;
    window_max_x += kWindowPad;
    window_min_y -= kWindowPad;
    window_max_y += kWindowPad;
    if (window_min_x > window_max_x || window_min_y > window_max_y) {
        return;
    }

    // Clamp of "base + t*step ∈ [lo, hi]" onto [t_lo, t_hi]. Returns false
    // when no t can satisfy the axis.
    const auto intersect_axis =
        [](double base, double step, double lo, double hi, double& t_lo, double& t_hi) -> bool {
        if (std::abs(step) < 1e-9) {
            return base >= lo && base <= hi;
        }
        double t0 = (lo - base) / step;
        double t1 = (hi - base) / step;
        if (t0 > t1) std::swap(t0, t1);
        t_lo = std::max(t_lo, t0);
        t_hi = std::min(t_hi, t1);
        return t_lo <= t_hi;
    };

    // Iterate the smaller dimension as the outer loop.
    const bool a_outer = repetition->columns <= repetition->rows;
    const uint64_t outer_n = a_outer ? repetition->columns : repetition->rows;
    const uint64_t inner_n = a_outer ? repetition->rows : repetition->columns;
    const double out_x = a_outer ? step_a_x : step_b_x;
    const double out_y = a_outer ? step_a_y : step_b_y;
    const double in_x = a_outer ? step_b_x : step_a_x;
    const double in_y = a_outer ? step_b_y : step_a_y;

    // Outer candidate range: some inner index must be able to reach the
    // window, so widen it by the inner span before solving for the outer.
    const double inner_last = inner_n > 0 ? static_cast<double>(inner_n - 1) : 0.0;
    const double inner_span_min_x = std::min(0.0, in_x * inner_last);
    const double inner_span_max_x = std::max(0.0, in_x * inner_last);
    const double inner_span_min_y = std::min(0.0, in_y * inner_last);
    const double inner_span_max_y = std::max(0.0, in_y * inner_last);

    double o_lo = 0.0;
    double o_hi = outer_n > 0 ? static_cast<double>(outer_n - 1) : 0.0;
    if (!intersect_axis(0.0, out_x, window_min_x - inner_span_max_x,
                        window_max_x - inner_span_min_x, o_lo, o_hi) ||
        !intersect_axis(0.0, out_y, window_min_y - inner_span_max_y,
                        window_max_y - inner_span_min_y, o_lo, o_hi)) {
        return;
    }

    const int64_t outer_first = std::max<int64_t>(0, static_cast<int64_t>(std::floor(o_lo)));
    const int64_t outer_last =
        std::min<int64_t>(static_cast<int64_t>(outer_n) - 1, static_cast<int64_t>(std::ceil(o_hi)));

    for (int64_t o = outer_first; o <= outer_last; ++o) {
        double i_lo = 0.0;
        double i_hi = inner_n > 0 ? static_cast<double>(inner_n - 1) : 0.0;
        const double base_x = static_cast<double>(o) * out_x;
        const double base_y = static_cast<double>(o) * out_y;
        if (!intersect_axis(base_x, in_x, window_min_x, window_max_x, i_lo, i_hi) ||
            !intersect_axis(base_y, in_y, window_min_y, window_max_y, i_lo, i_hi)) {
            continue;
        }
        const int64_t inner_first = std::max<int64_t>(0, static_cast<int64_t>(std::floor(i_lo)));
        const int64_t inner_last_idx =
            std::min<int64_t>(static_cast<int64_t>(inner_n) - 1,
                              static_cast<int64_t>(std::ceil(i_hi)));
        for (int64_t i = inner_first; i <= inner_last_idx; ++i) {
            const int64_t c = a_outer ? o : i;
            const int64_t r = a_outer ? i : o;
            if (c == 0 && r == 0) continue;
            fn(CommonPoint {c * a_x + r * b_x, c * a_y + r * b_y});
        }
    }
}

[[nodiscard]] std::pair<int64_t, int64_t> read_2delta_pair(OasisByteReader& reader) {
    const auto [bits, value] = davinci::io::parsers::oasis::read_int_internal(reader, 2);
    switch (static_cast<Direction>(bits)) {
        case Direction::E: return {value, 0};
        case Direction::N: return {0, value};
        case Direction::W: return {-value, 0};
        case Direction::S: return {0, -value};
        default: return {0, 0};
    }
}

[[nodiscard]] std::pair<int64_t, int64_t> read_3delta_pair(OasisByteReader& reader) {
    const auto [bits, value] = davinci::io::parsers::oasis::read_int_internal(reader, 3);
    switch (static_cast<Direction>(bits)) {
        case Direction::E: return {value, 0};
        case Direction::N: return {0, value};
        case Direction::W: return {-value, 0};
        case Direction::S: return {0, -value};
        case Direction::NE: return {value, value};
        case Direction::NW: return {-value, value};
        case Direction::SW: return {-value, -value};
        case Direction::SE: return {value, -value};
    }
    return {0, 0};
}

[[nodiscard]] std::pair<int64_t, int64_t> read_gdelta_pair(OasisByteReader& reader) {
    const uint8_t first = reader.peek_byte();
    if ((first & 0x01u) == 0u) {
        const auto [bits, value] = davinci::io::parsers::oasis::read_int_internal(reader, 4);
        switch (static_cast<Direction>(bits >> 1)) {
            case Direction::E: return {value, 0};
            case Direction::N: return {0, value};
            case Direction::W: return {-value, 0};
            case Direction::S: return {0, -value};
            case Direction::NE: return {value, value};
            case Direction::NW: return {-value, value};
            case Direction::SW: return {-value, -value};
            case Direction::SE: return {value, -value};
        }
    }

    auto [x_bits, x] = davinci::io::parsers::oasis::read_int_internal(reader, 2);
    auto [y_bits, y] = davinci::io::parsers::oasis::read_int_internal(reader, 1);
    if ((x_bits & 0x02u) != 0u) x = -x;
    if ((y_bits & 0x01u) != 0u) y = -y;
    return {x, y};
}

void compact_path(common::Ring& path, bool closed) {
    if (path.empty()) {
        return;
    }

    common::Ring compacted;
    compacted.reserve(path.size());
    compacted.push_back(path.front());
    for (size_t i = 1; i < path.size(); ++i) {
        if (path[i] != compacted.back()) {
            compacted.push_back(path[i]);
        }
    }

    if (closed && compacted.size() > 1 && compacted.front() == compacted.back()) {
        compacted.pop_back();
    }
    path.swap(compacted);
}

common::Ring decode_point_list(const OasisLayoutIndex& index,
                         const PointListDescriptor& descriptor,
                         int64_t origin_x,
                         int64_t origin_y,
                         const Transform& transform) {
    common::Ring path;
    path.reserve(static_cast<size_t>(descriptor.point_count));
    path.push_back(transform_point(origin_x, origin_y, transform));

    if (descriptor.span.empty()) {
        return path;
    }

    OasisByteReader reader(index.byte_store, descriptor.span);
    const uint8_t list_type = reader.read_byte();
    const uint64_t count = davinci::io::parsers::oasis::read_unsigned(reader);

    int64_t current_x = origin_x;
    int64_t current_y = origin_y;
    int64_t running_dx = 0;
    int64_t running_dy = 0;

    switch (list_type) {
        case 0:
        case 1: {
            const int64_t initial_x = origin_x;
            const int64_t initial_y = origin_y;
            bool horizontal = (list_type == 0);
            for (uint64_t i = 0; i < count; ++i) {
                const int64_t delta = davinci::io::parsers::oasis::read_integer(reader);
                if (horizontal) {
                    current_x += delta;
                } else {
                    current_y += delta;
                }
                path.push_back(transform_point(current_x, current_y, transform));
                horizontal = !horizontal;
            }
            if (descriptor.closed) {
                if (horizontal) {
                    current_x = initial_x;
                } else {
                    current_y = initial_y;
                }
                path.push_back(transform_point(current_x, current_y, transform));
            }
        } break;
        case 2:
            for (uint64_t i = 0; i < count; ++i) {
                const auto [dx, dy] = read_2delta_pair(reader);
                current_x += dx;
                current_y += dy;
                path.push_back(transform_point(current_x, current_y, transform));
            }
            break;
        case 3:
            for (uint64_t i = 0; i < count; ++i) {
                const auto [dx, dy] = read_3delta_pair(reader);
                current_x += dx;
                current_y += dy;
                path.push_back(transform_point(current_x, current_y, transform));
            }
            break;
        case 4:
            for (uint64_t i = 0; i < count; ++i) {
                const auto [dx, dy] = read_gdelta_pair(reader);
                current_x += dx;
                current_y += dy;
                path.push_back(transform_point(current_x, current_y, transform));
            }
            break;
        case 5:
            for (uint64_t i = 0; i < count; ++i) {
                const auto [dx, dy] = read_gdelta_pair(reader);
                running_dx += dx;
                running_dy += dy;
                current_x += running_dx;
                current_y += running_dy;
                path.push_back(transform_point(current_x, current_y, transform));
            }
            break;
        default:
            throw std::runtime_error("oasis polygon processor: unsupported point-list encoding");
    }

    return path;
}

common::Ring make_rectangle_path(const GeometryRecord& geometry, const Transform& transform) {
    common::Ring path;
    path.reserve(4);
    path.push_back(transform_point(geometry.origin_x, geometry.origin_y, transform));
    path.push_back(transform_point(geometry.origin_x + geometry.dim_x, geometry.origin_y, transform));
    path.push_back(transform_point(
        geometry.origin_x + geometry.dim_x,
        geometry.origin_y + geometry.dim_y,
        transform));
    path.push_back(transform_point(geometry.origin_x, geometry.origin_y + geometry.dim_y, transform));
    return path;
}

common::Ring make_trapezoid_path(const GeometryRecord& geometry, const Transform& transform) {
    std::array<CommonPoint, 4> pts {};
    if (geometry.trapezoid_vertical) {
        pts[3] = {geometry.origin_x, geometry.origin_y};
        pts[2] = {geometry.origin_x, geometry.origin_y + geometry.dim_y};
        pts[1] = {geometry.origin_x + geometry.dim_x, geometry.origin_y + geometry.dim_y};
        pts[0] = {geometry.origin_x + geometry.dim_x, geometry.origin_y};
        if (geometry.trapezoid_delta_a() < 0) {
            pts[3].y = geometry.origin_y;
            pts[0].y = geometry.origin_y - geometry.trapezoid_delta_a();
        } else {
            pts[0].y = geometry.origin_y;
            pts[3].y = geometry.origin_y + geometry.trapezoid_delta_a();
        }
        if (geometry.trapezoid_delta_b() < 0) {
            pts[1].y = geometry.origin_y + geometry.dim_y;
            pts[2].y = geometry.origin_y + geometry.dim_y +
                       geometry.trapezoid_delta_b();
        } else {
            pts[2].y = geometry.origin_y + geometry.dim_y;
            pts[1].y = geometry.origin_y + geometry.dim_y -
                       geometry.trapezoid_delta_b();
        }
    } else {
        pts[3] = {geometry.origin_x, geometry.origin_y + geometry.dim_y};
        pts[2] = {geometry.origin_x + geometry.dim_x, geometry.origin_y + geometry.dim_y};
        pts[1] = {geometry.origin_x + geometry.dim_x, geometry.origin_y};
        pts[0] = {geometry.origin_x, geometry.origin_y};
        if (geometry.trapezoid_delta_a() < 0) {
            pts[3].x = geometry.origin_x;
            pts[0].x = geometry.origin_x - geometry.trapezoid_delta_a();
        } else {
            pts[0].x = geometry.origin_x;
            pts[3].x = geometry.origin_x + geometry.trapezoid_delta_a();
        }
        if (geometry.trapezoid_delta_b() < 0) {
            pts[1].x = geometry.origin_x + geometry.dim_x;
            pts[2].x = geometry.origin_x + geometry.dim_x +
                       geometry.trapezoid_delta_b();
        } else {
            pts[2].x = geometry.origin_x + geometry.dim_x;
            pts[1].x = geometry.origin_x + geometry.dim_x -
                       geometry.trapezoid_delta_b();
        }
    }

    common::Ring path;
    path.reserve(4);
    for (const CommonPoint& pt : pts) {
        path.push_back(transform_point(pt.x, pt.y, transform));
    }
    return path;
}

common::Ring make_ctrapezoid_path(const GeometryRecord& geometry, const Transform& transform) {
    std::array<CommonPoint, 4> pts = {{
        {geometry.origin_x, geometry.origin_y},
        {geometry.origin_x + geometry.dim_x, geometry.origin_y},
        {geometry.origin_x + geometry.dim_x, geometry.origin_y + geometry.dim_y},
        {geometry.origin_x, geometry.origin_y + geometry.dim_y},
    }};
    size_t point_count = 4;

    if (geometry.ctrapezoid_type > 15 && geometry.ctrapezoid_type < 24) {
        pts[0] = {geometry.origin_x, geometry.origin_y};
        pts[1] = {geometry.origin_x, geometry.origin_y};
        pts[2] = {geometry.origin_x, geometry.origin_y};
        point_count = 3;
    }

    switch (geometry.ctrapezoid_type) {
        case 0: pts[2].x -= geometry.dim_y; break;
        case 1: pts[1].x -= geometry.dim_y; break;
        case 2: pts[3].x += geometry.dim_y; break;
        case 3: pts[0].x += geometry.dim_y; break;
        case 4: pts[2].x -= geometry.dim_y; pts[3].x += geometry.dim_y; break;
        case 5: pts[0].x += geometry.dim_y; pts[1].x -= geometry.dim_y; break;
        case 6: pts[1].x -= geometry.dim_y; pts[3].x += geometry.dim_y; break;
        case 7: pts[0].x += geometry.dim_y; pts[2].x -= geometry.dim_y; break;
        case 8: pts[2].y -= geometry.dim_x; break;
        case 9: pts[3].y -= geometry.dim_x; break;
        case 10: pts[1].y += geometry.dim_x; break;
        case 11: pts[0].y += geometry.dim_x; break;
        case 12: pts[1].y += geometry.dim_x; pts[2].y -= geometry.dim_x; break;
        case 13: pts[0].y += geometry.dim_x; pts[3].y -= geometry.dim_x; break;
        case 14: pts[1].y += geometry.dim_x; pts[3].y -= geometry.dim_x; break;
        case 15: pts[0].y += geometry.dim_x; pts[2].y -= geometry.dim_x; break;
        case 16: pts[1].x += geometry.dim_x; pts[2].y += geometry.dim_x; break;
        case 17: pts[1].x += geometry.dim_x; pts[1].y += geometry.dim_x; pts[2].y += geometry.dim_x; break;
        case 18: pts[1].x += geometry.dim_x; pts[2].x += geometry.dim_x; pts[2].y += geometry.dim_x; break;
        case 19:
            pts[0].x += geometry.dim_x;
            pts[1].x += geometry.dim_x;
            pts[1].y += geometry.dim_x;
            pts[2].y += geometry.dim_x;
            break;
        case 20:
            pts[1].x += 2 * geometry.dim_y;
            pts[2].x += geometry.dim_y;
            pts[2].y += geometry.dim_y;
            break;
        case 21:
            pts[0].x += geometry.dim_y;
            pts[1].x += 2 * geometry.dim_y;
            pts[1].y += geometry.dim_y;
            pts[2].y += geometry.dim_y;
            break;
        case 22:
            pts[1].x += geometry.dim_x;
            pts[1].y += geometry.dim_x;
            pts[2].y += 2 * geometry.dim_x;
            break;
        case 23:
            pts[0].x += geometry.dim_x;
            pts[1].x += geometry.dim_x;
            pts[1].y += 2 * geometry.dim_x;
            pts[2].y += geometry.dim_x;
            break;
        case 25:
            pts[2].y = geometry.origin_y + geometry.dim_x;
            pts[3].y = geometry.origin_y + geometry.dim_x;
            break;
        default:
            break;
    }

    common::Ring path;
    path.reserve(point_count);
    for (size_t i = 0; i < point_count; ++i) {
        path.push_back(transform_point(pts[i].x, pts[i].y, transform));
    }
    return path;
}

common::Ring make_circle_path(const GeometryRecord& geometry, const Transform& transform) {
    common::Ring path;
    if (geometry.circle_radius() <= 0) {
        return path;
    }

    // THE SAME CIRCLE THE ROUND PATH CAPS DRAW, and the same one KLayout
    // draws: 32 points on the CIRCUMSCRIBED circle, first at half a step.
    // This used a radius-dependent count of points placed ON the circle,
    // which is a different approximation from the caps in this very file and
    // a different one again from the tool the results are compared against.
    // A circle has no exact polygon; agreeing on which approximation is the
    // only thing that makes two readers comparable.
    const int segments = geometry::detail::kCirclePoints;
    const double half_step = kPi / static_cast<double>(segments);
    path.reserve(static_cast<size_t>(segments));

    const double cx = static_cast<double>(geometry.origin_x);
    const double cy = static_cast<double>(geometry.origin_y);
    const double radius =
        static_cast<double>(geometry.circle_radius()) / std::cos(half_step);

    for (int i = 0; i < segments; ++i) {
        const double angle = half_step * (1.0 + 2.0 * static_cast<double>(i));
        path.push_back(transform_point(cx + radius * std::cos(angle),
                                       cy + radius * std::sin(angle),
                                       transform));
    }
    return path;
}

// Whether a PATH's centreline (repeated points already removed) is worth
// stroking: any point at all. A centreline that collapsed to ONE point still
// covers its ends around that point when they extend (a half-width or an
// explicit extension, negative ones included), exactly as the GDS reader
// strokes it; one that does not extend has no area, and stroke_path returns
// no ring for it. Requiring two points dropped the extended ones.
[[nodiscard]] bool should_keep_centerline(const common::Ring& path) {
    return !path.empty();
}

} // namespace

// Construct one record's rings with the same corners and stroke rules used
// by the reader. Repetitions are deliberately not expanded. Fixed shapes
// use constant scratch; point lists and paths use O(points) scratch. An optional
// status reports path stroke range refusals without throwing for probe callers.
common::Rings oasis_record_rings(const OasisLayoutIndex& index,
                                 const GeometryRecord& geometry,
                                 const Transform& transform,
                                 bool* stroke_range_refused) {
    if (stroke_range_refused) *stroke_range_refused = false;
    switch (geometry.kind) {
        case IndexedRecordKind::Rectangle: return {make_rectangle_path(geometry, transform)};
        case IndexedRecordKind::Trapezoid: return {make_trapezoid_path(geometry, transform)};
        case IndexedRecordKind::CTrapezoid: return {make_ctrapezoid_path(geometry, transform)};
        case IndexedRecordKind::Circle: return {make_circle_path(geometry, transform)};
        case IndexedRecordKind::Polygon:
        case IndexedRecordKind::Path: {
            if (geometry.point_list_index >= index.point_lists.size()) {
                throw std::runtime_error("oasis polygon processor: invalid point-list index");
            }
            if (geometry.kind == IndexedRecordKind::Polygon) {
                return {decode_point_list(index, index.point_lists[geometry.point_list_index],
                                          geometry.origin_x, geometry.origin_y, transform)};
            }
            common::Ring centerline = decode_point_list(
                index,
                index.point_lists[geometry.point_list_index],
                geometry.origin_x,
                geometry.origin_y,
                transform
            );
            compact_path(centerline, false);
            if (geometry.path_halfwidth() <= 0 || !should_keep_centerline(centerline)) return {};

            // The width and both extensions stay int64 all the way to
            // the stroker: OASIS stores them as unbounded integers,
            // and narrowing them to int32 here turned a half-width of
            // 2^32 + 1 into a 2-dbu path and made one of 2^30 + 5
            // vanish. The stroked ring's coordinates then promote the
            // run to int64 like any other coordinate that does not
            // fit int32.
            //
            // BOUNDED so the stroker cannot overflow: its corners lie
            // at most a reach (half-width or extension) along and a
            // half-width across from a centre-line vertex, joins
            // included, so with both at most 2^60 and the centre line
            // within +-2^61 every corner stays below 2^63. A file past
            // that is refused, not wrapped.
            constexpr int64_t kStrokeReachLimit = int64_t{1} << 60;
            constexpr int64_t kStrokeAnchorLimit = int64_t{1} << 61;
            // Test symmetric stroke limits without taking a signed absolute value.
            const auto within = [](int64_t value, int64_t limit) {
                return value >= -limit && value <= limit;
            };
            if (!within(geometry.path_halfwidth(), kStrokeReachLimit) ||
                !within(geometry.path_extension_start(), kStrokeReachLimit) ||
                !within(geometry.path_extension_end(), kStrokeReachLimit)) {
                if (stroke_range_refused) {
                    *stroke_range_refused = true;
                    return {};
                }
                throw std::runtime_error(
                    "oasis path: a half-width or end extension beyond "
                    "+-2^60 database units");
            }
            for (const CommonPoint& vertex : centerline) {
                if (!within(vertex.x, kStrokeAnchorLimit) ||
                    !within(vertex.y, kStrokeAnchorLimit)) {
                    if (stroke_range_refused) {
                        *stroke_range_refused = true;
                        return {};
                    }
                    throw std::runtime_error(
                        "oasis path: a centre-line point beyond +-2^61 "
                        "database units");
                }
            }
            const int64_t width = common::checked_mul(
                geometry.path_halfwidth(), 2, "oasis path width");
            PathType path_type = PathType::Extended;
            if (geometry.path_extension_start() == 0 &&
                geometry.path_extension_end() == 0) {
                path_type = PathType::Flush;
            } else if (geometry.path_extension_start() ==
                           geometry.path_halfwidth() &&
                       geometry.path_extension_end() ==
                           geometry.path_halfwidth()) {
                path_type = PathType::HalfWidth;
            }

            return stroke_path(
                centerline,
                path_type,
                width,
                geometry.path_extension_start(),
                geometry.path_extension_end()
            );
        }
        case IndexedRecordKind::Placement: return {};
    }
    return {};
}

// Emit each accepted local ring, with per-layer diagnostics and optional streaming.
void OasisPolygonProcessor::collect_cell_local_subjects(
    const OasisLayoutIndex& index,
    const CellDescriptor& cell,
    const std::vector<uint32_t>& layer_keys,
    std::vector<OasisCellLocalSubjects>& out,
    const OasisSubjectConsumer& consume) {
    const Transform identity = Transform::identity();

    const auto emit_ring = [&](common::Ring&& path, size_t slot,
                               bool precise) {
        if (consume) {
            consume(std::move(path), slot, precise);
            return;
        }
        out[slot].subjects.push_back(std::move(path));
        out[slot].precise_flags.push_back(precise ? 1u : 0u);
    };
    const auto keep_ring = [&](common::Ring&& path, size_t slot) {
        compact_path(path, true);
        // SPLIT, so the two reasons a ring is refused can be told apart.
        // should_keep_polygon answers both at once, which is right for
        // the decision and useless for the report: "not a polygon" and
        // "encloses no area" are different things to tell a user, and
        // the second is the one the GDS reader does not agree with.
        if (path.size() < 3u) {
            ++out[slot].degenerate_rings;
            return;
        }
        // Opposite-winding lobes can have zero signed area and must survive.
        if (common::signed_area_2x(path) == 0 && common::is_collinear(path)) {
            ++out[slot].collinear_rings;
            return;
        }
        if (!common::is_clockwise(path)) {
            std::reverse(path.begin(), path.end());
        }
        // The deep merge machinery keys precise-union preference off ring
        // slope, exactly like the GDS deep decoder.
        const bool precise = path_has_sloped_edges(path);
        emit_ring(std::move(path), slot, precise);
    };

    for (const uint32_t record_index : cell.geometry_record_indices) {
        if (record_index >= index.geometry_records.size()) continue;
        const GeometryRecord& geometry = index.geometry_records[record_index];

        size_t slot = layer_keys.size();
        for (size_t k = 0; k < layer_keys.size(); ++k) {
            if (geometry.matches_layer(layer_keys[k])) {
                slot = k;
                break;
            }
        }
        if (slot == layer_keys.size()) continue;

        const RepetitionDescriptor* repetition = nullptr;
        if (geometry.repetition_index != kInvalidIndex) {
            if (geometry.repetition_index >= index.repetitions.size()) {
                throw std::runtime_error("oasis polygon processor: invalid geometry repetition index");
            }
            repetition = &index.repetitions[geometry.repetition_index];
        }

        for_each_repetition_offset(
            index,
            repetition,
            [&](const CommonPoint& local_offset) {
            Transform instance_transform = identity;
            instance_transform.offset_x = local_offset.x;
            instance_transform.offset_y = local_offset.y;

            if (geometry.kind == IndexedRecordKind::Path && geometry.path_halfwidth() <= 0) {
                ++out[slot].zero_width_paths;
                return;
            }
            common::Rings rings = oasis_record_rings(index, geometry, instance_transform);
            for (auto& ring : rings) {
                if (geometry.kind == IndexedRecordKind::Path) {
                    if (ring.size() >= 3u) emit_ring(std::move(ring), slot, true);
                } else {
                    keep_ring(std::move(ring), slot);
                }
            }
        });
    }
}

common::Ring oasis_record_points(const OasisLayoutIndex& index, const GeometryRecord& record) {
    if (record.point_list_index >= index.point_lists.size()) {
        throw std::runtime_error("oasis polygon processor: invalid point-list index");
    }
    return decode_point_list(index, index.point_lists[record.point_list_index], record.origin_x,
                             record.origin_y, Transform::identity());
}

} // namespace davinci::geometry
