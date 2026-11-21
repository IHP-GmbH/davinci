/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include "io/stream_reader.hpp"

#include <clipper2/clipper.h>

#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace davinci::io {

// Compact caches are process-local. The magic/version marker makes stale or
// incompatible files fail closed instead of being interpreted as records.
constexpr uint64_t kPolygonCacheMagicV2 = UINT64_C(0x3245484341435644); // "DVCACHE2"
constexpr uint32_t kPolygonCacheRecordCoordinates64 = UINT32_C(1) << 31u;
constexpr uint32_t kPolygonCacheRecordHasTopology = UINT32_C(1) << 30u;
constexpr uint32_t kPolygonCacheRecordRect = UINT32_C(1) << 29u;
constexpr uint32_t kPolygonCacheRecordPointCountMask =
    ~(kPolygonCacheRecordCoordinates64 |
      kPolygonCacheRecordHasTopology |
      kPolygonCacheRecordRect);

// Rectangle records replace the point-count field with a 3-bit code: the low
// two bits name the bbox corner the path starts at and the third bit records
// clockwise winding.
constexpr uint32_t kPolygonCacheRectCodeMask = UINT32_C(7);
constexpr uint32_t kPolygonCacheRectClockwise = UINT32_C(4);
constexpr size_t kPolygonCacheRectPoints = 4u;

struct PolygonCacheHeader {
    size_t count = 0;
    bool ok = false;
};

// A non-owning view over one encoded record. The geometry range includes the
// tag and payload but excludes the optional topology suffix, allowing spill
// files to be copied into a PolygonSet cache without materializing Path64.
struct PolygonCacheRecordView {
    const uint8_t* begin = nullptr;
    const uint8_t* geometry_end = nullptr;
    const uint8_t* end = nullptr;
    uint32_t tag = 0;
    int32_t parent_idx = -1;
    int32_t owner_idx = -1;

    bool has_topology() const noexcept {
        return (tag & kPolygonCacheRecordHasTopology) != 0u;
    }
};

struct PolygonCachePoint32 {
    int32_t x = 0;
    int32_t y = 0;
};

static_assert(sizeof(PolygonCachePoint32) == sizeof(int32_t) * 2u);
static_assert(sizeof(Clipper2Lib::Point64) == sizeof(int64_t) * 2u);

inline bool polygon_cache_point_fits_int32(const Clipper2Lib::Point64& point) noexcept {
    return point.x >= std::numeric_limits<int32_t>::min() &&
           point.x <= std::numeric_limits<int32_t>::max() &&
           point.y >= std::numeric_limits<int32_t>::min() &&
           point.y <= std::numeric_limits<int32_t>::max();
}

inline size_t polygon_cache_normalized_point_count(
    const Clipper2Lib::Point64* points,
    size_t point_count) noexcept {
    if (points && point_count > 1u &&
        points[0].x == points[point_count - 1u].x &&
        points[0].y == points[point_count - 1u].y) {
        return point_count - 1u;
    }
    return point_count;
}

// Axis-aligned rectangles dominate real layouts, so they get a payload of four
// int32 bounds instead of four points. The corner/winding code reproduces the
// original vertex sequence exactly, which orientation-sensitive consumers
// (hole parentage, edge order) depend on.
inline bool polygon_cache_rect_encode(const Clipper2Lib::Point64* points,
                                      size_t point_count,
                                      int32_t bounds[4],
                                      uint32_t& out_code) noexcept {
    if (!points || point_count != kPolygonCacheRectPoints) return false;
    for (size_t i = 0; i < kPolygonCacheRectPoints; ++i) {
        if (!polygon_cache_point_fits_int32(points[i])) return false;
    }

    const int64_t xmin = std::min({points[0].x, points[1].x, points[2].x, points[3].x});
    const int64_t xmax = std::max({points[0].x, points[1].x, points[2].x, points[3].x});
    const int64_t ymin = std::min({points[0].y, points[1].y, points[2].y, points[3].y});
    const int64_t ymax = std::max({points[0].y, points[1].y, points[2].y, points[3].y});
    // A degenerate box has no unambiguous corner cycle; store it point-wise.
    if (xmin == xmax || ymin == ymax) return false;

    // Corners numbered counter-clockwise from the lower-left.
    uint32_t corner[kPolygonCacheRectPoints];
    for (size_t i = 0; i < kPolygonCacheRectPoints; ++i) {
        const bool right = points[i].x == xmax;
        const bool top = points[i].y == ymax;
        if ((!right && points[i].x != xmin) || (!top && points[i].y != ymin)) {
            return false;
        }
        corner[i] = right ? (top ? 2u : 1u) : (top ? 3u : 0u);
    }

    const uint32_t start = corner[0];
    const bool counter_clockwise = corner[1] == ((start + 1u) & 3u);
    for (size_t i = 1; i < kPolygonCacheRectPoints; ++i) {
        const uint32_t expected = counter_clockwise
            ? ((start + static_cast<uint32_t>(i)) & 3u)
            : ((start + 4u - static_cast<uint32_t>(i)) & 3u);
        if (corner[i] != expected) return false;
    }

    bounds[0] = static_cast<int32_t>(xmin);
    bounds[1] = static_cast<int32_t>(ymin);
    bounds[2] = static_cast<int32_t>(xmax);
    bounds[3] = static_cast<int32_t>(ymax);
    out_code = start | (counter_clockwise ? 0u : kPolygonCacheRectClockwise);
    return true;
}

inline void polygon_cache_rect_decode(const int32_t bounds[4],
                                      uint32_t code,
                                      Clipper2Lib::Point64* out_points) noexcept {
    const int32_t xs[kPolygonCacheRectPoints] = {bounds[0], bounds[2], bounds[2], bounds[0]};
    const int32_t ys[kPolygonCacheRectPoints] = {bounds[1], bounds[1], bounds[3], bounds[3]};
    const uint32_t start = code & 3u;
    const bool counter_clockwise = (code & kPolygonCacheRectClockwise) == 0u;
    for (uint32_t i = 0; i < kPolygonCacheRectPoints; ++i) {
        const uint32_t corner = counter_clockwise
            ? ((start + i) & 3u)
            : ((start + 4u - i) & 3u);
        out_points[i].x = xs[corner];
        out_points[i].y = ys[corner];
    }
}

inline bool write_polygon_cache_header(std::ostream& os, size_t count) {
    const uint64_t count64 = static_cast<uint64_t>(count);
    os.write(reinterpret_cast<const char*>(&kPolygonCacheMagicV2), sizeof(uint64_t));
    os.write(reinterpret_cast<const char*>(&count64), sizeof(uint64_t));
    return os.good();
}

inline bool rewrite_polygon_cache_count(std::ostream& os, size_t count) {
    const uint64_t count64 = static_cast<uint64_t>(count);
    os.seekp(static_cast<std::streamoff>(sizeof(uint64_t)), std::ios::beg);
    os.write(reinterpret_cast<const char*>(&count64), sizeof(uint64_t));
    return os.good();
}

inline PolygonCacheHeader read_polygon_cache_header(std::istream& is) {
    PolygonCacheHeader header;
    uint64_t first = 0;
    if (!is.read(reinterpret_cast<char*>(&first), sizeof(uint64_t))) {
        return header;
    }
    if (first != kPolygonCacheMagicV2) {
        return header;
    }
    uint64_t count64 = 0;
    if (!is.read(reinterpret_cast<char*>(&count64), sizeof(uint64_t)) ||
        count64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return header;
    }
    header.count = static_cast<size_t>(count64);
    header.ok = true;
    return header;
}

inline bool read_polygon_cache_header(const uint8_t*& ptr,
                                      const uint8_t* end,
                                      PolygonCacheHeader& out_header) {
    out_header = PolygonCacheHeader{};
    if (!ptr || !end || ptr > end ||
        static_cast<size_t>(end - ptr) < sizeof(uint64_t)) {
        return false;
    }

    uint64_t first = 0;
    std::memcpy(&first, ptr, sizeof(uint64_t));
    ptr += sizeof(uint64_t);
    if (first != kPolygonCacheMagicV2 ||
        static_cast<size_t>(end - ptr) < sizeof(uint64_t)) {
        return false;
    }
    uint64_t count64 = 0;
    std::memcpy(&count64, ptr, sizeof(uint64_t));
    ptr += sizeof(uint64_t);
    if (count64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out_header.count = static_cast<size_t>(count64);
    out_header.ok = true;
    return true;
}

namespace detail {

inline void append_bytes(std::vector<uint8_t>& out, const void* data, size_t bytes) {
    const auto* src = static_cast<const uint8_t*>(data);
    out.insert(out.end(), src, src + bytes);
}

} // namespace detail

// One encoder, parameterized by sink, so a format change cannot land in only
// one writer. `emit(const void*, size_t)` is called in field order; the stream
// and FILE* writers both pass sinks that append directly, keeping this free of
// intermediate buffering on the hot polygon-cache path.
template <typename Emit>
inline void emit_polygon_cache_record(Emit&& emit,
                                      const Clipper2Lib::Point64* points,
                                      size_t point_count,
                                      size_t path_index,
                                      int32_t parent_idx,
                                      int32_t owner_idx) {
    point_count = polygon_cache_normalized_point_count(points, point_count);
    if (point_count > kPolygonCacheRecordPointCountMask) {
        throw std::runtime_error("polygon cache record has too many points");
    }
    if (path_index > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("polygon cache path index exceeds topology range");
    }

    const bool has_topology =
        parent_idx != -1 || owner_idx != static_cast<int32_t>(path_index);
    const uint32_t topology_bit = has_topology ? kPolygonCacheRecordHasTopology : 0u;

    int32_t rect_bounds[4];
    uint32_t rect_code = 0;
    if (polygon_cache_rect_encode(points, point_count, rect_bounds, rect_code)) {
        const uint32_t rect_tag = kPolygonCacheRecordRect | rect_code | topology_bit;
        emit(&rect_tag, sizeof(rect_tag));
        emit(rect_bounds, sizeof(rect_bounds));
    } else {
        constexpr size_t kStackPoints = 64u;
        std::array<PolygonCachePoint32, kStackPoints> stack_points;
        std::vector<PolygonCachePoint32> heap_points;
        PolygonCachePoint32* compact = nullptr;
        if (point_count > 0u) {
            if (point_count <= kStackPoints) {
                compact = stack_points.data();
            } else {
                heap_points.resize(point_count);
                compact = heap_points.data();
            }
        }

        bool coordinates64 = false;
        for (size_t i = 0; i < point_count; ++i) {
            if (!polygon_cache_point_fits_int32(points[i])) {
                coordinates64 = true;
                break;
            }
            compact[i].x = static_cast<int32_t>(points[i].x);
            compact[i].y = static_cast<int32_t>(points[i].y);
        }
        uint32_t tag = static_cast<uint32_t>(point_count) | topology_bit;
        if (coordinates64) tag |= kPolygonCacheRecordCoordinates64;
        emit(&tag, sizeof(tag));

        if (point_count > 0u) {
            if (coordinates64) {
                emit(points, point_count * sizeof(Clipper2Lib::Point64));
            } else {
                emit(compact, point_count * sizeof(PolygonCachePoint32));
            }
        }
    }

    if (has_topology) {
        emit(&parent_idx, sizeof(int32_t));
        emit(&owner_idx, sizeof(int32_t));
    }
}

// Appends one record to `out`, for sinks that are not std::ostream.
inline void encode_polygon_cache_record(std::vector<uint8_t>& out,
                                        const Clipper2Lib::Point64* points,
                                        size_t point_count,
                                        size_t path_index,
                                        int32_t parent_idx,
                                        int32_t owner_idx) {
    emit_polygon_cache_record(
        [&out](const void* data, size_t bytes) {
            detail::append_bytes(out, data, bytes);
        },
        points, point_count, path_index, parent_idx, owner_idx
    );
}

inline bool write_polygon_cache_record(std::ostream& os,
                                       const Clipper2Lib::Point64* points,
                                       size_t point_count,
                                       size_t path_index,
                                       int32_t parent_idx,
                                       int32_t owner_idx) {
    emit_polygon_cache_record(
        [&os](const void* data, size_t bytes) {
            os.write(reinterpret_cast<const char*>(data),
                     static_cast<std::streamsize>(bytes));
        },
        points, point_count, path_index, parent_idx, owner_idx
    );
    return os.good();
}

inline bool write_polygon_cache_record(std::ostream& os,
                                       const Clipper2Lib::Path64& path,
                                       size_t path_index,
                                       int32_t parent_idx,
                                       int32_t owner_idx) {
    return write_polygon_cache_record(
        os, path.data(), path.size(), path_index, parent_idx, owner_idx
    );
}

inline bool read_polygon_cache_record(std::istream& is,
                                      const PolygonCacheHeader&,
                                      size_t path_index,
                                      Clipper2Lib::Path64& out_path,
                                      int32_t* out_parent_idx,
                                      int32_t* out_owner_idx) {
    out_path.clear();
    int32_t parent_idx = -1;
    int32_t owner_idx = path_index <= static_cast<size_t>(std::numeric_limits<int32_t>::max())
        ? static_cast<int32_t>(path_index)
        : -1;

    uint32_t tag = 0;
    if (!is.read(reinterpret_cast<char*>(&tag), sizeof(uint32_t))) {
        return false;
    }
    if ((tag & kPolygonCacheRecordRect) != 0u) {
        int32_t bounds[4];
        if (!is.read(reinterpret_cast<char*>(bounds), sizeof(bounds))) {
            return false;
        }
        out_path.resize(kPolygonCacheRectPoints);
        polygon_cache_rect_decode(bounds, tag & kPolygonCacheRectCodeMask, out_path.data());
        if ((tag & kPolygonCacheRecordHasTopology) != 0u &&
            (!is.read(reinterpret_cast<char*>(&parent_idx), sizeof(int32_t)) ||
             !is.read(reinterpret_cast<char*>(&owner_idx), sizeof(int32_t)))) {
            return false;
        }
        if (out_parent_idx) *out_parent_idx = parent_idx;
        if (out_owner_idx) *out_owner_idx = owner_idx;
        return true;
    }
    const size_t points = static_cast<size_t>(tag & kPolygonCacheRecordPointCountMask);
    out_path.resize(points);
    if ((tag & kPolygonCacheRecordCoordinates64) != 0u) {
        if (points > 0u &&
            !is.read(
                reinterpret_cast<char*>(out_path.data()),
                static_cast<std::streamsize>(points * sizeof(Clipper2Lib::Point64)))) {
            return false;
        }
    } else if (points > 0u) {
        constexpr size_t kChunkPoints = 256u;
        std::array<PolygonCachePoint32, kChunkPoints> compact;
        size_t offset = 0;
        while (offset < points) {
            const size_t chunk = std::min(kChunkPoints, points - offset);
            if (!is.read(
                    reinterpret_cast<char*>(compact.data()),
                    static_cast<std::streamsize>(chunk * sizeof(PolygonCachePoint32)))) {
                return false;
            }
            for (size_t i = 0; i < chunk; ++i) {
                out_path[offset + i].x = compact[i].x;
                out_path[offset + i].y = compact[i].y;
            }
            offset += chunk;
        }
    }
    if ((tag & kPolygonCacheRecordHasTopology) != 0u &&
        (!is.read(reinterpret_cast<char*>(&parent_idx), sizeof(int32_t)) ||
         !is.read(reinterpret_cast<char*>(&owner_idx), sizeof(int32_t)))) {
        return false;
    }

    if (out_parent_idx) *out_parent_idx = parent_idx;
    if (out_owner_idx) *out_owner_idx = owner_idx;
    return true;
}

inline bool read_polygon_cache_record_view(const uint8_t*& ptr,
                                           const uint8_t* end,
                                           size_t path_index,
                                           PolygonCacheRecordView& out_view) {
    out_view = PolygonCacheRecordView{};
    if (!ptr || !end || ptr > end) return false;

    const uint8_t* cursor = ptr;
    if (static_cast<size_t>(end - cursor) < sizeof(uint32_t)) return false;

    PolygonCacheRecordView view;
    view.begin = cursor;
    std::memcpy(&view.tag, cursor, sizeof(uint32_t));
    cursor += sizeof(uint32_t);

    size_t payload_bytes = 0;
    if ((view.tag & kPolygonCacheRecordRect) != 0u) {
        payload_bytes = sizeof(int32_t) * 4u;
    } else {
        const size_t point_count =
            static_cast<size_t>(view.tag & kPolygonCacheRecordPointCountMask);
        const size_t point_bytes =
            (view.tag & kPolygonCacheRecordCoordinates64) != 0u
                ? sizeof(Clipper2Lib::Point64)
                : sizeof(PolygonCachePoint32);
        const size_t available = static_cast<size_t>(end - cursor);
        if (point_count > available / point_bytes) return false;
        payload_bytes = point_count * point_bytes;
    }
    if (static_cast<size_t>(end - cursor) < payload_bytes) return false;
    cursor += payload_bytes;
    view.geometry_end = cursor;

    view.parent_idx = -1;
    view.owner_idx =
        path_index <= static_cast<size_t>(std::numeric_limits<int32_t>::max())
            ? static_cast<int32_t>(path_index)
            : -1;
    if (view.has_topology()) {
        if (static_cast<size_t>(end - cursor) < sizeof(int32_t) * 2u) {
            return false;
        }
        std::memcpy(&view.parent_idx, cursor, sizeof(int32_t));
        cursor += sizeof(int32_t);
        std::memcpy(&view.owner_idx, cursor, sizeof(int32_t));
        cursor += sizeof(int32_t);
    }

    view.end = cursor;
    out_view = view;
    ptr = cursor;
    return true;
}

inline bool read_polygon_cache_record(const uint8_t*& ptr,
                                      const uint8_t* end,
                                      const PolygonCacheHeader&,
                                      size_t path_index,
                                      Clipper2Lib::Path64& scratch_path,
                                      const Clipper2Lib::Point64*& out_points,
                                      size_t& out_points_count,
                                      int32_t* out_parent_idx,
                                      int32_t* out_owner_idx) {
    out_points = nullptr;
    out_points_count = 0;
    scratch_path.clear();
    if (!ptr || !end || ptr > end) return false;

    int32_t parent_idx = -1;
    int32_t owner_idx = path_index <= static_cast<size_t>(std::numeric_limits<int32_t>::max())
        ? static_cast<int32_t>(path_index)
        : -1;

    if (static_cast<size_t>(end - ptr) < sizeof(uint32_t)) return false;
    uint32_t tag = 0;
    std::memcpy(&tag, ptr, sizeof(uint32_t));
    ptr += sizeof(uint32_t);
    if ((tag & kPolygonCacheRecordRect) != 0u) {
        int32_t bounds[4];
        if (static_cast<size_t>(end - ptr) < sizeof(bounds)) return false;
        std::memcpy(bounds, ptr, sizeof(bounds));
        ptr += sizeof(bounds);
        scratch_path.resize(kPolygonCacheRectPoints);
        polygon_cache_rect_decode(
            bounds, tag & kPolygonCacheRectCodeMask, scratch_path.data()
        );
        if ((tag & kPolygonCacheRecordHasTopology) != 0u) {
            if (static_cast<size_t>(end - ptr) < sizeof(int32_t) * 2u) return false;
            std::memcpy(&parent_idx, ptr, sizeof(int32_t));
            ptr += sizeof(int32_t);
            std::memcpy(&owner_idx, ptr, sizeof(int32_t));
            ptr += sizeof(int32_t);
        }
        out_points = scratch_path.data();
        out_points_count = scratch_path.size();
        if (out_parent_idx) *out_parent_idx = parent_idx;
        if (out_owner_idx) *out_owner_idx = owner_idx;
        return true;
    }
    const size_t points = static_cast<size_t>(tag & kPolygonCacheRecordPointCountMask);
    scratch_path.resize(points);
    if ((tag & kPolygonCacheRecordCoordinates64) != 0u) {
        const size_t point_bytes = points * sizeof(Clipper2Lib::Point64);
        if (static_cast<size_t>(end - ptr) < point_bytes) return false;
        if (point_bytes > 0u) {
            std::memcpy(scratch_path.data(), ptr, point_bytes);
            ptr += point_bytes;
        }
    } else {
        const size_t point_bytes = points * sizeof(PolygonCachePoint32);
        if (static_cast<size_t>(end - ptr) < point_bytes) return false;
        for (size_t i = 0; i < points; ++i) {
            PolygonCachePoint32 point;
            std::memcpy(&point, ptr + i * sizeof(PolygonCachePoint32), sizeof(point));
            scratch_path[i].x = point.x;
            scratch_path[i].y = point.y;
        }
        ptr += point_bytes;
    }
    if ((tag & kPolygonCacheRecordHasTopology) != 0u) {
        if (static_cast<size_t>(end - ptr) < sizeof(int32_t) * 2u) return false;
        std::memcpy(&parent_idx, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(&owner_idx, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
    }
    out_points = scratch_path.data();
    out_points_count = scratch_path.size();

    if (out_parent_idx) *out_parent_idx = parent_idx;
    if (out_owner_idx) *out_owner_idx = owner_idx;
    return true;
}

template <typename Visitor>
inline void invoke_polygon_cache_visitor(Visitor& visitor,
                                         size_t path_index,
                                         const Clipper2Lib::Point64* points,
                                         size_t point_count,
                                         int32_t parent_idx,
                                         int32_t owner_idx) {
    if constexpr (std::is_invocable_v<Visitor&, size_t, const Clipper2Lib::Point64*, size_t, int32_t, int32_t>) {
        visitor(path_index, points, point_count, parent_idx, owner_idx);
    } else {
        static_assert(std::is_invocable_v<Visitor&, const Clipper2Lib::Point64*, size_t, int32_t, int32_t>,
                      "Polygon cache visitor must accept either (index, points, count, parent, owner) or (points, count, parent, owner)");
        visitor(points, point_count, parent_idx, owner_idx);
    }
}

template <typename Visitor>
inline bool visit_polygon_cache_records_stream(std::istream& is, Visitor visitor) {
    const PolygonCacheHeader header = read_polygon_cache_header(is);
    if (!header.ok) return false;

    Clipper2Lib::Path64 scratch_path;
    for (size_t i = 0; i < header.count; ++i) {
        int32_t parent = -1;
        int32_t owner = -1;
        if (!read_polygon_cache_record(is, header, i, scratch_path, &parent, &owner)) {
            return false;
        }
        invoke_polygon_cache_visitor(
            visitor, i, scratch_path.data(), scratch_path.size(), parent, owner
        );
    }
    return true;
}

template <typename Visitor>
inline bool visit_polygon_cache_records_buffer(const uint8_t* data,
                                               size_t size_bytes,
                                               Visitor visitor) {
    if (!data) return false;
    const uint8_t* ptr = data;
    const uint8_t* end = data + size_bytes;
    PolygonCacheHeader header;
    if (!read_polygon_cache_header(ptr, end, header)) return false;

    Clipper2Lib::Path64 scratch_path;
    for (size_t i = 0; i < header.count; ++i) {
        const Clipper2Lib::Point64* points = nullptr;
        size_t point_count = 0;
        int32_t parent = -1;
        int32_t owner = -1;
        if (!read_polygon_cache_record(
                ptr, end, header, i, scratch_path,
                points, point_count, &parent, &owner)) {
            return false;
        }
        invoke_polygon_cache_visitor(
            visitor, i, points, point_count, parent, owner
        );
    }
    return true;
}

template <typename Visitor>
inline bool visit_polygon_cache_records(const std::string& cache_path, Visitor visitor) {
    try {
        StreamReader reader(cache_path);
        if (visit_polygon_cache_records_buffer(reader.data(), reader.size(), visitor)) {
            return true;
        }
    } catch (...) {
    }

    std::ifstream ifs(cache_path, std::ios::binary);
    if (!ifs) return false;
    return visit_polygon_cache_records_stream(ifs, visitor);
}

} // namespace davinci::io
