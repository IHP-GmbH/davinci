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

#include <algorithm>
#include "io/gds_writer.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fcntl.h>
#include <unistd.h>

namespace davinci::io {

namespace {

// GDS record types, only the ones a layout of cells, boundaries and
// references needs.
constexpr uint16_t kHeader   = 0x0002;
constexpr uint16_t kBgnLib   = 0x0102;
constexpr uint16_t kLibName  = 0x0206;
constexpr uint16_t kUnits    = 0x0305;
constexpr uint16_t kEndLib   = 0x0400;
constexpr uint16_t kBgnStr   = 0x0502;
constexpr uint16_t kStrName  = 0x0606;
constexpr uint16_t kEndStr   = 0x0700;
constexpr uint16_t kBoundary = 0x0800;
constexpr uint16_t kSref     = 0x0A00;
constexpr uint16_t kAref     = 0x0B00;
constexpr uint16_t kLayer    = 0x0D02;
constexpr uint16_t kDataType = 0x0E02;
constexpr uint16_t kXy       = 0x1003;
constexpr uint16_t kEndEl    = 0x1100;
constexpr uint16_t kSname    = 0x1206;
constexpr uint16_t kColRow   = 0x1302;
constexpr uint16_t kStrans   = 0x1A01;
constexpr uint16_t kMag      = 0x1B05;
constexpr uint16_t kAngle    = 0x1C05;

constexpr size_t kFlushThreshold = 1u << 22;   // 4 MiB

void put_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void put_i32(std::vector<uint8_t>& out, int32_t v) {
    const uint32_t u = static_cast<uint32_t>(v);
    out.push_back(static_cast<uint8_t>(u >> 24));
    out.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(u & 0xFFu));
}

// GDS reals are 8-byte EXCESS-64 BASE-16 floats, not IEEE. This is the only
// place the format asks for one, and it is asked for twice: both halves of
// UNITS, plus MAG and ANGLE on a transformed instance. Nothing here is a
// coordinate.
void put_real8(std::vector<uint8_t>& out, double value) {
    uint8_t bytes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (value != 0.0) {
        uint8_t sign = 0;
        if (value < 0.0) { sign = 0x80u; value = -value; }
        int exponent = 0;
        while (value >= 1.0) { value /= 16.0; ++exponent; }
        while (value < 1.0 / 16.0) { value *= 16.0; --exponent; }
        bytes[0] = static_cast<uint8_t>(sign | ((exponent + 64) & 0x7Fu));
        // 56 bits of mantissa, most significant byte first.
        for (int i = 1; i < 8; ++i) {
            value *= 256.0;
            const double whole = std::floor(value);
            bytes[i] = static_cast<uint8_t>(whole);
            value -= whole;
        }
    }
    out.insert(out.end(), bytes, bytes + 8);
}

// The instant the library header is stamped with.
//
// WHICH SECOND GOES INTO BGNLIB IS THE ONE THING IN THIS WRITER THAT CAN
// MAKE TWO RUNS OVER THE SAME INPUT DIFFER. It did: a test wrote the same
// report twice and compared bytes, the two runs straddled a second, and
// the twelve-byte difference was investigated three times as a threading
// race before anyone asked what else varies between two runs of one
// binary. Nothing else in the file depends on the clock.
//
// SOURCE_DATE_EPOCH is the reproducible-output convention: set to a
// decimal count of seconds since the Unix epoch, that instant is stamped;
// unset, the clock is read exactly as before, so a normal run still gets a
// real timestamp. The value is parsed STRICTLY -- a plain non-negative
// decimal integer, no sign, no whitespace, no trailing text, and it has to
// fit time_t -- and a value that fails that is IGNORED, not fatal: a
// malformed piece of metadata is no reason to refuse to write a layout, so
// the clock is used and the file is merely not reproducible.
std::time_t header_stamp_time() {
    const std::time_t now = std::time(nullptr);
    const char* pinned = std::getenv("SOURCE_DATE_EPOCH");
    if (pinned == nullptr || *pinned == '\0') return now;
    const std::string_view text(pinned);
    unsigned long long value = 0;
    // std::from_chars on an unsigned type takes no sign, no leading
    // whitespace and no base prefix, and it reports where it stopped -- so
    // "12abc" fails on the end check and " 12" and "-1" on the parse.
    const auto parsed = std::from_chars(text.data(),
                                        text.data() + text.size(), value);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != text.data() + text.size()) {
        return now;
    }
    if (value > static_cast<unsigned long long>(
                    std::numeric_limits<std::time_t>::max())) {
        return now;
    }
    return static_cast<std::time_t>(value);
}

} // namespace

GdsWriter::GdsWriter(const std::string& path, int64_t units_per_micron,
                     const std::string& library_name)
    : m_path(path), m_units_per_micron(units_per_micron) {
    if (units_per_micron <= 0) {
        throw std::runtime_error("gds writer: units per micron must be "
                                 "positive, got " +
                                 std::to_string(units_per_micron));
    }
    m_fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (m_fd < 0) {
        throw std::runtime_error("gds writer: cannot open " + path + ": " +
                                 std::strerror(errno));
    }
    m_buffer.reserve(kFlushThreshold + (1u << 16));

    record_i16(kHeader, 600);          // release 6.0

    // BGNLIB wants a modification and an access timestamp, twelve int16 in
    // all. They are metadata; zeros would be legal but some readers print a
    // warning, so a real time goes in -- the clock, or SOURCE_DATE_EPOCH
    // when it is set (see header_stamp_time). Both stamps are cut from the
    // same value, so a pinned file is pinned in both. BGNSTR, the
    // per-structure header, writes twelve zeros in begin_cell and has never
    // carried a time, so it needs nothing.
    int16_t stamp[12];
    std::time_t now = header_stamp_time();
    std::tm tm_value {};
    if (::gmtime_r(&now, &tm_value) == nullptr) std::memset(&tm_value, 0,
                                                            sizeof(tm_value));
    const int16_t fields[6] = {
        static_cast<int16_t>(tm_value.tm_year + 1900),
        static_cast<int16_t>(tm_value.tm_mon + 1),
        static_cast<int16_t>(tm_value.tm_mday),
        static_cast<int16_t>(tm_value.tm_hour),
        static_cast<int16_t>(tm_value.tm_min),
        static_cast<int16_t>(tm_value.tm_sec)};
    for (int i = 0; i < 6; ++i) { stamp[i] = fields[i]; stamp[i + 6] = fields[i]; }
    std::vector<uint8_t> payload;
    for (int i = 0; i < 12; ++i) put_u16(payload, static_cast<uint16_t>(stamp[i]));
    record(kBgnLib, payload.data(), payload.size());

    record_string(kLibName, library_name.empty() ? "LIB" : library_name);

    // UNITS carries TWO reals: user units per database unit, and METRES per
    // database unit. The second is the physical one; taking the first for it
    // is what put every coordinate of a non-micron layout 1000x out.
    payload.clear();
    const double um_per_dbu = 1.0 / static_cast<double>(units_per_micron);
    put_real8(payload, um_per_dbu);            // user unit (micron) per dbu
    put_real8(payload, um_per_dbu * 1e-6);     // metres per dbu
    record(kUnits, payload.data(), payload.size());
}

GdsWriter::~GdsWriter() {
    try {
        finish();
    } catch (...) {
        // A destructor must not throw. finish() is the supported way to see
        // a write error.
    }
    if (m_fd >= 0) { ::close(m_fd); m_fd = -1; }
}

void GdsWriter::record(uint16_t record_type, const void* payload,
                       size_t bytes) {
    if (bytes > kGdsMaxRecordBytes) {
        throw std::runtime_error("gds writer: record payload of " +
                                 std::to_string(bytes) +
                                 " bytes exceeds the format's limit");
    }
    put_u16(m_buffer, static_cast<uint16_t>(bytes + 4u));
    put_u16(m_buffer, record_type);
    if (bytes > 0) {
        const uint8_t* src = static_cast<const uint8_t*>(payload);
        m_buffer.insert(m_buffer.end(), src, src + bytes);
    }
    ++m_records;
    flush_if_full();
}

void GdsWriter::record_empty(uint16_t record_type) {
    record(record_type, nullptr, 0);
}

void GdsWriter::record_i16(uint16_t record_type, int16_t value) {
    uint8_t payload[2];
    payload[0] = static_cast<uint8_t>((static_cast<uint16_t>(value) >> 8) & 0xFFu);
    payload[1] = static_cast<uint8_t>(static_cast<uint16_t>(value) & 0xFFu);
    record(record_type, payload, 2);
}

void GdsWriter::record_string(uint16_t record_type, const std::string& text) {
    // GDS strings are even-length and NUL padded.
    std::string padded = text;
    if (padded.size() > 32000u) padded.resize(32000u);
    if ((padded.size() & 1u) != 0u) padded.push_back('\0');
    record(record_type, padded.data(), padded.size());
}

void GdsWriter::flush_if_full() {
    if (m_buffer.size() >= kFlushThreshold) flush();
}

void GdsWriter::flush() {
    size_t offset = 0;
    while (offset < m_buffer.size()) {
        const ssize_t n = ::write(m_fd, m_buffer.data() + offset,
                                  m_buffer.size() - offset);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("gds writer: write failed on " + m_path +
                                     ": " + std::strerror(errno));
        }
        offset += static_cast<size_t>(n);
    }
    m_buffer.clear();
}

void GdsWriter::begin_cell(const std::string& name) {
    if (m_in_cell) throw std::runtime_error("gds writer: cell still open");
    // BGNSTR has the same twelve timestamp fields as BGNLIB and gets zeros,
    // not a time: a structure header never varies between two runs.
    std::vector<uint8_t> payload;
    for (int i = 0; i < 12; ++i) put_u16(payload, 0);
    record(kBgnStr, payload.data(), payload.size());
    record_string(kStrName, name);
    m_in_cell = true;
}

void GdsWriter::end_cell() {
    if (!m_in_cell) return;
    record_empty(kEndStr);
    m_in_cell = false;
}

void GdsWriter::write_xy(const int32_t* xs, const int32_t* ys, size_t count) {
    std::vector<uint8_t> payload;
    payload.reserve(count * 8u);
    for (size_t i = 0; i < count; ++i) {
        put_i32(payload, xs[i]);
        put_i32(payload, ys[i]);
    }
    record(kXy, payload.data(), payload.size());
}

namespace {

// Clip a ring against one half-plane. `axis_x` picks the cut direction and
// `keep_low` which side survives. Crossings are computed from the edge and the
// cut alone, so clipping the same edge for the opposite side yields the same
// point and the two pieces share their boundary exactly.
void clip_half_plane(const std::vector<int32_t>& xs,
                     const std::vector<int32_t>& ys,
                     int32_t cut, bool axis_x, bool keep_low,
                     std::vector<int32_t>& ox, std::vector<int32_t>& oy) {
    ox.clear();
    oy.clear();
    const size_t n = xs.size();
    if (n == 0) return;

    const auto coord = [&](size_t i) { return axis_x ? xs[i] : ys[i]; };
    const auto inside = [&](size_t i) {
        return keep_low ? (coord(i) <= cut) : (coord(i) >= cut);
    };

    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1u) % n;
        const bool in_i = inside(i);
        const bool in_j = inside(j);
        if (in_i) {
            ox.push_back(xs[i]);
            oy.push_back(ys[i]);
        }
        if (in_i == in_j) continue;

        // The edge crosses the cut, so its span along the cut axis is
        // non-zero and the division below is safe.
        const int64_t a = static_cast<int64_t>(coord(i));
        const int64_t b = static_cast<int64_t>(coord(j));
        const int64_t span = b - a;
        const int64_t t = static_cast<int64_t>(cut) - a;
        if (axis_x) {
            const int64_t dy = static_cast<int64_t>(ys[j]) -
                               static_cast<int64_t>(ys[i]);
            ox.push_back(cut);
            oy.push_back(static_cast<int32_t>(
                static_cast<int64_t>(ys[i]) + (dy * t) / span));
        } else {
            const int64_t dx = static_cast<int64_t>(xs[j]) -
                               static_cast<int64_t>(xs[i]);
            ox.push_back(static_cast<int32_t>(
                static_cast<int64_t>(xs[i]) + (dx * t) / span));
            oy.push_back(cut);
        }
    }
}

} // namespace

void GdsPolygonBlock::record(uint16_t record_type, const void* payload,
                             size_t bytes) {
    if (bytes > kGdsMaxRecordBytes) {
        throw std::runtime_error("gds writer: record payload of " +
                                 std::to_string(bytes) +
                                 " bytes exceeds the format's limit");
    }
    put_u16(m_out, static_cast<uint16_t>(bytes + 4u));
    put_u16(m_out, record_type);
    if (bytes > 0) {
        const uint8_t* src = static_cast<const uint8_t*>(payload);
        m_out.insert(m_out.end(), src, src + bytes);
    }
    ++m_records;
}

void GdsPolygonBlock::record_empty(uint16_t record_type) {
    record(record_type, nullptr, 0);
}

void GdsPolygonBlock::record_i16(uint16_t record_type, int16_t value) {
    uint8_t payload[2];
    payload[0] = static_cast<uint8_t>((static_cast<uint16_t>(value) >> 8) & 0xFFu);
    payload[1] = static_cast<uint8_t>(static_cast<uint16_t>(value) & 0xFFu);
    record(record_type, payload, 2);
}

void GdsPolygonBlock::split(int32_t layer, int32_t datatype,
                            const int32_t* xs, const int32_t* ys,
                            size_t count, int depth) {
    if (count < 3u) return;
    if (count <= kGdsMaxBoundaryPoints) {
        polygon(layer, datatype, xs, ys, count);
        return;
    }
    // A ring that will not divide is worth saying so about rather than
    // silently emitting something wrong, which is the whole point of this
    // change. In practice the alternation below always separates.
    if (depth > 64) {
        // The shape that reaches here is a HOLED one written as a keyhole:
        // its slits all radiate from a single hull vertex, so every cut
        // crosses every slit and each side gains back the points it shed.
        // Vertices then stop falling and the fracture cannot converge --
        // a property of representing many holes in a format that has none,
        // which is why OASIS carries this geometry whole instead.
        throw std::runtime_error(
            "gds writer: could not fracture a " + std::to_string(count) +
            "-vertex polygon within the boundary point limit -- a ring this "
            "size is a holed marker written as a keyhole, and GDS cannot "
            "hold it; write OASIS instead");
    }

    // Alternate the cut axis by depth so a shape that is degenerate along one
    // axis still splits on the next level.
    const bool axis_x = (depth % 2) == 0;
    std::vector<int32_t> sorted;
    sorted.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        sorted.push_back(axis_x ? xs[i] : ys[i]);
    }
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2,
                     sorted.end());
    int32_t cut = sorted[sorted.size() / 2];
    const auto lo = *std::min_element(sorted.begin(), sorted.end());
    const auto hi = *std::max_element(sorted.begin(), sorted.end());
    if (cut <= lo || cut >= hi) {
        // The median sat on an extreme; fall back to the midpoint so both
        // sides are non-empty.
        if (lo == hi) {
            // Degenerate along this axis: let the other axis handle it.
            split(layer, datatype, xs, ys, count, depth + 1);
            return;
        }
        cut = static_cast<int32_t>(
            (static_cast<int64_t>(lo) + static_cast<int64_t>(hi)) / 2);
        if (cut <= lo) cut = lo + 1;
    }

    const std::vector<int32_t> vx(xs, xs + count);
    const std::vector<int32_t> vy(ys, ys + count);
    std::vector<int32_t> ax, ay, bx, by;
    clip_half_plane(vx, vy, cut, axis_x, true, ax, ay);
    clip_half_plane(vx, vy, cut, axis_x, false, bx, by);

    // PROGRESS IS MEASURED IN WIDTH, NOT IN VERTICES.
    //
    // This used to refuse a cut whose side held as many points as the ring
    // it came from, on the reasoning that the recursion would not end. The
    // vertex count is the wrong measure: a clip ADDS a pair of points at
    // every edge it crosses, so a side can carry more points than its
    // parent and still be half its width. A holed marker makes that the
    // normal case rather than the exception -- the keyhole slits all
    // radiate from one hull vertex, so a cut through the middle crosses
    // every one of them, and MEASURED on a merged metal1 ring of 81,438
    // vertices the refusal fired at every depth until the limit threw.
    //
    // What actually has to shrink is the span along the cut axis, and it
    // always does: the cut is strictly inside (lo, hi), so the low side
    // ends at or below `cut` and the high side starts at or above it. The
    // check below states that invariant rather than the proxy, and falls
    // back to the other axis if a degenerate ring ever breaks it.
    const auto span = [&](const std::vector<int32_t>& sx,
                          const std::vector<int32_t>& sy) -> int64_t {
        const std::vector<int32_t>& along = axis_x ? sx : sy;
        if (along.empty()) return 0;
        const auto bounds = std::minmax_element(along.begin(), along.end());
        return static_cast<int64_t>(*bounds.second) - *bounds.first;
    };
    const int64_t parent_span = static_cast<int64_t>(hi) - lo;
    if (span(ax, ay) >= parent_span || span(bx, by) >= parent_span) {
        split(layer, datatype, xs, ys, count, depth + 1);
        return;
    }
    if (ax.size() >= 3u) {
        split(layer, datatype, ax.data(), ay.data(), ax.size(), depth + 1);
    }
    if (bx.size() >= 3u) {
        split(layer, datatype, bx.data(), by.data(), bx.size(), depth + 1);
    }
}

void GdsPolygonBlock::polygon(int32_t layer, int32_t datatype,
                              const int32_t* xs, const int32_t* ys,
                              size_t count) {
    if (count < 3u) return;   // not a polygon; nothing to say about it

    if (count > kGdsMaxBoundaryPoints) {
        // FRACTURE BY HALF-PLANE, NOT BY TRIANGLE FAN.
        //
        // This used to emit a fan anchored on vertex 0, on the reasoning that
        // the pieces tile the ring so their union is the original. THAT IS
        // ONLY TRUE OF A CONVEX POLYGON -- more precisely one star-shaped
        // about vertex 0. For a non-convex ring the fan triangles sweep
        // straight across the exterior, and their union is closer to the hull
        // than to the polygon.
        //
        // MEASURED, on a single photonic waveguide of 9,988 vertices: the
        // true area is 1,124.2112 um2 and the fan wrote 14,856.9959, thirteen
        // times over. Across the corpus that defect accounted for 33 of the
        // 36 differing subjects and up to 2.8 million um2 on one of them, and
        // it only ever showed on OASIS input because a GDS source has already
        // been fractured by whoever wrote it -- so the reader was exact and
        // the writer was inventing the difference.
        //
        // The replacement cuts the ring against a vertical or horizontal
        // half-plane (Sutherland-Hodgman) and recurses until every piece
        // fits. On a non-convex polygon that yields a ring joined by
        // zero-width connectors, which is harmless: it carries no area and
        // every consumer of this file merges before it compares.
        //
        // The two sides of a cut compute their crossing points from the same
        // edge and the same cut coordinate, so they agree exactly and the
        // pieces stay seamless. The crossing is rounded to the grid, which is
        // the one geometric liberty taken here, and it is bounded by a single
        // database unit along an artificial cut line rather than unbounded
        // across the whole shape.
        ++m_fractured;
        split(layer, datatype, xs, ys, count, 0);
        return;
    }

    record_empty(kBoundary);
    record_i16(kLayer, static_cast<int16_t>(layer));
    record_i16(kDataType, static_cast<int16_t>(datatype));

    // GDS closes a boundary explicitly, so the first point is repeated. The
    // XY payload goes straight into the block: one record, built in place.
    const size_t points = count + 1u;
    const size_t bytes = points * 8u;
    if (bytes > kGdsMaxRecordBytes) {
        throw std::runtime_error("gds writer: record payload of " +
                                 std::to_string(bytes) +
                                 " bytes exceeds the format's limit");
    }
    put_u16(m_out, static_cast<uint16_t>(bytes + 4u));
    put_u16(m_out, kXy);
    for (size_t i = 0; i < count; ++i) {
        put_i32(m_out, xs[i]);
        put_i32(m_out, ys[i]);
    }
    put_i32(m_out, xs[0]);
    put_i32(m_out, ys[0]);
    ++m_records;

    record_empty(kEndEl);
    ++m_polygons;
}

void GdsWriter::write_polygon(int32_t layer, int32_t datatype,
                              const int32_t* xs, const int32_t* ys,
                              size_t count) {
    GdsPolygonBlock block(m_buffer);
    block.polygon(layer, datatype, xs, ys, count);
    m_polygons += block.polygons();
    m_records += block.records();
    m_fractured += block.fractured();
    flush_if_full();
}

void GdsWriter::write_block(const std::vector<uint8_t>& block,
                            uint64_t polygons, uint64_t records,
                            uint64_t fractured) {
    if (!block.empty()) {
        m_buffer.insert(m_buffer.end(), block.begin(), block.end());
    }
    m_polygons += polygons;
    m_records += records;
    m_fractured += fractured;
    flush_if_full();
}

void GdsWriter::write_instance(const std::string& child_name,
                               const GdsInstance& instance) {
    const bool is_array = (instance.columns > 1u || instance.rows > 1u);
    record_empty(is_array ? kAref : kSref);
    record_string(kSname, child_name);

    const bool transformed = instance.mirror_x ||
                             instance.angle_degrees != 0.0 ||
                             instance.magnification != 1.0;
    if (transformed) {
        // STRANS bit 15 is mirror-about-x. The two "absolute" bits stay
        // clear: a magnification and an angle here are relative, which is
        // what every GDS writer we know of emits and what the reader
        // assumes.
        record_i16(kStrans, static_cast<int16_t>(instance.mirror_x
                                                 ? static_cast<uint16_t>(0x8000u)
                                                 : 0u));
        if (instance.magnification != 1.0) {
            std::vector<uint8_t> payload;
            put_real8(payload, instance.magnification);
            record(kMag, payload.data(), payload.size());
        }
        if (instance.angle_degrees != 0.0) {
            std::vector<uint8_t> payload;
            put_real8(payload, instance.angle_degrees);
            record(kAngle, payload.data(), payload.size());
        }
    }

    if (is_array) {
        std::vector<uint8_t> payload;
        put_u16(payload, instance.columns);
        put_u16(payload, instance.rows);
        record(kColRow, payload.data(), payload.size());

        // AREF XY is three points: the origin, then the FAR CORNER of the
        // column run and of the row run -- origin + step * count, not the
        // step itself. Writing the step here is a classic way to produce an
        // array that reads back collapsed onto its own origin.
        const int32_t xs[3] = {
            static_cast<int32_t>(instance.x),
            static_cast<int32_t>(instance.x +
                instance.column_step_x * static_cast<int64_t>(instance.columns)),
            static_cast<int32_t>(instance.x +
                instance.row_step_x * static_cast<int64_t>(instance.rows))};
        const int32_t ys[3] = {
            static_cast<int32_t>(instance.y),
            static_cast<int32_t>(instance.y +
                instance.column_step_y * static_cast<int64_t>(instance.columns)),
            static_cast<int32_t>(instance.y +
                instance.row_step_y * static_cast<int64_t>(instance.rows))};
        write_xy(xs, ys, 3);
    } else {
        const int32_t x = static_cast<int32_t>(instance.x);
        const int32_t y = static_cast<int32_t>(instance.y);
        write_xy(&x, &y, 1);
    }

    record_empty(kEndEl);
}

void GdsWriter::finish() {
    if (m_finished) return;
    end_cell();
    record_empty(kEndLib);
    flush();
    m_finished = true;
    if (m_fd >= 0) {
        if (::close(m_fd) != 0) {
            m_fd = -1;
            throw std::runtime_error("gds writer: close failed on " + m_path +
                                     ": " + std::strerror(errno));
        }
        m_fd = -1;
    }
}

} // namespace davinci::io
