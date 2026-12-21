// Davinci
// Copyright (C) 2026  Davinci Authors
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
#include "io/oasis_writer.hpp"

#include "common/region_failure.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace davinci::io {

namespace {

constexpr size_t kChunkPolygons = 262144;
constexpr size_t kFlushThreshold = 1u << 22;   // 4 MiB

inline void put_u(std::vector<uint8_t>& out, uint64_t v) {
    do {
        uint8_t b = static_cast<uint8_t>(v & 0x7F);
        v >>= 7;
        out.push_back(static_cast<uint8_t>(b | (v ? 0x80 : 0)));
    } while (v);
}

inline void put_s(std::vector<uint8_t>& out, int64_t v) {
    const uint64_t mag =
        v < 0 ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    put_u(out, (mag << 1) | (v < 0 ? 1u : 0u));
}

// Two-integer g-delta: (|dx| << 2 | sign << 1 | 1), then dy as a signed
// integer -- the general form, exact for arbitrary-angle geometry.
inline void put_g(std::vector<uint8_t>& out, int64_t dx, int64_t dy) {
    const uint64_t mag =
        dx < 0 ? static_cast<uint64_t>(-dx) : static_cast<uint64_t>(dx);
    put_u(out, (mag << 2) | (dx < 0 ? 2u : 0u) | 1u);
    put_s(out, dy);
}

// An OASIS real. A whole number goes out as one integer (types 0 and 1) --
// which is every magnification and every right-angle rotation a layout
// actually carries; anything else is an exact IEEE double (type 7). Neither
// is a coordinate, so R1 is not in play (R5).
inline void put_real(std::vector<uint8_t>& out, double v) {
    if (v == std::floor(v) && std::abs(v) < 9.0e15) {
        const int64_t whole = static_cast<int64_t>(v);
        put_u(out, whole < 0 ? 1u : 0u);
        put_u(out, static_cast<uint64_t>(whole < 0 ? -whole : whole));
        return;
    }
    put_u(out, 7);
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu));
    }
}

// The repetition of an array placement: type 8 for a lattice, type 9 for a
// single row or column, nothing at all for a lone placement. Both carry the
// PER-STEP displacement as a g-delta, and both count in "dimension - 2"
// because a repetition of fewer than two is not one.
inline void put_repetition(std::vector<uint8_t>& out,
                           const OasisPlacement& p) {
    if (p.columns > 1u && p.rows > 1u) {
        put_u(out, 8);
        put_u(out, p.columns - 2u);
        put_u(out, p.rows - 2u);
        put_g(out, p.column_step_x, p.column_step_y);
        put_g(out, p.row_step_x, p.row_step_y);
    } else if (p.columns > 1u) {
        put_u(out, 9);
        put_u(out, p.columns - 2u);
        put_g(out, p.column_step_x, p.column_step_y);
    } else {
        put_u(out, 9);
        put_u(out, p.rows - 2u);
        put_g(out, p.row_step_x, p.row_step_y);
    }
}

// POLYGON, info byte PXYDL: point list, absolute x and y, datatype and
// layer, no repetition -- a record that stands on its own.
inline void put_polygon(std::vector<uint8_t>& out, uint32_t layer,
                        uint32_t datatype, const int32_t* xs,
                        const int32_t* ys, size_t count) {
    out.push_back(0x15);
    out.push_back(0x3B);
    put_u(out, layer);
    put_u(out, datatype);
    out.push_back(0x04);                        // point list type 4
    put_u(out, static_cast<uint64_t>(count - 1));
    for (size_t j = 1; j < count; ++j) {
        put_g(out, static_cast<int64_t>(xs[j]) - xs[j - 1],
              static_cast<int64_t>(ys[j]) - ys[j - 1]);
    }
    put_s(out, static_cast<int64_t>(xs[0]));
    put_s(out, static_cast<int64_t>(ys[0]));
}

// The record prefix every polygon of a layer shares: POLYGON, info PXYDL, layer, datatype,
// point-list type 4. Self-contained by design.
std::vector<uint8_t> layer_prefix(uint32_t layer, uint32_t datatype) {
    std::vector<uint8_t> prefix;
    prefix.push_back(0x15);
    prefix.push_back(0x3B);
    put_u(prefix, layer);
    put_u(prefix, datatype);
    prefix.push_back(0x04);
    return prefix;
}

}  // namespace

void OasisPolygonBlock::polygon(int32_t layer, int32_t datatype,
                                const int32_t* xs, const int32_t* ys,
                                size_t count) {
    if (count < 3u) return;
    if (layer < 0 || datatype < 0) {
        throw std::runtime_error("oasis writer: layer " +
                                 std::to_string(layer) + "/" +
                                 std::to_string(datatype) +
                                 " is negative and OASIS has no such layer");
    }
    put_polygon(m_out, static_cast<uint32_t>(layer),
                static_cast<uint32_t>(datatype), xs, ys, count);
    ++m_polygons;
}

void OasisWriter::write_head(const std::string& path, int64_t unit) {
    m_file = std::fopen(path.c_str(), "wb");
    if (m_file == nullptr) {
        throw std::runtime_error("oasis writer: cannot open " + path);
    }
    std::vector<uint8_t> head;
    head.reserve(64);
    static const char kMagic[] = "%SEMI-OASIS\r\n";
    head.insert(head.end(), kMagic, kMagic + sizeof(kMagic) - 1);
    head.push_back(0x01);                       // START
    put_u(head, 3);                             // version a-string "1.0"
    head.insert(head.end(), {'1', '.', '0'});
    put_u(head, 0);                             // real type 0: positive int
    put_u(head, static_cast<uint64_t>(unit));
    for (int i = 0; i < 13; ++i) head.push_back(0);  // flag 0 + zero table
    if (std::fwrite(head.data(), 1, head.size(), m_file) != head.size()) {
        throw std::runtime_error("oasis writer: header write failed");
    }
}

OasisWriter::OasisWriter(const std::string& path,
                         const std::string& cell_name, int64_t unit,
                         int threads)
    : m_threads(threads) {
    write_head(path, unit);
    begin_cell(cell_name);
    flush();
}

OasisWriter::OasisWriter(const std::string& path, int64_t unit, int threads)
    : m_threads(threads) {
    write_head(path, unit);
}

OasisWriter::~OasisWriter() {
    if (m_file != nullptr && !m_closed) std::fclose(m_file);
}

void OasisWriter::flush() {
    if (m_buffer.empty()) return;
    if (std::fwrite(m_buffer.data(), 1, m_buffer.size(), m_file) !=
        m_buffer.size()) {
        throw std::runtime_error("oasis writer: write failed");
    }
    m_buffer.clear();
}

void OasisWriter::write_bytes(const void* data, size_t bytes) {
    flush();
    if (std::fwrite(data, 1, bytes, m_file) != bytes) {
        throw std::runtime_error("oasis writer: write failed");
    }
}

void OasisWriter::begin_cell(const std::string& name) {
    if (m_closed) throw std::runtime_error("oasis writer: cell after close");
    m_buffer.push_back(0x0E);                   // CELL by name
    put_u(m_buffer, name.size());
    m_buffer.insert(m_buffer.end(), name.begin(), name.end());
}

void OasisWriter::write_polygon(uint32_t layer, uint32_t datatype,
                                const int32_t* xs, const int32_t* ys,
                                size_t count) {
    if (count < 3u) return;
    put_polygon(m_buffer, layer, datatype, xs, ys, count);
    ++m_written;
    if (m_buffer.size() >= kFlushThreshold) flush();
}

void OasisWriter::write_placement(const std::string& child_name,
                                  const OasisPlacement& placement) {
    const bool array = placement.columns > 1u || placement.rows > 1u;
    // PLACEMENT record 18: the transformed form, so a magnification and an
    // arbitrary angle need no special case. C and N say the cell arrives as
    // a name string, X and Y that the position is explicit.
    m_buffer.push_back(0x12);
    m_buffer.push_back(static_cast<uint8_t>(
        0x80u | 0x20u | 0x10u | 0x04u | 0x02u |
        (array ? 0x08u : 0u) | (placement.mirror_x ? 0x01u : 0u)));
    put_u(m_buffer, child_name.size());
    m_buffer.insert(m_buffer.end(), child_name.begin(), child_name.end());
    put_real(m_buffer, placement.magnification);
    put_real(m_buffer, placement.angle_degrees);
    put_s(m_buffer, placement.x);
    put_s(m_buffer, placement.y);
    if (array) put_repetition(m_buffer, placement);
    if (m_buffer.size() >= kFlushThreshold) flush();
}

void OasisWriter::write_block(const std::vector<uint8_t>& block,
                              uint64_t polygons) {
    if (!block.empty()) {
        m_buffer.insert(m_buffer.end(), block.begin(), block.end());
    }
    m_written += polygons;
    if (m_buffer.size() >= kFlushThreshold) flush();
}

template <typename Int>
void OasisWriter::encode_layer(uint32_t layer, uint32_t datatype,
                               const Int* x, const Int* y,
                               const int64_t* sizes, size_t n) {
    if (m_closed) {
        throw std::runtime_error("oasis writer: add_layer after close");
    }
    if (n == 0) return;

    // The record prefix every polygon shares: POLYGON, info PXYDL,
    // layer, datatype, point-list type 4. Self-contained by design.
    const std::vector<uint8_t> prefix = layer_prefix(layer, datatype);

    // Vertex offsets, so any chunk knows where its coordinates start.
    std::vector<int64_t> voff(n + 1);
    voff[0] = 0;
    for (size_t i = 0; i < n; ++i) voff[i + 1] = voff[i] + sizes[i];

    const size_t chunks = (n + kChunkPolygons - 1) / kChunkPolygons;
    bool failed = false;
    // The encode of a chunk allocates, and an allocation that fails inside
    // the region would be std::terminate: the guard carries it past the
    // join. The write keeps its own flag -- the ordered block must run for
    // every chunk so the pipeline stays in step.
    common::RegionFailure failure;

#pragma omp parallel for ordered schedule(static, 1) \
    num_threads(m_threads > 0 ? m_threads : omp_get_max_threads())
    for (size_t c = 0; c < chunks; ++c) {
        const size_t p0 = c * kChunkPolygons;
        const size_t p1 = std::min(n, p0 + kChunkPolygons);
        std::vector<uint8_t> buf;
        failure.guard([&] {
            buf.reserve((voff[p1] - voff[p0]) * 5 +
                        (p1 - p0) * (prefix.size() + 12));
            for (size_t i = p0; i < p1; ++i) {
                const int64_t first = voff[i];
                const int64_t count = sizes[i];
                buf.insert(buf.end(), prefix.begin(), prefix.end());
                put_u(buf, static_cast<uint64_t>(count - 1));
                for (int64_t j = 1; j < count; ++j) {
                    put_g(buf,
                          static_cast<int64_t>(x[first + j]) - x[first + j - 1],
                          static_cast<int64_t>(y[first + j]) - y[first + j - 1]);
                }
                put_s(buf, static_cast<int64_t>(x[first]));
                put_s(buf, static_cast<int64_t>(y[first]));
            }
        });
#pragma omp ordered
        {
            // Bulk write, in chunk order -- megabytes per call. The buffer
            // of the streaming API drains first, so the two cannot cross.
            try {
                if (!failure.failed()) write_bytes(buf.data(), buf.size());
            } catch (const std::exception&) {
                failed = true;
            }
        }
    }
    failure.rethrow();
    if (failed) {
        throw std::runtime_error("oasis writer: polygon write failed");
    }
    m_written += n;
}

void OasisWriter::add_layer(uint32_t layer, uint32_t datatype,
                            const int32_t* x, const int32_t* y,
                            const int64_t* sizes, size_t polygon_count) {
    encode_layer(layer, datatype, x, y, sizes, polygon_count);
}

void OasisWriter::add_layer(uint32_t layer, uint32_t datatype,
                            const int64_t* x, const int64_t* y,
                            const int64_t* sizes, size_t polygon_count) {
    encode_layer(layer, datatype, x, y, sizes, polygon_count);
}

// Every polygon reads its first vertex, and a polygon with vertices reads all of them. The
// sizes are consecutive, so one running offset decides every read.
static void check_vertex_ranges(const int64_t* sizes, size_t n, size_t limit) {
    const int64_t bound = static_cast<int64_t>(std::min<size_t>(limit, INT64_MAX));
    int64_t first = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t count = sizes[i];
        if (first < 0 || first >= bound || (count > 0 && count > bound - first))
            throw std::invalid_argument("oasis writer: polygon sizes run outside the x/y vertex columns");
        first += count;
    }
}

// Each chunk of polygons reserves room for its records from the net vertex count of its
// sizes. A net count negative enough wraps that request past any vector, and the reserve then
// throws before a single coordinate is read: the same reserve is made here, in chunk order,
// ahead of the range check.
static void check_chunk_reserves(const int64_t* sizes, size_t n, size_t prefix_size) {
    std::vector<uint8_t> probe;
    uint64_t chunk_start = 0, running = 0;
    size_t first_polygon = 0;
    for (size_t p = 0; p < n; ++p) {
        running += static_cast<uint64_t>(sizes[p]);
        if ((p + 1) % kChunkPolygons != 0 && p + 1 != n) continue;
        const uint64_t request = (running - chunk_start) * 5u + (p + 1 - first_polygon) * (prefix_size + 12u);
        if (request > probe.max_size()) probe.reserve(request);
        chunk_start = running;
        first_polygon = p + 1;
    }
}

void OasisWriter::add_columns(uint32_t layer, uint32_t datatype, bool wide, const void* x, const void* y,
                              size_t x_length, size_t y_length, const int64_t* sizes, size_t polygon_count) {
    if (m_closed) {
        throw std::runtime_error("oasis writer: add_layer after close");
    }
    if (polygon_count == 0) return;
    if (x_length == 0 || y_length == 0) throw std::out_of_range("Out of bounds on buffer access (axis 0)");
    check_chunk_reserves(sizes, polygon_count, layer_prefix(layer, datatype).size());
    check_vertex_ranges(sizes, polygon_count, std::min(x_length, y_length));
    if (wide)
        encode_layer(layer, datatype, static_cast<const int64_t*>(x), static_cast<const int64_t*>(y), sizes,
                     polygon_count);
    else
        encode_layer(layer, datatype, static_cast<const int32_t*>(x), static_cast<const int32_t*>(y), sizes,
                     polygon_count);
}

size_t OasisWriter::close() {
    if (m_closed) return m_written;
    flush();
    uint8_t end[256] = {0};
    end[0] = 0x02;                 // END, zero padding, scheme 0
    if (std::fwrite(end, 1, sizeof(end), m_file) != sizeof(end)) {
        throw std::runtime_error("oasis writer: END write failed");
    }
    std::fclose(m_file);
    m_file = nullptr;
    m_closed = true;
    return m_written;
}

}  // namespace davinci::io
