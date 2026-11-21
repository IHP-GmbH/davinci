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

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common/types.hpp"

// A GDSII WRITER, streaming and record-at-a-time.
//
// It exists because the tools that convert a report back into a layout all
// went through a general-purpose layout library, which builds an in-memory
// object per shape before writing any of them. That is the entire cost of
// lyrdb_to_gds: 11.2 GB to turn a 4.1 GB report into a 1.3 GB file.
//
// Nothing here holds a layout. A cell is opened, its shapes and instances are
// written as they arrive, and the cell is closed; the only state is the
// output buffer, which flushes on a fixed threshold. Peak memory is the
// caller's data plus that buffer.
//
// R1 IS PRESERVED. Coordinates go out as the int32 GDS records they already
// are. The one float in the format is UNITS, which is metadata about the
// grid rather than a coordinate, and is written from the integer dbu.
namespace davinci::io {

// GDS records carry an int16 byte count including the 4-byte header, so a
// single record holds at most 65,532 bytes of payload -- 8,191 XY points, and
// the reason a boundary is capped at 8,190 vertices plus the closing repeat.
inline constexpr size_t kGdsMaxRecordBytes = 65532;
inline constexpr uint32_t kGdsMaxBoundaryPoints = 8190;

// One instance to write. Mirrors hierarchy::InstanceRef, kept separate so the
// writer depends on no hierarchy type and can be used to write any layout.
struct GdsInstance {
    uint32_t child_index = 0;      // index into the cell name table
    int64_t x = 0;
    int64_t y = 0;
    bool mirror_x = false;         // STRANS bit 15
    double angle_degrees = 0.0;
    double magnification = 1.0;
    // An AREF when columns*rows > 1, and then the steps are the FULL lattice
    // vectors as GDS wants them: the third and second XY points are the
    // column and row extents, not the per-step delta.
    uint16_t columns = 1;
    uint16_t rows = 1;
    int64_t column_step_x = 0;
    int64_t column_step_y = 0;
    int64_t row_step_x = 0;
    int64_t row_step_y = 0;
};

// A BLOCK OF BOUNDARY RECORDS BUILT OFF-THREAD.
//
// Every boundary is a self-contained run of records — BOUNDARY, LAYER,
// DATATYPE, XY, ENDEL — so a worker can encode a batch of polygons into its
// own buffer and the caller decides the file order purely by the order it
// splices the blocks back in. That is what lets a report-to-layout conversion
// use every core without the output depending on the thread count (R6).
//
// It holds the fracture logic too, so there is exactly one implementation of
// it: GdsWriter::write_polygon is this class over the writer's own buffer.
class GdsPolygonBlock {
public:
    explicit GdsPolygonBlock(std::vector<uint8_t>& out) noexcept
        : m_out(out) {}

    // One polygon, as a closed ring WITHOUT the repeated first point.
    // Fractured, not truncated, past the vertex cap — see write_polygon.
    void polygon(int32_t layer, int32_t datatype,
                 const int32_t* xs, const int32_t* ys, size_t count);

    [[nodiscard]] uint64_t polygons() const noexcept { return m_polygons; }
    [[nodiscard]] uint64_t records() const noexcept { return m_records; }
    [[nodiscard]] uint64_t fractured() const noexcept { return m_fractured; }

private:
    // Recursive half-plane fracture for a ring over the boundary point limit.
    void split(int32_t layer, int32_t datatype,
               const int32_t* xs, const int32_t* ys, size_t count, int depth);
    void record(uint16_t record_type, const void* payload, size_t bytes);
    void record_empty(uint16_t record_type);
    void record_i16(uint16_t record_type, int16_t value);

    std::vector<uint8_t>& m_out;
    uint64_t m_polygons = 0;
    uint64_t m_records = 0;
    uint64_t m_fractured = 0;
};

class GdsWriter {
public:
    // dbu is units per micron, as the rest of the engine holds it. The GDS
    // UNITS record wants user-units-per-dbunit and METRES-per-dbunit, and
    // getting the second one wrong is what made every coordinate of a
    // non-micron file 1000x out when it was read back -- so both are derived
    // here from the one integer.
    GdsWriter(const std::string& path, int64_t units_per_micron,
              const std::string& library_name);
    ~GdsWriter();

    GdsWriter(const GdsWriter&) = delete;
    GdsWriter& operator=(const GdsWriter&) = delete;

    void begin_cell(const std::string& name);
    void end_cell();

    // One polygon, as a closed ring WITHOUT the repeated first point (the
    // writer adds it, because GDS requires the ring to close explicitly).
    //
    // FRACTURED, NOT TRUNCATED, past the vertex cap: a ring too large for one
    // record is split into pieces that tile the original, so AREA SURVIVES
    // even though the polygon count does not. Truncating instead would drop
    // the largest shapes silently, which is exactly the trap that makes
    // comparing two designs through GDS unsafe.
    void write_polygon(int32_t layer, int32_t datatype,
                       const int32_t* xs, const int32_t* ys, size_t count);

    // Splice a block encoded by GdsPolygonBlock, with its counters. The block
    // must have been built while this cell was open.
    void write_block(const std::vector<uint8_t>& block, uint64_t polygons,
                     uint64_t records, uint64_t fractured);

    void write_instance(const std::string& child_name,
                        const GdsInstance& instance);

    // Flush and close. Called by the destructor; call it directly to see an
    // I/O error as an exception rather than in a destructor.
    void finish();

    [[nodiscard]] uint64_t polygons_written() const noexcept {
        return m_polygons;
    }
    [[nodiscard]] uint64_t records_written() const noexcept {
        return m_records;
    }
    [[nodiscard]] uint64_t fractured() const noexcept { return m_fractured; }

private:
    void record(uint16_t record_type, const void* payload, size_t bytes);
    void record_empty(uint16_t record_type);
    void record_i16(uint16_t record_type, int16_t value);
    void record_string(uint16_t record_type, const std::string& text);
    void write_xy(const int32_t* xs, const int32_t* ys, size_t count);
    void flush_if_full();
    void flush();

    int m_fd = -1;
    std::string m_path;
    std::vector<uint8_t> m_buffer;
    int64_t m_units_per_micron = 1000;
    bool m_in_cell = false;
    bool m_finished = false;
    uint64_t m_polygons = 0;
    uint64_t m_records = 0;
    uint64_t m_fractured = 0;
};

} // namespace davinci::io
