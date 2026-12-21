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
//
// A generic OASIS writer (SEMI P39), polygons only.
//
// SCOPE. One top cell, any number of polygon layers, rings of any vertex
// count -- OASIS has no 8,190-point cap, which is exactly why the flat
// dump is OASIS and not GDS. Uncompressed (no CBLOCK), no properties, no
// repetitions: every polygon is one explicit POLYGON record with a type-4
// point list (two-integer g-deltas, so arbitrary-angle geometry writes
// exactly). Layer and datatype are written on EVERY record -- two bytes
// buys records that are fully self-contained, and self-contained records
// are what make the encoder parallel.
//
// MULTI-THREADED, BULK-WRITTEN. The polygon list splits at polygon
// boundaries into fixed-size chunks; OpenMP encodes chunks concurrently
// into private buffers and an ordered section streams them to the file
// IN ORDER as megabyte-scale fwrite calls. Coordinates come in at the
// run width -- int32 or int64 pointers, no widening copy anywhere.
//
// HIERARCHY. The flat dump above is one CELL opened by the constructor.
// A layout of many cells opens each with begin_cell() and places children
// with write_placement(); nothing is expanded, an array stays one record
// with its repetition. Every record still carries its layer, datatype and
// absolute position explicitly, so no record depends on a modal value set
// by another one -- which is what keeps the encoding order-free.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace davinci::io {

// One placement of a child cell. Mirrors hierarchy::InstanceRef, kept
// separate so the writer depends on no hierarchy type. The steps are the
// PER-PLACEMENT deltas of the lattice, not its extent.
struct OasisPlacement {
    int64_t x = 0;
    int64_t y = 0;
    bool mirror_x = false;          // flipped about the x-axis, before rotation
    double angle_degrees = 0.0;
    double magnification = 1.0;
    uint32_t columns = 1;
    uint32_t rows = 1;
    int64_t column_step_x = 0;
    int64_t column_step_y = 0;
    int64_t row_step_x = 0;
    int64_t row_step_y = 0;
};

// A BLOCK OF POLYGON RECORDS BUILT OFF-THREAD.
//
// Same contract as GdsPolygonBlock: self-contained records into a caller's
// buffer, so workers encode concurrently and the splice order alone decides
// the file order (R6). OASIS has no vertex cap, so nothing fractures.
class OasisPolygonBlock {
public:
    explicit OasisPolygonBlock(std::vector<uint8_t>& out) noexcept
        : m_out(out) {}

    // Signed layer and datatype to match GdsPolygonBlock, since a caller
    // that can write either format holds one of these behind the same call.
    // OASIS has no negative layer, so one is an error rather than a wrap.
    void polygon(int32_t layer, int32_t datatype,
                 const int32_t* xs, const int32_t* ys, size_t count);

    [[nodiscard]] uint64_t polygons() const noexcept { return m_polygons; }

private:
    std::vector<uint8_t>& m_out;
    uint64_t m_polygons = 0;
};

class OasisWriter {
public:
    // Opens the file and writes magic, START (version "1.0", unit = grid
    // steps per micron, offset-flag 0 with an all-zero table) and the
    // CELL record. threads = 0 lets OpenMP use every core.
    OasisWriter(const std::string& path, const std::string& cell_name,
                int64_t unit, int threads = 0);
    // The same, with NO cell open: for a multi-cell layout, where each cell
    // is opened by begin_cell().
    OasisWriter(const std::string& path, int64_t unit, int threads = 0);
    ~OasisWriter();

    OasisWriter(const OasisWriter&) = delete;
    OasisWriter& operator=(const OasisWriter&) = delete;

    // One layer's polygons: x/y vertex columns at the run width, ring
    // order; sizes[i] = vertices of polygon i, consecutive.
    void add_layer(uint32_t layer, uint32_t datatype,
                   const int32_t* x, const int32_t* y,
                   const int64_t* sizes, size_t polygon_count);
    void add_layer(uint32_t layer, uint32_t datatype,
                   const int64_t* x, const int64_t* y,
                   const int64_t* sizes, size_t polygon_count);

    // The same layer from typed columns whose lengths are known: dispatches on the
    // width, refuses a layer whose polygon sizes would read outside the vertex
    // columns, and skips an empty layer. x and y are int32 or int64 per `wide`.
    void add_columns(uint32_t layer, uint32_t datatype, bool wide, const void* x, const void* y,
                     size_t x_length, size_t y_length, const int64_t* sizes, size_t polygon_count);

    // A CELL record. OASIS has no cell terminator: a cell runs until the
    // next CELL or the END record.
    void begin_cell(const std::string& name);

    // One polygon into the cell that is open, buffered.
    void write_polygon(uint32_t layer, uint32_t datatype,
                       const int32_t* xs, const int32_t* ys, size_t count);

    // One child placement, arrays kept as a repetition.
    void write_placement(const std::string& child_name,
                         const OasisPlacement& placement);

    // Splice a block encoded by OasisPolygonBlock, with its count.
    void write_block(const std::vector<uint8_t>& block, uint64_t polygons);

    // END record (its mandatory 256 bytes, validation scheme 0) and
    // fclose. Returns the total polygons written.
    size_t close();

private:
    template <typename Int>
    void encode_layer(uint32_t layer, uint32_t datatype, const Int* x,
                      const Int* y, const int64_t* sizes, size_t n);
    void write_head(const std::string& path, int64_t unit);
    // Everything the streaming API emits goes through the buffer, and
    // anything written straight to the file drains it first, so the two
    // paths cannot interleave out of order.
    void write_bytes(const void* data, size_t bytes);
    void flush();

    std::FILE* m_file = nullptr;
    std::vector<uint8_t> m_buffer;
    size_t m_written = 0;
    int m_threads = 0;
    bool m_closed = false;
};

}  // namespace davinci::io
