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

#include <cstdint>

#include "common/types.hpp"
#include <string>
#include <vector>

// Opening a layout walks geometry payloads once for names, placements, local
// counts, bounds and the widest raw coordinate. Streams use one input buffer;
// images borrow payload views. With multiple threads, a serial header scan
// cuts large structures at element boundaries, then a fixed std::thread pool
// walks the chunks, largest first. Chunk size targets four chunks per worker,
// with a 1 MiB minimum. Inputs smaller than one chunk per worker stay serial.
// Boundaries use a constant-space counter; paths retain one centreline and
// transient stroke, bounded by the 16-bit record length (at most 8191 points).
// Besides the output, each chunk retains O(Kchunk + placements) partials;
// each worker has O(Kmax + distinct child names + one path) scratch. The
// header pass reserves placement capacity exactly. Ordered merging releases
// consumed partials and retains no per-shape list. Index/order storage is
// O(cells + chunks), with name views borrowing the image. Interned names are
// owned once per worker; merging uses O(sum Uthread) entries, never one per
// placement. No image copy is retained.
// Areas are regrouped only when their common binary grid proves every sum
// exact. Otherwise the affected cell's geometry is replayed in serial order
// with O(keys + one path) scratch, without another placement/name table.
// For R records, P points, H chunks, Kchunk keys and U = sum Uthread, work is
// O(R + P + sum Kchunk log Kchunk + H log H + U log U + placements), expected
// for hashing (plus path stroking). Indexing and ordered merging are serial;
// an area replay adds at most one geometry walk per affected cell.

namespace davinci::io {

// KLayout stores a PCell's parameters in a cell of this name and consumes it
// when it reads the file back: the cell is metadata about how the layout was
// GENERATED, not part of the layout. It is a real cell in the byte stream, so
// a reader taking the stream at face value keeps it -- and then two things
// are wrong at once. It is never placed, so it reads as a TOP CELL the design
// does not have; and it holds a reference to the cell it describes, so that
// cell looks placed one extra time and is not a top cell when it should be.
//
// Both readers drop it, and the GDS probe additionally does not count its
// reference, or removing the cell would leave a design with no top at all.
//
// Measured on a photonics corpus: 47 comparisons failed on this alone, the
// report naming a cell the same layout read through KLayout did not contain.
[[nodiscard]] inline bool is_pcell_context_cell(
    const std::string& name) noexcept {
    return name == "$$$CONTEXT_INFO$$$";
}

struct ProbedPlacement {
    // Ordinal into LayoutProbe::ref_names -- the child's NAME, interned once
    // however many thousand placements cite it. A string here made every
    // record carry its own heap allocation; kInvalidRefName marks a
    // malformed element that never named a child.
    uint32_t child = 0xFFFFFFFFu;

    // THE RECORD, AS THE FILE STATES IT. The probe was already walking every
    // byte of an SREF/AREF -- name, flags, reals, COLROW, XY -- and keeping
    // only the origins box. Keeping the fields costs nothing extra to read
    // and makes the probe the single source of the instance tables: no
    // second walk over the file ever decodes a placement again.
    bool is_aref = false;
    uint16_t strans = 0;          // GDS STRANS; bit 15 = mirror about x
    double magnification = 1.0;
    double angle_degrees = 0.0;
    uint16_t columns = 1;         // AREF COLROW; 1/1 for an SREF
    uint16_t rows = 1;
    common::Point origin {0, 0};
    // AREF lattice steps, derived exactly as the format defines them:
    // (column-end - origin) / columns, (row-end - origin) / rows.
    common::Point col_step {0, 0};
    common::Point row_step {0, 0};
};

// ONE LAYER'S SHARE OF ONE CELL'S OWN GEOMETRY, counted as a layer read will
// hold it -- not as the file writes it. The read drops a ring's repeated
// points and its closing point, refuses a ring of fewer than three points or
// of zero area, and strokes a path into its outline; the counts follow the
// same rules so that the planner's estimates rest on the numbers the read
// will produce.
//
// `polygons` and `points` are exact for every closed shape (GDS BOUNDARY and
// BOX, OASIS RECTANGLE and POLYGON). The outline of a stroked path, an OASIS
// trapezoid or an OASIS circle is not known without building it, so its
// points are an estimate; `estimated_points` says how many of `points` are
// that estimate, and the polygon count stays exact for them too.
//
// `x0 .. y1` bound the kept shapes in the cell's own frame (empty, x0 > x1,
// when nothing is kept): a closed shape's points, a path's centre line grown
// by a conservative stroke enclosure, an OASIS record's box over its
// repetition. Path acceptance and GDS stroke bounds use transient outlines;
// boundaries need only the streamed coordinates.
//
// `shape_box_area` sums every kept shape's own box area (dbu^2, as a double:
// a sum of up to 2^63 squares does not fit an integer): over the cell's box
// area it is the FILL RATIO that tells a compact cell (a standard cell, whose
// box is a fair footprint) from a sprawling one (a power grid or a routing
// layer, whose box covers the design and must never stand for its shapes).
//
// 104 bytes per (cell, layer) pair the file actually uses.
struct LayerTally {
    uint32_t key = 0;               // (layer << 16) | datatype
    uint64_t polygons = 0;
    uint64_t points = 0;
    uint64_t estimated_points = 0;
    int64_t x0 = 1;
    int64_t y0 = 1;
    int64_t x1 = 0;
    int64_t y1 = 0;
    double shape_box_area = 0.0;
    // THE REFERENCE'S BOX of this layer's shapes in this cell (its
    // Shapes::bbox, what its DRC `extent` is built from), empty while kx0 > kx1:
    // every boundary of three or more points as written (zero area included),
    // every path's outline box by the reference's own rule (square ends, round
    // ones too; zero width included) -- not the read's yield above. GDS only;
    // an OASIS layout's comes from its index (hierarchy/klayout_extent).
    int64_t kx0 = 1;
    int64_t ky0 = 1;
    int64_t kx1 = 0;
    int64_t ky1 = 0;

    // Widen the box to cover [bx0, bx1] x [by0, by1]. O(1).
    void cover(int64_t bx0, int64_t by0, int64_t bx1, int64_t by1) noexcept {
        if (bx0 > bx1 || by0 > by1) return;
        if (x0 > x1) {
            x0 = bx0; y0 = by0; x1 = bx1; y1 = by1;
            return;
        }
        if (bx0 < x0) x0 = bx0;
        if (by0 < y0) y0 = by0;
        if (bx1 > x1) x1 = bx1;
        if (by1 > y1) y1 = by1;
    }
    // The same for the reference's box. O(1).
    void cover_k(int64_t bx0, int64_t by0, int64_t bx1, int64_t by1) noexcept {
        if (bx0 > bx1 || by0 > by1) return;
        if (kx0 > kx1) {
            kx0 = bx0; ky0 = by0; kx1 = bx1; ky1 = by1;
            return;
        }
        if (bx0 < kx0) kx0 = bx0;
        if (by0 < ky0) ky0 = by0;
        if (bx1 > kx1) kx1 = bx1;
        if (by1 > ky1) ky1 = by1;
    }
};

// Bound a GDS stroke with the decoder's join, cap and rounding rules. The
// legacy centreline envelope is retained where larger. Width and extensions
// are GDS int32 magnitudes/values; scratch is O(centreline points).
[[nodiscard]] LayerTally gds_path_tally(const common::Ring& centerline,
                                       uint16_t path_type, int64_t width,
                                       int64_t begin_extension, int64_t end_extension);

// WHAT A READ KEEPS OF ONE POINT SEQUENCE, counted as the points stream past
// -- without holding them. Both readers treat a shape's points the same way
// (cell_layer_decoder.cpp, oasis_polygon_processor.cpp): runs of equal
// adjacent points collapse to one; a closed ring also drops a last point
// that returns to the first, and is refused below three points or when its
// signed area is zero. This keeps three points (the first, the previous kept
// one, the box) and the area sum, in the readers' own form -- the shoelace
// rebased on the first point, taken modulo 2^64 (common::signed_area_2x) --
// so every answer is the reader's. A returning last point adds a zero term
// to the sum, so dropping it later changes nothing. Translation changes none
// of the answers. O(1) per point, no allocation.
class RingCounter {
public:
    // Note the next point. O(1).
    void add(int64_t x, int64_t y) noexcept {
        if (m_distinct == 0) {
            m_first_x = m_prev_x = x;
            m_first_y = m_prev_y = y;
            m_distinct = 1;
            m_x0 = m_x1 = x;
            m_y0 = m_y1 = y;
            return;
        }
        if (x == m_prev_x && y == m_prev_y) return;
        ++m_distinct;
        if (x < m_x0) m_x0 = x;
        if (x > m_x1) m_x1 = x;
        if (y < m_y0) m_y0 = y;
        if (y > m_y1) m_y1 = y;
        if (m_distinct >= 3u) {
            const uint64_t fx = static_cast<uint64_t>(m_first_x);
            const uint64_t fy = static_cast<uint64_t>(m_first_y);
            const uint64_t ax = static_cast<uint64_t>(m_prev_x) - fx;
            const uint64_t ay = static_cast<uint64_t>(m_prev_y) - fy;
            const uint64_t bx = static_cast<uint64_t>(x) - fx;
            const uint64_t by = static_cast<uint64_t>(y) - fy;
            m_area_2x += ax * by - ay * bx;
        }
        m_prev_x = x;
        m_prev_y = y;
    }

    // Points after equal neighbours collapse: a path's centre line as the
    // stroker receives it.
    [[nodiscard]] uint64_t distinct_points() const noexcept { return m_distinct; }
    // Points of the closed ring the reader keeps (before refusing it).
    [[nodiscard]] uint64_t closed_ring_points() const noexcept {
        const bool returns = m_distinct > 1u && m_prev_x == m_first_x &&
                             m_prev_y == m_first_y;
        return m_distinct - (returns ? 1u : 0u);
    }
    // Whether the reader keeps the sequence as a closed ring.
    [[nodiscard]] bool closed_ring_kept() const noexcept {
        return closed_ring_points() >= 3u && m_area_2x != 0u;
    }
    [[nodiscard]] bool empty() const noexcept { return m_distinct == 0; }
    [[nodiscard]] int64_t x0() const noexcept { return m_x0; }
    [[nodiscard]] int64_t y0() const noexcept { return m_y0; }
    [[nodiscard]] int64_t x1() const noexcept { return m_x1; }
    [[nodiscard]] int64_t y1() const noexcept { return m_y1; }

private:
    int64_t m_first_x = 0, m_first_y = 0;
    int64_t m_prev_x = 0, m_prev_y = 0;
    int64_t m_x0 = 0, m_y0 = 0, m_x1 = 0, m_y1 = 0;
    uint64_t m_distinct = 0;
    uint64_t m_area_2x = 0;
};

// One text layer's labels in one cell: how many a label read will return.
struct LabelTally {
    uint32_t key = 0;               // (layer << 16) | texttype
    uint64_t texts = 0;
    // The texts' points' box (the reference counts a text as its point),
    // empty while kx0 > kx1. GDS only, as LayerTally's.
    int64_t kx0 = 1;
    int64_t ky0 = 1;
    int64_t kx1 = 0;
    int64_t ky1 = 0;
    void cover_k(int64_t bx0, int64_t by0, int64_t bx1, int64_t by1) noexcept {
        if (bx0 > bx1 || by0 > by1) return;
        if (kx0 > kx1) {
            kx0 = bx0; ky0 = by0; kx1 = bx1; ky1 = by1;
            return;
        }
        if (bx0 < kx0) kx0 = bx0;
        if (by0 < ky0) ky0 = by0;
        if (bx1 > kx1) kx1 = bx1;
        if (by1 > ky1) ky1 = by1;
    }
};

// Estimated outline points of a stroked path whose centre line has
// `distinct_points` points after repeated points are dropped: two per centre
// point (each side runs once along the line), and a round end replaced by
// the stroker's arc. A bend the stroker cuts or extends adds one or two
// points, so this is a lower estimate on bent paths and exact on straight
// ones. O(1).
[[nodiscard]] uint64_t estimated_path_outline_points(uint64_t distinct_points,
                                                     bool round_ends) noexcept;

struct ProbedCell {
    std::string name;
    uint64_t offset = 0;   // byte offset of BGNSTR
    uint64_t size = 0;     // bytes through ENDSTR
    bool referenced = false;
    std::vector<ProbedPlacement> places;

    // WHICH LAYERS THIS CELL CARRIES, sorted and unique -- the index that
    // makes a layer read cheap. Without it every layer read must decode every
    // cell's span to find out whether that cell has anything on the layer, so
    // a seven-layer stack walks the whole file seven times.
    //
    // These cost the probe two bytes per element: LAYER and DATATYPE are
    // 2-byte payloads it was already skipping past. Payloads are walked once.
    std::vector<uint32_t> layer_keys;   // (layer << 16) | datatype
    std::vector<uint32_t> label_keys;   // (layer << 16) | texttype
    // THIS CELL'S OWN GEOMETRY, counted as the probe passes it: how
    // many elements it holds and how many vertices those carry. LOCAL
    // -- a cell placed a thousand times still counts once, which is the
    // point of the number.
    //
    // Only the OASIS reader used to fill the CellRecord fields these
    // feed, so `cells.local_polygons` and `totals()` answered ZERO for
    // every GDS layout, silently, which is the shape of failure that
    // gets believed.
    uint64_t local_elements = 0;
    uint64_t local_vertices = 0;

    // The same geometry split by layer, sorted by key: `layer_keys` lists
    // exactly the keys here (a layer whose every shape the read would drop
    // still appears, with zero polygons, because the decoder still visits
    // the cell for it). See LayerTally.
    std::vector<LayerTally> layer_tallies;
    std::vector<LabelTally> label_tallies;
};

struct LayoutProbe {
    // How many PCell context cells were dropped -- see
    // is_pcell_context_cell. Reported so a run says what it removed.
    size_t context_cells_dropped = 0;

    int64_t dbu = 1;
    std::vector<ProbedCell> cells;
    std::vector<size_t> top_cells;   // indices into `cells`
    // SANCTIONED open product (R9 addendum): the widest |x-or-y| the file
    // shows -- the number the dynamic width story reads.
    int64_t max_abs_coord = 0;
    uint64_t records_seen = 0;
    uint64_t payload_bytes_skipped = 0;
    // Instance/AREF records FOUND in the file, counted at the element
    // header. The rows kept on the cells must match: every found record
    // either becomes exactly one ProbedPlacement or is a malformed element
    // (no SNAME/XY), and the difference is reported, never silent.
    uint64_t sref_records = 0;
    uint64_t aref_records = 0;
    // AREF lattices whose end-corner span was NOT a whole multiple of the
    // count -- the step was rounded to nearest (integer remainder decides,
    // common::div_round_nearest). GDS guarantees zero; reported when a file
    // breaks the guarantee.
    uint64_t aref_step_remainders = 0;
    // The interned child-name table ProbedPlacement::child indexes into.
    std::vector<std::string> ref_names;
};

inline constexpr uint32_t kInvalidRefName = 0xFFFFFFFFu;

// Walk a GDS file's records once and return its structure: the cells, their
// placements, the layer keys each cell carries, the dbu and the widest
// coordinate. Throws std::runtime_error for a file that is not a whole,
// well-formed library -- cut short, without UNITS or ENDLIB, or defining one
// structure name twice (a placement by that name could mean either
// definition; the reader refuses the file as KLayout 0.30.9 does).
[[nodiscard]] LayoutProbe probe_gds(const std::string& path);

// Probe borrowed image bytes, which must outlive the call. No buffering or
// inflation is repeated. threads <= 0 uses the OpenMP maximum when available,
// otherwise hardware_concurrency (at least one); 1 uses the serial walk.
// Workers use std::thread in either build. Large cells split into independent
// element-aligned chunks; unusual record ordering is walked serially to retain
// state and error precedence. Names, placements and cells retain file order.
// Same fields and errors as probe_gds; `path` names the source in diagnostics.
[[nodiscard]] LayoutProbe probe_gds_bytes(const uint8_t* data, size_t size,
                                          const std::string& path, int threads = 0);


// Compose each cell's TOTAL extent from its own geometry and the cells it
// places, mark the top cells, and derive the layout's placed extent.
//
// Shared by both probes deliberately: this is where the width decision's
// input is computed, and two copies of it would be two chances to disagree.
// Expects `cells` (with `name`, `local` and `places`) to be filled in.
// WHAT A FILE ACTUALLY IS, from its first bytes rather than its name.
//
// A corpus contains GDS files named .oas -- eight of them here, all real
// tapeout submissions. KLayout reads them because it looks at the content;
// a reader that dispatches on the extension refuses a file every other tool
// accepts. The name is a hint, the magic is the fact.
//
// Transparently handles gzip: a .gds.gz is sniffed by inflating its first
// bytes, not by trusting the two extensions it carries.
enum class LayoutFormat : uint8_t { Gds, Oasis, Unknown };

[[nodiscard]] LayoutFormat detect_layout_format(const std::string& path);
[[nodiscard]] const char* layout_format_name(LayoutFormat format);

// What the NAME claims, for comparison against what detect found.
[[nodiscard]] LayoutFormat layout_format_from_name(const std::string& path);

} // namespace davinci::io
