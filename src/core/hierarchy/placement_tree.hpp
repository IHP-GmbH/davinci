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

// THE PLACEMENT TREE: one per open layout, built once after the open, never
// per layer. It answers every question about the cell graph that a flatten,
// a count or a box pass asks -- levels, the settled top, which cells the top
// reaches, how many times each cell appears flat -- and it walks the
// occurrences of a cell lazily, so nothing ever holds every flat placement.
//
// IT DOES NOT COPY THE PLACEMENTS. The open already holds them, one row per
// SREF and one per AREF lattice, in DesignRegistry's tables; the tree VIEWS
// those rows and adds two index columns over them (by parent, by child). A
// lattice stays the symbolic row it is: its sites are computed when they are
// walked and stored nowhere. Bytes the tree adds, per element:
//
//   SREF row        8 B  (4 B by-parent index + 4 B by-child index)
//   AREF row        8 B  (the same two indices; the lattice is never expanded)
//   cell           27 B  (level 2 B, reached 1 B, multiplicity 8 B, and 8 B
//                        of CSR offset in each of the two indices)
//   variant         4 B  (its cell, so the walk never reads the registry's
//                        string-carrying records)
//   (cell, layer)  while a layer expands (transient): 13 B per STORED ring
//                        (ring order 4 B, vertex offset 8 B, winding 1 B),
//                        +32 B per stored ring and per cell for the boxes of
//                        a windowed expansion, 32 B per placement row into a
//                        cell with content, 72 B per unit of parallel work
//
// The rows themselves stay where the open put them: 24 B (int32 run) / 32 B
// (int64 run) per SREF and 48 / 72 B per AREF, in the store, once.
//
// TRANSFORMS. A placement's linear part -- rotation, magnification, mirror --
// lives in the store's variant table (CellTransRegistry), which carries
// non-orthogonal and magnified rows as well as the eight orthogonal ones; the
// translation lives on the row. Composition and application follow the
// engine's transform algebra (release 1.2.0's
// python/davinci/compute/transform.py, now port::p5::transform) operation for
// operation, so a flatten through this tree agrees byte for byte with that
// release's:
//
//   angle  = (angle_parent + (mirror_parent ? -angle_child : angle_child))
//            remainder 360
//   mag    = mag_child * mag_parent
//   mirror = mirror_child XOR mirror_parent
//   offset = parent's linear part applied to the child's offset, plus the
//            parent's offset (at the run's width, wrapping two's complement)
//
// An orthogonal linear part (angle a whole multiple of 90 degrees, magnification
// exactly 1) is applied by sign and swap in integers. Any other is applied in
// float64 and rounded once, half away from zero, through matrix entries
// (a, b, c, d) held per DISTINCT composed linear part: the tree computes the
// closure of linear parts reachable from the top at build time, each with
// linear_entries(part) -- the same entries every other path of the engine
// applies, so all of them round a rotated vertex alike.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "common/coord_width.hpp"
#include "hierarchy/layout_database.hpp"

namespace davinci::hierarchy {

// The linear part of a transform, in the variant table's units: degrees
// counter-clockwise, a plain magnification factor, mirror about x first.
struct LinearPart {
    double angle_degrees = 0.0;
    double magnification = 1.0;
    bool mirror = false;
};

// The float64 matrix of a NON-orthogonal linear part: x' = a x + b y,
// y' = c x + d y, before the single rounding.
struct LinearEntries {
    double a = 1.0;
    double b = 0.0;
    double c = 0.0;
    double d = 1.0;
};

// The float64 matrix of a linear part: a = cos(angle) * mag, b = -sin(angle)
// * mag * s, c = sin(angle) * mag, d = cos(angle) * mag * s, where s is -1
// for a mirror and +1 otherwise, and cos / sin are the C library's of the
// angle in radians (degrees * (pi / 180)).
//
// THE ONE DEFINITION OF THESE ENTRIES. The tree, the variant matrices the
// bindings hand to the host and device code, and every path that applies a
// rotation take them from here: two implementations of cos may differ in the
// last bit (a vectorised cos does on about 0.4 % of angles), and that bit
// moves a rounded vertex on a tie, so one rotated shape would land a dbu
// apart on two paths of the same run. O(1).
[[nodiscard]] LinearEntries linear_entries(const LinearPart& part) noexcept;

// linear_entries over columns: row i of (angle_degrees, magnification,
// mirror) -> a[i], b[i], c[i], d[i]. mirror is 0 or not; the four outputs
// hold `count` doubles each. O(count); no allocation.
void linear_entries_columns(const double* angle_degrees, const double* magnification,
                            const uint8_t* mirror, std::size_t count, double* a, double* b,
                            double* c, double* d) noexcept;

// Same batch for selected source rows, in the supplied order.
void linear_entries_columns(const double* angle_degrees, const double* magnification,
                            const uint8_t* mirror, std::size_t count, double* a, double* b,
                            double* c, double* d, const int64_t* rows, std::size_t source_count);

// The absolute transform of one occurrence of a cell: its composed linear
// part, what applying it needs, and its offset at the run's width T.
template <typename T>
struct PlacedTransform {
    LinearPart linear;
    // Orthogonal parts are applied as an integer matrix of 0 and +-1 (a
    // quarter turn after an optional mirror); `entries` is read only for the
    // rest. Held BY VALUE: a transform lives in one frame of one walk, and a
    // pointer into the tree's table would be shared state for no gain.
    bool orthogonal = true;
    int8_t m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    LinearEntries entries;
    T dx = 0;
    T dy = 0;
    // THE EXACT DISPLACEMENT, before any rounding. Below a placement that is
    // not orthogonal, a child's offset taken through the parent's linear part
    // is fractional; `dx` / `dy` hold it rounded (for boxes and the orthogonal
    // walk) and these keep the fraction, so a non-orthogonal transform places
    // a point as round(linear(p) + displacement) -- one rounding per point for
    // the whole chain, as a composed placement does -- instead of rounding the
    // displacement at every level and the point again. Equal to dx / dy
    // whenever every level above is orthogonal. 16 B per transform.
    double fx = 0.0;
    double fy = 0.0;
};

// A closed axis-aligned box at 64 bits: a query window, or a cell's or a
// ring's extent. Empty when x0 > x1.
struct CoordBox {
    int64_t x0 = 1;
    int64_t y0 = 1;
    int64_t x1 = 0;
    int64_t y1 = 0;
    [[nodiscard]] bool empty() const noexcept { return x0 > x1 || y0 > y1; }
    [[nodiscard]] bool touches(const CoordBox& other) const noexcept {
        return !empty() && !other.empty() && x0 <= other.x1 && other.x0 <= x1 &&
               y0 <= other.y1 && other.y0 <= y1;
    }
};

// A SET OF QUERY WINDOWS, closed boxes: a windowed expansion keeps what
// touches ANY of them. A partner that frames the die -- a seal ring -- is
// asked as the boxes that cover its band, never as its own box, which is the
// die. Up to kScannedWindows windows are tested one by one; past that they
// are binned on a uniform grid over their extent, each window entered in
// every bin it covers (a window over more than kMostBinsPerWindow bins goes
// on a list every query scans instead), so a query reads only the bins its
// box covers -- or every window, when its box covers more bins than there
// are windows. Memory: 32 B per window, 4 B per (window, bin) entry, 8 B per
// bin; the grid holds about one bin per window.
class WindowSet {
public:
    WindowSet() = default;

    // The non-empty boxes of boxes[0, count), indexed. O(count + entries).
    WindowSet(const CoordBox* boxes, std::size_t count);

    // Whether the closed box `box` shares a point with one of the windows.
    // False for an empty box and for an empty set. Thread-safe (read only).
    [[nodiscard]] bool touches(const CoordBox& box) const noexcept;

    // The windows kept (the non-empty ones given).
    [[nodiscard]] std::size_t size() const noexcept { return m_boxes.size(); }

private:
    static constexpr std::size_t kScannedWindows = 16;
    static constexpr uint64_t kMostBinsPerSide = 1024;
    static constexpr uint64_t kMostBinsPerWindow = 64;

    // The bin column / row of a coordinate inside the extent.
    [[nodiscard]] uint64_t column_of(int64_t x) const noexcept;
    [[nodiscard]] uint64_t row_of(int64_t y) const noexcept;
    // Every window, tested in turn.
    [[nodiscard]] bool any_touches(const CoordBox& box) const noexcept;

    std::vector<CoordBox> m_boxes;
    CoordBox m_extent;                 // the union of the windows' boxes
    uint64_t m_columns = 0, m_rows = 0; // the grid; 0: no grid (scanned)
    uint64_t m_bin_width = 1, m_bin_height = 1;
    std::vector<uint64_t> m_bin_start;  // per bin + 1, into m_bin_items
    std::vector<uint32_t> m_bin_items;  // window ids
    std::vector<uint32_t> m_wide;       // windows over too many bins
};

// One layer's rings as the caller holds them: vertex columns at the run's
// width (`vertex_count` entries each), each ring a start and a size into
// them, and the variant that owns each ring (the store's cell_trans_id; the
// tree maps it to its cell). LayerExpansion checks every ring's window
// against `vertex_count` before it reads one.
template <typename T>
struct LayerRings {
    const T* x = nullptr;
    const T* y = nullptr;
    const int64_t* start = nullptr;
    const int64_t* size = nullptr;
    const uint32_t* owner_variant = nullptr;
    // Null, or one byte per ring: nonzero marks a HOLE given as a ring of
    // its own after its hull, written counter-clockwise where every other
    // ring is written clockwise -- so a merged polygon placed by the
    // expansion keeps its holes without a keyhole cut.
    const uint8_t* hole = nullptr;
    std::size_t ring_count = 0;
    std::size_t vertex_count = 0;
    // Two endpoints per row: preserve edge traversal, swapping under mirrors.
    bool edge_rows = false;
};

// The lazy occurrence iterator (defined in placement_tree.cpp; only the
// expansion uses it).
template <typename T>
class OccurrenceWalk;

enum class ScalarOperation : uint8_t;
struct DeepScalarResult;

class PlacementTree {
public:
    // Reduce identity-owned polygon rows without exporting cell columns.
    // Validated windows and matching coordinate width are required; invalid
    // inputs throw. O(vertices + cells + placements log placements) for
    // quarter turns; skewed work visits projected vertices plus occurrence
    // compositions, with largest-row coordinate scratch.
    // Bbox adds O(variants + placements) scratch; sums add 16 B/cell + 12 B/row.
    // Skewed validation also builds the existing O(rows + cells) expansion index.
    template <typename T>
    [[nodiscard]] DeepScalarResult scalar_reduce(const LayerRings<T>& rings,
                                                  ScalarOperation operation) const;

    // Build the tree over an open layout. `chosen_top` is the cell the open
    // settled on as this run's top, or -1 to let the graph decide (exactly
    // one cell nothing places). Throws std::runtime_error, with release
    // 1.2.0's messages, on a cyclic or over-deep hierarchy (300 levels) and on
    // a missing or ambiguous top. O(cells + placement rows + variant edges).
    PlacementTree(const LayoutDatabase& db, int64_t chosen_top);

    // Whether the store still holds the rows at the width this tree viewed
    // them at. A coordinate overflow promotes the run to int64 and moves
    // every coordinate column, so a tree built before it must be rebuilt.
    [[nodiscard]] bool matches_store() const noexcept;

    [[nodiscard]] uint32_t cell_count() const noexcept { return m_cell_count; }
    [[nodiscard]] uint32_t top_cell() const noexcept { return m_top; }
    [[nodiscard]] common::CoordWidth width() const noexcept { return m_width; }

    // Longest-path level per cell over the edges the top reaches; the top
    // and every cell it does not reach are at level 0.
    [[nodiscard]] const std::vector<uint16_t>& levels() const noexcept { return m_level; }
    [[nodiscard]] uint16_t max_level() const noexcept { return m_max_level; }
    // 1 per cell the top reaches.
    [[nodiscard]] const std::vector<uint8_t>& reached() const noexcept { return m_reached; }
    [[nodiscard]] bool all_reached() const noexcept { return m_all_reached; }
    // How many times each cell appears in the flat projection; the top is 1.
    [[nodiscard]] const std::vector<uint64_t>& multiplicity() const noexcept {
        return m_multiplicity;
    }
    // Whether some count passed 2^63 - 1 (it then wraps, as a two's-complement
    // int64 does, and no expansion will size an allocation by it).
    [[nodiscard]] bool multiplicity_overflowed() const noexcept { return m_multiplicity_overflowed; }
    // The open's deduplicated variant edge list, as (parent cell, child cell)
    // pairs, restricted to edges whose parent the top reaches, in list order.
    [[nodiscard]] const std::vector<uint32_t>& live_edge_parent() const noexcept {
        return m_live_edge_parent;
    }
    [[nodiscard]] const std::vector<uint32_t>& live_edge_child() const noexcept {
        return m_live_edge_child;
    }
    // Placement rows whose parent the top reaches, ascending. Empty when
    // all_reached(): then every row is live and listing them would cost a
    // column the size of the placement table for nothing.
    [[nodiscard]] const std::vector<uint32_t>& live_single_rows() const noexcept {
        return m_live_single_rows;
    }
    [[nodiscard]] const std::vector<uint32_t>& live_lattice_rows() const noexcept {
        return m_live_lattice_rows;
    }

    // Which cells carry a layer anywhere in their subtree, given which cells
    // own content of it (one byte per cell). Bottom-up over the live edges.
    [[nodiscard]] std::vector<uint8_t> carries(const uint8_t* content) const;

    // What each VARIANT spans with everything beneath it, in its own frame
    // (Layer.deep_bbox_array). `box` holds one layer's local boxes per
    // variant on entry (x0, y0, x1, y1, `variant_count` each, with `has`)
    // and the deep boxes on return. W is the work type: int64 when every
    // variant is orthogonal, double otherwise; `matrix` is the dense (a, b,
    // c, d) per variant in W; `identity_of_cell` the identity variant per
    // cell (-1 for none); `cell_of` the cell per variant. One sweep from
    // the deepest level up: a level's variants are first mapped from their
    // cell's finished identity variant, then pushed, translated, into their
    // parents' boxes. A lattice adds its span, never its sites.
    template <typename W>
    void variant_boxes(W* const box[4], uint8_t* has, const W* const matrix[4],
                       const int64_t* identity_of_cell, const int64_t* cell_of,
                       std::size_t variant_count) const;

    // The distinct NON-orthogonal linear parts the top can compose, in a
    // fixed order; each carries linear_entries(part) as its matrix.
    [[nodiscard]] std::vector<LinearPart> nonorthogonal_parts() const;
    [[nodiscard]] bool has_nonorthogonal_parts() const noexcept { return !m_nonortho_parts.empty(); }
    // How many times a walk met a non-orthogonal part outside the closure
    // and computed its entries on the spot. Zero unless the closure is
    // wrong; a test asserts it.
    [[nodiscard]] uint64_t closure_misses() const noexcept { return m_closure_misses.load(); }

    // ---- the frames a cell occurs in (close_linear_parts) -------------------

    // Bits of cell_frames(): some occurrence of the cell is placed under the
    // identity linear part; under a rotation or mirror applied by sign and
    // swap (a whole number of quarter turns, magnification 1, not the
    // identity); under any other part (another angle, or a magnification).
    static constexpr uint8_t kFrameIdentity = 1;
    static constexpr uint8_t kFrameTurned = 2;
    static constexpr uint8_t kFrameSkewed = 4;
    // Per cell, the OR of those bits over every composed linear part its
    // occurrences have; 0 for a cell the top does not reach; the top is
    // kFrameIdentity. 1 B per cell, kept from the closure the tree computes
    // anyway.
    [[nodiscard]] const std::vector<uint8_t>& cell_frames() const noexcept { return m_cell_frames; }

    // The frames rows stored under the given variants occur in: the OR,
    // over the variants, of their cell's cell_frames() bits and of the bit
    // of the variant's own linear part (a row is placed by its variant's
    // part, then by each occurrence of its cell; the composition is skewed
    // when either is, and the identity only when both are). Throws
    // std::out_of_range for a variant the registry does not hold. A cell
    // the top does not reach contributes nothing. O(count), no allocation.
    [[nodiscard]] uint8_t frames_of_variants(const uint32_t* variants, std::size_t count) const;

    // Whether every supplied variant is a cell identity. The class kernels
    // currently consume rows in cell coordinates; nonidentity-owned rows
    // retain their legacy refusal rather than composing an unverified frame.
    // Validates ids; O(count), no allocation, 0 B per row retained.
    [[nodiscard]] bool row_variants_are_identity(const uint32_t* variants, std::size_t count) const;

    // Distinct occurrence classes, CSR over cells: 4 B per (cell, class),
    // 8 B per cell offset, 24 B per distinct part. Orthogonal classes are
    // retained too because axis measurements distinguish their quarter turns.
    // Read-only views; O(1), no allocation; ids index frame_parts().
    [[nodiscard]] const std::vector<uint64_t>& frame_ptr() const noexcept { return m_frame_ptr; }
    [[nodiscard]] const std::vector<uint32_t>& frame_ids() const noexcept { return m_frame_ids; }
    [[nodiscard]] const std::vector<LinearPart>& frame_parts() const noexcept { return m_frame_parts; }

    // Transform a row coordinate by a class, with the walk's single rounding,
    // omitting translation. Inputs must fit the run; output may not overflow.
    // O(1), no allocation. Used for class measurements, never inverse rounding.
    template <typename T>
    void frame_point(const LinearPart& part, T x, T y, T& out_x, T& out_y) const;

    // ---- how far an occurrence can land (compute_extent_bounds) -------------

    // Per cell, in float64, upper bounds in dbu: on |dx| and |dy| of any of
    // the cell's occurrences (`reach`), on how much an occurrence's linear
    // part can grow a local coordinate's max(|x|, |y|) (`gain`: 1 when
    // orthogonal, the magnification times sqrt(2) per rotated level
    // otherwise, +inf when it is not a number), and on the offset of any
    // placement INTO the cell before its parent's transform applies
    // (`entry`). The `length` pair bounds the same in the Euclidean length
    // of (x, y), where a rotated level costs its magnification alone; either
    // pair is a valid bound and the smaller is used. The flatten's integer
    // arithmetic stays exact while the bound, on the cells a layer is
    // carried through, is below the coordinate width
    // (LayerExpansion::extent_bound).
    [[nodiscard]] double reach_bound(uint32_t cell) const noexcept { return m_reach_bound[cell]; }
    [[nodiscard]] double gain_bound(uint32_t cell) const noexcept { return m_gain_bound[cell]; }
    [[nodiscard]] double entry_bound(uint32_t cell) const noexcept { return m_entry_bound[cell]; }
    [[nodiscard]] double reach_length_bound(uint32_t cell) const noexcept { return m_reach_length[cell]; }
    [[nodiscard]] double gain_length_bound(uint32_t cell) const noexcept { return m_gain_length[cell]; }

    // ---- what the walk and the expansion read ------------------------------

    // A placement reference packs both tables into one id space: a value
    // below single_row_count() is a single row, the rest are lattice rows.
    [[nodiscard]] uint32_t single_row_count() const noexcept { return m_single_count; }
    [[nodiscard]] uint32_t lattice_row_count() const noexcept { return m_lattice_count; }
    [[nodiscard]] bool is_lattice(uint32_t ref) const noexcept { return ref >= m_single_count; }
    [[nodiscard]] uint32_t parent_cell(uint32_t ref) const;
    [[nodiscard]] uint32_t child_cell(uint32_t ref) const;
    // Sites a placement stands for: 1 for a single, columns x rows for a lattice.
    [[nodiscard]] uint64_t site_count(uint32_t ref) const;
    // The live placements INTO a cell, in the order the flatten emits their
    // occurrences: by the parent's level, singles before lattices, then by row.
    [[nodiscard]] const uint32_t* incoming_begin(uint32_t cell) const noexcept {
        return m_by_child.data() + m_by_child_offset[cell];
    }
    [[nodiscard]] const uint32_t* incoming_end(uint32_t cell) const noexcept {
        return m_by_child.data() + m_by_child_offset[cell + 1];
    }
    // The live placements OUT of a cell, singles then lattices, by row.
    [[nodiscard]] const uint32_t* outgoing_begin(uint32_t cell) const noexcept {
        return m_by_parent.data() + m_by_parent_offset[cell];
    }
    [[nodiscard]] const uint32_t* outgoing_end(uint32_t cell) const noexcept {
        return m_by_parent.data() + m_by_parent_offset[cell + 1];
    }
    // The cell a variant (cell_trans_id) belongs to. Reads the live registry,
    // which grows as layers are read; the variant must be below variant_count().
    [[nodiscard]] uint32_t cell_of_variant(uint32_t variant) const;
    [[nodiscard]] std::size_t variant_count() const;

    // The transform of the top's single occurrence: the identity.
    template <typename T>
    [[nodiscard]] PlacedTransform<T> identity() const;
    // The transform a placement puts its child under, at one of its sites,
    // composed with the occurrence of its parent the walk is at.
    template <typename T>
    [[nodiscard]] PlacedTransform<T> compose(uint32_t ref, uint64_t site,
                                             const PlacedTransform<T>& parent) const;
    // A box in a placement's child frame, carried into its parent's frame
    // over EVERY site of the placement: exact for an orthogonal placement,
    // grown outward by a dbu past the float bound for any other, so it never
    // misses a vertex the walk will place.
    [[nodiscard]] CoordBox box_through_placement(uint32_t ref, const CoordBox& box) const;

    // THE REFERENCE'S CELL BOX of `top_cell` -- what its DRC `extent` answers:
    // every layer and text beneath it, by the reference's own rules for path
    // boxes, placement carries and lattices (hierarchy/klayout_extent.cpp),
    // from the probe's per-cell boxes; nothing read. {x0, y0, x1, y1} in dbu,
    // or empty when nothing is beneath it. O(cells + placements), per key only
    // beneath a placement off the quarter turn.
    [[nodiscard]] std::vector<int64_t> klayout_cell_box(uint32_t top_cell) const;

private:
    // Seed local variant boxes from valid identity-owned rows, then use the
    // existing bottom-up sweep. W is int64 for unit quarter turns, double
    // otherwise; float corners floor/ceil only after the sweep, as the tensor
    // box table does. O(vertices + variants + placements), O(variants + cells
    // + placements) scratch; returns an empty box when the top has no vertex.
    template <typename T, typename W>
    [[nodiscard]] CoordBox scalar_box(const LayerRings<T>& rings) const;

    void read_cells(const DesignRegistry& design);
    void compute_levels(const std::vector<uint8_t>* edge_alive);
    void settle_top(int64_t chosen_top);
    void compute_reach();
    void index_placements(const DesignRegistry& design);
    void compute_multiplicity();
    void compute_extent_bounds();
    [[nodiscard]] double placement_offset_bound(uint32_t ref) const;
    [[nodiscard]] double placement_offset_length(uint32_t ref) const;
    void close_linear_parts(const DesignRegistry& design);
    [[nodiscard]] LinearPart variant_linear(uint32_t variant) const;
    [[nodiscard]] LinearEntries entries_of(const LinearPart& part) const;
    template <typename T>
    void settle_linear(PlacedTransform<T>& transform) const;

    const LayoutDatabase* m_db = nullptr;
    common::CoordWidth m_width = common::CoordWidth::Int32;
    uint32_t m_cell_count = 0;
    uint32_t m_top = 0;
    uint32_t m_single_count = 0;
    uint32_t m_lattice_count = 0;

    // The cell of every variant the registry held at build (4 B per variant).
    std::vector<uint32_t> m_variant_cell;
    // The open's dedup variant edge list, as cells (all edges, list order).
    std::vector<uint32_t> m_edge_parent;
    std::vector<uint32_t> m_edge_child;
    std::vector<uint32_t> m_live_edge_parent;
    std::vector<uint32_t> m_live_edge_child;

    std::vector<uint16_t> m_level;
    uint16_t m_max_level = 0;
    std::vector<uint8_t> m_reached;
    bool m_all_reached = true;
    std::vector<uint32_t> m_live_single_rows;
    std::vector<uint32_t> m_live_lattice_rows;
    std::vector<uint64_t> m_multiplicity;
    bool m_multiplicity_overflowed = false;
    // The extent bounds, 40 B per cell (see reach_bound()).
    std::vector<double> m_reach_bound;
    std::vector<double> m_gain_bound;
    std::vector<double> m_entry_bound;
    std::vector<double> m_reach_length;
    std::vector<double> m_gain_length;

    // The two CSR indices over the store's rows (placement references).
    std::vector<uint64_t> m_by_parent_offset;
    std::vector<uint32_t> m_by_parent;
    std::vector<uint64_t> m_by_child_offset;
    std::vector<uint32_t> m_by_child;

    // The closure of composed linear parts. Keyed by the bit patterns of
    // (angle, magnification) and the mirror, including ordinary classes used
    // by row measures; only non-orthogonal parts need cached entries.
    struct LinearKey {
        uint64_t angle_bits;
        uint64_t mag_bits;
        bool mirror;
        bool operator==(const LinearKey& other) const noexcept {
            return angle_bits == other.angle_bits && mag_bits == other.mag_bits &&
                   mirror == other.mirror;
        }
    };
    struct LinearKeyHash {
        std::size_t operator()(const LinearKey& key) const noexcept;
    };
    [[nodiscard]] static LinearKey key_of(const LinearPart& part) noexcept;
    std::vector<LinearPart> m_nonortho_parts;
    std::vector<LinearEntries> m_nonortho_entries;
    std::unordered_map<LinearKey, uint32_t, LinearKeyHash> m_nonortho_index;
    mutable std::atomic<uint64_t> m_closure_misses {0};
    // See cell_frames().
    std::vector<uint8_t> m_cell_frames;
    std::vector<uint64_t> m_frame_ptr;
    std::vector<uint32_t> m_frame_ids;
    std::vector<LinearPart> m_frame_parts;
};

// WHICH CELLS A MERGED READ RESOLVES IN THEIR OWN FRAME. A crossing of two
// sloped edges is rounded to the grid, a tie going down; under a rotation or
// mirror "down" points elsewhere, so a cell's self-crossing ring merged in the
// top's frame lands its crossings on other grid points than the same ring
// merged in the cell's own frame and then placed. The reference merges a
// placed cell's shapes in the cell first -- measured in all eight
// orientations, and with a parent's edge running exactly through the
// crossing, which the parent then meets as a vertex. The answer is 1 for a
// cell other than the top that holds at least one ring of `rings` with a
// sloped edge (neither horizontal nor vertical), is reached, and occurs under
// no skewed part (kFrameSkewed, whose projection rounds every vertex and is
// left as it is); 0 otherwise. One byte per cell.
// O(rings + the vertices of the rings in placed cells), every ring's window
// and owner checked as LayerExpansion checks them (std::invalid_argument /
// std::runtime_error).
template <typename T>
[[nodiscard]] std::vector<uint8_t> cells_resolved_in_own_frame(const PlacementTree& tree,
                                                             const LayerRings<T>& rings);

// THE FLATTEN OF ONE LAYER, native. Built from a tree and one layer's rings;
// it knows the exact size of the answer before writing a vertex, so the
// caller allocates the output (numpy arrays) and fill()
// writes straight into it -- no ownership crosses the boundary and nothing
// is copied afterwards.
//
// THE ORDER IS RELEASE 1.2.0'S FLATTEN'S, byte for byte: cells by level from the top
// down; within a level, the placements in the order the level-by-level
// composition produced them (by the parent's level, singles before lattices,
// then by row; a lattice's sites column-fast with the parent's occurrences
// fastest); within an occurrence, the cell's rings by row. Every ring is
// written clockwise -- the store's winding -- in the same pass: an orthogonal
// transform that mirrors writes the ring reversed, a non-orthogonal one
// checks the area of what it wrote. There is no second orientation pass.
// Two-vertex rows are directed edges: only a mirrored image reverses them.
//
// THE WINDOWED FORM keeps only the flat rings whose box touches a window (a
// closed box, one of a WindowSet), in the same order -- the full answer,
// filtered. A HOLE given as a ring of its own (LayerRings::hole) is kept
// exactly when its hull is: the hull's box decides for both, so a polygon is
// never split from its holes (a hole kept alone would read as material).
// Nothing outside
// is walked further than it must be: every frame of the walk carries the box
// its cell must cover for anything below to matter, so an occurrence whose box
// misses the window is dropped where it is formed, with everything that would
// have been composed from it. The answer's size is then not known from the
// counts, so a counting pass over the same walk runs first (in parallel, per
// unit of work), and fill() writes each unit's rings from its counted start.
template <typename T>
class LayerExpansion {
public:
    // Index the layer's rings by cell and plan the output. O(rings + vertices
    // + placement rows into cells with content), plus the counting walk when
    // `windows` is given (it must outlive the expansion; a set with no window
    // keeps nothing). A cell with content the top never places has no image.
    // Throws std::runtime_error when the store's width
    // moved since the tree was built; std::invalid_argument for a ring whose
    // window leaves the columns or whose owner is no variant; and
    // std::overflow_error -- a REFUSAL -- when the projection's size does not
    // fit 63 bits or its coordinates could leave the run's width
    // (extent_bound() against coordinate_limit()).
    // plan_work=false validates/counts without occurrence work units (no fill);
    // index_budget caps units and their window-count scratch before allocation.
    LayerExpansion(const PlacementTree& tree, const LayerRings<T>& rings,
                   const WindowSet* windows = nullptr, int threads = 1,
                   bool plan_work = true, uint64_t index_budget = UINT64_MAX);

    [[nodiscard]] uint64_t ring_total() const noexcept { return m_ring_total; }
    [[nodiscard]] uint64_t vertex_total() const noexcept { return m_vertex_total; }
    // The rings the full (unwindowed) projection holds: ring_total() of the
    // same expansion without windows, counted from the plan, nothing walked.
    [[nodiscard]] uint64_t unwindowed_ring_total() const noexcept { return m_unwindowed_ring_total; }

    // Reserved work units plus window-count scratch. O(1), no allocation;
    // class callers count this concurrently with their projected columns.
    [[nodiscard]] uint64_t work_bytes() const noexcept { return m_units.capacity() * 88; }

    // An upper bound, in dbu, on |x| and |y| of every vertex the flatten will
    // write AND of every intermediate value its integer arithmetic forms (a
    // composed offset, a lattice site's offset, a rotated local coordinate),
    // from the tree's per-cell bounds and the largest |coordinate| the
    // layer's stored rings hold. Below the run's coordinate range it proves
    // nothing wraps, so the written answer is exact; +inf (or NaN) when a
    // magnification is not finite. Computed once, at construction
    // (O(stored vertices + cells)), which refuses past coordinate_limit().
    [[nodiscard]] double extent_bound() const noexcept { return m_extent_bound; }

    // The largest |coordinate| the walk may form at this width: 2^31 - 1 on
    // an int32 run; 2^61 on an int64 one, so that the box arithmetic (a sum
    // of two such values and an offset) still cannot overflow int64.
    [[nodiscard]] static double coordinate_limit() noexcept;

    // Write the flat rings: out_x / out_y hold vertex_total() vertices,
    // out_size ring_total() sizes; out_source (may be null) the stored ring
    // each flat ring came from. Parallel over units of work with `threads`
    // threads; the output is the same for any thread count, since every
    // write position is computed beforehand.
    void fill(T* out_x, T* out_y, int64_t* out_size, int64_t* out_source,
              int threads) const;

    // Move every placed copy by the top-frame vector (vx, vy), the way a
    // move of a deep layer moves it: the vector is taken back into each
    // occurrence's own cell frame and rounded half away from zero there
    // (d' = L^-1 v; exact for an orthogonal occurrence, where L d' = v), and
    // the copy is placed from the moved cell-frame shape -- a point lands
    // at round(L (p + d') + displacement). Under a turn off the quarter or
    // a magnification that differs from moving the placed copy by up to a
    // dbu. Call before fill(); the extent bound grows by the vector and is
    // checked against coordinate_limit() again (std::overflow_error). Not
    // with a window (std::invalid_argument). O(1); the per-occurrence
    // vector costs O(1) once per copy written.
    void move_each_image(int64_t vx, int64_t vy);

private:
    // One unit of parallel work: a run of whole driver entries, or -- for an
    // entry too big for one unit -- a slice of its sites and of its cell's
    // rings. In the windowed form, where it writes from (counted).
    struct WorkUnit {
        std::size_t entry_begin;
        std::size_t entry_end;
        bool sliced;
        uint64_t site_begin;
        uint64_t site_end;
        uint64_t ring_first;
        uint64_t ring_last;
        uint64_t window_ring_base;
        uint64_t window_vertex_base;
    };

    // One placement row INTO a cell with content, or the top's own content:
    // it emits occurrence_count occurrences of `child`, each one copy of the
    // child's rings, starting at these output positions.
    struct DriverEntry {
        uint32_t ref;               // placement reference, or kTopEntry
        uint32_t child;
        uint64_t occurrence_count;
        uint64_t ring_base;
        uint64_t vertex_base;
    };
    static constexpr uint32_t kTopEntry = 0xFFFFFFFFu;

    void index_rings();
    [[nodiscard]] double compute_extent_bound() const;
    void plan_driver();
    void plan_units();
    void count_window(int threads);
    template <typename Visit>
    void walk_unit(const WorkUnit& unit, OccurrenceWalk<T>& walk, Visit&& visit) const;
    void write_occurrence(const PlacedTransform<T>& where, const DriverEntry& entry,
                          uint64_t occurrence, uint64_t first, uint64_t last,
                          T* out_x, T* out_y, int64_t* out_size,
                          int64_t* out_source) const;
    [[nodiscard]] bool ring_in_window(const PlacedTransform<T>& where, uint32_t ring,
                                      std::vector<T>& scratch_x,
                                      std::vector<T>& scratch_y) const;
    [[nodiscard]] bool placed_ring_touches(const PlacedTransform<T>& where, uint32_t ring,
                                           std::vector<T>& scratch_x,
                                           std::vector<T>& scratch_y) const;
    // +1 for a ring written clockwise, -1 for a hole (LayerRings::hole),
    // written counter-clockwise: a placed ring whose winding times this is
    // positive is reversed.
    [[nodiscard]] int written_sign(uint32_t ring) const {
        return m_rings.hole != nullptr && m_rings.hole[ring] ? -1 : 1;
    }

    const PlacementTree& m_tree;
    LayerRings<T> m_rings;
    bool m_windowed = false;
    const WindowSet* m_windows = nullptr;
    uint64_t m_index_budget = UINT64_MAX;
    std::vector<CoordBox> m_ring_box;   // per stored ring, own frame (windowed only)
    // Per stored ring, the ring whose box decides it: its hull for a hole,
    // itself otherwise (windowed with holes only; 4 B per stored ring).
    std::vector<uint32_t> m_hole_hull;
    std::vector<CoordBox> m_cell_box;   // per cell: its own rings of this layer
    std::vector<WorkUnit> m_units;
    // The layer's rings grouped by owning cell, rows ascending within a cell.
    std::vector<uint64_t> m_cell_ring_offset;     // per cell + 1
    std::vector<uint32_t> m_cell_rings;           // ring ids
    std::vector<uint64_t> m_ring_vertex_offset;   // within its cell's block
    std::vector<uint64_t> m_cell_vertex_count;    // per cell
    std::vector<int8_t> m_ring_winding;           // sign of the stored area (negated for a hole)
    std::vector<DriverEntry> m_driver;
    uint64_t m_ring_total = 0;
    uint64_t m_vertex_total = 0;
    uint64_t m_unwindowed_ring_total = 0;
    double m_extent_bound = 0.0;
    bool m_moving = false;              // move_each_image() was called
    int64_t m_move_x = 0, m_move_y = 0; // its top-frame vector
};

}  // namespace davinci::hierarchy
