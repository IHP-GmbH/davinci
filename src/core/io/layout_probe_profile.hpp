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

#include <cstddef>
#include <cstdint>
#include <vector>
#include <map>
#include <mutex>
#include <memory>
#include <tuple>

// PER-LAYER HIERARCHICALNESS, from the open's counts and boxes alone.
//
// How much of a layer's work repetition can share is a fact about the
// design: which cells carry the layer, how often they are placed, through
// arrays or one by one, and how close each placed copy comes to foreign
// shapes of the same layer. A copy farther than a rule's reach from every
// foreign shape has an empty context, and every such copy of a cell is the
// same problem; a copy closer than the reach has a neighbourhood that may or
// may not repeat. The profile measures this per layer without reading a
// shape: from the per-(cell, layer) counts and boxes the probe took
// (io::LayerTally) and the placement tree. Whether a command keeps the
// hierarchy is then the planner's decision, per command, from these numbers
// and the command's reach.
//
// Boxes are conservative: a cell's subtree box on a layer covers every shape
// of the layer below it, so a gap between boxes is a lower bound on the gap
// between shapes. A copy is therefore never called isolated when it is not;
// a copy may be called close when only its box is.

namespace davinci::hierarchy {

class LayoutDatabase;

// A closed box at 64 bits (empty when x0 > x1), as the tree hands them out.
struct ProfileTreeBox {
    int64_t x0 = 1, y0 = 1, x1 = 0, y1 = 0;
};

// One site of a placement in its parent's frame: a signed permutation matrix
// and an offset when the placement is orthogonal.
struct ProfileSite {
    bool orthogonal = false;
    int64_t m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    int64_t dx = 0, dy = 0;
};

// THE PLACEMENT TREE AS THE PROFILE READS IT. An interface, so the profile
// (compiled with the layout database, which the stand-alone report tool
// also links) does not depend on the tree's own translation unit; the
// adapter over hierarchy::PlacementTree is header-only
// (io/layout_probe_tree_view.hpp) and lives where the tree is linked.
// Every method has the tree's meaning (hierarchy/placement_tree.hpp).
class ProfileTreeView {
public:
    virtual ~ProfileTreeView() = default;
    [[nodiscard]] virtual uint32_t cell_count() const = 0;
    [[nodiscard]] virtual uint32_t top_cell() const = 0;
    [[nodiscard]] virtual uint16_t max_level() const = 0;
    [[nodiscard]] virtual const std::vector<uint16_t>& levels() const = 0;
    [[nodiscard]] virtual const std::vector<uint8_t>& reached() const = 0;
    [[nodiscard]] virtual const std::vector<uint64_t>& multiplicity() const = 0;
    [[nodiscard]] virtual uint32_t single_row_count() const = 0;
    [[nodiscard]] virtual uint32_t lattice_row_count() const = 0;
    [[nodiscard]] virtual bool is_lattice(uint32_t ref) const = 0;
    [[nodiscard]] virtual const uint32_t* outgoing_begin(uint32_t cell) const = 0;
    [[nodiscard]] virtual const uint32_t* outgoing_end(uint32_t cell) const = 0;
    [[nodiscard]] virtual const uint32_t* incoming_begin(uint32_t cell) const = 0;
    [[nodiscard]] virtual const uint32_t* incoming_end(uint32_t cell) const = 0;
    [[nodiscard]] virtual uint32_t parent_cell(uint32_t ref) const = 0;
    [[nodiscard]] virtual uint32_t child_cell(uint32_t ref) const = 0;
    [[nodiscard]] virtual uint64_t site_count(uint32_t ref) const = 0;
    // `box` (child frame) over every site of the placement, parent frame.
    [[nodiscard]] virtual ProfileTreeBox box_through_placement(uint32_t ref,
                                                               const ProfileTreeBox& box) const = 0;
    // One site's transform into the parent's frame.
    [[nodiscard]] virtual ProfileSite site(uint32_t ref, uint64_t site) const = 0;
    // A lattice row's columns and rows (1, 1 for a single).
    [[nodiscard]] virtual uint64_t lattice_columns(uint32_t ref) const = 0;
    [[nodiscard]] virtual uint64_t lattice_rows(uint32_t ref) const = 0;
};

// Bin edges of the profiles (inclusive lower bounds).
inline constexpr std::size_t kMultiplicityBins = 6;   // m = 1, 2-9, 10-99, 100-999, 1e3-1e4-1, >= 1e4
inline constexpr std::size_t kUnitBins = 4;           // own polygons 1, 2-9, 10-99, >= 100

// A gap no foreign box reaches within the largest asked reach.
inline constexpr int64_t kGapBeyondReach = INT64_MAX;

// HOW WELL A BOX DESCRIBES A (cell, layer). A box stands for its shapes only
// when they fill it: a standard cell's contacts do, a power grid's straps
// across a whole chip do not, and a box that covers the design would make
// every other copy look crowded -- forcing everything flat. So each
// (cell, layer) is classed first:
//   Compact    the own shapes fill their box (fill >= fill_min) or the box
//              is small (extent < sprawl_extent): the box is the footprint;
//   Array      most of the subtree's polygons arrive through array
//              placements: the lattice analysis applies;
//   Sprawling  a large box with a low fill: the box is NEVER a footprint; an
//              occupancy grid over the own shapes' boxes stands for it, and
//              a subtree whose children's footprints fill its box no better
//              is represented by its own grid plus its children's boxes one
//              level down;
//   ChildrenOnly  no own shapes on the layer: the children are the content.
enum class CellLayerClass : uint8_t {
    Compact = 0,
    Array = 1,
    Sprawling = 2,
    ChildrenOnly = 3,
};

// The classification's inputs, per run (the planner may refine them).
struct HierProfileOptions {
    std::vector<int64_t> reaches;   // dbu
    // Fill ratio (summed own shape-box area / box area) under which a large
    // box is sprawling.
    double fill_min = 0.0;
    // A box is LARGE -- and with a low fill sprawling -- when its larger
    // side reaches `large_share` of the chip box's larger side (the top's
    // box composed through the hierarchy, over every layer), or
    // `sprawl_extent` dbu when that is set (> 0). A box that is not large
    // is compact whatever its fill.
    double large_share = 0.0;
    int64_t sprawl_extent = 0;
    // Singles of one child in one parent from which a regular grid of their
    // origins is called a pseudo-array (treated as a lattice).
    uint32_t pseudo_array_min = 4;
    // Tiles of one occupancy grid at most (a bit each); the tile is square
    // and as small as the budget allows over the box.
    uint32_t grid_tiles = 16384;
    // Stop co-occurrence before admitting more distinct pairs than this.
    // Partial counts are explicitly marked by HierProfile::pairs_complete.
    uint32_t max_pairs = 65536;
};

struct HierProfile {
    // ---- per layer, sorted by key (the order of layer_count_totals) ------
    std::vector<uint32_t> keys;
    std::size_t reach_count = 0;        // R: the reaches asked, ascending
    std::vector<int64_t> reaches;       // dbu
    std::size_t depth = 0;              // levels 0 .. depth

    // Flat polygons by the multiplicity of their cell (L x kMultiplicityBins).
    std::vector<uint64_t> mult_profile;
    // Flat polygons by their cell's own polygon count on the layer
    // (L x kUnitBins): a cell placed many times with one shape each shares
    // little work per placement.
    std::vector<uint64_t> unit_profile;
    // Flat polygons by the level of their cell (L x (depth + 1)).
    std::vector<uint64_t> depth_profile;
    // Flat polygons reached through at least one array placement (an AREF
    // or an OASIS lattice with more than one site) on the way from the top.
    std::vector<uint64_t> array_flat_polygons;
    // Flat polygons whose placed copy is ISOLATED at reach r: no foreign box
    // of the layer within r of the copy's subtree box, in its parent or
    // above it (L x R). Weighted per occurrence: a cell placed both near and
    // far from neighbours counts its far copies.
    std::vector<uint64_t> iso_flat_polygons;
    // Flat polygons a subtree-keyed reuse would save at reach r (L x R): the
    // greedy non-nested pick of units (cells), each saving
    // (copies - classes) x subtree polygons, a unit's classes being 1 when
    // every copy is isolated at r, at most 9 when it is placed only through
    // lattices (interior, four edges, four corners), and otherwise the most
    // copies it has in one parent (its neighbours vary). An estimate for the
    // cost model, not a measurement.
    std::vector<uint64_t> unit_saving;

    // ---- per (layer, cell), CSR BY LAYER (lc_offsets: L + 1) -------------
    // Only cells whose subtree carries the layer and that the top reaches.
    std::vector<uint64_t> lc_offsets;
    std::vector<uint32_t> lc_cell;
    // Polygons in the cell's subtree, every placement's sites counted.
    std::vector<uint64_t> lc_sub_polygons;
    // The subtree's box in the cell's own frame (4 per entry: x0 y0 x1 y1).
    std::vector<int64_t> lc_sub_box;
    // The smallest gap, in dbu, from any placed copy of the cell's subtree
    // box to a foreign box of the layer: a sibling placement's subtree box
    // or its parent's own shapes' box, an array neighbour (step minus
    // extent), or -- through the parent -- anything near the parent's own
    // copies. Insets can improve a positive external gap only when foreign
    // geometry is proven outside the parent's box; uncertainty cannot prove
    // isolation. Distances across non-isometric ancestry cannot prove it either.
    // Negative: overlap by that much. kGapBeyondReach: nothing within the
    // largest reach. The top cell has kGapBeyondReach.
    std::vector<int64_t> lc_gap;
    // The (cell, layer) class (CellLayerClass), its own fill ratio (0
    // without own shapes) and its own box's larger side over the chip box's
    // -- the BOX SIZING the class rests on.
    std::vector<uint8_t> lc_class;
    std::vector<float> lc_fill;
    std::vector<float> lc_chip_share;
    // Every cell's box over all its layers and its subtree, own frame (4 per
    // cell; empty x0 > x1 for a cell with no geometry below it).
    std::vector<int64_t> cell_box;

    // ---- the chip and its arrays ----------------------------------------
    // The top's box over every layer, composed through the hierarchy.
    int64_t chip_box[4] = {1, 1, 0, 0};
    // Pseudo-arrays: SREFs of one child in one parent whose origins form a
    // full regular grid (nx x ny sites at one pitch) -- an array the file
    // did not write as one. One row per (parent, child) group found.
    std::vector<uint32_t> pseudo_parent;
    std::vector<uint32_t> pseudo_child;
    std::vector<uint32_t> pseudo_nx;
    std::vector<uint32_t> pseudo_ny;
    std::vector<int64_t> pseudo_pitch_x;
    std::vector<int64_t> pseudo_pitch_y;

    // ---- layer co-occurrence per cell (two-layer rules) ------------------
    // Pairs (a < b) of layer keys that some cell carries both of on its own
    // shapes, with the number of such cells and their flat occurrences.
    // At most options.max_pairs rows. If pairs_complete is false, all pair
    // counts are partial and cannot be used as complete co-occurrence totals.
    bool pairs_complete = true;       // false: pair rows/counts are a partial prefix
    std::vector<uint32_t> pair_a;
    std::vector<uint32_t> pair_b;
    std::vector<uint64_t> pair_cells;
    std::vector<uint64_t> pair_occurrences;

    // Work done, for the cost of the profile itself.
    uint64_t rows_visited = 0;          // placement rows over all layers
    uint64_t box_pairs_tested = 0;      // neighbour box distance tests
    uint64_t grids = 0;                 // occupancy grids built
    uint64_t grid_bytes = 0;            // their bitmaps
    uint64_t grid_shapes = 0;           // shapes walked to fill them
};

// THE PROBE-ONLY PROFILE of every polygon layer the probe counted, under the
// tree's top: the hierarchy's usage (profiles, array share), box sizing
// (cell and (cell, layer) boxes, fill, share of the chip), the classes,
// co-occurrence and pseudo-arrays. No neighbour geometry is examined:
// iso_flat_polygons, unit_saving, lc_gap and the grid counters stay empty.
// Requires the open's tallies (both probes fill them). Let C be cells, E rows,
// L layers, R reaches, D depth, T retained cell-layer tallies and B max_pairs.
// Time: O(T + C log C + E log E + L(C + E) + pair tests + B log B).
// Pair tests stop at the first new pair beyond B; before that they are bounded
// by O(C(B + 1)), with expected constant-time hash lookups. Output sorting is
// included. Scratch: O(C * max(1,R) + E + T + B); retained arrays additionally
// use O(L(D + R) + retained cell-layer entries + E + B).
// Each local tally uses 72 bytes plus vector capacity and index-map overhead.
// Point-list counters add two uint64 values and a bool per descriptor (24
// bytes including alignment on the 64-bit ABI); path construction
// adds O(largest path) transient scratch when tallies are built.
[[nodiscard]] HierProfile hierarchy_profile(const LayoutDatabase& database,
                                            const ProfileTreeView& tree,
                                            HierProfileOptions options);

// THE NEIGHBOUR GEOMETRY CHECKS of the layers in `layer_keys` only, on
// demand: for each, the occupancy grids of its sprawling (cell, layer) pairs
// (their cells' shapes walked once more, paths stroked transiently), every
// placement's gap to its neighbours, the isolation curve and the unit
// saving. Fills keys (the asked layers the design carries, sorted),
// iso_flat_polygons, unit_saving, the lc_* CSR with lc_gap, and the cost
// counters; the probe-only fields of those layers come along. Placements
// under non-isometric ancestry cannot prove isolation. General skew lattices
// also conservatively fail the isolation shortcut. Reaches must lie in
// [0, INT64_MAX - 2]; unrepresentable coordinate transforms throw.
// In addition to the profile costs above, each asked layer costs O(R *
// (C log C + E) + box tests + decoded bytes/path work + grid tile visits).
// Binning does not bound the tests linearly: overlapping or wide placement
// boxes can require O(E^2) tests. Cell-by-reach scratch is O(C * max(1,R)).
// All resident grids coexist: each bitmap uses at most
// 8 * ceil(max(1, grid_tiles) / 64) bytes, plus its object and hash-map entry.
// Grid filling also needs O(largest path) transient stroke scratch.
[[nodiscard]] HierProfile neighbour_checks(const LayoutDatabase& database,
                                           const ProfileTreeView& tree,
                                           const std::vector<uint32_t>& layer_keys,
                                           HierProfileOptions options);

// Cache immutable native profiles per layer and settings for one placement tree.
class NeighbourProfileCache {
public:
    HierProfile get(const LayoutDatabase& database, const ProfileTreeView& tree,
                    std::vector<uint32_t> keys, HierProfileOptions options, double& seconds);
private:
    std::mutex mutex_;
    using Settings = std::tuple<std::vector<int64_t>, double, double, int64_t, uint32_t>;
    std::map<Settings, std::map<uint32_t, std::shared_ptr<const HierProfile>>> cached_;
};

} // namespace davinci::hierarchy
