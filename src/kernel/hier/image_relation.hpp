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

// HOW THE PLACED IMAGES OF A STORED LAYER LIE AGAINST A FLAT REGION.
//
// The question behind a boolean `a & b` or `a - b` on a merge-audited layer
// `a` (every kept row, in every placement, one whole merged polygon): for each
// stored row, are its images, in EVERY placement, inside `b`, outside it, or
// is some image cut by it? A row whose images all lie inside answers `a & b`
// as it is stored and drops out of `a - b`; one whose images all lie outside
// is the reverse; any other row -- an image cut, or images on both sides --
// has to be computed flat. On a cut layer against an active-area layer nearly
// every row is of the first two kinds, so the answer stays at stored size.
//
// THE TEST, exact, on one closed box (an image's box; a subtree's box):
//   - CUT when an edge of `b` meets the box's open interior. A merged region
//     has `b` on one side of every edge, so such a box holds area of both;
//     an edge along the box's boundary does not count.
//   - otherwise the whole open box lies on one side, and the side of its
//     centre decides: a ray from the centre towards +x meets the region's
//     boundary first at a set of crossings whose orientation (an edge going
//     down has the region on the ray's start side, one going up does not)
//     says where the centre is; crossings that cancel (a hole's keyhole
//     cut, a vertex touched from above) are passed over.
// A row that is not a rectangle is judged by its box: never wrong (a box no
// edge enters holds the polygon on one side), at worst a cut it does not have.
//
// THE CLOSED FORM, for a join (`a.join(b)` read merged): an image sharing an
// edge with `b` merges with it, so there an edge meeting the CLOSED box --
// its border included -- counts as a cut. A box no edge meets is then apart
// from `b`'s boundary: wholly inside `b` (absorbed by the union) or wholly
// outside without touching it (a merged polygon of its own).
//
// THE WALK. Top-down over the placements: a subtree whose placed box no edge
// enters is marked inside or outside ONCE PER CELL (not per occurrence), so
// the work away from `b`'s boundary is per cell; where an edge enters, the
// cell's own rows are tested image by image and each placement member is
// descended into. Coordinates are doubled so that every box centre is a
// lattice point; crossings compare as exact fractions (128-bit products).
//
// Memory: the edge grid (16 B an edge -- its ends as 32-bit offsets from the
// region's lower-left corner, read straight from the caller's int32 or int64
// rings, never a widened copy -- 4 B per bin an edge's segment passes
// through -- about rows + columns crossed, never its box's area -- and 8 B
// a bin, about half as many bins as edges), and per thread one byte
// a row (or a query) and one a cell. The grid is built in parallel (counts
// and slots by atomic increments, then each bin's edge ids sorted, so the
// grid is the same for every thread count). A grid may be built once and
// related to several row sets (the rows of a layer, then pieces of them as
// query boxes): its build is paid once.
//
// ONE ANSWER PER LOCAL CONTEXT. Where an edge enters an occurrence, its own
// rows would be tested image by image -- for a standard cell, whose region
// edges (its own gates, say) lie among its own rows, that is every image of
// every placement. Instead the walk reads the region's edges that meet the
// open WINDOW around the cell's own rows (their box grown by one unit), maps
// them back into the cell's frame (a mirrored placement's edges reversed, so
// the region stays on their right; an axis-parallel edge clipped to the
// window) and sorts them: the occurrence's LOCAL KEY. Occurrences of a cell
// with the same key -- in any orientation -- see the same region inside the
// window: each piece of the window between the edges lies on the side its
// bordering edges' orientation gives, so every image there gets the same
// class. The first occurrence of a key is tested image by image and its
// classes kept; every later one reuses them. A window no edge meets holds
// the region on one side: its centre decides for all the cell's own rows.
// Exact by that argument. IN THE UNION FORM (overlapping rings, where an
// edge can lie inside the region) the edges in the window fix only how the
// winding sum changes inside it -- by the same amount across the same edge
// in every occurrence -- not its value: a ring round the whole window raises
// it everywhere. So the key also holds the sum at one REFERENCE POINT of the
// window, chosen in the cell's frame on no key edge (the same point for
// every occurrence with those edges) and counted in the top frame, where it
// does not depend on the placement's orientation. Two occurrences with the
// same edges and the same sum there have the same sum at every point of the
// window off the edges, so the same union inside it, and each own image the
// same class. Memory, per thread: a key's edges (32 B each), its level
// (8 B) and one byte an own row per distinct (cell, key), under a budget
// (`kContextBytes` in the source) past which nothing more is kept; a cell
// whose occurrences rarely repeat a key stops being keyed.

#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "hier/index.hpp"

namespace davinci::hier {

// The per-row answer bits: some image inside, some outside, some cut.
inline constexpr std::uint8_t kImageInside = 1;
inline constexpr std::uint8_t kImageOutside = 2;
inline constexpr std::uint8_t kImageCut = 4;

// The edges of a merged region, binned on a uniform grid, in doubled
// coordinates. Built from a ring stream (x, y, sizes) in one of two forms:
// with `wound` false, rings that all run the same way round (a merged
// region's export: outers one way, holes keyholed), where rings running both
// ways throw std::invalid_argument; with `wound` true, every ring wound with
// the region on its right as stored -- hulls clockwise, each hole a ring of
// its own counter-clockwise (Region.hull_and_hole_rings) -- so no keyhole
// cut, and no landing rounded onto a sloped edge, enters the grid. Either
// way a grid past its item budget or past four bins per edge (+ 65,536: an
// elongated extent, refused before any per-bin allocation) throws
// std::invalid_argument. `threads` 0 = OpenMP's default.
//
// THE UNION FORM (`union_of_rings`, with `wound`): the rings need not be a
// merged region -- they may abut, overlap and nest (one placed image of a
// stored layer each, never merged) -- and the region is their union. Every
// test stays exact: an edge in a box's open interior still answers "cut"
// (conservatively: an edge inside the union, where two images overlap or
// abut across the box, cuts it too), and `inside` asks the rings themselves:
// with each hull clockwise and each hole counter-clockwise, the sum of the
// winding numbers of the rings around a point is minus the number of rings
// enclosing it (holes counted against their hulls), so the point is in the
// union exactly when the sum is negative. Only rings whose box holds the
// point can enclose it, so a second grid lists each ring in the bins its box
// covers, and a query reads the rings of one bin, each edge of each once:
// O(rings over the bin x their edges), about four rectangles' edges on an
// implant layer. Memory: 4 B a ring (its edge range) and 4 B per (ring, bin)
// entry, plus 4 B a bin.
class EdgeGrid {
public:
    // `rings` is the stream the grid is built from; it is read during the
    // build only (the grid keeps its own compact edges).
    EdgeGrid(const RowsView& rings, int threads = 0, bool wound = false, bool union_of_rings = false);

    bool empty() const { return edges_.empty(); }
    bool union_form() const { return union_; }
    // Whether an edge meets the open interior of `box` (doubled coordinates).
    bool cuts(const Box& box) const { return any_edge_in(shifted(box), false); }
    // Whether an edge meets the closed `box`, its border included (doubled).
    bool meets(const Box& box) const { return any_edge_in(shifted(box), true); }
    // Whether the point (doubled) lies inside the region. Precondition: the
    // point is on no edge (the centre of a box `cuts` said no to).
    bool inside(i64 px, i64 py) const { return inside_local(px - origin_x_, py - origin_y_); }
    // The union form's winding sum around the point (doubled): minus the
    // rings enclosing it, holes counted against their hulls (0 for a merged
    // region's grid). Precondition as `inside`. O(rings over its bin x their
    // edges).
    i64 winding(i64 px, i64 py) const { return union_ ? winding_union(px - origin_x_, py - origin_y_) : 0; }
    // Every edge meeting the open interior of `box` (doubled), each once,
    // appended to `out` as its two ends (four values: a.x a.y b.x b.y,
    // doubled, the region on the right of a -> b); `ids` is the caller's
    // scratch. O(entries of the bins the box covers).
    void edges_in(const Box& box, std::vector<i64>& out, std::vector<i32>& ids) const;

private:
    // An edge's ends as offsets from the region's lower-left vertex (in
    // stream units, NOT doubled): any int32 layout's offsets fit, and an
    // int64 one's while its extent is under 2^32 (else the build refuses).
    struct Edge {
        std::uint32_t xa, ya, xb, yb;  // region on the right of a -> b
    };
    // An edge in the grid's own frame: doubled offsets.
    struct Doubled {
        i64 xa, ya, xb, yb;
    };
    std::vector<Edge> edges_;
    bool union_ = false;       // the union form: `inside` sums the rings over a bin
    i64 origin_x_ = 0;         // twice the region's least x and y: the grid's frame
    i64 origin_y_ = 0;
    Box extent_;               // in the grid's frame
    i64 bin_ = 1;
    i64 nx_ = 1, ny_ = 1;
    std::vector<i32> off_;     // per bin (nx * ny + 1)
    std::vector<i32> items_;   // edge ids, grouped by bin
    std::vector<i32> next_;    // per bin: the first non-empty bin of its row at or right of it (nx: none)
    // the union form: each ring's edges are edges_[ring_off_[r], ring_off_[r + 1]);
    // the rings whose box meets a bin are ring_items_[ring_bin_off_[b], ring_bin_off_[b + 1])
    std::vector<i32> ring_off_;
    std::vector<i32> ring_bin_off_;
    std::vector<i32> ring_items_;

    Doubled doubled_edge(std::size_t k) const {
        const Edge& e = edges_[k];
        return Doubled{2 * static_cast<i64>(e.xa), 2 * static_cast<i64>(e.ya), 2 * static_cast<i64>(e.xb),
                       2 * static_cast<i64>(e.yb)};
    }
    // A doubled box in the grid's frame.
    Box shifted(const Box& b) const {
        return Box{b.x0 - origin_x_, b.y0 - origin_y_, b.x1 - origin_x_, b.y1 - origin_y_};
    }
    i64 bin_x(i64 x) const;
    i64 bin_y(i64 y) const;
    // The bins (column, row span) a ring's box covers; empty for a ring
    // whose edges all collapsed.
    Box ring_bins(i64 ring) const;
    // The union form's grid of ring boxes (after `bin_edges`, same bins).
    void bin_rings(int team);
    // `inside` in the grid's frame; the union form's: the rings over the
    // point's bin, wound.
    bool inside_local(i64 px, i64 py) const;
    bool inside_union(i64 px, i64 py) const;
    i64 winding_union(i64 px, i64 py) const;
    // Whether an edge meets `box` (the grid's frame): its open interior, or
    // (`closed`) the closed box. Separating axes; the first meeting ends it.
    bool any_edge_in(const Box& box, bool closed) const;
    // Whether the edge `e` meets `box` (both the grid's frame), as above.
    static bool edge_meets_box(const Doubled& e, const Box& box, bool closed);
    // Fills `extent_`, the bin size and the bin index from `edges_`.
    void bin_edges(int team);
    // Collapses a keyhole ring's cut-line edge pairs (edges [s, s + n)).
    void drop_cut_lines(i64 s, i64 n);
};

// Query boxes asked in place of whole rows: the queries of row r are
// boxes[off[r] .. off[r + 1]) (4 i64 each, x0 y0 x1 y1, closed, the row's
// cell frame), every one inside its row's box (a piece of the row). `off`
// has one entry per row of the index's layer 0, plus one.
struct RowQueries {
    const i64* off = nullptr;
    const i64* boxes = nullptr;
};

// Per stored row of `index`'s layer 0, the OR of the answer bits over all
// its placed images (0 for a row `keep` leaves out or no top reaches).
// `keep`: one byte a row, nonzero = asked (null: every row). `threads` 0 =
// OpenMP's default. `closed`: an image whose closed box an edge meets is
// kImageCut (the join's test: touching merges); otherwise only an edge
// through its open interior is. With `queries`, the answer is per QUERY
// box instead (its images: the row's, each placing the query's box), `keep`
// ignored -- so pieces of a layer's rows are related on the layer's own
// index, which holds the placements once. `contexts` false: every own
// answer is tested image by image, whatever `image_contexts()` says -- for a
// caller whose rows are too few a cell for a local key to pay (the key costs
// its window's edges and, in the union form, one winding count; it saves only
// the own answers' tests). Throws what the walk refuses (a nesting past
// kMaxDepth).
std::vector<std::uint8_t> relate_images(const Index& index, const std::uint8_t* keep,
                                        const EdgeGrid& region, int threads, bool closed = false,
                                        const RowQueries* queries = nullptr, bool contexts = true);

// Whether `relate_images` answers an occurrence's own rows once per local
// context (the notes at the top). Only a test or an A/B measurement turns it
// off: the answers are the same either way.
inline std::atomic<bool> image_contexts_in_force{true};
inline bool image_contexts() { return image_contexts_in_force.load(std::memory_order_relaxed); }
// Turns it on or off for walks started from now on; returns the setting it
// replaces. For tests and A/B runs only.
inline bool set_image_contexts(bool on) { return image_contexts_in_force.exchange(on, std::memory_order_relaxed); }

// What the context answers have done since the process started, for the
// route's report: [0] occurrences keyed, [1] of them answered from a kept
// key, [2] answered whole by a window no edge meets, [3] own answers reused
// (rows or queries), [4] distinct keys kept. `out` holds five values.
void image_context_counts(std::int64_t* out);

}  // namespace davinci::hier
