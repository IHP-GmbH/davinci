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

#include "bridge/exact_detail.hpp"
#include "geometry/precise_clipper_union.hpp"

namespace davinci::bridge {

using namespace exact_detail;

namespace exact_detail {

namespace {

// Paths with their topology rebuilt from the paths alone, appended.
//
// EVERY HOLE IS CHECKED AGAINST ITS OWNER. The geometry core's sidecar gives
// a negative path to the smallest larger positive path its FIRST vertex is
// in or on -- and a loop split at a repeated vertex starts at that vertex,
// which every loop of the same path touches. So a hole could go to a piece
// it only touched, which the export cannot stitch (F7). A hole its owner
// does not contain goes to the smallest positive path that does; a negative
// path inside none is no hole -- a loop the rounding of a crossing turned
// inside out -- and is dropped, as flatten_tree drops one.
void append_with_sidecar(Paths64&& paths, geometry::LayerPolygons& out) {
    std::vector<int32_t> parent, owner;
    geometry::topology::build_sidecar_from_paths(paths, parent, owner);
    const size_t n = paths.size();
    std::vector<double> area(n);
    for (size_t k = 0; k < n; ++k) area[k] = Clipper2Lib::Area(paths[k]);
    std::vector<uint8_t> keep(n, 1);
    std::vector<Box> boxes;  // made on the first hole that needs a search
    for (size_t k = 0; k < n; ++k) {
        if (area[k] >= 0) continue;
        const int32_t o = owner[k];
        if (o >= 0 && static_cast<size_t>(o) != k && area[o] > 0 &&
            lies_inside(paths[k], paths[o])) {
            continue;
        }
        if (boxes.empty()) {
            boxes.reserve(n);
            for (const auto& p : paths) boxes.push_back(box_of(p));
        }
        int32_t best = -1;
        for (size_t j = 0; j < n; ++j) {
            if (area[j] <= -area[k] || (best >= 0 && area[j] >= area[best]) ||
                !box_holds(boxes[j], boxes[k]) || !lies_inside(paths[k], paths[j])) {
                continue;
            }
            best = static_cast<int32_t>(j);
        }
        if (best < 0) {
            keep[k] = 0;
            continue;
        }
        owner[k] = best;
        parent[k] = best;
    }
    std::vector<int32_t> at(n, -1);
    auto next = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < n; ++k) {
        if (keep[k]) at[k] = next++;
    }
    for (size_t k = 0; k < n; ++k) {
        if (!keep[k]) continue;
        out.paths.push_back(std::move(paths[k]));
        out.parent_idx.push_back(parent[k] < 0 ? -1 : at[parent[k]]);
        out.owner_idx.push_back(owner[k] < 0 || at[owner[k]] < 0 ? at[k] : at[owner[k]]);
    }
}

}  // namespace

namespace {

// The tail of a cluster's merge: `piece` is the union's polygons with their
// topology; `single` when the union answered at most one polygon.
void finish_merged_piece(geometry::LayerPolygons&& piece, bool single_answer, geometry::LayerPolygons& out) {
    if (single_answer) {
        geometry::LayerPolygons& single = piece;
        // a cut traced out and back (untrace_doubled_runs) comes back walked:
        // the hull and its hole, their topology rebuilt
        if (untrace_doubled_runs(single.paths)) {
            append_with_sidecar(std::move(single.paths), out);
            return;
        }
        // A touch drawn as a vertex inside an edge is made a shared vertex
        // first, so it is walked like any other (the paths keep their count
        // and order, so `single`'s topology stays valid).
        std::vector<Point64> shared;
        if (split_edges_at_vertices(single.paths, shared)) {
            append_with_sidecar(walk_joined_boundary(single.paths, shared), out);
            return;
        }
        // Appended with its topology shifted past what `out` already holds.
        const auto base = static_cast<int32_t>(out.paths.size());
        for (size_t k = 0; k < single.paths.size(); ++k) {
            out.paths.push_back(std::move(single.paths[k]));
            out.parent_idx.push_back(single.parent_idx[k] < 0 ? -1 : single.parent_idx[k] + base);
            out.owner_idx.push_back(single.owner_idx[k] < 0 ? -1 : single.owner_idx[k] + base);
        }
        return;
    }
    untrace_doubled_runs(piece.paths);  // the topology is rebuilt below either way
    append_with_sidecar(join_at_points(std::move(piece.paths)), out);
}

}  // namespace

// merge_cluster's union of what `clipper` holds as its subject, appended to
// `out`; the engine is cleared on the way.
void merge_added(Clipper2Lib::Clipper64& clipper, geometry::LayerPolygons& out) {
    Clipper2Lib::PolyTree64 tree;
    clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero, tree);
    clipper.Clear();
    const bool single = tree.Count() < 2;
    geometry::LayerPolygons piece;
    StrayHoles strays;
    for (size_t r = 0; r < tree.Count(); ++r) {
        flatten_tree(*tree.Child(r), -1, -1, piece, false, &strays);
    }
    place_stray_holes(strays, piece);
    tree.Clear();
    finish_merged_piece(std::move(piece), single, out);
}

// merge_cluster's union of rings holding a sloped edge: at 10^-4 dbu
// (precise_clipper_union.hpp), so that the engine's own scan line adds no
// snap to the reference's (merge_snap.hpp, applied by the caller); the
// topology of the flat answer built by topology_from_rings.
void merge_added_precise(Paths64&& subject, geometry::LayerPolygons& out) {
    Paths64 flat = geometry::precise_union_paths(subject);
    Paths64().swap(subject);
    geometry::LayerPolygons piece;
    topology_from_rings(std::move(flat), piece);
    size_t outers = 0;
    for (size_t k = 0; k < piece.paths.size() && outers < 2; ++k) {
        if (piece.owner_idx[k] == static_cast<int32_t>(k)) ++outers;
    }
    finish_merged_piece(std::move(piece), outers < 2, out);
}

// THE TOPOLOGY OF A FLAT UNION ANSWER, built fast: Clipper2's tree output
// spends nearly all of a big positive merge placing holes (measured: the
// final pass of 22,500 grown octagons, 0.80 s as a tree, 0.08 s as flat
// paths). Here every hole goes to the SMALLEST outer containing it and
// every outer inside a hole (an island) has that hole as its parent and
// owns itself -- what the tree gives -- found through a uniform grid of the
// containers' boxes and, for a container of many vertices, its BandedRing.
// A path of zero area is dropped, and so is a hole no outer contains (a
// loop the rounding turned inside out), as flatten_tree drops them.
// Work: about O(paths + edges) plus one banded scan per contained ring.
void topology_from_rings(Paths64&& paths, geometry::LayerPolygons& out) {
    const size_t n = paths.size();
    std::vector<double> area(n);
    std::vector<Box> boxes(n);
    Box all{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
    for (size_t k = 0; k < n; ++k) {
        area[k] = Clipper2Lib::Area(paths[k]);
        boxes[k] = box_of(paths[k]);
        all.x0 = std::min(all.x0, boxes[k].x0);
        all.y0 = std::min(all.y0, boxes[k].y0);
        all.x1 = std::max(all.x1, boxes[k].x1);
        all.y1 = std::max(all.y1, boxes[k].y1);
    }
    // The containers of each kind (outers hold holes, holes hold islands),
    // smallest first, on a grid of about one container per cell; a box over
    // more than kBigCells cells is kept in a list every query reads.
    constexpr int64_t kBigCells = 256;
    const int64_t side = std::max<int64_t>(
        1, static_cast<int64_t>(std::sqrt(static_cast<double>(n))) + 1);
    const int64_t cw = std::max<int64_t>(1, (all.x1 - all.x0) / side + 1);
    const int64_t ch = std::max<int64_t>(1, (all.y1 - all.y0) / side + 1);
    struct Grid {
        std::map<int64_t, std::vector<int32_t>> cells;
        std::vector<int32_t> big;
    };
    Grid grids[2];  // [0] outers, [1] holes
    std::vector<int32_t> by_size(n);
    std::iota(by_size.begin(), by_size.end(), 0);
    std::sort(by_size.begin(), by_size.end(),
              [&](int32_t x, int32_t y) { return std::fabs(area[x]) < std::fabs(area[y]); });
    for (int32_t k : by_size) {
        if (area[k] == 0) continue;
        Grid& g = grids[area[k] > 0 ? 0 : 1];
        const Box& b = boxes[k];
        const int64_t cx0 = (b.x0 - all.x0) / cw, cx1 = (b.x1 - all.x0) / cw;
        const int64_t cy0 = (b.y0 - all.y0) / ch, cy1 = (b.y1 - all.y0) / ch;
        if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > kBigCells) {
            g.big.push_back(k);
            continue;
        }
        for (int64_t cx = cx0; cx <= cx1; ++cx) {
            for (int64_t cy = cy0; cy <= cy1; ++cy) g.cells[cx * (side + 1) + cy].push_back(k);
        }
    }
    std::vector<std::unique_ptr<BandedRing>> banded(n);
    auto locate = [&](int32_t ring, const Point64& p) -> int {
        if (paths[ring].size() < 64) {
            const auto at = Clipper2Lib::PointInPolygon(p, paths[ring]);
            return at == Clipper2Lib::PointInPolygonResult::IsOn ? -1
                   : at == Clipper2Lib::PointInPolygonResult::IsInside ? 1 : 0;
        }
        if (!banded[ring]) banded[ring] = std::make_unique<BandedRing>(paths[ring]);
        return banded[ring]->locate(p);
    };
    // The smallest container of `kind` holding ring k: tested at k's first
    // vertex not on the container's boundary.
    auto container = [&](size_t k, int kind) -> int32_t {
        const Grid& g = grids[kind];
        const Point64& v0 = paths[k][0];
        const int64_t cell = ((v0.x - all.x0) / cw) * (side + 1) + (v0.y - all.y0) / ch;
        std::vector<int32_t> candidates = g.big;
        const auto it = g.cells.find(cell);
        if (it != g.cells.end()) candidates.insert(candidates.end(), it->second.begin(), it->second.end());
        std::sort(candidates.begin(), candidates.end(),
                  [&](int32_t x, int32_t y) { return std::fabs(area[x]) < std::fabs(area[y]); });
        for (int32_t c : candidates) {
            if (static_cast<size_t>(c) == k || std::fabs(area[c]) <= std::fabs(area[k]) ||
                !box_holds(boxes[c], boxes[k])) {
                continue;
            }
            int at = -1;
            for (size_t v = 0; v < paths[k].size() && at == -1; ++v) at = locate(c, paths[k][v]);
            if (at != 0) return c;  // inside, or every vertex on it: coincident, inside
        }
        return -1;
    };
    std::vector<int32_t> parent(n, -1), owner(n, -1);
    std::vector<uint8_t> keep(n, 1);
    for (size_t k = 0; k < n; ++k) {
        if (area[k] == 0) {
            keep[k] = 0;
        } else if (area[k] > 0) {
            owner[k] = static_cast<int32_t>(k);
            parent[k] = container(k, 1);
        } else {
            owner[k] = parent[k] = container(k, 0);
            if (owner[k] < 0) keep[k] = 0;
        }
    }
    std::vector<int32_t> at(n, -1);
    auto next = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < n; ++k) {
        if (keep[k]) at[k] = next++;
    }
    for (size_t k = 0; k < n; ++k) {
        if (!keep[k]) continue;
        out.paths.push_back(std::move(paths[k]));
        out.parent_idx.push_back(parent[k] < 0 || at[parent[k]] < 0 ? -1 : at[parent[k]]);
        out.owner_idx.push_back(at[owner[k]]);
    }
}

namespace {

// A crossing triangle collapses when one of its corners is routed through
// the opposite side's pixel, and both operands meet a newly computed corner.
// Test the output with its original edges: snapping every input vertex first
// also moves unrelated boundaries, which is not the boolean's contract.
bool crossing_triangle_collapses(const Path64& path, const Paths64& subject, const Paths64& clip) {
    if (path.size() != 3) return false;
    bool flat_pixel = false;
    for (size_t i = 0; i < 3; ++i)
        flat_pixel = flat_pixel || Clipper2Lib::SegmentPassesThroughPixel(
            path[(i + 1) % 3], path[(i + 2) % 3], path[i]);
    if (!flat_pixel) return false;
    for (const auto& corner : path) {
        bool input_vertex = false;
        bool subject_hit = false, clip_hit = false;
        for (const auto* operand : {&subject, &clip}) {
            bool& hit = operand == &subject ? subject_hit : clip_hit;
            for (const auto& ring : *operand) for (size_t i = 0; i < ring.size(); ++i) {
                const auto& a = ring[i];
                const auto& b = ring[(i + 1) % ring.size()];
                input_vertex = input_vertex || corner == a;
                hit = hit || corner == a || corner == b || Clipper2Lib::SegmentPassesThroughPixel(a, b, corner);
            }
        }
        if (!input_vertex && subject_hit && clip_hit) return true;
    }
    return false;
}

// WHETHER TWO RINGS OF A BOOLEAN'S ANSWER SHARE A STRETCH OF EDGE -- a seam
// between abutting pieces, which the two rings run in opposite directions
// along one line. Every edge becomes one record: its line (the reduced
// direction, made canonical, and the line's offset across that direction),
// its extent along the line, and whether it runs with the canonical
// direction or against it. One sort brings the edges of each line together
// in order of their start; one scan of each line then keeps, per running
// direction, the furthest end seen so far, and an edge that starts before
// the furthest end of an edge running the other way overlaps it by a
// positive length. Rings that only touch at a point share no stretch;
// a hole and its outer never run along one another. Exact: 128-bit
// products. O(E log E) for E edges; 56 B per edge, transient.
bool pieces_share_an_edge(const Paths64& rings) {
    struct EdgeOnLine {
        int64_t dx, dy;          // reduced direction, canonical sign
        __int128 offset;         // the line: dx * y - dy * x of any point on it
        __int128 from, to;       // extent along the line: dx * x + dy * y
        bool forward;            // runs along (dx, dy)
    };
    std::vector<EdgeOnLine> edges;
    size_t total = 0;
    for (const auto& ring : rings) total += ring.size();
    edges.reserve(total);
    for (const auto& ring : rings) {
        for (size_t i = 0, n = ring.size(); i < n; ++i) {
            const Point64& a = ring[i];
            const Point64& b = ring[(i + 1) % n];
            int64_t dx = b.x - a.x, dy = b.y - a.y;
            if (dx == 0 && dy == 0) continue;
            const int64_t g = std::gcd(dx, dy);
            dx /= g;
            dy /= g;
            const bool forward = dx > 0 || (dx == 0 && dy > 0);
            if (!forward) {
                dx = -dx;
                dy = -dy;
            }
            const __int128 ta = static_cast<__int128>(dx) * a.x + static_cast<__int128>(dy) * a.y;
            const __int128 tb = static_cast<__int128>(dx) * b.x + static_cast<__int128>(dy) * b.y;
            edges.push_back(EdgeOnLine{dx, dy,
                                       static_cast<__int128>(dx) * a.y - static_cast<__int128>(dy) * a.x,
                                       std::min(ta, tb), std::max(ta, tb), forward});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeOnLine& p, const EdgeOnLine& q) {
        if (p.dx != q.dx) return p.dx < q.dx;
        if (p.dy != q.dy) return p.dy < q.dy;
        if (p.offset != q.offset) return p.offset < q.offset;
        return p.from < q.from;
    });
    bool seen[2] = {false, false};
    __int128 furthest[2] = {0, 0};
    for (size_t k = 0; k < edges.size(); ++k) {
        const EdgeOnLine& e = edges[k];
        if (k == 0 || e.dx != edges[k - 1].dx || e.dy != edges[k - 1].dy || e.offset != edges[k - 1].offset) {
            seen[0] = seen[1] = false;
        }
        const int other = e.forward ? 0 : 1;
        if (seen[other] && furthest[other] > e.from) return true;
        const int mine = e.forward ? 1 : 0;
        furthest[mine] = seen[mine] ? std::max(furthest[mine], e.to) : e.to;
        seen[mine] = true;
    }
    return false;
}

}  // namespace

// THE ANSWER OF ONE TASK, fast paths first: a side that is absent, or the
// one pair of identical polygons a `layer - circles` (circles taken from
// the layer itself) is made of -- one Clipper call per such pair cost
// 17 s on trident's 359 k contacts. Everything else: one exact call.
//
// With `view`, a boolean also answers its MERGED VIEW where that differs:
// the pieces stitched where they touch at a point, as the merge stitches
// them, into a `*view` made for it, and true returned. A copied item and a
// lone piece are their own merged view, so only a clipped task can differ,
// and only a task that differs pays for a view (a slot is one pointer: a
// whole set per task measured +55 MB peak on trident's slice deck).
bool run_task(const Inputs& in, const Task& t, geometry::LayerPolygons& out,
              std::unique_ptr<geometry::LayerPolygons>* view, bool original_contours /* = false */) {
    const ExactOp op = in.op;
    if (!is_merge(op) && (t.a.empty() || t.b.empty())) {
        const bool keep_a = t.b.empty() && op != ExactOp::And;
        const bool keep_b = t.a.empty() && (op == ExactOp::Or || op == ExactOp::Xor);
        for (int32_t k : (keep_a ? t.a : keep_b ? t.b : std::vector<int32_t>{})) {
            copy_item(in, in.items[k], out);
        }
        return false;
    }
    if (is_merge(op) && t.a.size() == 1 && is_rectangle(in, in.items[t.a[0]])) {
        // A LONE POSITIVE RECTANGLE is its own merge: filler squares and
        // contacts, mostly -- aes's 143 k activ fillers took 0.35 s through
        // one Clipper call each against the geometry core's 0.07 s shortcut.
        copy_item(in, in.items[t.a[0]], out);
        return false;
    }
    if (!is_merge(op) && !original_contours && t.a.size() == 1 && t.b.size() == 1 &&
        same_item(in, in.items[t.a[0]], in.items[t.b[0]])) {
        if (op == ExactOp::And || op == ExactOp::Or) copy_item(in, in.items[t.a[0]], out);
        return false;
    }
    Paths64 subject, clip;
    for (int32_t k : t.a) {
        for (int32_t p : in.items[k].paths) subject.push_back(path_of(in, in.items[k], p));
    }
    if (op == ExactOp::Merge) {
        resolve_rings_wound_against_their_task(subject);
        split_rings_that_revisit_vertices(subject);
        merge_cluster(std::move(subject), out);  // snaps like the reference (merge_snap.hpp)
        return false;
    }
    b_paths_near(in, t, clip);
    if (is_merge(op)) {
        // A sizer's merge snaps like the reference too (merge_snap.hpp).
        geometry::snap_rings_for_merge(subject);
    }
    if (original_contours) {
        // Each source polygon fills either winding sign. A negative lobe
        // must not cancel another source polygon covering that same lobe.
        resolve_rings_wound_against_their_task(subject);
        resolve_rings_wound_against_their_task(clip);
    }
    const auto vertices_of = [](const Paths64& paths) {
        uint64_t total = 0;
        for (const auto& path : paths) total += path.size();
        return total;
    };
    const uint64_t inputs = vertices_of(subject) + vertices_of(clip);
    boolean_tasks.fetch_add(1, std::memory_order_relaxed);
    boolean_task_vertices.fetch_add(inputs, std::memory_order_relaxed);
    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(subject);
    if (!clip.empty()) clipper.AddClip(clip);
    // ORIGINAL CONTOURS MAY ANSWER PIECES THAT ABUT: swept as drawn, rows
    // that share an edge give pieces that share it. Two abutting boxes `&`
    // the same two boxes are two pieces with a common side where merged
    // operands give one polygon, and a reader of that answer sees the common
    // side as two facing edges 0 apart (a width check flags them; a staircase
    // sealring of abutting boxes did). So the operation is answered flat
    // first. Where two of its pieces share a stretch of edge
    // (pieces_share_an_edge), its collapsed crossing triangles are dropped
    // and the pieces united, which joins only what touches: the pieces never
    // overlap and every vertex is on the grid already, so no crossing is
    // rounded a second time. Where none do, the operation's own answer
    // stands, rings and starts as before. `answer` runs the operation, or
    // that union, into either output form. Cost: one more Clipper2 pass over
    // the task's inputs (or, with a seam, its answer), a sort of the
    // answer's edges (56 B each, transient).
    bool join_pieces = false;
    Paths64 swept;
    if (original_contours && !is_merge(op)) {
        clipper.Execute(clip_type(op), fill_rule(op), swept);
        join_pieces = pieces_share_an_edge(swept);
        boolean_task_vertices.fetch_add(join_pieces ? vertices_of(swept) : inputs,
                                        std::memory_order_relaxed);
        clipper.Clear();
        if (join_pieces) {
            std::erase_if(swept, [&](const Path64& path) {
                return crossing_triangle_collapses(path, subject, clip);
            });
            clipper.AddSubject(swept);
        } else {
            Paths64().swap(swept);
            clipper.AddSubject(subject);
            if (!clip.empty()) clipper.AddClip(clip);
        }
    }
    const auto answer = [&](Clipper2Lib::Clipper64& engine, auto& into) {
        if (join_pieces) {
            engine.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero, into);
        } else {
            engine.Execute(clip_type(op), fill_rule(op), into);
        }
    };
    // A BIG SIZER MERGE TAKES CLIPPER2'S FLAT ANSWER and places its holes
    // itself (topology_from_rings): the tree output spent ten times the
    // union's own time placing 22,201 holes in one hull.
    // 512: Lumos's Metal1 grown by 0.1 um (clusters of a few hundred to a
    // few thousand rings) 0.25 s with 2,048, 0.18 s with 512 (KLayout 0.19).
    constexpr size_t kFlatAnswerPaths = 512;
    const bool merge_flat = (op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach) &&
                            subject.size() > kFlatAnswerPaths;
    // A BIG `and` / `not` TAKES THE FLAT ANSWER TOO, WHEN IT HAS NO HOLE.
    // Clipper2's tree output resolves each output ring's owner through
    // the chain of rings it was split from, which grows with every cut:
    // on IHP's OpenTestChip, `gatpoly - activ` had one task of 2 poly
    // combs (15,646 vertices) against 694 activ strips answering 2.7 M
    // pieces, 208 s as a tree and 9 s as flat paths (the `&` of the same
    // task 15.8 s and 11 s). A hole-free answer has no owner to resolve:
    // the tree lists its rings in the flat answer's order, each its own
    // polygon, which is what topology_from_rings gives -- the same rows,
    // in the same order. An answer with a hole is computed again as a
    // tree (the tree and the flat placement may order a hole and its
    // outer differently), so the rows never depend on this choice.
    const bool boolean_flat = (op == ExactOp::And || op == ExactOp::Not) &&
                              subject.size() + clip.size() > kFlatAnswerPaths &&
                              flat_boolean_answers.load(std::memory_order_relaxed);
    Clipper2Lib::PolyTree64 tree;
    Paths64 flat;
    bool flat_answer = merge_flat;
    if (merge_flat) {
        clipper.Execute(clip_type(op), fill_rule(op), flat);
    } else if (boolean_flat) {
        answer(clipper, flat);
        flat_answer = std::none_of(flat.begin(), flat.end(),
                                   [](const Path64& p) { return Clipper2Lib::Area(p) < 0; });
        (flat_answer ? flat_boolean_taken : flat_boolean_retried).fetch_add(1, std::memory_order_relaxed);
        if (!flat_answer) {
            Paths64().swap(flat);
            Clipper2Lib::Clipper64 as_tree;
            as_tree.PreserveCollinear(false);
            if (join_pieces) {
                as_tree.AddSubject(swept);
            } else {
                as_tree.AddSubject(subject);
                if (!clip.empty()) as_tree.AddClip(clip);
            }
            answer(as_tree, tree);
        }
    } else {
        answer(clipper, tree);
    }
    // A BOOLEAN's ROWS ARE NOT STITCHED (the merge's are, merge_cluster):
    // KLayout keeps a kissing pair apart in a boolean's answer (parked P20;
    // `big & kiss2` is 2 polygons). But a command with merged semantics
    // reads that answer MERGED, and KLayout merges before it reads: four
    // bars touching at their corners are one ring with a hole to `holes()`
    // and `with_holes()`. So the stitched pieces are the boolean's merged
    // view, kept where they differ.
    //
    // THE SIZER'S MERGES ANSWER AS A BOOLEAN DOES: rows kissing at a point
    // stay two (KLayout's sizing of two boxes kissing at a corner is two,
    // test_cmd_merged_semantics), and the joined rows (join_at_points: the
    // stitch, then a kissing loop's hole walked out) are the merged view.
    geometry::LayerPolygons piece;
    // Collapsed crossing triangles of original contours go here, unless the
    // pieces were united above (which dropped them first).
    const bool drop_triangles = original_contours && !is_merge(op) && !join_pieces;
    if (flat_answer) {
        if (drop_triangles) std::erase_if(flat, [&](const Path64& path) {
            return crossing_triangle_collapses(path, subject, clip);
        });
        topology_from_rings(std::move(flat), piece);
    }
    StrayHoles strays;
    for (size_t r = 0; r < tree.Count(); ++r) {
        const auto& child = *tree.Child(r);
        if (drop_triangles && child.Count() == 0 &&
            crossing_triangle_collapses(child.Polygon(), subject, clip)) continue;
        flatten_tree(child, -1, -1, piece, false, &strays);
    }
    place_stray_holes(strays, piece);
    // AN XOR'S EDGE SHARED BY ITS TWO HALVES, TRACED TWICE. Where a piece of
    // a - b abuts a piece of b - a along an edge, Clipper2 2.0.1's xor can
    // answer that edge as two edges running opposite ways on one line -- a
    // zero-width slit -- instead of dropping it: on random scenes of 12 to 50
    // lattice boxes per operand in about one scene of ten (on rows and on
    // columns), and on merged bars and their grown copy minus boxes placed at
    // 270 degrees, where width and space read the slit's two edges as a
    // facing pair. An xor's own answer is read only as its merged view (its
    // rows are its two halves, rings.cpp boolean_exact_split), so it is
    // mended as the merge mends its unions: the stretch cancelled and the
    // boundary walked again, the topology rebuilt. Cost: one pass over the
    // answer's edges and the sorts of its axis-parallel ones; a repair walks
    // the answer once.
    if (op == ExactOp::Xor && untrace_doubled_runs(piece.paths)) {
        Paths64 walked = std::move(piece.paths);
        piece = geometry::LayerPolygons{};
        append_with_sidecar(std::move(walked), piece);
    }
    // Only a sloped edge has a crossing that rounds (put_hole_corners_on_their_outers).
    if (any_sloped_edge(subject) || any_sloped_edge(clip)) put_hole_corners_on_their_outers(piece);
    // A PATH THAT TOUCHES ITSELF IS SPLIT INTO ITS SIMPLE LOOPS. Clipper2
    // answers four bars meeting at their corners (`plate & bars`) as ONE
    // 16-vertex path visiting each corner twice: an outer and the hole it
    // frames, in one ring, so no command could see the hole. Split at the
    // repeated vertices it is an outward loop and an inward one -- a polygon
    // and its hole, owned by containment -- which is KLayout's merged view
    // (holes() 1, with_holes() 1). The ROWS stay one polygon where KLayout's
    // boolean answers four pieces: a row-count convention, kept open.
    if (std::any_of(piece.paths.begin(), piece.paths.end(), self_touches)) {
        Paths64 loops;
        for (auto& p : piece.paths) {
            if (self_touches(p)) {
                split_loops(p, loops);
            } else {
                loops.push_back(std::move(p));
            }
        }
        piece = geometry::LayerPolygons{};
        if (merge_flat) {
            topology_from_rings(std::move(loops), piece);
        } else {
            append_with_sidecar(std::move(loops), piece);
        }
    }
    // One polygon is its own merged view, as in merge_cluster.
    size_t hulls = 0;
    for (size_t k = 0; k < piece.paths.size(); ++k) {
        if (piece.owner_idx[k] == static_cast<int32_t>(k)) ++hulls;
    }
    if (view == nullptr || hulls < 2) {
        const auto base = static_cast<int32_t>(out.paths.size());
        for (size_t k = 0; k < piece.paths.size(); ++k) {
            out.paths.push_back(std::move(piece.paths[k]));
            out.parent_idx.push_back(piece.parent_idx[k] < 0 ? -1 : piece.parent_idx[k] + base);
            out.owner_idx.push_back(piece.owner_idx[k] < 0 ? -1 : piece.owner_idx[k] + base);
        }
        return false;
    }
    Paths64 joined = join_at_points(piece.paths);
    const bool differs = joined != piece.paths;
    if (differs) {
        *view = std::make_unique<geometry::LayerPolygons>();
        append_with_sidecar(std::move(joined), **view);
    }
    const auto base = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < piece.paths.size(); ++k) {
        out.paths.push_back(std::move(piece.paths[k]));
        out.parent_idx.push_back(piece.parent_idx[k] < 0 ? -1 : piece.parent_idx[k] + base);
        out.owner_idx.push_back(piece.owner_idx[k] < 0 ? -1 : piece.owner_idx[k] + base);
    }
    return differs;
}

// A GIANT POSITIVE MERGE IN BANDS: the sizer's rings of one cluster that a
// growth fused into one connected whole (22,500 octagons grown by 0.5 um
// are one polygon) were one single-threaded Clipper call. Here the items
// are cut into vertical bands by their boxes' centres, each band is merged
// on its own thread, and the bands' answers are merged once more.
//
// EXACT FOR A GROWTH: each item's rings wind non-negatively (design
// document: cover + [inside]), so a point's total winding is positive
// exactly where one band's is -- the union of the bands' positive regions,
// which the last pass computes (each band answer is a proper region, holes
// negative). Only MergePositive comes here; a shrink's MergePositiveEach
// never clusters.
// Precondition: t.b is empty. Work: the bands in parallel, then one pass
// over their answers (the fused boundary and the bands' seams).
void merge_positive_in_bands(const Inputs& in, const Task& t, geometry::LayerPolygons& out) {
    std::vector<std::pair<int64_t, int32_t>> by_centre;
    by_centre.reserve(t.a.size());
    for (int32_t k : t.a) {
        const Box& b = in.items[k].box;
        by_centre.emplace_back(b.x0 / 2 + b.x1 / 2, k);
    }
    std::sort(by_centre.begin(), by_centre.end());
    const size_t bands = static_cast<size_t>(std::max(2, omp_get_max_threads()));
    std::vector<Task> band_tasks(bands);
    for (size_t r = 0; r < by_centre.size(); ++r) {
        band_tasks[r * bands / by_centre.size()].a.push_back(by_centre[r].second);
    }
    std::vector<geometry::LayerPolygons> band_out(bands);
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < bands; ++b) {
        try {
            run_task(in, band_tasks[b], band_out[b], nullptr);
        } catch (...) {
#pragma omp critical(davinci_bridge_exact_band_failure)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    geometry::LayerPolygons joined;
    joined.layer_key = in.a.layer_key;
    for (auto& part : band_out) {
        const auto base = static_cast<int32_t>(joined.paths.size());
        for (size_t k = 0; k < part.paths.size(); ++k) {
            joined.paths.push_back(std::move(part.paths[k]));
            joined.parent_idx.push_back(part.parent_idx[k] < 0 ? -1 : part.parent_idx[k] + base);
            joined.owner_idx.push_back(part.owner_idx[k] < 0 ? -1 : part.owner_idx[k] + base);
        }
    }
    joined.topology_valid = true;
    std::vector<Item> joined_items;
    add_items(joined, false, joined_items);
    Task all;
    all.a.resize(joined_items.size());
    std::iota(all.a.begin(), all.a.end(), 0);
    const Inputs again{joined, nullptr, joined_items, in.op};
    run_task(again, all, out, nullptr);
}

namespace {

// THE EDGES OF ONE A POLYGON (hull and holes), indexed by their boxes, so a
// task can tell which of the B polygons its box meets can touch it at all
// (b_can_touch). Built only for a polygon of more than kIndexedEdges edges
// with more than kFilteredCandidates candidates.
// Memory: 32 B per edge for its ends and 32 B per edge box in the grid.
struct ItemEdges {
    std::vector<std::pair<Point64, Point64>> ends;
    BoxGrid grid;
};

// The edge index of item `it`: every edge of its paths with its box.
// O(vertices of the item).
ItemEdges item_edges(const Inputs& in, const Item& it) {
    std::vector<std::pair<Point64, Point64>> ends;
    std::vector<GridBox> boxes;
    for (int32_t p : it.paths) {
        const Path64& path = path_of(in, it, p);
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& a = path[v];
            const Point64& b = path[(v + 1) % path.size()];
            ends.emplace_back(a, b);
            boxes.push_back(GridBox{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x),
                                    std::max(a.y, b.y)});
        }
    }
    return ItemEdges{std::move(ends), BoxGrid(std::move(boxes))};
}

// Whether B polygon `m` can change `a & B` or `a - B` for the A polygon whose
// edges are `edges` and whose box is `a_box`. EXACT: when no edge of `a`
// meets the box of `m`, the boundary of `a` never enters that box, so `m`
// lies wholly in the material of `a` or wholly outside it (beyond its hull
// or inside one of its holes); one vertex of `m` tells which. A polygon
// wholly outside `a` adds nothing to `a & B` and takes nothing from `a - B`.
// A vertex on the boundary of `a` keeps `m` (no answer is decided there).
// O(edges of `a` near the box of `m`, then near the vertex's rightward ray).
bool b_can_touch(const Inputs& in, const ItemEdges& edges, const Box& a_box, const Item& m) {
    bool near = false;
    edges.grid.for_each_meeting(GridBox{m.box.x0, m.box.y0, m.box.x1, m.box.y1}, [&](uint32_t) {
        near = true;
        return false;
    });
    if (near) return true;
    const Point64& v = path_of(in, m, m.paths[0])[0];
    const __int128 X = static_cast<__int128>(v.x) * 2;
    const __int128 Y = static_cast<__int128>(v.y) * 2;
    const GridBox ray{v.x, v.y, std::max(a_box.x1, v.x + 1), v.y + 1};
    int crossings = 0;
    bool on = false;
    edges.grid.for_each_meeting(ray, [&](uint32_t e) {
        const int c = crosses_rightward_ray(edges.ends[e].first, edges.ends[e].second, X, Y);
        on = on || c < 0;
        crossings += c > 0 ? 1 : 0;
        return true;
    });
    return on || crossings % 2 == 1;
}

// THE TASKS of one cluster. A big `and`/`not` cluster whose B side is a few
// polygons -- the chip-sized boundary every drawn layer is reduced by in
// the sealring rule -- is split into one task per A polygon with the B
// polygons its box meets: A's polygons are disjoint and `a & B`, `a - B`
// stay inside `a`, so the pieces are the exact answer, and they run in
// parallel instead of as one single-threaded call over the whole layer.
//
// MORE B POLYGONS, THE SAME SPLIT through a grid of B's boxes. A big
// cluster against hundreds of B polygons was ONE task: on basilisk
// (deep) the merged Metal1 -- one cluster of 5.69 M polygons, a power
// mesh's box spanning the chip -- less its resistor marker placed 444
// times was one single-threaded Clipper2 call over the whole layer
// (3,015 s on the server; past a 12 GiB cap on a laptop). Each A polygon
// is still a task with the B polygons its box meets; A's polygons are
// disjoint, so the pieces are the exact answer. Basilisk's Metal3 less
// its resistor markers -- 1.46 M merged polygons, 945 k markers, one
// cluster -- was one 97 s single-threaded task the same way.
//
// AND WHEN B HAS MORE POLYGONS THAN A. On a GF180 caravel (caravel_18000abd)
// DF.2a's `comp_3p3v - poly2` is 2,699 diffusion polygons against 597,406
// gate polygons, one cluster because a die-wide comp ring (7,251 vertices)
// has a box meeting every one of them: it was one single-threaded call of
// 52 s, the same at 1, 2 and 12 threads. Split per A polygon, the ring's
// own task would still hold all 597,406; so a task of an A polygon with many
// edges and many candidates keeps only the B polygons that can touch it
// (b_can_touch) -- the ring keeps the few gates near its edges, not the
// core's gates inside its hole. A task copies the paths of each B polygon it
// lists into its Clipper2 call, so a B polygon whose box meets many A
// polygons is copied that many times: with more B polygons than A the split
// is kept only while the vertices listed over all tasks stay within
// kListedVertexFactor times the cluster's own, and the cluster stays one
// task otherwise. With no more B polygons than A the split is taken as
// before.
// Memory: 32 B per B polygon for the grid, 4 B per listing, and an edge
// grid (64 B an edge) for one filtered A polygon at a time.
constexpr int64_t kListedVertexFactor = 4;
constexpr size_t kFilteredCandidates = 64;

// Whether B polygon `m` can touch or lie inside the A polygon `it`:
// b_can_touch without an edge index, for a polygon of few edges. The same
// answer: an edge of `it` meeting the box of `m`, a vertex of `m` on the
// boundary of `it`, or that vertex inside `it` (the parity of the crossings
// of its rightward ray with every edge). O(edges of `it`).
bool b_can_touch_direct(const Inputs& in, const Item& it, const Item& m) {
    const Point64& v = path_of(in, m, m.paths[0])[0];
    const __int128 X = static_cast<__int128>(v.x) * 2;
    const __int128 Y = static_cast<__int128>(v.y) * 2;
    int crossings = 0;
    for (int32_t p : it.paths) {
        const Path64& path = path_of(in, it, p);
        for (size_t k = 0; k < path.size(); ++k) {
            const Point64& a = path[k];
            const Point64& b = path[(k + 1) % path.size()];
            const Box edge{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
            if (touch(edge, m.box)) return true;
            const int c = crosses_rightward_ray(a, b, X, Y);
            if (c < 0) return true;
            crossings += c;
        }
    }
    return crossings % 2 == 1;
}

// THE TASKS OF A UNION'S CLUSTER, one per group of polygons that can share
// a point. A cluster is the items whose boxes chain, and in a union of two
// merged operands a box is a poor witness: on basilisk's Metal1 the power
// mesh's box covers every one of the 545,992 fill squares, so the mesh
// (16.9 M vertices) and all the squares were one cluster and one
// single-threaded Clipper2 call of 51 s with 29 threads idle -- though no
// square touches drawn metal, and the answer was the operands' polygons as
// they stood. Here each A polygon is paired with the B polygons that can
// touch it or lie inside it (b_can_touch: an edge of A meets the B box, or
// a vertex of B lies on or inside A's material), the pairs are joined into
// groups (a B polygon can link two A polygons), and each group is a task:
// a group of one side only is copied by run_task, a mixed one is one
// Clipper2 call over that group alone.
//
// EXACT. A's polygons share no point (A is merged), nor do B's. When no edge
// of an A polygon meets the box of a B polygon, A's boundary never enters
// that box, so the B polygon lies wholly inside A's material or wholly
// outside it, and a vertex's ray parity tells which; outside, the two share
// no point. So polygons of different groups share no point: the union of
// the cluster is the concatenation of the groups' unions, and so is its
// stitched view (pieces touching at a point lie in one group).
//
// Order: the groups by their first item -- A's first, in A's order, then
// B's -- the order the cluster's single task gave its copies, so the answer's
// order holds at every thread count. Work: a grid of B's boxes, one query
// per A polygon (threads), an edge index (item_edges) for an A polygon of
// many edges with many candidates, and one b_can_touch per pair whose boxes
// meet. Memory: 32 B per B polygon (the grid), 8 B per item (the groups and
// their slots), and the edge index of one indexed A polygon per thread at a
// time.
void split_union_cluster(const Inputs& in, const Task& whole, std::vector<Task>& out) {
    const std::vector<Item>& items = in.items;
    const size_t na = whole.a.size();
    const size_t nb = whole.b.size();
    std::vector<GridBox> b_boxes;
    b_boxes.reserve(nb);
    for (int32_t m : whole.b) {
        const Box& b = items[m].box;
        b_boxes.push_back(GridBox{b.x0, b.y0, b.x1, b.y1});
    }
    const BoxGrid grid(std::move(b_boxes));
    ClusterRoots groups(na + nb);
    const auto polygons = static_cast<int64_t>(na);
#pragma omp parallel if (polygons > 4096)
    {
        std::vector<uint32_t> candidates;
#pragma omp for schedule(dynamic, 256)
        for (int64_t i = 0; i < polygons; ++i) {
            const Item& it = items[whole.a[static_cast<size_t>(i)]];
            const Box& a = it.box;
            candidates.clear();
            grid.for_each_meeting(GridBox{a.x0, a.y0, a.x1, a.y1}, [&](uint32_t id) {
                candidates.push_back(id);
                return true;
            });
            if (candidates.empty()) continue;
            const auto self = static_cast<int32_t>(i);
            if (candidates.size() > kFilteredCandidates &&
                vertices_of(in, it) > static_cast<int64_t>(kIndexedEdges)) {
                const ItemEdges edges = item_edges(in, it);
                for (uint32_t id : candidates) {
                    if (b_can_touch(in, edges, a, items[whole.b[id]])) groups.unite(self, static_cast<int32_t>(na + id));
                }
            } else {
                for (uint32_t id : candidates) {
                    if (b_can_touch_direct(in, it, items[whole.b[id]])) groups.unite(self, static_cast<int32_t>(na + id));
                }
            }
        }
    }
    std::vector<int32_t> slot(na + nb, -1);
    const size_t first = out.size();
    for (size_t s = 0; s < na + nb; ++s) {
        int32_t& t = slot[static_cast<size_t>(groups.find(static_cast<int32_t>(s)))];
        if (t < 0) {
            t = static_cast<int32_t>(out.size() - first);
            out.emplace_back();
        }
        Task& task = out[first + static_cast<size_t>(t)];
        if (s < na) {
            task.a.push_back(whole.a[s]);
        } else {
            task.b.push_back(whole.b[s - na]);
        }
    }
}

}  // namespace

// The tasks of the cluster `members` (item indexes) appended to `out`.
// `in` holds the operands and the items; `a_polygons` whether A's items are
// whole polygons (a topology sidecar). O(listings) plus the filtering above.
void tasks_of(const Inputs& in, const std::vector<int32_t>& members, bool a_polygons,
              std::vector<Task>& out) {
    const std::vector<Item>& items = in.items;
    const ExactOp op = in.op;
    Task whole;
    for (int32_t k : members) (items[k].from_b ? whole.b : whole.a).push_back(k);
    constexpr size_t kSplitA = 64;
    constexpr size_t kFewB = 64;
    // ONLY WHEN A's ITEMS ARE WHOLE POLYGONS: without a topology sidecar a
    // hole path would be a task of its own and read as material.
    if (a_polygons && (op == ExactOp::And || op == ExactOp::Not) &&
        whole.a.size() > kSplitA && whole.b.size() <= kFewB) {
        for (int32_t k : whole.a) {
            Task t;
            t.a.push_back(k);
            for (int32_t m : whole.b) {
                if (touch(items[k].box, items[m].box)) t.b.push_back(m);
            }
            out.push_back(std::move(t));
        }
        return;
    }
    if (a_polygons && (op == ExactOp::And || op == ExactOp::Not) &&
        whole.a.size() > kSplitA && box_grid_fits(whole.b.size())) {
        const bool bounded = whole.b.size() > whole.a.size();
        int64_t budget = 0;
        if (bounded) {
            for (int32_t k : members) budget += vertices_of(in, items[k]);
            budget *= kListedVertexFactor;
        }
        std::vector<GridBox> b_boxes;
        b_boxes.reserve(whole.b.size());
        for (int32_t m : whole.b) {
            const Box& b = items[m].box;
            b_boxes.push_back(GridBox{b.x0, b.y0, b.x1, b.y1});
        }
        const BoxGrid grid(std::move(b_boxes));
        const size_t first_task = out.size();
        int64_t listed = 0;
        for (int32_t k : whole.a) {
            Task t;
            t.a.push_back(k);
            const Box& a = items[k].box;
            grid.for_each_meeting(GridBox{a.x0, a.y0, a.x1, a.y1}, [&](uint32_t id) {
                t.b.push_back(whole.b[id]);
                return true;
            });
            if (bounded && t.b.size() > kFilteredCandidates &&
                vertices_of(in, items[k]) > static_cast<int64_t>(kIndexedEdges)) {
                const ItemEdges edges = item_edges(in, items[k]);
                t.b.erase(std::remove_if(t.b.begin(), t.b.end(),
                                         [&](int32_t m) { return !b_can_touch(in, edges, a, items[m]); }),
                          t.b.end());
            }
            if (bounded) {
                for (int32_t m : t.b) listed += vertices_of(in, items[m]);
                if (listed > budget) {
                    // too many copies: the cluster stays one task
                    out.resize(first_task);
                    out.push_back(std::move(whole));
                    return;
                }
            }
            // in B's own order, as the linear scan lists them
            std::sort(t.b.begin(), t.b.end());
            out.push_back(std::move(t));
        }
        return;
    }
    // A UNION'S CLUSTER OF MANY ITEMS WITH BOTH SIDES: split by what can share
    // a point (split_union_cluster). Both operands whole polygons, so a hole
    // is read with its hull; B's boxes must fit a grid.
    if (a_polygons && op == ExactOp::Or && in.b != nullptr && in.b->has_valid_topology() && !whole.a.empty() &&
        !whole.b.empty() && whole.a.size() + whole.b.size() > kSplitA && box_grid_fits(whole.b.size())) {
        split_union_cluster(in, whole, out);
        return;
    }
    out.push_back(std::move(whole));
}

namespace {

uint64_t hash_item(const Inputs& in, const Item& it) {
    uint64_t h = 1469598103934665603ULL ^ it.paths.size();
    for (int32_t p : it.paths) {
        const Path64& path = path_of(in, it, p);
        h = (h ^ path.size()) * 1099511628211ULL;
        for (const auto& pt : path) {
            h = (h ^ static_cast<uint64_t>(pt.x)) * 1099511628211ULL;
            h = (h ^ static_cast<uint64_t>(pt.y)) * 1099511628211ULL;
        }
    }
    return h;
}

}  // namespace

// IDENTICAL POLYGONS OF THE TWO OPERANDS, paired and taken out before the
// clustering. Both operands are merged, so nothing else in B can overlap a
// polygon B shares with A: the pair contributes exactly that polygon to
// `and` and `or` and nothing to `not` and `xor`. This is the deck's
// `layer - circles` (circles are polygons of the layer) and every
// self-boolean; left in, the pairs' boxes chain neighbours into big
// clusters of coincident edges -- trident's 50 layers, layer & layer:
// 29.3 s exact against 6.2 s tiled before this pass.
std::vector<int32_t> pair_identical(const Inputs& in, std::vector<uint8_t>& gone) {
    std::vector<int32_t> keep_a;
    std::vector<std::pair<uint64_t, int32_t>> bkeys;
    for (size_t k = 0; k < in.items.size(); ++k) {
        if (in.items[k].from_b) bkeys.emplace_back(hash_item(in, in.items[k]), static_cast<int32_t>(k));
    }
    std::sort(bkeys.begin(), bkeys.end());
    for (size_t k = 0; k < in.items.size(); ++k) {
        if (in.items[k].from_b) continue;
        const uint64_t h = hash_item(in, in.items[k]);
        auto it = std::lower_bound(bkeys.begin(), bkeys.end(), std::make_pair(h, int32_t{-1}));
        for (; it != bkeys.end() && it->first == h; ++it) {
            if (!gone[it->second] && same_item(in, in.items[k], in.items[it->second])) {
                gone[k] = gone[it->second] = 1;
                keep_a.push_back(static_cast<int32_t>(k));
                break;
            }
        }
    }
    return keep_a;
}

// The parts of every task, in task order, as one set with its topology.
// Each part of `parts` is taken -- moved, or with `keep` copied, because
// the rows still need it -- or, where `pick` holds one for that task, the
// part of `pick` instead, moved.
geometry::LayerPolygons assemble(
    std::vector<geometry::LayerPolygons>& parts,
    std::vector<std::unique_ptr<geometry::LayerPolygons>>* pick,
    uint32_t layer_key, bool keep, Cancellation cancel /* = {} */) {
    auto chosen = [&](size_t t) -> bool {
        return pick != nullptr && t < pick->size() && (*pick)[t] != nullptr;
    };
    geometry::LayerPolygons out;
    out.layer_key = layer_key;
    size_t total = 0;
    for (size_t t = 0; t < parts.size(); ++t) {
        if ((t & 16383) == 0) cancel.checkpoint();
        total += (chosen(t) ? *(*pick)[t] : parts[t]).paths.size();
    }
    out.paths.reserve(total);
    out.parent_idx.reserve(total);
    out.owner_idx.reserve(total);
    for (size_t t = 0; t < parts.size(); ++t) {
        if ((t & 16383) == 0) cancel.checkpoint();
        const bool from_pick = chosen(t);
        auto& p = from_pick ? *(*pick)[t] : parts[t];
        const auto base = static_cast<int32_t>(out.paths.size());
        for (size_t k = 0; k < p.paths.size(); ++k) {
            if ((k & 16383) == 0) cancel.checkpoint();
            if (keep && !from_pick) {
                out.paths.push_back(p.paths[k]);
            } else {
                out.paths.push_back(std::move(p.paths[k]));
            }
            out.parent_idx.push_back(p.parent_idx[k] < 0 ? -1 : p.parent_idx[k] + base);
            out.owner_idx.push_back(p.owner_idx[k] < 0 ? -1 : p.owner_idx[k] + base);
        }
    }
    // Merged in the Clipper sense -- no two polygons overlap -- which is
    // what the geometry core's operations read the flag as; a boolean's rows
    // may still touch at a point, and their merged view is the stitched one.
    out.topology_valid = true;
    out.merge_normalized = true;
    return out;
}

// THE SORTED RECTANGLES PUT BACK WHERE THE CLUSTERS WOULD HAVE ANSWERED
// THEM: a rectangle the sort answered (sort_rectangle_pieces) never became an
// item, so `parts` holds only the clipped tasks. The answer's order is the
// clusters' order of first appearance, which is A's path order; here the
// kept rectangles (verdict `kept`) join that order at their own path index,
// consecutive ones as one part, between the clusters' task parts.
//
// Inputs: the clusters `members` (item indices, ascending -- A's items come
// before B's, so every cluster holding an A item precedes every B-only
// one), their task ranges `cluster_tasks` (cluster c owns tasks
// [cluster_tasks[c], cluster_tasks[c + 1])), and `parts` / `views` per task,
// replaced by the interleaved lists (`views` empty when no view is wanted).
// A kept rectangle is its own merged view: it touches no other piece (A is
// merged, so no other polygon of A touches it, and every piece lies in its
// own polygon of A). Work: O(paths of A + tasks); the rectangles are copied
// once, as the answer.
void interleave_sorted(const geometry::LayerPolygons& a, const std::vector<uint8_t>& sorted,
                       PieceVerdict kept, const std::vector<Item>& items,
                       const std::vector<std::vector<int32_t>>& members,
                       const std::vector<size_t>& cluster_tasks,
                       std::vector<geometry::LayerPolygons>& parts,
                       std::vector<std::unique_ptr<geometry::LayerPolygons>>& views) {
    const bool with_views = !views.empty();
    std::vector<geometry::LayerPolygons> ordered;
    std::vector<std::unique_ptr<geometry::LayerPolygons>> ordered_views;
    geometry::LayerPolygons run;
    auto flush_run = [&] {
        if (run.paths.empty()) return;
        ordered.push_back(std::move(run));
        if (with_views) ordered_views.emplace_back();
        run = geometry::LayerPolygons{};
    };
    size_t c = 0;
    auto emit_cluster = [&] {
        flush_run();
        for (size_t t = cluster_tasks[c]; t < cluster_tasks[c + 1]; ++t) {
            ordered.push_back(std::move(parts[t]));
            if (with_views) ordered_views.push_back(std::move(views[t]));
        }
        ++c;
    };
    // whether cluster c is answered before A's path `limit`
    auto comes_before = [&](size_t limit) {
        const Item& first = items[static_cast<size_t>(members[c][0])];
        return !first.from_b && static_cast<size_t>(first.paths[0]) < limit;
    };
    for (size_t k = 0; k < a.paths.size(); ++k) {
        if (sorted[k] != static_cast<uint8_t>(kept)) continue;
        while (c < members.size() && comes_before(k)) emit_cluster();
        run.paths.push_back(a.paths[k]);
        run.parent_idx.push_back(-1);
        run.owner_idx.push_back(static_cast<int32_t>(run.paths.size() - 1));
    }
    flush_run();
    while (c < members.size()) emit_cluster();
    parts = std::move(ordered);
    views = std::move(ordered_views);
}

}  // namespace exact_detail

}  // namespace davinci::bridge
