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

namespace davinci::bridge {

using namespace exact_detail;

namespace exact_detail {

// The items of one operand, appended to `items`. `sorted`, when given, is a
// verdict per path -- sort_rectangle_pieces' for a set with topology, or
// rectangles_inside_other_rows' flag (1, read as Inside) for raw rows: a
// polygon whose verdict is not Open is already answered and gets no item.
void add_items(const geometry::LayerPolygons& set, bool from_b,
               std::vector<Item>& items, const std::vector<uint8_t>* sorted /* = nullptr */, Cancellation cancel /* = {} */) {
    const size_t n = set.paths.size();
    if (!set.has_valid_topology()) {
        for (size_t k = 0; k < n; ++k) {
            if ((k & 16383) == 0) cancel.checkpoint();
            if (sorted != nullptr && (*sorted)[k] != static_cast<uint8_t>(PieceVerdict::Open)) continue;
            items.push_back(Item{from_b, {static_cast<int32_t>(k)}, box_of(set.paths[k], cancel)});
        }
        return;
    }
    std::vector<int32_t> slot(n, -1);
    const size_t first = items.size();
    for (size_t k = 0; k < n; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        const auto owner = static_cast<size_t>(
            geometry::topology::normalize_owner_index(set.owner_idx[k], n, k));
        if (owner == k && sorted != nullptr &&
            (*sorted)[k] != static_cast<uint8_t>(PieceVerdict::Open)) {
            continue;
        }
        if (owner == k) {
            slot[k] = static_cast<int32_t>(items.size());
            items.push_back(Item{from_b, {static_cast<int32_t>(k)}, box_of(set.paths[k], cancel)});
        }
    }
    for (size_t k = 0; k < n; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        const auto owner = static_cast<size_t>(
            geometry::topology::normalize_owner_index(set.owner_idx[k], n, k));
        if (owner != k && slot[owner] >= 0) {
            items[static_cast<size_t>(slot[owner])].paths.push_back(static_cast<int32_t>(k));
        }
    }
    (void)first;
}

namespace {

struct Dsu {
    std::vector<int32_t> parent;
    explicit Dsu(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int32_t find(int32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(int32_t a, int32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[std::max(a, b)] = std::min(a, b);
        }
    }
};

// Whether a path's signed area is exactly zero: twice the area summed in
// 128-bit integers (each term a product of two coordinates), so a real
// sliver is never read as empty the way a floating-point sum of large
// coordinates could. O(n).
bool encloses_nothing(const Path64& path) {
    __int128_t twice_area = 0;
    for (size_t k = 0, n = path.size(); k < n; ++k) {
        const auto& a = path[k];
        const auto& b = path[(k + 1) % n];
        twice_area += static_cast<__int128_t>(a.x) * b.y - static_cast<__int128_t>(b.x) * a.y;
    }
    return twice_area == 0;
}

// Whether a PolyTree node plays the role of a hole. Clipper2's IsHole() is
// the PARITY OF THE NODE'S DEPTH, which is the role everywhere except below
// an island Clipper2 filed one level too deep (flatten_outer_children):
// that island's holes, and everything nested in them, sit one level deeper
// than their role, so their roles are read `inverted`.
bool plays_hole(const Clipper2Lib::PolyPath64& node, bool inverted) {
    return node.IsHole() != inverted;
}

void flatten_outer_children(const Clipper2Lib::PolyPath64& outer, int32_t outer_at,
                            bool inverted, geometry::LayerPolygons& out,
                            StrayHoles* strays = nullptr);

}  // namespace

// One polygon of a PolyTree and everything nested in it, appended to `out`
// as paths with their topology: a hole's parent and owner are its outer;
// an island in a hole owns itself and its parent is the hole.
//
// Inputs: `node`, the subtree; `parent` and `owner`, the indices in `out`
// its path is given if it is kept as a hole (an outer owns itself; -1 for a
// root); `inverted`, whether this subtree's roles are the opposite of
// Clipper2's depth parity (plays_hole). Output: `out` grows by the kept
// paths, in depth-first order. O(vertices) per node, plus the island scan
// of flatten_outer_children; recursion depth is the tree's depth.
//
// A PATH THE ROUNDING TURNED INSIDE OUT IS DROPPED. Clipper2 answers an
// outer positive and a hole negative, but it cuts the crossings it computes
// to the grid (F9), and on a sliver thinner than a dbu that can reverse the
// order of a loop's vertices -- measured on rings_doublebus PH.SZ3, an outer
// of three vertices and area -0.5. Kept, everything after read it by its
// orientation, as a hole, and gave it to a piece it only touched, which the
// export could not stitch: the whole report was lost (F7). The loop covers
// no area of its own; what is nested in it keeps its role.
//
// A PATH OF ZERO AREA IS DROPPED TOO, for the same reason: since the
// crossings are rounded to nearest (patch 0003), that sliver's three
// vertices land on one line -- (67136,197622) (67139,197626) (67142,197630)
// -- instead of reversing. It covers nothing and KLayout answers no such
// polygon.
//
// BUT A RING OF NEGATIVE AREA IN AN OUTER'S ROLE MAY BE A REAL HOLE. Where
// squares kiss at their corners, Clipper2 can file a hole whose corners all
// lie on its hull BESIDE that hull instead of under it: measured on a 3 x 3
// lattice of 100 dbu squares, the hole (200,100)-(300,200), area -10,000, a
// ROOT of the tree beside its hull and three corner squares; and on the
// same lattice standing as an island in a frame's hole, a hole of the
// lattice filed beside the lattice, under the frame's hole. Dropped, such a
// hole came back filled. So with `strays`, a ring in an outer's role of
// negative, non-zero area is not dropped here but set aside whole, subtree
// included, for place_stray_holes, which keeps it only as a hole of
// material that covers it -- the inside-out sliver lies beside material,
// never in it, and is still dropped there. Without `strays` it is dropped
// as before.
void flatten_tree(const Clipper2Lib::PolyPath64& node, int32_t parent,
                  int32_t owner, geometry::LayerPolygons& out, bool inverted /* = false */,
                  StrayHoles* strays /* = nullptr */) {
    const auto me = static_cast<int32_t>(out.paths.size());
    const bool hole = plays_hole(node, inverted);
    const double area = Clipper2Lib::Area(node.Polygon());
    const bool degenerate = encloses_nothing(node.Polygon());
    if (strays != nullptr && !hole && area < 0 && !degenerate &&
        stray_holes_offered.load(std::memory_order_relaxed)) {
        strays->push_back({&node, parent, inverted});
        return;
    }
    if (degenerate || (hole ? area > 0 : area < 0)) {
        for (size_t c = 0; c < node.Count(); ++c) {
            const auto& child = *node.Child(c);
            if (hole) {
                flatten_tree(child, parent, owner, out, inverted, strays);  // an island
            } else {
                for (size_t g = 0; g < child.Count(); ++g) {
                    flatten_tree(*child.Child(g), parent, -1, out, inverted, strays);  // islands
                }
            }
        }
        return;
    }
    out.paths.push_back(node.Polygon());
    out.parent_idx.push_back(parent);
    out.owner_idx.push_back(hole ? owner : me);
    if (hole) {
        for (size_t c = 0; c < node.Count(); ++c) {
            flatten_tree(*node.Child(c), me, owner, out, inverted, strays);
        }
        return;
    }
    flatten_outer_children(node, me, inverted, out, strays);
}

namespace {

GridBox grid_box_of(const Box& b) { return GridBox{b.x0, b.y0, b.x1, b.y1}; }

// Boxes searched for the ones meeting a query box: a BoxGrid, or, past the
// grid's limit, one test per box. Box i keeps id i.
class BoxSearch {
public:
    // Takes `boxes` over. O(n + the grid's stamps).
    explicit BoxSearch(std::vector<GridBox> boxes) {
        if (box_grid_fits(boxes.size())) {
            grid_ = std::make_unique<BoxGrid>(std::move(boxes));
        } else {
            boxes_ = std::move(boxes);
        }
    }

    // Box `id` as it was given. O(1).
    const GridBox& box(size_t id) const { return grid_ ? grid_->box(id) : boxes_[id]; }

    // Calls `visit(id)` for every box meeting `query` (closed boxes), in no
    // particular order. Work: the grid's cells under the query plus its
    // wide list, or every box past the limit.
    template <typename Visit>
    void for_each_meeting(const GridBox& query, Visit&& visit) const {
        if (grid_) {
            grid_->for_each_meeting(query, [&](uint32_t id) {
                visit(id);
                return true;
            });
            return;
        }
        for (size_t id = 0; id < boxes_.size(); ++id) {
            if (grid_boxes_meet(boxes_[id], query)) visit(static_cast<uint32_t>(id));
        }
    }

private:
    std::unique_ptr<BoxGrid> grid_;
    std::vector<GridBox> boxes_;
};

// The holes of the kept outers of one tree reading -- the paths whose
// parent an outer is -- for the material tests of place_stray_holes.
//
// The paths of `out` below `paths` are grouped by parent once (a counting
// sort: 4 B per path for the offsets, 4 B per hole for the ids), so an
// outer's holes are found without a scan of `out`. An outer tried as a
// stray's owner gets a box index of its holes the first time it is tried
// (32 B per hole plus the grid's stamps), so each later test reads only the
// holes whose boxes meet the stray's. Holes placed after the grouping (the
// strays of the same round) are kept in a short list per outer and tested
// one by one.
class OuterHoles {
public:
    // Groups the holes of the outers among the first `paths` paths of
    // `out`, which must outlive this. O(paths).
    OuterHoles(const geometry::LayerPolygons& out, size_t paths) : out_(out), start_(paths + 1, 0) {
        auto is_hole_of_outer = [&](size_t k) {
            const int32_t p = out.parent_idx[k];
            return p >= 0 && static_cast<size_t>(p) != k && static_cast<size_t>(p) < paths &&
                   out.owner_idx[static_cast<size_t>(p)] == p;
        };
        for (size_t k = 0; k < paths; ++k) {
            if (is_hole_of_outer(k)) ++start_[static_cast<size_t>(out.parent_idx[k]) + 1];
        }
        for (size_t k = 0; k < paths; ++k) start_[k + 1] += start_[k];
        ids_.resize(start_[paths]);
        std::vector<uint32_t> cursor(start_.begin(), start_.end() - 1);
        for (size_t k = 0; k < paths; ++k) {
            if (is_hole_of_outer(k)) ids_[cursor[static_cast<size_t>(out.parent_idx[k])]++] = static_cast<int32_t>(k);
        }
    }

    // Records `hole`, placed in `outer` after the grouping. O(1).
    void add(size_t outer, int32_t hole) { added_[outer].push_back(hole); }

    // The holes of `outer` whose boxes meet `query`, in path order. Work:
    // the outer's box index (built on its first call), the added holes.
    std::vector<int32_t> meeting(size_t outer, const Box& query) {
        std::vector<int32_t> found;
        const GridBox q = grid_box_of(query);
        if (outer + 1 < start_.size() && start_[outer] < start_[outer + 1]) {
            const uint32_t first = start_[outer];
            auto index = indexes_.find(outer);
            if (index == indexes_.end()) {
                std::vector<GridBox> boxes;
                boxes.reserve(start_[outer + 1] - first);
                for (uint32_t h = first; h < start_[outer + 1]; ++h) {
                    boxes.push_back(grid_box_of(box_of(out_.paths[static_cast<size_t>(ids_[h])])));
                }
                index = indexes_.emplace(outer, std::make_unique<BoxSearch>(std::move(boxes))).first;
            }
            index->second->for_each_meeting(q, [&](uint32_t id) { found.push_back(ids_[first + id]); });
        }
        const auto more = added_.find(outer);
        if (more != added_.end()) {
            for (int32_t h : more->second) {
                if (grid_boxes_meet(grid_box_of(box_of(out_.paths[static_cast<size_t>(h)])), q)) found.push_back(h);
            }
        }
        std::sort(found.begin(), found.end());
        return found;
    }

private:
    const geometry::LayerPolygons& out_;
    std::vector<uint32_t> start_;  // holes of path p: ids_[start_[p], start_[p + 1])
    std::vector<int32_t> ids_;
    std::unordered_map<size_t, std::unique_ptr<BoxSearch>> indexes_;
    std::unordered_map<size_t, std::vector<int32_t>> added_;
};

// The area of `ring` (either winding; its box `ring_box`) that the material
// of the kept outer at `outer` in `out` covers: the outer minus its holes,
// intersected with the ring by one exact Clipper2 call. Only the holes whose
// boxes meet the ring's take part: a ring winds zero outside its own box, so
// the others change no winding inside the ring and the covered REGION is the
// same; a crossing of sloped edges may round up to 1 dbu differently, which
// cannot move a "more than half" decision of a real hole (it lies wholly
// inside its material) nor of an inside-out sliver (it lies outside).
// O((ring + outer + meeting holes) log) for the call.
double material_covering(const Path64& ring, const Box& ring_box, const geometry::LayerPolygons& out,
                         size_t outer, OuterHoles& holes) {
    Paths64 material{out.paths[outer]};
    for (int32_t h : holes.meeting(outer, ring_box)) material.push_back(out.paths[static_cast<size_t>(h)]);
    Path64 positive(ring.rbegin(), ring.rend());
    if (Clipper2Lib::Area(positive) < 0) positive.assign(ring.begin(), ring.end());
    Clipper2Lib::Clipper64 clipper;
    clipper.AddSubject(Paths64{positive});
    clipper.AddClip(material);
    Paths64 covered;
    clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, covered);
    double area = 0;
    for (const auto& p : covered) area += Clipper2Lib::Area(p);
    return area;
}

// Whether any path of `out` from index `from` on is a kept outer. O(new paths).
bool appended_an_outer(const geometry::LayerPolygons& out, size_t from) {
    for (size_t k = from; k < out.paths.size(); ++k) {
        if (out.owner_idx[k] == static_cast<int32_t>(k)) return true;
    }
    return false;
}

}  // namespace

// THE RINGS OF NEGATIVE AREA IN AN OUTER'S ROLE flatten_tree set aside,
// placed: each becomes a hole of the smallest kept outer of `out` (a hull
// or an island) whose material covers more than half its area (in exact
// integer geometry a real hole lies wholly inside it), with its subtree
// nested in it as islands; a ring no material covers -- a loop the rounding
// of a crossing turned inside out, lying beside the material it touches --
// is dropped with its own holes, its islands kept as polygons where they
// stood, as flatten_tree drops one.
//
// MISFILED HOLES NEST. A lattice standing free in a placed stray (an island
// of the hole) can carry a misfiled hole of its own in the stray's subtree,
// and its owner, the lattice's hull, exists only once the stray is placed.
// So the placement runs in rounds: a placed stray's subtree (and a dropped
// one's islands) is read with a fresh stray list, whose strays form the
// next round, tried against every kept outer of `out` then; a stray no
// outer covers in a round that appended outers is tried again in the next,
// against the new outers only (an old outer's material only shrinks), and
// is dropped once a round appends none.
//
// Known limit: the strays dropped together in a round's last pass are not
// tried against one another's islands, which are kept only after that pass;
// so a misfiled hole whose owner is an island of a stray dropped in the same
// pass is dropped too. That needs an inside-out sliver holding islands, and
// no such case has been seen.
//
// Inputs: `found`, nodes of a PolyTree still alive; `out`, the tree's paths
// so far. Output: `out` grows. Work per round: one pass over `out` (the
// kept outers' boxes and areas, the holes grouped by outer); per stray, a
// grid query of the outers' boxes, then the outers whose box holds it,
// SMALLEST FIRST, until one covers it -- each one material_covering over the
// holes meeting the stray's box. A real hole's owner is the smallest outer
// whose material covers it, so the chip-sized hull holding it is never
// tried before the island that owns it. Rounds: one, plus one per level of
// misfiled holes nested in placed strays. Memory, only while a stray
// exists: per round 44 B per kept outer (box, area, index) plus the grid's
// stamps, and the hole grouping (4 B per path, 4 B per hole); per outer
// tried, 32 B per hole of it.
void place_stray_holes(const StrayHoles& found, geometry::LayerPolygons& out) {
    struct Pending {
        StrayHole stray;
        size_t new_from;  // only outers at or past this index of `out` are new to it
    };
    std::vector<Pending> pending;
    pending.reserve(found.size());
    for (const auto& stray : found) pending.push_back({stray, 0});
    std::vector<uint32_t> holding;
    while (!pending.empty()) {
        const size_t round_start = out.paths.size();
        std::vector<int32_t> outer_at;
        std::vector<double> outer_area;
        std::vector<GridBox> outer_box;
        for (size_t k = 0; k < round_start; ++k) {
            if (out.owner_idx[k] != static_cast<int32_t>(k)) continue;
            outer_at.push_back(static_cast<int32_t>(k));
            outer_area.push_back(Clipper2Lib::Area(out.paths[k]));
            outer_box.push_back(grid_box_of(box_of(out.paths[k])));
        }
        const BoxSearch outers(std::move(outer_box));
        OuterHoles holes(out, round_start);
        StrayHoles next;
        std::vector<Pending> unplaced;
        bool new_outers = false;
        for (const Pending& p : pending) {
            const StrayHole& stray = p.stray;
            const size_t new_from = p.new_from;
            const Clipper2Lib::PolyPath64* node = stray.node;
            const Path64& ring = node->Polygon();
            const double need = -Clipper2Lib::Area(ring);
            const Box ring_box = box_of(ring);
            holding.clear();
            outers.for_each_meeting(grid_box_of(ring_box), [&](uint32_t c) {
                const GridBox& b = outers.box(c);
                if (static_cast<size_t>(outer_at[c]) >= new_from && outer_area[c] > need &&
                    box_holds(Box{b.x0, b.y0, b.x1, b.y1}, ring_box)) {
                    holding.push_back(c);
                }
            });
            std::sort(holding.begin(), holding.end(), [&](uint32_t a, uint32_t b) {
                return outer_area[a] != outer_area[b] ? outer_area[a] < outer_area[b] : outer_at[a] < outer_at[b];
            });
            int32_t owner = -1;
            for (uint32_t c : holding) {
                const auto k = static_cast<size_t>(outer_at[c]);
                if (2 * material_covering(ring, ring_box, out, k, holes) > need) {
                    owner = outer_at[c];
                    break;
                }
            }
            if (owner < 0) {
                unplaced.push_back({stray, new_from});
                continue;
            }
            stray_holes_placed.fetch_add(1, std::memory_order_relaxed);
            const auto at = static_cast<int32_t>(out.paths.size());
            out.paths.push_back(ring);
            out.parent_idx.push_back(owner);
            out.owner_idx.push_back(owner);
            holes.add(static_cast<size_t>(owner), at);
            // The stray plays a hole where it was read as an outer, so its
            // subtree's roles are the opposite of how it was read: its
            // children are islands in it.
            const size_t before = out.paths.size();
            for (size_t c = 0; c < node->Count(); ++c) {
                flatten_tree(*node->Child(c), at, owner, out, !stray.inverted, &next);
            }
            new_outers = new_outers || appended_an_outer(out, before);
        }
        pending.clear();
        for (const Pending& p : unplaced) {
            const StrayHole& stray = p.stray;
            if (new_outers) {
                pending.push_back({stray, round_start});
                continue;
            }
            stray_holes_dropped.fetch_add(1, std::memory_order_relaxed);
            const Clipper2Lib::PolyPath64* node = stray.node;
            for (size_t c = 0; c < node->Count(); ++c) {
                const auto& child = *node->Child(c);
                for (size_t g = 0; g < child.Count(); ++g) {
                    flatten_tree(*child.Child(g), stray.parent, -1, out, stray.inverted, &next);  // islands
                }
            }
        }
        for (const auto& stray : next) pending.push_back({stray, 0});
    }
}

namespace {

// The index of the edge of `ring` (edge e runs from vertex e to e + 1) that
// passes closer than one dbu to `v` -- within the segment, not only its line
// -- or -1 when none does. Exact: the squared distance compared in 128-bit
// integers (cross^2 < length^2 means a distance below 1). O(edges).
int64_t edge_within_a_dbu(const Path64& ring, const Point64& v) {
    for (size_t e = 0, n = ring.size(); e < n; ++e) {
        const Point64& p = ring[e];
        const Point64& q = ring[(e + 1) % n];
        const __int128 dx = q.x - p.x, dy = q.y - p.y;
        const __int128 vx = v.x - p.x, vy = v.y - p.y;
        const __int128 length2 = dx * dx + dy * dy;
        const __int128 along = dx * vx + dy * vy;
        if (length2 == 0 || along < 0 || along > length2) continue;
        const __int128 cross = dx * vy - dy * vx;
        if (cross * cross < length2) return static_cast<int64_t>(e);
    }
    return -1;
}

}  // namespace

// A HOLE CORNER THE ROUNDING PUT OUTSIDE ITS OWN OUTER is put on the outer:
// the outer is bent through it, so the hole touches its outer at that
// corner instead of poking out of it. Measured on a random scene of sloped
// polygons against framed boxes, cut down to the pair that failed (the unit
// test's): A's sloped edge runs 0.4 dbu inside a corner of B's frame, so in exact
// geometry `A - B`'s border strip is cut there by a sliver thinner than a
// dbu; Clipper2 rounds both crossings onto the frame's corner and answers
// A's outline unchanged with the frame as its hole -- a hole whose corner
// lies outside its hull, which the keyhole export refuses ("a hole has no
// contour edge to its left"). With the corner on the outline the strip is
// pinched to that point, KLayout's answer (its area 4,181 dbu^2, ours 4,180
// before; the exact value 4,180.6).
//
// Only a corner strictly outside its outer and closer than one dbu to one of
// its edges is moved onto it: a rounded crossing lands within half a dbu of
// the true one, and anything farther is no rounding and is left as it is.
// Inputs: `piece`, paths with their topology (holes own nothing, their
// owner_idx names their outer). Output: the outers in `piece` gain those
// vertices. Work: per hole vertex one point-in-polygon test against its
// outer (banded past 64 vertices); per corner found, one pass over the
// outer's edges. Called only for answers with a sloped input edge -- a
// Manhattan answer has no rounded crossing.
// Returns the corners added.
size_t put_hole_corners_on_their_outers(geometry::LayerPolygons& piece) {
    const size_t n = piece.paths.size();
    std::vector<std::vector<int32_t>> holes_of(n);
    bool any_hole = false;
    for (size_t k = 0; k < n; ++k) {
        const int32_t owner = piece.owner_idx[k];
        if (owner < 0 || static_cast<size_t>(owner) == k || static_cast<size_t>(owner) >= n) continue;
        holes_of[static_cast<size_t>(owner)].push_back(static_cast<int32_t>(k));
        any_hole = true;
    }
    if (!any_hole) return 0;
    size_t added = 0;
    for (size_t o = 0; o < n; ++o) {
        if (holes_of[o].empty()) continue;
        Path64& outer = piece.paths[o];
        // (edge, vertex) pairs to insert, read before the outer changes
        std::vector<std::pair<int64_t, Point64>> corners;
        {
            const std::function<int(const Point64&)> locate = point_locator(outer);
            for (int32_t h : holes_of[o]) {
                for (const Point64& v : piece.paths[static_cast<size_t>(h)]) {
                    if (locate(v) != 0) continue;
                    const int64_t e = edge_within_a_dbu(outer, v);
                    if (e >= 0) corners.emplace_back(e, v);
                }
            }
        }
        if (corners.empty()) continue;
        // Inserted from the last edge back, and along one edge from its far
        // end back, so every recorded edge index stays valid.
        std::sort(corners.begin(), corners.end(), [&](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first > y.first;
            const Point64& p = outer[static_cast<size_t>(x.first)];
            const __int128 dx = outer[(static_cast<size_t>(x.first) + 1) % outer.size()].x - p.x;
            const __int128 dy = outer[(static_cast<size_t>(x.first) + 1) % outer.size()].y - p.y;
            return dx * (x.second.x - p.x) + dy * (x.second.y - p.y) >
                   dx * (y.second.x - p.x) + dy * (y.second.y - p.y);
        });
        corners.erase(std::unique(corners.begin(), corners.end(),
                                  [](const auto& x, const auto& y) {
                                      return x.first == y.first && x.second == y.second;
                                  }),
                      corners.end());
        for (const auto& [e, v] : corners) {
            outer.insert(outer.begin() + e + 1, v);
            ++added;
        }
    }
    return added;
}

namespace {

// The holes of a kept outer and everything nested in them, appended to
// `out`; the outer itself is already at `outer_at`. Its children play holes
// (plays_hole with `inverted`).
//
// AN ISLAND CLIPPER2 FILED AS A HOLE. Material inside a hole that touches
// the hole at its corners -- `plate - square ^ bar`, the bar's middle
// inside the square -- comes back as a SIBLING "hole" of the real hole,
// with the positive area of material. Read as a loop turned inside out
// it was dropped, and the xor lost 80,000 dbu^2 KLayout keeps. A positive "hole" lying inside a real sibling hole
// is that island: a polygon of its own, nested in the hole it sits in.
// Such a ring has all its vertices ON the hole's boundary (the corners it
// touches it at), so it is `lies_inside`'s all-on-boundary fallback that
// accepts it; a ring the rounding turned inside out with every vertex on a
// sibling hole's boundary would be kept the same way (not seen).
//
// THE ISLAND'S OWN HOLES SIT ONE LEVEL TOO DEEP. Clipper2 nests them under
// the mis-filed island, where the depth parity calls them outers: read so,
// a hole of negative area was dropped as an inside-out loop and the island
// kept whole -- `(plate - square) ^ (bar - dot)` answered 880,000 dbu^2
// where KLayout 0.30.9 answers 870,000. The island's subtree
// is read with its roles inverted, which keeps its holes, the islands in
// them, and any island mis-filed again inside them.
//
// Cost: the children once each, plus, only for the rare positive "hole",
// one box test per sibling hole (32 B per child for the boxes, made only
// for a node that has such a candidate) and a PointInPolygon walk where
// the box holds: O(candidates x holes) box tests per node.
void flatten_outer_children(const Clipper2Lib::PolyPath64& outer, int32_t outer_at,
                            bool inverted, geometry::LayerPolygons& out, StrayHoles* strays) {
    const size_t n = outer.Count();
    auto misfiled = [&](size_t c) {
        const auto& child = *outer.Child(c);
        return plays_hole(child, inverted) && Clipper2Lib::Area(child.Polygon()) > 0;
    };
    std::vector<int32_t> placed(n, -1);  // where a real hole landed as itself
    bool any_misfiled = false;
    for (size_t c = 0; c < n; ++c) {
        if (misfiled(c)) {
            any_misfiled = true;
            continue;
        }
        const auto& child = *outer.Child(c);
        placed[c] = static_cast<int32_t>(out.paths.size());
        flatten_tree(child, outer_at, outer_at, out, inverted, strays);
        if (static_cast<size_t>(placed[c]) == out.paths.size() ||
            out.paths[static_cast<size_t>(placed[c])] != child.Polygon()) {
            placed[c] = -1;  // the child was not kept as itself
        }
    }
    if (!any_misfiled) return;
    std::vector<Box> hole_box(n);
    for (size_t s = 0; s < n; ++s) {
        if (placed[s] >= 0) hole_box[s] = box_of(outer.Child(s)->Polygon());
    }
    for (size_t c = 0; c < n; ++c) {
        if (!misfiled(c)) continue;
        const auto& child = *outer.Child(c);
        const Box island_box = box_of(child.Polygon());
        int32_t around = -1;
        for (size_t s = 0; s < n && around < 0; ++s) {
            if (placed[s] >= 0 && box_holds(hole_box[s], island_box) &&
                lies_inside(child.Polygon(), outer.Child(s)->Polygon())) {
                around = placed[s];
            }
        }
        if (around < 0 || encloses_nothing(child.Polygon())) {
            // the inside-out loop: flatten_tree drops it, keeps its children
            flatten_tree(child, outer_at, outer_at, out, inverted, strays);
            continue;
        }
        const auto island = static_cast<int32_t>(out.paths.size());
        out.paths.push_back(child.Polygon());
        out.parent_idx.push_back(around);
        out.owner_idx.push_back(island);
        flatten_outer_children(child, island, !inverted, out, strays);
    }
}

}  // namespace

}  // namespace exact_detail

}  // namespace davinci::bridge
