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

#include "hier/hier_merge_detail.hpp"

namespace davinci::hier {

// The per-thread search of the interaction pass (one cell at a time).
class InteractionSearch {
public:
    InteractionSearch(HierMerge& m, ConstellationMemo& memo, WindowMemo& windows, PathTrie& paths)
        : m_(m), index_(*m.index_), li_(index_.layer(0)), memo_(memo), windows_(windows), paths_(paths) {}

    HierMergeStats tally;
    // What this thread found (merged into the search's records at the end).
    std::vector<PairRecord> pairs;
    std::vector<HitRecord> hits;
    std::vector<LatticeRecord> lattices;
    std::vector<DirectRecord> directs;

    // Search cell `cell`: own polygons against the members they touch,
    // placements against each other, each array against its own members.
    void run(i32 cell) {
        own_against_placements(cell);
        placements_against_placements(cell);
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell); ++p) {
            const Placement& pl = index_.placement(static_cast<i32>(p));
            if (pl.members() > 1) members_against_members(cell, static_cast<i32>(p), pl);
        }
    }

private:
    HierMerge& m_;
    const Index& index_;
    const LayerIndex& li_;
    ConstellationMemo& memo_;
    WindowMemo& windows_;
    PathTrie& paths_;
    std::vector<Edge> ea_, eb_;
    std::vector<i32> local_parent_;
    std::vector<PieceRef> covered_;

    const Box& sub_box(i32 cell) const { return li_.sub_bb[static_cast<std::size_t>(cell)]; }
    const Box& poly_box(i32 poly) const { return li_.bbox[static_cast<std::size_t>(poly)]; }
    void mark(i32 poly) { m_.mark_[static_cast<std::size_t>(poly)].store(1, std::memory_order_relaxed); }

    // Every polygon of `cell`'s subtree whose box touches `q` (cell's
    // frame), with its transform into the root of the descent (`to`) and
    // its placement path from that root (`path` the path to `cell`).
    void descend(i32 cell, const Box& q, const Trans& to, i32 path, int depth, std::vector<PieceRef>& out) {
        if (depth >= kMaxDepth) throw std::length_error("hier: a placement path deeper than the depth guard");
        const std::size_t c = static_cast<std::size_t>(cell);
        if (li_.own_bb[c].touches(q)) {
            if (li_.grid[c].built()) {
                li_.grid[c].query(q, [&](i32 row) { out.push_back(PieceRef{row, to, path}); });
            } else {
                for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) {
                    const i32 row = li_.cell_rows[static_cast<std::size_t>(k)];
                    if (poly_box(row).touches(q)) out.push_back(PieceRef{row, to, path});
                }
            }
        }
        index_.placements_touching(cell, q, [&](i32 p) {
            const Placement& pl = index_.placement(p);
            const Box& child = sub_box(pl.child);
            if (child.empty()) return;
            for_lattice_members(pl, child, q, [&](i64 mem) {
                const Trans t = pl.member(mem);
                const Box cq = inverse(t).apply(q);
                if (!child.touches(cq)) return;
                descend(pl.child, cq, compose(to, t), paths_.intern(path, p, mem), depth + 1, out);
            });
        });
    }

    // The polygons of `cell`'s subtree whose boxes touch `w` (the cell's
    // frame), each with its transform into the cell and its path from it:
    // answered once per (cell, window).
    WindowMemo::Answer under(i32 cell, const Box& w) {
        ++tally.window_queries;
        const WindowKey key{cell, w};
        if (WindowMemo::Answer got = windows_.find(key)) {
            ++tally.window_hits;
            return got;
        }
        auto found = std::make_shared<std::vector<PieceRef>>();
        descend(cell, w, Trans{}, -1, 0, *found);
        tally.largest_descent = std::max(tally.largest_descent, static_cast<i64>(found->size()));
        WindowMemo::Answer answer = std::move(found);
        windows_.keep(key, answer);
        return answer;
    }

    // The pieces of `cell`'s subtree placed by `t` whose boxes touch `w`
    // (the placed frame), their paths from `cell`.
    void pieces_under(i32 cell, const Trans& t, const Box& w, std::vector<Piece>& out) {
        out.clear();
        const WindowMemo::Answer refs = under(cell, inverse(t).apply(w));
        out.reserve(refs->size());
        for (const PieceRef& r : *refs) {
            const Trans placed = compose(t, r.t);
            out.push_back(Piece{r.poly, placed, placed.apply(poly_box(r.poly)), r.path});
        }
    }

    // A merged polygon's rings placed by `t`; a mirroring transform keeps
    // the vertex order (only point membership is asked of it).
    void place(const Piece& p, PlacedPolygon& out) const {
        out.x.clear();
        out.y.clear();
        out.ring_off.assign(1, 0);
        auto add_ring = [&](const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1) {
            for (i64 v = v0; v < v1; ++v) {
                i64 px, py;
                p.t.apply(xs[static_cast<std::size_t>(v)], ys[static_cast<std::size_t>(v)], px, py);
                out.x.push_back(px);
                out.y.push_back(py);
            }
            out.ring_off.push_back(out.x.size());
        };
        const std::size_t k = static_cast<std::size_t>(p.poly);
        add_ring(m_.hx_, m_.hy_, m_.hvoff_[k], m_.hvoff_[k + 1]);
        for (i64 h = m_.hole_off_[k]; h < m_.hole_off_[k + 1]; ++h) {
            const std::size_t hh = static_cast<std::size_t>(h);
            add_ring(m_.ox_, m_.oy_, m_.ovoff_[hh], m_.ovoff_[hh + 1]);
        }
        out.box = p.box;
    }

    // Every pair of pieces of the two sides whose boxes touch, tested
    // exactly; both polygons of a touching pair are marked and the pair is
    // recorded under `constellation`. A pair whose pieces are joined already
    // through pairs of this refinement is not tested: the clusters need the
    // pieces' connection, not every edge of it.
    void refine(const std::vector<Piece>& a, const std::vector<Piece>& b, i32 constellation) {
        std::vector<PlacedPolygon> placed_a(a.size()), placed_b(b.size());
        std::vector<std::uint8_t> ready_a(a.size(), 0), ready_b(b.size(), 0);
        local_parent_.resize(a.size() + b.size());
        for (std::size_t k = 0; k < local_parent_.size(); ++k) local_parent_[k] = static_cast<i32>(k);
        const i32 nb_base = static_cast<i32>(a.size());
        touching_pairs(
            a.size(), [&](std::size_t i) { return a[i].box; }, b.size(), [&](std::size_t j) { return b[j].box; },
            [&](std::size_t i, std::size_t j) {
                const i32 li = static_cast<i32>(i), lj = nb_base + static_cast<i32>(j);
                if (find_root(local_parent_, li) == find_root(local_parent_, lj)) return false;
                if (!ready_a[i]) {
                    place(a[i], placed_a[i]);
                    ready_a[i] = 1;
                }
                if (!ready_b[j]) {
                    place(b[j], placed_b[j]);
                    ready_b[j] = 1;
                }
                ++tally.polygon_pairs;
                if (polygons_interact(placed_a[i], placed_b[j], ea_, eb_)) {
                    ++tally.touching_pairs;
                    mark(a[i].poly);
                    mark(b[j].poly);
                    unite(local_parent_, li, lj);
                    pairs.push_back(PairRecord{constellation, Endpoint{a[i].path, a[i].poly},
                                               Endpoint{b[j].path, b[j].poly}});
                }
                return false;
            });
    }

    // Every polygon of `cell`'s subtree marked, once per cell (a subtree
    // lying wholly inside another instance's polygon).
    void mark_subtree(i32 cell) {
        if (m_.subtree_marked_[static_cast<std::size_t>(cell)].exchange(1)) return;
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) mark(li_.cell_rows[static_cast<std::size_t>(k)]);
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell); ++p) {
            const i32 child = index_.placement(static_cast<i32>(p)).child;
            if (!sub_box(child).empty()) mark_subtree(child);
        }
    }

    // Polygon `a` (placed, its edges in `edges`) against the subtree of
    // `cell` placed by `t` into a's frame, CLASSIFIED by a's boundary: a
    // subtree box no edge of a reaches lies wholly inside a (every polygon
    // of it interacts: marked) or wholly outside (pruned); only boxes a's
    // boundary crosses are descended. So the work is bounded by what lies
    // along a's edges, not by a's box -- a ring around a block never lists
    // the block. A polygon whose box no edge reaches is inside or apart:
    // one of its vertices decides. Every hit is handed to `found` as an
    // endpoint: its path from the descent's root (`path`: the path to
    // `cell`) and the polygon, or the whole content of a subtree inside a.
    template <class Found>
    void classified_descent(i32 a_poly, const PlacedPolygon& a, const EdgeIndex& edges, i32 cell,
                            const Trans& t, i32 path, int depth, PlacedPolygon& scratch, Found& found) {
        if (depth >= kMaxDepth) throw std::length_error("hier: a placement path deeper than the depth guard");
        const std::size_t c = static_cast<std::size_t>(cell);
        const Box q = inverse(t).apply(a.box);
        auto own = [&](i32 r) {
            const Box rb = t.apply(poly_box(r));
            if (!rb.touches(a.box)) return;
            ++tally.polygon_pairs;
            bool hit;
            if (!edges.reaches(rb)) {
                const std::size_t v = static_cast<std::size_t>(m_.hvoff_[static_cast<std::size_t>(r)]);
                i64 px, py;
                t.apply(m_.hx_[v], m_.hy_[v], px, py);
                hit = a.holds(px, py);
            } else {
                place(Piece{r, t, rb}, scratch);
                hit = polygons_interact(a, scratch, ea_, eb_);
            }
            if (hit) {
                ++tally.touching_pairs;
                mark(a_poly);
                mark(r);
                found(Endpoint{path, r});
            }
        };
        if (li_.grid[c].built()) {
            li_.grid[c].query(q, own);
        } else {
            for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) {
                const i32 r = li_.cell_rows[static_cast<std::size_t>(k)];
                if (poly_box(r).touches(q)) own(r);
            }
        }
        index_.placements_touching(cell, q, [&](i32 p) {
            const Placement& pl = index_.placement(p);
            const Box& child = sub_box(pl.child);
            if (child.empty()) return;
            for_lattice_members(pl, child, q, [&](i64 mem) {
                const Trans tm = compose(t, pl.member(mem));
                const Box s = tm.apply(child);
                if (!s.touches(a.box)) return;
                if (!edges.reaches(s)) {
                    // no boundary point of a in s: s is inside a or apart from it
                    if (a.holds(s.x0, s.y0)) {
                        ++tally.touching_pairs;
                        mark(a_poly);
                        mark_subtree(pl.child);
                        const i32 to_child = paths_.intern(path, p, mem);
                        if (m_.flat_count_[static_cast<std::size_t>(pl.child)] > kListedCover) {
                            found(Endpoint{to_child, -1 - pl.child});
                            return;
                        }
                        // a small subtree: its polygons one by one, so its cell keeps its clusters
                        covered_.clear();
                        descend(pl.child, child, tm, to_child, depth + 1, covered_);
                        for (const PieceRef& piece : covered_) found(Endpoint{piece.path, piece.poly});
                    }
                    return;
                }
                classified_descent(a_poly, a, edges, pl.child, tm, paths_.intern(path, p, mem), depth + 1, scratch,
                                   found);
            });
        });
    }

    // Every own polygon of `cell` against the subtrees of the members its
    // box touches, by a classified descent (the polygon's edges indexed once).
    void own_against_placements(i32 cell) {
        const std::size_t c = static_cast<std::size_t>(cell);
        PlacedPolygon placed, scratch;
        for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) {
            const i32 poly = li_.cell_rows[static_cast<std::size_t>(k)];
            const Box& pb = poly_box(poly);
            bool any = false;
            index_.placements_touching(cell, pb, [&](i32) { any = true; });
            if (!any) continue;
            place(Piece{poly, Trans{}, pb, -1}, placed);
            const EdgeIndex edges(placed);
            auto record = [&](const Endpoint& e) { directs.push_back(DirectRecord{cell, poly, e}); };
            index_.placements_touching(cell, pb, [&](i32 p) {
                const Placement& pl = index_.placement(p);
                const Box& child = sub_box(pl.child);
                for_lattice_members(pl, child, pb, [&](i64 mem) {
                    const Trans t = pl.member(mem);
                    if (!t.apply(child).touches(pb)) return;
                    ++tally.item_pairs;
                    classified_descent(poly, placed, edges, pl.child, t, paths_.intern(-1, p, mem), 1, scratch,
                                       record);
                });
            });
        }
    }

    // The pieces of one side probed one by one into the other side's
    // subtree (`cell` placed by `t`), each by a classified descent: what a
    // constellation of two large subtrees costs is the smaller side's
    // pieces, never the other side's listing. `side_first`: the probing
    // side holds the constellation's first child.
    void probe_pieces(const std::vector<Piece>& side, i32 cell, const Trans& t, i32 path, int depth,
                      i32 constellation, bool side_first) {
        PlacedPolygon placed, scratch;
        for (const Piece& s : side) {
            place(s, placed);
            const EdgeIndex edges(placed);
            const Endpoint mine{s.path, s.poly};
            auto record = [&](const Endpoint& e) {
                pairs.push_back(side_first ? PairRecord{constellation, mine, e} : PairRecord{constellation, e, mine});
            };
            classified_descent(s.poly, placed, edges, cell, t, path, depth, scratch, record);
        }
    }

    // The pieces of `cell`'s subtree placed by `t` (path `path` from its
    // side's root) whose boxes touch `w`, listed directly (no window memo:
    // the paths carry this node's prefix).
    void pieces_at(i32 cell, const Trans& t, i32 path, int depth, const Box& w, std::vector<Piece>& out) {
        std::vector<PieceRef> refs;
        descend(cell, inverse(t).apply(w), t, path, depth, refs);
        out.clear();
        out.reserve(refs.size());
        for (const PieceRef& r : refs) out.push_back(Piece{r.poly, r.t, r.t.apply(poly_box(r.poly)), r.path});
    }

    // One subtree node of a constellation's side: a cell placed by `t`
    // into the first child's frame, its path from its side's root.
    struct Node {
        i32 cell;
        Trans t;
        i32 path;
        int depth;
    };

    // Two subtrees of a constellation (`a` on the first child's side, `b`
    // on the second's), refined inside `w` (the first child's frame) with
    // the work bounded by where they meet: two small ones are listed and
    // paired; a small one against a large one probes it piece by piece
    // (classified descents); two large ones split the larger -- its own
    // polygons under w probe the other, each of its members that reaches w
    // and the other's box is refined against the other in the narrower
    // window. Nothing is listed past kListedSubtree polygons on a side.
    void dual_refine(const Node& a, const Node& b, const Box& w, i32 constellation) {
        if (w.empty()) return;
        if (std::max(a.depth, b.depth) >= kMaxDepth) {
            throw std::length_error("hier: a placement path deeper than the depth guard");
        }
        const i64 na = m_.flat_count_[static_cast<std::size_t>(a.cell)];
        const i64 nb = m_.flat_count_[static_cast<std::size_t>(b.cell)];
        std::vector<Piece> side_a, side_b;
        if (std::max(na, nb) <= kListedSubtree) {
            pieces_at(a.cell, a.t, a.path, a.depth, w, side_a);
            pieces_at(b.cell, b.t, b.path, b.depth, w, side_b);
            refine(side_a, side_b, constellation);
            return;
        }
        if (std::min(na, nb) <= kListedSubtree) {
            if (na <= nb) {
                pieces_at(a.cell, a.t, a.path, a.depth, w, side_a);
                probe_pieces(side_a, b.cell, b.t, b.path, b.depth, constellation, true);
            } else {
                pieces_at(b.cell, b.t, b.path, b.depth, w, side_b);
                probe_pieces(side_b, a.cell, a.t, a.path, a.depth, constellation, false);
            }
            return;
        }
        const bool split_a = na >= nb;
        const Node& big = split_a ? a : b;
        const Node& other = split_a ? b : a;
        const Box other_box = other.t.apply(sub_box(other.cell));
        // the big side's own polygons under w, probing the other side
        const std::size_t c = static_cast<std::size_t>(big.cell);
        const Box q = inverse(big.t).apply(w);
        std::vector<Piece> own;
        if (li_.own_bb[c].touches(q)) {
            auto take = [&](i32 row) {
                const Box pb = big.t.apply(poly_box(row));
                if (pb.touches(w)) own.push_back(Piece{row, big.t, pb, big.path});
            };
            if (li_.grid[c].built()) {
                li_.grid[c].query(q, take);
            } else {
                for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) take(li_.cell_rows[static_cast<std::size_t>(k)]);
            }
        }
        if (!own.empty()) probe_pieces(own, other.cell, other.t, other.path, other.depth, constellation, split_a);
        // its members, each against the other side in the narrower window
        index_.placements_touching(big.cell, q, [&](i32 p) {
            const Placement& pl = index_.placement(p);
            const Box& child = sub_box(pl.child);
            if (child.empty()) return;
            for_lattice_members(pl, child, q, [&](i64 mem) {
                const Trans tm = compose(big.t, pl.member(mem));
                const Box narrower = w.clipped(tm.apply(child)).clipped(other_box);
                if (narrower.empty()) return;
                const Node part{pl.child, tm, paths_.intern(big.path, p, mem), big.depth + 1};
                if (split_a) {
                    dual_refine(part, other, narrower, constellation);
                } else {
                    dual_refine(other, part, narrower, constellation);
                }
            });
        });
    }

    // One member against another, by their constellation: the second
    // child's transform seen from the first, normalised with its mirror
    // image. Returns the constellation's id, or -1 when the two subtrees do
    // not reach each other; `swapped`: the key's first child is the SECOND
    // member's. The first to ask refines it and records its pairs.
    i32 constellation_of(const Placement& pa, const Trans& ta, const Placement& pb, const Trans& tb,
                         bool& swapped) {
        swapped = false;
        const Box a = ta.apply(sub_box(pa.child));
        const Box b = tb.apply(sub_box(pb.child));
        if (!a.touches(b)) return -1;
        ++tally.item_pairs;
        i32 ca = pa.child, cb = pb.child;
        Trans rel = compose(inverse(ta), tb);
        const Trans back = inverse(rel);
        ConstellationKey key{ca, cb, rel.code, rel.dx, rel.dy};
        const ConstellationKey mirror{cb, ca, back.code, back.dx, back.dy};
        if (mirror < key) {
            key = mirror;
            std::swap(ca, cb);
            rel = back;
            swapped = true;
        }
        bool first = false;
        const i32 id = memo_.claim(key, first);
        if (!first) {
            ++tally.memo_hits;
            return id;
        }
        ++tally.constellations;
        // searched in the first child's frame
        const Box w = sub_box(ca).clipped(rel.apply(sub_box(cb)));
        if (w.empty()) return id;
        std::vector<Piece> side_a, side_b;
        const i64 na = m_.flat_count_[static_cast<std::size_t>(ca)];
        const i64 nb = m_.flat_count_[static_cast<std::size_t>(cb)];
        if (std::max(na, nb) <= kListedSubtree) {
            pieces_under(ca, Trans{}, w, side_a);
            pieces_under(cb, rel, w, side_b);
            refine(side_a, side_b, id);
        } else if (std::min(na, nb) > kListedSubtree) {
            ++tally.dual_descents;
            dual_refine(Node{ca, Trans{}, -1, 0}, Node{cb, rel, -1, 0}, w, id);
        } else if (na <= nb) {
            pieces_under(ca, Trans{}, w, side_a);
            probe_pieces(side_a, cb, rel, -1, 0, id, true);
        } else {
            pieces_under(cb, rel, w, side_b);
            probe_pieces(side_b, ca, Trans{}, -1, 0, id, false);
        }
        return id;
    }

    // A member pair of `cell` (placement ids and members), recorded as a
    // hit of its constellation.
    void member_against_member(i32 cell, i32 pa_id, i64 ma, i32 pb_id, i64 mb) {
        const Placement& pa = index_.placement(pa_id);
        const Placement& pb = index_.placement(pb_id);
        bool swapped = false;
        const i32 id = constellation_of(pa, pa.member(ma), pb, pb.member(mb), swapped);
        if (id < 0) return;
        hits.push_back(swapped ? HitRecord{id, cell, pb_id, pa_id, mb, ma} : HitRecord{id, cell, pa_id, pb_id, ma, mb});
    }

    // Every pair of distinct placements of `cell` whose boxes touch, each
    // pair once, member by member where the boxes reach. Identical records
    // (ties) are searched too: every polygon lies on its own copy there, and
    // the flat merge folds the two copies into one, so both must leave the
    // cell -- one constellation (the identity) per child, by the memo.
    void placements_against_placements(i32 cell) {
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell); ++p) {
            const i32 pid = static_cast<i32>(p);
            const Placement& pa = index_.placement(pid);
            const Box& achild = sub_box(pa.child);
            if (achild.empty()) continue;
            index_.placements_touching(cell, index_.placement_box(pid), [&](i32 q) {
                if (q <= pid) return;
                const Placement& pb = index_.placement(q);
                const Box& bchild = sub_box(pb.child);
                if (bchild.empty()) return;
                if (same_record(pa, pb)) ++tally.ties;
                for_lattice_members(pa, achild, index_.placement_box(q), [&](i64 ma) {
                    const Trans ta = pa.member(ma);
                    for_lattice_members(pb, bchild, ta.apply(achild),
                                        [&](i64 mb) { member_against_member(cell, pid, ma, q, mb); });
                });
            });
        }
    }

    // The members of one array against each other. Member (c, r) and
    // (c + a, r + b) are one constellation, whatever (c, r), so each offset
    // whose shifted boxes touch is searched once, on the first member pair
    // it has, and recorded once for all its member pairs. An offset of no
    // shift places a member on itself: a copy, which touches it everywhere
    // -- the copy is searched like any other.
    void members_against_members(i32 cell, i32 place, const Placement& pl) {
        const Box child = sub_box(pl.child);
        if (child.empty()) return;
        Trans turn;
        turn.code = pl.code;
        const Box b0 = turn.apply(child);
        const i64 w = b0.x1 - b0.x0, h = b0.y1 - b0.y0;
        i64 a_max, b_max;
        if (pl.cy == 0 && pl.rx == 0) {
            a_max = offset_reach(pl.cx, w, pl.cols);
            b_max = offset_reach(pl.ry, h, pl.rows);
        } else if (pl.cx == 0 && pl.ry == 0) {
            a_max = offset_reach(pl.cy, h, pl.cols);
            b_max = offset_reach(pl.rx, w, pl.rows);
        } else {
            a_max = pl.cols - 1;
            b_max = pl.rows - 1;
        }
        if (static_cast<__int128>(a_max + 1) * (2 * static_cast<__int128>(b_max) + 1) > kMaxLatticeOffsets) {
            // too many offsets to try: member by member, the memo folding repeats
            for (i64 ma = 0; ma < pl.members(); ++ma) {
                const Trans ta = pl.member(ma);
                for_lattice_members(pl, child, ta.apply(child), [&](i64 mb) {
                    if (mb > ma) member_against_member(cell, place, ma, place, mb);
                });
            }
            return;
        }
        for (i64 a = 0; a <= a_max; ++a) {
            for (i64 b = -b_max; b <= b_max; ++b) {
                if (a == 0 && b <= 0) continue;
                const __int128 sx = static_cast<__int128>(a) * pl.cx + static_cast<__int128>(b) * pl.rx;
                const __int128 sy = static_cast<__int128>(a) * pl.cy + static_cast<__int128>(b) * pl.ry;
                if ((sx < 0 ? -sx : sx) > w || (sy < 0 ? -sy : sy) > h) continue;
                ++tally.lattice_offsets;
                const i64 r1 = b < 0 ? -b : 0;
                bool swapped = false;
                const i32 id = constellation_of(pl, pl.member(r1), pl, pl.member(a * pl.rows + (r1 + b)), swapped);
                if (id >= 0) lattices.push_back(LatticeRecord{id, cell, place, swapped, a, b});
            }
        }
    }
};

// Every cell the top reaches whose subtree holds the layer, searched once,
// in parallel over cells; the marks are written by every thread, the
// records gathered into `found` at the end.
void HierMerge::search(Found& found) {
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    mark_.reset(new std::atomic<std::uint8_t>[np]);
    for (std::size_t p = 0; p < np; ++p) mark_[p].store(0, std::memory_order_relaxed);
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(index.cell_count()), 0);
    std::vector<i32> stack;
    for (i64 t : index.tops()) {
        if (!seen[static_cast<std::size_t>(t)]) {
            seen[static_cast<std::size_t>(t)] = 1;
            stack.push_back(static_cast<i32>(t));
        }
    }
    reached_.clear();
    while (!stack.empty()) {
        const i32 c = stack.back();
        stack.pop_back();
        if (li.sub_bb[static_cast<std::size_t>(c)].empty()) continue;
        reached_.push_back(c);
        for (i64 p = index.placements_begin(c); p < index.placements_end(c); ++p) {
            const i32 ch = index.placement(static_cast<i32>(p)).child;
            if (!seen[static_cast<std::size_t>(ch)]) {
                seen[static_cast<std::size_t>(ch)] = 1;
                stack.push_back(ch);
            }
        }
    }
    std::sort(reached_.begin(), reached_.end());
    stats_.reached_cells = static_cast<i64>(reached_.size());
    // per cell, how many placed polygons its subtree holds (children first;
    // saturating -- it only chooses how a constellation is refined)
    const std::size_t nc = static_cast<std::size_t>(index.cell_count());
    constexpr i64 kSaturated = std::numeric_limits<i64>::max() / 4;
    flat_count_.assign(nc, 0);
    for (i32 c : index.bottom_up_order()) {
        const std::size_t cc = static_cast<std::size_t>(c);
        i64 n = li.cell_off[cc + 1] - li.cell_off[cc];
        for (i64 p = index.placements_begin(c); p < index.placements_end(c); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const i64 per = flat_count_[static_cast<std::size_t>(pl.child)];
            const i64 add = per > 0 && pl.members() > kSaturated / per ? kSaturated : per * pl.members();
            n = std::min(kSaturated, n + add);
        }
        flat_count_[cc] = n;
    }
    subtree_marked_.reset(new std::atomic<std::uint8_t>[nc]);
    for (std::size_t c = 0; c < nc; ++c) subtree_marked_[c].store(0, std::memory_order_relaxed);
    const std::size_t half = static_cast<std::size_t>(memo_bytes_) / 2;
    ConstellationMemo memo(half);
    WindowMemo windows(half);
    std::exception_ptr failure;
    std::mutex lock;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(reached_.size());
#pragma omp parallel num_threads(threads_)
    {
        InteractionSearch searcher(*this, memo, windows, found.paths);
#pragma omp for schedule(dynamic, 1)
        for (std::ptrdiff_t k = 0; k < n; ++k) {
            try {
                searcher.run(reached_[static_cast<std::size_t>(k)]);
            } catch (...) {
                std::lock_guard<std::mutex> hold(lock);
                if (!failure) failure = std::current_exception();
            }
        }
        std::lock_guard<std::mutex> hold(lock);
        const HierMergeStats& t = searcher.tally;
        stats_.item_pairs += t.item_pairs;
        stats_.constellations += t.constellations;
        stats_.memo_hits += t.memo_hits;
        stats_.lattice_offsets += t.lattice_offsets;
        stats_.dual_descents += t.dual_descents;
        stats_.ties += t.ties;
        stats_.window_queries += t.window_queries;
        stats_.window_hits += t.window_hits;
        stats_.largest_descent = std::max(stats_.largest_descent, t.largest_descent);
        stats_.polygon_pairs += t.polygon_pairs;
        stats_.touching_pairs += t.touching_pairs;
        found.pairs.insert(found.pairs.end(), searcher.pairs.begin(), searcher.pairs.end());
        found.hits.insert(found.hits.end(), searcher.hits.begin(), searcher.hits.end());
        found.lattices.insert(found.lattices.end(), searcher.lattices.begin(), searcher.lattices.end());
        found.directs.insert(found.directs.end(), searcher.directs.begin(), searcher.directs.end());
    }
    if (failure) std::rethrow_exception(failure);
    i64 marked = 0;
    for (std::size_t p = 0; p < np; ++p) marked += mark_[p].load(std::memory_order_relaxed);
    stats_.marked_polygons = marked;
    stats_.memo_constellations = static_cast<i64>(memo.size());
    stats_.memo_windows = static_cast<i64>(windows.entries());
    stats_.memo_window_refs = static_cast<i64>(windows.refs());
    stats_.memo_bytes_held = static_cast<i64>(memo.bytes() + windows.bytes());
    found.constellations = memo.ids();
    stats_.path_nodes = static_cast<i64>(found.paths.size());
    found.paths.forget_ids();
    stats_.pair_records = static_cast<i64>(found.pairs.size());
    stats_.hit_records = static_cast<i64>(found.hits.size());
    stats_.lattice_records = static_cast<i64>(found.lattices.size());
}

}  // namespace davinci::hier
