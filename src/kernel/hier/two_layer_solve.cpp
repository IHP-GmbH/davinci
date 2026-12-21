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

#include "hier/two_layer_detail.hpp"

namespace davinci::hier {

namespace two_layer_detail {

void solve(const CellData& cd, std::size_t k, bool want_enclosed, bool want_not, checks::CompareOp op,
           const checks::CheckOptions& o, Results& enc, Results& nots, ProblemCost* cost /* = nullptr */) {
    const Ctx& cx = cd.ctx[k];
    double t_phase = cost != nullptr ? now() : 0.0;
    std::vector<i32> comps;
    if (k == 0) {
        comps.resize(cd.members.size());
        std::iota(comps.begin(), comps.end(), 0);
    } else {
        comps = cx.comps;
    }
    if (comps.empty()) return;
    // foreign subject shapes, foreign intruder pieces
    std::vector<const Item*> fsubj;
    Paths64 pieces;
    auto solid = [](const Box& b) { return b.x0 < b.x1 && b.y0 < b.y1; };
    for (const Item& it : cx.items) {
        if (it.layer == kS) {
            fsubj.push_back(&it);
        } else if (!it.path.empty()) {
            pieces.push_back(it.path);
        } else if (solid(it.box)) {
            pieces.push_back(box_path(it.box));
        }
    }
    // local intruders of every member. A rectangle is kept per member, clipped
    // to that member's clip box, so members whose clip boxes both hold it
    // carry the same piece; each distinct rectangle is merged once (a union
    // is the same without its repeats). On caravel_18100004 (GF180) CO.3's
    // problems held 453,760 rectangle pieces each and merged them in ~600 s.
    std::vector<Box> rects;
    std::size_t rect_count = 0;
    for (i32 c : comps) {
        for (i32 i : cd.members[static_cast<std::size_t>(c)]) {
            for (const Box& b : cd.lrect[static_cast<std::size_t>(i)]) {
                if (solid(b)) rects.push_back(b);
            }
            for (const Path64& p : cd.lpoly[static_cast<std::size_t>(i)]) pieces.push_back(p);
        }
    }
    rect_count = rects.size();
    auto box_order = [](const Box& a, const Box& b) {
        return std::tie(a.x0, a.y0, a.x1, a.y1) < std::tie(b.x0, b.y0, b.x1, b.y1);
    };
    auto same_box = [](const Box& a, const Box& b) {
        return a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1;
    };
    std::sort(rects.begin(), rects.end(), box_order);
    rects.erase(std::unique(rects.begin(), rects.end(), same_box), rects.end());
    pieces.reserve(pieces.size() + rects.size());
    for (const Box& b : rects) pieces.push_back(box_path(b));
    std::vector<Box>().swap(rects);
    const std::size_t piece_count = pieces.size();
    std::vector<Poly> metal = merge_paths(std::move(pieces));
    if (cost != nullptr) {
        cost->comps = comps.size();
        cost->foreign_subjects = fsubj.size();
        cost->pieces = piece_count;
        cost->rect_pieces = rect_count;
        cost->metal = metal.size();
        cost->merge = now() - t_phase;
        t_phase = now();
    }

    if (want_enclosed && !metal.empty()) {
        std::vector<i64> se, ie;
        std::vector<i32> sid, iid;
        for (std::size_t q = 0; q < comps.size(); ++q) {
            const auto& mem = cd.members[static_cast<std::size_t>(comps[q])];
            const auto& local = cd.csubj[static_cast<std::size_t>(comps[q])];
            std::vector<const Item*> touching;
            for (const Item* it : fsubj) {
                for (i32 i : mem) {
                    if (it->box.touches(cd.obox[static_cast<std::size_t>(i)])) {
                        touching.push_back(it);
                        break;
                    }
                }
            }
            if (mem.size() == 1 && local.empty() && touching.empty() &&
                !revisits(cd.opath[static_cast<std::size_t>(mem[0])])) {
                append_edges(Paths64{cd.opath[static_cast<std::size_t>(mem[0])]}, static_cast<i32>(q), se, sid);
                continue;
            }
            Paths64 sp;
            for (i32 i : mem) sp.push_back(cd.opath[static_cast<std::size_t>(i)]);
            for (const Path64& p : local) sp.push_back(p);
            for (const Item* it : touching) sp.push_back(it->path);
            for (Poly& p : merge_paths(std::move(sp))) append_edges(p.paths, static_cast<i32>(q), se, sid);
        }
        for (std::size_t p = 0; p < metal.size(); ++p) append_edges(metal[p].paths, static_cast<i32>(p), ie, iid);
        checks::EdgeSpan subj;
        subj.edges = se.data();
        subj.poly_ids = sid.data();
        subj.n = static_cast<i64>(sid.size());
        subj.coords64 = true;
        checks::EdgeSpan intr;
        intr.edges = ie.data();
        intr.poly_ids = iid.data();
        intr.n = static_cast<i64>(iid.size());
        intr.coords64 = true;
        checks::PositiveResult r;
        checks::positive_check_pairs(op, subj, intr, o, r);
        for (i64 row = 0; row < r.rows; ++row) {
            const i32 q = r.subject_source_ids[static_cast<std::size_t>(row)];
            const i64* f = r.first.data() + 4 * row;
            const i64* s = r.second.data() + 4 * row;
            // kept only on the cell's own shapes: a merged neighbour's part
            // belongs to the neighbour's own problem
            const i64 mx2 = f[0] + f[2], my2 = f[1] + f[3];
            bool own = false;
            for (i32 i : cd.members[static_cast<std::size_t>(comps[static_cast<std::size_t>(q)])]) {
                const Box& b = cd.obox[static_cast<std::size_t>(i)];
                if (mx2 >= 2 * b.x0 && mx2 <= 2 * b.x1 && my2 >= 2 * b.y0 && my2 <= 2 * b.y1) {
                    own = true;
                    break;
                }
            }
            if (!own) continue;
            const i32 c = comps[static_cast<std::size_t>(q)];
            if (enc.empty() || enc.back().first != c) enc.emplace_back(c, Result{});
            enc.back().second.pairs.insert(enc.back().second.pairs.end(), {f[0], f[1], f[2], f[3], s[0], s[1], s[2], s[3]});
        }
        std::sort(enc.begin(), enc.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // a component can appear twice when its pairs were not contiguous
        Results merged;
        for (auto& e : enc) {
            if (!merged.empty() && merged.back().first == e.first) {
                auto& d = merged.back().second.pairs;
                d.insert(d.end(), e.second.pairs.begin(), e.second.pairs.end());
            } else {
                merged.push_back(std::move(e));
            }
        }
        enc.swap(merged);
    }
    if (cost != nullptr) {
        cost->enclosed = now() - t_phase;
        t_phase = now();
    }
    // the not's time is read when this function returns, from every exit
    struct NotTimer {
        ProblemCost* cost;
        double start;
        ~NotTimer() {
            if (cost != nullptr) cost->not_part = now() - start;
        }
    } not_timer{cost, t_phase};

    if (want_not) {
        std::vector<Box> mb(metal.size());
        for (std::size_t p = 0; p < metal.size(); ++p) mb[p] = metal[p].box;
        BoxGrid mgrid;
        mgrid.build(mb.data(), nullptr, static_cast<i64>(mb.size()));
        // PER MERGED COMPONENT, as merged semantics read the subject before
        // the not: a component's members that one metal rectangle covers leave
        // nothing (A - M is empty, so (A | B) - M = B - M); the rest is one
        // difference of their union -- overlapping members come back as one
        // polygon, not as overlapping pieces
        for (i32 c : comps) {
            std::vector<i32> rest;
            std::vector<std::size_t> cand;
            for (i32 i : cd.members[static_cast<std::size_t>(c)]) {
                const Box& b = cd.obox[static_cast<std::size_t>(i)];
                const bool rect = is_rect(Paths64{cd.opath[static_cast<std::size_t>(i)]});
                const std::size_t had = cand.size();
                bool covered = false;
                mgrid.query(b, [&](i32 p) {
                    const Box& m = mb[static_cast<std::size_t>(p)];
                    // interior overlap only: a metal touching the contact's edge removes nothing
                    if (m.x0 >= b.x1 || m.x1 <= b.x0 || m.y0 >= b.y1 || m.y1 <= b.y0) return;
                    if (rect && is_rect(metal[static_cast<std::size_t>(p)].paths) && m.contains(b)) covered = true;
                    cand.push_back(static_cast<std::size_t>(p));
                });
                if (covered) {
                    cand.resize(had);
                    continue;
                }
                rest.push_back(i);
            }
            if (rest.empty()) continue;
            std::sort(cand.begin(), cand.end());
            cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
            std::vector<Poly> left;
            const Path64& first = cd.opath[static_cast<std::size_t>(rest[0])];
            if (rest.size() == 1 && cand.empty() && !revisits(first)) {
                Poly p;
                p.paths.push_back(first);
                p.box = cd.obox[static_cast<std::size_t>(rest[0])];
                left.push_back(std::move(p));
            } else {
                // THE BRIDGE'S EXACT MERGE AND DIFFERENCE, not a walk of
                // Clipper2's tree of our own: a hole the union files beside
                // its hull (squares kissing at their corners) was read as an
                // outer, and a drawn keyhole ring minus a notch came back with
                // that hole filled (a 3 x 3 lattice, 10,000 dbu^2 over). The
                // members are merged first (overlapping members are one
                // polygon), then the metal polygons near them, with their
                // holes owned by their outers, are taken away.
                geometry::LayerPolygons subject;
                subject.paths.reserve(rest.size());
                for (i32 i : rest) subject.paths.push_back(cd.opath[static_cast<std::size_t>(i)]);
                geometry::LayerPolygons merged = bridge::exact_boolean(subject, nullptr, bridge::ExactOp::Merge, 0);
                if (!cand.empty()) {
                    geometry::LayerPolygons clip;
                    for (std::size_t p : cand) {
                        const auto hull = static_cast<int32_t>(clip.paths.size());
                        for (std::size_t k = 0; k < metal[p].paths.size(); ++k) {
                            clip.paths.push_back(metal[p].paths[k]);
                            clip.parent_idx.push_back(k == 0 ? -1 : hull);
                            clip.owner_idx.push_back(hull);
                        }
                    }
                    clip.topology_valid = true;
                    merged = bridge::exact_boolean(merged, &clip, bridge::ExactOp::Not, 0);
                }
                append_merged_polys(merged, left);
            }
            if (left.empty()) continue;
            Result res;
            append_rings(std::move(left), res.x, res.y, res.sizes);
            nots.emplace_back(c, std::move(res));
        }
    }
}

namespace {

// A set of canonical paths, by hash: `insert` says whether the path is new.
// Two copies of one polygon on one spot are one merged polygon, so a space
// problem holds each polygon once. Holds pointers: the paths outlive it.
class PathSet {
public:
    bool insert(const Path64& p) {
        std::uint64_t h = 0x5EEDULL;
        for (const auto& q : p) h = mix(mix(h, q.x), q.y);
        auto& bucket = seen_[h];
        for (const Path64* c : bucket) {
            if (*c == p) return false;
        }
        bucket.push_back(&p);
        return true;
    }

private:
    std::unordered_map<std::uint64_t, std::vector<const Path64*>> seen_;
};

// The directed edges a space problem holds, asked whether a near partner's
// edge repeats one: the same polygon drawn twice on one spot (by two cells)
// is ONE merged polygon, and a second copy of its edges would stand on the
// first's pairs. A horizontal or vertical edge repeats a held edge on its
// line, in its direction, that spans it (a cut edge is a part of the whole
// one); a sloped edge repeats an equal one. Two different merged polygons
// never share such an edge (their interiors would overlap).
//
// ONE DIRECTION ONLY (precondition): a held whole edge spans a later piece
// of it, but held pieces never cover a later whole edge. So an edge must
// be asked after any whole edge it may be a piece of -- or be identical to
// a held one. solve_space keeps that order: it holds the subtree's near
// shapes (whole) first, then each context partner's edges, all cut to the
// same clip box, so two copies of one partner edge are identical.
//
// A chained hash table: the keys in one vector, a next-link per key and a
// bucket head per 1-2 keys (power-of-two buckets, at most half full).
// O(1) expected per question; about 56 B per edge held (a 40 B key, a 4 B
// link, 8-16 B of bucket heads), up to twice that while a vector grows.
class HeldEdges {
public:
    // Whether edge `e` (x1 y1 x2 y2) repeats a held one.
    bool repeats(const i64* e) const {
        if (heads_.empty()) return false;
        const Key k = key(e);
        for (i32 at = heads_[bucket(hash_of(k))]; at >= 0; at = next_[static_cast<std::size_t>(at)]) {
            const Key& h = keys_[static_cast<std::size_t>(at)];
            if (h.kind != k.kind || h.a != k.a || h.b != k.b) continue;
            if (k.kind == 2 ? (h.lo == k.lo && h.hi == k.hi) : (h.lo <= k.lo && k.hi <= h.hi)) return true;
        }
        return false;
    }

    // Hold edge `e`.
    void add(const i64* e) {
        if (2 * (keys_.size() + 1) > heads_.size()) grow();
        keys_.push_back(key(e));
        link(keys_.size() - 1);
    }

private:
    // kind 0 horizontal (a = y, b = direction, lo..hi the x span), 1 vertical
    // (a = x), 2 sloped (a, b, lo, hi = x1, y1, x2, y2)
    struct Key {
        i64 a, b, lo, hi;
        std::int8_t kind;
    };
    static Key key(const i64* e) {
        if (e[1] == e[3]) return Key{e[1], e[2] > e[0] ? 1 : -1, std::min(e[0], e[2]), std::max(e[0], e[2]), 0};
        if (e[0] == e[2]) return Key{e[0], e[3] > e[1] ? 1 : -1, std::min(e[1], e[3]), std::max(e[1], e[3]), 1};
        return Key{e[0], e[1], e[2], e[3], 2};
    }
    // an axis-parallel edge hashes by its line and direction (a piece must
    // find the whole edge), a sloped one by all four coordinates
    static std::uint64_t hash_of(const Key& k) {
        const std::uint64_t h = mix(mix(mix(0x48ULL, static_cast<std::uint64_t>(k.kind)), k.a), k.b);
        return k.kind == 2 ? mix(mix(h, k.lo), k.hi) : h;
    }
    std::size_t bucket(std::uint64_t h) const { return static_cast<std::size_t>(h) & (heads_.size() - 1); }
    void link(std::size_t at) {
        const std::size_t b = bucket(hash_of(keys_[at]));
        next_.resize(keys_.size());
        next_[at] = heads_[b];
        heads_[b] = static_cast<i32>(at);
    }
    // doubles the buckets (at least 16) and links every key again
    void grow() {
        heads_.assign(std::max<std::size_t>(16, 2 * heads_.size()), -1);
        for (std::size_t at = 0; at < keys_.size(); ++at) link(at);
    }
    std::vector<Key> keys_;
    std::vector<i32> next_;   // per key: the next key of its bucket, -1 none
    std::vector<i32> heads_;  // per bucket: its first key, -1 none
};

// The edges of one whole polygon given as a ring, as polygon `id` (and the
// next ids for any further pieces): a keyhole or self-touching ring is
// first turned into its outer and holes, whose cut-line edges are not
// edges. Returns the next free id.
i32 append_polygon(const Path64& ring, i32 id, std::vector<i64>& edges, std::vector<i32>& ids) {
    if (!revisits(ring)) {
        append_edges(Paths64{ring}, id, edges, ids);
        return id + 1;
    }
    for (Poly& p : merge_paths(Paths64{ring})) append_edges(p.paths, id++, edges, ids);
    return id;
}

}  // namespace

// THE SPACE FORM's problem for one cell and context (0 = the core). The
// subjects are the own shapes it computes (every one for the core; those
// the context reaches otherwise), as polygons 0 .. s-1; after them every
// polygon within reach of a subject: the cell's other own shapes, its
// subtree's near ones (whole), and the context's foreign near ones (their
// edges in reach, see Keyer::take_near). Every edge any subject's pool
// holds is there with its line and every point within the reach, so a
// subject's pairs and their shields are the flat run's. The kernel runs its self pool over all of
// them and only rows whose subject polygon is a subject are kept -- each
// pair once per problem; a pair between two own shapes of two occurrences
// comes from both, and the emission keeps it once.
// O(problem edges x local density), one thread.
void solve_space(const CellData& cd, std::size_t k, checks::CompareOp op, const checks::CheckOptions& o,
                 Results& out) {
    const Ctx& cx = cd.ctx[k];
    std::vector<i32> subjects;
    if (k == 0) {
        subjects.resize(cd.own.size());
        std::iota(subjects.begin(), subjects.end(), 0);
    } else {
        for (i32 c : cx.comps) {
            for (i32 i : cd.members[static_cast<std::size_t>(c)]) subjects.push_back(i);
        }
        std::sort(subjects.begin(), subjects.end());
    }
    if (subjects.empty()) return;
    std::vector<i64> edges;
    std::vector<i32> ids;
    std::vector<i32> owner;  // per subject polygon id: the own shape
    PathSet held;
    i32 next = 0;
    for (i32 i : subjects) {
        if (!held.insert(cd.opath[static_cast<std::size_t>(i)])) continue;  // a twin in the cell
        const i32 end = append_polygon(cd.opath[static_cast<std::size_t>(i)], next, edges, ids);
        for (; next < end; ++next) owner.push_back(i);
    }
    const i32 nsubj = next;
    // the partners: own shapes in reach, the subtree's near ones, the context's
    std::vector<std::pair<std::size_t, std::size_t>> near_spans;  // the subtree's near shapes' edges
    for (i32 i : subjects) {
        cd.ogrid.query(cd.wbox[static_cast<std::size_t>(i)], [&](i32 j) {
            if (held.insert(cd.opath[static_cast<std::size_t>(j)])) {
                next = append_polygon(cd.opath[static_cast<std::size_t>(j)], next, edges, ids);
            }
        });
        for (i32 s : cd.lnear[static_cast<std::size_t>(i)]) {
            if (held.insert(cd.near[static_cast<std::size_t>(s)])) {
                const std::size_t from = edges.size();
                next = append_polygon(cd.near[static_cast<std::size_t>(s)], next, edges, ids);
                near_spans.emplace_back(from, edges.size());
            }
        }
    }
    // the context's near partners: their edges in reach (Keyer::take_near),
    // one polygon id per partner, an edge a held polygon has already dropped.
    // A partner's box touches no own box (Keyer::take), so it can repeat
    // neither a subject nor another own shape: only the subtree's near
    // shapes and the partners before it are held.
    std::unique_ptr<HeldEdges> repeat;
    for (const Item& it : cx.items) {
        if (it.layer != kS || it.rank != kNear) continue;  // twins are the own shapes themselves
        if (!repeat) {
            repeat = std::make_unique<HeldEdges>();
            for (const auto& [from, to] : near_spans) {
                for (std::size_t k = from; k + 4 <= to; k += 4) repeat->add(edges.data() + k);
            }
        }
        bool used = false;
        for (std::size_t p = 0; p + 1 < it.path.size(); p += 2) {
            const i64 e[4] = {it.path[p].x, it.path[p].y, it.path[p + 1].x, it.path[p + 1].y};
            if (repeat->repeats(e)) continue;
            repeat->add(e);
            edges.insert(edges.end(), {e[0], e[1], e[2], e[3]});
            ids.push_back(next);
            used = true;
        }
        if (used) ++next;
    }
    checks::EdgeSpan span;
    span.edges = edges.data();
    span.poly_ids = ids.data();
    span.n = static_cast<i64>(ids.size());
    span.coords64 = true;
    checks::PositiveResult r;
    checks::positive_check_pairs(op, span, span, o, r);
    for (i64 row = 0; row < r.rows; ++row) {
        const i32 s = r.subject_source_ids[static_cast<std::size_t>(row)];
        if (s >= nsubj) continue;  // a pair of two partners: their own problems answer it
        const i32 c = cd.comp[static_cast<std::size_t>(owner[static_cast<std::size_t>(s)])];
        const i64* f = r.first.data() + 4 * row;
        const i64* g = r.second.data() + 4 * row;
        out.emplace_back(c, Result{});
        out.back().second.pairs.assign({f[0], f[1], f[2], f[3], g[0], g[1], g[2], g[3]});
    }
    // one entry per component, sorted
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    Results merged;
    for (auto& e : out) {
        if (!merged.empty() && merged.back().first == e.first) {
            auto& d = merged.back().second.pairs;
            d.insert(d.end(), e.second.pairs.begin(), e.second.pairs.end());
        } else {
            merged.push_back(std::move(e));
        }
    }
    out.swap(merged);
}

// One occurrence's answer, placed by `t`: a mirror reverses every edge and
// every ring, so the flat answer keeps a flat run's orientation.
void emit_placed(const std::vector<const Result*>& list, const Trans& t, int which, Emitted& out) {
    const bool flip = t.mirrors();
    for (const Result* r : list) {
        if (which == 0) {
            for (std::size_t p = 0; p + 8 <= r->pairs.size(); p += 8) {
                i64 v[8];
                for (int e = 0; e < 2; ++e) {
                    const i64* src = r->pairs.data() + p + 4 * e;
                    i64 x1, y1, x2, y2;
                    t.apply(src[0], src[1], x1, y1);
                    t.apply(src[2], src[3], x2, y2);
                    // a flat run's edges keep the interior right
                    if (flip) {
                        std::swap(x1, x2);
                        std::swap(y1, y2);
                    }
                    v[4 * e] = x1;
                    v[4 * e + 1] = y1;
                    v[4 * e + 2] = x2;
                    v[4 * e + 3] = y2;
                }
                out.a.insert(out.a.end(), v, v + 8);
            }
            continue;
        }
        i64 at = 0;
        for (i64 sz : r->sizes) {
            const std::size_t base = out.a.size();
            for (i64 v = 0; v < sz; ++v) {
                i64 x, y;
                t.apply(r->x[static_cast<std::size_t>(at + v)], r->y[static_cast<std::size_t>(at + v)], x, y);
                out.a.push_back(x);
                out.b.push_back(y);
            }
            if (flip) {
                std::reverse(out.a.begin() + static_cast<std::ptrdiff_t>(base), out.a.end());
                std::reverse(out.b.begin() + static_cast<std::ptrdiff_t>(base), out.b.end());
            }
            out.s.push_back(sz);
            at += sz;
        }
    }
}

}  // namespace two_layer_detail

}  // namespace davinci::hier
