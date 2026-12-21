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

// The part of `ring` inside box `c` (non-zero rule), as one Clipper2
// intersection whose answer keeps no vertex its two edges pass straight
// through, mended where it traces a row out and back
// (bridge::mend_rows_traced_twice).
//
// WHY NOT Clipper2Lib::Intersect: its engine keeps collinear vertices, and a
// keyhole ring's cut lands on a hull edge at such a vertex. Where the window
// holds that landing but not the hole, the piece is the hull alone -- a
// simple ring touching nothing, which merge_paths keeps as it stands -- and
// the landing splits the hull edge in two: a check read two edges and
// reported two overlapping partial pairs where the merged edge gives one.
// Measured on `enclosed` 0.09 um against a derived enclosing layer (exported
// as keyhole rings in the top cell's frame) with one cell placed turned by
// 270 degrees: one KLayout pair in 4,332 came back as two. The answer is the
// hull and holes in Clipper2's orientation (outers counter-clockwise).
// O(Clipper2 intersection of the ring with a box).
Paths64 intersect_with_box(const Path64& ring, const Box& c) {
    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(Paths64{ring});
    clipper.AddClip(Paths64{box_path(c)});
    Paths64 got;
    clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, got);
    bridge::mend_rows_traced_twice(got);
    return got;
}

// The part of a ring (counter-clockwise) inside a clip box: the ring itself
// when it lies inside, else its pieces -- RectClip for a simple ring, a
// Clipper2 intersection for a keyhole (its hole comes back as a clockwise
// path, which the union of `merge_paths` subtracts). Whatever the clip adds
// lies on the box's border, 2 reach + 2 from the subject shape it serves:
// beyond every distance asked, and outside the shape a `not` subtracts from.
Paths64 clip_to(const Path64& p, const Box& c) {
    if (c.contains(path_box(p))) return Paths64{p};
    Paths64 got;
    // a clockwise path is a HOLE: clipped as a ring, kept a hole
    const bool hole = Clipper2Lib::Area(p) < 0;
    if (revisits(p)) {
        got = intersect_with_box(p, c);
    } else {
        Path64 q = p;
        if (hole) std::reverse(q.begin(), q.end());
        got = Clipper2Lib::RectClip(Clipper2Lib::Rect64(c.x0, c.y0, c.x1, c.y1), q);
        for (Path64& g : got) {
            if ((Clipper2Lib::Area(g) < 0) != hole) std::reverse(g.begin(), g.end());
        }
    }
    Paths64 out;
    out.reserve(got.size());
    for (Path64& q : got) {
        if (q.size() < 3 || Clipper2Lib::Area(q) == 0) continue;
        out.push_back(std::move(q));
    }
    return out;
}

// The polygons of a merged answer with its topology (each path owned by its
// hull; a hull, an island included, owns itself), appended to `out` as one
// Poly per hull: the hull first, then its holes in path order. Hulls keep
// their order in `merged`. O(paths); 8 B per path for the hulls' slots.
void append_merged_polys(geometry::LayerPolygons& merged, std::vector<Poly>& out) {
    const std::size_t n = merged.paths.size();
    constexpr std::size_t kNoHull = static_cast<std::size_t>(-1);
    std::vector<std::size_t> owner(n), slot(n, kNoHull);
    for (std::size_t k = 0; k < n; ++k) {
        owner[k] = static_cast<std::size_t>(geometry::topology::normalize_owner_index(merged.owner_idx[k], n, k));
        if (owner[k] != k) continue;
        slot[k] = out.size();
        Poly p;
        p.box = path_box(merged.paths[k]);
        p.paths.push_back(std::move(merged.paths[k]));
        out.push_back(std::move(p));
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (owner[k] == k) continue;
        if (slot[owner[k]] == kNoHull) {
            throw std::logic_error("hier: a merged hole whose owner is not a hull");
        }
        out[slot[owner[k]]].paths.push_back(std::move(merged.paths[k]));
    }
}

// The merged polygons of `in` (counter-clockwise paths, any overlap): pieces
// that touch nothing else are kept as they are, every cluster of touching
// boxes is one Clipper2 union -- and so is a lone keyhole, which the union
// turns into its outer and its holes.
std::vector<Poly> merge_paths(Paths64&& in) {
    const std::size_t n = in.size();
    // DAVINCI_HIER_DEBUG, large inputs only: the sweep's and the unions' seconds
    const bool timed = n >= 100000 && debug_on();
    const double t_sweep = timed ? now() : 0.0;
    std::size_t tested = 0;
    std::vector<Box> bb(n);
    for (std::size_t k = 0; k < n; ++k) bb[k] = path_box(in[k]);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return bb[a].x0 < bb[b].x0; });
    std::vector<std::size_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](std::size_t x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    bool any = false;
    for (std::size_t a = 0; a < n; ++a) {
        const Box& A = bb[order[a]];
        for (std::size_t b = a + 1; b < n && bb[order[b]].x0 <= A.x1; ++b) {
            ++tested;
            if (A.touches(bb[order[b]])) {
                const std::size_t ra = find(order[a]), rb = find(order[b]);
                if (ra != rb) parent[ra] = rb;
                any = true;
            }
        }
    }
    std::vector<std::uint8_t> keyhole(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
        keyhole[k] = revisits(in[k]) ? 1 : 0;
        any = any || keyhole[k];
    }
    std::vector<Poly> out;
    if (!any) {
        out.reserve(n);
        for (std::size_t k = 0; k < n; ++k) {
            Poly p;
            p.box = bb[k];
            p.paths.push_back(std::move(in[k]));
            out.push_back(std::move(p));
        }
        return out;
    }
    const double sweep_seconds = timed ? now() - t_sweep : 0.0;
    const double t_union = timed ? now() : 0.0;
    std::vector<std::vector<std::size_t>> groups;
    std::unordered_map<std::size_t, std::size_t> slot;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t r = find(k);
        auto it = slot.find(r);
        if (it == slot.end()) {
            slot.emplace(r, groups.size());
            groups.push_back({k});
        } else {
            groups[it->second].push_back(k);
        }
    }
    for (auto& g : groups) {
        if (g.size() == 1 && !keyhole[g[0]]) {
            Poly p;
            p.box = bb[g[0]];
            p.paths.push_back(std::move(in[g[0]]));
            out.push_back(std::move(p));
            continue;
        }
        // THE BRIDGE'S EXACT MERGE, not a reading of Clipper2's tree of our
        // own: where squares kiss at their corners the union files a hole
        // beside its hull (a root of negative area), which a plain tree walk
        // took for an outer -- a drawn keyhole ring minus a notch came back
        // with that hole filled (a 3 x 3 lattice, 10,000 dbu^2). The bridge
        // places such holes in the material that covers them
        // (bridge/exact.cpp, place_stray_holes) and answers outers
        // counter-clockwise, holes clockwise, each hole owned by its outer.
        geometry::LayerPolygons subject;
        subject.paths.reserve(g.size());
        for (std::size_t k : g) subject.paths.push_back(std::move(in[k]));
        geometry::LayerPolygons merged = bridge::exact_boolean(subject, nullptr, bridge::ExactOp::Merge, 0);
        append_merged_polys(merged, out);
    }
    if (timed) {
        std::size_t biggest = 0;
        for (const auto& g : groups) biggest = std::max(biggest, g.size());
        std::fprintf(stderr, "[hier] merge_paths %zu paths: sweep %.3f s (%zu box tests), %zu groups (biggest %zu)"
                     " unions %.3f s\n", n, sweep_seconds, tested, groups.size(), biggest, now() - t_union);
    }
    return out;
}

// The product's ring stream of polygons (outer + holes): outers clockwise,
// holes keyholed in (the bridge's own conversion).
void append_rings(std::vector<Poly>&& polys, std::vector<i64>& x, std::vector<i64>& y,
                  std::vector<i64>& sizes) {
    bool holes = false;
    for (const Poly& p : polys) holes = holes || p.paths.size() > 1;
    if (!holes) {
        for (const Poly& p : polys) {
            const Path64& o = p.paths[0];
            for (std::size_t v = o.size(); v-- > 0;) {
                x.push_back(o[v].x);
                y.push_back(o[v].y);
            }
            sizes.push_back(static_cast<i64>(o.size()));
        }
        return;
    }
    geometry::LayerPolygons data;
    for (Poly& p : polys) {
        const auto outer = static_cast<int32_t>(data.paths.size());
        for (std::size_t k = 0; k < p.paths.size(); ++k) {
            data.paths.push_back(std::move(p.paths[k]));
            data.parent_idx.push_back(k == 0 ? -1 : outer);
            data.owner_idx.push_back(outer);
        }
    }
    data.topology_valid = true;
    data.merge_normalized = true;
    // straight from the polygons: no PolygonSet is built around them
    bridge::RingStream rs;
    bridge::rings_from_layer_polygons(data, rs);
    x.insert(x.end(), rs.x.begin(), rs.x.end());
    y.insert(y.end(), rs.y.begin(), rs.y.end());
    sizes.insert(sizes.end(), rs.sizes.begin(), rs.sizes.end());
}

namespace {

// A NEAR PARTNER's polygon in its own row frame, ready to be read edge by
// edge: the outer counter-clockwise and the holes clockwise (so every edge
// has the interior on its left; a keyhole's cut lines, which are not edges,
// are removed by a union), and its edges in RUNS of kRunEdges consecutive
// edges with their boxes, so that a window reads only the runs it meets.
// Built once per row and work item (see Keyer); 16 B per vertex plus 48 B
// per run, transient.
constexpr std::size_t kRunEdges = 32;

}  // namespace

// The PartnerRow of subject row `row`. O(vertices), plus one Clipper2 union
// for a keyhole ring.
PartnerRow partner_row(const LayerIndex& li, i32 row) {
    PartnerRow pr;
    Path64 ring = row_path(li, row, Trans{});
    if (revisits(ring)) {
        for (Poly& p : merge_paths(Paths64{ring})) {
            for (Path64& q : p.paths) pr.paths.push_back(std::move(q));
        }
    } else {
        pr.paths.push_back(std::move(ring));
    }
    for (std::size_t k = 0; k < pr.paths.size(); ++k) {
        const Path64& p = pr.paths[k];
        const std::size_t n = p.size();
        for (std::size_t e0 = 0; e0 < n; e0 += kRunEdges) {
            PartnerRow::Run r;
            r.path = static_cast<std::uint32_t>(k);
            r.first = static_cast<std::uint32_t>(e0);
            r.count = static_cast<std::uint32_t>(std::min(kRunEdges, n - e0));
            for (std::size_t e = e0; e <= e0 + r.count; ++e) {
                const Point64& q = p[e % n];
                r.box.add(Box{q.x, q.y, q.x, q.y});
            }
            pr.runs.push_back(r);
        }
    }
    return pr;
}

namespace {

// The member classes of one lattice node: the members something OUTSIDE the
// array reaches (one query over the whole lattice, the lattice excluded) are
// keyed one by one; every other member sees only its siblings, which its
// class fixes, so one member per class is keyed for all.
// The box of every member's window (the cell's own subject box grown by the
// reach) of a lattice placement, in the parent's frame. The four corner
// members bound the lattice, as its steps are constant.
Box lattice_windows(const Placement& pl, const Box& win) {
    Trans t0;
    t0.code = pl.code;
    const Box b0 = t0.apply(win);
    Box all;
    for (i64 c : {i64{0}, pl.cols - 1}) {
        for (i64 r : {i64{0}, pl.rows - 1}) {
            const i64 sx = pl.dx + c * pl.cx + r * pl.rx, sy = pl.dy + c * pl.cy + r * pl.ry;
            all.add(Box{b0.x0 + sx, b0.y0 + sy, b0.x1 + sx, b0.y1 + sy});
        }
    }
    return all;
}

}  // namespace

// THE INSTANCE PASS, for a lattice node: whether nothing outside its
// parent's occurrence -- no subject or intruder row of another branch of
// the tree, nor of another top -- comes within any member's window.
//
// Inputs: the index, the subject cell's data, the reach and the lattice
// node. Output: true when the parent occurrence is clear; `orient` gets the
// parent occurrence's absolute orientation code (rotation and mirror).
//
// WHY THIS IS ENOUGH TO SHARE A KEYING: a member's context is the foreign
// geometry in its window, taken relative to the member. When the parent's
// occurrence is clear, all of it is in the parent's own subtree, which is
// the same in every occurrence of the parent, placed the same way relative
// to the member. The one absolute input of a key is the order of two twins'
// occurrences (cell, orientation code, then position): a common translation
// keeps it, so occurrences of the parent with one orientation key alike.
// Cost: one tree query over the lattice's windows (the lattice pass makes
// the same query, and then one per member class).
bool parent_keeps_lattice(const Index& ix, const CellData& cd, i64 reach, i32 node, int& orient) {
    const OccNode& n = ix.nodes()[static_cast<std::size_t>(node)];
    const Placement& pl = ix.placement(n.place);
    const Box win = ix.layer(kS).own_bb[static_cast<std::size_t>(cd.cell)].grown(reach);
    std::vector<Step> steps;
    Trans parent;
    int len = 0;
    if (n.parent >= 0) len = ix.path(n.parent, steps, parent);
    orient = parent.code;
    const i32 root = ix.node_top(node);
    const Box q = parent.apply(lattice_windows(pl, win));
    bool reached = false;
    auto visitor = [&](int, i32, const Trans&) { reached = true; };
    for (i64 t : ix.tops()) {
        if (t == root) {
            // a lattice placed in the top itself has no parent subtree to
            // exclude: everything of its top is the parent's own
            if (len > 0) ix.query(static_cast<i32>(t), q, (1u << kS) | (1u << kI), steps.data(), len, visitor);
        } else {
            ix.query(static_cast<i32>(t), q, (1u << kS) | (1u << kI), nullptr, 0, visitor);
        }
        if (reached) return false;
    }
    return true;
}

void lattice_pass(const Index& ix, const CellData& cd, i64 reach, i32 node, Keyer& key, CellData::LatticeKeying& out) {
    const OccNode& n = ix.nodes()[static_cast<std::size_t>(node)];
    const Placement& pl = ix.placement(n.place);
    const Box win = ix.layer(kS).own_bb[static_cast<std::size_t>(cd.cell)].grown(reach);
    std::vector<Step> steps;
    Trans parent;
    const int len = ix.path(node, steps, parent, -1);
    const i32 root = ix.node_top(node);
    // the whole lattice's windows, in the parent's frame
    Trans t0;
    t0.code = pl.code;
    const Box b0 = t0.apply(win);  // a member's window, placed at the lattice origin
    const Box all = lattice_windows(pl, win);
    std::vector<i64> touched;
    const Trans pinv = inverse(parent);
    auto visitor = [&](int layer, i32 row, const Trans& t) {
        const Box bb = compose(pinv, t).apply(ix.layer(layer).bbox[static_cast<std::size_t>(row)]);
        for_lattice_members(pl, win, bb, [&](i64 m) { touched.push_back(m); });
    };
    const Box q = parent.apply(all);
    for (i64 t : ix.tops()) {
        if (t == root) {
            ix.query(static_cast<i32>(t), q, (1u << kS) | (1u << kI), steps.data(), len, visitor);
        } else {
            ix.query(static_cast<i32>(t), q, (1u << kS) | (1u << kI), nullptr, 0, visitor);
        }
    }
    std::sort(touched.begin(), touched.end());
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
    // how many pitches a sibling can be away and still reach a member's window
    const Box bs = t0.apply(ix.sub_box(cd.cell, (1u << kS) | (1u << kI)));
    const bool along_x = pl.cy == 0 && pl.rx == 0;
    auto pitches = [](i64 w0, i64 w1, i64 s0, i64 s1, i64 step, i64 count) {
        const i64 a = std::llabs(w0 - s1), b = std::llabs(w1 - s0);
        const i64 span = a > b ? a : b;
        const i64 st = std::llabs(step);
        const i64 k = st == 0 ? count : span / st + 1;
        return k < count ? k : count;
    };
    out.kc = along_x ? pitches(b0.x0, b0.x1, bs.x0, bs.x1, pl.cx, pl.cols) : pitches(b0.y0, b0.y1, bs.y0, bs.y1, pl.cy, pl.cols);
    out.kr = along_x ? pitches(b0.y0, b0.y1, bs.y0, bs.y1, pl.ry, pl.rows) : pitches(b0.x0, b0.x1, bs.x0, bs.x1, pl.rx, pl.rows);
    const bool classify = out.kc <= 0xFFFF && out.kr <= 0xFFFF;
    std::unordered_map<std::uint64_t, i32> cls;
    std::size_t ti = 0;
    for (i64 m = 0; m < pl.members(); ++m) {
        if (!classify || (ti < touched.size() && touched[ti] == m)) {
            out.touched.emplace_back(m, key(node, m));
            if (ti < touched.size() && touched[ti] == m) ++ti;
            continue;
        }
        const std::uint64_t c = class_key(pl, out.kc, out.kr, m);
        // find first: key() runs only for a class not seen yet (try_emplace would run it for every member)
        // cppcheck-suppress stlFindInsert
        if (cls.find(c) == cls.end()) cls.emplace(c, key(node, m));
    }
    out.classes.assign(cls.begin(), cls.end());
    std::sort(out.classes.begin(), out.classes.end());
}

// The occurrences of a cell in contexts that hold a coincident placement's
// twins, grouped by absolute transform: every group is one occurrence many
// times over (one context, one answer), and all but its first go silent.
// Returns how many did.
i64 find_silent(const Index& ix, CellData& cd) {
    bool any = false;
    for (const Ctx& cx : cd.ctx) any = any || cx.tie;
    if (!any) return 0;
    i64 nn = 0;
    const i32* occ = ix.occurrences(cd.cell, nn);
    std::vector<std::tuple<int, i64, i64, i64, i64>> at;  // (code, dx, dy, node position, member)
    std::vector<Step> steps;
    std::size_t li = 0;
    for (i64 o = 0; o < nn; ++o) {
        const i32 id = cd.occ_ctx[static_cast<std::size_t>(o)];
        const CellData::LatticeKeying* L = id >= 0 ? nullptr : &cd.keyings[static_cast<std::size_t>(cd.lat[li++].keying)];
        const Placement* pl = L == nullptr ? nullptr : &ix.placement(ix.nodes()[static_cast<std::size_t>(occ[o])].place);
        const i64 members = ix.node_members(occ[o]);
        for (i64 mm = 0; mm < members; ++mm) {
            if (!cd.ctx[static_cast<std::size_t>(L == nullptr ? id : member_ctx(*L, *pl, mm))].tie) continue;
            Trans t;
            ix.path(occ[o], steps, t, mm);
            at.emplace_back(t.code, t.dx, t.dy, o, mm);
        }
    }
    std::sort(at.begin(), at.end());
    for (std::size_t k = 1; k < at.size(); ++k) {
        const auto& a = at[k - 1];
        const auto& b = at[k];
        if (std::get<0>(a) == std::get<0>(b) && std::get<1>(a) == std::get<1>(b) && std::get<2>(a) == std::get<2>(b)) {
            cd.silent.emplace_back(std::get<3>(b), std::get<4>(b));
        }
    }
    std::sort(cd.silent.begin(), cd.silent.end());
    return static_cast<i64>(cd.silent.size());
}

// What makes a pass refuse, for a debug run: each crossing foreign subject
// shape against the own shapes it touches -- a tie (coincident
// placements), an overlap of positive area, or an abutment -- counted, with
// the first few in full (cell, own box, foreign box, cell frame).
void debug_crossings(const std::vector<CellData>& cells) {
    i64 tie = 0, overlap = 0, abut = 0, local = 0;
    int shown = 0;
    for (const CellData& cd : cells) {
        local += cd.crossing;
        if (cd.crossing > 0 && shown < 12) {
            ++shown;
            std::fprintf(stderr, "[hier]   cell %d: %lld subtree subject shapes touch own ones (not twins)\n", cd.cell,
                         static_cast<long long>(cd.crossing));
        }
        for (std::size_t k = 1; k < cd.ctx.size(); ++k) {
            for (const Item& it : cd.ctx[k].items) {
                if (it.layer != kS) break;
                if (it.rank == 1 || it.rank == 2 || it.rank == kNear) continue;
                const char* what = "tie";
                if (it.rank == 3) {
                    ++tie;
                } else {
                    bool area = false;
                    cd.ogrid.query(it.box, [&](i32 j) {
                        const Box& b = cd.obox[static_cast<std::size_t>(j)];
                        area = area || (b.x0 < it.box.x1 && it.box.x0 < b.x1 && b.y0 < it.box.y1 && it.box.y0 < b.y1);
                    });
                    what = area ? "overlap" : "abut";
                    ++(area ? overlap : abut);
                }
                if (shown < 24) {
                    ++shown;
                    std::fprintf(stderr, "[hier]   cell %d context %zu (%lld occ): %s, foreign (%lld %lld %lld %lld) %zu pts\n",
                                 cd.cell, k, static_cast<long long>(cd.ctx[k].occurrences), what,
                                 static_cast<long long>(it.box.x0), static_cast<long long>(it.box.y0),
                                 static_cast<long long>(it.box.x1), static_cast<long long>(it.box.y1), it.path.size());
                }
            }
        }
    }
    std::fprintf(stderr, "[hier] crossings: local %lld | context items: tie %lld overlap %lld abut %lld\n",
                 static_cast<long long>(local), static_cast<long long>(tie), static_cast<long long>(overlap),
                 static_cast<long long>(abut));
}

}  // namespace two_layer_detail

}  // namespace davinci::hier
