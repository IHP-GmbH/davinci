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

#include "hier/two_layer.hpp"

#include <atomic>
#include <malloc.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <clipper2/clipper.h>

#include "bridge/exact.hpp"
#include "bridge/rings.hpp"
#include "geometry/topology.hpp"
#include "geometry/types.hpp"

namespace davinci::hier {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;

constexpr int kS = 0;  // subject layer in the index
constexpr int kI = 1;  // intruder layer
constexpr i64 kChunk = 2048;  // occurrences per context work item
constexpr const char* kCrossing = "hier: a subject cluster crosses an occurrence boundary";
constexpr int kNear = 4;  // Item::rank of a near partner (the space form)

// Seconds on the steady clock, for the phase times in the stats.
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The thread count asked for, or OpenMP's default for 0 (or less).
int resolve_threads(int t) { return t > 0 ? t : omp_get_max_threads(); }

// Whether DAVINCI_HIER_DEBUG asks for phase lines on stderr (set, not "0").
bool debug_on() {
    const char* v = std::getenv("DAVINCI_HIER_DEBUG");
    return v != nullptr && *v != '\0' && *v != '0';
}

// Resident set of the process in MB (debug lines only).
double rss_mb() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) return 0.0;
    long pages = 0, resident = 0;
    const int got = std::fscanf(f, "%ld %ld", &pages, &resident);
    std::fclose(f);
    return got == 2 ? static_cast<double>(resident) * 4096.0 / 1048576.0 : 0.0;
}

// One phase line (name, seconds, resident set) when debug_on().
void debug_line(const char* what, double seconds) {
    if (debug_on()) std::fprintf(stderr, "[hier] %s %.3f s rss %.0f MB\n", what, seconds, rss_mb());
}

std::uint64_t splitmix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

std::uint64_t mix(std::uint64_t h, i64 v) { return splitmix(h ^ static_cast<std::uint64_t>(v)); }

// Errors inside a parallel region are kept and rethrown after it.
class ErrorSink {
public:
    template <class F>
    void run(F&& f) {
        try {
            f();
        } catch (...) {
            std::lock_guard<std::mutex> lock(m_);
            if (!e_) e_ = std::current_exception();
        }
    }
    void rethrow() {
        if (e_) std::rethrow_exception(e_);
    }

private:
    std::mutex m_;
    std::exception_ptr e_;
};

// A row of the index as a path in some frame, counter-clockwise.
Path64 row_path(const LayerIndex& li, i32 row, const Trans& t) {
    Path64 p;
    const i64 v0 = li.voff[static_cast<std::size_t>(row)], v1 = li.voff[static_cast<std::size_t>(row) + 1];
    p.reserve(static_cast<std::size_t>(v1 - v0));
    for (i64 v = v0; v < v1; ++v) {
        i64 x, y;
        t.apply(li.vx(v), li.vy(v), x, y);
        p.emplace_back(x, y);
    }
    if (Clipper2Lib::Area(p) < 0) std::reverse(p.begin(), p.end());
    return p;
}

Path64 box_path(const Box& b) {
    return Path64{Point64(b.x0, b.y0), Point64(b.x1, b.y0), Point64(b.x1, b.y1), Point64(b.x0, b.y1)};
}

// Rotated so the smallest point comes first (the path is counter-clockwise).
void canonical(Path64& p) {
    if (p.empty()) return;
    std::size_t best = 0;
    for (std::size_t k = 1; k < p.size(); ++k) {
        if (p[k].x < p[best].x || (p[k].x == p[best].x && p[k].y < p[best].y)) best = k;
    }
    std::rotate(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(best), p.end());
}

// The closed bounding box of a path's vertices; O(vertices).
Box path_box(const Path64& p) {
    Box b;
    for (const auto& q : p) {
        if (q.x < b.x0) b.x0 = q.x;
        if (q.x > b.x1) b.x1 = q.x;
        if (q.y < b.y0) b.y0 = q.y;
        if (q.y > b.y1) b.y1 = q.y;
    }
    return b;
}

// A polygon: an outer (counter-clockwise) and its holes (clockwise).
struct Poly {
    Paths64 paths;  // paths[0] the outer
    Box box;
};

// Whether a ring visits a point twice: a KEYHOLE (the product's reader
// stitches every hole into its outer by a cut line, run both ways) or a
// self-touching ring. Its cut-line edges are not edges of the polygon, so
// such a ring is never handed to a check as it stands.
bool revisits(const Path64& p) {
    if (p.size() <= 4) return false;
    Path64 q = p;
    std::sort(q.begin(), q.end(), [](const Point64& a, const Point64& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    for (std::size_t k = 1; k < q.size(); ++k) {
        if (q[k] == q[k - 1]) return true;
    }
    return false;
}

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

// Whether clipping to box `c` would cut the edge a-b at a point OFF the dbu
// grid: the edge is sloped and one of the box's four border lines crosses
// it strictly between its ends at a non-integer point that lies on (or
// within 1 dbu of) that border. Cut there and rounded, the piece kept would
// run on a different line -- up to half a dbu off -- and a check would
// report its parts 1 dbu off, or split. Horizontal and vertical edges are
// cut exactly, and so is a 45-degree edge by an integer line. O(1); the
// products are taken in 128 bits, exact for any 64-bit coordinates.
bool cut_off_grid(const Point64& a, const Point64& b, const Box& c) {
    if (a.x == b.x || a.y == b.y) return false;
    // the crossing of the line u = at by the edge (u1, v1)-(u2, v2), as
    // v = v1 + (at - u1) (v2 - v1) / (u2 - u1)
    auto off = [](i64 u1, i64 v1, i64 u2, i64 v2, i64 at, i64 lo, i64 hi) {
        if (!((u1 < at && at < u2) || (u2 < at && at < u1))) return false;
        const __int128 num = static_cast<__int128>(at - u1) * (v2 - v1);
        const __int128 den = u2 - u1;
        if (num % den == 0) return false;  // a grid point: an exact cut
        const double v = static_cast<double>(v1) + static_cast<double>(num) / static_cast<double>(den);
        return v >= static_cast<double>(lo) - 1.0 && v <= static_cast<double>(hi) + 1.0;
    };
    return off(a.x, a.y, b.x, b.y, c.x0, c.y0, c.y1) || off(a.x, a.y, b.x, b.y, c.x1, c.y0, c.y1) ||
           off(a.y, a.x, b.y, b.x, c.y0, c.x0, c.x1) || off(a.y, a.x, b.y, b.x, c.y1, c.x0, c.x1);
}

// The closed box of the edge a-b.
Box edge_box(const Point64& a, const Point64& b) {
    return Box{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
}

// BIG NON-RECTANGLES BY EDGE RUNS. An intruder polygon of many vertices (a
// comb, a merged rail, a ring) reaches many windows; walked and clipped
// whole at each, it costs O(placements x vertices). Its ring is read instead
// through a box tree over runs of kLeafEdges consecutive edges: a window
// keeps the runs it meets, vertex for vertex, and replaces every run it
// misses by ONE segment between the run's end vertices. That segment and the
// run both lie in the run's box, which misses the window, so the loop they
// close winds round no point of the window: the shortened ring holds exactly
// the polygon's inside there, and its edges in the window are the polygon's
// own. No seam is cut into the polygon -- an earlier form split it into
// tiles, and a tile border crossing a SLOPED edge put a rounded vertex on it
// inside the reach, which split the check's pairs in two.
constexpr std::size_t kBigVertices = 64;
constexpr std::size_t kLeafEdges = 32;

// One big row: its ring (row frame, counter-clockwise; a keyhole ring as it
// is) and the boxes of an implicit binary tree over its edge runs -- node 1
// the root, node k's children 2k and 2k + 1, the leaves from `leaf0` on,
// leaf j holding edges [j kLeafEdges, (j + 1) kLeafEdges) and the vertex that
// ends them. 16 B a vertex plus 64 B a run (two boxes of 32 B), held for the
// pass.
struct EdgeRunTree {
    Path64 ring;
    std::vector<Box> node;
    std::size_t leaf0 = 1;

    // Build the tree over `ring` (taken). O(vertices).
    void build(Path64&& r) {
        ring = std::move(r);
        const std::size_t n = ring.size();
        const std::size_t leaves = (n + kLeafEdges - 1) / kLeafEdges;
        leaf0 = 1;
        while (leaf0 < leaves) leaf0 *= 2;
        node.assign(2 * leaf0, Box{});
        for (std::size_t j = 0; j < leaves; ++j) {
            Box& b = node[leaf0 + j];
            const std::size_t e1 = std::min(n, (j + 1) * kLeafEdges);
            for (std::size_t v = j * kLeafEdges; v <= e1; ++v) {
                const Point64& q = ring[v % n];
                b.add(Box{q.x, q.y, q.x, q.y});
            }
        }
        for (std::size_t k = leaf0; k-- > 1;) {
            node[k] = node[2 * k];
            node[k].add(node[2 * k + 1]);
        }
    }

    // Call f(a, b) for every edge of the runs whose box touches `q`.
    // O(log runs) per run met, plus 32 per run met.
    template <class F>
    void edges_near(const Box& q, F&& f) const {
        const std::size_t n = ring.size();
        walk(1, 0, leaf0 * kLeafEdges, q, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t e = lo; e < hi; ++e) f(ring[e], ring[(e + 1) % n]);
        }, [](std::size_t) {});
    }

    // The ring shortened for window `q`: the runs that touch `q` kept, every
    // other maximal subtree of runs replaced by its first vertex (one
    // segment to the next vertex kept). Returns whether anything was cut out.
    bool shortened(const Box& q, Path64& out) const {
        bool cut = false;
        out.clear();
        walk(1, 0, leaf0 * kLeafEdges, q, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t e = lo; e < hi; ++e) out.push_back(ring[e]);
        }, [&](std::size_t lo) {
            out.push_back(ring[lo]);
            cut = true;
        });
        return cut;
    }

private:
    // Depth-first over node k (edges [lo, hi)): `keep(lo, hi)` for a leaf
    // whose box touches q, `skip(lo)` for the root of a subtree that misses
    // it. Padding past the ring is passed over.
    template <class Keep, class Skip>
    void walk(std::size_t k, std::size_t lo, std::size_t hi, const Box& q, Keep&& keep, Skip&& skip) const {
        const std::size_t n = ring.size();
        if (lo >= n) return;
        if (!node[k].touches(q)) {
            skip(lo);
            return;
        }
        if (k >= leaf0) {
            keep(lo, std::min(hi, n));
            return;
        }
        const std::size_t mid = lo + (hi - lo) / 2;
        walk(2 * k, lo, mid, q, keep, skip);
        walk(2 * k + 1, mid, hi, q, keep, skip);
    }
};

// A path placed by `t`, its orientation kept (a mirror would reverse it).
Path64 placed(const Path64& p, const Trans& t) {
    Path64 q;
    q.reserve(p.size());
    for (const Point64& v : p) {
        i64 x, y;
        t.apply(v.x, v.y, x, y);
        q.emplace_back(x, y);
    }
    if (t.mirrors()) std::reverse(q.begin(), q.end());
    return q;
}

// The widest a clip box is grown for sloped edges before the polygon is
// taken whole instead (passes over the edges near the box).
constexpr int kWidenPasses = 16;

// The intruder rows of many vertices, each with its EdgeRunTree (slot -1:
// not big).
struct BigPolys {
    std::vector<i32> slot;  // per intruder row
    std::vector<EdgeRunTree> polys;

    void build(const LayerIndex& li, int threads) {
        const std::size_t n = li.bbox.size();
        slot.assign(n, -1);
        std::vector<i32> rows;
        for (std::size_t r = 0; r < n; ++r) {
            if (!li.rect[r] && static_cast<std::size_t>(li.voff[r + 1] - li.voff[r]) > kBigVertices) {
                slot[r] = static_cast<i32>(rows.size());
                rows.push_back(static_cast<i32>(r));
            }
        }
        polys.resize(rows.size());
        ErrorSink sink;
        const i64 nb = static_cast<i64>(rows.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (i64 k = 0; k < nb; ++k) {
            sink.run([&] {
                polys[static_cast<std::size_t>(k)].build(row_path(li, rows[static_cast<std::size_t>(k)], Trans{}));
            });
        }
        sink.rethrow();
    }

    // The leaf runs of every big row (a statistic).
    i64 runs() const {
        i64 r = 0;
        for (const EdgeRunTree& t : polys) r += static_cast<i64>((t.ring.size() + kLeafEdges - 1) / kLeafEdges);
        return r;
    }

    // The pieces of non-rectangular row `row` (placed by `rel` into the
    // cell's frame) inside `clip`, with every SLOPED edge whole: the clip box
    // is first grown over any sloped edge it would cut off the grid (and
    // over what the grown box cuts in turn, up to kWidenPasses passes; past
    // that, or once it holds the row's box, the polygon comes whole). Cuts
    // are then on horizontal and vertical edges, or exact, and lie on the
    // grown box's border -- beyond `clip`, which is 2 reach + 2 from the
    // window's shape. A big row is read through its run tree (the shortened
    // ring); any other row whole (`full`, made once per row by the caller).
    // O(vertices) for a small row; O(runs met x 32 + log runs) for a big one.
    Paths64 pieces(const LayerIndex& li, i32 row, const Trans& rel, const Box& clip, Path64& full) const {
        const i32 s = slot.empty() ? -1 : slot[static_cast<std::size_t>(row)];
        if (s < 0) {
            if (full.empty()) full = row_path(li, row, rel);
            Box c = clip;
            const std::size_t n = full.size();
            if (!widen(c, path_box(full), [&](auto&& f) {
                    for (std::size_t k = 0; k < n; ++k) f(full[k], full[(k + 1) % n]);
                })) {
                return Paths64{full};
            }
            return clip_to(full, c);
        }
        const EdgeRunTree& tree = polys[static_cast<std::size_t>(s)];
        // in the row's own frame: the tree's; a box maps to a box
        Box c = inverse(rel).apply(clip);
        Box whole = path_box(tree.ring);
        if (!widen(c, whole, [&](auto&& f) { tree.edges_near(c, f); })) return Paths64{placed(tree.ring, rel)};
        Path64 ring;
        const bool cut = tree.shortened(c, ring);
        Paths64 got;
        if (cut || revisits(ring)) {
            // the shortened ring may cross itself OUTSIDE the box; the union
            // rule reads its inside, which the shortening kept in the box
            got = intersect_with_box(ring, c);
        } else {
            got = clip_to(ring, c);
        }
        Paths64 out;
        out.reserve(got.size());
        for (Path64& q : got) {
            if (q.size() < 3 || Clipper2Lib::Area(q) == 0) continue;
            out.push_back(placed(q, rel));
        }
        return out;
    }

    void release() {
        std::vector<i32>().swap(slot);
        std::vector<EdgeRunTree>().swap(polys);
    }

private:
    // Grow box `c` until it cuts no sloped edge off the grid. `edges(f)`
    // calls f(a, b) for (at least) every edge near `c` as it stands. Returns
    // false when the polygon must come whole: `c` came to hold `whole` (the
    // polygon's box) or kWidenPasses passes still grew it.
    template <class Edges>
    static bool widen(Box& c, const Box& whole, Edges&& edges) {
        for (int pass = 0; pass < kWidenPasses; ++pass) {
            if (c.contains(whole)) return false;
            Box grown = c;
            edges([&](const Point64& a, const Point64& b) {
                if (cut_off_grid(a, b, c)) grown.add(edge_box(a, b));
            });
            if (grown == c) return true;
            c = grown;
        }
        return false;
    }
};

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

// Edges (x1 y1 x2 y2) of the paths, davinci orientation (interior left).
void append_edges(const Paths64& paths, i32 id, std::vector<i64>& edges, std::vector<i32>& ids) {
    for (const Path64& p : paths) {
        const std::size_t n = p.size();
        for (std::size_t k = 0; k < n; ++k) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % n];
            if (a.x == b.x && a.y == b.y) continue;
            edges.insert(edges.end(), {a.x, a.y, b.x, b.y});
            ids.push_back(id);
        }
    }
}

// Whether a polygon is one axis-parallel rectangle: a single ring of four
// vertices whose edges alternate horizontal and vertical.
bool is_rect(const Paths64& paths) {
    if (paths.size() != 1 || paths[0].size() != 4) return false;
    const Path64& p = paths[0];
    for (std::size_t k = 0; k < 4; ++k) {
        const auto& a = p[k];
        const auto& b = p[(k + 1) % 4];
        if ((a.x == b.x) == (a.y == b.y)) return false;
    }
    return true;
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

// A NEAR PARTNER's polygon in its own row frame, ready to be read edge by
// edge: the outer counter-clockwise and the holes clockwise (so every edge
// has the interior on its left; a keyhole's cut lines, which are not edges,
// are removed by a union), and its edges in RUNS of kRunEdges consecutive
// edges with their boxes, so that a window reads only the runs it meets.
// Built once per row and work item (see Keyer); 16 B per vertex plus 48 B
// per run, transient.
constexpr std::size_t kRunEdges = 32;

struct PartnerRow {
    struct Run {
        std::uint32_t path = 0, first = 0, count = 0;  // edges first .. first + count - 1 of paths[path]
        Box box;                                       // their closed box
    };
    Paths64 paths;
    std::vector<Run> runs;
};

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

// The PartnerRows of one pass's big or keyhole subject rows, SHARED by all
// its work items: each is built once, by the first work item that meets it
// as a near partner (a waveguide or a merged rail beside many distinct
// cells is read once per pass, not once per cell or lattice slice), and the
// table is dropped with the keying phase. Memory, per NON-RECTANGULAR row
// only: 4 B (its row number, sorted), 4 B + 8 B (a once-flag and a
// pointer), and once built 16 B per vertex + 48 B per run. A rectangle
// costs nothing (a slot per subject row was 60 MB at 15 M rows).
class PartnerRows {
public:
    // Slots for the non-rectangular rows of `li` (the subject layer).
    void prepare(const LayerIndex& li) {
        const std::size_t n = li.bbox.size();
        nonrect_.clear();
        for (std::size_t r = 0; r < n; ++r) {
            if (!li.rect[r]) nonrect_.push_back(static_cast<i32>(r));
        }
        flags_ = std::make_unique<std::once_flag[]>(nonrect_.size());
        rows_.clear();
        rows_.resize(nonrect_.size());
    }

    // Row `row`'s PartnerRow, built on the first call from any thread.
    // Precondition: `row` is a non-rectangle of the layer prepared.
    // O(log non-rectangles) to find its slot.
    const PartnerRow& get(const LayerIndex& li, i32 row) const {
        const auto it = std::lower_bound(nonrect_.begin(), nonrect_.end(), row);
        if (it == nonrect_.end() || *it != row) throw std::logic_error("hier: a partner row that is a rectangle");
        const std::size_t s = static_cast<std::size_t>(it - nonrect_.begin());
        std::call_once(flags_[s], [&] { rows_[s] = std::make_unique<PartnerRow>(partner_row(li, row)); });
        return *rows_[s];
    }

    void release() {
        std::vector<i32>().swap(nonrect_);
        flags_.reset();
        std::vector<std::unique_ptr<PartnerRow>>().swap(rows_);
    }

private:
    std::vector<i32> nonrect_;                                // the non-rectangular subject rows, ascending
    std::unique_ptr<std::once_flag[]> flags_;                 // per slot
    mutable std::vector<std::unique_ptr<PartnerRow>> rows_;  // per slot, once built
};

// An edge cut to a box along its own line, when that is exact: a
// horizontal or vertical edge keeps its direction and loses what lies
// outside `c` on its axis. A sloped edge is left whole -- a cut point off
// the grid would move its line, and with it the parts a check reports.
// The edge must meet `c` with positive length (the caller's case: it
// reaches a window that `c` holds with a margin).
void cut_to(i64& x1, i64& y1, i64& x2, i64& y2, const Box& c) {
    auto clamp = [](i64 v, i64 lo, i64 hi) { return v < lo ? lo : (v > hi ? hi : v); };
    if (y1 == y2) {
        x1 = clamp(x1, c.x0, c.x1);
        x2 = clamp(x2, c.x0, c.x1);
    } else if (x1 == x2) {
        y1 = clamp(y1, c.y0, c.y1);
        y2 = clamp(y2, c.y0, c.y1);
    }
}

// An item of a context: a foreign shape in the cell's frame. An intruder is
// clipped to the clip box of each subject shape it reaches (so one long
// rail, or one big polygon, that crosses every placement the same way keys
// alike, and no problem holds more of it than its shapes can see): a
// rectangle as its box, anything else as the pieces `BigPolys::pieces`
// leaves (sloped edges whole, the box grown for them where needed). A
// foreign subject shape that touches an own one is kept whole. A NEAR
// partner (rank 4) is held as EDGES, not as a ring: `path` lists them as
// point pairs (start, end; interior on the left), sorted -- only the edges
// that reach an own shape's window, each cut to the cell's clip box when
// the pass cuts (see Keyer::take_near).
struct Item {
    int layer = 0;
    // a foreign SUBJECT shape: 0 one that changes the merge (a crossing);
    // a TWIN of an own shape (the same polygon, so the merge is unchanged)
    // 1 whose occurrence follows this one, 2 precedes it (this one leaves
    // the twin's component to it), 3 ties (a coincident placement of the
    // same cell: CellData::silent decides which of the group answers);
    // 4 NEAR (the space form only): within reach of an own shape, touching
    // none -- a partner of the space check
    int rank = 0;
    Box box;
    Path64 path;  // empty for a clipped rectangle; point pairs for a near partner

    bool operator<(const Item& o) const {
        if (layer != o.layer) return layer < o.layer;
        if (rank != o.rank) return rank < o.rank;
        if (box.x0 != o.box.x0) return box.x0 < o.box.x0;
        if (box.y0 != o.box.y0) return box.y0 < o.box.y0;
        if (box.x1 != o.box.x1) return box.x1 < o.box.x1;
        if (box.y1 != o.box.y1) return box.y1 < o.box.y1;
        if (path.size() != o.path.size()) return path.size() < o.path.size();
        for (std::size_t k = 0; k < path.size(); ++k) {
            if (path[k].x != o.path[k].x) return path[k].x < o.path[k].x;
            if (path[k].y != o.path[k].y) return path[k].y < o.path[k].y;
        }
        return false;
    }
    bool operator==(const Item& o) const {
        return layer == o.layer && rank == o.rank && box == o.box && path == o.path;
    }
};

std::uint64_t hash_items(const std::vector<Item>& items) {
    std::uint64_t h = 0x51AB1E5ULL;
    for (const Item& it : items) {
        h = mix(h, it.layer);
        h = mix(h, it.rank);
        h = mix(h, it.box.x0);
        h = mix(h, it.box.y0);
        h = mix(h, it.box.x1);
        h = mix(h, it.box.y1);
        h = mix(h, static_cast<i64>(it.path.size()));
        for (const auto& p : it.path) {
            h = mix(h, p.x);
            h = mix(h, p.y);
        }
    }
    return h;
}

struct Ctx {
    std::vector<Item> items;
    std::uint64_t hash = 0;
    std::vector<i32> comps;  // the subject components it reaches, sorted
    std::vector<i32> skip;   // components a preceding twin answers: not emitted here, sorted
    bool tie = false;        // holds a coincident placement's twins: see CellData::silent
    i64 occurrences = 0;
};

// THE ORDER OF OCCURRENCES that decides which of two twins answers: the
// owning cell, then the absolute transform. Two occurrences of one cell
// with one transform tie (a cell placed twice on one spot).
int occurrence_order(i32 cell_a, const Trans& a, i32 cell_b, const Trans& b) {
    const auto ka = std::make_tuple(cell_a, a.code, a.dx, a.dy);
    const auto kb = std::make_tuple(cell_b, b.code, b.dx, b.dy);
    return ka < kb ? -1 : (kb < ka ? 1 : 0);
}

// What one operation answers for one subject component, in the cell frame.
struct Result {
    std::vector<i64> pairs;  // 8 per pair: first x1 y1 x2 y2, second x1 y1 x2 y2
    std::vector<i64> x, y, sizes;  // not: rings
    bool empty() const { return pairs.empty() && sizes.empty(); }
};

using Results = std::vector<std::pair<i32, Result>>;  // (component, result), sorted

struct CellData {
    i32 cell = 0;
    std::vector<i32> own;          // subject rows of the cell
    std::vector<Box> obox, wbox, cbox;  // per own: box, window (+reach), clip (+2 reach + 2)
    BoxGrid ogrid, wgrid;
    std::vector<Path64> opath;     // per own, counter-clockwise
    std::vector<i32> comp;         // per own: component
    std::vector<std::vector<i32>> members;  // per component: own indices
    std::vector<std::vector<Path64>> csubj; // per component: subtree subject polygons touching it
    std::vector<std::vector<Box>> lrect;    // per own: local intruder rectangles, clipped
    std::vector<Paths64> lpoly;             // per own: local intruder polygons (not rectangles), clipped
    // THE SPACE FORM: the subtree's subject polygons within reach of an own
    // shape and touching none (each once, canonical), and per own shape the
    // ones within its window
    std::vector<Path64> near;
    std::vector<std::vector<i32>> lnear;
    std::vector<Ctx> ctx;          // ctx[0]: no foreign geometry
    // per occurrence NODE of the cell: the context of every member it stands
    // for, or -1 for a lattice node whose members differ (see `lat`)
    std::vector<i32> occ_ctx;
    // ARRAYS BY CLASS: one keying of a lattice node -- the context of each
    // member class (distance to each lattice border, capped at the reach in
    // pitches) and of each member something outside the array reaches,
    // keyed on its own
    struct LatticeKeying {
        i64 kc = 0, kr = 0;
        std::vector<std::pair<std::uint64_t, i32>> classes;  // sorted by class
        std::vector<std::pair<i64, i32>> touched;            // sorted by member
    };
    // per lattice node (by node position): which keying it reads. The nodes
    // the instance pass groups all read their representative's keying, so
    // the tables are held once per group; a node costs this 16 B entry.
    struct Lattice {
        i64 pos = 0;
        i32 keying = 0;       // index into `keyings`
        bool shared = false;  // reads another node's keying (the instance pass)
    };
    std::vector<LatticeKeying> keyings;
    std::vector<Lattice> lat;      // sorted by pos
    i64 crossing = 0;              // subtree subject shapes touching an own one (not twins)
    i64 twins = 0;                 // subtree subject shapes that are twins of own ones
    std::vector<i32> core_skip;    // components a twin in the subtree answers, everywhere; sorted
    // COINCIDENT PLACEMENTS (the cell placed twice or more on one spot) are
    // one occurrence many times over: one context, one answer. All but the
    // first of each such group emit nothing: (node position, member), sorted
    std::vector<std::pair<i64, i64>> silent;
    // results per operation: [0] enclosed, [1] not; per context
    std::vector<Results> res[2];
    bool have[2] = {false, false};
};

// A member's class: its distance (in pitches) to each border of the lattice,
// capped at the reach -- every member of a class sees the same siblings.
std::uint64_t class_key(const Placement& pl, i64 kc, i64 kr, i64 m) {
    const i64 c = m / pl.rows, r = m % pl.rows;
    auto cap = [](i64 v, i64 k) { return static_cast<std::uint64_t>(v < k ? v : k); };
    return cap(c, kc) | (cap(pl.cols - 1 - c, kc) << 16) | (cap(r, kr) << 32) | (cap(pl.rows - 1 - r, kr) << 48);
}

// The context of member m of a lattice node, read from the node's keying.
i32 member_ctx(const CellData::LatticeKeying& L, const Placement& pl, i64 m) {
    auto t = std::lower_bound(L.touched.begin(), L.touched.end(), std::make_pair(m, std::numeric_limits<i32>::min()));
    if (t != L.touched.end() && t->first == m) return t->second;
    const std::uint64_t k = class_key(pl, L.kc, L.kr, m);
    auto c = std::lower_bound(L.classes.begin(), L.classes.end(), std::make_pair(k, std::numeric_limits<i32>::min()));
    if (c == L.classes.end() || c->first != k) throw std::logic_error("hier: a lattice member without a class");
    return c->second;
}

// The context of one occurrence (a node, and a member for a lattice node),
// keyed into one work item's local table: 0 = nothing foreign, else id + 1.
class Keyer {
public:
    // `partners`: the space form (near subject shapes are partners);
    // `cut`: cut their axis-parallel edges to the cell's clip box (off for a
    // check that reads whole edges -- whole_edges, a projection window).
    Keyer(const Index& ix, const CellData& cd, const BigPolys& big, const PartnerRows& partner_rows, i64 reach,
          bool partners, bool cut, std::vector<Ctx>& out)
        : ix_(ix), cd_(cd), big_(big), partner_rows_(partner_rows), out_(out),
          local_q_(ix.layer(kS).own_bb[static_cast<std::size_t>(cd.cell)].grown(reach)),
          cut_box_(ix.layer(kS).own_bb[static_cast<std::size_t>(cd.cell)].grown(2 * reach + 2)),
          partners_(partners), cut_(cut) {}

    i32 operator()(i32 node, i64 member) {
        const int len = ix_.path(node, steps_, abs_, member);
        const i32 root = ix_.node_top(node);
        const Trans inv = inverse(abs_);
        const Box q = abs_.apply(local_q_);
        items_.clear();
        comps_.clear();
        skips_.clear();
        auto visitor = [&](int layer, i32 row, const Trans& t) { take(layer, row, t, compose(inv, t)); };
        for (i64 t : ix_.tops()) {
            if (t == root) {
                if (len == 0) continue;  // the top itself: nothing is foreign
                ix_.query(static_cast<i32>(t), q, (1u << kS) | (1u << kI), steps_.data(), len, visitor);
            } else {
                ix_.query(static_cast<i32>(t), q, (1u << kS) | (1u << kI), nullptr, 0, visitor);
            }
        }
        if (items_.empty()) return 0;
        std::sort(items_.begin(), items_.end());
        items_.erase(std::unique(items_.begin(), items_.end()), items_.end());
        const std::uint64_t h = hash_items(items_);
        auto& bucket = seen_[h];
        for (i32 cand : bucket) {
            if (out_[static_cast<std::size_t>(cand)].items == items_) return cand + 1;
        }
        const i32 id = static_cast<i32>(out_.size());
        Ctx cx;
        cx.items = items_;
        cx.hash = h;
        std::sort(comps_.begin(), comps_.end());
        comps_.erase(std::unique(comps_.begin(), comps_.end()), comps_.end());
        cx.comps = comps_;
        std::sort(skips_.begin(), skips_.end());
        skips_.erase(std::unique(skips_.begin(), skips_.end()), skips_.end());
        cx.skip = skips_;
        out_.push_back(std::move(cx));
        bucket.push_back(id);
        return id + 1;
    }

private:
    // one foreign row: `abs` its frame -> the top's, `rel` -> the cell's
    void take(int layer, i32 row, const Trans& abs, const Trans& rel) {
        const LayerIndex& li = ix_.layer(layer);
        const Box bb = rel.apply(li.bbox[static_cast<std::size_t>(row)]);
        if (layer == kS) {
            i32 twin = -1;
            bool hit = false;
            Item it;
            cd_.ogrid.query(bb, [&](i32 j) {
                if (!hit) {
                    it.path = row_path(li, row, rel);
                    canonical(it.path);
                }
                hit = true;
                comps_.push_back(cd_.comp[static_cast<std::size_t>(j)]);
                if (twin < 0 && cd_.obox[static_cast<std::size_t>(j)] == bb && cd_.opath[static_cast<std::size_t>(j)] == it.path) {
                    twin = j;
                }
            });
            if (!hit) {
                if (partners_) take_near(li, row, rel, bb);
                return;
            }
            it.layer = kS;
            it.box = bb;
            if (twin >= 0) {
                const int order = occurrence_order(li.rows.cell[row], abs, cd_.cell, abs_);
                it.rank = order == 0 ? 3 : (order < 0 ? 2 : 1);
                if (it.rank == 2) skips_.push_back(cd_.comp[static_cast<std::size_t>(twin)]);
            }
            items_.push_back(std::move(it));
            return;
        }
        Path64 full;  // a non-rectangle in the cell's frame, made at its first window
        cd_.wgrid.query(bb, [&](i32 j) {
            comps_.push_back(cd_.comp[static_cast<std::size_t>(j)]);
            const Box& clip = cd_.cbox[static_cast<std::size_t>(j)];
            if (li.rect[static_cast<std::size_t>(row)]) {
                Item it;
                it.layer = kI;
                it.box = bb.clipped(clip);
                items_.push_back(std::move(it));
                return;
            }
            for (Path64& piece : big_.pieces(li, row, rel, clip, full)) {
                Item it;
                it.layer = kI;
                it.box = path_box(piece);
                it.path = std::move(piece);
                canonical(it.path);
                items_.push_back(std::move(it));
            }
        });
    }

    // THE SPACE FORM: a subject row `row` (placed by `rel` into the cell's
    // frame, box `bb`) that touches no own shape is a partner of every own
    // shape whose window its edges meet. It enters the context as those
    // EDGES only, each whole, or cut to the cell's clip box (own box +
    // 2 reach + 2) along its own line when `cut_` and the edge is
    // horizontal or vertical. Exact for the space check: an edge whose box
    // misses every window lies farther than the reach from every own edge,
    // so it pairs with none of them and stands between none of their pairs
    // (a shield crosses the pair's own segment, which lies within the
    // reach); and a cut edge keeps its line and every point within the
    // reach. So members that see the same local geometry -- an array beside
    // one long edge -- key one context, and no context holds more of a
    // partner than its own shapes can see (held whole, a 2,002-vertex comb
    // beside a 20,000-member array made one context per member, 31.5 KB
    // each). O(runs met x 32) per occurrence, after one O(vertices)
    // PartnerRow per pass for a big or keyhole row (PartnerRows). An item
    // costs 32 B per edge kept.
    void take_near(const LayerIndex& li, i32 row, const Trans& rel, const Box& bb) {
        bool any = false;
        cd_.wgrid.query(bb, [&](i32) { any = true; });
        if (!any) return;
        const std::size_t r = static_cast<std::size_t>(row);
        bool small = li.rect[r] || static_cast<std::size_t>(li.voff[r + 1] - li.voff[r]) <= kBigVertices;
        const PartnerRow* pr = nullptr;
        PartnerRow scratch;
        if (small) {
            scratch.paths.assign(1, row_path(li, row, Trans{}));
            if (!li.rect[r] && revisits(scratch.paths[0])) small = false;
        }
        if (small) {
            const std::size_t n = scratch.paths[0].size();
            scratch.runs.assign(1, PartnerRow::Run{0, 0, static_cast<std::uint32_t>(n), Box{}});
            pr = &scratch;
        } else {
            pr = &partner_rows_.get(li, row);
        }
        // the windows in the row's frame: a run that misses them is skipped
        const Box q = inverse(rel).apply(local_q_);
        const bool flip = rel.mirrors();
        Item it;
        it.layer = kS;
        it.rank = kNear;
        std::vector<std::array<i64, 4>>& kept = edges_;
        kept.clear();
        for (const PartnerRow::Run& run : pr->runs) {
            if (!small && !run.box.touches(q)) continue;
            const Path64& p = pr->paths[run.path];
            const std::size_t n = p.size();
            for (std::size_t e = run.first; e < run.first + run.count; ++e) {
                i64 x1, y1, x2, y2;
                rel.apply(p[e].x, p[e].y, x1, y1);
                rel.apply(p[(e + 1) % n].x, p[(e + 1) % n].y, x2, y2);
                if (x1 == x2 && y1 == y2) continue;
                if (flip) {  // a mirror turns the interior to the right: reversed
                    std::swap(x1, x2);
                    std::swap(y1, y2);
                }
                const Box eb{std::min(x1, x2), std::min(y1, y2), std::max(x1, x2), std::max(y1, y2)};
                bool reaches = false;
                cd_.wgrid.query(eb, [&](i32 j) {
                    reaches = true;
                    comps_.push_back(cd_.comp[static_cast<std::size_t>(j)]);
                });
                if (!reaches) continue;
                if (cut_) cut_to(x1, y1, x2, y2, cut_box_);
                kept.push_back({x1, y1, x2, y2});
            }
        }
        if (kept.empty()) return;
        std::sort(kept.begin(), kept.end());
        it.path.reserve(2 * kept.size());
        for (const auto& e : kept) {
            it.path.emplace_back(e[0], e[1]);
            it.path.emplace_back(e[2], e[3]);
            it.box.add(Box{std::min(e[0], e[2]), std::min(e[1], e[3]), std::max(e[0], e[2]), std::max(e[1], e[3])});
        }
        items_.push_back(std::move(it));
    }

    const Index& ix_;
    const CellData& cd_;
    const BigPolys& big_;
    const PartnerRows& partner_rows_;  // big / keyhole partners, shared by the pass
    std::vector<Ctx>& out_;
    Box local_q_;   // the cell's own box + reach: every window
    Box cut_box_;   // the cell's own box + 2 reach + 2: where a partner's edges are cut
    std::vector<std::array<i64, 4>> edges_;  // scratch of take_near
    std::unordered_map<std::uint64_t, std::vector<i32>> seen_;
    std::vector<Step> steps_;
    Trans abs_;  // the occurrence keyed now: its cell's frame -> the top's
    std::vector<Item> items_;
    std::vector<i32> comps_;
    std::vector<i32> skips_;
    bool partners_ = false;  // the space form
    bool cut_ = true;        // cut partners' axis-parallel edges to cut_box_
};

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
        if (cls.find(c) == cls.end()) cls.emplace(c, key(node, m));
    }
    out.classes.assign(cls.begin(), cls.end());
    std::sort(out.classes.begin(), out.classes.end());
}

}  // namespace

// The occurrences of a cell in contexts that hold a coincident placement's
// twins, grouped by absolute transform: every group is one occurrence many
// times over (one context, one answer), and all but its first go silent.
// Returns how many did.
static i64 find_silent(const Index& ix, CellData& cd) {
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
static void debug_crossings(const std::vector<CellData>& cells) {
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

struct TwoLayer::Impl {
    // Independent pass lifetimes never inherit another layer's marker density.
    // High-bit namespace separates hierarchical passes from polygon handles.
    std::uint64_t lane_identity = 0;
    std::unique_ptr<Index> index;
    BigPolys big;  // the intruder's big non-rectangles, by edge runs (the context pass only)
    std::vector<CellData> cells;
    std::vector<i32> cell_slot;  // per cell: slot in `cells` or -1
    int threads = 1;
};

// ---------------------------------------------------------------- construction

TwoLayer::TwoLayer(const HierarchyView& h, const RowsView& subject, const RowsView& intruder,
                   const TwoLayerOptions& options)
    : opt_(options), impl_(std::make_unique<Impl>()) {
    if (opt_.reach < 0) throw std::invalid_argument("hier: a negative reach");
    Impl& m = *impl_;
    static std::atomic<std::uint64_t> next_lane_identity{std::uint64_t{1} << 63};
    m.lane_identity = next_lane_identity.fetch_add(1, std::memory_order_relaxed);
    m.threads = resolve_threads(opt_.threads);
    const i64 reach = opt_.reach;
    const i64 clip = 2 * reach + 2;
    double t0 = now();
    m.index = std::make_unique<Index>(h, std::vector<RowsView>{subject, intruder}, kS);
    const Index& ix = *m.index;
    stats_.t_index = now() - t0;
    debug_line("index", stats_.t_index);

    // the cells that own subject rows and are placed
    const LayerIndex& sl = ix.layer(kS);
    const LayerIndex& il = ix.layer(kI);
    t0 = now();
    m.big.build(il, m.threads);
    stats_.big_rows = static_cast<i64>(m.big.polys.size());
    stats_.big_tiles = m.big.runs();
    debug_line("big non-rectangles indexed", now() - t0);
    m.cell_slot.assign(static_cast<std::size_t>(ix.cell_count()), -1);
    for (i64 c = 0; c < ix.cell_count(); ++c) {
        i64 nn = 0;
        const i32* occ = ix.occurrences(static_cast<i32>(c), nn);
        i64 nocc = 0;
        for (i64 o = 0; o < nn; ++o) nocc += ix.node_members(occ[o]);
        const i64 own = sl.cell_off[static_cast<std::size_t>(c) + 1] - sl.cell_off[static_cast<std::size_t>(c)];
        if (own == 0 || nocc == 0) continue;
        m.cell_slot[static_cast<std::size_t>(c)] = static_cast<i32>(m.cells.size());
        CellData cd;
        cd.cell = static_cast<i32>(c);
        m.cells.push_back(std::move(cd));
        stats_.cells += 1;
        stats_.occurrences += nocc;
        stats_.own_shapes += own;
        stats_.flat_shapes += own * nocc;
    }

    // ---- local data per cell: own shapes, components, local intruders
    t0 = now();
    {
        ErrorSink sink;
        const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
        for (i64 k = 0; k < nc; ++k) {
            sink.run([&] {
                CellData& cd = m.cells[static_cast<std::size_t>(k)];
                const std::size_t c = static_cast<std::size_t>(cd.cell);
                for (i64 t = sl.cell_off[c]; t < sl.cell_off[c + 1]; ++t) cd.own.push_back(sl.cell_rows[static_cast<std::size_t>(t)]);
                const std::size_t n = cd.own.size();
                cd.obox.resize(n);
                cd.wbox.resize(n);
                cd.cbox.resize(n);
                cd.opath.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    cd.obox[i] = sl.bbox[static_cast<std::size_t>(cd.own[i])];
                    cd.wbox[i] = cd.obox[i].grown(reach);
                    cd.cbox[i] = cd.obox[i].grown(clip);
                    cd.opath[i] = row_path(sl, cd.own[i], Trans{});
                    canonical(cd.opath[i]);  // so a twin compares equal
                }
                cd.ogrid.build(cd.obox.data(), nullptr, static_cast<i64>(n));
                cd.wgrid.build(cd.wbox.data(), nullptr, static_cast<i64>(n));
                // components: own shapes that touch, directly or through a subtree subject shape
                std::vector<i32> parent(n);
                std::iota(parent.begin(), parent.end(), 0);
                auto find = [&](i32 x) {
                    while (parent[static_cast<std::size_t>(x)] != x) {
                        x = parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
                    }
                    return x;
                };
                auto unite = [&](i32 a, i32 b) {
                    a = find(a);
                    b = find(b);
                    if (a != b) parent[static_cast<std::size_t>(a)] = b;
                };
                for (std::size_t i = 0; i < n; ++i) {
                    cd.ogrid.query(cd.obox[i], [&](i32 j) {
                        if (static_cast<std::size_t>(j) != i) unite(static_cast<i32>(i), j);
                    });
                }
                cd.lrect.assign(n, {});
                cd.lpoly.assign(n, {});
                if (opt_.partners) cd.lnear.assign(n, {});
                std::vector<std::pair<i32, Path64>> subj_touch;  // (an own index it touches, polygon)
                std::vector<std::pair<i32, i64>> twin_of;        // (own index, the twin's cell)
                const Box q = sl.own_bb[c].grown(reach);
                ix.query(cd.cell, q, (1u << kS) | (1u << kI), nullptr, 0,
                         [&](int layer, i32 row, const Trans& t) {
                             const LayerIndex& li = ix.layer(layer);
                             const Box bb = t.apply(li.bbox[static_cast<std::size_t>(row)]);
                             if (layer == kS) {
                                 if (li.rows.cell[row] == cd.cell) return;  // an own shape
                                 i32 first = -1, twin = -1;
                                 Path64 path;
                                 cd.ogrid.query(bb, [&](i32 j) {
                                     if (first < 0) {
                                         first = j;
                                         path = row_path(li, row, t);
                                         canonical(path);
                                     } else {
                                         unite(first, j);
                                     }
                                     if (twin < 0 && cd.obox[static_cast<std::size_t>(j)] == bb && cd.opath[static_cast<std::size_t>(j)] == path) twin = j;
                                 });
                                 if (first < 0) {
                                     // THE SPACE FORM: within reach of own shapes, touching none
                                     if (!opt_.partners) return;
                                     const i32 slot = static_cast<i32>(cd.near.size());
                                     bool any = false;
                                     cd.wgrid.query(bb, [&](i32 j) {
                                         any = true;
                                         cd.lnear[static_cast<std::size_t>(j)].push_back(slot);
                                     });
                                     if (!any) return;
                                     path = row_path(li, row, t);
                                     canonical(path);
                                     cd.near.push_back(std::move(path));
                                     return;
                                 }
                                 if (twin >= 0) twin_of.emplace_back(twin, li.rows.cell[row]);
                                 subj_touch.emplace_back(first, std::move(path));
                                 return;
                             }
                             Path64 full;
                             cd.wgrid.query(bb, [&](i32 j) {
                                 const Box& clip = cd.cbox[static_cast<std::size_t>(j)];
                                 if (li.rect[static_cast<std::size_t>(row)]) {
                                     cd.lrect[static_cast<std::size_t>(j)].push_back(bb.clipped(clip));
                                     return;
                                 }
                                 for (Path64& piece : m.big.pieces(li, row, t, clip, full)) {
                                     cd.lpoly[static_cast<std::size_t>(j)].push_back(std::move(piece));
                                 }
                             });
                         });
                // number the components
                std::vector<i32> slot(n, -1);
                cd.comp.assign(n, 0);
                for (std::size_t i = 0; i < n; ++i) {
                    const i32 r = find(static_cast<i32>(i));
                    if (slot[static_cast<std::size_t>(r)] < 0) {
                        slot[static_cast<std::size_t>(r)] = static_cast<i32>(cd.members.size());
                        cd.members.emplace_back();
                    }
                    cd.comp[i] = slot[static_cast<std::size_t>(r)];
                    cd.members[static_cast<std::size_t>(cd.comp[i])].push_back(static_cast<i32>(i));
                }
                cd.csubj.assign(cd.members.size(), {});
                // A TWIN in the subtree (the same polygon on the same spot) leaves
                // the merge as it is; of the two, the cell first in the order of
                // occurrences answers -- this one everywhere, or the child, whose
                // context sees this cell's shape as a preceding twin
                cd.twins = static_cast<i64>(twin_of.size());
                cd.crossing = static_cast<i64>(subj_touch.size()) - cd.twins;
                for (const auto& [j, owner] : twin_of) {
                    if (owner < cd.cell) cd.core_skip.push_back(cd.comp[static_cast<std::size_t>(j)]);
                }
                std::sort(cd.core_skip.begin(), cd.core_skip.end());
                cd.core_skip.erase(std::unique(cd.core_skip.begin(), cd.core_skip.end()), cd.core_skip.end());
                for (auto& [j, path] : subj_touch) cd.csubj[static_cast<std::size_t>(cd.comp[static_cast<std::size_t>(j)])].push_back(std::move(path));
                cd.ctx.assign(1, Ctx{});
            });
        }
        sink.rethrow();
    }
    stats_.t_local = now() - t0;
    debug_line("local", stats_.t_local);

    // ---- contexts: the foreign geometry of every occurrence, keyed
    t0 = now();
    for (CellData& cd : m.cells) {
        i64 nn = 0;
        ix.occurrences(cd.cell, nn);
        cd.occ_ctx.assign(static_cast<std::size_t>(nn), 0);
    }
    if (opt_.use_band) {
        // a work item: a range of a cell's occurrence nodes, or one lattice node
        struct Work {
            i32 slot;
            i64 lo, hi;
            bool lattice;
            i64 weight;
        };
        std::vector<Work> work;
        for (std::size_t k = 0; k < m.cells.size(); ++k) {
            i64 nn = 0;
            const i32* occ = ix.occurrences(m.cells[k].cell, nn);
            const i64 own = static_cast<i64>(m.cells[k].own.size());
            for (i64 lo = 0; lo < nn; lo += kChunk) {
                work.push_back(Work{static_cast<i32>(k), lo, std::min(nn, lo + kChunk), false, own * (std::min(nn, lo + kChunk) - lo)});
            }
            for (i64 o = 0; o < nn; ++o) {
                if (ix.lattice(occ[o])) work.push_back(Work{static_cast<i32>(k), o, o + 1, true, own * ix.node_members(occ[o])});
            }
        }
        // the heaviest first
        std::stable_sort(work.begin(), work.end(), [](const Work& a, const Work& b) { return a.weight > b.weight; });
        const i64 nw = static_cast<i64>(work.size());
        ErrorSink sink;
        // THE INSTANCE PASS: a lattice node whose parent occurrence nothing
        // outside reaches (parent_keeps_lattice) takes the keying of the
        // first such node -- by node position -- of its placement and parent
        // orientation; only that one is keyed. share[w] = the work item whose
        // keying w takes, or -1. The first by position keeps every context id
        // as a keying of each node would number it.
        std::vector<i64> share(work.size(), -1);
        if (opt_.share_lattices) {
            std::vector<char> clear(work.size(), 0);
            std::vector<int> orient(work.size(), 0);
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 64)
            for (i64 w = 0; w < nw; ++w) {
                sink.run([&] {
                    const Work& wk = work[static_cast<std::size_t>(w)];
                    if (!wk.lattice) return;
                    const CellData& cd = m.cells[static_cast<std::size_t>(wk.slot)];
                    i64 nn = 0;
                    const i32* occ = ix.occurrences(cd.cell, nn);
                    clear[static_cast<std::size_t>(w)] =
                        parent_keeps_lattice(ix, cd, reach, occ[wk.lo], orient[static_cast<std::size_t>(w)]) ? 1 : 0;
                });
            }
            sink.rethrow();
            auto group_of = [&](std::size_t w) {
                const CellData& cd = m.cells[static_cast<std::size_t>(work[w].slot)];
                i64 nn = 0;
                const i32* occ = ix.occurrences(cd.cell, nn);
                const i32 place = ix.nodes()[static_cast<std::size_t>(occ[work[w].lo])].place;
                return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(place)) << 3) |
                       static_cast<std::uint64_t>(orient[w]);
            };
            std::unordered_map<std::uint64_t, std::size_t> first;
            for (std::size_t w = 0; w < work.size(); ++w) {
                if (!clear[w]) continue;
                auto got = first.emplace(group_of(w), w);
                if (!got.second && work[w].lo < work[got.first->second].lo) got.first->second = w;
            }
            for (std::size_t w = 0; w < work.size(); ++w) {
                if (!clear[w]) continue;
                const std::size_t rep = first[group_of(w)];
                if (rep != w) share[w] = static_cast<i64>(rep);
            }
        }
        debug_line("instance pass: parents tested", now() - t0);
        // the big / keyhole near partners' tables, built once each when met
        PartnerRows partner_rows;
        if (opt_.partners) partner_rows.prepare(ix.layer(kS));
        // per work item: the distinct contexts it met, and its local ids (0 = nothing foreign)
        std::vector<std::vector<Ctx>> wctx(work.size());
        std::vector<std::vector<i32>> wocc(work.size());
        // a keying slot only for the lattice items keyed here (not those that
        // share another's, nor node ranges): 4 B a work item for the slot
        // number, 64 B a keyed lattice item for the slot
        std::vector<i32> lat_slot(work.size(), -1);
        i32 keyed_lattices = 0;
        for (std::size_t w = 0; w < work.size(); ++w) {
            if (work[w].lattice && share[w] < 0) lat_slot[w] = keyed_lattices++;
        }
        std::vector<CellData::LatticeKeying> wlat(static_cast<std::size_t>(keyed_lattices));
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
        for (i64 w = 0; w < nw; ++w) {
            sink.run([&] {
                const Work& wk = work[static_cast<std::size_t>(w)];
                if (share[static_cast<std::size_t>(w)] >= 0) return;  // another node's keying serves it
                const CellData& cd = m.cells[static_cast<std::size_t>(wk.slot)];
                i64 nn = 0;
                const i32* occ = ix.occurrences(cd.cell, nn);
                Keyer key(ix, cd, m.big, partner_rows, reach, opt_.partners, opt_.cut_partners,
                          wctx[static_cast<std::size_t>(w)]);
                if (wk.lattice) {
                    lattice_pass(ix, cd, reach, occ[wk.lo], key,
                                 wlat[static_cast<std::size_t>(lat_slot[static_cast<std::size_t>(w)])]);
                    return;
                }
                auto& out_occ = wocc[static_cast<std::size_t>(w)];
                out_occ.assign(static_cast<std::size_t>(wk.hi - wk.lo), 0);
                for (i64 o = wk.lo; o < wk.hi; ++o) {
                    if (!ix.lattice(occ[o])) out_occ[static_cast<std::size_t>(o - wk.lo)] = key(occ[o], 0);
                }
            });
        }
        sink.rethrow();
        partner_rows.release();
        debug_line("contexts keyed", now() - t0);
        // merge per cell -- the node ranges by position, then the lattices by
        // position -- so the ids do not depend on the schedule
        std::vector<std::vector<std::size_t>> by_cell(m.cells.size());
        for (std::size_t w = 0; w < work.size(); ++w) by_cell[static_cast<std::size_t>(work[w].slot)].push_back(w);
        const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
        for (i64 k = 0; k < nc; ++k) {
            sink.run([&] {
                CellData& cd = m.cells[static_cast<std::size_t>(k)];
                auto& ws = by_cell[static_cast<std::size_t>(k)];
                std::sort(ws.begin(), ws.end(), [&](std::size_t a, std::size_t b) {
                    return std::make_pair(work[a].lattice, work[a].lo) < std::make_pair(work[b].lattice, work[b].lo);
                });
                std::unordered_map<std::uint64_t, std::vector<i32>> seen;
                std::unordered_map<std::size_t, std::size_t> lat_of;  // work item -> its cd.lat entry
                for (std::size_t w : ws) {
                    if (share[w] >= 0) {
                        // the instance pass: the keying node precedes (it is
                        // the first of its group by position) and is mapped;
                        // this node reads its keying, no copy
                        const i32 keying = cd.lat[lat_of.at(static_cast<std::size_t>(share[w]))].keying;
                        cd.occ_ctx[static_cast<std::size_t>(work[w].lo)] = -1;
                        cd.lat.push_back(CellData::Lattice{work[w].lo, keying, true});
                        continue;
                    }
                    auto& lc = wctx[w];
                    std::vector<i32> map(lc.size() + 1, 0);  // local id + 1 -> global id
                    for (std::size_t j = 0; j < lc.size(); ++j) {
                        auto& bucket = seen[lc[j].hash];
                        i32 id = -1;
                        for (i32 cand : bucket) {
                            if (cd.ctx[static_cast<std::size_t>(cand)].items == lc[j].items) {
                                id = cand;
                                break;
                            }
                        }
                        if (id < 0) {
                            id = static_cast<i32>(cd.ctx.size());
                            bucket.push_back(id);
                            cd.ctx.push_back(std::move(lc[j]));
                        }
                        map[j + 1] = id;
                    }
                    const Work& wk = work[w];
                    if (wk.lattice) {
                        CellData::LatticeKeying K = std::move(wlat[static_cast<std::size_t>(lat_slot[w])]);
                        for (auto& c : K.classes) c.second = map[static_cast<std::size_t>(c.second)];
                        for (auto& t : K.touched) t.second = map[static_cast<std::size_t>(t.second)];
                        cd.occ_ctx[static_cast<std::size_t>(wk.lo)] = -1;
                        lat_of[w] = cd.lat.size();
                        cd.lat.push_back(CellData::Lattice{wk.lo, static_cast<i32>(cd.keyings.size()), false});
                        cd.keyings.push_back(std::move(K));
                    } else {
                        i64 nn = 0;
                        const i32* occ = ix.occurrences(cd.cell, nn);
                        for (i64 o = wk.lo; o < wk.hi; ++o) {
                            if (ix.lattice(occ[o])) continue;
                            cd.occ_ctx[static_cast<std::size_t>(o)] = map[static_cast<std::size_t>(wocc[w][static_cast<std::size_t>(o - wk.lo)])];
                        }
                    }
                    std::vector<Ctx>().swap(lc);
                    std::vector<i32>().swap(wocc[w]);
                }
            });
        }
        sink.rethrow();
    }
    // every member of every node counted against its context
    for (CellData& cd : m.cells) {
        for (auto& cx : cd.ctx) cx.occurrences = 0;
        i64 nn = 0;
        const i32* occ = ix.occurrences(cd.cell, nn);
        std::size_t li = 0;
        for (i64 o = 0; o < nn; ++o) {
            const i32 id = cd.occ_ctx[static_cast<std::size_t>(o)];
            if (id >= 0) {
                cd.ctx[static_cast<std::size_t>(id)].occurrences += ix.node_members(occ[o]);
                continue;
            }
            const CellData::LatticeKeying& L = cd.keyings[static_cast<std::size_t>(cd.lat[li++].keying)];
            const Placement& pl = ix.placement(ix.nodes()[static_cast<std::size_t>(occ[o])].place);
            for (i64 mm = 0; mm < pl.members(); ++mm) cd.ctx[static_cast<std::size_t>(member_ctx(L, pl, mm))].occurrences += 1;
        }
    }
    stats_.nodes = ix.occurrence_count();
    for (CellData& cd : m.cells) {
        i64 nn = 0;
        const i32* occ = ix.occurrences(cd.cell, nn);
        for (const CellData::Lattice& L : cd.lat) {
            stats_.lattices += 1;
            stats_.lattice_members += ix.node_members(occ[L.pos]);
            if (L.shared) {
                stats_.lattice_shared += 1;
            } else {
                const CellData::LatticeKeying& K = cd.keyings[static_cast<std::size_t>(L.keying)];
                stats_.lattice_keyed += static_cast<i64>(K.classes.size() + K.touched.size());
            }
        }
        stats_.contexts += static_cast<i64>(cd.ctx.size()) - 1;
        stats_.empty_occurrences += cd.ctx[0].occurrences;
        stats_.crossing_local += cd.crossing;
        stats_.twins_local += cd.twins;
        stats_.near_local += static_cast<i64>(cd.near.size());
        for (std::size_t k = 1; k < cd.ctx.size(); ++k) {
            for (i32 c : cd.ctx[k].comps) stats_.band_shapes += static_cast<i64>(cd.members[static_cast<std::size_t>(c)].size());
            // items sort by layer: the foreign subject shapes come first
            bool crossing = false, twin = false;
            for (const Item& it : cd.ctx[k].items) {
                if (it.layer != kS) break;
                if (it.rank == kNear) continue;  // a partner, not part of the merge
                (it.rank == 0 ? crossing : twin) = true;
                if (it.rank == 3) cd.ctx[k].tie = true;
            }
            if (cd.ctx[k].tie) stats_.tie_contexts += 1;
            if (crossing) {
                stats_.crossing_contexts += 1;
                stats_.crossing_occurrences += cd.ctx[k].occurrences;
            }
            if (twin) {
                stats_.twin_contexts += 1;
                stats_.twin_occurrences += cd.ctx[k].occurrences;
            }
        }
        stats_.silent_occurrences += find_silent(ix, cd);
    }
    stats_.t_contexts = now() - t0;
    (void)il;
    if (debug_on()) {
        std::fprintf(stderr,
                     "[hier] cells %lld occurrences %lld contexts %lld empty %lld own %lld band %lld flat %lld | "
                     "nodes %lld lattices %lld members %lld keyed %lld shared %lld | crossing local %lld contexts %lld "
                     "occurrences %lld | twins local %lld contexts %lld occurrences %lld | "
                     "index %.3f local %.3f contexts %.3f s\n",
                     static_cast<long long>(stats_.cells), static_cast<long long>(stats_.occurrences),
                     static_cast<long long>(stats_.contexts), static_cast<long long>(stats_.empty_occurrences),
                     static_cast<long long>(stats_.own_shapes), static_cast<long long>(stats_.band_shapes),
                     static_cast<long long>(stats_.flat_shapes), static_cast<long long>(stats_.nodes),
                     static_cast<long long>(stats_.lattices), static_cast<long long>(stats_.lattice_members),
                     static_cast<long long>(stats_.lattice_keyed), static_cast<long long>(stats_.lattice_shared),
                     static_cast<long long>(stats_.crossing_local),
                     static_cast<long long>(stats_.crossing_contexts),
                     static_cast<long long>(stats_.crossing_occurrences), static_cast<long long>(stats_.twins_local),
                     static_cast<long long>(stats_.twin_contexts), static_cast<long long>(stats_.twin_occurrences),
                     stats_.t_index, stats_.t_local,
                     stats_.t_contexts);
        if (!exact()) debug_crossings(m.cells);
    }
    // EVERY QUERY HAS RUN: the cells' own data and their contexts are all the
    // compute reads, and the occurrence tree all the emission does. The rest
    // goes now, and the heap is handed back, before the compute's own peak.
    m.index->release_queries();
    m.big.release();
    malloc_trim(0);
    debug_line("released the query structures", 0.0);
}

TwoLayer::~TwoLayer() = default;

// ---------------------------------------------------------------- compute

namespace {

// One problem: a cell and a context (0 = the core: every component, no
// foreign geometry; k >= 1: the components context k reaches, with its
// foreign geometry). Both operations are answered from one gathering.
// Where one problem's time went (DAVINCI_HIER_DEBUG only): seconds per phase and
// the sizes that drive them.
struct ProblemCost {
    double merge = 0.0, enclosed = 0.0, not_part = 0.0;
    std::size_t comps = 0, foreign_subjects = 0, pieces = 0, rect_pieces = 0, metal = 0;
};

void solve(const CellData& cd, std::size_t k, bool want_enclosed, bool want_not, checks::CompareOp op,
           const checks::CheckOptions& o, Results& enc, Results& nots, ProblemCost* cost = nullptr) {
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

// The flat markers of one cell: each occurrence emits its context's
// answer, placed. `which` 0 = enclosed (or space) pairs, 1 = not rings.
struct Emitted {
    std::vector<i64> a;  // pairs (8 per) or x
    std::vector<i64> b;  // y
    std::vector<i64> s;  // sizes
};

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

// Walk every occurrence of one cell that answers operation `which` (0
// enclosed, 1 not): per context, the list of each component's answer (the
// context's own where it recomputed the component, the core's otherwise),
// leaving out the components a preceding twin answers; then every
// occurrence the context stands for, array members one by one, skipping
// silent tie members. `visit(k, list, o, mm)` gets the context, its
// non-empty list, the occurrence's index among the cell's and the member.
// Emission and the answer's size (`count_cell`) share this walk, so the
// count is the emission's row for row. O(occurrences + components per
// context); nothing is placed here.
template <class Visit>
void for_each_answer(const Index& ix, const CellData& cd, int which, Visit&& visit) {
    const std::vector<Results>& res = cd.res[which];
    // per context: the answer of every component, its own or the core's
    const std::size_t nk = cd.ctx.size();
    std::vector<std::vector<const Result*>> lists(nk);
    bool any = false;
    for (std::size_t k = 0; k < nk; ++k) {
        const Results& core = res[0];
        const Results& mine = res[k];
        const std::vector<i32>& reached = cd.ctx[k].comps;
        const std::vector<i32>& skip = cd.ctx[k].skip;
        // a component a preceding twin answers is emitted there, not here
        auto skipped = [&](i32 c) {
            return std::binary_search(cd.core_skip.begin(), cd.core_skip.end(), c) ||
                   std::binary_search(skip.begin(), skip.end(), c);
        };
        for (const auto& [c, r] : core) {
            if (k != 0 && std::binary_search(reached.begin(), reached.end(), c)) continue;
            if (!skipped(c)) lists[k].push_back(&r);
        }
        if (k != 0) {
            for (const auto& [c, r] : mine) {
                if (!skipped(c)) lists[k].push_back(&r);
            }
        }
        any = any || !lists[k].empty();
    }
    if (!any) return;
    i64 nocc = 0;
    const i32* occ = ix.occurrences(cd.cell, nocc);
    std::size_t li = 0;
    for (i64 o = 0; o < nocc; ++o) {
        const i32 id = cd.occ_ctx[static_cast<std::size_t>(o)];
        const CellData::LatticeKeying* L = id >= 0 ? nullptr : &cd.keyings[static_cast<std::size_t>(cd.lat[li++].keying)];
        if (id >= 0 && lists[static_cast<std::size_t>(id)].empty()) continue;
        const Placement* pl = L == nullptr ? nullptr : &ix.placement(ix.nodes()[static_cast<std::size_t>(occ[o])].place);
        const i64 members = ix.node_members(occ[o]);
        for (i64 mm = 0; mm < members; ++mm) {
            const i32 k = L == nullptr ? id : member_ctx(*L, *pl, mm);
            const auto& list = lists[static_cast<std::size_t>(k)];
            if (list.empty()) continue;
            // a coincident placement that is not its group's first: the first answers
            if (cd.ctx[static_cast<std::size_t>(k)].tie &&
                std::binary_search(cd.silent.begin(), cd.silent.end(), std::make_pair(o, mm))) {
                continue;
            }
            visit(static_cast<std::size_t>(k), list, o, mm);
        }
    }
}

// Emit one cell's answers of operation `which` for every occurrence of the
// cell, in the top frame: each answering occurrence's list placed by its
// transform (`for_each_answer` says which occurrences and lists).
void emit_cell(const Index& ix, const CellData& cd, int which, Emitted& out) {
    i64 nocc = 0;
    const i32* occ = ix.occurrences(cd.cell, nocc);
    std::vector<Step> steps;
    for_each_answer(ix, cd, which, [&](std::size_t, const std::vector<const Result*>& list, i64 o, i64 mm) {
        Trans t;
        ix.path(occ[o], steps, t, mm);
        emit_placed(list, t, which, out);
    });
}

// The rows `emit_cell` would write for one cell's `not` answers: the rings
// of each answering occurrence's list, each list counted once per context.
// O(occurrences + components), no vertex touched.
i64 count_cell(const Index& ix, const CellData& cd) {
    std::vector<i64> rings(cd.ctx.size(), -1);
    i64 total = 0;
    for_each_answer(ix, cd, 1, [&](std::size_t k, const std::vector<const Result*>& list, i64, i64) {
        if (rings[k] < 0) {
            rings[k] = 0;
            for (const Result* r : list) rings[k] += static_cast<i64>(r->sizes.size());
        }
        total += rings[k];
    });
    return total;
}

}  // namespace

// The orientation codes (0..7) the occurrences of cell `cd` are placed in, as a bit set
// (bit k: code k). Members of an array share their placement's orientation, so the first
// member stands for all. O(occurrences x depth).
static unsigned placement_orientations(const Index& ix, const CellData& cd) {
    i64 nocc = 0;
    const i32* occ = ix.occurrences(cd.cell, nocc);
    std::vector<Step> steps;
    unsigned codes = 0;
    for (i64 o = 0; o < nocc; ++o) {
        Trans t;
        ix.path(occ[o], steps, t, 0);
        codes |= 1u << t.code;
    }
    return codes;
}

// The check options of one cell's space problem: an order frame per orientation in
// `codes` (the linear part of each placement), so the kernel decides an order-dependent
// shield verdict in the top frame -- or refuses it when the orientations disagree.
static checks::CheckOptions framed_options(const checks::CheckOptions& o, unsigned codes) {
    checks::CheckOptions framed = o;
    framed.order_frame_count = 0;
    for (int code = 0; code < 8; ++code) {
        if ((codes >> code & 1u) == 0) continue;
        Trans t;
        t.code = code;
        i64 a = 0, b = 0, c = 0, d = 0;
        t.apply(1, 0, a, c);  // the image of the x axis: the map's first column
        t.apply(0, 1, b, d);
        int* m = framed.order_frames[framed.order_frame_count++];
        m[0] = static_cast<int>(a);
        m[1] = static_cast<int>(b);
        m[2] = static_cast<int>(c);
        m[3] = static_cast<int>(d);
    }
    if (framed.order_frame_count == 0) framed.order_frame_count = 1;  // no occurrence: the identity
    return framed;
}

// Every (cell, context) problem, heaviest first, in parallel: `enclosed`
// and / or `not` from one gathering, or (`want_space`) the space form's
// pairs, held in the enclosed slot (`res[0]`) for the emission.
static void run_ops(TwoLayer::Impl& m, bool want_enclosed, bool want_not, checks::CompareOp op,
                    const checks::CheckOptions& o, bool want_space = false) {
    struct Prob {
        std::size_t cell;
        std::size_t k;
        std::size_t weight;
    };
    std::vector<Prob> probs;
    for (std::size_t c = 0; c < m.cells.size(); ++c) {
        CellData& cd = m.cells[c];
        if (want_enclosed || want_space) cd.res[0].assign(cd.ctx.size(), {});
        if (want_not) cd.res[1].assign(cd.ctx.size(), {});
        for (std::size_t k = 0; k < cd.ctx.size(); ++k) {
            const std::size_t w = k == 0 ? cd.own.size() : cd.ctx[k].comps.size() + cd.ctx[k].items.size();
            probs.push_back(Prob{c, k, w});
        }
    }
    std::stable_sort(probs.begin(), probs.end(), [](const Prob& a, const Prob& b) { return a.weight > b.weight; });
    // the space form decides an order-dependent shield verdict in the top frame: per cell
    // the orientations its occurrences are placed in (frames for the kernel)
    std::vector<unsigned> orientation;
    if (want_space) {
        orientation.resize(m.cells.size());
        for (std::size_t c = 0; c < m.cells.size(); ++c) {
            orientation[c] = placement_orientations(*m.index, m.cells[c]);
        }
    }
    ErrorSink sink;
    const i64 np = static_cast<i64>(probs.size());
    const bool timed = debug_on();
    std::vector<ProblemCost> costs(timed ? probs.size() : 0);
    std::vector<double> seconds(timed ? probs.size() : 0, 0.0);
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
    for (i64 p = 0; p < np; ++p) {
        sink.run([&] {
            const Prob& pr = probs[static_cast<std::size_t>(p)];
            CellData& cd = m.cells[pr.cell];
            Results enc, nots;
            const double t_start = timed ? now() : 0.0;
            if (want_space) {
                solve_space(cd, pr.k, op, framed_options(o, orientation[pr.cell]), enc);
                cd.res[0][pr.k] = std::move(enc);
            } else {
                solve(cd, pr.k, want_enclosed, want_not, op, o, enc, nots,
                      timed ? &costs[static_cast<std::size_t>(p)] : nullptr);
                if (want_enclosed) cd.res[0][pr.k] = std::move(enc);
                if (want_not) cd.res[1][pr.k] = std::move(nots);
            }
            if (timed) seconds[static_cast<std::size_t>(p)] = now() - t_start;
        });
    }
    sink.rethrow();
    if (timed) {
        // the slowest problems, with what drives their cost
        std::vector<std::size_t> order(probs.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        const std::size_t shown = std::min<std::size_t>(order.size(), 8);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown), order.end(),
                          [&](std::size_t a, std::size_t b) { return seconds[a] > seconds[b]; });
        double total = 0.0;
        for (double s : seconds) total += s;
        std::fprintf(stderr, "[hier] problems %zu, summed %.3f s\n", probs.size(), total);
        for (std::size_t r = 0; r < shown; ++r) {
            const std::size_t p = order[r];
            const ProblemCost& c = costs[p];
            std::fprintf(stderr,
                         "[hier]   problem cell %zu ctx %zu weight %zu: %.3f s (merge %.3f enclosed %.3f not %.3f)"
                         " comps %zu foreign subjects %zu pieces %zu (rectangles read %zu) metal %zu\n",
                         probs[p].cell, probs[p].k, probs[p].weight, seconds[p], c.merge, c.enclosed, c.not_part,
                         c.comps, c.foreign_subjects, c.pieces, c.rect_pieces, c.metal);
        }
    }
    for (CellData& cd : m.cells) {
        if (want_enclosed || want_space) cd.have[0] = true;
        if (want_not) cd.have[1] = true;
    }
    malloc_trim(0);  // the problems' transients, freed across every thread's arena
}

static void emit_all(TwoLayer::Impl& m, int which, std::vector<i64>& a, std::vector<i64>& b,
                     std::vector<i64>& s) {
    std::vector<Emitted> per(m.cells.size());
    ErrorSink sink;
    const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
    for (i64 c = 0; c < nc; ++c) {
        sink.run([&] { emit_cell(*m.index, m.cells[static_cast<std::size_t>(c)], which, per[static_cast<std::size_t>(c)]); });
    }
    sink.rethrow();
    // concatenated in cell order, each part freed once appended (the
    // reserved answer's pages are touched only as written), so the answer is
    // held once plus one cell's part; a part that is the whole answer is
    // moved, not copied
    std::size_t na = 0, nb = 0, ns = 0;
    for (const auto& e : per) {
        na += e.a.size();
        nb += e.b.size();
        ns += e.s.size();
    }
    a.clear();
    b.clear();
    s.clear();
    auto join = [](std::vector<i64>& out, std::vector<i64>& part, std::size_t total) {
        if (part.size() == total) {
            out.swap(part);
        } else {
            if (out.capacity() < total) out.reserve(total);
            out.insert(out.end(), part.begin(), part.end());
        }
        std::vector<i64>().swap(part);
    };
    for (auto& e : per) {
        join(a, e.a, na);
        join(b, e.b, nb);
        join(s, e.s, ns);
    }
}

void TwoLayer::count_held() {
    stats_.held_enclosed = 0;
    stats_.held_not = 0;
    for (const CellData& cd : impl_->cells) {
        for (const Results& r : cd.res[0]) stats_.held_enclosed += static_cast<i64>(r.size());
        for (const Results& r : cd.res[1]) stats_.held_not += static_cast<i64>(r.size());
    }
}

void TwoLayer::release(int which) {
    for (CellData& cd : impl_->cells) {
        std::vector<Results>().swap(cd.res[which]);
        cd.have[which] = false;
    }
    count_held();
}

void TwoLayer::enclosed(checks::CompareOp op, checks::CheckOptions o, std::vector<i64>& first,
                        std::vector<i64>& second) {
    const double d = op == checks::CompareOp::Le ? o.rule_dbu + o.one_dbu : o.rule_dbu;
    if (d > static_cast<double>(opt_.reach)) {
        throw std::invalid_argument("hier: an enclosed distance beyond the context reach");
    }
    if (!exact()) throw std::logic_error(kCrossing);
    if (opt_.partners) throw std::logic_error("hier: enclosed asked of a pass built for space");
    // enclosed: the subject's edge faces empty space, the intruder's edge
    // faces material, and the two belong to different polygons
    o.subject_faces = checks::FacingSide::Empty;
    o.partner_faces = checks::FacingSide::Material;
    o.different_polygons = true;
    o.pool = checks::POOL_TWO_LAYER;
    // one thread per problem: the problems themselves run in parallel, so
    // no check spreads its own work (no thread team for a big subject)
    o.threads = 1;
    o.split_big_subjects = false;
    o.return_source_ids = true;
    o.debug = false;
    Impl& m = *impl_;
    double t0 = now();
    // the not of the same subject shapes comes from the same gathering
    const bool with_not = m.cells.empty() || !m.cells.front().have[1];
    run_ops(m, true, with_not, op, o);
    debug_line("compute (enclosed + not)", now() - t0);
    std::vector<i64> pairs, unused_b, unused_s;
    emit_all(m, 0, pairs, unused_b, unused_s);
    release(0);
    const std::size_t n = pairs.size() / 8;
    first.resize(4 * n);
    second.resize(4 * n);
    for (std::size_t r = 0; r < n; ++r) {
        std::copy(pairs.begin() + static_cast<std::ptrdiff_t>(8 * r), pairs.begin() + static_cast<std::ptrdiff_t>(8 * r + 4),
                  first.begin() + static_cast<std::ptrdiff_t>(4 * r));
        std::copy(pairs.begin() + static_cast<std::ptrdiff_t>(8 * r + 4), pairs.begin() + static_cast<std::ptrdiff_t>(8 * r + 8),
                  second.begin() + static_cast<std::ptrdiff_t>(4 * r));
    }
    stats_.t_enclosed = now() - t0;
    if (debug_on()) std::fprintf(stderr, "[hier] enclosed %zu pairs %.3f s rss %.0f MB\n", n, stats_.t_enclosed, rss_mb());
}

void TwoLayer::space(checks::CompareOp op, checks::CheckOptions o, std::vector<i64>& first,
                     std::vector<i64>& second) {
    if (!opt_.partners) throw std::logic_error("hier: space asked of a pass built without partners");
    const double d = op == checks::CompareOp::Le ? o.rule_dbu + o.one_dbu : o.rule_dbu;
    if (d > static_cast<double>(opt_.reach)) {
        throw std::invalid_argument("hier: a space distance beyond the context reach");
    }
    if (!exact()) throw std::logic_error(kCrossing);
    if (opt_.cut_partners && (o.whole_edges || o.min_proj_dbu > 0 || o.max_proj_dbu >= 0)) {
        throw std::invalid_argument("hier: a whole-edge space check on a pass whose partners are cut");
    }
    // space: two edges facing each other across empty space, of one
    // polygon or of two; the self pool of each problem's polygons
    o.subject_faces = checks::FacingSide::Empty;
    o.partner_faces = checks::FacingSide::Empty;
    o.different_polygons = false;
    o.pool = checks::POOL_SELF;
    o.threads = 1;
    o.split_big_subjects = false;
    o.return_source_ids = true;
    o.debug = false;
    Impl& m = *impl_;
    const double t0 = now();
    o.lane_layers = {m.lane_identity, m.lane_identity};
    run_ops(m, false, false, op, o, true);
    debug_line("compute (space)", now() - t0);
    std::vector<i64> pairs, unused_b, unused_s;
    emit_all(m, 0, pairs, unused_b, unused_s);
    release(0);
    // EACH PAIR ONCE: its two edges ordered in place, then an ORDER of the
    // rows sorted and the repeats skipped (a pair of two occurrences' shapes
    // is found from both, a twin's from each copy). Held at the peak: the
    // found rows (64 B each), their order (4 B each, 8 past 2^32 rows) and
    // the answer (64 B per distinct pair) -- no second copy of the rows.
    const std::size_t found = pairs.size() / 8;
    for (std::size_t r = 0; r < found; ++r) {
        i64* p = pairs.data() + 8 * r;
        if (!o.negative && std::lexicographical_compare(p + 4, p + 8, p, p + 4)) std::swap_ranges(p, p + 4, p + 4);
    }
    auto less = [&](std::size_t a, std::size_t b) {
        const i64* pa = pairs.data() + 8 * a;
        const i64* pb = pairs.data() + 8 * b;
        return std::lexicographical_compare(pa, pa + 8, pb, pb + 8);
    };
    auto same = [&](std::size_t a, std::size_t b) {
        return std::equal(pairs.data() + 8 * a, pairs.data() + 8 * a + 8, pairs.data() + 8 * b);
    };
    auto answer = [&](auto& order) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), less);
        std::size_t distinct = 0;
        for (std::size_t k = 0; k < order.size(); ++k) distinct += (k == 0 || !same(order[k], order[k - 1])) ? 1 : 0;
        first.resize(4 * distinct);
        second.resize(4 * distinct);
        std::size_t w = 0;
        for (std::size_t k = 0; k < order.size(); ++k) {
            if (k > 0 && same(order[k], order[k - 1])) continue;
            const i64* p = pairs.data() + 8 * static_cast<std::size_t>(order[k]);
            std::copy(p, p + 4, first.begin() + static_cast<std::ptrdiff_t>(4 * w));
            std::copy(p + 4, p + 8, second.begin() + static_cast<std::ptrdiff_t>(4 * w));
            ++w;
        }
        return distinct;
    };
    std::size_t distinct = 0;
    if (found <= std::numeric_limits<std::uint32_t>::max()) {
        std::vector<std::uint32_t> order(found);
        distinct = answer(order);
    } else {
        std::vector<std::uint64_t> order(found);
        distinct = answer(order);
    }
    std::vector<i64>().swap(pairs);
    stats_.space_duplicates = static_cast<i64>(found - distinct);
    stats_.t_space = now() - t0;
    if (debug_on()) {
        std::fprintf(stderr, "[hier] space %zu pairs (%lld repeats) %.3f s rss %.0f MB\n", distinct,
                     static_cast<long long>(stats_.space_duplicates), stats_.t_space, rss_mb());
    }
}

// The rows `not_` would answer, flat, without emitting them: the not is
// computed per cell and context if it is not held yet, and kept for the
// `not_` that may follow (freed there, or with the pass). Lets a caller
// refuse an answer that would be far larger flat than the subject's stored
// rows before a vertex of it is written. O(occurrences + components).
i64 TwoLayer::not_rows() {
    if (!exact()) throw std::logic_error(kCrossing);
    Impl& m = *impl_;
    const bool have = !m.cells.empty() && m.cells.front().have[1];
    if (!have) run_ops(m, false, true, checks::CompareOp::Lt, checks::CheckOptions{});
    count_held();
    std::vector<i64> per(m.cells.size(), 0);
    ErrorSink sink;
    const i64 nc = static_cast<i64>(m.cells.size());
#pragma omp parallel for num_threads(m.threads) schedule(dynamic, 1)
    for (i64 c = 0; c < nc; ++c) {
        sink.run([&] { per[static_cast<std::size_t>(c)] = count_cell(*m.index, m.cells[static_cast<std::size_t>(c)]); });
    }
    sink.rethrow();
    i64 total = 0;
    for (i64 n : per) total += n;
    return total;
}

void TwoLayer::not_(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes) {
    if (!exact()) throw std::logic_error(kCrossing);
    Impl& m = *impl_;
    double t0 = now();
    const bool have = !m.cells.empty() && m.cells.front().have[1];
    if (!have) run_ops(m, false, true, checks::CompareOp::Lt, checks::CheckOptions{});
    emit_all(m, 1, x, y, sizes);
    release(1);
    stats_.t_not = now() - t0;
    if (debug_on()) std::fprintf(stderr, "[hier] not %zu rings %.3f s rss %.0f MB\n", sizes.size(), stats_.t_not, rss_mb());
}

}  // namespace davinci::hier
