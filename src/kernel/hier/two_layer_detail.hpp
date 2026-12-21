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

// What the parts of two_layer.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: two_layer.cpp, two_layer_build.cpp, two_layer_solve.cpp, two_layer_run.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "hier/two_layer.hpp"
#include "hier/operand.hpp"
#include "hier/command_columns.hpp"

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

namespace two_layer_detail {}
using namespace two_layer_detail;

namespace two_layer_detail {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;

constexpr int kS = 0;  // subject layer in the index
constexpr int kI = 1;  // intruder layer
constexpr i64 kChunk = 2048;  // occurrences per context work item
constexpr const char* kCrossing = "hier: a subject cluster crosses an occurrence boundary";
constexpr int kNear = 4;  // Item::rank of a near partner (the space form)

// Seconds on the steady clock, for the phase times in the stats.
inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The thread count asked for, or OpenMP's default for 0 (or less).
inline int resolve_threads(int t) { return t > 0 ? t : omp_get_max_threads(); }

// Whether DAVINCI_HIER_DEBUG asks for phase lines on stderr (set, not "0").
inline bool debug_on() {
    const char* v = std::getenv("DAVINCI_HIER_DEBUG");
    return v != nullptr && *v != '\0' && *v != '0';
}

// Resident set of the process in MB (debug lines only).
inline double rss_mb() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) return 0.0;
    long pages = 0, resident = 0;
    const int got = std::fscanf(f, "%ld %ld", &pages, &resident);
    std::fclose(f);
    return got == 2 ? static_cast<double>(resident) * 4096.0 / 1048576.0 : 0.0;
}

// One phase line (name, seconds, resident set) when debug_on().
inline void debug_line(const char* what, double seconds) {
    if (debug_on()) std::fprintf(stderr, "[hier] %s %.3f s rss %.0f MB\n", what, seconds, rss_mb());
}

inline std::uint64_t splitmix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline std::uint64_t mix(std::uint64_t h, i64 v) { return splitmix(h ^ static_cast<std::uint64_t>(v)); }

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
inline Path64 row_path(const LayerIndex& li, i32 row, const Trans& t) {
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

inline Path64 box_path(const Box& b) {
    return Path64{Point64(b.x0, b.y0), Point64(b.x1, b.y0), Point64(b.x1, b.y1), Point64(b.x0, b.y1)};
}

// Rotated so the smallest point comes first (the path is counter-clockwise).
inline void canonical(Path64& p) {
    if (p.empty()) return;
    std::size_t best = 0;
    for (std::size_t k = 1; k < p.size(); ++k) {
        if (p[k].x < p[best].x || (p[k].x == p[best].x && p[k].y < p[best].y)) best = k;
    }
    std::rotate(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(best), p.end());
}

// The closed bounding box of a path's vertices; O(vertices).
inline Box path_box(const Path64& p) {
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
inline bool revisits(const Path64& p) {
    if (p.size() <= 4) return false;
    Path64 q = p;
    std::sort(q.begin(), q.end(), [](const Point64& a, const Point64& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    for (std::size_t k = 1; k < q.size(); ++k) {
        if (q[k] == q[k - 1]) return true;
    }
    return false;
}

Paths64 intersect_with_box(const Path64& ring, const Box& c);

Paths64 clip_to(const Path64& p, const Box& c);

// Whether clipping to box `c` would cut the edge a-b at a point OFF the dbu
// grid: the edge is sloped and one of the box's four border lines crosses
// it strictly between its ends at a non-integer point that lies on (or
// within 1 dbu of) that border. Cut there and rounded, the piece kept would
// run on a different line -- up to half a dbu off -- and a check would
// report its parts 1 dbu off, or split. Horizontal and vertical edges are
// cut exactly, and so is a 45-degree edge by an integer line. O(1); the
// products are taken in 128 bits, exact for any 64-bit coordinates.
inline bool cut_off_grid(const Point64& a, const Point64& b, const Box& c) {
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
inline Box edge_box(const Point64& a, const Point64& b) {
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
inline Path64 placed(const Path64& p, const Trans& t) {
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

void append_merged_polys(geometry::LayerPolygons& merged, std::vector<Poly>& out);

std::vector<Poly> merge_paths(Paths64&& in);

// Edges (x1 y1 x2 y2) of the paths, davinci orientation (interior left).
inline void append_edges(const Paths64& paths, i32 id, std::vector<i64>& edges, std::vector<i32>& ids) {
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
inline bool is_rect(const Paths64& paths) {
    if (paths.size() != 1 || paths[0].size() != 4) return false;
    const Path64& p = paths[0];
    for (std::size_t k = 0; k < 4; ++k) {
        const auto& a = p[k];
        const auto& b = p[(k + 1) % 4];
        if ((a.x == b.x) == (a.y == b.y)) return false;
    }
    return true;
}

void append_rings(std::vector<Poly>&& polys, std::vector<i64>& x, std::vector<i64>& y,
                  std::vector<i64>& sizes);

struct PartnerRow {
    struct Run {
        std::uint32_t path = 0, first = 0, count = 0;  // edges first .. first + count - 1 of paths[path]
        Box box;                                       // their closed box
    };
    Paths64 paths;
    std::vector<Run> runs;
};

PartnerRow partner_row(const LayerIndex& li, i32 row);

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
inline void cut_to(i64& x1, i64& y1, i64& x2, i64& y2, const Box& c) {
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

inline std::uint64_t hash_items(const std::vector<Item>& items) {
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
inline int occurrence_order(i32 cell_a, const Trans& a, i32 cell_b, const Trans& b) {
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
inline std::uint64_t class_key(const Placement& pl, i64 kc, i64 kr, i64 m) {
    const i64 c = m / pl.rows, r = m % pl.rows;
    auto cap = [](i64 v, i64 k) { return static_cast<std::uint64_t>(v < k ? v : k); };
    return cap(c, kc) | (cap(pl.cols - 1 - c, kc) << 16) | (cap(r, kr) << 32) | (cap(pl.rows - 1 - r, kr) << 48);
}

// The context of member m of a lattice node, read from the node's keying.
inline i32 member_ctx(const CellData::LatticeKeying& L, const Placement& pl, i64 m) {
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

bool parent_keeps_lattice(const Index& ix, const CellData& cd, i64 reach, i32 node, int& orient);

void lattice_pass(const Index& ix, const CellData& cd, i64 reach, i32 node, Keyer& key, CellData::LatticeKeying& out);

i64 find_silent(const Index& ix, CellData& cd);

void debug_crossings(const std::vector<CellData>& cells);

}  // namespace two_layer_detail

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

namespace two_layer_detail {

// ---------------------------------------------------------------- compute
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
           const checks::CheckOptions& o, Results& enc, Results& nots, ProblemCost* cost = nullptr);

void solve_space(const CellData& cd, std::size_t k, checks::CompareOp op, const checks::CheckOptions& o,
                 Results& out);

// The flat markers of one cell: each occurrence emits its context's
// answer, placed. `which` 0 = enclosed (or space) pairs, 1 = not rings.
struct Emitted {
    std::vector<i64> a;  // pairs (8 per) or x
    std::vector<i64> b;  // y
    std::vector<i64> s;  // sizes
};

void emit_placed(const std::vector<const Result*>& list, const Trans& t, int which, Emitted& out);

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
inline void emit_cell(const Index& ix, const CellData& cd, int which, Emitted& out) {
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
inline i64 count_cell(const Index& ix, const CellData& cd) {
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

}  // namespace two_layer_detail

}  // namespace davinci::hier
