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

#include "hier/audit_columns.hpp"
#include "port/geom/geometry_columns.hpp"
#include "port/p8/preparation.hpp"
#include "operations/corner_operation.hpp"

#include <clipper2/clipper.h>

#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <limits>
#include <mutex>
#include <utility>

namespace davinci::hier {

namespace {

constexpr i64 kSaturated = std::numeric_limits<i64>::max();

// a + b and a * b for non-negative counts, held at 2^63 - 1 instead of
// wrapping (a flat count past 63 bits only has to compare as "huge").
i64 saturating_add(i64 a, i64 b) { return a > kSaturated - b ? kSaturated : a + b; }
i64 saturating_mul(i64 a, i64 b) {
    if (a == 0 || b == 0) return 0;
    return a > kSaturated / b ? kSaturated : a * b;
}

// The most member offsets one array may need searched before the audit
// gives up on it (counted as a crossing: the caller keeps its flat route).
// An array whose members overlap that much is not a cut layer's.
constexpr i64 kMaxLatticeOffsets = i64{1} << 16;

// Whether two placement records place the same child the same way: every
// member of one lands exactly on a member of the other, so the pair holds
// only twins. O(1).
bool same_record(const Placement& a, const Placement& b) {
    return a.child == b.child && a.code == b.code && a.dx == b.dx && a.dy == b.dy && a.cols == b.cols &&
           a.rows == b.rows && a.cx == b.cx && a.cy == b.cy && a.rx == b.rx && a.ry == b.ry;
}

// Whether two placement records put their members on one lattice the same
// way (the children may differ): member i of one and member j of the other
// meet as members i + k and j + k do. O(1).
bool same_lattice(const Placement& a, const Placement& b) {
    return a.code == b.code && a.dx == b.dx && a.dy == b.dy && a.cols == b.cols && a.rows == b.rows &&
           a.cx == b.cx && a.cy == b.cy && a.rx == b.rx && a.ry == b.ry;
}

// Twice the signed area of a row (the shoelace sum), exact in 128 bits.
__int128 doubled_area(const LayerIndex& li, i64 row) {
    const i64 v0 = li.voff[static_cast<std::size_t>(row)];
    const i64 v1 = li.voff[static_cast<std::size_t>(row) + 1];
    __int128 sum = 0;
    for (i64 v = v0; v < v1; ++v) {
        const i64 w = v + 1 < v1 ? v + 1 : v0;
        sum += static_cast<__int128>(li.vx(v)) * li.vy(w) - static_cast<__int128>(li.vx(w)) * li.vy(v);
    }
    return sum;
}

// The most vertices a polygon that is not a rectangle may have for the
// audit to prove it simple (pairwise edge test); a bigger one ends the audit.
constexpr i64 kMaxPlainVertices = 64;

// The sign of the cross product (b - a) x (c - a): which side of the line
// a -> b the point c lies on (0: on it). Exact in 128 bits.
int turn(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
    const __int128 v = static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax);
    return v > 0 ? 1 : (v < 0 ? -1 : 0);
}

// Whether the closed segments p0 p1 and q0 q1 share a point.
bool segments_meet(i64 p0x, i64 p0y, i64 p1x, i64 p1y, i64 q0x, i64 q0y, i64 q1x, i64 q1y) {
    const int d1 = turn(q0x, q0y, q1x, q1y, p0x, p0y), d2 = turn(q0x, q0y, q1x, q1y, p1x, p1y);
    const int d3 = turn(p0x, p0y, p1x, p1y, q0x, q0y), d4 = turn(p0x, p0y, p1x, p1y, q1x, q1y);
    if (d1 * d2 < 0 && d3 * d4 < 0) return true;
    auto on = [](i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
        return std::min(ax, bx) <= cx && cx <= std::max(ax, bx) && std::min(ay, by) <= cy && cy <= std::max(ay, by);
    };
    return (d1 == 0 && on(q0x, q0y, q1x, q1y, p0x, p0y)) || (d2 == 0 && on(q0x, q0y, q1x, q1y, p1x, p1y)) ||
           (d3 == 0 && on(p0x, p0y, p1x, p1y, q0x, q0y)) || (d4 == 0 && on(p0x, p0y, p1x, p1y, q1x, q1y));
}

// Whether a ring of at most kMaxPlainVertices vertices is SIMPLE: no
// repeated consecutive vertex, no edge folding back on the one before it,
// and no two edges that are not neighbours sharing a point -- so the ring is
// one polygon without a self-touch, its own merged polygon. O(n^2).
bool simple_ring(const LayerIndex& li, i64 row) {
    const i64 v0 = li.voff[static_cast<std::size_t>(row)];
    const i64 n = li.voff[static_cast<std::size_t>(row) + 1] - v0;
    if (n < 3 || n > kMaxPlainVertices) return false;
    auto x = [&](i64 k) { return li.vx(v0 + (k % n)); };
    auto y = [&](i64 k) { return li.vy(v0 + (k % n)); };
    for (i64 i = 0; i < n; ++i) {
        if (x(i) == x(i + 1) && y(i) == y(i + 1)) return false;
        // a fold: the next edge runs back along this one
        if (turn(x(i), y(i), x(i + 1), y(i + 1), x(i + 2), y(i + 2)) == 0) {
            const __int128 dot = static_cast<__int128>(x(i + 1) - x(i)) * (x(i + 2) - x(i + 1)) +
                                 static_cast<__int128>(y(i + 1) - y(i)) * (y(i + 2) - y(i + 1));
            if (dot <= 0) return false;
        }
    }
    for (i64 i = 0; i < n; ++i) {
        for (i64 j = i + 2; j < n; ++j) {
            if (i == 0 && j == n - 1) continue;  // neighbours across the closing vertex
            if (segments_meet(x(i), y(i), x(i + 1), y(i + 1), x(j), y(j), x(j + 1), y(j + 1))) return false;
        }
    }
    return true;
}

// The most entries one thread's twin-pair list may hold (8 B each, so
// 128 MB); the audit refuses the layer when more than half of them are
// DISTINCT pairs, since a compaction must free room to go on.
constexpr std::size_t kMaxTwinPairs = std::size_t{1} << 24;

// The list length at which a thread first sorts its twin pairs and drops
// repeats (32 KB); later, whenever the list has doubled since.
constexpr std::size_t kFirstTwinCompaction = std::size_t{1} << 12;

// What one thread found: counts, the rows it saw in a crossing (one byte a
// row), and the pairs of distinct rows it saw as twins.
struct Tally {
    i64 item_pairs = 0;
    i64 ties = 0;
    i64 lattice_offsets = 0;
    i64 twins = 0;
    i64 crossings = 0;
    std::vector<std::uint8_t> crossed;
    std::vector<std::pair<i32, i32>> twin_pairs;
    std::size_t compact_at = kFirstTwinCompaction;

    // Record that rows a != b are twins, ONCE PER PAIR rather than once per
    // occurrence: two arrays of different cells on one lattice meet the same
    // two rows at every member. A repeat of the last pair is dropped at once
    // (members are met in turn); and the list is sorted and made unique
    // whenever it reaches `compact_at`, so it holds at most about twice the
    // distinct pairs. Returns false when the distinct pairs alone pass half
    // of kMaxTwinPairs (the layer is refused). Amortised O(log pairs) a call.
    bool add_twin(i32 a, i32 b) {
        const std::pair<i32, i32> pair = a < b ? std::make_pair(a, b) : std::make_pair(b, a);
        if (!twin_pairs.empty() && twin_pairs.back() == pair) return true;
        if (twin_pairs.size() >= compact_at) {
            std::sort(twin_pairs.begin(), twin_pairs.end());
            twin_pairs.erase(std::unique(twin_pairs.begin(), twin_pairs.end()), twin_pairs.end());
            if (twin_pairs.size() > kMaxTwinPairs / 2) return false;
            compact_at = std::min(std::max(kFirstTwinCompaction, 2 * twin_pairs.size()), kMaxTwinPairs);
        }
        twin_pairs.push_back(pair);
        return true;
    }
};

// The offsets k in [-(n - 1), n - 1] whose shift k * step lies in [lo, hi]:
// [k0, k1], empty when k0 > k1. A zero step shifts by nothing, so every k
// or none. O(1).
void offset_range(i64 lo, i64 hi, i64 step, i64 n, i64& k0, i64& k1) {
    k0 = -(n - 1);
    k1 = n - 1;
    if (step == 0) {
        if (lo > 0 || hi < 0) k0 = 1, k1 = 0;
        return;
    }
    if (step < 0) {
        std::swap(lo, hi);
        lo = -lo, hi = -hi, step = -step;
    }
    // ceil(lo / step) and floor(hi / step) for a positive step
    const i64 c = lo >= 0 ? (lo + step - 1) / step : -((-lo) / step);
    const i64 f = hi >= 0 ? hi / step : -((-hi + step - 1) / step);
    k0 = std::max(k0, c);
    k1 = std::min(k1, f);
}

// THE SEARCH OF ONE CELL: every pair of its items whose boxes touch,
// descended to the rows. Reads the index only (const, shared by every
// thread); writes its own tally and, on a refusal, the shared stop flag.
class CellSearch {
public:
    CellSearch(const Index& index, const std::uint8_t* kinds, std::atomic<bool>& stop, Tally& tally)
        : index_(index), rows_(index.layer(0)), kinds_(kinds), stop_(stop), tally_(tally) {}

    // Search cell `cell`: own rows against each other and against the
    // placements, placements against each other, each array against its
    // own members. Returns early once any thread has refused the layer.
    void run(i32 cell) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        index_layer_placements(cell);
        own_against_own(cell);
        const auto t1 = clock::now();
        own_against_placements(cell);
        const auto t2 = clock::now();
        placements_against_placements(cell);
        const auto t3 = clock::now();
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell) && !stopped(); ++p) {
            const Placement& pl = index_.placement(static_cast<i32>(p));
            if (pl.members() > 1) members_against_members(pl);
        }
        const auto t4 = clock::now();
        phase[0] = std::chrono::duration<double>(t1 - t0).count();
        phase[1] = std::chrono::duration<double>(t2 - t1).count();
        phase[2] = std::chrono::duration<double>(t3 - t2).count();
        phase[3] = std::chrono::duration<double>(t4 - t3).count();
    }

    // Seconds of the last run(), by phase: own rows pairwise, own rows against
    // placements, placements pairwise, array members (debug lines only).
    double phase[4] = {0, 0, 0, 0};

private:
    const Index& index_;
    const LayerIndex& rows_;
    const std::uint8_t* kinds_;
    std::atomic<bool>& stop_;
    Tally& tally_;

    // THE PLACEMENTS OF THE CURRENT CELL THAT CAN MEET A ROW: those whose
    // child subtree holds rows of the layer. No other placement takes part
    // in any pair (its members have no rows), so the searches below read
    // only these. When some placements have none, these get a box grid of
    // their own: a cell of standard cells holds hundreds of thousands of
    // placements without a via, and every query of the cell's whole grid
    // also scanned its wide boxes (fill and tap arrays) -- on a GF180
    // caravel (caravel_1800ff8e) the user block's via1 search took 186 s on
    // one thread, finding 1,276 pairs. Memory: 4 B a layer placement plus
    // its grid (the boxes are the index's own).
    std::vector<i32> layer_pl_;
    BoxGrid layer_grid_;
    bool own_grid_ = false;

    // Lists the current cell's layer placements and indexes them when they
    // are fewer than all of its placements. O(placements of the cell).
    void index_layer_placements(i32 cell) {
        layer_pl_.clear();
        const i64 begin = index_.placements_begin(cell), end = index_.placements_end(cell);
        for (i64 p = begin; p < end; ++p) {
            const Placement& pl = index_.placement(static_cast<i32>(p));
            if (!rows_.sub_bb[static_cast<std::size_t>(pl.child)].empty()) layer_pl_.push_back(static_cast<i32>(p));
        }
        own_grid_ = !layer_pl_.empty() && static_cast<i64>(layer_pl_.size()) < end - begin;
        if (own_grid_) {
            layer_grid_.build(&index_.placement_box(0), layer_pl_.data(), static_cast<i64>(layer_pl_.size()));
        }
    }

    // f(p) for every layer placement of `cell` whose box touches `q`, in no
    // particular order (callers dedupe by id). O(placements near q).
    template <class F>
    void layer_placements_touching(i32 cell, const Box& q, F&& f) const {
        if (layer_pl_.empty()) return;
        if (own_grid_) {
            layer_grid_.query(q, [&](i32 p) { f(p); });
        } else {
            index_.placements_touching(cell, q, f);
        }
    }

    bool stopped() const { return stop_.load(std::memory_order_relaxed); }

    // Two rows whose boxes touch, the boxes in one frame: two rectangles on
    // the same box are a twin (the pair kept when the rows differ, so that
    // dirt can spread along it); anything else a crossing, and both rows go
    // flat (a polygon that is not a rectangle stays only when its box
    // touches nothing).
    void judge(const Box& a, i32 row_a, const Box& b, i32 row_b) {
        if (a == b && kinds_[row_a] == MergeAudit::kRect && kinds_[row_b] == MergeAudit::kRect) {
            ++tally_.twins;
            if (row_a != row_b && !tally_.add_twin(row_a, row_b)) {
                stop_.store(true, std::memory_order_relaxed);  // refused: too many to keep
            }
            return;
        }
        ++tally_.crossings;
        tally_.crossed[static_cast<std::size_t>(row_a)] = 1;
        tally_.crossed[static_cast<std::size_t>(row_b)] = 1;
    }

    // f(box in the parent's frame, row) for every row of the subtree a
    // member places (transform `t`) whose placed box touches `window`
    // (parent frame).
    template <class F>
    void rows_under(const Placement& pl, const Trans& t, const Box& window, F&& f) const {
        index_.query(pl.child, inverse(t).apply(window), 1u, nullptr, 0,
                     [&](int, i32 row, const Trans& to_child) {
                         f(compose(t, to_child).apply(rows_.bbox[static_cast<std::size_t>(row)]), row);
                     });
    }

    // The own rows of `cell` pairwise, each pair once (by row id).
    void own_against_own(i32 cell) {
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 t = rows_.cell_off[c]; t < rows_.cell_off[c + 1] && !stopped(); ++t) {
            const i32 r = rows_.cell_rows[static_cast<std::size_t>(t)];
            const Box& rb = rows_.bbox[static_cast<std::size_t>(r)];
            auto meet = [&](i32 s) {
                if (s <= r) return;
                ++tally_.item_pairs;
                judge(rb, r, rows_.bbox[static_cast<std::size_t>(s)], s);
            };
            if (rows_.grid[c].built()) {
                rows_.grid[c].query(rb, meet);
            } else {
                for (i64 u = rows_.cell_off[c]; u < rows_.cell_off[c + 1]; ++u) {
                    const i32 s = rows_.cell_rows[static_cast<std::size_t>(u)];
                    if (rows_.bbox[static_cast<std::size_t>(s)].touches(rb)) meet(s);
                }
            }
        }
    }

    // Every own row of `cell` against the subtrees of the placements whose
    // members it touches.
    void own_against_placements(i32 cell) {
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 t = rows_.cell_off[c]; t < rows_.cell_off[c + 1] && !stopped(); ++t) {
            const i32 r = rows_.cell_rows[static_cast<std::size_t>(t)];
            const Box& rb = rows_.bbox[static_cast<std::size_t>(r)];
            layer_placements_touching(cell, rb, [&](i32 p) {
                const Placement& pl = index_.placement(p);
                for_lattice_members(pl, rows_.sub_bb[static_cast<std::size_t>(pl.child)], rb, [&](i64 m) {
                    if (stopped()) return;
                    ++tally_.item_pairs;
                    rows_under(pl, pl.member(m), rb, [&](const Box& other, i32 s) { judge(rb, r, other, s); });
                });
            });
        }
    }

    // One member of one placement against one member of another (or of the
    // same array): the rows of the first inside the overlap of the two
    // members' boxes, each against the rows of the second it touches.
    void member_against_member(const Placement& pa, const Trans& ta, const Placement& pb, const Trans& tb) {
        const Box a = ta.apply(rows_.sub_bb[static_cast<std::size_t>(pa.child)]);
        const Box b = tb.apply(rows_.sub_bb[static_cast<std::size_t>(pb.child)]);
        if (!a.touches(b) || stopped()) return;
        ++tally_.item_pairs;
        rows_under(pa, ta, a.clipped(b), [&](const Box& ra, i32 row_a) {
            if (stopped()) return;
            rows_under(pb, tb, ra, [&](const Box& rb, i32 row_b) { judge(ra, row_a, rb, row_b); });
        });
    }

    // Two placements on ONE LATTICE (same turn, origin, steps and counts)
    // of different children: member i of one and member i + (a, b) of the
    // other are one pair translated, whatever i, so each offset (a, b) whose
    // shifted child boxes touch is searched once, on the first member pair
    // it has -- O(offsets), not O(members). Returns false, having searched
    // nothing, when the offsets to try pass kMaxLatticeOffsets (the caller
    // then goes member by member).
    bool same_lattice_by_offsets(const Placement& pa, const Placement& pb) {
        Trans turn;
        turn.code = pa.code;
        const Box a = turn.apply(rows_.sub_bb[static_cast<std::size_t>(pa.child)]);
        const Box b = turn.apply(rows_.sub_bb[static_cast<std::size_t>(pb.child)]);
        if (a.empty() || b.empty()) return true;
        // b shifted by s touches a when s lies in these windows
        const i64 sx0 = a.x0 - b.x1, sx1 = a.x1 - b.x0, sy0 = a.y0 - b.y1, sy1 = a.y1 - b.y0;
        i64 a0 = -(pa.cols - 1), a1 = pa.cols - 1, b0 = -(pa.rows - 1), b1 = pa.rows - 1;
        if (pa.cy == 0 && pa.rx == 0) {
            offset_range(sx0, sx1, pa.cx, pa.cols, a0, a1);
            offset_range(sy0, sy1, pa.ry, pa.rows, b0, b1);
        } else if (pa.cx == 0 && pa.ry == 0) {
            offset_range(sy0, sy1, pa.cy, pa.cols, a0, a1);
            offset_range(sx0, sx1, pa.rx, pa.rows, b0, b1);
        }
        if (a0 > a1 || b0 > b1) return true;
        if (static_cast<__int128>(a1 - a0 + 1) * (b1 - b0 + 1) > kMaxLatticeOffsets) return false;
        for (i64 da = a0; da <= a1 && !stopped(); ++da) {
            for (i64 db = b0; db <= b1 && !stopped(); ++db) {
                const __int128 sx = static_cast<__int128>(da) * pa.cx + static_cast<__int128>(db) * pa.rx;
                const __int128 sy = static_cast<__int128>(da) * pa.cy + static_cast<__int128>(db) * pa.ry;
                if (sx < sx0 || sx > sx1 || sy < sy0 || sy > sy1) continue;
                ++tally_.lattice_offsets;
                const i64 c1 = da < 0 ? -da : 0, r1 = db < 0 ? -db : 0;
                member_against_member(pa, pa.member(c1 * pa.rows + r1), pb,
                                      pb.member((c1 + da) * pb.rows + (r1 + db)));
            }
        }
        return true;
    }

    // Every pair of distinct placements of `cell` whose boxes touch, each
    // pair once; identical records are ties and are not searched, and two
    // records on one lattice are searched per lattice offset.
    void placements_against_placements(i32 cell) {
        for (std::size_t k = 0; k < layer_pl_.size() && !stopped(); ++k) {
            const i32 pid = layer_pl_[k];
            const Placement& pa = index_.placement(pid);
            const Box& abox = index_.placement_box(pid);
            const Box& achild = rows_.sub_bb[static_cast<std::size_t>(pa.child)];
            layer_placements_touching(cell, abox, [&](i32 q) {
                if (q <= pid || stopped()) return;
                const Placement& pb = index_.placement(q);
                if (same_record(pa, pb)) {
                    ++tally_.ties;
                    return;
                }
                if (same_lattice(pa, pb) && same_lattice_by_offsets(pa, pb)) return;
                const Box& bchild = rows_.sub_bb[static_cast<std::size_t>(pb.child)];
                for_lattice_members(pa, achild, index_.placement_box(q), [&](i64 ma) {
                    const Trans ta = pa.member(ma);
                    for_lattice_members(pb, bchild, ta.apply(achild), [&](i64 mb) {
                        member_against_member(pa, ta, pb, pb.member(mb));
                    });
                });
            });
        }
    }

    // The members of one array against each other. Member (c, r) and
    // (c + a, r + b) are one pair translated, whatever (c, r), so each
    // offset (a, b) whose shifted boxes touch is searched once, on the first
    // member pair it has; an offset that shifts by nothing is a tie.
    void members_against_members(const Placement& pl) {
        const Box child = rows_.sub_bb[static_cast<std::size_t>(pl.child)];
        if (child.empty()) return;
        Trans turn;
        turn.code = pl.code;
        const Box b0 = turn.apply(child);
        const i64 w = b0.x1 - b0.x0, h = b0.y1 - b0.y0;
        // the range of k with |k * step| <= reach, within [-(n - 1), n - 1]
        auto reach = [](i64 step, i64 extent, i64 n) {
            if (step == 0) return n - 1;
            const i64 k = extent / (step < 0 ? -step : step);
            return k < n - 1 ? k : n - 1;
        };
        i64 a_max, b_max;
        if (pl.cy == 0 && pl.rx == 0) {
            a_max = reach(pl.cx, w, pl.cols);
            b_max = reach(pl.ry, h, pl.rows);
        } else if (pl.cx == 0 && pl.ry == 0) {
            a_max = reach(pl.cy, h, pl.cols);
            b_max = reach(pl.rx, w, pl.rows);
        } else {
            a_max = pl.cols - 1;
            b_max = pl.rows - 1;
        }
        if (static_cast<__int128>(a_max + 1) * (2 * static_cast<__int128>(b_max) + 1) > kMaxLatticeOffsets) {
            stop_.store(true, std::memory_order_relaxed);  // too dense to search: refused
            return;
        }
        for (i64 a = 0; a <= a_max && !stopped(); ++a) {
            for (i64 b = -b_max; b <= b_max && !stopped(); ++b) {
                if (a == 0 && b <= 0) continue;
                const __int128 sx = static_cast<__int128>(a) * pl.cx + static_cast<__int128>(b) * pl.rx;
                const __int128 sy = static_cast<__int128>(a) * pl.cy + static_cast<__int128>(b) * pl.ry;
                if (sx == 0 && sy == 0) {
                    ++tally_.ties;
                    continue;
                }
                if ((sx < 0 ? -sx : sx) > w || (sy < 0 ? -sy : sy) > h) continue;
                ++tally_.lattice_offsets;
                const i64 c1 = 0, r1 = b < 0 ? -b : 0;
                member_against_member(pl, pl.member(c1 * pl.rows + r1), pl,
                                      pl.member((c1 + a) * pl.rows + (r1 + b)));
            }
        }
    }
};

}  // namespace

MergeAudit::MergeAudit(const HierarchyView& h, const RowsView& rows, int threads, SharedPlacements placements)
    : hier_(h), rows_(rows), placements_(std::move(placements)) {
    const auto t0 = std::chrono::steady_clock::now();
    index_ = std::make_shared<Index>(hier_, std::vector<RowsView>{rows_}, 0, false, placements_);
    stats_.t_index = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    classify_cells();
    count_rows();
    search(threads);
    spread_dirt();
}

const std::vector<Box>& MergeAudit::row_boxes() const {
    std::lock_guard<std::mutex> hold(index_lock_);
    return boxes_taken_ ? boxes_ : index_->layer(0).bbox;
}

std::span<const Box> MergeAudit::box_span() const {
    std::lock_guard<std::mutex> hold(index_lock_);
    return boxes_taken_ ? boxes_ : index_->layer(0).bbox;
}

// Built again exactly as the constructor built it: the same views, so the
// same placements, rows and boxes (the build is deterministic), and the
// same shared placement table when the audit was given one.
std::shared_ptr<const Index> MergeAudit::index() {
    std::lock_guard<std::mutex> hold(index_lock_);
    if (!index_) index_ = std::make_shared<Index>(hier_, std::vector<RowsView>{rows_}, 0, false, placements_);
    return index_;
}

// A handle another caller still holds (a query running on another thread)
// keeps the index: freeing it there would leave that caller nothing to
// read, and its boxes may not be taken from under it either.
bool MergeAudit::release_index() {
    std::lock_guard<std::mutex> hold(index_lock_);
    if (!index_ || index_.use_count() > 1) return false;
    if (!boxes_taken_) {
        boxes_ = index_->take_row_boxes(0);
        boxes_taken_ = true;
    }
    index_.reset();
    return true;
}

bool MergeAudit::index_held() const {
    std::lock_guard<std::mutex> hold(index_lock_);
    return static_cast<bool>(index_);
}

std::size_t MergeAudit::index_bytes() const {
    std::lock_guard<std::mutex> hold(index_lock_);
    return index_ ? index_->bytes() : 0;
}

// The rows that go flat: those in a crossing; every row that is neither a
// rectangle nor a simple polygon (rows of zero area included); and every row
// twin-connected to one of them -- a clean twin of a flat row would otherwise
// draw the same rectangle again beside the flat merge. Union-find over the
// twin pairs, which are freed afterwards. O(rows + twin pairs).
void MergeAudit::spread_dirt() {
    const std::size_t n = kinds_.size();
    for (std::size_t r = 0; r < n; ++r) {
        if (kinds_[r] == kOther || kinds_[r] == kZeroArea) dirty_[r] = 1;
    }
    std::vector<i32> parent(n);
    for (std::size_t r = 0; r < n; ++r) parent[r] = static_cast<i32>(r);
    auto find = [&](i32 r) {
        while (parent[static_cast<std::size_t>(r)] != r) {
            parent[static_cast<std::size_t>(r)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(r)])];
            r = parent[static_cast<std::size_t>(r)];
        }
        return r;
    };
    for (const auto& [a, b] : twin_pairs_) {
        const i32 ra = find(a), rb = find(b);
        if (ra != rb) parent[static_cast<std::size_t>(ra)] = rb;
    }
    std::vector<std::uint8_t> root_dirty(n, 0);
    for (std::size_t r = 0; r < n; ++r) {
        if (dirty_[r]) root_dirty[static_cast<std::size_t>(find(static_cast<i32>(r)))] = 1;
    }
    twin_group_.resize(n);
    for (std::size_t r = 0; r < n; ++r) {
        twin_group_[r] = find(static_cast<i32>(r));
        if (root_dirty[static_cast<std::size_t>(twin_group_[r])]) dirty_[r] = 1;
        if (dirty_[r]) {
            ++stats_.dirty_rows;
            stats_.dirty_flat_rows =
                saturating_add(stats_.dirty_flat_rows, mult_[static_cast<std::size_t>(rows_.cell[r])]);
        }
    }
    std::vector<std::pair<i32, i32>>().swap(twin_pairs_);
}

// Top-down over the placements, parents first: which cells a top reaches,
// how many times each occurs flat, and which axis classes its occurrences
// take. An odd quarter turn swaps the classes it composes with; a mirror
// changes neither. O(cells + placement records).
void MergeAudit::classify_cells() {
    const Index& index = *index_;
    const std::size_t nc = static_cast<std::size_t>(index.cell_count());
    mult_.assign(nc, 0);
    axes_.assign(nc, 0);
    for (i64 t : index.tops()) {
        mult_[static_cast<std::size_t>(t)] = 1;
        axes_[static_cast<std::size_t>(t)] = 1;
    }
    const std::vector<i32> order = index.bottom_up_order();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const i32 c = *it;
        const std::size_t cs = static_cast<std::size_t>(c);
        if (mult_[cs] == 0) continue;
        const std::uint8_t swapped = static_cast<std::uint8_t>(((axes_[cs] & 1) << 1) | ((axes_[cs] >> 1) & 1));
        for (i64 p = index.placements_begin(c); p < index.placements_end(c); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const std::size_t ch = static_cast<std::size_t>(pl.child);
            mult_[ch] = saturating_add(mult_[ch], saturating_mul(mult_[cs], pl.members()));
            axes_[ch] = static_cast<std::uint8_t>(axes_[ch] | ((pl.code & 1) ? swapped : axes_[cs]));
        }
    }
    for (i64 m : mult_) {
        if (m > 0) ++stats_.reached_cells;
    }
}

// Per row: its kind and doubled area; and the flat count. A polygon that is
// not a rectangle is taken only when it is simple and does not fill its box
// (a ring that does is a rectangle drawn with extra vertices, whose merged
// form IS a rectangle: it ends the audit rather than be measured as
// something else). O(stored vertices + kMaxPlainVertices^2 per such row).
void MergeAudit::count_rows() {
    const LayerIndex& li = index_->layer(0);
    const std::size_t n = static_cast<std::size_t>(li.rows.n);
    stats_.rows = li.rows.n;
    kinds_.assign(n, kOther);
    area2_.assign(n, 0);
    for (std::size_t r = 0; r < n; ++r) {
        stats_.flat_rows = saturating_add(stats_.flat_rows, mult_[static_cast<std::size_t>(li.rows.cell[r])]);
        const Box& b = li.bbox[r];
        const __int128 box2 = 2 * static_cast<__int128>(b.x1 - b.x0) * (b.y1 - b.y0);
        if (li.rect[r] && box2 <= std::numeric_limits<i64>::max()) {
            kinds_[r] = kRect;
            area2_[r] = static_cast<i64>(box2);
            continue;
        }
        __int128 a2 = doubled_area(li, static_cast<i64>(r));
        if (a2 < 0) a2 = -a2;
        if (a2 == 0) {
            kinds_[r] = kZeroArea;
            ++stats_.degenerate_rows;
            continue;
        }
        if (!li.rect[r] && a2 != box2 && a2 <= std::numeric_limits<i64>::max() &&
            simple_ring(li, static_cast<i64>(r))) {
            kinds_[r] = kPlain;
            area2_[r] = static_cast<i64>(a2);
            ++stats_.plain_rows;
        } else {
            ++stats_.non_rect_rows;
        }
    }
}

// The union of the tops' subtree boxes over the layer.
Box MergeAudit::image_box() {
    const std::shared_ptr<const Index> index = this->index();
    Box out;
    for (i64 top : index->tops()) out.add(index->sub_box(static_cast<i32>(top), 1u));
    return out;
}

std::vector<Box> MergeAudit::placed_rows_touching(const std::vector<Box>& queries, const std::uint8_t* keep,
                                                  i64 cap) {
    const std::shared_ptr<const Index> index = this->index();
    std::vector<Box> found;
    const LayerIndex& li = index->layer(0);
    // a guard for the walk: the query has no early exit, so a hit past the
    // budget is dropped where it is found
    for (const Box& q : queries) {
        for (i64 top : index->tops()) {
            if (static_cast<i64>(found.size()) > cap) return found;
            index->query(static_cast<i32>(top), q, 1u, nullptr, 0, [&](int, i32 row, const Trans& to_top) {
                if (static_cast<i64>(found.size()) > cap) return;
                if (keep != nullptr && keep[row] == 0) return;
                found.push_back(to_top.apply(li.bbox[static_cast<std::size_t>(row)]));
            });
        }
    }
    return found;
}

std::vector<i64> MergeAudit::polygon_vertex_counts(const i64* rows, i64 count) {
    const auto index = this->index();
    const auto& li = index->layer(0);
    std::vector<i64> counts;
    for (i64 k = 0; k < count; ++k) {
        const i64 row = rows[k];
        if (row < 0 || row >= rows_.n || dirty_[row])
            throw std::invalid_argument("hier vertex counts: row is not clean");
        if (kinds_[row] == kRect) { counts.push_back(4); continue; }
        Clipper2Lib::Path64 path;
        for (i64 v = li.voff[row]; v < li.voff[row + 1]; ++v) path.emplace_back(li.vx(v), li.vy(v));
        counts.push_back(static_cast<i64>(Clipper2Lib::TrimCollinear(path).size()));
    }
    return counts;
}

std::vector<i64> MergeAudit::polygon_markers(const i64* rows, i64 count, bool grid,
                                            i64 gx, i64 gy, double lo, double hi, bool negate) {
    if (refused_ || (grid && (gx <= 0 || gy <= 0)))
        throw std::invalid_argument("hier polygon markers: unproved rows or invalid grid");
    const auto index = this->index();
    const auto& li = index->layer(0);
    operations::CornerOptions options;
    options.min_angle_deg = std::max(0.0, lo);
    options.max_angle_deg = std::max(0.0, hi);
    options.negative = negate;
    options.interior_angle_mode = true;
    options.half_open_max = true;
    std::vector<Clipper2Lib::Path64> local;
    std::vector<std::vector<std::size_t>> own(static_cast<std::size_t>(index->cell_count()));
    std::vector<std::uint8_t> active(own.size(), 0);
    for (i64 k = 0; k < count; ++k) {
        const i64 row = rows[k];
        if (row < 0 || row >= rows_.n || dirty_[row] ||
            (kinds_[row] != kRect && kinds_[row] != kPlain))
            throw std::invalid_argument("hier polygon markers: row is not clean");
        Clipper2Lib::Path64 path;
        if (kinds_[row] == kRect) {
            const auto& b = li.bbox[row];
            path = {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
        } else {
            for (i64 v = li.voff[row]; v < li.voff[row + 1]; ++v)
                path.emplace_back(li.vx(v), li.vy(v));
            // A clean simple ring merges to itself with collinear vertices
            // removed. Match that normalization before selecting corners/grid.
            path = Clipper2Lib::TrimCollinear(path);
            if (doubled_area(li, row) < 0) std::reverse(path.begin(), path.end());
        }
        if (grid) {
            const bool off = std::any_of(path.begin(), path.end(), [&](const auto& p) {
                return p.x % gx || p.y % gx || p.x % gy || p.y % gy;
            });
            if (!off) continue;
        } else {
            path = operations::selected_corner_triplets(path, options);
            if (path.empty()) continue;
        }
        const auto cell = static_cast<std::size_t>(rows_.cell[row]);
        own[cell].push_back(local.size());
        active[cell] = 1;
        local.push_back(std::move(path));
    }
    // Descend only through ancestors of rows which actually have markers.
    for (i32 cell : index->bottom_up_order()) {
        for (i64 p = index->placements_begin(cell); p < index->placements_end(cell); ++p)
            active[cell] |= active[index->placement(static_cast<i32>(p)).child];
    }
    using Pair = std::array<i64, 8>;
    std::vector<Pair> pairs;
    std::function<void(i32, const Trans&, int)> place = [&](i32 cell, const Trans& t, int depth) {
        if (!active[cell]) return;
        if (depth >= kMaxDepth) throw std::length_error("hier: polygon marker path too deep");
        for (std::size_t r : own[cell]) {
            const auto& path = local[r];
            if (grid) {
                for (const auto& p : path) {
                    i64 x, y;
                    t.apply(p.x, p.y, x, y);
                    if (x % gx == 0 && y % gy == 0) continue;
                    if (x < INT32_MIN || x > INT32_MAX || y < INT32_MIN || y > INT32_MAX)
                        throw std::runtime_error("ongrid marker coordinate is outside int32 range");
                    pairs.push_back({x, y, x, y, x, y, x, y});
                }
            } else {
                for (std::size_t v = 0; v < path.size(); v += 3) {
                    i64 nx, ny, x, y, px, py;
                    t.apply(path[v].x, path[v].y, nx, ny);
                    t.apply(path[v + 1].x, path[v + 1].y, x, y);
                    t.apply(path[v + 2].x, path[v + 2].y, px, py);
                    // A mirror reverses the normalized ring's orientation.
                    if (t.mirrors()) { std::swap(nx, px); std::swap(ny, py); }
                    // The flat route clamps corner edges to int32. Clamping
                    // could collapse distinct images into repeated markers;
                    // retain its answer in that case instead of deduplicating.
                    for (i64 value : {x, y, px, py, nx, ny}) {
                        if (value < INT32_MIN || value > INT32_MAX)
                            throw std::invalid_argument("corner marker coordinate is outside int32 range");
                    }
                    // The public marker walks clockwise: reverse both arms
                    // of the normalized counter-clockwise ring.
                    pairs.push_back({nx, ny, x, y, x, y, px, py});
                }
            }
        }
        for (i64 p = index->placements_begin(cell); p < index->placements_end(cell); ++p) {
            const auto& pl = index->placement(static_cast<i32>(p));
            if (!active[pl.child]) continue;
            for (i64 m = 0; m < pl.members(); ++m) place(pl.child, compose(t, pl.member(m)), depth + 1);
        }
    };
    for (i64 top : index->tops()) place(static_cast<i32>(top), Trans{}, 0);
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    std::vector<i64> out;
    out.reserve(pairs.size() * 8);
    for (const auto& pair : pairs) out.insert(out.end(), pair.begin(), pair.end());
    return out;
}

// The pair search over every reached cell holding anything of the layer,
// in parallel (dynamic: one cell may hold a million placements, the next
// one row). The first exception a thread meets is rethrown after the loop.
void MergeAudit::search(int threads) {
    const auto t0 = std::chrono::steady_clock::now();
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    std::vector<i32> cells;
    for (i64 c = 0; c < index.cell_count(); ++c) {
        if (mult_[static_cast<std::size_t>(c)] > 0 && !li.sub_bb[static_cast<std::size_t>(c)].empty()) {
            cells.push_back(static_cast<i32>(c));
        }
    }
    std::atomic<bool> stop{false};
    std::mutex merge_lock;
    std::exception_ptr failure;
    const int team = threads > 0 ? threads : omp_get_max_threads();
    const i64 n = static_cast<i64>(cells.size());
    dirty_.assign(kinds_.size(), 0);
    // DAVINCI_HIER_DEBUG: the slowest cells of the search and their phases
    const char* debug_env = std::getenv("DAVINCI_HIER_DEBUG");
    const bool timed = debug_env != nullptr && std::string(debug_env) != "0";
    std::vector<std::pair<double, std::array<double, 5>>> slowest;
#pragma omp parallel num_threads(team)
    {
        Tally tally;
        tally.crossed.assign(kinds_.size(), 0);
        CellSearch searcher(index, kinds_.data(), stop, tally);
        std::vector<std::pair<double, std::array<double, 5>>> mine;
#pragma omp for schedule(dynamic, 1)
        for (i64 k = 0; k < n; ++k) {
            if (stop.load(std::memory_order_relaxed)) continue;
            try {
                searcher.run(cells[static_cast<std::size_t>(k)]);
                if (timed) {
                    const double* f = searcher.phase;
                    const double total = f[0] + f[1] + f[2] + f[3];
                    if (total > 0.5) {
                        mine.push_back({total, {static_cast<double>(cells[static_cast<std::size_t>(k)]),
                                                f[0], f[1], f[2], f[3]}});
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> hold(merge_lock);
                if (!failure) failure = std::current_exception();
                stop.store(true, std::memory_order_relaxed);
            }
        }
        std::lock_guard<std::mutex> hold(merge_lock);
        stats_.item_pairs += tally.item_pairs;
        stats_.ties += tally.ties;
        stats_.lattice_offsets += tally.lattice_offsets;
        stats_.twins += tally.twins;
        stats_.crossings += tally.crossings;
        for (std::size_t r = 0; r < tally.crossed.size(); ++r) dirty_[r] |= tally.crossed[r];
        twin_pairs_.insert(twin_pairs_.end(), tally.twin_pairs.begin(), tally.twin_pairs.end());
        slowest.insert(slowest.end(), mine.begin(), mine.end());
    }
    if (timed) {
        std::sort(slowest.begin(), slowest.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t k = 0; k < slowest.size() && k < 10; ++k) {
            const auto& s = slowest[k].second;
            std::fprintf(stderr, "[hier] audit cell %lld %.3f s: own-own %.3f own-placements %.3f "
                         "placements %.3f members %.3f\n", static_cast<long long>(s[0]), slowest[k].first,
                         s[1], s[2], s[3], s[4]);
        }
    }
    if (failure) std::rethrow_exception(failure);
    refused_ = stop.load();
    stats_.t_audit = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace davinci::hier

namespace davinci::hier::audit {

void Inputs::take(command::Column& column) {
    columns.emplace_back(std::move(column));
}

struct OwnedAudit {
    Inputs inputs;
    MergeAudit audit;

    OwnedAudit(Inputs&& admitted, const HierarchyView& hierarchy, const RowsView& rows,
               int threads, SharedPlacements placements)
        : inputs(std::move(admitted)), audit(hierarchy, rows, threads, std::move(placements)) {}
};

std::shared_ptr<MergeAudit> open(Inputs& inputs, const HierarchyView& hierarchy,
                                 const RowsView& rows, int threads, SharedPlacements placements) {
    auto owner = std::make_shared<OwnedAudit>(std::move(inputs), hierarchy, rows, threads, std::move(placements));
    return {owner, &owner->audit};
}

template<class T>
hierarchy::TypedSpan view(const std::shared_ptr<MergeAudit>& owner, std::span<const T> values) {
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(owner, values);
}

hierarchy::TypedSpan column(const std::shared_ptr<MergeAudit>& owner, Field field) {
    switch (field) {
        case Field::Dirty: {
            const auto& values = owner->row_dirty();
            static_assert(sizeof(bool) == sizeof(uint8_t));
            return view(owner, std::span(reinterpret_cast<const bool*>(values.data()), values.size()));
        }
        case Field::Boxes: {
            const auto boxes = owner->box_span();
            static_assert(sizeof(Box) == 4 * sizeof(i64));
            return view(owner, std::span(reinterpret_cast<const i64*>(boxes.data()), boxes.size() * 4));
        }
        case Field::Kinds: return view(owner, std::span(owner->row_kinds()));
        case Field::Area2: return view(owner, std::span(owner->row_area2()));
        case Field::Axes: return view(owner, std::span(owner->axis_classes()));
        case Field::Multiplicity: return view(owner, std::span(owner->multiplicity()));
        case Field::Twins: return view(owner, std::span(owner->twin_groups()));
    }
    throw std::invalid_argument("unknown audit column");
}

hierarchy::TypedSpan narrow_coordinates(std::vector<i64>& values, bool& fits) {
    std::vector<i64> wide(std::move(values));
    fits = port::geom::fits_i32(wide.data(), wide.size());
    if (!fits) return {};
    std::vector<i32> narrow(wide.size());
    port::geom::copy_i32(wide.data(), wide.size(), narrow.data());
    return port::stream::take_result(narrow);
}

hierarchy::TypedSpan take_boxes(std::vector<Box>& boxes) {
    auto owner = std::make_shared<std::vector<Box>>(std::move(boxes));
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(owner,
        std::span(reinterpret_cast<i64*>(owner->data()), owner->size() * 4));
}

void Queries::prepare(const MergeAudit& audit, port::p8::Column rows, port::p8::Column boxes) {
    const auto own = audit.box_span();
    const port::p8::Column bounds{own.data(), static_cast<i64>(own.size()) * 4, sizeof(i64), port::p8::I64};
    columns_ = port::p8::prepare_queries(rows, boxes, bounds);
}

std::vector<uint8_t> Queries::relate(MergeAudit& audit, const EdgeGrid& region, const uint8_t* keep,
                                     int threads, bool touching, bool contexts) const {
    const auto index = audit.index();
    RowQueries queries;
    if (!columns_.empty()) queries = {columns_[0]->words.data(), columns_[1]->words.data()};
    return relate_images(*index, keep, region, threads, touching, columns_.empty() ? nullptr : &queries, contexts);
}

std::shared_ptr<port::p8::Buffer> Queries::ordered(const std::vector<uint8_t>& flags) const {
    return port::geom::query_flags(flags, *columns_[2]);
}

}  // namespace davinci::hier::audit
