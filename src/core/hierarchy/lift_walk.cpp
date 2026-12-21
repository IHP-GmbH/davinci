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
#include "hierarchy/lift_columns.hpp"
#include "hierarchy/projection_columns.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>

// The extension is already built with -fopenmp (python/setup.py). The walk itself is serial --
// a level frontier cannot be split -- but the passes that write one output row per selected
// input row are not a walk at all, and those are exactly the passes that lost to the earlier
// Python lift's twenty threads (report section 3.4h). They are taken here on the same threads.
#ifdef _OPENMP
#include <omp.h>
#endif

namespace davinci::hierarchy::liftwalk {

namespace {

// ---------------------------------------------------------------- the algebra
//
// lift.py's tables, computed rather than copied: which of (x, y, -x, -y) the
// turned point's coordinates are, which of (x0, y0, x1, y1, -x1, -y1, -x0, -y0)
// the turned box's sides are, the class of a composition and of an inverse.

constexpr int kPoint[8][2] = {{0, 1}, {0, 3}, {3, 0}, {1, 0},
                              {2, 3}, {2, 1}, {1, 2}, {3, 2}};
constexpr int kBox[8][4] = {{0, 1, 2, 3}, {0, 5, 2, 7}, {5, 0, 7, 2}, {1, 0, 3, 2},
                            {4, 5, 6, 7}, {4, 1, 6, 3}, {1, 4, 3, 6}, {5, 4, 7, 6}};

inline int composed(int outer, int inner) {
    const int qo = outer >> 1, mo = outer & 1, qi = inner >> 1, mi = inner & 1;
    return 2 * ((((qo + (mo ? -qi : qi)) % 4) + 4) % 4) + (mo ^ mi);
}

inline int inverse(int c) {
    const int q = c >> 1, m = c & 1;
    return 2 * (m ? q : ((4 - q) % 4)) + m;
}

// A signed add that WRAPS at the column's width, two's complement, as numpy's
// integer add does; the intermediate is int64 so no signed overflow happens in C++.
template <typename T>
inline T wrap_add(T a, T b) {
    return static_cast<T>(static_cast<std::uint64_t>(static_cast<int64_t>(a))
                          + static_cast<std::uint64_t>(static_cast<int64_t>(b)));
}

template <typename T>
inline T wrap_neg(T a) {
    return static_cast<T>(0u - static_cast<std::uint64_t>(static_cast<int64_t>(a)));
}

template <typename T>
struct Tf {
    int c;
    T dx, dy;
};

template <typename T>
struct Box {
    T v[4];
};

template <typename T>
inline void turn(T x, T y, int c, T& ox, T& oy) {
    const T v[4] = {x, y, wrap_neg(x), wrap_neg(y)};
    ox = v[kPoint[c][0]];
    oy = v[kPoint[c][1]];
}

// outer after inner (lift._compose).
template <typename T>
inline Tf<T> compose(const Tf<T>& outer, const Tf<T>& inner) {
    Tf<T> out;
    out.c = composed(outer.c, inner.c);
    T tx, ty;
    turn(inner.dx, inner.dy, outer.c, tx, ty);
    out.dx = wrap_add(tx, outer.dx);
    out.dy = wrap_add(ty, outer.dy);
    return out;
}

// T^-1 (lift._invert).
template <typename T>
inline Tf<T> invert(const Tf<T>& t) {
    Tf<T> out;
    out.c = inverse(t.c);
    T tx, ty;
    turn(t.dx, t.dy, out.c, tx, ty);
    out.dx = wrap_neg(tx);
    out.dy = wrap_neg(ty);
    return out;
}

// A box through a transform (lift._tf_box).
template <typename T>
inline Box<T> tf_box(const Tf<T>& t, const Box<T>& b) {
    const T v[8] = {b.v[0], b.v[1], b.v[2], b.v[3],
                    wrap_neg(b.v[2]), wrap_neg(b.v[3]), wrap_neg(b.v[0]), wrap_neg(b.v[1])};
    const T off[4] = {t.dx, t.dy, t.dx, t.dy};
    Box<T> out;
    for (int k = 0; k < 4; ++k) {
        out.v[k] = wrap_add(v[kBox[t.c][k]], off[k]);
    }
    return out;
}

template <typename T>
inline bool overlaps(const Box<T>& a, const Box<T>& b) {
    return a.v[0] < b.v[2] && b.v[0] < a.v[2] && a.v[1] < b.v[3] && b.v[1] < a.v[3];
}

template <typename T>
inline Box<T> box_at(const Boxes<T>& s, std::size_t i) {
    return Box<T>{{s.x0[i], s.y0[i], s.x1[i], s.y1[i]}};
}

template <typename T>
inline Tf<T> tf_at(const Placements<T>& h, int64_t e) {
    return Tf<T>{static_cast<int>(h.cls[e]), h.dx[e], h.dy[e]};
}

// A CSR of `n` items over `groups` group ids: the items of each group, in
// ascending item order (a stable sort by group).
struct Csr {
    std::vector<int64_t> ptr;
    std::vector<int64_t> idx;
};

Csr group(const int64_t* group_of, std::size_t n, int64_t n_groups) {
    Csr out;
    out.ptr.assign(static_cast<std::size_t>(n_groups) + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        ++out.ptr[static_cast<std::size_t>(group_of[i]) + 1];
    }
    for (int64_t g = 0; g < n_groups; ++g) {
        out.ptr[g + 1] += out.ptr[g];
    }
    out.idx.resize(n);
    std::vector<int64_t> fill(out.ptr.begin(), out.ptr.end() - 1);
    for (std::size_t i = 0; i < n; ++i) {
        out.idx[fill[group_of[i]]++] = static_cast<int64_t>(i);
    }
    return out;
}

}  // namespace

// ------------------------------------------------------------- the index
//
// A query is never tested against every box of a large cell. Release 1.2.0's
// Python join switched to a grid past 2^18 candidate pairs
// (compute.interact.box_pairs), and a compiled walk that scanned linearly lost
// 18x to it on the IHP SoC (measured 2026-09-23), so a cell's boxes are indexed
// once they are more than a few dozen: a uniform grid over the cell's extent,
// each box stamped into every bin it overlaps, a query reading the bins it
// covers. The hits of one query come out SORTED by box index -- the order a
// dense all-pairs join has -- so the answer does not depend on whether a cell
// was indexed.

template <typename T>
class CellIndex {
public:
    // `ids` are the indices (into `all`) of this cell's boxes, ascending.
    CellIndex(const Boxes<T>& all, std::vector<int64_t> ids) : all_(all), ids_(std::move(ids)) {
        if (ids_.size() <= kLinear) return;
        Box<T> ext = box_at(all_, static_cast<std::size_t>(ids_[0]));
        for (int64_t i : ids_) {
            const Box<T> b = box_at(all_, static_cast<std::size_t>(i));
            ext.v[0] = std::min(ext.v[0], b.v[0]);
            ext.v[1] = std::min(ext.v[1], b.v[1]);
            ext.v[2] = std::max(ext.v[2], b.v[2]);
            ext.v[3] = std::max(ext.v[3], b.v[3]);
        }
        int64_t side = std::max<int64_t>(
            1, std::min<int64_t>(kMaxBins, static_cast<int64_t>(std::sqrt(static_cast<double>(ids_.size())))));
        // THE STAMPS ARE BOUNDED: a box is stamped into every bin it covers,
        // so boxes large against the cell's extent cost up to `side`^2 stamps
        // EACH. On FMD_QNC_OpenTestChip_R123 the context regions of
        // `gatpoly & activ` held such boxes, and the touched test's index
        // took 5 GB of stamps (8 B each) for one boolean. The grid is
        // coarsened until the stamps fit kStampsPerBox per box -- at one bin
        // every box takes one stamp, so this ends. The answers do not
        // depend on the grid (every candidate is tested exactly and the hits
        // are sorted), only the work per query does.
        const std::size_t budget = kStampsPerBox * ids_.size();
        while (true) {
            set_grid(ext, side);
            if (side == 1 || stamps_within(budget)) break;
            side = std::max<int64_t>(1, side / 2);
        }
        ptr_.assign(static_cast<std::size_t>(nx_ * ny_) + 1, 0);
        for (int64_t i : ids_) {
            int64_t bx0, by0, bx1, by1;
            bins(box_at(all_, static_cast<std::size_t>(i)), bx0, by0, bx1, by1);
            for (int64_t by = by0; by <= by1; ++by)
                for (int64_t bx = bx0; bx <= bx1; ++bx) ++ptr_[static_cast<std::size_t>(by * nx_ + bx) + 1];
        }
        for (std::size_t k = 1; k < ptr_.size(); ++k) ptr_[k] += ptr_[k - 1];
        stamp_.resize(static_cast<std::size_t>(ptr_.back()));
        std::vector<int64_t> fill(ptr_.begin(), ptr_.end() - 1);
        // The stamps are POSITIONS in this cell's list, so the visit marks
        // are sized to the cell -- one per box of the whole set, per cell,
        // was O(cells x boxes) of zeroing and cost more than the scan it
        // replaced on the IHP SoC's context regions.
        for (std::size_t k = 0; k < ids_.size(); ++k) {
            int64_t bx0, by0, bx1, by1;
            bins(box_at(all_, static_cast<std::size_t>(ids_[k])), bx0, by0, bx1, by1);
            for (int64_t by = by0; by <= by1; ++by)
                for (int64_t bx = bx0; bx <= bx1; ++bx)
                    stamp_[fill[static_cast<std::size_t>(by * nx_ + bx)]++] = static_cast<int64_t>(k);
        }
        seen_.assign(ids_.size(), 0);
        gridded_ = true;
    }

    // The boxes of this cell overlapping `q` with positive area, ascending.
    void query(const Box<T>& q, std::vector<int64_t>& out) {
        out.clear();
        if (!gridded_) {
            for (int64_t i : ids_)
                if (overlaps(q, box_at(all_, static_cast<std::size_t>(i)))) out.push_back(i);
            return;
        }
        ++serial_;
        int64_t bx0, by0, bx1, by1;
        bins(q, bx0, by0, bx1, by1);
        for (int64_t by = by0; by <= by1; ++by) {
            for (int64_t bx = bx0; bx <= bx1; ++bx) {
                const std::size_t bin = static_cast<std::size_t>(by * nx_ + bx);
                for (int64_t k = ptr_[bin]; k < ptr_[bin + 1]; ++k) {
                    const int64_t pos = stamp_[k];
                    if (seen_[pos] == serial_) continue;
                    seen_[pos] = serial_;
                    const int64_t i = ids_[pos];
                    if (overlaps(q, box_at(all_, static_cast<std::size_t>(i)))) out.push_back(i);
                }
            }
        }
        std::sort(out.begin(), out.end());
    }

private:
    static constexpr std::size_t kLinear = 48;
    static constexpr int64_t kMaxBins = 256;
    // Bin stamps allowed per box, on average, before the grid is coarsened:
    // at most 128 B of stamps per box. Small boxes on a sqrt(n) grid take one
    // to four each, so the bound only reaches cells dominated by large boxes.
    static constexpr std::size_t kStampsPerBox = 16;

    // Lay a `side` x `side` grid over the extent `ext`.
    // Preconditions: side >= 1. The extent's span is taken in 128 bits: at
    // int64 a cell can reach from near -2^63 to near 2^63, a span int64
    // cannot hold; the bin width (span / side, at least 1) is clamped to
    // int64, which only a one-bin grid can reach, where every box is bin 0.
    void set_grid(const Box<T>& ext, int64_t side) {
        x0_ = ext.v[0];
        y0_ = ext.v[1];
        wx_ = bin_width(static_cast<__int128>(ext.v[2]) - static_cast<__int128>(ext.v[0]), side);
        wy_ = bin_width(static_cast<__int128>(ext.v[3]) - static_cast<__int128>(ext.v[1]), side);
        nx_ = side;
        ny_ = side;
    }

    // Whether this cell's boxes take at most `budget` stamps on the current
    // grid. O(boxes); it stops counting as soon as the budget is passed.
    bool stamps_within(std::size_t budget) const {
        std::size_t stamps = 0;
        for (int64_t i : ids_) {
            int64_t bx0, by0, bx1, by1;
            bins(box_at(all_, static_cast<std::size_t>(i)), bx0, by0, bx1, by1);
            stamps += static_cast<std::size_t>((bx1 - bx0 + 1) * (by1 - by0 + 1));
            if (stamps > budget) return false;
        }
        return true;
    }

    // The width of one of `side` bins over a span of `span` (>= 0), at least 1.
    static int64_t bin_width(__int128 span, int64_t side) {
        const __int128 widest = std::numeric_limits<int64_t>::max();
        return static_cast<int64_t>(std::min<__int128>(widest, std::max<__int128>(1, (span + side) / side)));
    }

    // The bin index of `v` on an axis starting at `origin` with bins `width`
    // wide, clamped to [0, count). The offset is taken in 128 bits, so a query
    // anywhere in int64 cannot overflow it.
    static int64_t bin_of(__int128 v, int64_t origin, int64_t width, int64_t count) {
        const __int128 bin = (v - origin) / width;
        return static_cast<int64_t>(std::max<__int128>(0, std::min<__int128>(count - 1, bin)));
    }

    // The bin ranges [bx0, bx1] x [by0, by1] that box `b` covers.
    void bins(const Box<T>& b, int64_t& bx0, int64_t& by0, int64_t& bx1, int64_t& by1) const {
        bx0 = bin_of(b.v[0], x0_, wx_, nx_);
        bx1 = bin_of(static_cast<__int128>(b.v[2]) - 1, x0_, wx_, nx_);
        by0 = bin_of(b.v[1], y0_, wy_, ny_);
        by1 = bin_of(static_cast<__int128>(b.v[3]) - 1, y0_, wy_, ny_);
        if (bx1 < bx0) bx1 = bx0;
        if (by1 < by0) by1 = by0;
    }

    const Boxes<T>& all_;
    std::vector<int64_t> ids_;
    bool gridded_ = false;
    T x0_ = 0, y0_ = 0;
    int64_t wx_ = 1, wy_ = 1, nx_ = 1, ny_ = 1;
    std::vector<int64_t> ptr_, stamp_, seen_;
    int64_t serial_ = 0;
};

// One index per cell, built on first use, over a box set grouped by cell.
template <typename T>
class CellIndexes {
public:
    CellIndexes(const Boxes<T>& all, Csr by_cell) : all_(all), by_cell_(std::move(by_cell)),
                                                    made_(by_cell_.ptr.size() - 1) {}
    CellIndex<T>& at(int64_t cell) {
        auto& slot = made_[static_cast<std::size_t>(cell)];
        if (!slot) {
            slot = std::make_unique<CellIndex<T>>(
                all_, std::vector<int64_t>(by_cell_.idx.begin() + by_cell_.ptr[cell],
                                           by_cell_.idx.begin() + by_cell_.ptr[cell + 1]));
        }
        return *slot;
    }

private:
    const Boxes<T>& all_;
    Csr by_cell_;
    std::vector<std::unique_ptr<CellIndex<T>>> made_;
};

namespace {
}  // namespace

// ------------------------------------------------------------------ the fold

template <typename T>
void fold_both(const Placements<T>& h, const Boxes<T>& a, const Boxes<T>& b,
               T* const out_box[4], std::uint8_t* out_has) {
    const std::size_t n = static_cast<std::size_t>(h.n_cells);
    const T hi = std::numeric_limits<T>::max();
    const T lo = std::numeric_limits<T>::min();
    for (std::size_t i = 0; i < 2 * n; ++i) {
        out_box[0][i] = hi;
        out_box[1][i] = hi;
        out_box[2][i] = lo;
        out_box[3][i] = lo;
        out_has[i] = 0;
    }
    auto grow = [&](std::size_t at, const Box<T>& bx) {
        out_box[0][at] = std::min(out_box[0][at], bx.v[0]);
        out_box[1][at] = std::min(out_box[1][at], bx.v[1]);
        out_box[2][at] = std::max(out_box[2][at], bx.v[2]);
        out_box[3][at] = std::max(out_box[3][at], bx.v[3]);
        out_has[at] = 1;
    };
    for (std::size_t i = 0; i < a.n; ++i) {
        grow(static_cast<std::size_t>(a.cell[i]), box_at(a, i));
    }
    for (std::size_t i = 0; i < b.n; ++i) {
        grow(static_cast<std::size_t>(b.cell[i]) + n, box_at(b, i));
    }
    // Placements by their parent's level, deepest first; a level's edges never
    // read a box the same level writes (a child is always deeper than its
    // parent), so the order inside a level is free.
    Csr by_level = group(h.plevel, h.n, h.depth);
    for (int64_t lv = h.depth - 1; lv >= 0; --lv) {
        for (int64_t k = by_level.ptr[lv]; k < by_level.ptr[lv + 1]; ++k) {
            const int64_t e = by_level.idx[k];
            const Tf<T> t = tf_at(h, e);
            for (std::size_t ch = 0; ch < 2; ++ch) {
                const std::size_t kid = static_cast<std::size_t>(h.child[e]) + ch * n;
                if (!out_has[kid]) {
                    continue;
                }
                const Box<T> got = tf_box(t, Box<T>{{out_box[0][kid], out_box[1][kid],
                                                     out_box[2][kid], out_box[3][kid]}});
                grow(static_cast<std::size_t>(h.parent[e]) + ch * n, got);
            }
        }
    }
}

// --------------------------------------------------------------- the descent

namespace {

template <typename T>
struct Frontier {
    std::vector<int64_t> qid, cell, skip;
    std::vector<Tf<T>> tf;
    std::vector<Box<T>> box;
    void push(int64_t q, int64_t c, const Tf<T>& t, const Box<T>& b, int64_t s) {
        qid.push_back(q);
        cell.push_back(c);
        tf.push_back(t);
        box.push_back(b);
        skip.push_back(s);
    }
    std::size_t size() const { return qid.size(); }
};

}  // namespace

template <typename T>
void descend(const Placements<T>& h, const Boxes<T>& rows,
             const int64_t* reach_sel, const Boxes<T>& reach,
             const Boxes<T>& q, const int64_t* q_skip,
             std::vector<int64_t>& qid, std::vector<int64_t>& row,
             std::vector<int64_t>& cls, std::vector<T>& dx, std::vector<T>& dy) {
    // The targets a query meets in a cell: the cell's rows, then the reaching
    // placements whose parent it is -- each in ascending index order.
    std::vector<int64_t> reach_cell(reach.n);
    for (std::size_t j = 0; j < reach.n; ++j) {
        reach_cell[j] = h.parent[reach_sel[j]];
    }
    CellIndexes<T> rows_of(rows, group(rows.cell, rows.n, h.n_cells));
    CellIndexes<T> reach_of(reach, group(reach_cell.data(), reach.n, h.n_cells));
    std::vector<int64_t> found;
    // One frontier item: its hits among the cell's rows are recorded, and
    // every reaching placement it overlaps (but `skip`) joins the next level.
    auto visit = [&](int64_t at_q, int64_t c, const Tf<T>& t, const Box<T>& b, int64_t skip,
                     Frontier<T>& next) {
        rows_of.at(c).query(b, found);
        for (int64_t r : found) {
            qid.push_back(at_q);
            row.push_back(r);
            cls.push_back(t.c);
            dx.push_back(t.dx);
            dy.push_back(t.dy);
        }
        reach_of.at(c).query(b, found);
        for (int64_t j : found) {
            const int64_t e = reach_sel[j];
            if (e == skip) {
                continue;
            }
            const Tf<T> te = tf_at(h, e);
            next.push(at_q, h.child[e], compose(t, te), tf_box(invert(te), b), -1);
        }
    };
    // THE FIRST LEVEL READS THE QUERIES WHERE THEY ARE, in their order -- the
    // order a frontier copied from them would have. A copy is 52 B a query
    // (int32 coordinates) grown by doubling: on FMD_QNC_09_greyhound_ihp_top
    // the IHP antenna deck's `nactiv_con & nwell` asked ~2.5 M placement
    // questions, and the copy was a ~0.3 GB transient of the descent.
    Frontier<T> front;
    if (h.depth > 0) {
        for (std::size_t i = 0; i < q.n; ++i) {
            visit(static_cast<int64_t>(i), q.cell[i], Tf<T>{0, T(0), T(0)}, box_at(q, i), q_skip[i],
                  front);
        }
    }
    for (int64_t lv = 1; lv < h.depth && front.size(); ++lv) {
        Frontier<T> next;
        for (std::size_t i = 0; i < front.size(); ++i) {
            visit(front.qid[i], front.cell[i], front.tf[i], front.box[i], front.skip[i], next);
        }
        front = std::move(next);
    }
}

// ---------------------------------------------------------- the de-dup

namespace {

// One representative per distinct (group, row, transform), in ascending
// ((group * n_rows + row) * 8 + c, dx, dy) order, the FIRST occurrence of each
// (lift._first_rows through common.lex_inverse).
//
// This de-dup is the whole cost of the placement questions on a wide subject:
// the IHP SoC's `and` hands it 707,487 rows and it removes THREE of them
// (probes/walk_sizes.py), so nothing about the answer pays for it -- only the
// sort does. Three lexicographic keys were therefore sorted three times over,
// and a comparator sort over indices (which touches four arrays per compare)
// cost 274 ms of a 630 ms op where release 1.2.0's threaded argsorts cost 51.
//
// So: ONE stable LSD radix sort on the composite key, over the digits the data
// actually uses (the values are offset by their minimum first, which is what
// turns four passes into two on a coordinate column), and then the displacement
// tie-break by a comparator sort INSIDE each run of equal key. The runs are the
// duplicates themselves, so they are length 1 almost everywhere and the second
// key never sees the whole table. The result is the lexicographic order exactly
// (release 1.2.0's, unchanged): key ascending, then dx, then dy, first occurrence kept.
inline void radix_pass(std::vector<int64_t>& order, std::vector<int64_t>& tmp,
                       const std::vector<std::uint64_t>& key, int shift,
                       std::vector<std::size_t>& count) {
    std::fill(count.begin(), count.end(), std::size_t{0});
    for (int64_t i : order) ++count[((key[static_cast<std::size_t>(i)] >> shift) & 0xFFFFu) + 1];
    for (std::size_t d = 0; d < 65536; ++d) count[d + 1] += count[d];
    for (int64_t i : order) tmp[count[(key[static_cast<std::size_t>(i)] >> shift) & 0xFFFFu]++] = i;
    order.swap(tmp);
}

// Below this many rows a comparator sort beats the radix's fixed 64 k table.
constexpr std::size_t kRadixMin = 4096;

// `key` must already be the offset-from-minimum form, so `all` really is the
// span of the data and a narrow column costs one pass.
inline void radix_sort(std::vector<int64_t>& order, std::vector<int64_t>& tmp,
                       const std::vector<std::uint64_t>& key) {
    std::uint64_t all = 0;
    for (std::uint64_t k : key) all |= k;
    std::vector<std::size_t> count(65537, 0);
    for (int shift = 0; shift < 64; shift += 16) {
        if (shift && !(all >> shift)) break;      // no higher digits are set
        radix_pass(order, tmp, key, shift, count);
    }
}

template <typename T>
std::vector<int64_t> first_rows(const int64_t* group, const int64_t* row, const int64_t* cls,
                                const T* dx, const T* dy, std::size_t n, int64_t n_rows) {
    std::vector<int64_t> out;
    if (n == 0) return out;
    std::vector<int64_t> order(n), tmp(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<int64_t>(i);
    std::vector<std::uint64_t> key(n);
    const std::ptrdiff_t sn = static_cast<std::ptrdiff_t>(n);
    int64_t lo = (group[0] * n_rows + row[0]) * 8 + cls[0];
#pragma omp parallel for schedule(static) reduction(min : lo) if (sn > 20000)
    for (std::ptrdiff_t j = 0; j < sn; ++j) {
        const std::size_t i = static_cast<std::size_t>(j);
        const int64_t k = (group[i] * n_rows + row[i]) * 8 + cls[i];
        key[i] = static_cast<std::uint64_t>(k);
        lo = std::min(lo, k);
    }
#pragma omp parallel for schedule(static) if (sn > 20000)
    for (std::ptrdiff_t j = 0; j < sn; ++j) {
        key[static_cast<std::size_t>(j)] -= static_cast<std::uint64_t>(lo);
    }
    // Inside each run of equal key, the displacements decide -- a handful of
    // rows wherever the de-dup has anything to do, and nothing at all where it
    // has not.
    auto by_disp = [&](int64_t a, int64_t b) {
        if (dx[a] != dx[b]) return dx[a] < dx[b];
        if (dy[a] != dy[b]) return dy[a] < dy[b];
        return a < b;                              // stable: the first occurrence leads
    };
    if (n <= kRadixMin) {
        // A radix pass carries a 64 k counting table whatever the data is; below
        // a few thousand rows that fixed cost is the whole sort, and most calls
        // here are small (the IHP SRAM's are hundreds of rows).
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            if (key[a] != key[b]) return key[a] < key[b];
            return by_disp(a, b);
        });
    } else {
        radix_sort(order, tmp, key);
        std::size_t s = 0;
        while (s < n) {
            std::size_t e = s + 1;
            while (e < n
                   && key[static_cast<std::size_t>(order[e])] == key[static_cast<std::size_t>(order[s])]) {
                ++e;
            }
            if (e - s > 1) std::sort(order.begin() + s, order.begin() + e, by_disp);
            s = e;
        }
    }
    out.reserve(n);
    for (std::size_t k = 0; k < n; ++k) {
        const int64_t i = order[k];
        if (k == 0) {
            out.push_back(i);
            continue;
        }
        const int64_t p = order[k - 1];
        if (key[i] != key[p] || dx[i] != dx[p] || dy[i] != dy[p]) {
            out.push_back(i);
        }
    }
    return out;
}

template <typename T>
struct Region {
    std::vector<int64_t> cell, row, cls;
    std::vector<T> dx, dy;
    std::vector<T> box[4];
    std::size_t size() const { return row.size(); }
    void push(int64_t c, int64_t r, const Tf<T>& t, const Box<T>& b) {
        cell.push_back(c);
        row.push_back(r);
        cls.push_back(t.c);
        dx.push_back(t.dx);
        dy.push_back(t.dy);
        for (int k = 0; k < 4; ++k) box[k].push_back(b.v[k]);
    }
    void resize(std::size_t n) {
        cell.resize(n);
        row.resize(n);
        cls.resize(n);
        dx.resize(n);
        dy.resize(n);
        for (int k = 0; k < 4; ++k) box[k].resize(n);
    }
    void set(std::size_t i, int64_t c, int64_t r, const Tf<T>& t, const Box<T>& b) {
        cell[i] = c;
        row[i] = r;
        cls[i] = t.c;
        dx[i] = t.dx;
        dy[i] = t.dy;
        for (int k = 0; k < 4; ++k) box[k][i] = b.v[k];
    }
    Tf<T> tf(std::size_t i) const { return Tf<T>{static_cast<int>(cls[i]), dx[i], dy[i]}; }
    Box<T> at(std::size_t i) const { return Box<T>{{box[0][i], box[1][i], box[2][i], box[3][i]}}; }
    Region<T> take(const std::vector<int64_t>& idx) const {
        Region<T> out;
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(idx.size());
        out.cell.resize(idx.size());
        out.row.resize(idx.size());
        out.cls.resize(idx.size());
        out.dx.resize(idx.size());
        out.dy.resize(idx.size());
        for (int k = 0; k < 4; ++k) out.box[k].resize(idx.size());
#pragma omp parallel for schedule(static) if (n > 20000)
        for (std::ptrdiff_t k = 0; k < n; ++k) {
            const std::size_t i = static_cast<std::size_t>(idx[static_cast<std::size_t>(k)]);
            const std::size_t o = static_cast<std::size_t>(k);
            out.cell[o] = cell[i];
            out.row[o] = row[i];
            out.cls[o] = cls[i];
            out.dx[o] = dx[i];
            out.dy[o] = dy[i];
            for (int b = 0; b < 4; ++b) out.box[b][o] = box[b][i];
        }
        return out;
    }
    Region<T> distinct(int64_t n_rows) const {
        return take(first_rows(cell.data(), row.data(), cls.data(), dx.data(), dy.data(), row.size(),
                               n_rows));
    }
};

}  // namespace

template <typename T>
void outside_hits(const int64_t* qe, const int64_t* hit_qid, const int64_t* hit_row,
                  const int64_t* hit_cls, const T* hit_dx, const T* hit_dy, std::size_t n_hits,
                  const Boxes<T>& rows, std::vector<int64_t>& e, std::vector<int64_t>& row,
                  std::vector<int64_t>& cls, std::vector<T>& dx, std::vector<T>& dy,
                  std::vector<T> box[4]) {
    // Only the placement per hit is a new column; the rest of the de-dup reads
    // the descent's own answers where they lie (five copies of a 707 k table is
    // 28 MB of pure memory traffic on the IHP SoC, and the walk owns none of it).
    std::vector<int64_t> ge(n_hits);
    for (std::size_t i = 0; i < n_hits; ++i) ge[i] = qe[hit_qid[i]];
    const std::vector<int64_t> first =
        first_rows(ge.data(), hit_row, hit_cls, hit_dx, hit_dy, n_hits, static_cast<int64_t>(rows.n));
    const std::ptrdiff_t nf = static_cast<std::ptrdiff_t>(first.size());
    e.resize(first.size());
    row.resize(first.size());
    cls.resize(first.size());
    dx.resize(first.size());
    dy.resize(first.size());
    for (int k = 0; k < 4; ++k) box[k].resize(first.size());
#pragma omp parallel for schedule(static) if (nf > 20000)
    for (std::ptrdiff_t k = 0; k < nf; ++k) {
        const std::size_t o = static_cast<std::size_t>(k);
        const std::size_t i = static_cast<std::size_t>(first[o]);
        const Tf<T> t{static_cast<int>(hit_cls[i]), hit_dx[i], hit_dy[i]};
        e[o] = ge[i];
        row[o] = hit_row[i];
        cls[o] = hit_cls[i];
        dx[o] = hit_dx[i];
        dy[o] = hit_dy[i];
        const Box<T> b = tf_box(t, box_at(rows, static_cast<std::size_t>(hit_row[i])));
        for (int j = 0; j < 4; ++j) box[j][o] = b.v[j];
    }
}

template <typename T>
void contexts(const Placements<T>& h, const int64_t* level, const int64_t* out_e,
              const int64_t* out_row, const int64_t* out_cls, const T* out_dx, const T* out_dy,
              const Boxes<T>& out_box, std::size_t n_out, const int64_t* qe, const Boxes<T>& qbox,
              std::size_t n_q, int64_t n_rows, std::vector<int64_t>& cell, std::vector<int64_t>& row,
              std::vector<int64_t>& cls, std::vector<T>& dx, std::vector<T>& dy,
              std::vector<T> box[4]) {
    Region<T> cx;
    cx.resize(n_out);
    const std::ptrdiff_t no = static_cast<std::ptrdiff_t>(n_out);
#pragma omp parallel for schedule(static) if (no > 20000)
    for (std::ptrdiff_t k = 0; k < no; ++k) {
        const std::size_t i = static_cast<std::size_t>(k);
        const int64_t e = out_e[i];
        const Tf<T> inv = invert(tf_at(h, e));
        const Tf<T> t{static_cast<int>(out_cls[i]), out_dx[i], out_dy[i]};
        cx.set(i, h.child[e], out_row[i], compose(inv, t), tf_box(inv, box_at(out_box, i)));
    }
    cx = cx.distinct(n_rows);
    // The placement questions by their child's level.
    std::vector<int64_t> qlevel(n_q);
    for (std::size_t j = 0; j < n_q; ++j) qlevel[j] = level[h.child[qe[j]]];
    Csr q_by_level = group(qlevel.data(), n_q, h.depth);
    for (int64_t lv = 1; lv < h.depth; ++lv) {
        if (q_by_level.ptr[lv] == q_by_level.ptr[lv + 1] || cx.size() == 0) continue;
        const Boxes<T> cx_boxes{cx.box[0].data(), cx.box[1].data(), cx.box[2].data(), cx.box[3].data(),
                                cx.cell.data(), cx.size()};
        CellIndexes<T> cx_of(cx_boxes, group(cx.cell.data(), cx.size(), h.n_cells));
        std::vector<int64_t> found;
        Region<T> fresh;
        for (int64_t k = q_by_level.ptr[lv]; k < q_by_level.ptr[lv + 1]; ++k) {
            const int64_t j = q_by_level.idx[k];
            const int64_t e = qe[j];
            const int64_t p = h.parent[e];
            const Box<T> qb = box_at(qbox, static_cast<std::size_t>(j));
            const Tf<T> inv = invert(tf_at(h, e));
            cx_of.at(p).query(qb, found);
            for (int64_t i : found) {
                fresh.push(h.child[e], cx.row[i], compose(inv, cx.tf(i)), tf_box(inv, cx.at(i)));
            }
        }
        if (fresh.size() == 0) continue;
        fresh = fresh.distinct(n_rows);
        for (std::size_t i = 0; i < fresh.size(); ++i) cx.push(fresh.cell[i], fresh.row[i], fresh.tf(i), fresh.at(i));
    }
    cell.swap(cx.cell);
    row.swap(cx.row);
    cls.swap(cx.cls);
    dx.swap(cx.dx);
    dy.swap(cx.dy);
    for (int k = 0; k < 4; ++k) box[k].swap(cx.box[k]);
}

template <typename T>
void touched(const T* x, const T* y, const int64_t* sizes, const int64_t* cell, std::size_t n_rings,
             const Boxes<T>& cx, int64_t n_cells, std::uint8_t* out) {
    CellIndexes<T> cx_of(cx, group(cx.cell, cx.n, n_cells));
    std::vector<int64_t> found;
    std::size_t v = 0;
    for (std::size_t r = 0; r < n_rings; ++r) {
        const std::size_t n = static_cast<std::size_t>(sizes[r]);
        out[r] = 0;
        if (n == 0) continue;
        Box<T> b{{x[v], y[v], x[v], y[v]}};
        for (std::size_t i = v + 1; i < v + n; ++i) {
            b.v[0] = std::min(b.v[0], x[i]);
            b.v[1] = std::min(b.v[1], y[i]);
            b.v[2] = std::max(b.v[2], x[i]);
            b.v[3] = std::max(b.v[3], y[i]);
        }
        v += n;
        cx_of.at(cell[r]).query(b, found);
        out[r] = found.empty() ? 0 : 1;
    }
}

template void outside_hits<int32_t>(const int64_t*, const int64_t*, const int64_t*, const int64_t*,
                                    const int32_t*, const int32_t*, std::size_t, const Boxes<int32_t>&,
                                    std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>&,
                                    std::vector<int32_t>&, std::vector<int32_t>&, std::vector<int32_t>[4]);
template void outside_hits<int64_t>(const int64_t*, const int64_t*, const int64_t*, const int64_t*,
                                    const int64_t*, const int64_t*, std::size_t, const Boxes<int64_t>&,
                                    std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>&,
                                    std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>[4]);
template void contexts<int32_t>(const Placements<int32_t>&, const int64_t*, const int64_t*, const int64_t*,
                                const int64_t*, const int32_t*, const int32_t*, const Boxes<int32_t>&,
                                std::size_t, const int64_t*, const Boxes<int32_t>&, std::size_t, int64_t,
                                std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>&,
                                std::vector<int32_t>&, std::vector<int32_t>&, std::vector<int32_t>[4]);
template void contexts<int64_t>(const Placements<int64_t>&, const int64_t*, const int64_t*, const int64_t*,
                                const int64_t*, const int64_t*, const int64_t*, const Boxes<int64_t>&,
                                std::size_t, const int64_t*, const Boxes<int64_t>&, std::size_t, int64_t,
                                std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>&,
                                std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>[4]);
template void touched<int32_t>(const int32_t*, const int32_t*, const int64_t*, const int64_t*, std::size_t,
                               const Boxes<int32_t>&, int64_t, std::uint8_t*);
template void touched<int64_t>(const int64_t*, const int64_t*, const int64_t*, const int64_t*, std::size_t,
                               const Boxes<int64_t>&, int64_t, std::uint8_t*);

template void fold_both<int32_t>(const Placements<int32_t>&, const Boxes<int32_t>&,
                                 const Boxes<int32_t>&, int32_t* const[4], std::uint8_t*);
template void fold_both<int64_t>(const Placements<int64_t>&, const Boxes<int64_t>&,
                                 const Boxes<int64_t>&, int64_t* const[4], std::uint8_t*);
template void descend<int32_t>(const Placements<int32_t>&, const Boxes<int32_t>&, const int64_t*,
                               const Boxes<int32_t>&, const Boxes<int32_t>&, const int64_t*,
                               std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>&,
                               std::vector<int32_t>&, std::vector<int32_t>&);
template void descend<int64_t>(const Placements<int64_t>&, const Boxes<int64_t>&, const int64_t*,
                               const Boxes<int64_t>&, const Boxes<int64_t>&, const int64_t*,
                               std::vector<int64_t>&, std::vector<int64_t>&, std::vector<int64_t>&,
                               std::vector<int64_t>&, std::vector<int64_t>&);

namespace {

template<class T>
struct HitVectors {
    std::vector<int64_t> group, row, cls;
    std::vector<T> dx, dy;

    WalkHits detach() {
        return {take_tree_column(group), take_tree_column(row), take_tree_column(cls),
                take_tree_column(dx), take_tree_column(dy)};
    }
};

template<class T>
void fold_into(const WalkPlacements& h, const WalkBoxes& a, const WalkBoxes& b,
               void* const sides[4], uint8_t* has) {
    T* columns[4];
    std::transform(sides, sides + 4, columns, [](void* p) { return static_cast<T*>(p); });
    fold_both(h.typed<T>(), a.typed<T>(), b.typed<T>(), columns, has);
}

template<class T>
WalkHits descend_into(const WalkPlacements& h, const WalkBoxes& rows, const int64_t* selected,
                      const WalkBoxes& reach, const WalkBoxes& queries, const int64_t* skip) {
    HitVectors<T> hits;
    descend(h.typed<T>(), rows.typed<T>(), selected, reach.typed<T>(), queries.typed<T>(),
            skip, hits.group, hits.row, hits.cls, hits.dx, hits.dy);
    return hits.detach();
}

} // namespace

void fold_columns(bool wide, const WalkPlacements& h, const WalkBoxes& a, const WalkBoxes& b,
                  void* const sides[4], uint8_t* has) {
    if (wide) fold_into<int64_t>(h, a, b, sides, has);
    else fold_into<int32_t>(h, a, b, sides, has);
}

WalkHits descend_columns(bool wide, const WalkPlacements& h, const WalkBoxes& rows,
                         const int64_t* selected, const WalkBoxes& reach,
                         const WalkBoxes& queries, const int64_t* skip) {
    return wide ? descend_into<int64_t>(h, rows, selected, reach, queries, skip)
                : descend_into<int32_t>(h, rows, selected, reach, queries, skip);
}

namespace {

template<class T>
struct RegionVectors {
    HitVectors<T> hits;
    WalkBoxStorage<T> boxes;

    WalkRegion detach() {
        return {hits.detach(), {boxes.take(0), boxes.take(1), boxes.take(2), boxes.take(3)}};
    }
};

template<class T>
WalkRegion outside_into(const int64_t* qe, const WalkHitInput& input, const WalkBoxes& rows) {
    RegionVectors<T> output;
    auto& hits = output.hits;
    outside_hits(qe, input.group, input.row, input.cls, static_cast<const T*>(input.dx),
                 static_cast<const T*>(input.dy), input.n, rows.typed<T>(),
                 hits.group, hits.row, hits.cls, hits.dx, hits.dy, output.boxes.sides);
    return output.detach();
}

template<class T>
WalkRegion context_into(const WalkPlacements& h, const int64_t* level, const WalkHitInput& input,
                        const WalkBoxes& outside, const int64_t* qe, const WalkBoxes& questions,
                        size_t n_q, int64_t n_rows) {
    RegionVectors<T> output;
    auto& hits = output.hits;
    contexts(h.typed<T>(), level, input.group, input.row, input.cls, static_cast<const T*>(input.dx),
             static_cast<const T*>(input.dy), outside.typed<T>(), input.n, qe, questions.typed<T>(),
             n_q, n_rows, hits.group, hits.row, hits.cls, hits.dx, hits.dy, output.boxes.sides);
    return output.detach();
}

} // namespace

WalkRegion outside_columns(bool wide, const int64_t* qe, const WalkHitInput& input, const WalkBoxes& rows) {
    return wide ? outside_into<int64_t>(qe, input, rows) : outside_into<int32_t>(qe, input, rows);
}

WalkRegion context_columns(bool wide, const WalkPlacements& h, const int64_t* level, const WalkHitInput& input,
                           const WalkBoxes& outside, const int64_t* qe, const WalkBoxes& questions,
                           size_t n_q, int64_t n_rows) {
    return wide ? context_into<int64_t>(h, level, input, outside, qe, questions, n_q, n_rows)
                : context_into<int32_t>(h, level, input, outside, qe, questions, n_q, n_rows);
}

void touched_column(bool wide, const void* x, const void* y, const int64_t* sizes, const int64_t* cells,
                    size_t rings, const WalkBoxes& boxes, int64_t cell_count, uint8_t* result) {
    if (wide)
        touched(static_cast<const int64_t*>(x), static_cast<const int64_t*>(y), sizes, cells,
                rings, boxes.typed<int64_t>(), cell_count, result);
    else
        touched(static_cast<const int32_t*>(x), static_cast<const int32_t*>(y), sizes, cells,
                rings, boxes.typed<int32_t>(), cell_count, result);
}

WalkMatrix matrix_columns(const double* angle, const double* mag, const uint8_t* mirror, size_t n) {
    WalkMatrix result;
    double* values[4];
    for (size_t k = 0; k < 4; ++k) result.entries[k] = projection::output_column(n, values[k]);
    linear_entries_columns(angle, mag, mirror, n, values[0], values[1], values[2], values[3]);
    return result;
}

}  // namespace davinci::hierarchy::liftwalk
