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

#include "bridge/edge_lines.hpp"

#include "api/edge_set.hpp"
#include "bridge/rings.hpp"

#include <parallel/algorithm>

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace davinci::bridge {

namespace {

// A horizontal or vertical edge in the order: its line as one integer (bit 32 set for a
// vertical line, the offset across it in the low 32 bits, biased so that the unsigned
// order is the signed one), the low end along it, and its row.
struct AxisKey {
    std::uint64_t line;
    std::int64_t low;
    std::uint32_t row;
};

// Any other edge in the order: its canonical reduced direction and its row; the offset
// and the low end are computed from the row when two keys are compared.
struct SlopedKey {
    std::int64_t ux, uy;
    std::uint32_t row;
};

constexpr std::uint64_t kVerticalLine = std::uint64_t{1} << 32;

// row_start at the rows where a 32-bit product would wrap, checked by every build (a
// test of the index alone, without 2^30 rows to hold)
static_assert(row_start((std::uint32_t{1} << 30) - 1) == (std::size_t{1} << 32) - 4);
static_assert(row_start(std::uint32_t{1} << 30) == std::size_t{1} << 32);
static_assert(row_start(std::numeric_limits<std::uint32_t>::max() - 1) == std::size_t{0x3fffffff8});

// Below this many keys the order is sorted on one thread: waking a team costs more.
constexpr std::size_t kParallelSortGrain = std::size_t{1} << 16;

// Sorts [first, last) by `less`, on the OpenMP team when the range is large -- the
// in-place parallel quicksort, so no second buffer of keys is allocated (the default
// parallel mergesort copies all 24 B per key once more). Every comparator here is a
// total order (the row breaks the last tie), so the result is the same however the
// work is split.
template <class It, class Less>
void sort_keys(It first, It last, Less less) {
    if (static_cast<std::size_t>(last - first) >= kParallelSortGrain) {
        __gnu_parallel::sort(first, last, less, __gnu_parallel::balanced_quicksort_tag());
    } else {
        std::sort(first, last, less);
    }
}

// `value` as an unsigned 32-bit number in the same order.
std::uint64_t biased(std::int32_t value) {
    return static_cast<std::uint64_t>(static_cast<std::uint32_t>(value) ^ 0x80000000u);
}

// Calls `visit` for every chain of `count` keys already ordered by line and low end.
// `same_line(a, b)`, `low(k)` and `high(k)` read a key; `direction(k)` gives the line's
// canonical direction. One pass; `members` holds one chain's rows at a time.
template <class Key, class SameLine, class Low, class High, class Direction>
void visit_chains(const std::vector<Key>& keys, SameLine same_line, Low low, High high, Direction direction,
                  const std::function<void(const LineChain&)>& visit, std::vector<std::uint32_t>& members) {
    std::size_t i = 0;
    while (i < keys.size()) {
        auto reach = high(keys[i]);
        std::size_t j = i + 1;
        while (j < keys.size() && same_line(keys[i], keys[j]) && low(keys[j]) <= reach) {
            reach = std::max(reach, high(keys[j]));
            ++j;
        }
        members.clear();
        for (std::size_t k = i; k < j; ++k) members.push_back(keys[k].row);
        LineChain chain;
        direction(keys[i], chain.ux, chain.uy);
        chain.members = members.data();
        chain.count = members.size();
        visit(chain);
        i = j;
    }
}

}  // namespace

void for_each_line_chain(const std::vector<std::int32_t>& rows,
                         const std::function<void(const LineChain&)>& visit,
                         std::vector<std::uint32_t>* degenerate) {
    const std::size_t n = rows.size() / 4u;
    auto at = [&](std::uint32_t row, int c) { return static_cast<std::int64_t>(rows[row_start(row) + c]); };
    std::size_t sloped_count = 0;
    for (std::size_t e = 0; e < n; ++e) {
        sloped_count += (rows[4 * e] != rows[4 * e + 2] && rows[4 * e + 1] != rows[4 * e + 3]) ? 1u : 0u;
    }
    std::vector<AxisKey> axis;
    std::vector<SlopedKey> sloped;
    axis.reserve(n - sloped_count);
    sloped.reserve(sloped_count);
    for (std::size_t e = 0; e < n; ++e) {
        const auto row = static_cast<std::uint32_t>(e);
        const std::int64_t dx = at(row, 2) - at(row, 0), dy = at(row, 3) - at(row, 1);
        if (dx == 0 && dy == 0) {
            if (degenerate != nullptr) degenerate->push_back(row);
        } else if (dy == 0) {
            axis.push_back(AxisKey{biased(rows[4 * e + 1]), std::min(at(row, 0), at(row, 2)), row});
        } else if (dx == 0) {
            axis.push_back(AxisKey{kVerticalLine | biased(rows[4 * e]), std::min(at(row, 1), at(row, 3)), row});
        } else {
            const std::int64_t g = std::gcd(dx, dy);
            std::int64_t ux = dx / g, uy = dy / g;
            if (ux < 0) {
                ux = -ux;
                uy = -uy;
            }
            sloped.push_back(SlopedKey{ux, uy, row});
        }
    }
    std::vector<std::uint32_t> members;

    // horizontal and vertical lines: integer keys
    sort_keys(axis.begin(), axis.end(), [](const AxisKey& l, const AxisKey& r) {
        if (l.line != r.line) return l.line < r.line;
        if (l.low != r.low) return l.low < r.low;
        return l.row < r.row;
    });
    auto axis_high = [&](const AxisKey& k) {
        const int c = (k.line & kVerticalLine) ? 1 : 0;  // along y on a vertical line, else x
        return std::max(at(k.row, c), at(k.row, c + 2));
    };
    visit_chains(
        axis, [](const AxisKey& a, const AxisKey& b) { return a.line == b.line; },
        [](const AxisKey& k) { return k.low; }, axis_high,
        [](const AxisKey& k, std::int64_t& ux, std::int64_t& uy) {
            const bool vertical = (k.line & kVerticalLine) != 0;
            ux = vertical ? 0 : 1;
            uy = vertical ? 1 : 0;
        },
        visit, members);
    std::vector<AxisKey>().swap(axis);

    // every other line: exact 128-bit offsets and positions
    auto offset = [&](const SlopedKey& k) {
        return static_cast<__int128>(k.ux) * at(k.row, 1) - static_cast<__int128>(k.uy) * at(k.row, 0);
    };
    auto along = [&](const SlopedKey& k, int end) {
        return static_cast<__int128>(k.ux) * at(k.row, end) + static_cast<__int128>(k.uy) * at(k.row, end + 1);
    };
    auto low = [&](const SlopedKey& k) { return std::min(along(k, 0), along(k, 2)); };
    auto high = [&](const SlopedKey& k) { return std::max(along(k, 0), along(k, 2)); };
    sort_keys(sloped.begin(), sloped.end(), [&](const SlopedKey& l, const SlopedKey& r) {
        if (l.ux != r.ux) return l.ux < r.ux;
        if (l.uy != r.uy) return l.uy < r.uy;
        const __int128 lo = offset(l), ro = offset(r);
        if (lo != ro) return lo < ro;
        const __int128 la = low(l), ra = low(r);
        if (la != ra) return la < ra;
        return l.row < r.row;
    });
    visit_chains(
        sloped,
        [&](const SlopedKey& a, const SlopedKey& b) { return a.ux == b.ux && a.uy == b.uy && offset(a) == offset(b); },
        low, high,
        [](const SlopedKey& k, std::int64_t& ux, std::int64_t& uy) {
            ux = k.ux;
            uy = k.uy;
        },
        visit, members);
}

// THE MERGED READING, written in place. The signed count along each line is swept over the
// ends of one chain's members: read from low to high, an edge's start raises the count by
// one and its end lowers it by one, so an edge running the line's way adds +1 over its
// stretch and one running against it -1, and every change of the count's sign closes one
// merged edge and opens the next.
// Row placement keeps the order stable, so a consumer that names rows (a selection's
// reference) sees nothing move where nothing merged: each merged edge takes the earliest
// row among the members it overlaps that no earlier merged edge of the chain took, a new
// row after all the others when none is left; the members left without an edge go.
// THE POINTS OF A MERGED READING: a zero-length row lies on no line, so the chains never see
// it. It stays only where no merged edge holds its point -- one copy per point -- and goes
// where a merged edge holds it, at an end as well as inside. Run on the rows once the chains
// are merged. Rows: the survivors keep their order. Returns whether any row was removed.
// Cost: nothing past one scan when there is no zero-length row; otherwise 8 B per point
// twice (two sorted orders) and 1 B per point, and per non-degenerate edge a binary search
// plus the points it holds -- a sloped edge reads the fewer of its own lattice points and the
// points in its x range.
bool drop_held_points(std::vector<std::int32_t>& rows) {
    const std::size_t n = rows.size() / 4u;
    auto is_point = [&](std::size_t r) { return rows[4 * r] == rows[4 * r + 2] && rows[4 * r + 1] == rows[4 * r + 3]; };
    std::vector<std::uint32_t> by_xy;  // the point rows, ordered by (x, y)
    for (std::size_t r = 0; r < n; ++r) {
        if (is_point(r)) by_xy.push_back(static_cast<std::uint32_t>(r));
    }
    if (by_xy.empty()) return false;
    auto xy = [&](std::uint32_t r) { return std::make_tuple(rows[row_start(r)], rows[row_start(r) + 1], r); };
    auto yx = [&](std::uint32_t r) { return std::make_tuple(rows[row_start(r) + 1], rows[row_start(r)], r); };
    std::sort(by_xy.begin(), by_xy.end(), [&](std::uint32_t a, std::uint32_t b) { return xy(a) < xy(b); });
    std::vector<std::uint32_t> by_yx(by_xy);  // ordered by (y, x), for horizontal edges
    std::sort(by_yx.begin(), by_yx.end(), [&](std::uint32_t a, std::uint32_t b) { return yx(a) < yx(b); });
    std::vector<std::uint8_t> drop(n, 0);
    // a repeated point is one point: the first row of each (x, y) stays
    for (std::size_t k = 1; k < by_xy.size(); ++k) {
        const std::uint32_t a = by_xy[k - 1], b = by_xy[k];
        if (rows[row_start(a)] == rows[row_start(b)] && rows[row_start(a) + 1] == rows[row_start(b) + 1]) drop[b] = 1;
    }
    // the points of `order` (sorted by (major, minor)) whose major is `major` and minor in [lo, hi]
    auto drop_range = [&](const std::vector<std::uint32_t>& order, int major_at, std::int32_t major, std::int32_t lo,
                          std::int32_t hi) {
        auto key = [&](std::uint32_t r) {
            return std::make_pair(rows[row_start(r) + major_at], rows[row_start(r) + 1 - major_at]);
        };
        auto it = std::lower_bound(order.begin(), order.end(), std::make_pair(major, lo),
                                   [&](std::uint32_t r, const std::pair<std::int32_t, std::int32_t>& v) {
                                       return key(r) < v;
                                   });
        for (; it != order.end() && key(*it) <= std::make_pair(major, hi); ++it) drop[*it] = 1;
    };
    for (std::size_t r = 0; r < n; ++r) {
        if (is_point(r)) continue;
        const std::int32_t x1 = rows[4 * r], y1 = rows[4 * r + 1], x2 = rows[4 * r + 2], y2 = rows[4 * r + 3];
        const std::int32_t xlo = std::min(x1, x2), xhi = std::max(x1, x2);
        if (y1 == y2) {
            drop_range(by_yx, 1, y1, xlo, xhi);
        } else if (x1 == x2) {
            drop_range(by_xy, 0, x1, std::min(y1, y2), std::max(y1, y2));
        } else {
            // a sloped edge holds exactly the lattice points a + k u, u its reduced direction
            const std::int64_t dx = static_cast<std::int64_t>(x2) - x1, dy = static_cast<std::int64_t>(y2) - y1;
            const std::int64_t g = std::gcd(dx < 0 ? -dx : dx, dy < 0 ? -dy : dy);
            const std::int64_t ux = dx / g, uy = dy / g;
            auto first = std::lower_bound(by_xy.begin(), by_xy.end(), xlo,
                                          [&](std::uint32_t p, std::int32_t v) { return rows[row_start(p)] < v; });
            auto last = std::upper_bound(by_xy.begin(), by_xy.end(), xhi,
                                         [&](std::int32_t v, std::uint32_t p) { return v < rows[row_start(p)]; });
            if (static_cast<std::int64_t>(last - first) <= g + 1) {
                for (auto it = first; it != last; ++it) {
                    const std::int64_t px = rows[row_start(*it)] - static_cast<std::int64_t>(x1);
                    const std::int64_t py = rows[row_start(*it) + 1] - static_cast<std::int64_t>(y1);
                    const std::int32_t yv = rows[row_start(*it) + 1];
                    const bool on_line = static_cast<__int128>(px) * uy == static_cast<__int128>(py) * ux;
                    if (on_line && std::min(y1, y2) <= yv && yv <= std::max(y1, y2)) drop[*it] = 1;
                }
            } else {
                for (std::int64_t k = 0; k <= g; ++k) {
                    drop_range(by_xy, 0, static_cast<std::int32_t>(x1 + k * ux), static_cast<std::int32_t>(y1 + k * uy),
                               static_cast<std::int32_t>(y1 + k * uy));
                }
            }
        }
    }
    std::size_t kept = 0;
    for (std::size_t r = 0; r < n; ++r) {
        if (drop[r]) continue;
        for (int c = 0; c < 4; ++c) rows[4 * kept + c] = rows[4 * r + c];
        ++kept;
    }
    if (kept == n) return false;
    rows.resize(4 * kept);
    return true;
}

namespace {

// The chain sweep of merge_edges_on_lines without the compaction. Rewrites the chains'
// rows of `rows` in place, sets `removed[r]` for every row left without a merged edge
// (`removed` stays empty when no chain has two members, else it has one entry per row),
// and appends to `appended` the merged edges no member row took, in the order the chains
// are visited. Returns whether any row was rewritten, removed or added. Zero-length rows
// are not touched. Memory: see merge_edges_on_lines.
bool merge_chains(std::vector<std::int32_t>& rows, std::vector<std::uint8_t>& removed,
                  std::vector<std::int32_t>& appended) {
    const std::size_t n = rows.size() / 4u;
    bool changed = false;
    // one end of a member: its position along the line, the point, and the change
    // of the count there (+1 at the member's start, -1 at its end)
    struct End {
        __int128 at;
        std::int32_t x, y;
        int change;
    };
    // one merged edge: its low and high ends along the line, the way it runs, and
    // the row it takes
    struct Merged {
        __int128 lo, hi;
        std::int32_t lx, ly, hx, hy;
        int way;
        std::uint32_t row;
    };
    std::vector<End> ends;
    std::vector<Merged> merged;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> overlaps;  // (merged edge, member row)
    constexpr std::uint32_t kNoRow = std::numeric_limits<std::uint32_t>::max();
    auto start_of = [&](const LineChain& chain, std::uint32_t r) {
        return chain.along(rows[row_start(r)], rows[row_start(r) + 1]);
    };
    auto end_of = [&](const LineChain& chain, std::uint32_t r) {
        return chain.along(rows[row_start(r) + 2], rows[row_start(r) + 3]);
    };
    for_each_line_chain(rows, [&](const LineChain& chain) {
        if (chain.count == 1) {
            return;  // a lone edge stays as it is
        }
        ends.clear();
        for (std::size_t k = 0; k < chain.count; ++k) {
            const std::uint32_t r = chain.members[k];
            ends.push_back(End{start_of(chain, r), rows[row_start(r)], rows[row_start(r) + 1], 1});
            ends.push_back(End{end_of(chain, r), rows[row_start(r) + 2], rows[row_start(r) + 3], -1});
        }
        std::sort(ends.begin(), ends.end(), [](const End& l, const End& r) { return l.at < r.at; });
        merged.clear();
        int count = 0;
        Merged open{};
        for (std::size_t e = 0; e < ends.size();) {
            const End& here = ends[e];  // every end at this position is this point
            int next = count;
            for (; e < ends.size() && ends[e].at == here.at; ++e) next += ends[e].change;
            const int before = (count > 0) - (count < 0);
            const int after = (next > 0) - (next < 0);
            if (before != after) {
                if (before != 0) {
                    open.hi = here.at;
                    open.hx = here.x;
                    open.hy = here.y;
                    merged.push_back(open);
                }
                if (after != 0) open = Merged{here.at, here.at, here.x, here.y, here.x, here.y, after, kNoRow};
            }
            count = next;
        }
        // each merged edge's overlapping members (a positive length in common), by a
        // binary search per member over the merged edges, which are disjoint and sorted
        overlaps.clear();
        for (std::size_t k = 0; k < chain.count; ++k) {
            const std::uint32_t r = chain.members[k];
            const __int128 lo = std::min(start_of(chain, r), end_of(chain, r));
            const __int128 hi = std::max(start_of(chain, r), end_of(chain, r));
            auto m = std::partition_point(merged.begin(), merged.end(), [&](const Merged& s) { return s.hi <= lo; });
            for (; m != merged.end() && m->lo < hi; ++m) {
                overlaps.emplace_back(static_cast<std::uint32_t>(m - merged.begin()), r);
            }
        }
        std::sort(overlaps.begin(), overlaps.end());
        if (removed.empty()) removed.assign(n, 0);
        for (std::size_t k = 0; k < chain.count; ++k) removed[chain.members[k]] = 1;
        for (std::size_t o = 0; o < overlaps.size(); ++o) {
            Merged& s = merged[overlaps[o].first];
            if (s.row == kNoRow && removed[overlaps[o].second]) {
                s.row = overlaps[o].second;
                removed[s.row] = 0;
            }
        }
        for (const Merged& s : merged) {
            const std::int32_t edge[4] = {s.way > 0 ? s.lx : s.hx, s.way > 0 ? s.ly : s.hy, s.way > 0 ? s.hx : s.lx,
                                          s.way > 0 ? s.hy : s.ly};
            if (s.row == kNoRow) {
                appended.insert(appended.end(), edge, edge + 4);
                changed = true;
            } else {
                auto at = rows.begin() + static_cast<std::ptrdiff_t>(row_start(s.row));
                changed = changed || !std::equal(edge, edge + 4, at);
                std::copy(edge, edge + 4, at);
            }
        }
        for (std::size_t k = 0; k < chain.count && !changed; ++k) changed = removed[chain.members[k]] != 0;
    }, nullptr);  // zero-length rows stay where they are: drop_held_points decides them
    return changed;
}

}  // namespace

bool merge_edges_on_lines(std::vector<std::int32_t>& rows) {
    const std::size_t n = rows.size() / 4u;
    std::vector<std::uint8_t> removed;
    std::vector<std::int32_t> appended;
    const bool changed = merge_chains(rows, removed, appended);
    if (changed) {
        std::size_t kept = 0;
        for (std::size_t e = 0; e < n; ++e) {
            if (removed[e]) continue;
            for (int c = 0; c < 4; ++c) rows[4 * kept + c] = rows[4 * e + c];
            ++kept;
        }
        rows.resize(4 * kept);
        rows.insert(rows.end(), appended.begin(), appended.end());
    }
    return drop_held_points(rows) || changed;
}

namespace {

// An edge set's rows read in place: its cache file mapped read-only. The cache is a
// memory file whose pages are resident already, so the mapping copies nothing (a page
// table entry per 256 edges). `rows()` is null when the file cannot be mapped (the
// caller then reads a copy); the mapping is released with the object.
class MappedEdgeRows {
public:
    // Maps the first 16 B x `edges.size()` of the set's cache. Precondition: the set's
    // writes are finalized.
    explicit MappedEdgeRows(api::EdgeSet& edges) : m_count(edges.size()) {
        if (m_count == 0) return;
        const int fd = ::open(edges.path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return;
        struct stat info {};
        const std::size_t bytes = m_count * 4u * sizeof(std::int32_t);
        if (::fstat(fd, &info) == 0 && static_cast<std::size_t>(info.st_size) >= bytes) {
            void* base = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
            if (base != MAP_FAILED) {
                m_base = base;
                m_bytes = bytes;
            }
        }
        ::close(fd);  // the mapping keeps the file alive
    }
    ~MappedEdgeRows() {
        if (m_base != nullptr) ::munmap(m_base, m_bytes);
    }
    MappedEdgeRows(const MappedEdgeRows&) = delete;
    MappedEdgeRows& operator=(const MappedEdgeRows&) = delete;

    // Row r at rows()[4r .. 4r + 4): x1, y1, x2, y2 as stored; null when not mapped.
    const std::int32_t* rows() const { return static_cast<const std::int32_t*>(m_base); }
    std::size_t count() const { return m_count; }

private:
    void* m_base = nullptr;
    std::size_t m_bytes = 0;
    std::size_t m_count = 0;
};

// A 64-bit value scrambled so that its low bits depend on all of its bits (the
// splitmix64 finaliser): spreads line keys that differ by a regular pitch evenly over
// the partitions.
std::uint64_t scrambled(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

// The exact name of a sloped line: its canonical reduced direction and its offset.
struct SlopedLine {
    std::int64_t ux, uy;
    __int128 offset;
    bool operator<(const SlopedLine& other) const {
        return std::tie(ux, uy, offset) < std::tie(other.ux, other.uy, other.offset);
    }
    bool operator==(const SlopedLine& other) const {
        return ux == other.ux && uy == other.uy && offset == other.offset;
    }
};

// Where one row lies: on a horizontal or vertical line (`axis_line`, the AxisKey line
// value), on a sloped line (`sloped`), or nowhere (a zero-length row).
struct RowLine {
    enum Kind { kPoint, kAxis, kSloped } kind;
    std::uint64_t axis_line = 0;
    SlopedLine sloped{};
    bool runs_canonical_way = false;  // the edge runs the line's canonical direction
};

// Names the line of the row at `row` (x1, y1, x2, y2). O(1) for horizontal and vertical
// rows, a gcd for a sloped one.
RowLine line_of_row(const std::int32_t* row) {
    RowLine out{RowLine::kPoint};
    const std::int64_t dx = static_cast<std::int64_t>(row[2]) - row[0];
    const std::int64_t dy = static_cast<std::int64_t>(row[3]) - row[1];
    if (dx == 0 && dy == 0) return out;
    if (dy == 0) {
        out.kind = RowLine::kAxis;
        out.axis_line = biased(row[1]);
        out.runs_canonical_way = dx > 0;
    } else if (dx == 0) {
        out.kind = RowLine::kAxis;
        out.axis_line = kVerticalLine | biased(row[0]);
        out.runs_canonical_way = dy > 0;
    } else {
        const std::int64_t g = std::gcd(dx, dy);
        std::int64_t ux = dx / g, uy = dy / g;
        if (ux < 0) {
            ux = -ux;
            uy = -uy;
        }
        out.kind = RowLine::kSloped;
        out.sloped = SlopedLine{ux, uy, static_cast<__int128>(ux) * row[1] - static_cast<__int128>(uy) * row[0]};
        out.runs_canonical_way = dx > 0;
    }
    return out;
}

// A hash of a line's exact name (not of a point row).
std::uint64_t line_hash(const RowLine& line) {
    if (line.kind == RowLine::kAxis) return scrambled(line.axis_line);
    const auto low = static_cast<std::uint64_t>(line.sloped.offset);
    const auto high = static_cast<std::uint64_t>(line.sloped.offset >> 64);
    return scrambled(scrambled(scrambled(static_cast<std::uint64_t>(line.sloped.ux)) ^
                               static_cast<std::uint64_t>(line.sloped.uy)) ^
                     low) ^
           scrambled(high);
}

// The partition (of `parts`) a line falls in; a line never spans two.
std::size_t partition_of(const RowLine& line, std::size_t parts) {
    if (parts == 1) return 0;
    return static_cast<std::size_t>(line_hash(line) % parts);
}

// One horizontal or vertical row in the check: its line with the way bit below it, and
// its low and high ends along the line. 16 B.
struct AxisProbe {
    std::uint64_t line_and_way;
    std::int32_t low, high;
    std::uint64_t line() const { return line_and_way >> 1; }
    bool way() const { return (line_and_way & 1u) != 0; }
};

// One sloped row in the check: its line's direction and its row; the offset and the ends
// are computed from the mapped row when two probes are compared. 24 B.
struct SlopedProbe {
    std::int64_t ux, uy;
    std::uint32_t row;
};

// Whether two rows that follow each other on one line, in order of their low ends, start
// a change of that line in the merged reading -- given that no earlier pair of the line
// did, so that `before` reaches furthest of all the rows before `after`. They do when they
// share a positive length (a duplicate, an overlap or a cancellation) or when they meet
// end to end running the same way (a join). Two rows meeting end to end running opposite
// ways stay two; rows that do not meet are in different chains.
bool pair_changes_line(__int128 before_high, bool before_way, __int128 after_low, bool after_way) {
    return after_low < before_high || (after_low == before_high && after_way == before_way);
}

// What the check found: the lines whose merged reading differs from their rows.
struct MergingLines {
    bool has_points = false;          // a zero-length row: the check stopped, the full merge decides
    std::vector<std::uint64_t> axis;  // horizontal / vertical lines, sorted
    std::vector<SlopedLine> sloped;   // sloped lines, sorted
    std::size_t member_rows = 0;      // the rows on those lines
    bool any() const { return has_points || !axis.empty() || !sloped.empty(); }
};

// THE CHECK "DOES ANYTHING MERGE?", exact, over the mapped rows: a line's merged reading
// differs from its rows exactly when, in order of low ends, two of its rows share a
// positive length or meet end to end running the same way (pair_changes_line): with
// neither, every chain of the line alternates its way at each meeting point, so the merge
// gives back each row as it is, in its row. A zero-length row stops the check (`has_points`).
// The lines are split into `parts` partitions by a hash of their exact name, so a line is
// never split; each partition is one pass over the rows that keeps only that partition's
// rows as probes, sorts them and scans each line. Memory: the largest partition's probes,
// one buffer at a time (16 B a horizontal / vertical row, 24 B a sloped one: about
// 16 B x n / parts) plus 8 B per merging horizontal / vertical line and 32 B per merging
// sloped line; nothing per row of the set. Time: one scan for zero-length rows, then per partition two scans of the rows
// (a count and a fill, each split over the OpenMP team past 65,536 rows) and the sort,
// O(parts x n + n log n) in all.
MergingLines find_merging_lines(const std::int32_t* rows, std::size_t count, std::size_t parts) {
    MergingLines found;
    std::vector<AxisProbe> axis;
    std::vector<SlopedProbe> sloped;
    auto at = [&](std::uint32_t row, int c) { return static_cast<std::int64_t>(rows[row_start(row) + c]); };
    auto along = [&](const SlopedProbe& p, int end) {
        return static_cast<__int128>(p.ux) * at(p.row, end) + static_cast<__int128>(p.uy) * at(p.row, end + 1);
    };
    auto offset = [&](const SlopedProbe& p) {
        return static_cast<__int128>(p.ux) * at(p.row, 1) - static_cast<__int128>(p.uy) * at(p.row, 0);
    };
    auto low = [&](const SlopedProbe& p) { return std::min(along(p, 0), along(p, 2)); };
    auto high = [&](const SlopedProbe& p) { return std::max(along(p, 0), along(p, 2)); };
    bool has_points = false;
#pragma omp parallel for schedule(static) reduction(|| : has_points) if (count >= kParallelSortGrain)
    for (std::size_t e = 0; e < count; ++e) {
        const std::int32_t* row = rows + 4 * e;
        has_points = has_points || (row[0] == row[2] && row[1] == row[3]);
    }
    if (has_points) {
        found.has_points = true;
        return found;
    }
    // per thread: how many probes of each kind its stretch of rows gives the partition
    const int max_threads = omp_get_max_threads();
    std::vector<std::size_t> axis_from(static_cast<std::size_t>(max_threads) + 1);
    std::vector<std::size_t> sloped_from(static_cast<std::size_t>(max_threads) + 1);
    for (std::size_t part = 0; part < parts; ++part) {
        // count, then fill at each thread's offset: the probes come out in row order, and
        // the vectors are sized to the partition before any is written
#pragma omp parallel num_threads(max_threads) if (count >= kParallelSortGrain)
        {
            const auto threads = static_cast<std::size_t>(omp_get_num_threads());
            const auto thread = static_cast<std::size_t>(omp_get_thread_num());
            const std::size_t first = count * thread / threads, last = count * (thread + 1) / threads;
            std::size_t axis_here = 0, sloped_here = 0;
            for (std::size_t e = first; e < last; ++e) {
                const RowLine line = line_of_row(rows + 4 * e);
                if (partition_of(line, parts) != part) continue;
                (line.kind == RowLine::kAxis ? axis_here : sloped_here) += 1;
            }
            axis_from[thread + 1] = axis_here;
            sloped_from[thread + 1] = sloped_here;
#pragma omp barrier
#pragma omp single
            {
                axis_from[0] = sloped_from[0] = 0;
                for (std::size_t t = 0; t < threads; ++t) {
                    axis_from[t + 1] += axis_from[t];
                    sloped_from[t + 1] += sloped_from[t];
                }
                // the earlier partition's probes are spent: a vector that must grow lets
                // its buffer go first, so the old and the new buffer are never held
                // together and the check holds one partition, not two
                if (axis_from[threads] > axis.capacity()) std::vector<AxisProbe>().swap(axis);
                if (sloped_from[threads] > sloped.capacity()) std::vector<SlopedProbe>().swap(sloped);
                axis.resize(axis_from[threads]);
                sloped.resize(sloped_from[threads]);
            }
            std::size_t next_axis = axis_from[thread], next_sloped = sloped_from[thread];
            for (std::size_t e = first; e < last; ++e) {
                const std::int32_t* row = rows + 4 * e;
                const RowLine line = line_of_row(row);
                if (partition_of(line, parts) != part) continue;
                if (line.kind == RowLine::kAxis) {
                    const int along_c = (line.axis_line & kVerticalLine) ? 1 : 0;
                    axis[next_axis++] = AxisProbe{(line.axis_line << 1) | (line.runs_canonical_way ? 1u : 0u),
                                                  std::min(row[along_c], row[along_c + 2]),
                                                  std::max(row[along_c], row[along_c + 2])};
                } else {
                    sloped[next_sloped++] =
                        SlopedProbe{line.sloped.ux, line.sloped.uy, static_cast<std::uint32_t>(e)};
                }
            }
        }
        // by line, then low end; the rest only makes the order total
        sort_keys(axis.begin(), axis.end(), [](const AxisProbe& l, const AxisProbe& r) {
            if (l.line() != r.line()) return l.line() < r.line();
            return std::tie(l.low, l.high, l.line_and_way) < std::tie(r.low, r.high, r.line_and_way);
        });
        for (std::size_t i = 0; i < axis.size();) {
            std::size_t j = i + 1;
            bool changes = false;
            for (; j < axis.size() && axis[j].line() == axis[i].line(); ++j) {
                changes = changes || pair_changes_line(axis[j - 1].high, axis[j - 1].way(), axis[j].low, axis[j].way());
            }
            if (changes) {
                found.axis.push_back(axis[i].line());
                found.member_rows += j - i;
            }
            i = j;
        }
        sort_keys(sloped.begin(), sloped.end(), [&](const SlopedProbe& l, const SlopedProbe& r) {
            if (l.ux != r.ux) return l.ux < r.ux;
            if (l.uy != r.uy) return l.uy < r.uy;
            const __int128 lo = offset(l), ro = offset(r);
            if (lo != ro) return lo < ro;
            const __int128 la = low(l), ra = low(r);
            if (la != ra) return la < ra;
            return l.row < r.row;
        });
        auto same_line = [&](const SlopedProbe& a, const SlopedProbe& b) {
            return a.ux == b.ux && a.uy == b.uy && offset(a) == offset(b);
        };
        auto way = [&](const SlopedProbe& p) { return at(p.row, 2) > at(p.row, 0); };
        for (std::size_t i = 0; i < sloped.size();) {
            std::size_t j = i + 1;
            bool changes = false;
            for (; j < sloped.size() && same_line(sloped[i], sloped[j]); ++j) {
                changes = changes || pair_changes_line(high(sloped[j - 1]), way(sloped[j - 1]), low(sloped[j]),
                                                       way(sloped[j]));
            }
            if (changes) {
                found.sloped.push_back(SlopedLine{sloped[i].ux, sloped[i].uy, offset(sloped[i])});
                found.member_rows += j - i;
            }
            i = j;
        }
    }
    std::sort(found.axis.begin(), found.axis.end());
    std::sort(found.sloped.begin(), found.sloped.end());
    return found;
}

// Membership in the changing lines, for one scan of every row: a bitmap of 2^20 bits
// (128 KiB) indexed by the line's hash rejects almost every row of an unchanged line with
// one bit test; a row whose bit is set is confirmed by a binary search over the lines.
class ChangingLineFilter {
public:
    explicit ChangingLineFilter(const MergingLines& lines) : m_lines(lines), m_bits(kBits / 64, 0) {
        for (std::uint64_t axis_line : lines.axis) mark(RowLine{RowLine::kAxis, axis_line});
        for (const SlopedLine& sloped : lines.sloped) mark(RowLine{RowLine::kSloped, 0, sloped});
    }

    // Whether the (non-degenerate) row at `row` lies on one of the changing lines.
    bool holds(const std::int32_t* row) const {
        const RowLine line = line_of_row(row);
        const std::uint64_t bit = line_hash(line) & (kBits - 1);
        if ((m_bits[bit / 64] >> (bit % 64) & 1u) == 0) return false;
        if (line.kind == RowLine::kAxis) {
            return std::binary_search(m_lines.axis.begin(), m_lines.axis.end(), line.axis_line);
        }
        return std::binary_search(m_lines.sloped.begin(), m_lines.sloped.end(), line.sloped);
    }

private:
    static constexpr std::uint64_t kBits = std::uint64_t{1} << 20;
    void mark(const RowLine& line) {
        const std::uint64_t bit = line_hash(line) & (kBits - 1);
        m_bits[bit / 64] |= std::uint64_t{1} << (bit % 64);
    }
    const MergingLines& m_lines;
    std::vector<std::uint64_t> m_bits;
};

// Edges per block when a merged set is written from the mapped rows: 1 MiB.
constexpr std::size_t kWriteBlockEdges = std::size_t{1} << 16;

// A new set keyed like `edges` over `rows` (x1, y1, x2, y2 int32 rows).
std::unique_ptr<api::EdgeSet> set_over_rows(const api::EdgeSet& edges, const std::vector<std::int32_t>& rows) {
    auto out = std::make_unique<api::EdgeSet>(edges.layer_key());
    out->append_raw_edges(rows.data(), rows.size() / 4u);
    out->finalize_writes();
    return out;
}

// The whole merge over a copy of every row (16 B per edge read, then the merge's own
// transient): read from the mapping when there is one, else from the cache file.
std::unique_ptr<api::EdgeSet> merged_by_copy(api::EdgeSet& edges, const MappedEdgeRows* mapped) {
    std::vector<std::int32_t> rows;
    if (mapped != nullptr && mapped->rows() != nullptr) {
        rows.assign(mapped->rows(), mapped->rows() + 4 * mapped->count());
    } else {
        edges_from_edge_set(edges, false, rows);
    }
    if (!merge_edges_on_lines(rows)) return nullptr;
    return set_over_rows(edges, rows);
}

// The merge of the rows on `lines` only -- the same set, row for row, as merged_by_copy:
// a line's chains are merged from its own rows alone, in the same order (the rows keep
// their relative order), every other row stays as it is, and with no zero-length row
// nothing else changes. Gathers the rows on `lines` (16 B + a 4 B row number each; one
// scan, split over the OpenMP team: a count, then a fill in row order) and merges them;
// then writes the new set: each run of untouched rows straight from the mapping, each
// gathered row's merged form (or nothing, for a removed one) in its place through a 1 MiB
// block, and the merged edges no row took after all of them. Precondition: the check found
// no zero-length row.
std::unique_ptr<api::EdgeSet> merged_on_lines(const api::EdgeSet& edges, const MappedEdgeRows& mapped,
                                             const MergingLines& lines) {
    const std::int32_t* rows = mapped.rows();
    const std::size_t count = mapped.count();
    const ChangingLineFilter filter(lines);
    std::vector<std::uint32_t> where;  // the gathered rows' numbers in the set, ascending
    std::vector<std::int32_t> gathered;
    const int max_threads = omp_get_max_threads();
    std::vector<std::size_t> from(static_cast<std::size_t>(max_threads) + 1);
#pragma omp parallel num_threads(max_threads) if (count >= kParallelSortGrain)
    {
        const auto threads = static_cast<std::size_t>(omp_get_num_threads());
        const auto thread = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t first = count * thread / threads, last = count * (thread + 1) / threads;
        std::size_t here = 0;
        for (std::size_t e = first; e < last; ++e) here += filter.holds(rows + 4 * e) ? 1u : 0u;
        from[thread + 1] = here;
#pragma omp barrier
#pragma omp single
        {
            from[0] = 0;
            for (std::size_t t = 0; t < threads; ++t) from[t + 1] += from[t];
            where.resize(from[threads]);
            gathered.resize(4 * from[threads]);
        }
        std::size_t next = from[thread];
        for (std::size_t e = first; e < last; ++e) {
            if (!filter.holds(rows + 4 * e)) continue;
            where[next] = static_cast<std::uint32_t>(e);
            std::copy(rows + 4 * e, rows + 4 * e + 4, gathered.begin() + 4 * static_cast<std::ptrdiff_t>(next));
            ++next;
        }
    }
    std::vector<std::uint8_t> removed;
    std::vector<std::int32_t> appended;
    if (!merge_chains(gathered, removed, appended)) return nullptr;
    auto out = std::make_unique<api::EdgeSet>(edges.layer_key());
    std::vector<std::int32_t> block;
    block.reserve(4 * kWriteBlockEdges);
    auto flush = [&]() {
        out->append_raw_edges(block.data(), block.size() / 4u);
        block.clear();
    };
    auto put = [&](const std::int32_t* source, std::size_t edge_count) {
        if (edge_count >= kWriteBlockEdges) {  // a long run goes straight from its source
            flush();
            out->append_raw_edges(source, edge_count);
            return;
        }
        if (block.size() / 4u + edge_count > kWriteBlockEdges) flush();
        block.insert(block.end(), source, source + 4 * edge_count);
    };
    std::size_t done = 0;  // the set's rows before this one are written or dropped
    for (std::size_t g = 0; g < where.size(); ++g) {
        put(rows + 4 * done, where[g] - done);
        if (removed.empty() || !removed[g]) put(gathered.data() + 4 * g, 1);
        done = std::size_t{where[g]} + 1;
    }
    put(rows + 4 * done, count - done);
    flush();
    out->append_raw_edges(appended.data(), appended.size() / 4u);
    out->finalize_writes();
    return out;
}

}  // namespace

// Answers "does anything merge?" first, over the set's rows mapped in place; writes a new
// set only when something does, rebuilding only the lines that change. The rows never
// leave the geometry core's own direction, and the merge is the same whichever way every
// edge runs, so nothing is reversed.
std::unique_ptr<api::EdgeSet> merged_edge_set(api::EdgeSet& edges, std::size_t check_budget_bytes) {
    const std::size_t count = edges.size();
    if (count >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("edge merge: more edges than 32-bit rows can name");
    }
    if (count == 0) return nullptr;
    edges.finalize_writes();
    if (check_budget_bytes == 0) return merged_by_copy(edges, nullptr);
    const MappedEdgeRows mapped(edges);
    if (mapped.rows() == nullptr) return merged_by_copy(edges, nullptr);
    const std::size_t parts = std::max<std::size_t>(1, (16 * count + check_budget_bytes - 1) / check_budget_bytes);
    const MergingLines lines = find_merging_lines(mapped.rows(), count, parts);
    if (!lines.any()) return nullptr;
    // zero-length rows, or most rows on changing lines: the whole merge costs no more
    if (lines.has_points || lines.member_rows > count / 2) return merged_by_copy(edges, &mapped);
    return merged_on_lines(edges, mapped, lines);
}

}  // namespace davinci::bridge
