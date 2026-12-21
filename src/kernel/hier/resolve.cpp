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

#include "hier/resolve.hpp"

#include "bridge/corner_marks.hpp"
#include "bridge/edge_extend.hpp"
#include "bridge/ring_tidy.hpp"
#include "hier/command_columns.hpp"
#include "port/geom/geometry_columns.hpp"

#include <cstring>

#include <omp.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace davinci::hier {

namespace {

using i64 = std::int64_t;

// THE RUN'S WIDTH, WRAPPING: every coordinate operation on W-wide values,
// done on unsigned 64-bit values and narrowed (modular).
template <class W>
W narrow(std::uint64_t v) {
    using U = std::make_unsigned_t<W>;
    return static_cast<W>(static_cast<U>(v));
}
template <class W>
W add(W a, W b) {
    return narrow<W>(static_cast<std::uint64_t>(static_cast<i64>(a)) + static_cast<std::uint64_t>(static_cast<i64>(b)));
}
template <class W>
W neg(W a) {
    return narrow<W>(std::uint64_t{0} - static_cast<std::uint64_t>(static_cast<i64>(a)));
}

// p -> R(q) M(m) p: mirror about the x axis first, then q quarter turns.
template <class W>
void linear(std::uint8_t q, bool m, W x, W y, W& ox, W& oy) {
    const W ym = m ? neg(y) : y;
    switch (q & 3) {
        case 0: ox = x, oy = ym; break;
        case 1: ox = neg(ym), oy = x; break;
        case 2: ox = neg(x), oy = neg(ym); break;
        default: ox = ym, oy = neg(x); break;
    }
}

struct Turn {
    std::uint8_t q = 0;
    bool m = false;
};

// One copy during the lift: the stored row, its group, the cell whose frame
// it is in now, the frame it climbs to, and the transform that put it there.
template <class W>
struct Copy {
    i64 pid, grp, cell, want;
    std::uint8_t q;
    bool m;
    W dx, dy;
};

// The dominator tree of the live cell graph (spec: graph.dominator_tree).
struct Dominators {
    std::vector<i64> idom, depth;
    i64 bound = 3;

    i64 lca(i64 a, i64 b) const {
        i64 rounds = 0;
        while (a != b) {
            if (++rounds > bound) throw std::runtime_error("resolve: the dominator LCA did not settle");
            const i64 da = depth[static_cast<std::size_t>(a)], db = depth[static_cast<std::size_t>(b)];
            const i64 na = da >= db ? idom[static_cast<std::size_t>(a)] : a;
            const i64 nb = db >= da ? idom[static_cast<std::size_t>(b)] : b;
            a = na;
            b = nb;
        }
        return a;
    }
};

template <class W>
Dominators dominators(const ResolvePlan<W>& plan) {
    const std::size_t n = static_cast<std::size_t>(plan.n_cells);
    Dominators d;
    d.idom.assign(n, plan.top);
    d.depth.assign(n, 0);
    std::vector<std::pair<i64, i64>> edges;  // (child, parent), distinct
    edges.reserve(static_cast<std::size_t>(plan.n_edges));
    for (i64 e = 0; e < plan.n_edges; ++e) edges.emplace_back(plan.e_child[e], plan.e_parent[e]);
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    std::vector<i64> order;
    for (std::size_t c = 0; c < n; ++c) {
        if (plan.level[c] >= 1) order.push_back(static_cast<i64>(c));
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](i64 a, i64 b) { return plan.level[a] < plan.level[b]; });
    i64 max_depth = 0;
    for (i64 c : order) {
        auto lo = std::lower_bound(edges.begin(), edges.end(), std::make_pair(c, std::numeric_limits<i64>::min()));
        if (lo == edges.end() || lo->first != c) continue;
        d.bound = 2 * max_depth + 3;
        i64 g = lo->second;
        for (auto it = lo + 1; it != edges.end() && it->first == c; ++it) g = d.lca(g, it->second);
        d.idom[static_cast<std::size_t>(c)] = g;
        d.depth[static_cast<std::size_t>(c)] = d.depth[static_cast<std::size_t>(g)] + 1;
        max_depth = std::max(max_depth, d.depth[static_cast<std::size_t>(c)]);
    }
    d.bound = 2 * max_depth + 3;
    return d;
}

i64 find(std::vector<i64>& parent, i64 a) {
    while (parent[static_cast<std::size_t>(a)] != a) {
        parent[static_cast<std::size_t>(a)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
        a = parent[static_cast<std::size_t>(a)];
    }
    return a;
}

}  // namespace

template <class W>
void resolve_rows(const ResolvePlan<W>& plan, const ResolveRows<W>& rows, const i64* first, const i64* second,
                  i64 n_pairs, const i64* lattice, i64 n_lattice, int threads, ResolveAnswer<W>& out) {
    out = ResolveAnswer<W>{};
    const i64 n = rows.n;
    if (n == 0) return;
    for (i64 k = 0; k < n_pairs; ++k) {
        if (first[k] < 0 || first[k] >= n || second[k] < 0 || second[k] >= n) {
            throw std::invalid_argument("resolve: a pair names a row the layer does not have");
        }
    }
    const Dominators dom = dominators(plan);

    // THE GROUPS: components numbered by their smallest row, members ascending.
    std::vector<i64> parent(static_cast<std::size_t>(n));
    for (i64 i = 0; i < n; ++i) parent[static_cast<std::size_t>(i)] = i;
    for (i64 k = 0; k < n_pairs; ++k) {
        const i64 a = find(parent, first[k]), b = find(parent, second[k]);
        if (a != b) parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
    }
    std::vector<i64> group_of(static_cast<std::size_t>(n));
    std::vector<i64> id_of_root(static_cast<std::size_t>(n), -1);
    i64 groups = 0;
    for (i64 i = 0; i < n; ++i) {
        const i64 r = find(parent, i);
        if (id_of_root[static_cast<std::size_t>(r)] < 0) id_of_root[static_cast<std::size_t>(r)] = groups++;
        group_of[static_cast<std::size_t>(i)] = id_of_root[static_cast<std::size_t>(r)];
    }
    std::vector<i64>().swap(parent);
    std::vector<i64>().swap(id_of_root);
    std::vector<i64> ptr(static_cast<std::size_t>(groups) + 1, 0);
    for (i64 i = 0; i < n; ++i) ++ptr[static_cast<std::size_t>(group_of[static_cast<std::size_t>(i)]) + 1];
    for (i64 g = 0; g < groups; ++g) ptr[static_cast<std::size_t>(g) + 1] += ptr[static_cast<std::size_t>(g)];
    std::vector<i64> members(static_cast<std::size_t>(n));
    {
        std::vector<i64> at(ptr.begin(), ptr.end() - 1);
        for (i64 i = 0; i < n; ++i) members[static_cast<std::size_t>(at[static_cast<std::size_t>(group_of[static_cast<std::size_t>(i)])]++)] = i;
    }
    // THE FRAMES: the LCA of the members' cells, raised by the lattice rows.
    std::vector<i64> top_cell(static_cast<std::size_t>(groups));
    for (i64 g = 0; g < groups; ++g) {
        i64 t = rows.cell[members[static_cast<std::size_t>(ptr[static_cast<std::size_t>(g)])]];
        for (i64 k = ptr[static_cast<std::size_t>(g)] + 1; k < ptr[static_cast<std::size_t>(g) + 1]; ++k) {
            t = dom.lca(t, rows.cell[members[static_cast<std::size_t>(k)]]);
        }
        top_cell[static_cast<std::size_t>(g)] = t;
    }
    for (i64 r = 0; r < n_lattice; ++r) {
        const i64 cell = lattice[3 * r + 2];
        for (int side = 0; side < 2; ++side) {
            const i64 row = lattice[3 * r + side];
            if (row < 0 || row >= n) throw std::invalid_argument("resolve: a lattice row names a row the layer does not have");
            const std::size_t g = static_cast<std::size_t>(group_of[static_cast<std::size_t>(row)]);
            top_cell[g] = dom.lca(top_cell[g], cell);
        }
    }

    // THE PLACEMENTS OF EACH CELL, by child: singles in table order, then arrays.
    const std::size_t nc = static_cast<std::size_t>(plan.n_cells);
    std::vector<i64> s_off(nc + 1, 0), a_off(nc + 1, 0);
    for (i64 i = 0; i < plan.n_single; ++i) ++s_off[static_cast<std::size_t>(plan.s_ref_cell[i]) + 1];
    for (i64 a = 0; a < plan.n_array; ++a) ++a_off[static_cast<std::size_t>(plan.a_ref_cell[a]) + 1];
    for (std::size_t c = 0; c < nc; ++c) s_off[c + 1] += s_off[c], a_off[c + 1] += a_off[c];
    std::vector<i64> s_by(static_cast<std::size_t>(plan.n_single)), a_by(static_cast<std::size_t>(plan.n_array));
    {
        std::vector<i64> at(s_off.begin(), s_off.end() - 1);
        for (i64 i = 0; i < plan.n_single; ++i) s_by[static_cast<std::size_t>(at[static_cast<std::size_t>(plan.s_ref_cell[i])]++)] = i;
        std::vector<i64> bt(a_off.begin(), a_off.end() - 1);
        for (i64 a = 0; a < plan.n_array; ++a) a_by[static_cast<std::size_t>(bt[static_cast<std::size_t>(plan.a_ref_cell[a])]++)] = a;
    }

    // THE LIFT: arrived rows first, then rounds of one copy per placement.
    std::vector<Copy<W>> arrived, cur;
    for (i64 k = 0; k < n; ++k) {
        const i64 pid = members[static_cast<std::size_t>(k)];
        const i64 grp = group_of[static_cast<std::size_t>(pid)];
        const Copy<W> c{pid, grp, rows.cell[pid], top_cell[static_cast<std::size_t>(grp)], 0, false, W{0}, W{0}};
        (c.cell == c.want ? arrived : cur).push_back(c);
    }
    std::vector<i64>().swap(members);
    i64 max_level = 0;
    for (std::size_t c = 0; c < nc; ++c) max_level = std::max(max_level, plan.level[c]);
    auto compose = [&](const Copy<W>& r, i64 parent_cell, i64 variant, W dx, W dy) {
        const std::uint8_t qt = plan.vq[variant];
        const bool mt = plan.vm[variant] != 0;
        Copy<W> o = r;
        o.cell = parent_cell;
        o.q = static_cast<std::uint8_t>(((qt + (mt ? 4 - (r.q & 3) : (r.q & 3))) & 3));
        o.m = r.m != mt;
        W lx, ly;
        linear<W>(qt, mt, r.dx, r.dy, lx, ly);
        o.dx = add<W>(lx, dx);
        o.dy = add<W>(ly, dy);
        return o;
    };
    bool done = false;
    for (i64 round = 0; round < max_level + 2; ++round) {
        bool all = true;
        for (const auto& r : cur) {
            if (r.cell != r.want) {
                all = false;
                break;
            }
        }
        if (all) {
            done = true;
            break;
        }
        std::vector<Copy<W>> kept, added;
        for (const auto& r : cur) {
            if (r.cell == r.want) kept.push_back(r);
        }
        for (const auto& r : cur) {
            if (r.cell == r.want) continue;
            const std::size_t c = static_cast<std::size_t>(r.cell);
            if (s_off[c] == s_off[c + 1] && a_off[c] == a_off[c + 1]) {
                throw std::runtime_error("resolve: a group's frame is not reachable from a member's cell");
            }
            for (i64 t = s_off[c]; t < s_off[c + 1]; ++t) {
                const i64 i = s_by[static_cast<std::size_t>(t)];
                added.push_back(compose(r, plan.s_parent[i], plan.s_ref_ct[i], plan.s_dx[i], plan.s_dy[i]));
            }
            for (i64 t = a_off[c]; t < a_off[c + 1]; ++t) {
                const i64 a = a_by[static_cast<std::size_t>(t)];
                const i64 cols = plan.a_cols[a], members_n = plan.a_cols[a] * plan.a_rows[a];
                for (i64 k = 0; k < members_n; ++k) {
                    const i64 ii = k % cols, jj = k / cols;
                    const W dx = narrow<W>(static_cast<std::uint64_t>(static_cast<i64>(plan.a_x[a])) +
                                           static_cast<std::uint64_t>(ii) * static_cast<std::uint64_t>(static_cast<i64>(plan.a_csx[a])) +
                                           static_cast<std::uint64_t>(jj) * static_cast<std::uint64_t>(static_cast<i64>(plan.a_rsx[a])));
                    const W dy = narrow<W>(static_cast<std::uint64_t>(static_cast<i64>(plan.a_y[a])) +
                                           static_cast<std::uint64_t>(ii) * static_cast<std::uint64_t>(static_cast<i64>(plan.a_csy[a])) +
                                           static_cast<std::uint64_t>(jj) * static_cast<std::uint64_t>(static_cast<i64>(plan.a_rsy[a])));
                    added.push_back(compose(r, plan.a_parent[a], plan.a_ref_ct[a], dx, dy));
                }
            }
        }
        cur.swap(kept);
        cur.insert(cur.end(), added.begin(), added.end());
    }
    // once the round bound is spent this raises, whatever the last round did (release 1.2.0's rule)
    if (!done) throw std::runtime_error("resolve: the placement chain did not terminate");
    arrived.insert(arrived.end(), cur.begin(), cur.end());
    std::vector<Copy<W>>().swap(cur);

    // THE MATERIALISE: each copy's ring placed, a mirrored one reversed whole.
    const std::size_t m = arrived.size();
    out.sizes.resize(m);
    out.frame.resize(m);
    out.pid.resize(m);
    std::vector<i64> at(m + 1, 0);
    for (std::size_t k = 0; k < m; ++k) {
        const Copy<W>& r = arrived[k];
        out.sizes[k] = rows.sizes[r.pid];
        out.frame[k] = top_cell[static_cast<std::size_t>(r.grp)];
        out.pid[k] = r.pid;
        at[k + 1] = at[k] + out.sizes[k];
    }
    out.x.resize(static_cast<std::size_t>(at[m]));
    out.y.resize(static_cast<std::size_t>(at[m]));
    const int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(static)
    for (i64 k = 0; k < static_cast<i64>(m); ++k) {
        const Copy<W>& r = arrived[static_cast<std::size_t>(k)];
        const i64 s = rows.sizes[r.pid], o = rows.starts[r.pid], base = at[static_cast<std::size_t>(k)];
        for (i64 v = 0; v < s; ++v) {
            W lx, ly;
            linear<W>(r.q, r.m, rows.x[o + v], rows.y[o + v], lx, ly);
            const std::size_t w = static_cast<std::size_t>(base + (r.m ? s - 1 - v : v));
            out.x[w] = add<W>(lx, r.dx);
            out.y[w] = add<W>(ly, r.dy);
        }
    }
}

template void resolve_rows<std::int64_t>(const ResolvePlan<std::int64_t>&, const ResolveRows<std::int64_t>&,
                                         const i64*, const i64*, i64, const i64*, i64, int,
                                         ResolveAnswer<std::int64_t>&);

}  // namespace davinci::hier

namespace davinci::hier::command {

void Column::integers(StreamColumn source, size_t width, bool snapshot) {
    if (snapshot && source.count) {
        port::stream::fill64(snapshot_, source);
        data = snapshot_.data();
    } else {
        buffer_.assign(source, width);
        data = buffer_.data();
    }
}

void Column::snapshot_words(int64_t count) {
    if (count) {
        snapshot_.assign(words(), words() + count);
        data = snapshot_.data();
    }
}

void Column::boolean_numbers(StreamColumn source, bool real) {
    static constexpr int64_t zero = 0;
    const auto convert = [&](auto& out) {
        out.resize(source.count);
        #pragma omp simd
        for (int64_t i = 0; i < source.count; ++i) out[i] = source.data[i * source.stride] != 0;
        data = source.count ? static_cast<const void*>(out.data()) : &zero;
    };
    if (real) convert(reals_);
    else convert(snapshot_);
}

void Column::bytes(StreamColumn source, bool mask, bool floating, bool borrow) {
    static constexpr uint8_t zero = 0;
    if (borrow && (source.count < 2 || source.stride == 1)) {
        data = source.count ? static_cast<const void*>(source.data) : &zero;
        return;
    }
    bytes_.resize(source.count);
    if (mask) {
        port::stream::mirror_flags({source.data, source.stride, source.count},
            source.width, floating, source.swapped, bytes_.data());
    } else {
        const size_t low = source.swapped ? source.width - 1 : 0;
        #pragma omp simd
        for (int64_t i = 0; i < source.count; ++i) {
            bytes_[i] = source.data[i * source.stride + low];
        }
    }
    data = source.count ? bytes_.data() : &zero;
}

void Column::reals(StreamColumn source, bool floating) {
    static constexpr double zero = 0;
    if (floating && source.width == sizeof(double) &&
        (source.count < 2 || source.stride == sizeof(double)) &&
        reinterpret_cast<uintptr_t>(source.data) % alignof(double) == 0) {
        data = source.count ? static_cast<const void*>(source.data) : &zero;
        return;
    }
    const auto convert = [&]<typename T>() {
        port::geom::copy_strided(reinterpret_cast<const T*>(source.data), source.stride, source.count, reals_);
    };
    if (floating) {
        if (source.width == sizeof(float)) convert.operator()<float>();
        else convert.operator()<double>();
    } else {
        const auto integer = [&]<typename T>() {
            if (source.is_unsigned) convert.operator()<std::make_unsigned_t<T>>();
            else convert.operator()<T>();
        };
        switch (source.width) {
        case 1: integer.operator()<int8_t>(); break;
        case 2: integer.operator()<int16_t>(); break;
        case 4: integer.operator()<int32_t>(); break;
        case 8: integer.operator()<int64_t>(); break;
        }
    }
    data = source.count ? reals_.data() : &zero;
}

// Native floating columns carry binary64. Invalid signed conversions use the
// int64 sentinel of a NumPy integer cast, including before byte truncation.
bool Column::float_integers(StreamColumn source, bool byte) {
    static constexpr int64_t zero = 0;
    if (byte) bytes_.resize(source.count);
    else snapshot_.resize(source.count);
    bool exceptional = false;
    #pragma omp simd reduction(||:exceptional)
    for (int64_t i = 0; i < source.count; ++i) {
        double value;
        std::memcpy(&value, source.data + i * source.stride, sizeof(value));
        const bool fits = value >= -0x1p63 && value < 0x1p63;
        const auto word = fits ? static_cast<int64_t>(value) : INT64_MIN;
        exceptional |= !fits || (byte && !(value >= -0x1p31 && value < 0x1p31));
        if (byte) bytes_[i] = static_cast<uint8_t>(word);
        else snapshot_[i] = word;
    }
    data = !source.count ? static_cast<const void*>(&zero) :
        (byte ? static_cast<const void*>(bytes_.data()) : snapshot_.data());
    return exceptional;
}

bool Column::tiles(int64_t count, int64_t nx, int64_t ny) const noexcept {
    return port::stream::tiles({words(), count}, nx, ny);
}

void corners(uint32_t key, const Column& x, const Column& y, bool narrow,
             const Column& sizes, size_t rings, size_t vertices,
             const Column& frames, uint32_t wanted, int64_t half,
             std::vector<bridge::RingStream>& answers, std::vector<int64_t>& ids) {
    if (narrow) {
        bridge::corner_marks_per_frame(key, static_cast<const int32_t*>(x.data),
            static_cast<const int32_t*>(y.data), sizes.words(), rings, vertices,
            frames.words(), wanted, half, answers, ids);
    } else {
        bridge::corner_marks_per_frame(key, x.words(), y.words(), sizes.words(),
            rings, vertices, frames.words(), wanted, half, answers, ids);
    }
}

bool extend(const Column& x1, const Column& y1, const Column& x2, const Column& y2,
            bool narrow, int64_t count, int64_t before, int64_t after,
            int64_t outside, int64_t inside, int threads, Coordinates& out) {
    if (!count) return true;
    if (narrow) {
        return bridge::extend_edges(static_cast<const int32_t*>(x1.data), static_cast<const int32_t*>(y1.data),
            static_cast<const int32_t*>(x2.data), static_cast<const int32_t*>(y2.data),
            count, before, after, outside, inside, threads, out.x32, out.y32);
    }
    return bridge::extend_edges(x1.words(), y1.words(), x2.words(), y2.words(),
        count, before, after, outside, inside, threads, out.x64, out.y64);
}

void tidy(const Column& x, const Column& y, bool narrow, const Column& sizes,
          int64_t rings, bool compress, bool orient, int threads, Coordinates& out) {
    if (narrow) {
        bridge::tidy_rings(static_cast<const int32_t*>(x.data), static_cast<const int32_t*>(y.data),
            sizes.words(), rings, compress, orient, threads, out.x32, out.y32, out.sizes);
    } else {
        bridge::tidy_rings(x.words(), y.words(), sizes.words(), rings, compress, orient,
            threads, out.x64, out.y64, out.sizes);
    }
}

}  // namespace davinci::hier::command
