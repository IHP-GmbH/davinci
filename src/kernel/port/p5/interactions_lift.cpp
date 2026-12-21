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

#include "port/p5/interactions_detail.hpp"

namespace davinci::port::p5 {

namespace interactions_detail {

namespace {

struct Linear { double angle_degrees = 0, magnification = 1; bool mirror = false; };

struct Entries { double a = 1, b = 0, c = 0, d = 1; };

template <class W>
struct Placed {
    Linear linear;
    Entries entries;
    bool orthogonal = true;
    int8_t m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    W dx = 0, dy = 0;
};

template <class W>
Placed<W> placed(const Linear& part, W dx = 0, W dy = 0) {
    Placed<W> out;
    out.linear = part; out.dx = dx; out.dy = dy;
    out.orthogonal = transform::orthogonal(part);
    if (out.orthogonal) transform::settle_orthogonal(out);
    else { const auto e = transform::entries(part); out.entries = {e[0], e[1], e[2], e[3]}; }
    return out;
}

template <class W>
Placed<W> composed(const Placed<W>& base, const Placed<W>& then) {
    auto out = placed<W>(transform::compose(base.linear, then.linear));
    transform::apply(then, base.dx, base.dy, out.dx, out.dy);
    return out;
}

template <class W>
GroupLift lift_group_rows(const hier::ResolvePlan<int64_t>& plan,
    ColumnView x, ColumnView y, ColumnView sizes, ColumnView variant,
    ColumnView cell_of, const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, ColumnView group_of, ColumnView top_cell,
    ColumnView selected, bool has_selection, int threads) {
    using Transform = Placed<W>;
    struct Copy { int64_t pid, group, cell; Transform transform; };
    const auto nc = static_cast<size_t>(plan.n_cells);
    if (plan.n_cells < 0 || sizes.size() != variant.size() || sizes.size() != group_of.size() ||
        angle.size() != mag.size() || angle.size() != mirror.size() || angle.size() != cell_of.size())
        throw std::invalid_argument("merge interaction groups: invalid lift columns");
    auto starts = ring_starts(sizes);
    if (static_cast<uint64_t>(starts.back()) != x.size() || x.size() != y.size())
        throw std::invalid_argument("merge interaction groups: invalid vertex stream");
    std::vector<uint8_t> take(top_cell.size(), has_selection ? 0 : 1);
    for (auto g : selected) {
        if (g < 0 || static_cast<uint64_t>(g) >= take.size()) throw std::out_of_range("select names absent interaction groups");
        take[g] = 1;
    }
    for (auto c : top_cell) if (c < 0 || static_cast<uint64_t>(c) >= nc)
        throw std::invalid_argument("merge interaction groups: invalid resolution cell");
    std::vector<Transform> variants;
    variants.reserve(angle.size());
    for (size_t v = 0; v < angle.size(); ++v) {
        if (cell_of[v] < 0 || static_cast<uint64_t>(cell_of[v]) >= nc)
            throw std::invalid_argument("merge interaction groups: invalid variant cell");
        variants.push_back(placed<W>({angle[v], mag[v], mirror[v] != 0}, W{0}, W{0}));
    }
    // The reference's member order is group CSR, then identity members,
    // then rounds of incoming singles and column-fast lattice sites.
    Column ptr, members;
    group_csr(group_of, top_cell.size(), ptr, members);
    std::vector<Copy> arrived, cur;
    for (auto pid : members) {
        auto g = group_of[pid];
        if (!take[g]) continue;
        auto v = variant[pid];
        if (v < 0 || static_cast<uint64_t>(v) >= cell_of.size())
            throw std::invalid_argument("merge interaction groups: invalid row variant");
        Copy copy{pid, g, cell_of[v], Transform{}};
        (copy.cell == top_cell[g] ? arrived : cur).push_back(copy);
    }
    // Index placements once; a lattice remains symbolic until a member
    // actually climbs through it, exactly as the retained lift does.
    std::vector<Column> singles(nc), arrays(nc);
    for (int64_t s = 0; s < plan.n_single; ++s) singles.at(plan.s_ref_cell[s]).push_back(s);
    for (int64_t a = 0; a < plan.n_array; ++a) arrays.at(plan.a_ref_cell[a]).push_back(a);
    int64_t max_level = 0;
    for (size_t c = 0; c < nc; ++c) max_level = std::max(max_level, plan.level[c]);
    bool done = false;
    for (int64_t round = 0; round < max_level + 2; ++round) {
        if (std::all_of(cur.begin(), cur.end(), [&](const Copy& r) { return r.cell == top_cell[r.group]; })) {
            done = true;
            break;
        }
        std::vector<Copy> next;
        for (const auto& r : cur) if (r.cell == top_cell[r.group]) next.push_back(r);
        for (const auto& r : cur) {
            if (r.cell == top_cell[r.group]) continue;
            if (singles.at(r.cell).empty() && arrays.at(r.cell).empty())
                throw std::runtime_error("hier merge: a group member is not reachable from the level its group resolves at -- the group's top level and the hierarchy disagree");
            auto place = [&](int64_t parent, int64_t v, W dx, W dy) {
                auto step = variants.at(v);
                step.dx = dx; step.dy = dy;
                next.push_back({r.pid, r.group, parent, composed(r.transform, step)});
            };
            for (auto s : singles[r.cell]) place(plan.s_parent[s], plan.s_ref_ct[s], static_cast<W>(plan.s_dx[s]), static_cast<W>(plan.s_dy[s]));
            for (auto a : arrays[r.cell]) {
                const int64_t cols = plan.a_cols[a], rows = plan.a_rows[a];
                if (cols < 0 || rows < 0 || (cols && rows > std::numeric_limits<int64_t>::max()/cols))
                    throw std::invalid_argument("merge interaction groups: invalid array dimensions");
                for (int64_t k = 0; k < cols*rows; ++k) {
                    auto offset = [&](const int64_t* origin, const int64_t* cs, const int64_t* rs) {
                        return static_cast<W>(static_cast<uint64_t>(origin[a]) +
                            static_cast<uint64_t>(k % cols)*static_cast<uint64_t>(cs[a]) +
                            static_cast<uint64_t>(k / cols)*static_cast<uint64_t>(rs[a]));
                    };
                    place(plan.a_parent[a], plan.a_ref_ct[a], offset(plan.a_x, plan.a_csx, plan.a_rsx), offset(plan.a_y, plan.a_csy, plan.a_rsy));
                }
            }
        }
        cur.swap(next);
    }
    if (!done) throw std::runtime_error("hier merge: placement chain did not terminate");
    arrived.insert(arrived.end(), cur.begin(), cur.end());
    GroupLift out;
    Column offsets{0};
    for (const auto& r : arrived) {
        out.pid.push_back(r.pid); out.rings.sizes.push_back(sizes[r.pid]);
        offsets.push_back(offsets.back() + sizes[r.pid]);
    }
    out.rings.x.resize(offsets.back()); out.rings.y.resize(offsets.back());
    const int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(static)
    for (size_t k = 0; k < arrived.size(); ++k) {
        const auto& r = arrived[k];
        for (int64_t j = 0; j < sizes[r.pid]; ++j) {
            const auto src = starts[r.pid] + j, dst = offsets[k] + j;
            W ox, oy;
            transform::apply(r.transform, static_cast<W>(x[src]), static_cast<W>(y[src]), ox, oy);
            out.rings.x[dst] = ox; out.rings.y[dst] = oy;
        }
    }
    return out;
}

}  // namespace

}  // namespace interactions_detail

GroupLift lift_groups(const hier::ResolvePlan<int64_t>& plan,
    ColumnView x, ColumnView y, ColumnView sizes, ColumnView variant,
    ColumnView cell_of, const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, ColumnView group_of, ColumnView top_cell,
    ColumnView selected, bool has_selection, bool narrow, int threads) {
    if (threads < 0) throw std::invalid_argument("merge interaction groups: negative thread count");
    if (narrow) return lift_group_rows<int32_t>(plan, x, y, sizes, variant, cell_of, angle, mag, mirror, group_of, top_cell, selected, has_selection, threads);
    return lift_group_rows<int64_t>(plan, x, y, sizes, variant, cell_of, angle, mag, mirror, group_of, top_cell, selected, has_selection, threads);
}

}  // namespace davinci::port::p5
