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
#include "port/p5/interactions.hpp"
#include "port/p5/transforms.hpp"
#include <algorithm>
#include <bit>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace davinci::port::p5 {
namespace {
using Box = hier::Box;
struct Linear { double angle_degrees = 0, magnification = 1; bool mirror = false; };
struct Entries { double a = 1, b = 0, c = 0, d = 1; };
struct Frame {
    Linear linear;
    Entries entries;
    bool orthogonal = true;
    int8_t m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    int64_t dx = 0, dy = 0;
};
Frame frame(Linear linear, int64_t dx = 0, int64_t dy = 0) {
    Frame out;
    out.linear = linear; out.dx = dx; out.dy = dy;
    out.orthogonal = transform::orthogonal(linear);
    if (out.orthogonal) transform::settle_orthogonal(out);
    else {
        const auto e = transform::entries(linear);
        out.entries = {e[0], e[1], e[2], e[3]};
    }
    return out;
}
Frame compose(const Frame& base, const Frame& then) {
    auto out = frame(transform::compose(base.linear, then.linear));
    transform::apply(then, base.dx, base.dy, out.dx, out.dy);
    return out;
}
Frame inverse(const Frame& t) {
    auto out = frame({transform::remainder_360(t.linear.mirror ? t.linear.angle_degrees : -t.linear.angle_degrees),
                      1.0 / t.linear.magnification, t.linear.mirror});
    int64_t x, y;
    transform::apply(out, t.dx, t.dy, x, y);
    out.dx = transform::wrap<int64_t>(-uint64_t(x));
    out.dy = transform::wrap<int64_t>(-uint64_t(y));
    return out;
}
Box mapped(const Box& b, const Frame& t) {
    Box out;
    if (!b.empty()) for (auto x : {b.x0, b.x1}) for (auto y : {b.y0, b.y1}) {
        int64_t qx, qy;
        transform::apply(t, x, y, qx, qy);
        out.add({qx, qy, qx, qy});
    }
    return out;
}
struct Copy { int64_t pid; Frame tf; };
struct Site {
    int64_t child, variant, array = -1, col = 0, row = 0;
    Frame tf;
    Box box;
};
using Proof = std::tuple<int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t>;
using Lattice = std::array<int64_t, 6>;

// Stored coordinates never change. Only candidates crossing a cell boundary
// acquire a frame; their vertices are projected as a whole batch for the
// existing exact integer contact kernel. A pushed/pushed hit is discarded:
// the two copies may have arrived through unrelated placements of this cell.
class GeneralMap {
    const hier::ResolvePlan<int64_t>& plan;
    const hier::RowsView& input;
    ColumnView owner, cell_of, side;
    int64_t halo;
    int threads;
    Column starts{0}, cells;
    std::vector<Frame> variants;
    std::vector<Box> boxes, deep;
    std::vector<std::vector<int64_t>> own;
    std::vector<std::vector<Site>> sites;
    std::vector<Column> arrays;
    std::vector<Box> array_boxes;
    std::set<Proof> proofs;
    std::set<Lattice> lattice;

    int64_t coord(const void* p, int64_t k) const {
        return input.coords64 ? static_cast<const int64_t*>(p)[k] : static_cast<const int32_t*>(p)[k];
    }
    void keep(int64_t p, int64_t q, Frame relative) {
        if (p == q) return;
        if (p > q) { std::swap(p, q); relative = inverse(relative); }
        proofs.emplace(p, q, std::bit_cast<int64_t>(relative.linear.angle_degrees),
                       std::bit_cast<int64_t>(relative.linear.magnification),
                       relative.linear.mirror, relative.dx, relative.dy);
    }
    void append(Rings& rings, const Copy& copy) const {
        if (halo) {
            // The halo contract maps stored boxes, including their empty
            // corners; a rotated polygon's tighter box is not the same map.
            const auto b = mapped(boxes[copy.pid], copy.tf);
            rings.x.insert(rings.x.end(), {b.x0, b.x0, b.x1, b.x1});
            rings.y.insert(rings.y.end(), {b.y0, b.y1, b.y1, b.y0});
            rings.sizes.push_back(4);
            return;
        }
        rings.sizes.push_back(input.sizes[copy.pid]);
        for (auto k = starts[copy.pid]; k < starts[copy.pid + 1]; ++k) {
            int64_t x, y;
            transform::apply(copy.tf, coord(input.x, k), coord(input.y, k), x, y);
            // The reference point kernel returns the run's coordinate width.
            rings.x.push_back(input.coords64 ? x : static_cast<int32_t>(x));
            rings.y.push_back(input.coords64 ? y : static_cast<int32_t>(y));
        }
    }
    template<class Hit>
    void search(const std::vector<Copy>& a, const std::vector<Copy>& b, Hit hit) {
        if (a.empty() || b.empty()) return;
        Rings rings;
        Column row_cells(a.size() + b.size(), 0), sides;
        for (const auto& c : a) { append(rings, c); if (!side.empty()) sides.push_back(side[c.pid]); }
        for (const auto& c : b) { append(rings, c); if (!side.empty()) sides.push_back(side[c.pid]); }
        hier::RowsView rows{rings.x.data(), rings.y.data(), true, rings.sizes.data(), row_cells.data(), int64_t(row_cells.size())};
        hier::HierarchyView h; h.cell_count = 1; h.tops = {0};
        auto found = interaction_map(h, rows, 0, halo, threads, nullptr, sides);
        for (size_t k = 0; k < found.first.size(); ++k) {
            const auto p = size_t(found.first[k]), q = size_t(found.second[k]);
            if (p < a.size() && q >= a.size()) hit(a[p], b[q - a.size()]);
        }
    }
    void build_sites() {
        for (int64_t s = 0; s < plan.n_single; ++s) {
            auto tf = variants.at(plan.s_ref_ct[s]);
            if (tf.linear.magnification == 0) continue;
            tf.dx = plan.s_dx[s]; tf.dy = plan.s_dy[s];
            sites.at(plan.s_parent[s]).push_back({plan.s_ref_cell[s], plan.s_ref_ct[s], -1, 0, 0, tf, {}});
        }
        for (int64_t a = 0; a < plan.n_array; ++a) {
            const auto nc = plan.a_cols[a], nr = plan.a_rows[a];
            if (nc < 0 || nr < 0 || (nc && nr > INT64_MAX / nc))
                throw std::invalid_argument("interaction map: invalid array dimensions");
            if (variants.at(plan.a_ref_ct[a]).linear.magnification != 0 && nc && nr)
                arrays.at(plan.a_parent[a]).push_back(a);
        }
        Column order(plan.n_cells); std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](auto a, auto b) { return plan.level[a] > plan.level[b]; });
        for (auto c : order) {
            for (auto pid : own[c]) deep[c].add(boxes[pid]);
            for (auto& s : sites[c]) {
                s.box = mapped(deep[s.child], s.tf);
                deep[c].add(s.box);
            }
            for (auto a : arrays[c]) {
                auto base = array_site(a, 0, 0);
                auto box = base.box;
                box.add(array_site(a, plan.a_cols[a] - 1, 0).box);
                box.add(array_site(a, 0, plan.a_rows[a] - 1).box);
                box.add(array_site(a, plan.a_cols[a] - 1, plan.a_rows[a] - 1).box);
                array_boxes[a] = box;
                deep[c].add(box);
            }
        }
    }
    Site array_site(int64_t a, int64_t c, int64_t r) const {
        auto tf = variants[plan.a_ref_ct[a]];
        const auto offset = [&](const int64_t* origin, const int64_t* cs, const int64_t* rs) {
            return transform::wrap<int64_t>(uint64_t(origin[a]) + uint64_t(c) * uint64_t(cs[a]) + uint64_t(r) * uint64_t(rs[a]));
        };
        tf.dx = offset(plan.a_x, plan.a_csx, plan.a_rsx);
        tf.dy = offset(plan.a_y, plan.a_csy, plan.a_rsy);
        return {plan.a_ref_cell[a], plan.a_ref_ct[a], a, c, r, tf, mapped(deep[plan.a_ref_cell[a]], tf)};
    }
    // Exact signed floor/ceiling division, wide enough for a box difference.
    static std::pair<int64_t, int64_t> band(__int128 lo, __int128 hi, int64_t step, int64_t low, int64_t high) {
        if (!step) return lo <= 0 && hi >= 0 ? std::pair{low, high} : std::pair<int64_t, int64_t>{1, 0};
        __int128 stride = step;
        if (stride < 0) { const auto old = lo; lo = -hi; hi = -old; stride = -stride; }
        const auto ceil = lo >= 0 ? (lo + stride - 1) / stride : -((-lo) / stride);
        const auto floor = hi >= 0 ? hi / stride : -((-hi + stride - 1) / stride);
        if (ceil > high || floor < low) return {1, 0};
        return {static_cast<int64_t>(std::max<__int128>(low, ceil)), static_cast<int64_t>(std::min<__int128>(high, floor))};
    }
    template<class Visit>
    void reached_array(int64_t a, const Box& query, Visit visit) const {
        if (!query.touches(array_boxes[a])) return;
        const auto base = array_site(a, 0, 0).box;
        std::pair<int64_t, int64_t> cols{0, plan.a_cols[a] - 1}, rows{0, plan.a_rows[a] - 1};
        if (!plan.a_csy[a] && !plan.a_rsx[a]) {
            cols = band(__int128(query.x0) - base.x1, __int128(query.x1) - base.x0, plan.a_csx[a], cols.first, cols.second);
            rows = band(__int128(query.y0) - base.y1, __int128(query.y1) - base.y0, plan.a_rsy[a], rows.first, rows.second);
        } else if (!plan.a_csx[a] && !plan.a_rsy[a]) {
            cols = band(__int128(query.y0) - base.y1, __int128(query.y1) - base.y0, plan.a_csy[a], cols.first, cols.second);
            rows = band(__int128(query.x0) - base.x1, __int128(query.x1) - base.x0, plan.a_rsx[a], rows.first, rows.second);
        }
        // As in the reference, a skew lattice uses its complete index band;
        // each site's box still rejects it before any vertices are projected.
        for (auto r = rows.first; r <= rows.second; ++r) for (auto c = cols.first; c <= cols.second; ++c) {
            auto site = array_site(a, c, r);
            if (query.touches(site.box)) visit(site);
        }
    }
    template<class Visit>
    void reached(int64_t cell, const Box& query, Visit visit) const {
        for (const auto& site : sites[cell]) if (query.touches(site.box)) visit(site);
        for (auto a : arrays[cell]) reached_array(a, query, visit);
    }
    void push(int64_t cell, const Copy& row, int64_t depth) {
        if (depth > plan.n_cells) throw std::invalid_argument("interaction map: cyclic placement graph");
        const auto box = mapped(boxes[row.pid].grown(halo), row.tf);
        reached(cell, box, [&](const Site& site) {
            Copy pushed{row.pid, compose(row.tf, inverse(site.tf))};
            const auto pb = mapped(boxes[row.pid].grown(halo), pushed.tf);
            std::vector<Copy> local;
            for (auto pid : own[site.child]) if (pb.touches(boxes[pid])) local.push_back({pid, {}});
            if (halo) {
                // The ancestor's margin is grown BEFORE the inverse frame
                // change. Rotating an already grown box differs from growing
                // the rotated box. Same-side rows retain their raw touch tier.
                const auto raw = mapped(boxes[row.pid], pushed.tf);
                for (const auto& b : local) {
                    const auto candidate = side.empty() || side[row.pid] != side[b.pid] ? pb : raw;
                    if (candidate.touches(boxes[b.pid])) keep(row.pid, b.pid, inverse(pushed.tf));
                }
            } else search({pushed}, local, [&](const Copy& a, const Copy& b) {
                keep(a.pid, b.pid, inverse(a.tf));
            });
            push(site.child, pushed, depth + 1);
        });
    }
    void export_rows(int64_t cell, const Frame& tf, const Box& bound,
                     std::vector<Copy>& out, int64_t depth) const {
        if (depth > plan.n_cells) throw std::invalid_argument("interaction map: cyclic placement graph");
        for (auto pid : own[cell]) if (mapped(boxes[pid], tf).grown(halo).touches(bound))
            out.push_back({pid, tf});
        reached(cell, mapped(bound.grown(halo), inverse(tf)), [&](const Site& site) {
            const auto next = compose(site.tf, tf);
            if (mapped(deep[site.child], next).grown(halo).touches(bound))
                export_rows(site.child, next, bound, out, depth + 1);
        });
    }
    void relation(int64_t cell, const Site& a, const Site& b, const Frame& bridge,
                  int64_t array = -1, int64_t dc = 0, int64_t dr = 0) {
        const auto near_box = mapped(deep[a.child], bridge).grown(halo);
        const auto far_box = deep[b.child].grown(halo);
        std::vector<Copy> near, far;
        export_rows(a.child, bridge, far_box, near, 0);
        export_rows(b.child, {}, near_box, far, 0);
        search(near, far, [&](const Copy& p, const Copy& q) {
            keep(p.pid, q.pid, compose(q.tf, inverse(p.tf)));
            lattice.insert({p.pid, q.pid, array, dc, dr, cell});
        });
    }
    void intra_array(int64_t cell, int64_t a) {
        const auto site = array_site(a, 0, 0);
        if (site.box.empty()) return;
        const __int128 sx = __int128(site.box.x1) - site.box.x0 + 2 * halo;
        const __int128 sy = __int128(site.box.y1) - site.box.y0 + 2 * halo;
        std::pair<int64_t, int64_t> cols{-(plan.a_cols[a] - 1), plan.a_cols[a] - 1};
        std::pair<int64_t, int64_t> rows{-(plan.a_rows[a] - 1), plan.a_rows[a] - 1};
        if (!plan.a_csy[a] && !plan.a_rsx[a]) {
            cols = band(-sx, sx, plan.a_csx[a], cols.first, cols.second);
            rows = band(-sy, sy, plan.a_rsy[a], rows.first, rows.second);
        } else if (!plan.a_csx[a] && !plan.a_rsy[a]) {
            cols = band(-sy, sy, plan.a_csy[a], cols.first, cols.second);
            rows = band(-sx, sx, plan.a_rsx[a], rows.first, rows.second);
        }
        const auto inv = inverse(variants[site.variant]);
        for (auto dc = cols.first; dc <= cols.second; ++dc) for (auto dr = rows.first; dr <= rows.second; ++dr) {
            if (dc < 0 || (dc == 0 && dr <= 0)) continue;
            const auto ox = __int128(dc) * plan.a_csx[a] + __int128(dr) * plan.a_rsx[a];
            const auto oy = __int128(dc) * plan.a_csy[a] + __int128(dr) * plan.a_rsy[a];
            if (ox < -sx || ox > sx || oy < -sy || oy > sy) continue;
            int64_t x, y;
            transform::apply(inv, int64_t(ox), int64_t(oy), x, y);
            Frame bridge; bridge.dx = -x; bridge.dy = -y;
            relation(cell, site, site, bridge, a, dc, dr);
        }
    }
    void promote(int64_t cell) {
        // Only array sites reached by another placement record enter the
        // sibling seed. Array self-contact is a symbolic offset search.
        auto ss = sites[cell];
        for (auto a : arrays[cell]) {
            Box query;
            for (const auto& s : sites[cell]) if (s.box.grown(halo).touches(array_boxes[a].grown(halo))) query.add(s.box.grown(2 * halo));
            for (auto b : arrays[cell]) if (a != b && array_boxes[b].grown(halo).touches(array_boxes[a].grown(halo))) query.add(array_boxes[b].grown(2 * halo));
            reached_array(a, query, [&](const Site& s) { ss.push_back(s); });
        }
        for (size_t i = 0; i < ss.size(); ++i) for (size_t j = i + 1; j < ss.size(); ++j) {
            const auto& a = ss[i]; const auto& b = ss[j];
            if (a.box.grown(halo).touches(b.box.grown(halo)))
                relation(cell, a, b, compose(a.tf, inverse(b.tf)));
        }
        for (auto a : arrays[cell]) intra_array(cell, a);
    }

public:
    GeneralMap(const hier::ResolvePlan<int64_t>& p, const hier::RowsView& r,
               ColumnView o, ColumnView c, const std::vector<double>& angles,
               const std::vector<double>& mags, ColumnView mirrors,
               int64_t h, int t, ColumnView s)
        : plan(p), input(r), owner(o), cell_of(c), side(s), halo(h), threads(t),
          boxes(r.n), deep(p.n_cells), own(p.n_cells), sites(p.n_cells),
          arrays(p.n_cells), array_boxes(p.n_array) {
        for (size_t v = 0; v < angles.size(); ++v) {
            if (!std::isfinite(angles[v]) || !std::isfinite(mags[v]))
                throw std::invalid_argument("interaction map: non-finite transform");
            variants.push_back(frame({angles[v], mags[v], mirrors[v] != 0}));
        }
        for (int64_t pid = 0; pid < r.n; ++pid) {
            if (owner[pid] < 0 || size_t(owner[pid]) >= cell_of.size() || r.sizes[pid] < 0)
                throw std::invalid_argument("interaction map: invalid row attribution");
            const auto c = cell_of[owner[pid]];
            own.at(c).push_back(pid); cells.push_back(c);
            starts.push_back(starts.back() + r.sizes[pid]);
            for (auto k = starts[pid]; k < starts.back(); ++k) {
                const auto x = coord(r.x, k), y = coord(r.y, k);
                boxes[pid].add({x, y, x, y});
            }
        }
        build_sites();
    }
    InteractionMap run() {
        // Preserve the already native local contact tier, including halo
        // identity proofs and local-only rows outside the selected subtree.
        auto rows = input; rows.cell = cells.data();
        hier::HierarchyView h; h.cell_count = plan.n_cells; h.tops = {plan.top};
        auto local = interaction_map(h, rows, plan.top, halo, threads, nullptr, side);
        for (size_t k = 0; k < local.first.size(); ++k)
            for (auto j = local.ptr[k]; j < local.ptr[k + 1]; ++j)
                keep(local.first[k], local.second[k], frame({local.angle[j], 1, bool(local.mirror[j])}, local.dx[j], local.dy[j]));
        for (int64_t c = 0; c < plan.n_cells; ++c) {
            for (auto pid : own[c]) push(c, {pid, {}}, 0);
            promote(c);
        }
        InteractionMap out; out.ptr.push_back(0);
        for (const auto& proof : proofs) {
            const auto [p, q, abits, mbits, mirror, dx, dy] = proof;
            if (out.first.empty() || out.first.back() != p || out.second.back() != q) {
                if (!out.first.empty()) out.ptr.push_back(out.angle.size());
                out.first.push_back(p); out.second.push_back(q);
            }
            out.angle.push_back(std::bit_cast<double>(abits)); out.mag.push_back(std::bit_cast<double>(mbits));
            out.mirror.push_back(mirror); out.dx.push_back(dx); out.dy.push_back(dy);
        }
        if (!out.first.empty()) out.ptr.push_back(out.angle.size());
        for (const auto& r : lattice) {
            out.lp.push_back(r[0]); out.lq.push_back(r[1]); out.la.push_back(r[2]);
            out.lc.push_back(r[3]); out.lr.push_back(r[4]); out.lcell.push_back(r[5]);
        }
        return out;
    }
};
}  // namespace
InteractionMap general_interaction_map(const hier::ResolvePlan<int64_t>& plan,
    const hier::RowsView& rows, ColumnView owner, ColumnView cell_of,
    const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, int64_t halo, int threads, ColumnView side) {
    // Release 1.3.0 refuses scaled halo frames: only the zero-distance map
    // measures contact in such frames. Keep that public distance contract.
    if (halo || !side.empty()) for (auto m : mag) if (m != 1.0) {
        InteractionMap out; out.refused = true; return out;
    }
    for (auto v : owner) if (angle[v] != 0.0 || mag[v] != 1.0 || mirror[v]) {
        InteractionMap out; out.refused = true; return out;
    }
    return GeneralMap(plan, rows, owner, cell_of, angle, mag, mirror, halo, threads, side).run();
}
}  // namespace davinci::port::p5
