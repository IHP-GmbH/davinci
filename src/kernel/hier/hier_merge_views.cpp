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

#include "hier/hier_merge_detail.hpp"

namespace davinci::hier {

// The whole content of `cell` as one union: every merged polygon of its
// subtree placed (every occurrence under it), unioned once.
void HierMerge::content_of(i32 cell) {
    Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    std::vector<i64> x, y, sizes;
    std::vector<std::pair<i32, Trans>> stack{{cell, Trans{}}};
    while (!stack.empty()) {
        const auto [at, t] = stack.back();
        stack.pop_back();
        const std::size_t c = static_cast<std::size_t>(at);
        if (li.sub_bb[c].empty()) continue;
        for (i64 k = li.cell_off[c]; k < li.cell_off[c + 1]; ++k) {
            const std::size_t p = static_cast<std::size_t>(li.cell_rows[static_cast<std::size_t>(k)]);
            put_ring(hx_, hy_, hvoff_[p], hvoff_[p + 1], t, x, y, sizes);
            for (i64 hh = hole_off_[p]; hh < hole_off_[p + 1]; ++hh) {
                const std::size_t q = static_cast<std::size_t>(hh);
                put_ring(ox_, oy_, ovoff_[q], ovoff_[q + 1], t, x, y, sizes);
            }
        }
        for (i64 p = index.placements_begin(at); p < index.placements_end(at); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            if (li.sub_bb[static_cast<std::size_t>(pl.child)].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) stack.emplace_back(pl.child, compose(t, pl.member(m)));
        }
    }
    const std::size_t item = static_cast<std::size_t>(r.content_item[static_cast<std::size_t>(cell)]);
    r.unions.emplace_back();
    union_rings(x, y, sizes, layer_key_, r.unions.back());
    r.union_hulls.push_back(hulls_in(r.unions.back()));
    r.geo_part[item] = static_cast<i32>(hsizes_.size() + r.unions.size() - 1);
    r.geo_t[item] = Trans{};
    r.pieces[item] = flat_count_[static_cast<std::size_t>(cell)];
    r.unioned[item] = 1;
    stats_.union_rings += static_cast<i64>(sizes.size());
    ++stats_.clusters_unioned;
}

// The answer's size per cell: its root clusters' polygons and the implicit
// images of its children's leaving clusters; the top cells' share, and how
// many placed polygons a top cell's unions hold.
void HierMerge::count_shapes() {
    const Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    std::vector<std::uint8_t> is_top(static_cast<std::size_t>(index.cell_count()), 0);
    for (i64 t : index.tops()) {
        is_top[static_cast<std::size_t>(t)] = 1;
        stats_.placed_polygons = saturating_add(stats_.placed_polygons, flat_count_[static_cast<std::size_t>(t)]);
    }
    for (i32 cell : reached_) {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (r.whole[c]) continue;
        i64 shapes = 0;
        for (i64 k = r.root_off[c]; k < r.root_off[c + 1]; ++k) {
            const std::size_t rep = static_cast<std::size_t>(r.roots[static_cast<std::size_t>(k)]);
            shapes += r.polygons_of(r.geo_part[rep], np);
            if (is_top[c] && r.unioned[rep]) stats_.top_pooled = saturating_add(stats_.top_pooled, r.pieces[rep]);
        }
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const std::size_t e = static_cast<std::size_t>(pl.child);
            if (li.sub_bb[e].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) {
                auto implicit = [&](i32 rep) {
                    if (r.has_images[c] && r.made.count(ImageKey{static_cast<i32>(p), rep, m})) return;
                    shapes += r.polygons_of(r.geo_part[static_cast<std::size_t>(rep)], np);
                };
                if (r.whole[e]) {
                    implicit(r.content_item[e]);
                } else {
                    for (i64 k = r.leave_off[e]; k < r.leave_off[e + 1]; ++k) implicit(r.leaving[static_cast<std::size_t>(k)]);
                }
            }
        }
        stats_.hier_shapes += shapes;
        if (is_top[c]) stats_.top_shapes += shapes;
    }
}

std::vector<std::uint8_t> HierMerge::marks() const {
    std::vector<std::uint8_t> out(hsizes_.size());
    std::ranges::transform(std::span(mark_.get(), out.size()), out.begin(),
                           [](const auto& mark) { return mark.load(std::memory_order_relaxed); });
    return out;
}

// Every occurrence of every cell, from the top down (members expanded,
// subtrees without the layer skipped, a cell of whole content placed as
// its one union): its root clusters, and the images of its children's
// leaving clusters that no touch reached (the made ones are inside one of
// its clusters). Output O(the flat answer); nothing is merged here.
void HierMerge::flat_view(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes,
                          FlatViewMode mode) const {
    if (mode != FlatViewMode::kClusters) {
        flat_view_top_pool(x, y, sizes, mode == FlatViewMode::kEveryResident);
        return;
    }
    x.clear();
    y.clear();
    sizes.clear();
    emit_clusters([&](const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1, const Trans& t) {
        put_ring(xs, ys, v0, v1, t, x, y, sizes);
    });
}

// The engine's paths are wound against the product's rings (a hull
// counter-clockwise): a ring placed by a transform that does not mirror is
// read back to front, a mirrored one front to back. 16 B a vertex, the
// answer's own size; nothing else is held between the clusters and the set.
// Each polygon comes hull first, then its holes, so the holes' owners are
// known as the paths are written (a hull is the ring of negative product
// area); only islands are searched for.
std::unique_ptr<api::PolygonSet> HierMerge::flat_region() const {
    Clipper2Lib::Paths64 paths;
    std::vector<int32_t> hull_of;
    int32_t hull = -1;
    emit_clusters([&](const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1, const Trans& t) {
        const std::size_t n = static_cast<std::size_t>(v1 - v0);
        const bool is_hull = doubled_area(xs.data() + v0, ys.data() + v0, n) < 0;
        if (paths.size() >= static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::length_error("hier merge: more than 2^31 rings in the view");
        }
        if (is_hull) hull = static_cast<int32_t>(paths.size());
        if (hull < 0) throw std::logic_error("hier merge: a hole before any hull in the view");
        hull_of.push_back(is_hull ? -1 : hull);
        Clipper2Lib::Path64& path = paths.emplace_back();
        path.reserve(n);
        const bool forward = t.mirrors();
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t v = static_cast<std::size_t>(forward ? v0 + static_cast<i64>(k) : v1 - 1 - static_cast<i64>(k));
            i64 px, py;
            t.apply(xs[v], ys[v], px, py);
            path.emplace_back(px, py);
        }
    });
    // the set keeps the outer vector as it is: no growth slack held for its life
    paths.shrink_to_fit();
    hull_of.shrink_to_fit();
    return bridge::polygon_set_from_merged_polygons(layer_key_, std::move(paths), std::move(hull_of));
}

void HierMerge::emit_clusters(const std::function<void(const std::vector<i64>&, const std::vector<i64>&, i64, i64,
                                                       const Trans&)>& ring) const {
    const Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    auto put = [&](i32 rep, const Trans& t) {
        const std::size_t k = static_cast<std::size_t>(rep);
        const std::size_t part = static_cast<std::size_t>(r.geo_part[k]);
        const Trans placed = compose(t, r.geo_t[k]);
        if (part < np) {
            ring(hx_, hy_, hvoff_[part], hvoff_[part + 1], placed);
            for (i64 h = hole_off_[part]; h < hole_off_[part + 1]; ++h) {
                const std::size_t hh = static_cast<std::size_t>(h);
                ring(ox_, oy_, ovoff_[hh], ovoff_[hh + 1], placed);
            }
            return;
        }
        const bridge::RingStream& u = r.unions[part - np];
        i64 v = 0;
        for (i64 len : u.sizes) {
            ring(u.x, u.y, v, v + len, placed);
            v += len;
        }
    };
    std::vector<std::pair<i32, Trans>> stack;
    for (i64 t : index.tops()) stack.emplace_back(static_cast<i32>(t), Trans{});
    while (!stack.empty()) {
        const auto [cell, t] = stack.back();
        stack.pop_back();
        const std::size_t c = static_cast<std::size_t>(cell);
        if (li.sub_bb[c].empty()) continue;
        for (i64 k = r.root_off[c]; k < r.root_off[c + 1]; ++k) put(r.roots[static_cast<std::size_t>(k)], t);
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const std::size_t e = static_cast<std::size_t>(pl.child);
            if (li.sub_bb[e].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) {
                const Trans tm = compose(t, pl.member(m));
                auto implicit = [&](i32 rep) {
                    if (r.has_images[c] && r.made.count(ImageKey{static_cast<i32>(p), rep, m})) return;
                    put(rep, tm);
                };
                if (r.whole[e]) {
                    implicit(r.content_item[e]);
                    continue;
                }
                for (i64 k = r.leave_off[e]; k < r.leave_off[e + 1]; ++k) implicit(r.leaving[static_cast<std::size_t>(k)]);
                stack.emplace_back(pl.child, tm);
            }
        }
    }
}

// The first stage's view: every occurrence of every cell, from the top down
// (members expanded, subtrees without the layer skipped): the unmarked
// polygons placed into the answer, the marked ones into the pool, which is
// merged once at the end.
void HierMerge::flat_view_top_pool(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes,
                                   bool every_polygon_resident) const {
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    x.clear();
    y.clear();
    sizes.clear();
    std::vector<i64> px, py, psizes;
    auto put_polygon = [&](i32 poly, const Trans& t) {
        const std::size_t k = static_cast<std::size_t>(poly);
        const bool pooled = !every_polygon_resident && mark_[k].load(std::memory_order_relaxed);
        std::vector<i64>& ox = pooled ? px : x;
        std::vector<i64>& oy = pooled ? py : y;
        std::vector<i64>& os = pooled ? psizes : sizes;
        put_ring(hx_, hy_, hvoff_[k], hvoff_[k + 1], t, ox, oy, os);
        for (i64 h = hole_off_[k]; h < hole_off_[k + 1]; ++h) {
            const std::size_t hh = static_cast<std::size_t>(h);
            put_ring(ox_, oy_, ovoff_[hh], ovoff_[hh + 1], t, ox, oy, os);
        }
    };
    std::vector<std::pair<i32, Trans>> stack;
    for (i64 t : index.tops()) stack.emplace_back(static_cast<i32>(t), Trans{});
    while (!stack.empty()) {
        const auto [cell, t] = stack.back();
        stack.pop_back();
        const std::size_t c = static_cast<std::size_t>(cell);
        if (li.sub_bb[c].empty()) continue;
        for (i64 k = li.cell_off[c]; k < li.cell_off[c + 1]; ++k) put_polygon(li.cell_rows[static_cast<std::size_t>(k)], t);
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            if (li.sub_bb[static_cast<std::size_t>(pl.child)].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) stack.emplace_back(pl.child, compose(t, pl.member(m)));
        }
    }
    if (psizes.empty()) return;
    bridge::RingSpans<int64_t> spans;
    spans.x = px.data();
    spans.y = py.data();
    spans.sizes = psizes.data();
    spans.ring_count = psizes.size();
    spans.vertex_count = px.size();
    spans.clockwise = true;
    api::PolygonSet set(bridge::exact_merge_spans(spans, layer_key_));
    std::vector<i64>().swap(px);
    std::vector<i64>().swap(py);
    std::vector<i64>().swap(psizes);
    bridge::RingStream pool;
    bridge::hull_and_hole_rings_from_polygon_set(set, pool);
    x.insert(x.end(), pool.x.begin(), pool.x.end());
    y.insert(y.end(), pool.y.begin(), pool.y.end());
    sizes.insert(sizes.end(), pool.sizes.begin(), pool.sizes.end());
}

}  // namespace davinci::hier
