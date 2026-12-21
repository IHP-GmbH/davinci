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

#include "port/p4/distance_detail.hpp"

namespace davinci::port::p4 {

namespace distance_detail {

namespace {

std::atomic<std::int64_t> net_merges{0};       // merge-engine calls merge_net_rings made, since load

}  // namespace

}  // namespace distance_detail

std::int64_t net_merge_calls() { return net_merges.load(); }

// EVERY NET MERGED BY ONE MERGE (1.2.0 merged the whole stream once, keyed by
// net). Different nets keep their boundaries even where their projected
// images abut or overlap, as the deep carry-key merge does: so the nets are
// packed apart along Y first -- each net's box shifted to start at its band,
// bands a gap apart. ALONG Y because the merge sweeps in y: a scanline then
// crosses one net's edges, as each net's own merge did, rather than every net's
// -- packing along x made every scanline cross every net, and nets drawn alike
// stacked their horizontal edges on one scanline, the sweep's slow case. The bands are spaced (one running sum; refused past 2^60) -- an integer shift,
// exact both ways; nets in separate bands cannot touch, and one merge of all
// of them answers each net as its own merge does. Each hull path is returned
// to its net by the band of its first point (a hole follows its owner), the
// paths are put in net order (owner / parent indices remapped) and shifted back.
std::unique_ptr<api::PolygonSet> merge_net_rings(std::uint32_t key,
    p5::ColumnView x, p5::ColumnView y,
    const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& labels,
    std::vector<std::int64_t>& polygon_labels) {
    using I = std::int64_t;
    if (x.size() != y.size() || sizes.size() != labels.size())
        throw std::invalid_argument("net merge: unequal columns");
    std::vector<std::size_t> starts(sizes.size()+1, 0);
    for (std::size_t r = 0; r < sizes.size(); ++r) {
        if (sizes[r] < 0 || static_cast<std::uint64_t>(sizes[r]) > x.size()-starts[r])
            throw std::invalid_argument("net merge: invalid ring sizes");
        starts[r+1] = starts[r] + sizes[r];
    }
    if (starts.back() != x.size()) throw std::invalid_argument("net merge: unused vertices");
    // the rows in net order (one stable sort), the nets and their first rows
    std::vector<std::size_t> order(sizes.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return labels[a] < labels[b]; });
    std::vector<I> nets;
    std::vector<std::size_t> first;
    for (std::size_t i = 0; i < order.size(); ++i)
        if (i == 0 || labels[order[i]] != labels[order[i-1]]) { nets.push_back(labels[order[i]]); first.push_back(i); }
    first.push_back(order.size());
    const std::size_t count = nets.size();
    std::vector<I> lo(count, std::numeric_limits<I>::max()), hi(count, std::numeric_limits<I>::min()), band(count+1, 0);
#pragma omp parallel for schedule(static)
    for (std::size_t g = 0; g < count; ++g)
        for (std::size_t i = first[g]; i < first[g+1]; ++i)
            for (std::size_t k = starts[order[i]]; k < starts[order[i]+1]; ++k) {
                lo[g] = std::min(lo[g], y[k]); hi[g] = std::max(hi[g], y[k]);
            }
    constexpr I gap = 16, limit = I{1} << 60;
    for (std::size_t g = 0; g < count; ++g) {
        if (lo[g] > hi[g]) { lo[g] = hi[g] = 0; }            // a net of empty rings
        const __int128 next = __int128(band[g]) + (__int128(hi[g]) - lo[g]) + gap;
        if (next > limit) throw std::overflow_error("net merge: packed nets exceed 2^60");
        band[g+1] = static_cast<I>(next);
    }
    std::vector<I> px(x.size()), py(y.size()), ps(sizes.size());
    std::vector<std::size_t> to(order.size() + 1, 0);
    for (std::size_t i = 0; i < order.size(); ++i) to[i+1] = to[i] + sizes[order[i]];
#pragma omp parallel for schedule(static)
    for (std::size_t g = 0; g < count; ++g)
        for (std::size_t i = first[g]; i < first[g+1]; ++i) {
            const auto r = order[i];
            ps[i] = sizes[r];
            for (std::size_t k = 0; k < static_cast<std::size_t>(sizes[r]); ++k) {
                px[to[i]+k] = x[starts[r]+k];
                py[to[i]+k] = y[starts[r]+k] - lo[g] + band[g];
            }
        }
    net_merges.fetch_add(1, std::memory_order_relaxed);
    auto merged = bridge::polygon_set_from_rings(key, px.data(), py.data(), ps.data(), ps.size(), true);
    const auto& data = merged->get_data();
    const std::size_t n = data.paths.size();
    if (data.owner_idx.size() != n || data.parent_idx.size() != n)
        throw std::invalid_argument("net merge: missing topology");
    if (n > static_cast<std::size_t>(INT32_MAX)) throw std::overflow_error("net merge: too many contours");
    // each path's net: a hull's by the band of its first point, a hole's by its owner
    const auto net_at = [&](I at) {
        return static_cast<std::size_t>(std::upper_bound(band.begin(), band.end() - 1, at) - band.begin() - 1);
    };
    std::vector<std::size_t> net_of(n, 0);
    for (std::size_t p = 0; p < n; ++p) {
        const auto owner = static_cast<std::size_t>(geometry::topology::normalize_owner_index(data.owner_idx[p], n, p));
        const auto hull = data.paths[owner].empty() ? p : owner;
        net_of[p] = data.paths[hull].empty() ? 0 : net_at(data.paths[hull].front().y);
    }
    std::vector<std::size_t> path_order(n);
    std::iota(path_order.begin(), path_order.end(), std::size_t{0});
    std::stable_sort(path_order.begin(), path_order.end(), [&](std::size_t a, std::size_t b) { return net_of[a] < net_of[b]; });
    std::vector<std::int32_t> where(n);
    for (std::size_t i = 0; i < n; ++i) where[path_order[i]] = static_cast<std::int32_t>(i);
    geometry::LayerPolygons out;
    out.layer_key = key;
    out.topology_valid = true;
    out.merge_normalized = false;
    out.paths.resize(n); out.owner_idx.resize(n); out.parent_idx.resize(n);
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        const auto p = path_order[i];
        const auto shift = band[net_of[p]] - lo[net_of[p]];
        out.paths[i] = data.paths[p];
        for (auto& point : out.paths[i]) point.y -= shift;
        out.owner_idx[i] = data.owner_idx[p] < 0 ? -1 : where[static_cast<std::size_t>(data.owner_idx[p])];
        out.parent_idx[i] = data.parent_idx[p] < 0 ? -1 : where[static_cast<std::size_t>(data.parent_idx[p])];
    }
    polygon_labels.clear();
    for (std::size_t i = 0; i < n; ++i)
        if (out.owner_idx[i] == static_cast<std::int32_t>(i)) polygon_labels.push_back(nets[net_of[path_order[i]]]);
    return std::make_unique<api::PolygonSet>(std::move(out));
}

namespace distance_detail {

namespace {

using Wide = __int128_t;

using Edge = std::array<I, 4>;

struct Part { Edge e; I row; };

std::vector<Part> parts(const checks::PositiveResult& r, bool both, bool partner_subject) {
    std::vector<Part> out;
    out.reserve(r.rows * (both ? 2 : 1));
    for (I i = 0; i < r.rows; ++i) {
        const I* a = r.first.data() + 4 * i;
        out.push_back({{a[0], a[1], a[2], a[3]}, r.subject_source_ids[i]});
    }
    if (both) for (I i = 0; i < r.rows; ++i) {
        const I* b = r.second.data() + 4 * i;
        out.push_back({{b[0], b[1], b[2], b[3]},
                       partner_subject ? r.intruder_source_ids[i] : -1});
    }
    return out;
}

std::vector<I> subtract(const std::vector<Part>& keep, const std::vector<Part>& cuts) {
    std::map<I, std::vector<Edge>> by_row;
    for (const auto& p : cuts) if (p.row >= 0) by_row[p.row].push_back(p.e);
    std::vector<std::vector<I>> answers(keep.size());
#pragma omp parallel for schedule(static)
    for (std::size_t k = 0; k < keep.size(); ++k) {
        const auto& p = keep[k];
        const auto& e = p.e;
        const bool x = std::abs(e[2] - e[0]) >= std::abs(e[3] - e[1]);
        const I sign = (x ? e[2] - e[0] : e[3] - e[1]) < 0 ? -1 : 1;
        auto at = [&](I px, I py) { return sign * (x ? px : py); };
        const I begin = at(e[0], e[1]), end = at(e[2], e[3]);
        // Interval cuts remove positive-length spans. A point marker has no
        // such span, so the preserved subtraction keeps every copy of it.
        if (begin == end) {
            answers[k].insert(answers[k].end(), e.begin(), e.end());
            continue;
        }
        struct Event { I at, delta, x, y; };
        std::vector<Event> events;
        auto found = by_row.find(p.row);
        if (found != by_row.end()) for (auto c : found->second) {
            I a = at(c[0], c[1]), b = at(c[2], c[3]);
            if (b < a) { std::swap(a, b); std::swap(c[0], c[2]); std::swap(c[1], c[3]); }
            if (a < begin) { a = begin; c[0] = e[0]; c[1] = e[1]; }
            if (b > end) { b = end; c[2] = e[2]; c[3] = e[3]; }
            if (a < b) { events.push_back({a, 1, c[0], c[1]}); events.push_back({b, -1, c[2], c[3]}); }
        }
        std::stable_sort(events.begin(), events.end(), [](auto a, auto b) {
            return a.at < b.at || (a.at == b.at && a.delta > b.delta);
        });
        I last = begin, px = e[0], py = e[1], depth = 0;
        auto emit = [&](I qx, I qy) { answers[k].insert(answers[k].end(), {px, py, qx, qy}); };
        for (const auto& ev : events) {
            if (!depth && last < ev.at) emit(ev.x, ev.y);
            depth += ev.delta; last = ev.at; px = ev.x; py = ev.y;
        }
        if (last < end) emit(e[2], e[3]);
    }
    std::vector<I> out;
    for (const auto& a : answers) out.insert(out.end(), a.begin(), a.end());
    return out;
}

Wide cross(I dx, I dy, I px, I py) { return Wide(dx) * py - Wide(dy) * px; }

int sign(Wide n) { return (n > 0) - (n < 0); }

bool contains(const Edge& e, I px, I py) {
    const I dx = e[2] - e[0], dy = e[3] - e[1];
    const Wide len = Wide(dx) * dx + Wide(dy) * dy;
    if (!len) return e[0] == px && e[1] == py;
    const Wide dot = Wide(px - e[0]) * dx + Wide(py - e[1]) * dy;
    const Wide c = cross(dx, dy, px - e[0], py - e[1]);
    return dot >= 0 && dot <= len && 4 * c * c < len;
}

bool intersects(const Edge& a, const Edge& b) {
    if (a[0] == a[2] && a[1] == a[3]) return contains(b, a[0], a[1]);
    if (b[0] == b[2] && b[1] == b[3]) return contains(a, b[0], b[1]);
    if (std::min(a[0], a[2]) > std::max(b[0], b[2]) ||
        std::min(b[0], b[2]) > std::max(a[0], a[2]) ||
        std::min(a[1], a[3]) > std::max(b[1], b[3]) ||
        std::min(b[1], b[3]) > std::max(a[1], a[3])) return false;
    auto crossed = [](const Edge& e, const Edge& f) {
        const int a = sign(cross(e[2] - e[0], e[3] - e[1], f[0] - e[0], f[1] - e[1]));
        const int b = sign(cross(e[2] - e[0], e[3] - e[1], f[2] - e[0], f[3] - e[1]));
        return !a || !b || a != b;
    };
    return crossed(a, b) && crossed(b, a);
}

bool point_near(I px, I py, const Edge& e, I rule) {
    const I dx = e[2] - e[0], dy = e[3] - e[1];
    const I ux = px - e[0], uy = py - e[1];
    const Wide len = Wide(dx) * dx + Wide(dy) * dy;
    if (!len) return true;
    const Wide dot = Wide(ux) * dx + Wide(uy) * dy;
    const Wide t = Wide(rule) * rule - rule;
    if (dot < 0) return Wide(ux) * ux + Wide(uy) * uy <= t;
    if (dot > len) return Wide(px - e[2]) * (px - e[2]) + Wide(py - e[3]) * (py - e[3]) <= t;
    const Wide c = cross(dx, dy, ux, uy), r = 2 * Wide(rule) - 1;
    return 4 * c * c < r * r * len;
}

bool near(const Edge& a, const Edge& b, I rule) {
    if (rule <= 0) return false;
    if (rule >= (I(1) << 30)) return true;
    return intersects(a, b) || point_near(a[0], a[1], b, rule) ||
        point_near(a[2], a[3], b, rule) || point_near(b[0], b[1], a, rule) ||
        point_near(b[2], b[3], a, rule);
}

std::vector<I> expression_streams(const bridge::KernelEdges& a, const bridge::KernelEdges& b, bool partner,
    checks::CheckOptions options, I below, I start, bool mode_or, bool both_edges, bool copy_props,
    const std::vector<I>& subject_nets, const std::vector<I>& partner_nets) {
    auto run = [&](I d, bool negative, bool lonely) {
        checks::PositiveResult out;
        options.rule_dbu = d;
        options.negative = negative;
        options.drop_lonely = lonely;
        options.return_source_ids = true;
        options.return_edge_ids = !negative;
        auto mine = a.span(), theirs = partner ? b.span() : mine;
        mine.polygon_nets = subject_nets.data(); mine.polygon_net_count = subject_nets.size();
        theirs.polygon_nets = partner ? partner_nets.data() : subject_nets.data();
        theirs.polygon_net_count = partner ? partner_nets.size() : subject_nets.size();
        checks::positive_check_pairs(checks::CompareOp::Lt, mine, theirs, options, out);
        return out;
    };
    auto upper = run(below, false, true);
    auto keep = parts(upper, both_edges, !partner);
    if (copy_props && !partner && options.pool == checks::POOL_SELF) {
        // The pair reader sees the same symmetric marker once per net. Its
        // row identity survives copying, so both copies subtract the same cuts.
        for (I r = 0; r < upper.rows; ++r) {
            const auto first = upper.subject_source_ids[r], second = upper.intruder_source_ids[r];
            const auto mine = a.polygon_ids[first], theirs = a.polygon_ids[second];
            if (mine < 0 || theirs < 0 || static_cast<std::size_t>(std::max(mine, theirs)) >= subject_nets.size())
                throw std::invalid_argument("expression marker has no polygon net");
            if (subject_nets[mine] == subject_nets[theirs]) continue;
            const I* e = upper.first.data() + 4*r;
            keep.push_back({{e[0], e[1], e[2], e[3]}, first});
            if (both_edges) {
                e = upper.second.data() + 4*r;
                keep.push_back({{e[0], e[1], e[2], e[3]}, second});
            }
        }
    }
    auto lower = run(start, mode_or, !mode_or);
    auto cut = parts(lower, !mode_or, !partner);
    if (!mode_or) return subtract(keep, cut);
    keep.insert(keep.end(), cut.begin(), cut.end());
    std::vector<I> out;
    for (const auto& p : keep) out.insert(out.end(), p.e.begin(), p.e.end());
    return out;
}

}  // namespace

}  // namespace distance_detail

std::vector<I> expression(api::PolygonSet& subject, api::PolygonSet* partner,
    checks::CheckOptions options, I below, I start, bool mode_or, bool both_edges, bool copy_props,
    const std::vector<I>& subject_nets, const std::vector<I>& partner_nets) {
    bridge::KernelEdges a, b;
    bridge::collect_kernel_edges(subject, a);
    if (partner) bridge::collect_kernel_edges(*partner, b);
    return expression_streams(a, b, partner != nullptr, options, below, start, mode_or,
                               both_edges, copy_props, subject_nets, partner_nets);
}

std::vector<I> edge_expression(api::EdgeSet& subject, api::EdgeSet* partner,
    checks::CheckOptions options, I below, I start, bool mode_or, bool both_edges) {
    bridge::KernelEdges a, b;
    bridge::collect_kernel_edges(subject, a);
    if (partner) bridge::collect_kernel_edges(*partner, b);
    options.pool = partner ? checks::POOL_TWO_LAYER : checks::POOL_SELF;
    options.with_shielding = false;
    return expression_streams(a, b, partner != nullptr, options, below, start, mode_or,
                               both_edges, false, {}, {});
}

std::vector<I> distance_rows(const I* columns, I n, I lo, I hi, bool negate) {
    return distance_rows(packed_pair_view(columns, n), lo, hi, negate);
}

std::vector<I> distance_rows(const PairView& pairs, I lo, I hi, bool negate) {
    const auto& c = pairs.columns;
    const size_t n = c[0].size();
    const auto in_range = [](I word) { return word >= -(I(1) << 29) && word <= (I(1) << 29); };
    for (const auto& column : c) {
        if (!std::all_of(column.begin(), column.end(), in_range))
            throw std::overflow_error("edge-pair distance coordinates exceed the proven bound");
    }
    std::vector<unsigned char> keep(n);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const Edge a{c[0][i], c[1][i], c[2][i], c[3][i]};
        const Edge b{c[4][i], c[5][i], c[6][i], c[7][i]};
        const bool hit = !near(a, b, lo) && (hi < 0 || near(a, b, hi));
        keep[i] = hit != negate;
    }
    std::vector<I> out;
    for (I i = 0; i < n; ++i) if (keep[i]) out.push_back(i);
    return out;
}

std::vector<I> edge_windows_rows(p5::ColumnView rows, I reach) {
    const I n = rows.size() / 4;
    std::vector<I> out(4*n);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) {
        const auto e = rows.begin() + 4*i;
        out[4*i] = std::min(e[0], e[2]) - reach;
        out[4*i+1] = std::min(e[1], e[3]) - reach;
        out[4*i+2] = std::max(e[0], e[2]) + reach;
        out[4*i+3] = std::max(e[1], e[3]) + reach;
    }
    return out;
}

std::vector<I> edge_set_windows(api::EdgeSet& edges, I reach) {
    std::vector<int32_t> rows;
    // The extrema are invariant under reversing both endpoints.
    bridge::edges_from_edge_set(edges, false, rows);
    return edge_windows_rows(p5::ColumnView(rows.data(), rows.size()), reach);
}

std::vector<I> edge_windows(api::PolygonSet& region, I reach, I sloped_reach) {
    bridge::KernelEdges edges;
    bridge::collect_kernel_edges(region, edges);
    std::vector<I> out(4*edges.count);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < edges.count; ++i) {
        I e[4];
        for (int c = 0; c < 4; ++c) e[c] = edges.wide ? edges.wide_rows[4*i+c] : edges.narrow_rows[4*i+c];
        const I grow = e[0] == e[2] || e[1] == e[3] ? reach : sloped_reach;
        out[4*i] = std::min(e[0], e[2]) - grow;
        out[4*i+1] = std::min(e[1], e[3]) - grow;
        out[4*i+2] = std::max(e[0], e[2]) + grow;
        out[4*i+3] = std::max(e[1], e[3]) + grow;
    }
    return out;
}

std::vector<I> ring_boxes(p5::ColumnView x, p5::ColumnView y, p5::ColumnView sizes, I n) {
    if (n < 0 || static_cast<size_t>(n) > sizes.size())
        throw std::out_of_range("ring size row out of range");
    std::vector<I> offsets(n+1, 0), out(4*n, 0);
    for (I i = 0; i < n; ++i) {
        if (sizes[i] < 0) throw std::invalid_argument("negative ring size");
        if (__builtin_add_overflow(offsets[i], sizes[i], &offsets[i+1]))
            throw std::overflow_error("ring vertex count overflow");
    }
    if (static_cast<size_t>(offsets.back()) > std::min(x.size(), y.size()))
        throw std::out_of_range("ring vertex out of range");
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) if (sizes[i]) {
        const auto bx = std::minmax_element(x.begin()+offsets[i], x.begin()+offsets[i+1]);
        const auto by = std::minmax_element(y.begin()+offsets[i], y.begin()+offsets[i+1]);
        out[4*i] = *bx.first; out[4*i+1] = *by.first;
        out[4*i+2] = *bx.second; out[4*i+3] = *by.second;
    }
    return out;
}

std::unique_ptr<api::PolygonSet> grown_boxes(api::PolygonSet& region, I reach) {
    const auto& data = region.get_data();
    bridge::PolygonGroups groups;
    std::vector<bridge::GridBox> boxes;
    if (data.has_valid_topology()) {
        if (!bridge::group_polygons(data, groups, boxes))
            throw std::invalid_argument("distance windows need valid polygon owners");
    } else {
        boxes.reserve(data.paths.size());
        for (const auto& path : data.paths) boxes.push_back(bridge::box_of_path(path));
    }
    geometry::LayerPolygons result;
    result.layer_key = data.layer_key;
    const I n = boxes.size();
    result.paths.resize(n, Clipper2Lib::Path64(4));
    result.parent_idx.assign(n, -1);
    result.owner_idx.resize(n);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < n; ++i) {
        auto b = boxes[i];
        if (!groups.start.empty()) for (auto k = groups.first(i); k < groups.last(i); ++k) {
            const auto p = bridge::box_of_path(data.paths[groups.path(k)]);
            b.x0 = std::min(b.x0, p.x0); b.y0 = std::min(b.y0, p.y0);
            b.x1 = std::max(b.x1, p.x1); b.y1 = std::max(b.y1, p.y1);
        }
        const I x0 = b.x0 - reach, y0 = b.y0 - reach, x1 = b.x1 + reach, y1 = b.y1 + reach;
        result.paths[i] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        result.owner_idx[i] = static_cast<std::int32_t>(i);
    }
    return std::make_unique<api::PolygonSet>(std::move(result));
}

std::vector<unsigned char> symmetry(I n, bool flag) {
    return std::vector<unsigned char>(n, flag);
}

bool top_net_labels(const std::vector<I>& labels, const std::vector<I>& frames, I top) {
    bool valid = true;
#pragma omp parallel for schedule(static) reduction(&& : valid)
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const auto label = labels[r];
        valid = valid && label >= 0 && static_cast<std::size_t>(label) < frames.size() && frames[label] == top;
    }
    return valid;
}

bool singleton_net_labels(const std::vector<I>& labels, const std::vector<I>& frames,
    const std::vector<I>& multiplicity) {
    bool valid = true;
#pragma omp parallel for schedule(static) reduction(&& : valid)
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const I label = labels[r];
        if (label < 0 || static_cast<std::size_t>(label) >= frames.size()) { valid = false; continue; }
        const I cell = frames[label];
        valid = valid && cell >= 0 && static_cast<std::size_t>(cell) < multiplicity.size() &&
            multiplicity[cell] == 1;
    }
    return valid;
}

}  // namespace davinci::port::p4
