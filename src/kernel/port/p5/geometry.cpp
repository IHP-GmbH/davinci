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
#include "port/p5/graph.hpp"
#include "bridge/rings.hpp"
#include "api/polygon_set.hpp"
#include "geometry/reference_perimeter.hpp"
#include "connectivity/net_components.hpp"
#include <algorithm>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <omp.h>

namespace davinci::port::p5 {
namespace {
void add_checked(int64_t& to, int64_t value) {
    int64_t sum;
    if (__builtin_add_overflow(to, value, &sum)) throw std::overflow_error("nets: total exceeds int64");
    to = sum;
}
}
NetGeometry net_geometry(ColumnView x, ColumnView y, ColumnView sizes,
    ColumnView net, int64_t nets, bool perimeter, bool geometry, int threads) {
    return net_geometry_of(x, y, sizes, net, nets, Column(), perimeter, geometry, threads);
}
// Every net's merge and measures, or with a non-empty `wanted` (one flag a
// net) only the flagged nets': the unflagged nets' rows are grouped with the
// rest but never taken, merged or measured, and their totals stay zero.
NetGeometry net_geometry_of(ColumnView x, ColumnView y, ColumnView sizes,
    ColumnView net, int64_t nets, ColumnView wanted, bool perimeter, bool geometry, int threads) {
    if (nets < 0 || threads < 0 || sizes.size() != net.size() || x.size() != y.size())
        throw std::invalid_argument("nets: invalid column sizes or counts");
    if (!wanted.empty() && static_cast<int64_t>(wanted.size()) != nets)
        throw std::invalid_argument("nets: the wanted mask needs one flag a net");
    auto starts = ring_starts(sizes);
    if (starts.back() != static_cast<int64_t>(x.size())) throw std::invalid_argument("nets: sizes do not tile vertices");
    Column ptr, members; group_csr(net, nets, ptr, members);
    // The nets merged, in net order: every net, or the flagged ones (the
    // mask compacted once). Merged streams are held per chosen net only.
    Column chosen;
    if (wanted.empty()) {
        chosen.resize(static_cast<size_t>(nets));
        std::iota(chosen.begin(), chosen.end(), int64_t{0});
    } else {
        chosen = nonzero(wanted);
    }
    const auto count = static_cast<int64_t>(chosen.size());
    std::vector<bridge::RingStream> merged(geometry ? chosen.size() : 0);
    NetGeometry out; out.area.assign(nets, 0); out.boundary.assign(nets, 0);
    std::exception_ptr error;
    const int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(dynamic)
    for (int64_t i = 0; i < count; ++i) {
        const int64_t c = chosen[i];
        try {
            if (ptr[c] == ptr[c + 1]) continue;
            const std::span<const int64_t> ids(members.data() + ptr[c], ptr[c + 1] - ptr[c]);
            auto input = take_rings(x, y, sizes, starts, ids, 1);
            auto region = bridge::polygon_set_from_rings(0, input.x.data(), input.y.data(), input.sizes.data(), input.sizes.size(), true);
            bridge::RingStream measured;
            auto& stream = geometry ? merged[i] : measured;
            bridge::rings_from_polygon_set(*region, stream);
            auto areas = ring_areas(stream.x, stream.y, stream.sizes, 1);
            for (auto a : areas) add_checked(out.area[c], a);
            if (perimeter) {
                for (const auto& path : region->get_data().paths) {
                    double value = geometry::reference_perimeter_dbu(path);
                    if (!(value < 9223372036854775808.0)) throw std::overflow_error("nets: perimeter exceeds int64");
                    add_checked(out.boundary[c], static_cast<int64_t>(value));
                }
            }
        } catch (...) {
#pragma omp critical(p5_net_error)
            { if (!error) error = std::current_exception(); }
        }
    }
    if (error) std::rethrow_exception(error);
    if (geometry) {
        for (int64_t i = 0; i < count; ++i) {
            auto& stream = merged[i];
            out.rings.x.insert(out.rings.x.end(), stream.x.begin(), stream.x.end());
            out.rings.y.insert(out.rings.y.end(), stream.y.begin(), stream.y.end());
            out.rings.sizes.insert(out.rings.sizes.end(), stream.sizes.begin(), stream.sizes.end());
            out.net.insert(out.net.end(), stream.sizes.size(), chosen[i]);
            stream = bridge::RingStream();  // free each net's copy as it is appended
        }
    }
    return out;
}
Column gather(ColumnView values, ColumnView indices) {
    for (auto i : indices)
        if (i < 0 || static_cast<uint64_t>(i) >= values.size()) throw std::invalid_argument("gather: index out of range");
    Column out(indices.size());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < indices.size(); ++i) out[i] = values[indices[i]];
    return out;
}
Column net_remap(int64_t nets, const std::vector<Column>& groups, int threads) {
    if (nets < 0) throw std::invalid_argument("nets: negative count");
    Column a, b;
    for (const auto& group : groups) {
        for (auto i : group) {
            if (i < 0 || i >= nets) throw std::invalid_argument("nets: group id out of range");
            a.push_back(group[0]); b.push_back(i);
        }
    }
    Column out(nets);
    connectivity::edge_components(nets, a.data(), b.data(), a.size(), 0, false, false, threads, out.data());
    return out;
}
Column nonzero(ColumnView values) {
    Column out;
    for (size_t i = 0; i < values.size(); ++i) if (values[i]) out.push_back(i);
    return out;
}
Column ring_order(ColumnView x, ColumnView y, ColumnView sizes, ColumnView frame) {
    if (x.size() != y.size() || sizes.size() != frame.size()) throw std::invalid_argument("rings: column sizes differ");
    auto starts = ring_starts(sizes);
    if (starts.back() != static_cast<int64_t>(x.size())) throw std::invalid_argument("rings: sizes do not tile vertices");
    struct Box { int64_t x0, y0, x1, y1; }; std::vector<Box> boxes(sizes.size());
    for (size_t r = 0; r < sizes.size(); ++r) {
        if (!sizes[r]) { boxes[r] = {0,0,0,0}; continue; }
        Box box{x[starts[r]], y[starts[r]], x[starts[r]], y[starts[r]]};
        for (int64_t i = starts[r] + 1; i < starts[r + 1]; ++i) {
            box.x0 = std::min(box.x0, x[i]); box.y0 = std::min(box.y0, y[i]);
            box.x1 = std::max(box.x1, x[i]); box.y1 = std::max(box.y1, y[i]);
        }
        boxes[r] = box;
    }
    Column out(sizes.size()); std::iota(out.begin(), out.end(), 0);
    std::stable_sort(out.begin(), out.end(), [&](auto a, auto b) {
        const auto& x = boxes[a]; const auto& y = boxes[b];
        if (frame[a] != frame[b]) return frame[a] < frame[b];
        if (x.x0 != y.x0) return x.x0 < y.x0;
        if (x.y0 != y.y0) return x.y0 < y.y0;
        if (x.x1 != y.x1) return x.x1 < y.x1;
        return x.y1 < y.y1;
    });
    return out;
}
Column net_remap_columns(int64_t nets, const std::vector<std::vector<Column>>& groups, int threads) {
    std::vector<Column> joined;
    for (const auto& group : groups) {
        Column one;
        for (const auto& column : group) one.insert(one.end(), column.begin(), column.end());
        joined.push_back(std::move(one));
    }
    return net_remap(nets, joined, threads);
}
}  // namespace davinci::port::p5
