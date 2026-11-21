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

#include "geometry/topology.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

struct RingTopologyInfo {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    long double area_abs = 0.0L;
    bool is_positive = true;
    Clipper2Lib::Point64 probe = Clipper2Lib::Point64(0, 0);
    bool valid = false;
};

} // namespace

namespace davinci::geometry::topology {

bool validate_indices(const std::vector<int32_t>& parent_idx,
                      const std::vector<int32_t>& owner_idx,
                      size_t path_count) {
    if (parent_idx.size() != path_count || owner_idx.size() != path_count) {
        return false;
    }
    for (size_t i = 0; i < path_count; ++i) {
        const int32_t parent = parent_idx[i];
        const int32_t owner = owner_idx[i];
        if (parent < -1 || (parent >= 0 && static_cast<size_t>(parent) >= path_count)) {
            return false;
        }
        if (owner < 0 || static_cast<size_t>(owner) >= path_count) {
            return false;
        }
    }
    return true;
}

void assign_self_topology(LayerPolygons& layer) {
    const size_t n = layer.paths.size();
    layer.parent_idx.assign(n, -1);
    layer.owner_idx.resize(n);
    for (size_t i = 0; i < n; ++i) {
        layer.owner_idx[i] = static_cast<int32_t>(i);
    }
    layer.topology_valid = true;
}

bool has_negative_ring(const Clipper2Lib::Paths64& paths) {
    for (const auto& path : paths) {
        if (path.size() < 3) continue;
        if (!Clipper2Lib::IsPositive(path)) {
            return true;
        }
    }
    return false;
}

bool build_sidecar_from_paths(const Clipper2Lib::Paths64& paths,
                              std::vector<int32_t>& parent_idx,
                              std::vector<int32_t>& owner_idx) {
    const size_t n = paths.size();
    parent_idx.assign(n, -1);
    owner_idx.resize(n);
    for (size_t i = 0; i < n; ++i) {
        owner_idx[i] = static_cast<int32_t>(i);
    }
    if (n == 0) {
        return true;
    }

    std::vector<RingTopologyInfo> infos(n);
    std::vector<size_t> valid_indices;
    valid_indices.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& path = paths[i];
        if (path.size() < 3) continue;

        const double signed_area = Clipper2Lib::Area(path);
        if (signed_area == 0.0) continue;

        const auto bounds = Clipper2Lib::GetBounds(path);
        RingTopologyInfo info;
        info.min_x = bounds.left;
        info.min_y = bounds.top;
        info.max_x = bounds.right;
        info.max_y = bounds.bottom;
        info.area_abs = std::abs(static_cast<long double>(signed_area));
        info.is_positive = signed_area > 0.0;
        info.probe = path[0];
        info.valid = true;

        infos[i] = info;
        valid_indices.push_back(i);
    }

    if (valid_indices.empty()) {
        return true;
    }

    int64_t gmin_x = std::numeric_limits<int64_t>::max();
    int64_t gmin_y = std::numeric_limits<int64_t>::max();
    int64_t gmax_x = std::numeric_limits<int64_t>::min();
    int64_t gmax_y = std::numeric_limits<int64_t>::min();
    for (size_t idx : valid_indices) {
        const auto& info = infos[idx];
        gmin_x = std::min(gmin_x, info.min_x);
        gmin_y = std::min(gmin_y, info.min_y);
        gmax_x = std::max(gmax_x, info.max_x);
        gmax_y = std::max(gmax_y, info.max_y);
    }

    const int64_t span_x = std::max<int64_t>(1, gmax_x - gmin_x + 1);
    const int64_t span_y = std::max<int64_t>(1, gmax_y - gmin_y + 1);
    const int64_t ring_count = static_cast<int64_t>(valid_indices.size());
    const int64_t target_cells = std::max<int64_t>(
        64,
        std::min<int64_t>(262144, ring_count * 4)
    );
    const long double world_area =
        static_cast<long double>(span_x) * static_cast<long double>(span_y);
    long double cell = std::sqrt(world_area / static_cast<long double>(target_cells));
    if (!std::isfinite(static_cast<double>(cell)) || cell < 1.0L) {
        cell = 1.0L;
    }
    int64_t cell_size = static_cast<int64_t>(std::ceil(cell));
    if (cell_size < 1) cell_size = 1;

    int nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
    int ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
    constexpr int64_t kMaxCells = 1'048'576;
    while (static_cast<int64_t>(nx) * static_cast<int64_t>(ny) > kMaxCells) {
        cell_size *= 2;
        nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
        ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
    }

    std::vector<std::vector<int32_t>> cells(static_cast<size_t>(nx) * static_cast<size_t>(ny));
    for (size_t idx : valid_indices) {
        const auto& info = infos[idx];
        int ix0 = static_cast<int>((info.min_x - gmin_x) / cell_size);
        int ix1 = static_cast<int>((info.max_x - gmin_x) / cell_size);
        int iy0 = static_cast<int>((info.min_y - gmin_y) / cell_size);
        int iy1 = static_cast<int>((info.max_y - gmin_y) / cell_size);
        ix0 = std::max(0, std::min(ix0, nx - 1));
        ix1 = std::max(0, std::min(ix1, nx - 1));
        iy0 = std::max(0, std::min(iy0, ny - 1));
        iy1 = std::max(0, std::min(iy1, ny - 1));

        for (int gy = iy0; gy <= iy1; ++gy) {
            const int row_base = gy * nx;
            for (int gx = ix0; gx <= ix1; ++gx) {
                cells[static_cast<size_t>(row_base + gx)].push_back(static_cast<int32_t>(idx));
            }
        }
    }

    for (size_t idx : valid_indices) {
        const auto& child = infos[idx];

        int gx = static_cast<int>((child.probe.x - gmin_x) / cell_size);
        int gy = static_cast<int>((child.probe.y - gmin_y) / cell_size);
        gx = std::max(0, std::min(gx, nx - 1));
        gy = std::max(0, std::min(gy, ny - 1));
        const auto& candidates = cells[static_cast<size_t>(gy * nx + gx)];
        if (candidates.empty()) {
            continue;
        }

        int32_t best_parent = -1;
        long double best_area = std::numeric_limits<long double>::max();

        for (int pass = 0; pass < 2; ++pass) {
            const bool enforce_opposite_orientation = (pass == 0);
            bool found_in_pass = false;

            for (int32_t cand_i : candidates) {
                if (cand_i < 0) continue;
                const size_t cand_idx = static_cast<size_t>(cand_i);
                if (cand_idx == idx || cand_idx >= n) continue;

                const auto& cand = infos[cand_idx];
                if (!cand.valid || cand.area_abs <= child.area_abs) continue;
                if (enforce_opposite_orientation && (cand.is_positive == child.is_positive)) {
                    continue;
                }
                if (child.probe.x < cand.min_x || child.probe.x > cand.max_x ||
                    child.probe.y < cand.min_y || child.probe.y > cand.max_y) {
                    continue;
                }

                const auto pip = Clipper2Lib::PointInPolygon(child.probe, paths[cand_idx]);
                if (pip == Clipper2Lib::PointInPolygonResult::IsOutside) {
                    continue;
                }

                if (cand.area_abs < best_area) {
                    best_area = cand.area_abs;
                    best_parent = static_cast<int32_t>(cand_idx);
                    found_in_pass = true;
                }
            }

            if (found_in_pass) break;
        }

        parent_idx[idx] = best_parent;
    }

    for (size_t i = 0; i < n; ++i) {
        if (!infos[i].valid) {
            owner_idx[i] = static_cast<int32_t>(i);
            continue;
        }
        if (infos[i].is_positive) {
            owner_idx[i] = static_cast<int32_t>(i);
            continue;
        }

        int32_t cur = parent_idx[i];
        while (cur >= 0 && static_cast<size_t>(cur) < n) {
            if (infos[static_cast<size_t>(cur)].valid &&
                infos[static_cast<size_t>(cur)].is_positive) {
                owner_idx[i] = cur;
                break;
            }
            cur = parent_idx[static_cast<size_t>(cur)];
        }
    }

    return validate_indices(parent_idx, owner_idx, n);
}

void attach_or_throw(LayerPolygons& layer, std::string_view context) {
    if (layer.paths.empty()) {
        layer.invalidate_topology();
        return;
    }

    if (!has_negative_ring(layer.paths)) {
        assign_self_topology(layer);
        return;
    }

    std::vector<int32_t> parent_idx;
    std::vector<int32_t> owner_idx;
    if (build_sidecar_from_paths(layer.paths, parent_idx, owner_idx)) {
        layer.parent_idx = std::move(parent_idx);
        layer.owner_idx = std::move(owner_idx);
        layer.topology_valid = true;
        return;
    }

    throw std::runtime_error(
        std::string(context) + ": failed to build topology for non-empty geometry"
    );
}

void enforce_or_throw(LayerPolygons& layer, std::string_view context) {
    if (layer.paths.empty()) {
        layer.invalidate_topology();
        return;
    }
    if (layer.has_valid_topology()) {
        return;
    }

    const size_t n = layer.paths.size();
    if (validate_indices(layer.parent_idx, layer.owner_idx, n)) {
        layer.topology_valid = true;
        return;
    }

    throw std::runtime_error(
        std::string(context) + ": invalid topology for non-empty geometry"
    );
}

std::vector<uint8_t> compute_depth_parity(const std::vector<int32_t>& parent_idx) {
    const size_t n = parent_idx.size();
    std::vector<int32_t> memo_depth(n, -1);
    std::vector<uint8_t> parity(n, 0);
    std::vector<uint8_t> state(n, 0); // 0=unseen, 1=visiting, 2=done

    auto valid_parent = [n](int32_t p) -> bool {
        return p >= 0 && static_cast<size_t>(p) < n;
    };

    for (size_t i = 0; i < n; ++i) {
        if (state[i] == 2) continue;

        std::vector<size_t> stack;
        stack.reserve(8);
        size_t cur = i;

        while (true) {
            if (state[cur] == 2) break;
            if (state[cur] == 1) {
                memo_depth[cur] = 0;
                state[cur] = 2;
                break;
            }

            state[cur] = 1;
            stack.push_back(cur);

            const int32_t parent = parent_idx[cur];
            if (!valid_parent(parent)) {
                memo_depth[cur] = 0;
                state[cur] = 2;
                break;
            }

            cur = static_cast<size_t>(parent);
        }

        int32_t depth = memo_depth[cur];
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
            const size_t idx = *it;
            if (state[idx] == 2) {
                depth = memo_depth[idx];
                continue;
            }
            ++depth;
            memo_depth[idx] = depth;
            state[idx] = 2;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t depth = memo_depth[i];
        parity[i] = static_cast<uint8_t>((depth < 0 ? 0 : (depth & 1)));
    }

    return parity;
}

} // namespace davinci::geometry::topology
