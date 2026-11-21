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

#include "filtering/hole_filter.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/topology.hpp"

#include <stdexcept>

namespace {
using davinci::geometry::topology::normalize_owner_index;

davinci::filtering::HoleSelectionMaps build_selection_maps_from_mask(
    const std::vector<int32_t>& parent_idx,
    const std::vector<int32_t>& owner_idx,
    const std::vector<uint8_t>& selected_mask) {
    davinci::filtering::HoleSelectionMaps out;
    const size_t n = owner_idx.size();
    if (n == 0) {
        return out;
    }
    if (selected_mask.size() != n) {
        throw std::runtime_error("Invalid hole selection mask size");
    }

    out.selected_mask = selected_mask;
    out.old_to_new.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (out.selected_mask[i] == 0) continue;
        out.old_to_new[i] = static_cast<int32_t>(out.selected_count++);
    }

    if (out.selected_count == 0) {
        return out;
    }

    out.remapped_parent.assign(out.selected_count, -1);
    out.remapped_owner.assign(out.selected_count, -1);

    for (size_t old_idx = 0; old_idx < n; ++old_idx) {
        if (out.selected_mask[old_idx] == 0) continue;

        const int32_t new_idx = out.old_to_new[old_idx];
        int32_t parent = -1;
        if (old_idx < parent_idx.size()) {
            const int32_t in_parent = parent_idx[old_idx];
            if (in_parent >= 0 &&
                static_cast<size_t>(in_parent) < n &&
                out.selected_mask[static_cast<size_t>(in_parent)] != 0) {
                parent = out.old_to_new[static_cast<size_t>(in_parent)];
            }
        }

        const int32_t owner_old = normalize_owner_index(owner_idx[old_idx], n, old_idx);
        int32_t owner = new_idx;
        if (out.selected_mask[static_cast<size_t>(owner_old)] != 0) {
            owner = out.old_to_new[static_cast<size_t>(owner_old)];
        }
        if (owner < 0) owner = new_idx;

        out.remapped_parent[static_cast<size_t>(new_idx)] = parent;
        out.remapped_owner[static_cast<size_t>(new_idx)] = owner;
    }

    return out;
}

} // namespace

namespace davinci::filtering {

HoleSelectionMaps build_hole_selection_maps(const std::vector<int32_t>& parent_idx,
                                            const std::vector<int32_t>& owner_idx,
                                            int64_t min_count,
                                            int64_t max_count) {
    if (min_count < 0 || max_count < 0) {
        throw std::runtime_error("with_holes expects non-negative counts");
    }
    if (max_count < min_count) {
        throw std::runtime_error("with_holes expects min_count <= max_count");
    }

    HoleSelectionMaps out;
    const size_t n = owner_idx.size();
    if (n == 0) {
        return out;
    }

    std::vector<int64_t> hole_counts(n, 0);
    std::vector<uint8_t> selected_owner(n, 0);
    std::vector<uint8_t> selected_mask(n, 0);

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) {
            hole_counts[static_cast<size_t>(owner)] += 1;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) continue;

        const int64_t holes = hole_counts[i];
        if (holes >= min_count && holes <= max_count) {
            selected_owner[i] = 1;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (selected_owner[static_cast<size_t>(owner)] == 0) continue;
        selected_mask[i] = 1;
    }

    return build_selection_maps_from_mask(parent_idx, owner_idx, selected_mask);
}

HoleSelectionMaps build_without_hole_selection_maps(const std::vector<int32_t>& parent_idx,
                                                    const std::vector<int32_t>& owner_idx,
                                                    int64_t min_count,
                                                    int64_t max_count) {
    if (min_count < 0 || max_count < 0) {
        throw std::runtime_error("without_holes expects non-negative counts");
    }
    if (max_count < min_count) {
        throw std::runtime_error("without_holes expects min_count <= max_count");
    }

    HoleSelectionMaps out;
    const size_t n = owner_idx.size();
    if (n == 0) {
        return out;
    }

    std::vector<int64_t> hole_counts(n, 0);
    std::vector<uint8_t> selected_owner(n, 0);
    std::vector<uint8_t> selected_mask(n, 0);

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) {
            hole_counts[static_cast<size_t>(owner)] += 1;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) continue;

        const int64_t holes = hole_counts[i];
        if (holes < min_count || holes > max_count) {
            selected_owner[i] = 1;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (selected_owner[static_cast<size_t>(owner)] == 0) continue;
        selected_mask[i] = 1;
    }

    return build_selection_maps_from_mask(parent_idx, owner_idx, selected_mask);
}

HoleSelectionMaps build_holes_selection_maps(const std::vector<int32_t>& parent_idx,
                                             const std::vector<int32_t>& owner_idx) {
    const size_t n = owner_idx.size();
    if (n == 0) {
        return HoleSelectionMaps{};
    }

    std::vector<uint8_t> selected_mask(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) {
            selected_mask[i] = 1;
        }
    }

    return build_selection_maps_from_mask(parent_idx, owner_idx, selected_mask);
}

HoleSelectionMaps build_hulls_selection_maps(const std::vector<int32_t>& parent_idx,
                                             const std::vector<int32_t>& owner_idx) {
    const size_t n = owner_idx.size();
    if (n == 0) {
        return HoleSelectionMaps{};
    }

    std::vector<uint8_t> selected_mask(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner == static_cast<int32_t>(i)) {
            selected_mask[i] = 1;
        }
    }

    return build_selection_maps_from_mask(parent_idx, owner_idx, selected_mask);
}

geometry::LayerPolygons select_with_holes(const geometry::LayerPolygons& input,
                                          int64_t min_count,
                                          int64_t max_count) {
    if (!input.has_valid_topology()) {
        throw std::runtime_error("with_holes requires topology metadata");
    }

    const HoleSelectionMaps maps = build_hole_selection_maps(
        input.parent_idx,
        input.owner_idx,
        min_count,
        max_count
    );

    geometry::LayerPolygons out;
    out.layer_key = input.layer_key;
    if (maps.selected_count == 0) {
        return out;
    }

    out.paths.reserve(maps.selected_count);
    out.parent_idx.assign(maps.selected_count, -1);
    out.owner_idx.assign(maps.selected_count, -1);

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        out.paths.push_back(input.paths[old_idx]);
    }

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        const int32_t new_idx = maps.old_to_new[old_idx];
        out.parent_idx[static_cast<size_t>(new_idx)] = maps.remapped_parent[static_cast<size_t>(new_idx)];
        out.owner_idx[static_cast<size_t>(new_idx)] = maps.remapped_owner[static_cast<size_t>(new_idx)];
    }
    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        input,
        maps.old_to_new,
        "with_holes"
    );

    return out;
}

geometry::LayerPolygons select_without_holes(const geometry::LayerPolygons& input,
                                             int64_t min_count,
                                             int64_t max_count) {
    if (!input.has_valid_topology()) {
        throw std::runtime_error("without_holes requires topology metadata");
    }

    const HoleSelectionMaps maps = build_without_hole_selection_maps(
        input.parent_idx,
        input.owner_idx,
        min_count,
        max_count
    );

    geometry::LayerPolygons out;
    out.layer_key = input.layer_key;
    if (maps.selected_count == 0) {
        return out;
    }

    out.paths.reserve(maps.selected_count);
    out.parent_idx.assign(maps.selected_count, -1);
    out.owner_idx.assign(maps.selected_count, -1);

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        out.paths.push_back(input.paths[old_idx]);
    }

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        const int32_t new_idx = maps.old_to_new[old_idx];
        out.parent_idx[static_cast<size_t>(new_idx)] = maps.remapped_parent[static_cast<size_t>(new_idx)];
        out.owner_idx[static_cast<size_t>(new_idx)] = maps.remapped_owner[static_cast<size_t>(new_idx)];
    }
    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        input,
        maps.old_to_new,
        "without_holes"
    );

    return out;
}

geometry::LayerPolygons select_holes(const geometry::LayerPolygons& input) {
    if (!input.has_valid_topology()) {
        throw std::runtime_error("holes requires topology metadata");
    }

    const HoleSelectionMaps maps = build_holes_selection_maps(
        input.parent_idx,
        input.owner_idx
    );

    geometry::LayerPolygons out;
    out.layer_key = input.layer_key;
    if (maps.selected_count == 0) {
        return out;
    }

    out.paths.reserve(maps.selected_count);
    out.parent_idx.assign(maps.selected_count, -1);
    out.owner_idx.assign(maps.selected_count, -1);

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        out.paths.push_back(input.paths[old_idx]);
    }

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        const int32_t new_idx = maps.old_to_new[old_idx];
        out.parent_idx[static_cast<size_t>(new_idx)] = maps.remapped_parent[static_cast<size_t>(new_idx)];
        out.owner_idx[static_cast<size_t>(new_idx)] = maps.remapped_owner[static_cast<size_t>(new_idx)];
    }
    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        input,
        maps.old_to_new,
        "holes"
    );

    return out;
}

geometry::LayerPolygons select_hulls(const geometry::LayerPolygons& input) {
    if (!input.has_valid_topology()) {
        throw std::runtime_error("hulls requires topology metadata");
    }

    const HoleSelectionMaps maps = build_hulls_selection_maps(
        input.parent_idx,
        input.owner_idx
    );

    geometry::LayerPolygons out;
    out.layer_key = input.layer_key;
    if (maps.selected_count == 0) {
        return out;
    }

    out.paths.reserve(maps.selected_count);
    out.parent_idx.assign(maps.selected_count, -1);
    out.owner_idx.assign(maps.selected_count, -1);

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        out.paths.push_back(input.paths[old_idx]);
    }

    for (size_t old_idx = 0; old_idx < input.paths.size(); ++old_idx) {
        if (maps.selected_mask[old_idx] == 0) continue;
        const int32_t new_idx = maps.old_to_new[old_idx];
        out.parent_idx[static_cast<size_t>(new_idx)] = maps.remapped_parent[static_cast<size_t>(new_idx)];
        out.owner_idx[static_cast<size_t>(new_idx)] = maps.remapped_owner[static_cast<size_t>(new_idx)];
    }
    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        input,
        maps.old_to_new,
        "hulls"
    );

    return out;
}

} // namespace davinci::filtering
