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

#include "filtering/perimeter_filter.hpp"

#include <cmath>
#include "geometry/property_sidecar.hpp"
#include "geometry/reference_perimeter.hpp"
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
        throw std::runtime_error("Invalid perimeter selection mask size");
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

std::vector<long double> compute_owner_perimeters(const Clipper2Lib::Paths64& paths,
                                                  const std::vector<int32_t>& owner_idx) {
    const size_t n = owner_idx.size();
    if (paths.size() != n) {
        throw std::runtime_error("compute_owner_perimeters requires aligned paths and owner_idx");
    }

    std::vector<long double> owner_perimeters(n, 0.0L);
    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        owner_perimeters[static_cast<size_t>(owner)] += davinci::geometry::reference_perimeter_dbu(paths[i]);
    }
    return owner_perimeters;
}

HoleSelectionMaps build_perimeter_selection_maps_from_owner_perimeters(
    const std::vector<int32_t>& parent_idx,
    const std::vector<int32_t>& owner_idx,
    const std::vector<long double>& owner_perimeters,
    double min_val,
    double max_val) {
    if (max_val < min_val) {
        throw std::runtime_error("perimeter expects min_val <= max_val");
    }
min_val = std::floor(min_val + 0.5);
if (std::isfinite(max_val)) {
    max_val = std::floor(max_val + 0.5);
}

    const size_t n = owner_idx.size();
    if (n == 0) {
        return HoleSelectionMaps{};
    }
    if (parent_idx.size() != n || owner_perimeters.size() != n) {
        throw std::runtime_error("Invalid topology/perimeter sidecar sizes for perimeter");
    }

    std::vector<uint8_t> selected_owner(n, 0);
    std::vector<uint8_t> selected_mask(n, 0);

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) continue;

        // THE REFERENCE'S Polygon#perimeter IS AN INTEGER: the exact total rounded
        // half up to a database unit, and the window is tested on that integer.
        const double perimeter = std::floor(static_cast<double>(owner_perimeters[i]) + 0.5);
        if (perimeter >= min_val && perimeter < max_val) {
            selected_owner[i] = 1;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (selected_owner[static_cast<size_t>(owner)] != 0) {
            selected_mask[i] = 1;
        }
    }

    return build_selection_maps_from_mask(parent_idx, owner_idx, selected_mask);
}

HoleSelectionMaps build_without_perimeter_selection_maps_from_owner_perimeters(
    const std::vector<int32_t>& parent_idx,
    const std::vector<int32_t>& owner_idx,
    const std::vector<long double>& owner_perimeters,
    double min_val,
    double max_val) {
    if (max_val < min_val) {
        throw std::runtime_error("without_perimeter expects min_val <= max_val");
    }
min_val = std::floor(min_val + 0.5);
if (std::isfinite(max_val)) {
    max_val = std::floor(max_val + 0.5);
}

    const size_t n = owner_idx.size();
    if (n == 0) {
        return HoleSelectionMaps{};
    }
    if (parent_idx.size() != n || owner_perimeters.size() != n) {
        throw std::runtime_error("Invalid topology/perimeter sidecar sizes for without_perimeter");
    }

    std::vector<uint8_t> selected_owner(n, 0);
    std::vector<uint8_t> selected_mask(n, 0);

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (owner != static_cast<int32_t>(i)) continue;

        // THE REFERENCE'S Polygon#perimeter IS AN INTEGER: the exact total rounded
        // half up to a database unit, and the window is tested on that integer.
        const double perimeter = std::floor(static_cast<double>(owner_perimeters[i]) + 0.5);
        if (perimeter < min_val || perimeter >= max_val) {
            selected_owner[i] = 1;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const int32_t owner = normalize_owner_index(owner_idx[i], n, i);
        if (selected_owner[static_cast<size_t>(owner)] != 0) {
            selected_mask[i] = 1;
        }
    }

    return build_selection_maps_from_mask(parent_idx, owner_idx, selected_mask);
}

HoleSelectionMaps build_perimeter_selection_maps(const Clipper2Lib::Paths64& paths,
                                                 const std::vector<int32_t>& parent_idx,
                                                 const std::vector<int32_t>& owner_idx,
                                                 double min_val,
                                                 double max_val) {
    const std::vector<long double> owner_perimeters = compute_owner_perimeters(paths, owner_idx);
    return build_perimeter_selection_maps_from_owner_perimeters(
        parent_idx,
        owner_idx,
        owner_perimeters,
        min_val,
        max_val
    );
}

HoleSelectionMaps build_without_perimeter_selection_maps(const Clipper2Lib::Paths64& paths,
                                                         const std::vector<int32_t>& parent_idx,
                                                         const std::vector<int32_t>& owner_idx,
                                                         double min_val,
                                                         double max_val) {
    const std::vector<long double> owner_perimeters = compute_owner_perimeters(paths, owner_idx);
    return build_without_perimeter_selection_maps_from_owner_perimeters(
        parent_idx,
        owner_idx,
        owner_perimeters,
        min_val,
        max_val
    );
}

geometry::LayerPolygons select_perimeter(const geometry::LayerPolygons& input,
                                         double min_val,
                                         double max_val) {
    if (max_val < min_val) {
        throw std::runtime_error("perimeter expects min_val <= max_val");
    }
min_val = std::floor(min_val + 0.5);
if (std::isfinite(max_val)) {
    max_val = std::floor(max_val + 0.5);
}

    geometry::LayerPolygons out;
    out.layer_key = input.layer_key;
    if (input.paths.empty()) {
        return out;
    }
    if (!input.has_valid_topology()) {
        throw std::runtime_error("select_perimeter requires topology metadata for non-empty input");
    }

    const HoleSelectionMaps maps = build_perimeter_selection_maps(
        input.paths,
        input.parent_idx,
        input.owner_idx,
        min_val,
        max_val
    );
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
        out.parent_idx[static_cast<size_t>(new_idx)] =
            maps.remapped_parent[static_cast<size_t>(new_idx)];
        out.owner_idx[static_cast<size_t>(new_idx)] =
            maps.remapped_owner[static_cast<size_t>(new_idx)];
    }
    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        input,
        maps.old_to_new,
        "select_perimeter"
    );
    return out;
}

geometry::LayerPolygons select_without_perimeter(const geometry::LayerPolygons& input,
                                                 double min_val,
                                                 double max_val) {
    if (max_val < min_val) {
        throw std::runtime_error("without_perimeter expects min_val <= max_val");
    }
min_val = std::floor(min_val + 0.5);
if (std::isfinite(max_val)) {
    max_val = std::floor(max_val + 0.5);
}

    geometry::LayerPolygons out;
    out.layer_key = input.layer_key;
    if (input.paths.empty()) {
        return out;
    }
    if (!input.has_valid_topology()) {
        throw std::runtime_error("select_without_perimeter requires topology metadata for non-empty input");
    }

    const HoleSelectionMaps maps = build_without_perimeter_selection_maps(
        input.paths,
        input.parent_idx,
        input.owner_idx,
        min_val,
        max_val
    );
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
        out.parent_idx[static_cast<size_t>(new_idx)] =
            maps.remapped_parent[static_cast<size_t>(new_idx)];
        out.owner_idx[static_cast<size_t>(new_idx)] =
            maps.remapped_owner[static_cast<size_t>(new_idx)];
    }
    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        input,
        maps.old_to_new,
        "select_without_perimeter"
    );
    return out;
}

} // namespace davinci::filtering
