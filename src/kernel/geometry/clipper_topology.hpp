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

#pragma once

#include "geometry/types.hpp"
#include <clipper2/clipper.h>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace davinci::geometry {
    namespace detail {
        inline size_t count_polypath_nodes(const Clipper2Lib::PolyPath64& node) {
            size_t count = 1;
            for (const auto& child : node) {
                count += count_polypath_nodes(*child);
            }
            return count;
        }

        inline void append_polypath(const Clipper2Lib::PolyPath64& node,
                                    int32_t parent_idx,
                                    int32_t inherited_owner_idx,
                                    LayerPolygons& out,
                                    bool& owners_valid) {
            const int32_t self_idx = static_cast<int32_t>(out.paths.size());
            out.paths.push_back(node.Polygon());
            out.parent_idx.push_back(parent_idx);

            const bool is_hole = node.IsHole();
            int32_t owner_idx = self_idx;
            if (is_hole) {
                owner_idx = inherited_owner_idx;
                if (owner_idx < 0) {
                    owners_valid = false;
                }
            }
            out.owner_idx.push_back(owner_idx);

            for (const auto& child : node) {
                append_polypath(*child, self_idx, owner_idx, out, owners_valid);
            }
        }
    } // namespace detail

    inline void flatten_polytree64(const Clipper2Lib::PolyTree64& polytree,
                                   LayerPolygons& out) {
        const uint32_t layer_key = out.layer_key;
        out.paths.clear();
        out.parent_idx.clear();
        out.owner_idx.clear();
        out.topology_valid = false;
        out.merge_normalized = false;
        out.layer_key = layer_key;

        size_t total = 0;
        for (const auto& child : polytree) {
            total += detail::count_polypath_nodes(*child);
        }
        out.paths.reserve(total);
        out.parent_idx.reserve(total);
        out.owner_idx.reserve(total);

        bool owners_valid = true;
        for (const auto& child : polytree) {
            detail::append_polypath(*child, -1, -1, out, owners_valid);
        }

        out.topology_valid = owners_valid &&
                             out.parent_idx.size() == out.paths.size() &&
                             out.owner_idx.size() == out.paths.size();
        if (!out.topology_valid) {
            throw std::runtime_error(
                "flatten_polytree64: failed to build valid topology for non-empty output"
            );
        }
        out.merge_normalized = true;
    }

    inline bool execute_clipper64_with_topology(Clipper2Lib::Clipper64& clipper,
                                                Clipper2Lib::ClipType clip_type,
                                                Clipper2Lib::FillRule fill_rule,
                                                LayerPolygons& out) {
        Clipper2Lib::PolyTree64 polytree;
        Clipper2Lib::Paths64 open_paths;
        const bool ok = clipper.Execute(clip_type, fill_rule, polytree, open_paths);
        if (!ok) {
            out.paths.clear();
            out.parent_idx.clear();
            out.owner_idx.clear();
            out.topology_valid = false;
            out.merge_normalized = false;
            return false;
        }
        flatten_polytree64(polytree, out);
        out.merge_normalized = true;
        return true;
    }
} // namespace davinci::geometry
