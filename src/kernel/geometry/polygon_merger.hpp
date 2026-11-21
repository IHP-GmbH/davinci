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

#include <vector>
#include <clipper2/clipper.h>
#include <cstdint>

namespace davinci::geometry {

    struct SpatialUnionResult {
        Clipper2Lib::Paths64 paths;
        // Aligned with `paths`. A value >= 0 marks a passthrough path that
        // came from one unmodified input polygon and can therefore preserve
        // its original source contour for edge export. The concrete source
        // path table is built by the caller.
        std::vector<int32_t> source_path_idx;
    };

    struct LayerUnionContributorResult {
        LayerPolygons layer;
        // Aligned with layer.paths. Values are source owner path indices from
        // the input layer that geometrically contributed to the output body.
        std::vector<std::vector<int32_t>> contributor_owner_idx;
    };

    class PolygonMerger {
    public:
        static Clipper2Lib::Paths64 hierarchical_union(Clipper2Lib::Paths64& paths, size_t chunk_size = 500);
        static Clipper2Lib::Paths64 hierarchical_union(Clipper2Lib::Paths64& paths,
                                                       const std::vector<uint8_t>& precise_union_flags,
                                                       size_t chunk_size = 500);
        static Clipper2Lib::Paths64 stitch_point_touching_paths(Clipper2Lib::Paths64 paths);
        static SpatialUnionResult spatial_union_with_provenance(Clipper2Lib::Paths64& paths);
        static SpatialUnionResult spatial_union_with_provenance(
            Clipper2Lib::Paths64& paths,
            const std::vector<uint8_t>& precise_union_flags
        );
        static Clipper2Lib::Paths64 spatial_union(Clipper2Lib::Paths64& paths);
        static Clipper2Lib::Paths64 spatial_union(Clipper2Lib::Paths64& paths,
                                                  const std::vector<uint8_t>& precise_union_flags);
        static LayerUnionContributorResult spatial_union_layer_with_contributors(
            const LayerPolygons& layer
        );
        static Clipper2Lib::Paths64 boolean_op(
            const Clipper2Lib::Paths64& subject, 
            const Clipper2Lib::Paths64& clip, 
            Clipper2Lib::ClipType type
        );
    };
}
