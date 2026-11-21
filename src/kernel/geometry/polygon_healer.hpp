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
#include <vector>
#include <unordered_map>
#include <string>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <memory>
#include <clipper2/clipper.h>

#include "geometry/polygon_processor.hpp"
#include "geometry/types.hpp"

namespace davinci::geometry {

    struct SeamGridInfo {
        bool enabled = false;
        int64_t grid_min_x = 0;
        int64_t grid_min_y = 0;
        int64_t tile_width = 0;
        int64_t tile_height = 0;
        int cols = 0;
        int rows = 0;
    };

    struct FragmentIndex {
        uint64_t file_offset;
        uint32_t point_count;
        int64_t min_x;
        int64_t min_y;
        int64_t max_x;
        int64_t max_y;
        uint64_t source_path_hash = 0;
        bool has_source_path = false;
    };

    class PolygonHealer {
    private:
        // Files handles
        std::vector<FILE*> m_thread_files;
        std::vector<std::string> m_file_paths;
        
        // Mutexes to protect file pointers during parallel reads
        // Using unique_ptr because std::mutex is not copyable/movable
        std::vector<std::unique_ptr<std::mutex>> m_file_mutexes;

        // Lightweight index: ThreadID -> LayerKey -> List of Fragments
        std::vector<std::unordered_map<uint32_t, std::vector<FragmentIndex>>> m_thread_indices;
        std::vector<std::unordered_map<uint32_t, std::unordered_map<uint64_t, Clipper2Lib::Path64>>> m_thread_source_paths_by_layer;
        // Optional GDS PROPATTR/PROPVALUE properties keyed by source_path_hash;
        // populated when the input LayerPolygons carry path_property_set_idx +
        // property_sets, and re-attached to each healed polygon that traces
        // back to a single source path.
        std::vector<std::unordered_map<uint32_t, std::unordered_map<uint64_t, OutputPropertySet>>> m_thread_source_properties_by_layer;
        SeamGridInfo m_seam_grid;

    public:
        explicit PolygonHealer(int num_threads);
        ~PolygonHealer();

        // Non-copyable
        PolygonHealer(const PolygonHealer&) = delete;
        PolygonHealer& operator=(const PolygonHealer&) = delete;

        void set_seam_grid(const SeamGridInfo& info) { m_seam_grid = info; }
        void add_tile_result(PolygonProcessResult& result, int thread_id);
        std::vector<LayerPolygons> heal();
    };

    // Drops source-provenance copies that duplicate their (single) emitted
    // path byte-for-byte and compacts the remainder. Tile-interior polygons
    // — the vast majority on contact/via layers — survive clipping and
    // healing unchanged, so keeping the source contour doubles the layer's
    // memory for nothing. Only exact equality qualifies: a rotated or
    // seam-split contour keeps its source so raw-edge emission order is
    // untouched.
    void drop_redundant_source_provenance(LayerPolygons& layer);
}
