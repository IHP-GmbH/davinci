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
#include <clipper2/clipper.h>
#include <unordered_set>

#include "geometry/types.hpp"
#include "spatial/tile.hpp"
#include "common/types.hpp"
#include <map>

namespace davinci::geometry {

    class PolygonProcessor {
        private:
            const spatial::Tile* m_active_tile = nullptr;
            const std::unordered_map<std::string, common::CellSkeleton>* m_skeleton = nullptr;
            const uint8_t* m_file_data = nullptr;
            
            const std::unordered_set<uint32_t>* m_active_layers = nullptr;
            bool m_has_layer_filter = false;
            bool m_single_layer_filter = false;
            uint32_t m_single_layer_key = 0;

            void execute_commands(const std::vector<spatial::TileCommand>& commands);
            
            void process_polygon(const spatial::TileCommand& cmd);
            
            void process_reference(const char* cell_name_ptr, 
                                const common::Transform& transform);

            void flatten_cell(const common::CellSkeleton& cell,
                              const common::Transform& transform);

            void add_path_to_clipper(const Clipper2Lib::Path64& path,
                                     uint16_t layer,
                                     uint16_t dtype,
                                     bool precise_union_preferred = false);
            void add_path_to_clipper(Clipper2Lib::Path64&& path,
                                     uint16_t layer,
                                     uint16_t dtype,
                                     bool precise_union_preferred = false);

            // Variant that also attaches GDS PROPATTR/PROPVALUE properties
            // to the path. Properties survive the boolean union only when
            // the resulting polygon has single-source provenance.
            void add_path_to_clipper_with_properties(
                Clipper2Lib::Path64&& path,
                uint16_t layer,
                uint16_t dtype,
                bool precise_union_preferred,
                const std::vector<OutputProperty>& properties);
                    
            void stroke_path_to_clipper(const Clipper2Lib::Path64& centerline, 
                                        const PathInfo& info, 
                                        uint16_t layer, uint16_t dtype);
                                        
            void add_to_clipper(const Clipper2Lib::Path64& path, 
                                const PathInfo& info, 
                                uint16_t layer, uint16_t dtype);
        public:
            /**
             * @brief Processes a single tile: Flattens geometry, merges polygons, clips to bounds.
             * @param tile The tile containing commands to process.
             * @param skeleton Access to cell structure for resolving references.
             * @param file_data Raw pointer to the GDS file in memory.
             * @param active_layers Optional set of layer keys to filter processing. If empty, all layers are processed.
             * @return A struct containing the merged polygons (PolygonProcessResult).
             */
            static PolygonProcessResult process_tile(
                const spatial::Tile& tile,
                const std::unordered_map<std::string, common::CellSkeleton>& skeleton,
                const uint8_t* file_data,
                const std::unordered_set<uint32_t>& active_layers = {}
            );
    };
}
