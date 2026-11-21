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
#include "spatial/tile.hpp"
#include "common/types.hpp"

namespace davinci::spatial {
    class TilingManager {
        private:
            double m_dbu_scale;
            int64_t m_tile_width;
            int64_t m_tile_height;
            
            int64_t m_grid_min_x = 0;
            int64_t m_grid_min_y = 0;
            int64_t m_grid_max_x = 0;
            int64_t m_grid_max_y = 0;
            int m_cols = 0;
            int m_rows = 0;

            int64_t m_min_x = 0;
            int64_t m_min_y = 0;
            int64_t m_max_x = 0;
            int64_t m_max_y = 0;

            std::vector<Tile> m_tiles;
        public:
            TilingManager(double scale, int64_t tile_w, int64_t tile_h);

            // Sets up the grid based on the top cell's bounding box
            void setup_grid(const common::BBox& global_bbox);

            // Calculates which tiles intersect a given bounding box (in DBU coordinates)
            void get_intersecting_tiles_indices(int64_t x_min, int64_t y_min, 
                                        int64_t x_max, int64_t y_max, 
                                        std::vector<int>& out_indices) const;

            // Accessors
            std::vector<Tile>& tiles() { return m_tiles; }
            const std::vector<Tile>& tiles() const { return m_tiles; }
            double dbu_scale() const { return m_dbu_scale; }
            
            int cols() const { return m_cols; }
            int rows() const { return m_rows; }
            int64_t tile_width() const { return m_tile_width; }
            int64_t tile_height() const { return m_tile_height; }

            int64_t grid_min_x() const { return m_grid_min_x; }
            int64_t grid_min_y() const { return m_grid_min_y; }
            int64_t grid_max_x() const { return m_grid_max_x; }
            int64_t grid_max_y() const { return m_grid_max_y; }
    };
}
