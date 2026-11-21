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

#include "common/types.hpp"
#include "spatial/oasis_tile.hpp"

#include <vector>

namespace davinci::spatial {

class OasisTilingManager {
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

    std::vector<OasisTile> m_tiles;

public:
    OasisTilingManager(double scale, int64_t tile_w, int64_t tile_h);

    void setup_grid(const common::BBox& global_bbox);

    void get_intersecting_tiles_indices(int64_t x_min,
                                        int64_t y_min,
                                        int64_t x_max,
                                        int64_t y_max,
                                        std::vector<int>& out_indices) const;

    std::vector<OasisTile>& tiles() { return m_tiles; }
    const std::vector<OasisTile>& tiles() const { return m_tiles; }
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

} // namespace davinci::spatial
