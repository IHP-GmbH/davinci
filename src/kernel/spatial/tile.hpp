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
#include <string>
#include <mutex>
#include <cstdint>
#include "common/types.hpp"
#include "geometry/types.hpp"

namespace davinci::spatial {

    struct TileCommand {
        enum class Type : uint8_t { POLYGON, REFERENCE } type;

        common::Transform transform;

        union {
            struct {
                const uint8_t* gds_record_ptr;
                uint32_t vertex_count;
                uint16_t layer;
                uint16_t datatype;
                geometry::PathInfo path_info;
            } poly;

            struct {
                const char* cell_name_ptr;
            } ref;
        } data;

        // Optional GDS PROPATTR/PROPVALUE properties attached to this polygon.
        std::vector<geometry::OutputProperty> properties;

        TileCommand() {}
    };

    class Tile {
        private:
            std::vector<TileCommand> m_commands;
            std::mutex m_mutex;
        public:
            int32_t min_x = 0;
            int32_t min_y = 0;
            int32_t max_x = 0;
            int32_t max_y = 0;
        
            Tile() = default;

            Tile(const Tile&) = delete;
            Tile& operator=(const Tile&) = delete;

            Tile(Tile&& other) noexcept;

            // Initialize spatial bounds
            void init(int64_t x, int64_t y, int64_t w, int64_t h);
            
            void add_polygon(uint16_t layer, uint16_t dtype, const uint8_t* ptr,
                        uint32_t v_count, const common::Transform& trans,
                        const geometry::PathInfo& p_info = {},
                        const std::vector<geometry::OutputProperty>* properties = nullptr);
            
            void add_reference(const char* name_ptr, const common::Transform& trans);

            std::vector<TileCommand>& get_commands();
            
            void clear();

    };

}
