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

#include <cstdint>
#include <mutex>
#include <vector>

namespace davinci::spatial {

struct OasisTileCommand {
    enum class Type : uint8_t { GEOMETRY, REFERENCE };

    // Tile grids can retain millions of commands. Keep the five floating
    // transform components contiguous, pack reflection beside the command
    // tag, and share one index between the mutually-exclusive command kinds.
    // The geometry layer is already present in GeometryRecord and must not be
    // duplicated here.
    double offset_x = 0.0;
    double offset_y = 0.0;
    double magnification = 1.0;
    double m_cos = 1.0;
    double m_sin = 0.0;
    uint32_t record_index = 0;
    Type type = Type::GEOMETRY;
    bool x_reflection = false;

    [[nodiscard]] common::Transform transform() const noexcept {
        common::Transform result;
        result.offset_x = offset_x;
        result.offset_y = offset_y;
        result.magnification = magnification;
        result.m_cos = m_cos;
        result.m_sin = m_sin;
        result.x_reflection = x_reflection;
        return result;
    }

    void set_transform(const common::Transform& value) noexcept {
        offset_x = value.offset_x;
        offset_y = value.offset_y;
        magnification = value.magnification;
        m_cos = value.m_cos;
        m_sin = value.m_sin;
        x_reflection = value.x_reflection;
    }
};

static_assert(sizeof(OasisTileCommand) == 48U);

class OasisTile {
private:
    std::vector<OasisTileCommand> m_commands;
    std::mutex m_mutex;

public:
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;

    OasisTile() = default;

    OasisTile(const OasisTile&) = delete;
    OasisTile& operator=(const OasisTile&) = delete;

    OasisTile(OasisTile&& other) noexcept;

    void init(int64_t x, int64_t y, int64_t w, int64_t h);

    void add_geometry(uint32_t geometry_index, const common::Transform& transform);
    void add_reference(uint32_t cell_index, const common::Transform& transform);

    std::vector<OasisTileCommand>& get_commands();
    void clear();
};

} // namespace davinci::spatial
