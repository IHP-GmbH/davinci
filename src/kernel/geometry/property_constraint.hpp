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

#include <cstdint>

namespace davinci::geometry {

enum class PropertyConstraint : int32_t {
    IgnoreProperties = 0,
    NoPropertyConstraint = 1,
    SamePropertiesConstraint = 2,
    SamePropertiesConstraintDrop = 3,
    DifferentPropertiesConstraint = 4,
    DifferentPropertiesConstraintDrop = 5,
};

inline bool pc_skip(PropertyConstraint pc) noexcept {
    return pc == PropertyConstraint::IgnoreProperties;
}

inline bool pc_always_different(PropertyConstraint pc) noexcept {
    return pc == PropertyConstraint::DifferentPropertiesConstraint ||
           pc == PropertyConstraint::DifferentPropertiesConstraintDrop;
}

inline bool pc_match(PropertyConstraint pc, int32_t lhs_property_id, int32_t rhs_property_id) noexcept {
    switch (pc) {
        case PropertyConstraint::IgnoreProperties:
        case PropertyConstraint::NoPropertyConstraint:
            return true;
        case PropertyConstraint::SamePropertiesConstraint:
        case PropertyConstraint::SamePropertiesConstraintDrop:
            return lhs_property_id == rhs_property_id;
        case PropertyConstraint::DifferentPropertiesConstraint:
        case PropertyConstraint::DifferentPropertiesConstraintDrop:
            return lhs_property_id != rhs_property_id;
    }
    return true;
}

inline bool pc_remove(PropertyConstraint pc) noexcept {
    return pc == PropertyConstraint::IgnoreProperties ||
           pc == PropertyConstraint::SamePropertiesConstraintDrop ||
           pc == PropertyConstraint::DifferentPropertiesConstraintDrop;
}

inline bool pc_keep(PropertyConstraint pc) noexcept {
    return !pc_remove(pc);
}

inline int32_t pc_norm(PropertyConstraint pc, int32_t property_id) noexcept {
    return pc_remove(pc) ? 0 : property_id;
}

} // namespace davinci::geometry
