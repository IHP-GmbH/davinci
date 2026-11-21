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
#include <string>
#include <vector>
#include <limits>
#include <cmath>

namespace davinci::common {

    struct Point {
        int64_t x;
        int64_t y;
    };
    
    struct BBox{
        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        void update(int64_t x, int64_t y);
        void merge(const BBox& other);

        [[nodiscard]] bool is_empty() const;
    };

    struct Transform {
        double offset_x = 0.0;
        double offset_y = 0.0;
        double magnification = 1.0;
        double m_cos = 1.0;
        double m_sin = 0.0;
        bool x_reflection = false;

        static Transform identity() { return {}; }
    };

    struct RefOrientation {
        double magnification = 1.0;
        double m_cos = 1.0;
        double m_sin = 0.0;
        bool x_reflection = false;
    };

    struct ArefStep {
        double step_x_x = 0.0;
        double step_x_y = 0.0;
        double step_y_x = 0.0;
        double step_y_y = 0.0;
    };

    struct GdsProperty {
        uint16_t attr = 0;
        std::string value;
    };

    struct CellLabel {
        std::string text;
        uint16_t layer = 0;
        uint16_t texttype = 0;
        Point origin {0, 0};
        RefOrientation orientation {};
        bool absolute_magnification = false;
        bool absolute_angle = false;
        uint16_t presentation = 0;
        uint16_t path_type = 0;
        int32_t width = 0;
        std::vector<GdsProperty> properties;
    };

    struct CellReference {
        static constexpr uint32_t INVALID_INDEX = std::numeric_limits<uint32_t>::max();

        const char* cell_name_ptr = nullptr;
        int32_t offset_x = 0;
        int32_t offset_y = 0;

        // Array properties
        uint16_t num_cols = 1;
        uint16_t num_rows = 1;
        uint32_t orientation_idx = INVALID_INDEX;
        uint32_t aref_step_idx = INVALID_INDEX;
    };

    struct CellSkeleton {
        std::string name;
        
        // Memory-mapped file pointers
        uint64_t file_offset = 0; // Byte offset to BGNSTR
        uint64_t size_bytes = 0;
        
        BBox local_bbox; // BBox of geometry strictly inside this cell
        BBox local_label_bbox; // BBox of text label origins strictly inside this cell
        BBox total_label_bbox; // BBox including this cell's labels and child labels
        BBox total_bbox; // BBox including this cell's geometry and child geometry
        std::vector<uint32_t> local_layer_keys;    // Unique layer/datatype keys in this cell only
        std::vector<uint32_t> subtree_layer_keys;  // Unique layer/datatype keys in this cell subtree
        std::vector<uint32_t> local_label_keys;    // Unique label layer/texttype keys in this cell only
        std::vector<uint32_t> subtree_label_keys;  // Unique label layer/texttype keys in this cell subtree
        std::vector<CellLabel> local_labels;
        std::vector<RefOrientation> ref_orientations;
        std::vector<ArefStep> aref_steps;
        std::vector<CellReference> references; // Direct children
        bool bbox_calculated = false; // Memoization flag

        const RefOrientation& ref_orientation(const CellReference& ref) const {
            static const RefOrientation k_identity {};
            if (ref.orientation_idx == CellReference::INVALID_INDEX || ref.orientation_idx >= ref_orientations.size()) {
                return k_identity;
            }
            return ref_orientations[ref.orientation_idx];
        }

        const ArefStep* ref_aref_step(const CellReference& ref) const {
            if (ref.aref_step_idx == CellReference::INVALID_INDEX || ref.aref_step_idx >= aref_steps.size()) {
                return nullptr;
            }
            return &aref_steps[ref.aref_step_idx];
        }
    };

}
