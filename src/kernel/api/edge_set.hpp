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
#include "geometry/property_constraint.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/types.hpp"
#include <string>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <utility>
#include <limits>

namespace davinci::api {
class PolygonSet;
}

namespace davinci::api {

class EdgeSet {
    public:
        EdgeSet(uint32_t layer_key, bool with_polygon_ids = false, bool with_properties = false);
        ~EdgeSet();
        // An EdgeSet OWNS its caches' descriptors; a copy would close them
        // twice. Sets travel by unique_ptr and swap_storage.
        EdgeSet(const EdgeSet&) = delete;
        EdgeSet& operator=(const EdgeSet&) = delete;

        void append_edges(const davinci::geometry::LayerEdges& edges);
        void append_raw_edges(const int32_t* edge_coords,
                              size_t edge_count,
                              const int32_t* polygon_ids = nullptr,
                              const int32_t* property_set_indices = nullptr);
        void finalize_writes();
        // Drops the polygon-id cache (4 B per edge) of a set whose readers
        // never ask for the ids: closes its stream, frees its memory, and
        // marks the set as one without ids, as a set built without them.
        // Does nothing for a set without ids.
        void drop_polygon_ids();

        std::string path() const { return m_cache_path; }
        std::string poly_ids_path() const { return m_poly_ids_cache_path; }
        std::string property_ids_path() const { return m_property_ids_cache_path; }
        bool has_poly_ids() const { return m_has_poly_ids; }
        bool has_properties() const { return m_has_properties; }
        const std::vector<davinci::geometry::OutputPropertySet>& property_sets() const { return m_property_sets; }
        void set_property_sets(std::vector<davinci::geometry::OutputPropertySet> property_sets);
        size_t size() const { return m_total_edges; }
        uint32_t layer_key() const { return m_layer_key; }
        davinci::common::BBox bbox();
        double total_length_dbu();
        void forget();
        bool is_forgotten() const noexcept { return m_is_forgotten; }

        std::unique_ptr<EdgeSet> with_angle_range(double min_val, double max_val, bool absolute = false);
        std::unique_ptr<EdgeSet> with_angle_value(double value, bool absolute = false);
        std::unique_ptr<EdgeSet> with_angle_preset(int32_t preset);
        std::unique_ptr<EdgeSet> without_angle_range(double min_val, double max_val, bool absolute = false);
        std::unique_ptr<EdgeSet> without_angle_value(double value, bool absolute = false);
        std::unique_ptr<EdgeSet> without_angle_preset(int32_t preset);
        std::unique_ptr<EdgeSet> dup();
        std::unique_ptr<EdgeSet> select_by_mask(const std::vector<uint8_t>& keep);
        std::unique_ptr<EdgeSet> remove_props();
        std::unique_ptr<EdgeSet> select_props(const std::vector<std::string>& keys);
        std::unique_ptr<EdgeSet> map_props(const std::vector<std::pair<std::string, std::string>>& key_map);
        EdgeSet& scale(double factor);
        std::unique_ptr<EdgeSet> scaled(double factor);
        EdgeSet& move(double dx_dbu, double dy_dbu);
        std::unique_ptr<EdgeSet> moved(double dx_dbu, double dy_dbu);
        EdgeSet& rotate(double angle_deg);
        std::unique_ptr<EdgeSet> rotated(double angle_deg);
        std::unique_ptr<EdgeSet> inside_part(PolygonSet& polygon_set);
        std::unique_ptr<EdgeSet> inside_or_boundary_part(PolygonSet& polygon_set);
        std::unique_ptr<EdgeSet> outside_part(PolygonSet& polygon_set);
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> inside_outside_part(PolygonSet& polygon_set);
        std::unique_ptr<PolygonSet> extended(double begin_dbu,
                                             double end_dbu,
                                             double outside_dbu,
                                             double inside_dbu,
                                             bool joined = false);
        std::unique_ptr<PolygonSet> extended_in(double dist_dbu);
        std::unique_ptr<PolygonSet> extended_out(double dist_dbu);
        std::unique_ptr<PolygonSet> extents(double enlargement_dbu = 0.0);
        std::unique_ptr<PolygonSet> extents(double enlargement_x_dbu, double enlargement_y_dbu);
        std::unique_ptr<PolygonSet> extent_refs_as_boxes(double fx1,
                                                         double fy1,
                                                         double fx2,
                                                         double fy2);
        std::unique_ptr<EdgeSet> extent_refs_as_edges(double fx1,
                                                      double fy1,
                                                      double fx2,
                                                      double fy2);
        std::unique_ptr<EdgeSet> start_segments(double length_dbu, double fraction = 0.0);
        std::unique_ptr<EdgeSet> centers(double length_dbu, double fraction = 0.0);
        std::unique_ptr<EdgeSet> end_segments(double length_dbu, double fraction = 0.0);
        std::unique_ptr<EdgeSet> join(EdgeSet& other);
        std::unique_ptr<EdgeSet> boolean_or(EdgeSet& other);
        std::unique_ptr<EdgeSet> boolean_and(EdgeSet& other);
        std::unique_ptr<EdgeSet> boolean_and_with_properties(
            EdgeSet& other,
            davinci::geometry::PropertyConstraint property_constraint
        );
        std::unique_ptr<EdgeSet> boolean_xor(EdgeSet& other);
        std::unique_ptr<EdgeSet> boolean_not(EdgeSet& other);
        std::unique_ptr<EdgeSet> boolean_not(PolygonSet& other);
        std::unique_ptr<EdgeSet> boolean_not_with_properties(
            EdgeSet& other,
            davinci::geometry::PropertyConstraint property_constraint
        );
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> andnot(EdgeSet& other);
        std::unique_ptr<EdgeSet> intersections(EdgeSet& other);

        std::unique_ptr<EdgeSet> in_(EdgeSet& other);
        std::unique_ptr<EdgeSet> not_in(EdgeSet& other);
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> in_and_out(EdgeSet& other);

        std::unique_ptr<EdgeSet> inside(EdgeSet& other);
        std::unique_ptr<EdgeSet> inside(PolygonSet& other);
        std::unique_ptr<EdgeSet> not_inside(EdgeSet& other);
        std::unique_ptr<EdgeSet> not_inside(PolygonSet& other);
        EdgeSet& select_inside(EdgeSet& other);
        EdgeSet& select_inside(PolygonSet& other);
        EdgeSet& select_not_inside(EdgeSet& other);
        EdgeSet& select_not_inside(PolygonSet& other);
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> split_inside(EdgeSet& other);
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> split_inside(PolygonSet& other);

        std::unique_ptr<EdgeSet> outside(EdgeSet& other);
        std::unique_ptr<EdgeSet> outside(PolygonSet& other);
        std::unique_ptr<EdgeSet> not_outside(EdgeSet& other);
        std::unique_ptr<EdgeSet> not_outside(PolygonSet& other);
        EdgeSet& select_outside(EdgeSet& other);
        EdgeSet& select_outside(PolygonSet& other);
        EdgeSet& select_not_outside(EdgeSet& other);
        EdgeSet& select_not_outside(PolygonSet& other);
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> split_outside(EdgeSet& other);
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> split_outside(PolygonSet& other);

        std::unique_ptr<EdgeSet> interacting(EdgeSet& other,
                                             int64_t min_count = 1,
                                             int64_t max_count = std::numeric_limits<int64_t>::max());
        std::unique_ptr<EdgeSet> interacting(PolygonSet& other,
                                             int64_t min_count = 1,
                                             int64_t max_count = std::numeric_limits<int64_t>::max());
        std::unique_ptr<EdgeSet> not_interacting(EdgeSet& other,
                                                 int64_t min_count = 1,
                                                 int64_t max_count = std::numeric_limits<int64_t>::max());
        std::unique_ptr<EdgeSet> not_interacting(PolygonSet& other,
                                                 int64_t min_count = 1,
                                                 int64_t max_count = std::numeric_limits<int64_t>::max());
        EdgeSet& select_interacting(EdgeSet& other,
                                    int64_t min_count = 1,
                                    int64_t max_count = std::numeric_limits<int64_t>::max());
        EdgeSet& select_interacting(PolygonSet& other,
                                    int64_t min_count = 1,
                                    int64_t max_count = std::numeric_limits<int64_t>::max());
        EdgeSet& select_not_interacting(EdgeSet& other,
                                        int64_t min_count = 1,
                                        int64_t max_count = std::numeric_limits<int64_t>::max());
        EdgeSet& select_not_interacting(PolygonSet& other,
                                        int64_t min_count = 1,
                                        int64_t max_count = std::numeric_limits<int64_t>::max());
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> split_interacting(
            EdgeSet& other,
            int64_t min_count = 1,
            int64_t max_count = std::numeric_limits<int64_t>::max());
        std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> split_interacting(
            PolygonSet& other,
            int64_t min_count = 1,
            int64_t max_count = std::numeric_limits<int64_t>::max());
        std::unique_ptr<EdgeSet> pull_interacting(EdgeSet& other,
                                                  int64_t min_count = 1,
                                                  int64_t max_count = std::numeric_limits<int64_t>::max());
        std::unique_ptr<PolygonSet> pull_interacting(PolygonSet& other,
                                                     int64_t min_count = 1,
                                                     int64_t max_count = std::numeric_limits<int64_t>::max());

    private:
        uint32_t m_layer_key;
        size_t m_total_edges = 0;
        std::string m_cache_path;
        std::string m_poly_ids_cache_path;
        std::string m_property_ids_cache_path;
        bool m_has_poly_ids = false;
        bool m_has_properties = false;
        std::vector<davinci::geometry::OutputPropertySet> m_property_sets;
        davinci::common::BBox m_bbox;
        bool m_bbox_valid = true;
        bool m_is_forgotten = false;
        FILE* m_edge_file = nullptr;
        FILE* m_poly_ids_file = nullptr;
        FILE* m_property_ids_file = nullptr;
        // The anonymous in-memory files the three caches live in
        // (io/memory_cache.hpp); each path above is this descriptor's
        // /proc/self/fd name. -1 for a cache the set does not have.
        int m_edge_fd = -1;
        int m_poly_ids_fd = -1;
        int m_property_ids_fd = -1;
        std::vector<char> m_edge_file_buffer;
        std::vector<char> m_poly_ids_file_buffer;
        std::vector<char> m_property_ids_file_buffer;

        void ensure_files_open();
        void close_files();
        void swap_storage(EdgeSet& other) noexcept;
        davinci::common::BBox compute_bbox_from_cache() const;
        std::unique_ptr<EdgeSet> clone_storage(bool include_properties, const char* operation_name);
        std::unique_ptr<EdgeSet> map_props_with_mappings(
            const std::vector<davinci::geometry::properties::PropertyKeyMapping>& mappings);
    };

}
