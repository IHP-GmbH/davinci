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
#include "api/layout_cache.hpp"
#include "filtering/polygon_relation.hpp"
#include "geometry/density_analyzer.hpp"
#include "geometry/property_constraint.hpp"
#include "geometry/types.hpp"
#include "geometry/packed_rings.hpp"
#include "common/types.hpp"
#include <string>
#include <vector>
#include <fstream>
#include <istream>
#include <memory>
#include <utility>
#include <cstdint>
#include <clipper2/clipper.h>

namespace davinci::api {
    class EdgeSet;
    class PolygonSet;

// How many global unions ensure_merge_normalized() has run in this process,
// and how many input paths they took: what a test counts to prove a command
// reads an already merged region in place instead of merging it again.
uint64_t merge_normalize_unions();
uint64_t merge_normalize_union_paths();

struct PolygonRelationCacheEntry {
    const PolygonSet* primary = nullptr;
    uint64_t primary_identity = 0;
    uint64_t primary_version = 0;
    const PolygonSet* secondary = nullptr;
    uint64_t secondary_identity = 0;
    uint64_t secondary_version = 0;
    std::shared_ptr<davinci::filtering::PreparedPolygonRelation> prepared;
};

class PolygonSet {
public:
    PolygonSet(uint32_t layer_key);
    PolygonSet(davinci::geometry::LayerPolygons&& raw_data);
    ~PolygonSet();

    // Streaming API
    void begin_streaming();
    void begin_streaming(bool merge_normalized);
    void append_paths(const Clipper2Lib::Paths64& paths,
                      const std::vector<int32_t>* parent_idx = nullptr,
                      const std::vector<int32_t>* owner_idx = nullptr,
                      const Clipper2Lib::Paths64* source_paths = nullptr,
                      const std::vector<int32_t>* source_path_idx = nullptr);
    bool append_stable_batch_from_stream(std::istream& in, size_t batch_count, size_t source_count);
    bool append_stable_batch_from_buffer(const uint8_t*& ptr, const uint8_t* end, size_t batch_count, size_t source_count);
    void end_streaming();

    // Repacks every path into a fresh exact-size allocation, copying all
    // paths before releasing the originals. Used right after layer extraction, where the
    // retained path blocks are interleaved with freed tile transients and
    // the fresh copies fall into those holes so malloc_trim can return the
    // tail to the OS. Values are unchanged; loaded-in-memory sets only.
    void compact_storage();

    // Data Access
    const davinci::geometry::LayerPolygons& get_data(); 
    // Index-addressable geometry that never materializes an offloaded layer.
    //
    // get_data() stays the materializing chokepoint every legacy consumer uses.
    // This is the alternative for readers that only need bounds, winding and
    // the occasional ring: an offloaded layer is served from its encoded cache
    // in packed form and REMAINS OFFLOADED, which is what keeps a 14.7M-ring
    // contact layer from inflating 5.6x on the way into connectivity. A layer
    // already resident is viewed through its own Paths64, because packing it
    // would only add a second copy. Falls back to the materializing path if the
    // cache cannot be read.
    davinci::geometry::LayerGeometryView geometry_view();
    size_t size(); 
    
    // Unique lifetime identity for run-local caches; never reused for another handle. O(1).
    uint64_t identity_id() const noexcept;
    uint32_t layer() const;
    uint32_t datatype() const;
    bool is_derived_layer() const;
    void set_derived_layer(bool derived);
    davinci::common::BBox bbox();
    double total_area_dbu2();
    double total_perimeter_dbu();
    std::vector<std::string> owner_property_signatures();

    std::unique_ptr<PolygonSet> with_area(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_area(double min_val, double max_val);
    std::unique_ptr<PolygonSet> area(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_perimeter(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_perimeter(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_holes(int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> without_holes(int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> holes();
    std::unique_ptr<PolygonSet> hulls();
    std::unique_ptr<PolygonSet> rectilinear();
    std::unique_ptr<PolygonSet> non_rectilinear();
    std::unique_ptr<PolygonSet> rectangles();
    std::unique_ptr<PolygonSet> non_rectangles();
    std::unique_ptr<PolygonSet> squares();
    std::unique_ptr<PolygonSet> non_squares();
    std::unique_ptr<PolygonSet> with_area_ratio(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_area_ratio(double min_val, double max_val);
    std::unique_ptr<PolygonSet> area_ratio(double min_val, double max_val); 
    std::unique_ptr<PolygonSet> with_relative_height(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_relative_height(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_bbox_width(double min_val, double max_val);
    std::unique_ptr<PolygonSet> bbox_width(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_bbox_width(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_bbox_height(double min_val, double max_val);
    std::unique_ptr<PolygonSet> bbox_height(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_bbox_height(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_bbox_max(double min_val, double max_val);
    std::unique_ptr<PolygonSet> bbox_max(double min_val, double max_val);   
    std::unique_ptr<PolygonSet> with_bbox_min(double min_val, double max_val);
    std::unique_ptr<PolygonSet> bbox_min(double min_val, double max_val);   
    std::unique_ptr<PolygonSet> without_bbox_max(double min_val, double max_val);
    std::unique_ptr<PolygonSet> without_bbox_min(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_bbox_aspect_ratio(double min_val, double max_val);
    std::unique_ptr<PolygonSet> bbox_aspect_ratio(double min_val, double max_val); 
    std::unique_ptr<PolygonSet> without_bbox_aspect_ratio(double min_val, double max_val);
    std::unique_ptr<PolygonSet> with_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options
    );
    std::unique_ptr<PolygonSet> without_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options
    );
    std::unique_ptr<PolygonSet> with_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options,
        PolygonSet& boundary
    );
    std::unique_ptr<PolygonSet> without_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options,
        PolygonSet& boundary
    );
    std::unique_ptr<PolygonSet> extents(double enlargement_dbu = 0.0);
    std::unique_ptr<PolygonSet> extents(double enlargement_x_dbu, double enlargement_y_dbu);
    std::unique_ptr<PolygonSet> dup();
    std::unique_ptr<PolygonSet> raw();
    size_t path_count();
    void path_xy(size_t path_index, std::vector<int64_t>& xy);
    void component_roots(std::vector<int32_t>& out);
    void component_areas(std::vector<double>& out);
    std::unique_ptr<PolygonSet> select_by_mask(const std::vector<uint8_t>& keep);
    std::unique_ptr<PolygonSet> remove_props();
    std::unique_ptr<PolygonSet> select_props(const std::vector<std::string>& keys);
    std::unique_ptr<PolygonSet> map_props(const std::vector<std::pair<std::string, std::string>>& key_map);
    std::unique_ptr<PolygonSet> merged_props(int64_t overlap_count = 1);
    PolygonSet& merge_props(int64_t overlap_count = 1);
    bool has_output_properties() const;
    bool is_merge_normalized() const;
    bool is_merge_sticky_raw() const;
    void ensure_merge_normalized();
    PolygonSet& snap(int64_t gx_dbu, int64_t gy_dbu);
    std::unique_ptr<PolygonSet> snapped(int64_t gx_dbu, int64_t gy_dbu);
    PolygonSet& scale(double factor);
    std::unique_ptr<PolygonSet> scaled(double factor);
    PolygonSet& move(double dx_dbu, double dy_dbu);
    std::unique_ptr<PolygonSet> moved(double dx_dbu, double dy_dbu);
    PolygonSet& rotate(double angle_deg);
    std::unique_ptr<PolygonSet> rotated(double angle_deg);
    std::unique_ptr<PolygonSet> with_angle_range(double min_val, double max_val, bool absolute = false);
    std::unique_ptr<PolygonSet> with_angle_value(double value, bool absolute = false);
    std::unique_ptr<EdgeSet> with_angle_preset(int32_t preset);
    std::unique_ptr<PolygonSet> without_angle_range(double min_val, double max_val, bool absolute = false);
    std::unique_ptr<PolygonSet> without_angle_value(double value, bool absolute = false);
    std::unique_ptr<EdgeSet> without_angle_preset(int32_t preset);
    std::unique_ptr<PolygonSet> corners_as_boxes(double min_angle_deg,
                                                 double max_angle_deg,
                                                 bool absolute = false,
                                                 bool negative = false);
    std::unique_ptr<EdgeSet> corners_as_dots(double min_angle_deg,
                                             double max_angle_deg,
                                             bool absolute = false,
                                             bool negative = false);
    std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> corners_as_edge_pairs(
                                            double min_angle_deg,
                                            double max_angle_deg,
                                            bool absolute = false,
                                            bool negative = false);
    std::unique_ptr<PolygonSet> middle_as_boxes();
    std::unique_ptr<EdgeSet> middle_as_dots();
    std::unique_ptr<PolygonSet> extent_refs_as_boxes(double fx1,
                                                     double fy1,
                                                     double fx2,
                                                     double fy2);
    std::unique_ptr<EdgeSet> extent_refs_as_edges(double fx1,
                                                  double fy1,
                                                  double fx2,
                                                  double fy2);
    std::unique_ptr<EdgeSet> ongrid(int64_t gx_dbu, int64_t gy_dbu);
    // The same vertices as ongrid(), in the same order, as one int64 column
    // of point markers (x, y, x, y a vertex) at the full coordinate width:
    // 32 B a marker, nothing per on-grid vertex.
    std::vector<int64_t> ongrid_points(int64_t gx_dbu, int64_t gy_dbu);

    std::unique_ptr<PolygonSet> join(PolygonSet& other);
    std::unique_ptr<PolygonSet> join_many(const std::vector<PolygonSet*>& others,
                                          bool consume_inputs = false);
    // Returns nullptr when the bbox pass cannot reduce the input.
    std::unique_ptr<PolygonSet> distance_bbox_candidates(
        EdgeSet& partner_edges,
        int64_t distance_dbu
    );
    std::unique_ptr<PolygonSet> boolean_or(PolygonSet& other);
    std::unique_ptr<PolygonSet> boolean_and(PolygonSet& other);
    std::unique_ptr<PolygonSet> boolean_and_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint
    );
    std::unique_ptr<PolygonSet> boolean_not(PolygonSet& other);
    std::unique_ptr<PolygonSet> boolean_not_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint
    );
    std::unique_ptr<PolygonSet> boolean_xor(PolygonSet& other);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> andnot(PolygonSet& other);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> andnot_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint
    );
    std::unique_ptr<PolygonSet> in_(PolygonSet& other);
    std::unique_ptr<PolygonSet> not_in(PolygonSet& other);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> in_and_out(PolygonSet& other);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> split_inside(PolygonSet& other);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> split_outside(PolygonSet& other);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> split_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> split_interacting(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> split_interacting(EdgeSet& other, int64_t min_count, int64_t max_count);
    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> split_covering(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> inside(PolygonSet& other);
    std::unique_ptr<PolygonSet> pull_inside(PolygonSet& other);
    std::unique_ptr<PolygonSet> pull_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> pull_interacting(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_inside(PolygonSet& other);
    std::unique_ptr<PolygonSet> not_inside(PolygonSet& other);
    PolygonSet& select_not_inside(PolygonSet& other);
    std::unique_ptr<PolygonSet> outside(PolygonSet& other);
    PolygonSet& select_outside(PolygonSet& other);
    std::unique_ptr<PolygonSet> not_outside(PolygonSet& other);
    PolygonSet& select_not_outside(PolygonSet& other);
    std::unique_ptr<PolygonSet> overlapping(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> not_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_not_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> interacting(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> interacting(EdgeSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_interacting(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_interacting(EdgeSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> not_interacting(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> not_interacting(EdgeSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_not_interacting(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_not_interacting(EdgeSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> covering(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_covering(PolygonSet& other, int64_t min_count, int64_t max_count);
    std::unique_ptr<PolygonSet> not_covering(PolygonSet& other, int64_t min_count, int64_t max_count);
    PolygonSet& select_not_covering(PolygonSet& other, int64_t min_count, int64_t max_count);

    // Cache management: reload() materialises a streamed set from its
    // in-memory cache and frees the cache.
    void reload();
    void forget();
    bool is_forgotten() const noexcept;

    std::unique_ptr<EdgeSet> to_edges(int32_t mode = 0);
    std::unique_ptr<EdgeSet> to_edges_with_polygon_ids(int32_t mode = 0);
    std::unique_ptr<EdgeSet> to_raw_edges_with_polygon_ids(
        int32_t mode, bool* all_manhattan);

private:
    davinci::geometry::LayerPolygons data;
    bool is_offloaded = false;
    bool is_streaming = false;
    bool m_offload_merge_normalized = false;
    bool m_offload_merge_sticky_raw = false;
    bool m_is_derived_layer = false;
    long double m_pending_scale_value = 1.0L;
    long double m_pending_cos_value = 1.0L;
    long double m_pending_sin_value = 0.0L;
    long double m_pending_tx_dbu = 0.0L;
    long double m_pending_ty_dbu = 0.0L;
    // The encoded cache an offloaded or streaming set lives in: an in-memory
    // file (io/memory_cache.hpp), opened by path; empty / -1 until the first
    // write makes it.
    std::string cache_path;
    int m_cache_fd = -1;
    size_t m_streaming_count = 0;
    std::ofstream m_stream_writer;
    std::vector<char> m_stream_write_buffer;
    davinci::api::detail::DensityAnalysisCache m_density_cache;
    std::unique_ptr<PolygonRelationCacheEntry> m_relation_cache;
    std::shared_ptr<davinci::filtering::PreparedPolygonMembership> m_membership_cache;
    uint64_t m_identity_id = 0;
    uint64_t m_geometry_version = 1;
    bool m_is_forgotten = false;

    void swap_storage(PolygonSet& other) noexcept;
    void ensure_cache_file();
    void release_cache_file() noexcept;
    void copy_cache_into(PolygonSet& out, const char* what);
    void open_stream_writer(std::ios::openmode mode);
    void append_paths_absolute_topology(const Clipper2Lib::Paths64& paths,
                                        const std::vector<int32_t>& parent_idx,
                                        const std::vector<int32_t>& owner_idx);
    void append_join_operand_to(PolygonSet& destination);
    void ensure_loaded();
    void resolve_pending_translation_if_needed();
    std::unique_ptr<EdgeSet> to_edges_with_polygon_ids_impl(
        int32_t mode, bool normalize_merge, bool* all_manhattan);
    std::unique_ptr<PolygonSet> clone_storage(bool include_properties, const char* operation_name);
    void invalidate_density_cache() noexcept;

    uint64_t geometry_version() const noexcept;
    const davinci::filtering::PreparedPolygonRelation& relation_cache_for(PolygonSet& other);
    const davinci::filtering::PreparedPolygonMembership& membership_cache();
    std::unique_ptr<PolygonSet> density_select(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options,
        bool invert
    );
};

std::unique_ptr<PolygonSet> make_bbox_polygon_set(uint32_t layer_key,
                                                  int64_t min_x,
                                                  int64_t min_y,
                                                  int64_t max_x,
                                                  int64_t max_y);

std::unique_ptr<PolygonSet> make_polygon_set(uint32_t layer_key,
                                             const int64_t* xy_coords,
                                             size_t point_count);

std::unique_ptr<PolygonSet> make_edge_pair_polygons_set(uint32_t layer_key,
                                                        const int32_t* source_a,
                                                        size_t source_a_count,
                                                        const int32_t* source_b,
                                                        size_t source_b_count,
                                                        const int32_t* indices,
                                                        size_t pair_count,
                                                        int64_t enlargement_dbu);

}
