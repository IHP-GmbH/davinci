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

#include "api/polygon_set_detail.hpp"

namespace polygon_set_detail {

namespace {

    using davinci::io::PolygonCacheRecordView;

    using davinci::io::read_polygon_cache_record_view;

    using davinci::io::rewrite_polygon_cache_count;

    using davinci::io::write_polygon_cache_header;

    uint64_t next_polygon_set_identity() noexcept {
        static std::atomic<uint64_t> next_id{1};
        uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        if (id == 0) {
            id = next_id.fetch_add(1, std::memory_order_relaxed);
            if (id == 0) id = 1;
        }
        return id;
    }

}  // namespace

    void normalize_pending_transform_local(long double& scale_value,
                                           long double& cos_value,
                                           long double& sin_value,
                                           long double& tx_dbu,
                                           long double& ty_dbu) {
        if (near_long_double_local(scale_value, 1.0L)) {
            scale_value = 1.0L;
        }

        if (near_long_double_local(cos_value, 1.0L) && near_long_double_local(sin_value, 0.0L)) {
            cos_value = 1.0L;
            sin_value = 0.0L;
        } else if (near_long_double_local(cos_value, 0.0L) && near_long_double_local(sin_value, 1.0L)) {
            cos_value = 0.0L;
            sin_value = 1.0L;
        } else if (near_long_double_local(cos_value, -1.0L) && near_long_double_local(sin_value, 0.0L)) {
            cos_value = -1.0L;
            sin_value = 0.0L;
        } else if (near_long_double_local(cos_value, 0.0L) && near_long_double_local(sin_value, -1.0L)) {
            cos_value = 0.0L;
            sin_value = -1.0L;
        }

        if (near_long_double_local(tx_dbu, 0.0L)) {
            tx_dbu = 0.0L;
        }
        if (near_long_double_local(ty_dbu, 0.0L)) {
            ty_dbu = 0.0L;
        }
    }

namespace {

    bool pending_transform_is_identity_local(long double scale_value,
                                             long double cos_value,
                                             long double sin_value,
                                             long double tx_dbu,
                                             long double ty_dbu) {
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dbu, ty_dbu);
        return scale_value == 1.0L &&
               cos_value == 1.0L &&
               sin_value == 0.0L &&
               tx_dbu == 0.0L &&
               ty_dbu == 0.0L;
    }

    bool pending_transform_is_axis_aligned_local(long double scale_value,
                                                 long double cos_value,
                                                 long double sin_value) {
        long double tx_dummy = 0.0L;
        long double ty_dummy = 0.0L;
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dummy, ty_dummy);
        return scale_value == 1.0L &&
               ((cos_value == 1.0L && sin_value == 0.0L) ||
                (cos_value == 0.0L && sin_value == 1.0L) ||
                (cos_value == -1.0L && sin_value == 0.0L) ||
                (cos_value == 0.0L && sin_value == -1.0L));
    }

    int64_t round_long_double_to_int64_checked_local(long double value, const char* axis) {
        constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
        constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
        if (value < kInt64Min - 0.5L || value > kInt64Max + 0.5L) {
            throw std::runtime_error(std::string("transform caused int64 overflow on ") + axis + " coordinate");
        }
        return static_cast<int64_t>(std::llround(value));
    }

    void apply_pending_transform_to_loaded_local(davinci::geometry::LayerPolygons& data,
                                                 long double scale_value,
                                                 long double cos_value,
                                                 long double sin_value,
                                                 long double tx_dbu,
                                                 long double ty_dbu) {
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dbu, ty_dbu);
        if (scale_value == 1.0L && cos_value == 1.0L && sin_value == 0.0L) {
            if (tx_dbu != 0.0L || ty_dbu != 0.0L) {
                davinci::operations::translate_loaded_polygons_in_place(
                    data,
                    static_cast<double>(tx_dbu),
                    static_cast<double>(ty_dbu)
                );
                data.invalidate_source_provenance();
            }
            return;
        }

        for (auto& path : data.paths) {
            for (auto& point : path) {
                const long double x = static_cast<long double>(point.x);
                const long double y = static_cast<long double>(point.y);
                point.x = round_long_double_to_int64_checked_local(
                    scale_value * (x * cos_value - y * sin_value) + tx_dbu,
                    "x"
                );
                point.y = round_long_double_to_int64_checked_local(
                    scale_value * (x * sin_value + y * cos_value) + ty_dbu,
                    "y"
                );
            }
            if (path.size() >= 3) {
                path = Clipper2Lib::TrimCollinear(path, false);
            }
        }
        data.invalidate_source_provenance();
    }

    template <typename MetricFn>
    davinci::geometry::LayerPolygons select_paths_by_metric(
        const davinci::geometry::LayerPolygons& input,
        const davinci::filtering::NumericCondition& cond,
        MetricFn&& metric_fn,
        bool inverse
    ) {
        davinci::geometry::LayerPolygons result;
        result.layer_key = input.layer_key;
        result.paths.reserve(input.paths.size());

        if (input.paths.empty()) {
            return result;
        }
        if (!input.has_valid_topology()) {
            throw std::runtime_error(
                "select_paths_by_metric requires valid topology for non-empty input"
            );
        }

        const size_t n = input.paths.size();
        std::vector<int32_t> old_to_new(n, -1);

        for (size_t i = 0; i < n; ++i) {
            bool keep = cond.matches(metric_fn(input.paths[i]));
            if (inverse) {
                keep = !keep;
            }
            if (!keep) {
                continue;
            }
            old_to_new[i] = static_cast<int32_t>(result.paths.size());
            result.paths.push_back(input.paths[i]);
        }

        if (result.paths.empty()) {
            return result;
        }

        result.parent_idx.assign(result.paths.size(), -1);
        result.owner_idx.assign(result.paths.size(), -1);

        for (size_t old_idx = 0; old_idx < n; ++old_idx) {
            const int32_t new_idx = old_to_new[old_idx];
            if (new_idx < 0) {
                continue;
            }

            int32_t parent = -1;
            const int32_t in_parent = input.parent_idx[old_idx];
            if (in_parent >= 0 && static_cast<size_t>(in_parent) < n) {
                const int32_t remapped_parent = old_to_new[static_cast<size_t>(in_parent)];
                if (remapped_parent >= 0) {
                    parent = remapped_parent;
                }
            }

            const int32_t owner_old =
                davinci::geometry::topology::normalize_owner_index(input.owner_idx[old_idx], n, old_idx);
            int32_t owner = new_idx;
            const int32_t remapped_owner = old_to_new[static_cast<size_t>(owner_old)];
            if (remapped_owner >= 0) {
                owner = remapped_owner;
            }

            result.parent_idx[static_cast<size_t>(new_idx)] = parent;
            result.owner_idx[static_cast<size_t>(new_idx)] = owner;
        }
        result.topology_valid = true;
        davinci::geometry::properties::copy_selected_path_properties(
            result,
            input,
            old_to_new,
            "select_paths_by_metric"
        );

        return result;
    }

}  // namespace

    bool debug_flag_enabled_local(const char* name) {
        const char* raw = std::getenv(name);
        if (!raw || raw[0] == '\0') return false;
        std::string value(raw);
        value.erase(
            value.begin(),
            std::find_if(
                value.begin(), value.end(),
                [](unsigned char c) { return !std::isspace(c); }
            )
        );
        value.erase(
            std::find_if(
                value.rbegin(), value.rend(),
                [](unsigned char c) { return !std::isspace(c); }
            ).base(),
            value.end()
        );
        if (value.empty()) return false;
        std::transform(
            value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
        );
        return value != "0" && value != "false" &&
               value != "off" && value != "no";
    }

namespace {

    void log_reader_step(const std::string&, double) {
    }

}  // namespace

    // THE TOPOLOGY OF A UNION'S OR A BOOLEAN'S ANSWER, polygons touching at
    // a point joined first. KLayout's merged region holds polygons that touch
    // at a point as ONE polygon (a pinch vertex); Clipper2 emits them as
    // separate paths, which would split the body and lose the pairs a check
    // finds across the pinch (a width across it).
    //
    // EVERY ANSWER OF TWO PATHS OR MORE GOES THROUGH THE STITCH. It was
    // stitched only when two paths shared a vertex -- but a touch can also be
    // a vertex of one path lying inside an edge of another, and Clipper2
    // drops that point from the straight edge it lies on, so no vertex is
    // shared: a hexagon with a 100 dbu box resting by one corner on the
    // middle of each sloped side stayed 7 polygons (KLayout's merge: 1), and
    // a triangle whose apex rests inside a box's side stayed 2. The stitch's
    // own search finds every kind of touch (a shared vertex, a vertex inside
    // an axis-parallel or a sloped edge) and gives the paths back as they are
    // when there is none; its cost is a sort of the answer's vertices
    // (PolygonMerger::stitch_point_touching_paths). The product's merges
    // and booleans run the exact union (bridge/exact.cpp), which joins its
    // answers the same way; this is the geometry core's own.
    void attach_boolean_topology(davinci::geometry::LayerPolygons& layer) {
        if (layer.paths.size() >= 2) {
            layer.paths = davinci::geometry::PolygonMerger::stitch_point_touching_paths(
                std::move(layer.paths));
        }
        davinci::geometry::topology::attach_or_throw(layer, "attach_boolean_topology");
        layer.merge_normalized = true;
    }

namespace {

    std::vector<uint8_t> compute_depth_parity(const std::vector<int32_t>& parent_idx) {
        return davinci::geometry::topology::compute_depth_parity(parent_idx);
    }

    long double accumulate_topology_area(
        const std::vector<long double>& abs_areas,
        const std::vector<int32_t>& parent_idx) {
        if (abs_areas.size() != parent_idx.size()) {
            return 0.0L;
        }

        const std::vector<uint8_t> parity = compute_depth_parity(parent_idx);
        long double area_sum = 0.0L;
        for (size_t i = 0; i < abs_areas.size(); ++i) {
            area_sum += (parity[i] == 0 ? abs_areas[i] : -abs_areas[i]);
        }
        return area_sum;
    }

}  // namespace

}  // namespace polygon_set_detail

namespace davinci::api {

namespace polygon_set_detail {

namespace {

    // ensure_merge_normalized()'s global unions and their input paths.
    std::atomic<uint64_t> g_normalize_unions{0};

    std::atomic<uint64_t> g_normalize_union_paths{0};

}  // namespace

}  // namespace polygon_set_detail

    uint64_t merge_normalize_unions() { return g_normalize_unions.load(std::memory_order_relaxed); }

    uint64_t merge_normalize_union_paths() { return g_normalize_union_paths.load(std::memory_order_relaxed); }

    PolygonSet::PolygonSet(uint32_t layer_key) {
        data.layer_key = layer_key;
        m_is_derived_layer = false;
        m_identity_id = next_polygon_set_identity();
    }

    PolygonSet::PolygonSet(davinci::geometry::LayerPolygons&& raw_data)
        : data(std::move(raw_data)) {
        enforce_topology_invariant_or_throw(data, "PolygonSet::PolygonSet");
        m_is_derived_layer = false;
        m_identity_id = next_polygon_set_identity();
    }

    PolygonSet::~PolygonSet() {
        if (m_stream_writer.is_open()) {
            m_stream_writer.close();
        }
        release_cache_file();
    }

    // THE ENCODED CACHE LIVES IN MEMORY (io/memory_cache.hpp): made on the
    // first write, so a set that never streams holds no descriptor, and
    // reached by path at /proc/self/fd/<fd> by every reader of `cache_path`.
    // Throws std::ios_base::failure past the cache budget (an OSError in
    // Python, where the route hands the call to the command's interface,
    // which refuses it).
    void PolygonSet::ensure_cache_file() {
        if (m_cache_fd >= 0) {
            return;
        }
        m_cache_fd = davinci::io::open_memory_cache("dv_polygons");
        cache_path = davinci::io::memory_cache_path(m_cache_fd);
    }

    // Frees the cache's memory and its budget slot; cache_path is cleared.
    void PolygonSet::release_cache_file() noexcept {
        davinci::io::close_memory_cache(m_cache_fd);
        cache_path.clear();
    }

    // Copies this set's encoded cache into `out`'s (made if needed): the
    // clone of an offloaded set stays offloaded. Throws naming `what`.
    void PolygonSet::copy_cache_into(PolygonSet& out, const char* what) {
        out.ensure_cache_file();
        davinci::io::copy_cache_contents(cache_path, out.cache_path, what);
    }

    void PolygonSet::swap_storage(PolygonSet& other) noexcept {
        using std::swap;
        swap(data, other.data);
        swap(is_offloaded, other.is_offloaded);
        swap(is_streaming, other.is_streaming);
        swap(m_is_derived_layer, other.m_is_derived_layer);
        swap(m_pending_scale_value, other.m_pending_scale_value);
        swap(m_pending_cos_value, other.m_pending_cos_value);
        swap(m_pending_sin_value, other.m_pending_sin_value);
        swap(m_pending_tx_dbu, other.m_pending_tx_dbu);
        swap(m_pending_ty_dbu, other.m_pending_ty_dbu);
        swap(cache_path, other.cache_path);
        swap(m_cache_fd, other.m_cache_fd);
        swap(m_streaming_count, other.m_streaming_count);
        swap(m_stream_writer, other.m_stream_writer);
        swap(m_stream_write_buffer, other.m_stream_write_buffer);
        m_density_cache.invalidate();
        other.m_density_cache.invalidate();
        m_relation_cache.reset();
        other.m_relation_cache.reset();
        m_membership_cache.reset();
        other.m_membership_cache.reset();
        ++m_geometry_version;
        if (m_geometry_version == 0) m_geometry_version = 1;
        ++other.m_geometry_version;
        if (other.m_geometry_version == 0) other.m_geometry_version = 1;
    }

    void PolygonSet::invalidate_density_cache() noexcept {
        m_density_cache.invalidate();
        m_relation_cache.reset();
        m_membership_cache.reset();
        ++m_geometry_version;
        if (m_geometry_version == 0) {
            m_geometry_version = 1;
        }
    }

    void PolygonSet::forget() {
        if (m_is_forgotten) {
            return;
        }
        // Drop any in-flight stream writer without finalizing its cache.
        if (m_stream_writer.is_open()) {
            m_stream_writer.close();
        }
        std::vector<char>().swap(m_stream_write_buffer);
        // Free the offload/stream cache backing this layer, if any.
        release_cache_file();
        is_streaming = false;
        is_offloaded = false;
        m_streaming_count = 0;
        // Release all geometry storage by replacing the payload with an empty
        // one. Move-assignment frees the old (large) buffers immediately.
        davinci::geometry::LayerPolygons empty;
        empty.layer_key = data.layer_key;
        data = std::move(empty);
        // Clear any pending lazy transform so a stray read cannot resurrect it.
        m_pending_scale_value = 1.0L;
        m_pending_cos_value = 1.0L;
        m_pending_sin_value = 0.0L;
        m_pending_tx_dbu = 0.0L;
        m_pending_ty_dbu = 0.0L;
        // Reset self caches and bump the geometry version so any cross-layer
        // relation cache pointing at this layer re-validates and rebuilds.
        invalidate_density_cache();
        m_is_forgotten = true;
        malloc_trim(0);
    }

    bool PolygonSet::is_forgotten() const noexcept {
        return m_is_forgotten;
    }

    uint64_t PolygonSet::identity_id() const noexcept {
        return m_identity_id;
    }

    uint64_t PolygonSet::geometry_version() const noexcept {
        return m_geometry_version;
    }

    const davinci::filtering::PreparedPolygonMembership& PolygonSet::membership_cache() {
        if (!m_membership_cache) {
            m_membership_cache = std::make_shared<davinci::filtering::PreparedPolygonMembership>(
                davinci::filtering::prepare_polygon_membership(data)
            );
        }
        return *m_membership_cache;
    }

    const davinci::filtering::PreparedPolygonRelation& PolygonSet::relation_cache_for(PolygonSet& other) {
        const uint64_t primary_identity = identity_id();
        const uint64_t secondary_identity = other.identity_id();
        const uint64_t primary_version = geometry_version();
        const uint64_t secondary_version = other.geometry_version();
        if (m_relation_cache &&
            m_relation_cache->primary == this &&
            m_relation_cache->primary_identity == primary_identity &&
            m_relation_cache->primary_version == primary_version &&
            m_relation_cache->secondary == &other &&
            m_relation_cache->secondary_identity == secondary_identity &&
            m_relation_cache->secondary_version == secondary_version &&
            m_relation_cache->prepared) {
            return *m_relation_cache->prepared;
        }

        auto prepared = std::make_shared<davinci::filtering::PreparedPolygonRelation>(
            davinci::filtering::prepare_polygon_relation(data, other.data)
        );
        auto entry = std::make_unique<PolygonRelationCacheEntry>();
        entry->primary = this;
        entry->primary_identity = primary_identity;
        entry->primary_version = primary_version;
        entry->secondary = &other;
        entry->secondary_identity = secondary_identity;
        entry->secondary_version = secondary_version;
        entry->prepared = std::move(prepared);
        m_relation_cache = std::move(entry);
        return *m_relation_cache->prepared;
    }

    uint32_t PolygonSet::layer() const {
        return (data.layer_key >> 16) & 0xFFFF;
    }

    uint32_t PolygonSet::datatype() const {
        return data.layer_key & 0xFFFF;
    }

    bool PolygonSet::is_derived_layer() const {
        return m_is_derived_layer;
    }

    void PolygonSet::set_derived_layer(bool derived) {
        m_is_derived_layer = derived;
    }

    davinci::common::BBox PolygonSet::bbox() {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        davinci::common::BBox out;
        for (const auto& path : data.paths) {
            for (const auto& point : path) {
                out.update(point.x, point.y);
            }
        }
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::extents(double enlargement_dbu) {
        return extents(enlargement_dbu, enlargement_dbu);
    }

    std::unique_ptr<PolygonSet> PolygonSet::extents(double enlargement_x_dbu, double enlargement_y_dbu) {
        if (!std::isfinite(enlargement_x_dbu) || !std::isfinite(enlargement_y_dbu)) {
            throw std::runtime_error("extents expects finite enlargement values");
        }

        resolve_pending_translation_if_needed();
        ensure_loaded();

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = data.layer_key;

        const size_t n = data.paths.size();
        if (n == 0) {
            auto out = std::make_unique<PolygonSet>(std::move(res_layer));
            out->set_derived_layer(true);
            return out;
        }

        if (data.has_valid_topology() && data.owner_idx.size() == n) {
            struct OwnerBounds {
                int64_t min_x = 0;
                int64_t min_y = 0;
                int64_t max_x = 0;
                int64_t max_y = 0;
                bool initialized = false;
            };

            std::vector<int32_t> owner_order;
            owner_order.reserve(n);
            std::unordered_map<int32_t, OwnerBounds> owner_bounds;
            owner_bounds.reserve(n);

            for (size_t i = 0; i < n; ++i) {
                const auto& path = data.paths[i];
                if (path.empty()) {
                    continue;
                }

                const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[i],
                    n,
                    i
                );
                const auto bounds = Clipper2Lib::GetBounds(path);
                auto [it, inserted] = owner_bounds.try_emplace(owner);
                if (inserted) {
                    owner_order.push_back(owner);
                }

                OwnerBounds& acc = it->second;
                if (!acc.initialized) {
                    acc.min_x = bounds.left;
                    acc.min_y = bounds.top;
                    acc.max_x = bounds.right;
                    acc.max_y = bounds.bottom;
                    acc.initialized = true;
                    continue;
                }

                acc.min_x = std::min<int64_t>(acc.min_x, bounds.left);
                acc.min_y = std::min<int64_t>(acc.min_y, bounds.top);
                acc.max_x = std::max<int64_t>(acc.max_x, bounds.right);
                acc.max_y = std::max<int64_t>(acc.max_y, bounds.bottom);
            }

            res_layer.paths.reserve(owner_order.size());
            for (int32_t owner : owner_order) {
                const OwnerBounds& bounds = owner_bounds.at(owner);
                if (!bounds.initialized) {
                    continue;
                }
                const int64_t min_x = extent_min_coord_local(bounds.min_x, enlargement_x_dbu);
                const int64_t min_y = extent_min_coord_local(bounds.min_y, enlargement_y_dbu);
                const int64_t max_x = extent_max_coord_local(bounds.max_x, enlargement_x_dbu);
                const int64_t max_y = extent_max_coord_local(bounds.max_y, enlargement_y_dbu);
                if (min_x > max_x || min_y > max_y) {
                    continue;
                }
                res_layer.paths.push_back(make_extent_box_path_local(min_x, min_y, max_x, max_y));
            }
        } else {
            res_layer.paths.reserve(n);
            for (const auto& path : data.paths) {
                if (path.empty()) {
                    continue;
                }
                const auto bounds = Clipper2Lib::GetBounds(path);
                const int64_t min_x = extent_min_coord_local(bounds.left, enlargement_x_dbu);
                const int64_t min_y = extent_min_coord_local(bounds.top, enlargement_y_dbu);
                const int64_t max_x = extent_max_coord_local(bounds.right, enlargement_x_dbu);
                const int64_t max_y = extent_max_coord_local(bounds.bottom, enlargement_y_dbu);
                if (min_x > max_x || min_y > max_y) {
                    continue;
                }
                res_layer.paths.push_back(make_extent_box_path_local(min_x, min_y, max_x, max_y));
            }
        }

        if (!res_layer.paths.empty()) {
            davinci::geometry::topology::assign_self_topology(res_layer);
        }

        auto out = std::make_unique<PolygonSet>(std::move(res_layer));
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::clone_storage(
        bool include_properties,
        const char* operation_name) {
        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->set_derived_layer(m_is_derived_layer);
        out->m_pending_scale_value = m_pending_scale_value;
        out->m_pending_cos_value = m_pending_cos_value;
        out->m_pending_sin_value = m_pending_sin_value;
        out->m_pending_tx_dbu = m_pending_tx_dbu;
        out->m_pending_ty_dbu = m_pending_ty_dbu;

        if (is_offloaded && !is_streaming) {
            copy_cache_into(*out, operation_name);

            out->is_offloaded = true;
            out->m_streaming_count = m_streaming_count;
            out->data.merge_normalized = data.merge_normalized;
            out->data.merge_sticky_raw = data.merge_sticky_raw;
            out->m_offload_merge_normalized = m_offload_merge_normalized;
            out->m_offload_merge_sticky_raw = m_offload_merge_sticky_raw;
            out->data.paths.clear();
            out->data.parent_idx.clear();
            out->data.owner_idx.clear();
            out->data.invalidate_topology();
        } else {
            out->data.layer_key = data.layer_key;
            out->data.paths = data.paths;
            out->data.source_path_idx = data.source_path_idx;
            out->data.source_paths = data.source_paths;
            out->data.parent_idx = data.parent_idx;
            out->data.owner_idx = data.owner_idx;
            out->data.topology_valid = data.topology_valid;
            out->data.merge_normalized = data.merge_normalized;
            out->data.merge_sticky_raw = data.merge_sticky_raw;
            if (include_properties) {
                out->data.path_property_set_idx = data.path_property_set_idx;
                out->data.property_sets = data.property_sets;
            }
            out->m_streaming_count = data.paths.size();
        }

        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::dup() {
        return clone_storage(true, "dup");
    }

    std::unique_ptr<PolygonSet> PolygonSet::raw() {
        // KLayout Layer#raw: subsequent selections operate on the stored
        // raw polygons instead of implicitly merging them first.
        auto out = clone_storage(true, "raw");
        out->data.merge_normalized = false;
        out->data.merge_sticky_raw = true;
        out->m_offload_merge_normalized = false;
        out->m_offload_merge_sticky_raw = true;
        return out;
    }

    size_t PolygonSet::path_count() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        return data.paths.size();
    }

    void PolygonSet::path_xy(size_t path_index, std::vector<int64_t>& xy) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (path_index >= data.paths.size()) {
            throw std::runtime_error("path index out of range");
        }

        const auto& path = data.paths[path_index];
        xy.clear();
        xy.reserve(path.size() * 2u);
        for (const auto& point : path) {
            xy.push_back(point.x);
            xy.push_back(point.y);
        }
    }

    void PolygonSet::component_roots(std::vector<int32_t>& out) {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        const size_t n = data.paths.size();
        out.assign(n, -1);
        if (n == 0) {
            return;
        }

   
        if (data.has_valid_topology() && data.owner_idx.size() == n) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[i], n, i);
            }
            return;
        }

        // Fallback: derive the grouping from ring orientation and containment.
        out = davinci::api::detail::compute_component_roots(data.paths);
    }

    void PolygonSet::component_areas(std::vector<double>& out) {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        const size_t n = data.paths.size();
        out.assign(n, 0.0);
        if (n == 0) {
            return;
        }

      
        if (data.has_valid_topology()) {
            const std::vector<long double> owner_areas =
                davinci::filtering::filters::detail::compute_owner_filled_areas(data);
            for (size_t i = 0; i < n; ++i) {
                const long double a = owner_areas[i];
                out[i] = static_cast<double>(a < 0.0L ? -a : a);
            }
            return;
        }

        // Fallback (no topology): accumulate signed winding areas per containment root.
        const std::vector<int32_t> roots = davinci::api::detail::compute_component_roots(data.paths);
        std::vector<long double> acc(n, 0.0L);
        for (size_t i = 0; i < n; ++i) {
            int32_t root = roots[i];
            if (root < 0) {
                root = static_cast<int32_t>(i);
            }
            acc[static_cast<size_t>(root)] +=
                static_cast<long double>(Clipper2Lib::Area(data.paths[i]));
        }
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<double>(acc[i] < 0.0L ? -acc[i] : acc[i]);
        }
    }

    std::unique_ptr<PolygonSet> PolygonSet::select_by_mask(const std::vector<uint8_t>& keep) {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        if (keep.size() != data.paths.size()) {
            throw std::runtime_error("select mask size does not match polygon path count");
        }

        davinci::geometry::LayerPolygons result;
        result.layer_key = data.layer_key;
        result.paths.reserve(data.paths.size());

        const size_t n = data.paths.size();
        std::vector<int32_t> old_to_new(n, -1);
        for (size_t i = 0; i < n; ++i) {
            if (!keep[i]) {
                continue;
            }
            old_to_new[i] = static_cast<int32_t>(result.paths.size());
            result.paths.push_back(data.paths[i]);
        }

        if (!data.source_path_idx.empty() && data.has_valid_source_provenance()) {
            result.source_paths = data.source_paths;
            result.source_path_idx.reserve(result.paths.size());
            for (size_t i = 0; i < n; ++i) {
                if (old_to_new[i] >= 0) {
                    result.source_path_idx.push_back(data.source_path_idx[i]);
                }
            }
        }

        if (!result.paths.empty() && data.has_valid_topology()) {
            result.parent_idx.assign(result.paths.size(), -1);
            result.owner_idx.assign(result.paths.size(), -1);

            for (size_t old_idx = 0; old_idx < n; ++old_idx) {
                const int32_t new_idx = old_to_new[old_idx];
                if (new_idx < 0) {
                    continue;
                }

                int32_t parent = -1;
                const int32_t in_parent = data.parent_idx[old_idx];
                if (in_parent >= 0 && static_cast<size_t>(in_parent) < n) {
                    const int32_t remapped_parent = old_to_new[static_cast<size_t>(in_parent)];
                    if (remapped_parent >= 0) {
                        parent = remapped_parent;
                    }
                }

                const int32_t owner_old =
                    davinci::geometry::topology::normalize_owner_index(data.owner_idx[old_idx], n, old_idx);
                int32_t owner = new_idx;
                const int32_t remapped_owner = old_to_new[static_cast<size_t>(owner_old)];
                if (remapped_owner >= 0) {
                    owner = remapped_owner;
                }

                result.parent_idx[static_cast<size_t>(new_idx)] = parent;
                result.owner_idx[static_cast<size_t>(new_idx)] = owner;
            }
            result.topology_valid = true;
            result.merge_normalized = data.merge_normalized;
            result.merge_sticky_raw = data.merge_sticky_raw;
        }

        davinci::geometry::properties::copy_selected_path_properties(
            result,
            data,
            old_to_new,
            "PolygonSet::select_by_mask"
        );

        auto out = std::make_unique<PolygonSet>(std::move(result));
        out->set_derived_layer(m_is_derived_layer);
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::remove_props() {
        return clone_storage(false, "remove_props");
    }

    std::unique_ptr<PolygonSet> PolygonSet::select_props(const std::vector<std::string>& keys) {
        if (keys.empty()) {
            return remove_props();
        }

        auto out = clone_storage(false, "select_props");
        davinci::geometry::properties::map_layer_property_keys_from_source(
            out->data,
            data,
            davinci::geometry::properties::identity_property_key_mappings(keys),
            "PolygonSet::select_props"
        );
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::map_props(
        const std::vector<std::pair<std::string, std::string>>& key_map) {
        if (key_map.empty()) {
            return remove_props();
        }

        auto out = clone_storage(false, "map_props");
        davinci::geometry::properties::map_layer_property_keys_from_source(
            out->data,
            data,
            davinci::geometry::properties::property_key_mappings_from_pairs(key_map),
            "PolygonSet::map_props"
        );
        return out;
    }

    bool PolygonSet::has_output_properties() const {
        return data.has_output_properties();
    }

    void PolygonSet::ensure_merge_normalized() {
        if (data.merge_normalized || data.merge_sticky_raw ||
            data.paths.empty() || has_output_properties()) {
            return;
        }
        if (davinci::geometry::BooleanEngine::
                normalize_disjoint_positive_rectangles(data.paths)) {
            data.merge_normalized = true;
            return;
        }
        if (davinci::geometry::BooleanEngine::
                normalize_disjoint_rectangles_inside_single_hole(data)) {
            data.merge_normalized = true;
            return;
        }
        const std::vector<int32_t> owner_idx = std::move(data.owner_idx);
        g_normalize_unions.fetch_add(1, std::memory_order_relaxed);
        g_normalize_union_paths.fetch_add(data.paths.size(), std::memory_order_relaxed);
        auto merged_paths =
            davinci::geometry::BooleanEngine::compute_union_consuming(
                std::move(data.paths), &owner_idx);
        davinci::geometry::LayerPolygons res;
        res.layer_key = data.layer_key;
        res.paths = std::move(merged_paths);
        attach_boolean_topology(res);
        res.merge_normalized = true;
        data = std::move(res);
        invalidate_density_cache();
    }

    bool PolygonSet::is_merge_normalized() const {
        return (is_offloaded && !is_streaming)
            ? m_offload_merge_normalized
            : data.merge_normalized;
    }

    bool PolygonSet::is_merge_sticky_raw() const {
        return (is_offloaded && !is_streaming)
            ? m_offload_merge_sticky_raw
            : data.merge_sticky_raw;
    }

std::unique_ptr<PolygonSet> PolygonSet::merged_props(int64_t overlap_count) {
        if (overlap_count != 1) {
            throw std::runtime_error("merged_props currently supports only overlap_count=1");
        }

        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (!data.has_valid_topology() && !data.paths.empty()) {
            attach_boolean_topology(data);
        }

        auto merged = davinci::geometry::PolygonMerger::spatial_union_layer_with_contributors(data);
        davinci::geometry::properties::assign_merged_properties_from_source_owners(
            merged.layer,
            data,
            merged.contributor_owner_idx,
            "PolygonSet::merged_props"
        );

        davinci::geometry::probe_layer_memory("merged_props.source", data);
        davinci::geometry::probe_layer_memory("merged_props.result", merged.layer);
        auto result = std::make_unique<PolygonSet>(std::move(merged.layer));
        result->set_derived_layer(m_is_derived_layer);
        return result;
    }

    PolygonSet& PolygonSet::merge_props(int64_t overlap_count) {
        auto result = merged_props(overlap_count);
        swap_storage(*result);
        return *this;
    }

    void PolygonSet::begin_streaming() {
        invalidate_density_cache();
        is_streaming = true;
        m_streaming_count = 0;
        data.invalidate_source_provenance();
        if (m_stream_writer.is_open()) {
            m_stream_writer.close();
        }
        open_stream_writer(std::ios::binary | std::ios::trunc);
        if (!write_polygon_cache_header(m_stream_writer, m_streaming_count)) {
            throw std::runtime_error("PolygonSet: failed to write polygon cache header");
        }
    }

    void PolygonSet::begin_streaming(bool merge_normalized) {
        begin_streaming();
        data.merge_normalized = merge_normalized;
    }

    void PolygonSet::open_stream_writer(std::ios::openmode mode) {
        if (m_stream_writer.is_open()) {
            return;
        }

        m_stream_writer.clear();
        if (m_stream_write_buffer.size() != kPolygonStreamBufferBytes) {
            m_stream_write_buffer.resize(kPolygonStreamBufferBytes);
        }
        m_stream_writer.rdbuf()->pubsetbuf(
            m_stream_write_buffer.data(),
            static_cast<std::streamsize>(m_stream_write_buffer.size())
        );
        ensure_cache_file();
        m_stream_writer.open(cache_path, mode);
        if (!m_stream_writer) {
            throw std::runtime_error("PolygonSet: failed to open polygon cache for writing");
        }
    }

    void PolygonSet::append_paths(const Clipper2Lib::Paths64& paths,
                                  const std::vector<int32_t>* parent_idx,
                                  const std::vector<int32_t>* owner_idx,
                                  const Clipper2Lib::Paths64* source_paths,
                                  const std::vector<int32_t>* source_path_idx) {
        if (paths.empty()) return;
        (void)source_paths;
        (void)source_path_idx;
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }
        const bool has_topology = parent_idx &&
                                  owner_idx &&
                                  parent_idx->size() == paths.size() &&
                                  owner_idx->size() == paths.size();
        const int64_t base_idx = static_cast<int64_t>(m_streaming_count);
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            int32_t parent = -1;
            int32_t owner = static_cast<int32_t>(base_idx + static_cast<int64_t>(i));
            if (has_topology) {
                const int32_t in_parent = (*parent_idx)[i];
                const int32_t in_owner = (*owner_idx)[i];
                parent = shift_topology_index(in_parent, base_idx);
                if (in_owner >= 0) {
                    owner = shift_topology_index(in_owner, base_idx);
                }
            }
            if (!write_polygon_cache_record(
                    m_stream_writer, path, m_streaming_count, parent, owner)) {
                throw std::runtime_error("PolygonSet: failed writing polygon cache record");
            }
            m_streaming_count++;
        }
    }

    void PolygonSet::append_paths_absolute_topology(const Clipper2Lib::Paths64& paths,
                                                    const std::vector<int32_t>& parent_idx,
                                                    const std::vector<int32_t>& owner_idx) {
        if (paths.empty()) return;
        if (parent_idx.size() != paths.size() || owner_idx.size() != paths.size()) {
            throw std::runtime_error("append_paths_absolute_topology: topology size mismatch");
        }
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            const int32_t parent = parent_idx[i];
            const int32_t owner = owner_idx[i];
            if (!write_polygon_cache_record(
                    m_stream_writer, path, m_streaming_count, parent, owner)) {
                throw std::runtime_error("PolygonSet: failed writing polygon cache record");
            }
            m_streaming_count++;
        }
    }

    bool PolygonSet::append_stable_batch_from_stream(std::istream& in, size_t batch_count, size_t source_count) {
        if (batch_count == 0) {
            return true;
        }
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }

        const int64_t base_idx = static_cast<int64_t>(m_streaming_count);
        const size_t max_streaming_count =
            static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1u;
        if (m_streaming_count > max_streaming_count ||
            batch_count > max_streaming_count - m_streaming_count) {
            throw std::runtime_error(
                "PolygonSet: streamed path index exceeds topology range"
            );
        }
        const PolygonCacheHeader spill_header {};
        Clipper2Lib::Path64 path_buffer;
        // The source group carries geometry only; no consumer reads it back,
        // so decoding is just how its records are stepped over.
        for (size_t i = 0; i < source_count; ++i) {
            if (!read_polygon_cache_record(
                    in, spill_header, i, path_buffer, nullptr, nullptr)) {
                return false;
            }
        }
        for (size_t i = 0; i < batch_count; ++i) {
            int32_t in_parent = -1;
            int32_t in_owner = -1;
            if (!read_polygon_cache_record(
                    in, spill_header, i, path_buffer, &in_parent, &in_owner)) {
                return false;
            }

            const int32_t parent = shift_topology_index(in_parent, base_idx);
            int32_t owner = static_cast<int32_t>(base_idx + static_cast<int64_t>(i));
            if (in_owner >= 0) {
                owner = shift_topology_index(in_owner, base_idx);
            }
            if (!write_polygon_cache_record(
                    m_stream_writer,
                    path_buffer,
                    m_streaming_count + i,
                    parent,
                    owner)) {
                return false;
            }
        }

        m_streaming_count += batch_count;
        return m_stream_writer.good();
    }

    bool PolygonSet::append_stable_batch_from_buffer(const uint8_t*& ptr,
                                                     const uint8_t* end,
                                                     size_t batch_count,
                                                     size_t source_count) {
        if (batch_count == 0) {
            return true;
        }
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }
        if (!ptr || !end || ptr > end) {
            return false;
        }

        const int64_t base_idx = static_cast<int64_t>(m_streaming_count);

        // The source group carries geometry only; no consumer reads it back,
        // so step over its encoded records without materializing Path64.
        for (size_t i = 0; i < source_count; ++i) {
            PolygonCacheRecordView view;
            if (!read_polygon_cache_record_view(ptr, end, i, view)) {
                return false;
            }
        }

        const uint8_t* raw_run_begin = nullptr;
        auto flush_raw_run = [&](const uint8_t* raw_run_end) -> bool {
            if (!raw_run_begin) return true;
            m_stream_writer.write(
                reinterpret_cast<const char*>(raw_run_begin),
                static_cast<std::streamsize>(raw_run_end - raw_run_begin)
            );
            raw_run_begin = nullptr;
            return m_stream_writer.good();
        };

        for (size_t i = 0; i < batch_count; ++i) {
            PolygonCacheRecordView view;
            if (!read_polygon_cache_record_view(ptr, end, i, view)) {
                return false;
            }

            const size_t output_index = m_streaming_count + i;
            // An implicit record is self-owned at its local index. Rebasing
            // keeps it self-owned at the output index, so an entire run can be
            // copied with one write instead of one write per polygon.
            if (!view.has_topology()) {
                if (!raw_run_begin) raw_run_begin = view.begin;
                continue;
            }
            if (!flush_raw_run(view.begin)) return false;

            const int32_t parent =
                shift_topology_index(view.parent_idx, base_idx);
            int32_t owner = static_cast<int32_t>(base_idx + static_cast<int64_t>(i));
            if (view.owner_idx >= 0) {
                owner = shift_topology_index(view.owner_idx, base_idx);
            }
            const bool output_has_topology =
                parent != -1 || owner != static_cast<int32_t>(output_index);

            // Explicit topology needs rebasing, but its geometry payload is
            // still copied byte-for-byte.
            uint32_t output_tag =
                view.tag & ~davinci::io::kPolygonCacheRecordHasTopology;
            if (output_has_topology) {
                output_tag |= davinci::io::kPolygonCacheRecordHasTopology;
            }
            m_stream_writer.write(
                reinterpret_cast<const char*>(&output_tag),
                sizeof(output_tag)
            );
            const uint8_t* payload_begin =
                view.begin + sizeof(uint32_t);
            m_stream_writer.write(
                reinterpret_cast<const char*>(payload_begin),
                static_cast<std::streamsize>(
                    view.geometry_end - payload_begin
                )
            );
            if (output_has_topology) {
                m_stream_writer.write(
                    reinterpret_cast<const char*>(&parent),
                    sizeof(parent)
                );
                m_stream_writer.write(
                    reinterpret_cast<const char*>(&owner),
                    sizeof(owner)
                );
            }
            if (!m_stream_writer.good()) {
                return false;
            }
        }
        if (!flush_raw_run(ptr)) return false;

        m_streaming_count += batch_count;
        return m_stream_writer.good();
    }

    void PolygonSet::end_streaming() {
        invalidate_density_cache();
        if (m_stream_writer.is_open()) {
            if (!rewrite_polygon_cache_count(m_stream_writer, m_streaming_count)) {
                throw std::runtime_error("PolygonSet: failed finalizing polygon cache header");
            }
            m_stream_writer.flush();
            m_stream_writer.close();
        } else {
            std::fstream ofs(cache_path, std::ios::binary | std::ios::in | std::ios::out);
            if (!rewrite_polygon_cache_count(ofs, m_streaming_count)) {
                throw std::runtime_error("PolygonSet: failed finalizing polygon cache header");
            }
        }
        std::vector<char>().swap(m_stream_write_buffer);
        is_offloaded = true;
        is_streaming = false;
        m_offload_merge_normalized = data.merge_normalized;
        m_offload_merge_sticky_raw = data.merge_sticky_raw;
        data.paths.clear();
        data.paths.shrink_to_fit();
        data.invalidate_topology();
        data.invalidate_source_provenance();
        malloc_trim(0);
    }

    void PolygonSet::ensure_loaded() {
        if (is_offloaded && !is_streaming) {
            reload();
        }
    }

    void PolygonSet::compact_storage() {
        if (is_streaming || is_offloaded || data.paths.empty()) {
            return;
        }
        // Copy everything FIRST and only then free the originals in one
        // sweep: releasing each block as it is copied hands it straight
        // back to the next copy (perfect-fit tcache), reproducing the same
        // scattered layout. Freeing all originals together lets the holes
        // coalesce into trimmable regions. The copies are independent, so
        // they can run across threads; the one-sweep free stays serial in
        // the move-assignment below.
        auto repack = [](Clipper2Lib::Paths64& paths) {
            const size_t n = paths.size();
            Clipper2Lib::Paths64 packed(n);
            #pragma omp parallel for schedule(static) if(n > 65536)
            for (size_t i = 0; i < n; ++i) {
                packed[i] = paths[i];       // exact-size copy
            }
            paths = std::move(packed);      // frees every original block at once
        };
        repack(data.paths);
        if (!data.source_paths.empty()) {
            repack(data.source_paths);
        }
        data.parent_idx.shrink_to_fit();
        data.owner_idx.shrink_to_fit();
        data.source_path_idx.shrink_to_fit();
        data.path_property_set_idx.shrink_to_fit();
    }

    void PolygonSet::resolve_pending_translation_if_needed() {
        if (pending_transform_is_identity_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu)) {
            return;
        }

        if (is_streaming) {
            end_streaming();
        }

        ensure_loaded();

        if (!data.paths.empty()) {
            apply_pending_transform_to_loaded_local(
                data,
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu
            );
            invalidate_density_cache();
        }

        m_pending_scale_value = 1.0L;
        m_pending_cos_value = 1.0L;
        m_pending_sin_value = 0.0L;
        m_pending_tx_dbu = 0.0L;
        m_pending_ty_dbu = 0.0L;
    }

    const davinci::geometry::LayerPolygons& PolygonSet::get_data() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        return data;
    }

    davinci::geometry::LayerGeometryView PolygonSet::geometry_view() {
        // A pending transform makes the cache stale, and resolving one loads
        // the layer anyway, so this runs first and the resident path picks it up.
        resolve_pending_translation_if_needed();

        // Deliberately no ensure_loaded() on this branch: reading the encoded
        // cache is the whole point, and is_offloaded/cache_path are left exactly
        // as they were so the layer stays spilled.
        if (is_offloaded && !is_streaming && !cache_path.empty()) {
            auto packed = davinci::geometry::PackedRings::from_cache_file(cache_path);
            if (packed && packed->ring_count() == m_streaming_count) {
                return davinci::geometry::LayerGeometryView::from_packed(
                    std::move(packed),
                    data.layer_key,
                    m_offload_merge_normalized
                );
            }
        }

        ensure_loaded();
        return davinci::geometry::LayerGeometryView::from_resident(data);
    }

    size_t PolygonSet::size() {
        if (is_offloaded) return m_streaming_count;
        return data.paths.size();
    }

    double PolygonSet::total_area_dbu2() {
        if (!pending_transform_is_identity_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu) &&
            !pending_transform_is_axis_aligned_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value)) {
            resolve_pending_translation_if_needed();
        }

        long double area_sum = 0.0L;

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return 0.0;
            }

            Clipper2Lib::Path64 scratch_path;
            std::vector<long double> abs_areas(header.count, 0.0L);
            std::vector<int32_t> parent_idx(header.count, -1);
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                if (!read_polygon_cache_record(
                        ifs,
                        header,
                        i,
                        scratch_path,
                        &parent,
                        nullptr)) {
                    throw std::runtime_error("Failed to read polygon cache while computing total area");
                }
                abs_areas[i] = std::abs(Clipper2Lib::Area(scratch_path));
                parent_idx[i] = parent;
            }
            area_sum = accumulate_topology_area(abs_areas, parent_idx);
            return static_cast<double>(area_sum);
        }

        ensure_loaded();
        if (!data.paths.empty() && !data.has_valid_topology()) {
            throw std::runtime_error("total_area_dbu2 requires topology metadata for non-empty data");
        }
        std::vector<long double> abs_areas(data.paths.size(), 0.0L);
        for (size_t i = 0; i < data.paths.size(); ++i) {
            abs_areas[i] = std::abs(Clipper2Lib::Area(data.paths[i]));
        }
        area_sum = accumulate_topology_area(abs_areas, data.parent_idx);
        return static_cast<double>(area_sum);
    }

    double PolygonSet::total_perimeter_dbu() {
        if (!pending_transform_is_identity_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu) &&
            !pending_transform_is_axis_aligned_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value)) {
            resolve_pending_translation_if_needed();
        }

        long double perimeter_sum = 0.0L;

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return 0.0;
            }

            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                if (!read_polygon_cache_record(
                        ifs,
                        header,
                        i,
                        scratch_path,
                        nullptr,
                        nullptr)) {
                    throw std::runtime_error("Failed to read polygon cache while computing total perimeter");
                }
                perimeter_sum += davinci::geometry::reference_perimeter_dbu(scratch_path);
            }
            return static_cast<double>(std::llround(perimeter_sum));
        }

        ensure_loaded();
        for (const auto& path : data.paths) {
            perimeter_sum += davinci::geometry::reference_perimeter_dbu(path);
        }
        return static_cast<double>(std::llround(perimeter_sum));
    }

    std::vector<std::string> PolygonSet::owner_property_signatures() {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        std::vector<std::string> signatures(data.paths.size());
        if (data.paths.empty() || !data.has_output_properties()) {
            return signatures;
        }

        std::unordered_map<int32_t, std::string> property_signature_cache;
        property_signature_cache.reserve(data.property_sets.size());

        for (size_t i = 0; i < data.paths.size(); ++i) {
            const int32_t prop_idx = owner_property_set_idx_local(data, i);
            if (prop_idx < 0) {
                continue;
            }
            auto it = property_signature_cache.find(prop_idx);
            if (it == property_signature_cache.end()) {
                it = property_signature_cache
                    .emplace(
                        prop_idx,
                        davinci::geometry::properties::canonical_property_signature(data, prop_idx)
                    )
                    .first;
            }
            signatures[i] = it->second;
        }
        return signatures;
    }

    void PolygonSet::reload() {
        if (!is_offloaded || is_streaming) return;
        invalidate_density_cache();

        std::ifstream ifs(cache_path, std::ios::binary);
        if (!ifs) return;

        const PolygonCacheHeader header = read_polygon_cache_header(ifs);
        if (!header.ok) return;
        m_streaming_count = header.count;
        data.paths.resize(m_streaming_count);
        std::vector<int32_t> parent_idx(m_streaming_count);
        std::vector<int32_t> owner_idx(m_streaming_count);
        Clipper2Lib::Path64 tmp_path;
        for (size_t i = 0; i < m_streaming_count; ++i) {
            int32_t parent = -1;
            int32_t owner = -1;
            if (!read_polygon_cache_record(
                    ifs,
                    header,
                    i,
                    tmp_path,
                    &parent,
                    &owner)) {
                throw std::runtime_error("Failed to read polygon cache in PolygonSet::reload");
            }
            data.paths[i] = std::move(tmp_path);
            parent_idx[i] = parent;
            owner_idx[i] = owner;
        }

        data.parent_idx = std::move(parent_idx);
        data.owner_idx = std::move(owner_idx);
        data.topology_valid = validate_topology_indices(
            data.parent_idx,
            data.owner_idx,
            data.paths.size()
        );
        enforce_topology_invariant_or_throw(data, "PolygonSet::reload");
        data.merge_normalized = m_offload_merge_normalized;
        data.merge_sticky_raw = m_offload_merge_sticky_raw;
        ifs.close();
        release_cache_file();
        is_offloaded = false;
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_edges(int32_t mode) {
        const auto t_to_edges_total = SteadyClock::now();
        auto eset = to_edges_with_polygon_ids(mode);
        malloc_trim(0);
        log_reader_step("extract.to_edges", seconds_since(t_to_edges_total));
        return eset;
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_edges_with_polygon_ids(int32_t mode) {
        return to_edges_with_polygon_ids_impl(mode, true, nullptr);
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_raw_edges_with_polygon_ids(
        int32_t mode, bool* all_manhattan
    ) {
        return to_edges_with_polygon_ids_impl(mode, false, all_manhattan);
    }

}  // namespace davinci::api
