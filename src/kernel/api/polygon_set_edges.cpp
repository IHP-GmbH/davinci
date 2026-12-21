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

    // Edge classification predicate. Each vertex carries a raw turn sign:
    // +1 = left turn (convex on a CCW outer ring), -1 = right turn (concave
    // on a CCW outer ring or any corner on a CW hole), 0 = collinear.
    inline bool edge_mode_keep(int32_t mode, int s_start, int s_end) noexcept {
        switch (mode) {
            case static_cast<int32_t>(EdgeModeValue::All):
                return true;
            case static_cast<int32_t>(EdgeModeValue::Convex):
                return s_start > 0 && s_end > 0;
            case static_cast<int32_t>(EdgeModeValue::Concave):
                return s_start < 0 && s_end < 0;
            case static_cast<int32_t>(EdgeModeValue::Step):
                return (s_start > 0 && s_end < 0) || (s_start < 0 && s_end > 0);
            case static_cast<int32_t>(EdgeModeValue::StepIn):
                return s_start < 0 && s_end > 0;
            case static_cast<int32_t>(EdgeModeValue::StepOut):
                return s_start > 0 && s_end < 0;
            case static_cast<int32_t>(EdgeModeValue::NotConvex):
                return !(s_start > 0 && s_end > 0);
            case static_cast<int32_t>(EdgeModeValue::NotConcave):
                return !(s_start < 0 && s_end < 0);
            case static_cast<int32_t>(EdgeModeValue::NotStep):
                return !((s_start > 0 && s_end < 0) || (s_start < 0 && s_end > 0));
            case static_cast<int32_t>(EdgeModeValue::NotStepIn):
                return !(s_start < 0 && s_end > 0);
            case static_cast<int32_t>(EdgeModeValue::NotStepOut):
                return !(s_start > 0 && s_end < 0);
            default:
                return true;
        }
    }

    template <typename Visitor>
    void visit_extent_ref_bounds_local(const davinci::geometry::LayerPolygons& data,
                                       bool is_offloaded,
                                       bool is_streaming,
                                       size_t streaming_count,
                                       const std::string& cache_path,
                                       Visitor visitor) {
        const bool has_input =
            (is_offloaded && !is_streaming) ? (streaming_count > 0) : (!data.paths.empty());
        if (!has_input) {
            return;
        }

        auto emit_bounds = [&](const ExtentRefBoundsLocal& bounds) {
            if (!bounds.initialized) {
                return;
            }
            visitor(bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y);
        };

        if (is_offloaded && !is_streaming) {
            const size_t path_count = streaming_count;
            std::vector<int32_t> owner_order;
            owner_order.reserve(path_count);
            std::unordered_map<int32_t, ExtentRefBoundsLocal> owner_bounds;
            owner_bounds.reserve(path_count);

            if (!visit_polygon_cache_records(
                    cache_path,
                    [&](size_t path_index,
                        const Clipper2Lib::Point64* points,
                        size_t point_count,
                        int32_t,
                        int32_t owner_idx) {
                        if (!points || point_count == 0) {
                            return;
                        }

                        const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                            owner_idx,
                            path_count,
                            path_index
                        );
                        auto [it, inserted] = owner_bounds.try_emplace(owner);
                        if (inserted) {
                            owner_order.push_back(owner);
                        }
                        accumulate_extent_ref_bounds_local(it->second, points, point_count);
                    })) {
                throw std::runtime_error("extent_refs failed to scan polygon cache");
            }

            for (int32_t owner : owner_order) {
                emit_bounds(owner_bounds.at(owner));
            }
            return;
        }

        const size_t n = data.paths.size();
        if (data.has_valid_topology() && data.owner_idx.size() == n) {
            std::vector<int32_t> owner_order;
            owner_order.reserve(n);
            std::unordered_map<int32_t, ExtentRefBoundsLocal> owner_bounds;
            owner_bounds.reserve(n);

            for (size_t path_index = 0; path_index < n; ++path_index) {
                const auto& path = data.paths[path_index];
                if (path.empty()) {
                    continue;
                }

                const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[path_index],
                    n,
                    path_index
                );
                auto [it, inserted] = owner_bounds.try_emplace(owner);
                if (inserted) {
                    owner_order.push_back(owner);
                }
                accumulate_extent_ref_bounds_local(it->second, path);
            }

            for (int32_t owner : owner_order) {
                emit_bounds(owner_bounds.at(owner));
            }
            return;
        }

        for (const auto& path : data.paths) {
            if (path.empty()) {
                continue;
            }
            ExtentRefBoundsLocal bounds;
            accumulate_extent_ref_bounds_local(bounds, path);
            emit_bounds(bounds);
        }
    }

    std::unique_ptr<davinci::api::EdgeSet> build_angle_filtered_edges_from_polygon_set(
        uint32_t layer_key,
        const davinci::geometry::LayerPolygons& data,
        bool is_offloaded,
        bool is_streaming,
        size_t streaming_count,
        const std::string& cache_path,
        const davinci::api::detail::AngleSelector& selector,
        bool inverse = false
    ) {
        using davinci::api::detail::edge_matches_angle;
        using davinci::api::detail::validate_angle_selector;

        validate_angle_selector(selector);

        const bool has_properties = data.has_output_properties() && !(is_offloaded && !is_streaming);
        auto eset = std::make_unique<davinci::api::EdgeSet>(layer_key, false, has_properties);
        if (has_properties) {
            eset->set_property_sets(data.property_sets);
        }
        const bool has_input =
            (is_offloaded && !is_streaming) ? (streaming_count > 0) : (!data.paths.empty());
        if (!has_input) {
            eset->finalize_writes();
            return eset;
        }

        constexpr size_t kEdgeFlushCount = 262144;
        std::vector<int32_t> coord_buffer;
        std::vector<int32_t> property_id_buffer;
        coord_buffer.reserve(kEdgeFlushCount * 4u);
        if (has_properties) {
            property_id_buffer.reserve(kEdgeFlushCount);
        }

        auto flush_edges = [&]() {
            if (coord_buffer.empty()) return;
            const size_t edge_count = coord_buffer.size() / 4u;
            eset->append_raw_edges(
                coord_buffer.data(),
                edge_count,
                nullptr,
                has_properties ? property_id_buffer.data() : nullptr
            );
            coord_buffer.clear();
            property_id_buffer.clear();
        };

        auto process_points = [&](const Clipper2Lib::Point64* points, size_t n, int32_t property_set_idx) {
            if (!points) return;
            if (n < 2) return;

            for (size_t i = 0; i < n; ++i) {
                const auto& p1 = points[i];
                const auto& p2 = points[(i + 1) % n];
                if (p1.x == p2.x && p1.y == p2.y) {
                    continue;
                }

                const int32_t x1 = static_cast<int32_t>(p1.x);
                const int32_t y1 = static_cast<int32_t>(p1.y);
                const int32_t x2 = static_cast<int32_t>(p2.x);
                const int32_t y2 = static_cast<int32_t>(p2.y);
                const bool matches = edge_matches_angle(x1, y1, x2, y2, selector);
                if (matches == inverse) {
                    continue;
                }

                coord_buffer.push_back(x1);
                coord_buffer.push_back(y1);
                coord_buffer.push_back(x2);
                coord_buffer.push_back(y2);
                if (has_properties) {
                    property_id_buffer.push_back(property_set_idx);
                }
            }

            if ((coord_buffer.size() / 4u) >= kEdgeFlushCount) {
                flush_edges();
            }
        };

        auto process_path = [&](const Clipper2Lib::Path64& path, int32_t property_set_idx) {
            process_points(path.data(), path.size(), property_set_idx);
        };

        if (is_offloaded && !is_streaming) {
            (void)visit_polygon_cache_records(
                cache_path,
                [&](const Clipper2Lib::Point64* points, size_t point_count, int32_t, int32_t) {
                    process_points(points, point_count, -1);
                }
            );
        } else {
            const size_t n_paths = data.paths.size();
            const bool can_use_topology = has_properties &&
                                          data.has_valid_topology() &&
                                          data.owner_idx.size() == n_paths;
            auto property_set_for_path = [&](size_t path_index) -> int32_t {
                if (!has_properties) {
                    return -1;
                }
                size_t owner_idx = path_index;
                if (can_use_topology) {
                    const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                        data.owner_idx[path_index],
                        n_paths,
                        path_index
                    );
                    if (owner >= 0) {
                        owner_idx = static_cast<size_t>(owner);
                    }
                }
                if (owner_idx < data.path_property_set_idx.size()) {
                    return data.path_property_set_idx[owner_idx];
                }
                return -1;
            };

            const bool can_use_source_paths = !data.source_path_idx.empty() &&
                                              !data.source_paths.empty() &&
                                              data.has_valid_source_provenance();
            if (can_use_source_paths) {
                std::vector<uint8_t> emitted_source_indices(data.source_paths.size(), 0);
                for (size_t i = 0; i < n_paths; ++i) {
                    int32_t source_idx = -1;
                    if (i < data.source_path_idx.size()) {
                        source_idx = data.source_path_idx[i];
                    }
                    if (source_idx >= 0 &&
                        static_cast<size_t>(source_idx) < data.source_paths.size()) {
                        const size_t source_path_idx = static_cast<size_t>(source_idx);
                        const auto& source_path = data.source_paths[source_path_idx];
                        if (emitted_source_indices[source_path_idx] == 0) {
                            emitted_source_indices[source_path_idx] = 1;
                            process_path(source_path, property_set_for_path(i));
                        }
                        continue;
                    }
                    process_path(data.paths[i], property_set_for_path(i));
                }
            } else {
                for (size_t i = 0; i < n_paths; ++i) {
                    process_path(data.paths[i], property_set_for_path(i));
                }
            }
        }

        flush_edges();
        eset->finalize_writes();
        malloc_trim(0);
        return eset;
    }

}  // namespace

}  // namespace polygon_set_detail

namespace davinci::api {

    std::unique_ptr<EdgeSet> PolygonSet::to_edges_with_polygon_ids_impl(
        int32_t mode, bool normalize_merge, bool* all_manhattan
    ) {
        if (!is_valid_edge_mode(mode)) {
            throw std::runtime_error("to_edges received an unknown edge mode value");
        }
        const bool filtered = (mode != static_cast<int32_t>(EdgeModeValue::All));
        resolve_pending_translation_if_needed();
        if (all_manhattan != nullptr) {
            *all_manhattan = true;
        }

        //  default merged semantics apply when polygons are turned
        // into edges for geometry checks. Keep explicitly raw layers and
        // property-bearing layers untouched because their owners are observable.
        const bool has_offloaded_storage = is_offloaded && !is_streaming;
        const bool merge_normalized = has_offloaded_storage
            ? m_offload_merge_normalized
            : data.merge_normalized;
        const bool merge_sticky_raw = has_offloaded_storage
            ? m_offload_merge_sticky_raw
            : data.merge_sticky_raw;
        if (normalize_merge && !merge_normalized && !merge_sticky_raw &&
            !data.has_output_properties()) {
            ensure_loaded();
            ensure_merge_normalized();
        }

        const bool has_properties = data.has_output_properties() && !(is_offloaded && !is_streaming);
        auto eset = std::make_unique<EdgeSet>(data.layer_key, true, has_properties);
        if (has_properties) {
            eset->set_property_sets(data.property_sets);
        }

        constexpr size_t kEdgeFlushCount = 131072;
        std::vector<int32_t> coord_buffer;
        std::vector<int32_t> polygon_id_buffer;
        std::vector<int32_t> property_id_buffer;
        coord_buffer.reserve(kEdgeFlushCount * 4u);
        polygon_id_buffer.reserve(kEdgeFlushCount);
        if (has_properties) {
            property_id_buffer.reserve(kEdgeFlushCount);
        }

        auto flush_edges = [&]() {
            if (polygon_id_buffer.empty()) return;
            eset->append_raw_edges(
                coord_buffer.data(),
                polygon_id_buffer.size(),
                polygon_id_buffer.data(),
                has_properties ? property_id_buffer.data() : nullptr
            );
            coord_buffer.clear();
            polygon_id_buffer.clear();
            property_id_buffer.clear();
        };

        std::vector<int8_t> signs_scratch;
        auto process_path = [&](const Clipper2Lib::Point64* points,
                                size_t n,
                                int32_t polygon_id,
                                int32_t property_set_idx) {
            if (!points || n < 2) return;

            if (all_manhattan != nullptr && *all_manhattan) {
                for (size_t i = 0; i < n; ++i) {
                    const auto& p1 = points[i];
                    const auto& p2 = points[(i + 1u) % n];
                    if (p1.x != p2.x && p1.y != p2.y) {
                        *all_manhattan = false;
                        break;
                    }
                }
            }

            if (filtered) {
                if (n < 3u) return;

                // Walk past coincident neighbors when picking prev/next so that
                // duplicate vertices (e.g. an unclosed closing-vertex preserved
                // by ingest) inherit the geometric corner sign instead of being
                // forced to 0.
                signs_scratch.resize(n);
                auto same_pt = [&](size_t a, size_t b) {
                    return points[a].x == points[b].x && points[a].y == points[b].y;
                };
                for (size_t i = 0; i < n; ++i) {
                    size_t p = (i + n - 1u) % n;
                    size_t q = (i + 1u) % n;
                    while (p != i && same_pt(p, i)) p = (p + n - 1u) % n;
                    while (q != i && same_pt(q, i)) q = (q + 1u) % n;
                    if (p == i || q == i) {
                        signs_scratch[i] = 0;
                    } else {
                        signs_scratch[i] = turn_sign(points[p], points[i], points[q]);
                    }
                }

                for (size_t i = 0; i < n; ++i) {
                    const auto& p1 = points[i];
                    const size_t j = (i + 1u) % n;
                    const auto& p2 = points[j];

                    if (p1.x == p2.x && p1.y == p2.y) continue;
                    if (!edge_mode_keep(mode, signs_scratch[i], signs_scratch[j])) continue;

                    coord_buffer.push_back(static_cast<int32_t>(p1.x));
                    coord_buffer.push_back(static_cast<int32_t>(p1.y));
                    coord_buffer.push_back(static_cast<int32_t>(p2.x));
                    coord_buffer.push_back(static_cast<int32_t>(p2.y));
                    polygon_id_buffer.push_back(polygon_id);
                    if (has_properties) {
                        property_id_buffer.push_back(property_set_idx);
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const auto& p1 = points[i];
                    const auto& p2 = points[(i + 1) % n];

                    if (p1.x != p2.x || p1.y != p2.y) {
                        coord_buffer.push_back(static_cast<int32_t>(p1.x));
                        coord_buffer.push_back(static_cast<int32_t>(p1.y));
                        coord_buffer.push_back(static_cast<int32_t>(p2.x));
                        coord_buffer.push_back(static_cast<int32_t>(p2.y));
                        polygon_id_buffer.push_back(polygon_id);
                        if (has_properties) {
                            property_id_buffer.push_back(property_set_idx);
                        }
                    }
                }
            }

            if (polygon_id_buffer.size() >= kEdgeFlushCount) {
                flush_edges();
            }
        };

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs;
            std::vector<char> read_buffer(kPolygonStreamBufferBytes);
            ifs.rdbuf()->pubsetbuf(
                read_buffer.data(),
                static_cast<std::streamsize>(read_buffer.size())
            );
            ifs.open(cache_path, std::ios::binary);
            if (!ifs) {
                return eset;
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return eset;
            }

            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, nullptr, &owner)) {
                    throw std::runtime_error("to_edges failed to read offloaded polygon cache");
                }
                const int32_t body_id = davinci::geometry::topology::normalize_owner_index(
                    owner,
                    header.count,
                    i
                );
                process_path(scratch_path.data(), scratch_path.size(), body_id, -1);
            }

            flush_edges();
            eset->finalize_writes();

            malloc_trim(0);
            return eset;
        }

        const size_t n_paths = data.paths.size();
        if (n_paths == 0) {
            return eset;
        }

        const bool can_use_topology = data.has_valid_topology() &&
                                      data.owner_idx.size() == n_paths;
        auto body_id_for_path = [&](size_t path_index) -> int32_t {
            if (can_use_topology) {
                return davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[path_index],
                    n_paths,
                    path_index
                );
            }
            return static_cast<int32_t>(path_index);
        };
        auto property_set_for_body = [&](int32_t body_id) -> int32_t {
            if (has_properties && body_id >= 0 &&
                static_cast<size_t>(body_id) < data.path_property_set_idx.size()) {
                return data.path_property_set_idx[static_cast<size_t>(body_id)];
            }
            return -1;
        };

        const bool can_use_source_paths = !data.source_path_idx.empty() &&
                                          !data.source_paths.empty() &&
                                          data.has_valid_source_provenance();
        if (can_use_source_paths) {
            std::vector<uint8_t> emitted_source_indices(data.source_paths.size(), 0);
            for (size_t i = 0; i < n_paths; ++i) {
                const int32_t body_id = body_id_for_path(i);
                const int32_t property_set_idx = property_set_for_body(body_id);
                int32_t source_idx = -1;
                if (i < data.source_path_idx.size()) {
                    source_idx = data.source_path_idx[i];
                }
                if (source_idx >= 0 &&
                    static_cast<size_t>(source_idx) < data.source_paths.size()) {
                    const size_t source_path_idx = static_cast<size_t>(source_idx);
                    const auto& source_path = data.source_paths[source_path_idx];
                    if (emitted_source_indices[source_path_idx] == 0) {
                        emitted_source_indices[source_path_idx] = 1;
                        process_path(source_path.data(), source_path.size(), body_id, property_set_idx);
                    }
                    continue;
                }
                process_path(data.paths[i].data(), data.paths[i].size(), body_id, property_set_idx);
            }
        } else {
            for (size_t i = 0; i < n_paths; ++i) {
                const int32_t body_id = body_id_for_path(i);
                const int32_t property_set_idx = property_set_for_body(body_id);
                process_path(data.paths[i].data(), data.paths[i].size(), body_id, property_set_idx);
            }
        }

        flush_edges();
        eset->finalize_writes();

        malloc_trim(0);
        return eset;
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_angle_range(double min_val, double max_val, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        // The reference's polygon window is HALF-OPEN, [min, max): a right
        // angle is outside (0, 90) and (90, 90) alike, and a bound below zero
        // is a constant side, not a refusal.
        options.min_angle_deg = std::max(min_val, 0.0);
        options.max_angle_deg = std::max(max_val, 0.0);
        options.absolute = absolute;
        options.negative = false;
        options.interior_angle_mode = true;
        options.half_open_max = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_angle_value(double value, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = value;
        options.max_angle_deg = value;
        options.absolute = absolute;
        options.negative = false;
        options.interior_angle_mode = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::with_angle_preset(int32_t preset) {
        resolve_pending_translation_if_needed();
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Preset;

        if (preset == static_cast<int32_t>(detail::AnglePreset::Ortho)) {
            selector.preset = detail::AnglePreset::Ortho;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::Diagonal)) {
            selector.preset = detail::AnglePreset::Diagonal;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::DiagonalOnly)) {
            selector.preset = detail::AnglePreset::DiagonalOnly;
        } else {
            throw std::runtime_error("with_angle expects a valid preset");
        }

        return build_angle_filtered_edges_from_polygon_set(
            data.layer_key,
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            selector,
            false
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_angle_range(double min_val, double max_val, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = std::max(min_val, 0.0);
        options.max_angle_deg = std::max(max_val, 0.0);
        options.absolute = absolute;
        options.negative = true;
        options.interior_angle_mode = true;
        options.half_open_max = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_angle_value(double value, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = value;
        options.max_angle_deg = value;
        options.absolute = absolute;
        options.negative = true;
        options.interior_angle_mode = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::without_angle_preset(int32_t preset) {
        resolve_pending_translation_if_needed();
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Preset;

        if (preset == static_cast<int32_t>(detail::AnglePreset::Ortho)) {
            selector.preset = detail::AnglePreset::Ortho;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::Diagonal)) {
            selector.preset = detail::AnglePreset::Diagonal;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::DiagonalOnly)) {
            selector.preset = detail::AnglePreset::DiagonalOnly;
        } else {
            throw std::runtime_error("without_angle expects a valid preset");
        }

        return build_angle_filtered_edges_from_polygon_set(
            data.layer_key,
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            selector,
            true
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::corners_as_boxes(double min_angle_deg,
                                                             double max_angle_deg,
                                                             bool absolute,
                                                             bool negative) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = min_angle_deg;
        options.max_angle_deg = max_angle_deg;
        options.absolute = absolute;
        options.negative = negative;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::corners_as_dots(double min_angle_deg,
                                                         double max_angle_deg,
                                                         bool absolute,
                                                         bool negative) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = min_angle_deg;
        options.max_angle_deg = max_angle_deg;
        options.absolute = absolute;
        options.negative = negative;

        return davinci::operations::build_corner_dots(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> PolygonSet::corners_as_edge_pairs(
        double min_angle_deg,
        double max_angle_deg,
        bool absolute,
        bool negative
    ) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = min_angle_deg;
        options.max_angle_deg = max_angle_deg;
        options.absolute = absolute;
        options.negative = negative;

        return davinci::operations::build_corner_edge_pairs(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::middle_as_boxes() {
        resolve_pending_translation_if_needed();
        return davinci::operations::build_middle_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::middle_as_dots() {
        resolve_pending_translation_if_needed();
        return davinci::operations::build_middle_dots(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::extent_refs_as_boxes(double fx1,
                                                                 double fy1,
                                                                 double fx2,
                                                                 double fy2) {
        resolve_pending_translation_if_needed();

        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->begin_streaming();

        constexpr size_t kExtentRefBatchSize = 4096;
        const bool expand_degenerate_refs =
            extent_ref_request_is_degenerate_local(fx1, fy1, fx2, fy2);
        Clipper2Lib::Paths64 batch_paths;
        batch_paths.reserve(kExtentRefBatchSize);

        auto flush_batch = [&]() {
            if (batch_paths.empty()) {
                return;
            }
            out->append_paths(batch_paths, nullptr, nullptr);
            batch_paths.clear();
        };

        visit_extent_ref_bounds_local(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            [&](int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
                int64_t x1 = extent_ref_coord_local(min_x, max_x, fx1, "x coordinate");
                int64_t y1 = extent_ref_coord_local(min_y, max_y, fy1, "y coordinate");
                int64_t x2 = extent_ref_coord_local(min_x, max_x, fx2, "x coordinate");
                int64_t y2 = extent_ref_coord_local(min_y, max_y, fy2, "y coordinate");

                int64_t box_min_x = std::min<int64_t>(x1, x2);
                int64_t box_max_x = std::max<int64_t>(x1, x2);
                int64_t box_min_y = std::min<int64_t>(y1, y2);
                int64_t box_max_y = std::max<int64_t>(y1, y2);

                if (expand_degenerate_refs &&
                    (box_min_x == box_max_x || box_min_y == box_max_y)) {
                    box_min_x = extent_min_coord_local(box_min_x, 1.0);
                    box_min_y = extent_min_coord_local(box_min_y, 1.0);
                    box_max_x = extent_max_coord_local(box_max_x, 1.0);
                    box_max_y = extent_max_coord_local(box_max_y, 1.0);
                }

                batch_paths.push_back(
                    make_extent_box_path_local(box_min_x, box_min_y, box_max_x, box_max_y)
                );

                if (batch_paths.size() >= kExtentRefBatchSize) {
                    flush_batch();
                }
            }
        );

        flush_batch();
        out->end_streaming();
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<EdgeSet> PolygonSet::extent_refs_as_edges(double fx1,
                                                              double fy1,
                                                              double fx2,
                                                              double fy2) {
        resolve_pending_translation_if_needed();

        auto out = std::make_unique<EdgeSet>(data.layer_key);

        constexpr size_t kExtentRefChunkEdges = 262144;
        std::vector<int32_t> coord_buffer;
        coord_buffer.reserve(kExtentRefChunkEdges * 4u);

        auto flush_edges = [&]() {
            if (coord_buffer.empty()) {
                return;
            }
            out->append_raw_edges(coord_buffer.data(), coord_buffer.size() / 4u, nullptr);
            coord_buffer.clear();
        };

        visit_extent_ref_bounds_local(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            [&](int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
                int64_t x1 = extent_ref_coord_local(min_x, max_x, fx1, "x coordinate");
                int64_t y1 = extent_ref_coord_local(min_y, max_y, fy1, "y coordinate");
                int64_t x2 = extent_ref_coord_local(min_x, max_x, fx2, "x coordinate");
                int64_t y2 = extent_ref_coord_local(min_y, max_y, fy2, "y coordinate");

                coord_buffer.push_back(clamp_i64_to_i32(x1));
                coord_buffer.push_back(clamp_i64_to_i32(y1));
                coord_buffer.push_back(clamp_i64_to_i32(x2));
                coord_buffer.push_back(clamp_i64_to_i32(y2));

                if ((coord_buffer.size() / 4u) >= kExtentRefChunkEdges) {
                    flush_edges();
                }
            }
        );

        flush_edges();
        out->finalize_writes();
        return out;
    }


    std::unique_ptr<PolygonSet> PolygonSet::with_holes(int64_t min_count, int64_t max_count) {
        resolve_pending_translation_if_needed();
        if (min_count < 0 || max_count < 0) {
            throw std::runtime_error("with_holes expects non-negative counts");
        }
        if (max_count < min_count) {
            throw std::runtime_error("with_holes expects min_count <= max_count");
        }

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building hole filter metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("with_holes requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_hole_selection_maps(
                parent_idx,
                owner_idx,
                min_count,
                max_count
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying hole filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying hole filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("with_holes requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_with_holes(data, min_count, max_count);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_holes(int64_t min_count, int64_t max_count) {
        resolve_pending_translation_if_needed();
        if (min_count < 0 || max_count < 0) {
            throw std::runtime_error("without_holes expects non-negative counts");
        }
        if (max_count < min_count) {
            throw std::runtime_error("without_holes expects min_count <= max_count");
        }

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building without_holes metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("without_holes requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_without_hole_selection_maps(
                parent_idx,
                owner_idx,
                min_count,
                max_count
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying without_holes filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying without_holes filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("without_holes requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_without_holes(data, min_count, max_count);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::holes() {
        resolve_pending_translation_if_needed();
        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building holes metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("holes requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_holes_selection_maps(
                parent_idx,
                owner_idx
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying holes filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying holes filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("holes requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_holes(data);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::hulls() {
        resolve_pending_translation_if_needed();
        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building hulls metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("hulls requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_hulls_selection_maps(
                parent_idx,
                owner_idx
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying hulls filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying hulls filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("hulls requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_hulls(data);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::rectilinear() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::RectilinearFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::non_rectilinear() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::NonRectilinearFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::rectangles() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::RectangleFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::non_rectangles() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::NonRectangleFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::squares() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::SquareFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::non_squares() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::NonSquareFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_area(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        if (max_val < min_val) {
            throw std::runtime_error("with_area expects min_val <= max_val");
        }
        ensure_loaded();
        
        davinci::filtering::filters::AreaFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val};
        filter.configure(data.layer_key, cond);
        
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_area(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_area",
            false,
            [](size_t owner_idx,
               const std::vector<long double>& owner_areas,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>&) {
                // the reference's integer area, as with_area reads it
                return static_cast<double>(std::floor(std::abs(owner_areas[owner_idx])));
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::area(double min_val, double max_val) {
        return with_area(min_val, max_val);
    }

}  // namespace davinci::api
