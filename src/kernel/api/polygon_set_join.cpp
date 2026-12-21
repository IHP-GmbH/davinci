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

    void append_layer_copy_with_shift(
        davinci::geometry::LayerPolygons& dst,
        const davinci::geometry::LayerPolygons& src) {
        if (src.paths.empty()) {
            return;
        }
        if (!src.has_valid_topology()) {
            throw std::runtime_error("join requires topology metadata for non-empty polygon input");
        }

        const size_t src_count = src.paths.size();
        if (dst.paths.empty()) {
            dst.paths = src.paths;
            dst.parent_idx = src.parent_idx;
            dst.owner_idx = src.owner_idx;
            dst.topology_valid = true;
            davinci::geometry::properties::append_copied_path_properties(
                dst,
                src,
                0,
                "join"
            );
            return;
        }

        const size_t begin = dst.paths.size();
        const int32_t base = static_cast<int32_t>(begin);
        dst.paths.reserve(dst.paths.size() + src_count);
        dst.parent_idx.reserve(dst.parent_idx.size() + src_count);
        dst.owner_idx.reserve(dst.owner_idx.size() + src_count);

        dst.paths.insert(dst.paths.end(), src.paths.begin(), src.paths.end());

        const size_t parent_offset = dst.parent_idx.size();
        const size_t owner_offset = dst.owner_idx.size();
        dst.parent_idx.resize(parent_offset + src_count);
        dst.owner_idx.resize(owner_offset + src_count);

        int32_t* dst_parent = dst.parent_idx.data() + parent_offset;
        int32_t* dst_owner = dst.owner_idx.data() + owner_offset;
        const int32_t* src_parent = src.parent_idx.data();
        const int32_t* src_owner = src.owner_idx.data();
        for (size_t i = 0; i < src_count; ++i) {
            dst_parent[i] = shift_topology_index(src_parent[i], base);
            dst_owner[i] = shift_topology_index(src_owner[i], base);
        }
        dst.topology_valid = true;
        davinci::geometry::properties::append_copied_path_properties(
            dst,
            src,
            begin,
            "join"
        );
    }

namespace {

    // append_layer_copy_with_shift for an operand the caller releases next:
    // the same paths in the same order, with the same shifted topology and
    // properties, but each path's vertices MOVED out of `src` rather than
    // copied. `src` keeps its path count (its paths left empty) so the
    // property pass reads it as the copy does; the caller forgets it at once.
    // Memory: one path header per path in `dst`, no vertex copied -- a join
    // of operands made for it holds the geometry once instead of twice.
    void append_layer_moved_with_shift(
        davinci::geometry::LayerPolygons& dst,
        davinci::geometry::LayerPolygons& src) {
        if (src.paths.empty()) {
            return;
        }
        if (!src.has_valid_topology()) {
            throw std::runtime_error("join requires topology metadata for non-empty polygon input");
        }
        const size_t src_count = src.paths.size();
        const size_t begin = dst.paths.size();
        const int32_t base = static_cast<int32_t>(begin);
        dst.paths.insert(dst.paths.end(),
                         std::make_move_iterator(src.paths.begin()),
                         std::make_move_iterator(src.paths.end()));
        dst.parent_idx.reserve(dst.parent_idx.size() + src_count);
        dst.owner_idx.reserve(dst.owner_idx.size() + src_count);
        for (size_t i = 0; i < src_count; ++i) {
            dst.parent_idx.push_back(shift_topology_index(src.parent_idx[i], base));
            dst.owner_idx.push_back(shift_topology_index(src.owner_idx[i], base));
        }
        dst.topology_valid = true;
        davinci::geometry::properties::append_copied_path_properties(
            dst,
            src,
            begin,
            "join"
        );
    }

}  // namespace

}  // namespace polygon_set_detail

namespace davinci::api {

    std::unique_ptr<PolygonSet> PolygonSet::join_many(
        const std::vector<PolygonSet*>& others,
        bool consume_inputs
    ) {
        std::vector<PolygonSet*> inputs;
        inputs.reserve(others.size() + 1u);
        inputs.push_back(this);
        for (PolygonSet* other : others) {
            if (other != nullptr) {
                inputs.push_back(other);
            }
        }

        auto stored_path_count = [](const PolygonSet& polygons) -> size_t {
            if (polygons.is_offloaded || polygons.is_streaming) {
                return polygons.m_streaming_count;
            }
            return polygons.data.paths.size();
        };
        auto is_sticky_raw = [](const PolygonSet& polygons) -> bool {
            if (polygons.is_offloaded && !polygons.is_streaming) {
                return polygons.m_offload_merge_sticky_raw;
            }
            return polygons.data.merge_sticky_raw;
        };

        std::vector<PolygonSet*> nonempty;
        nonempty.reserve(inputs.size());
        for (PolygonSet* input : inputs) {
            input->resolve_pending_translation_if_needed();
            if (stored_path_count(*input) != 0u) {
                nonempty.push_back(input);
            }
        }

        // Match repeated join identity behavior: empty operands do not carry
        // raw/normalized state into the result, and the first non-empty input
        // determines the layer key. With zero or one non-empty input, joining
        // is just a duplicate rather than a derived concatenation.
        // Degenerate folds still owe the caller the consume contract: every
        // operand is released, so nothing is left half-consumed.
        auto consume_all = [&inputs, consume_inputs]() {
            if (!consume_inputs) {
                return;
            }
            for (PolygonSet* input : inputs) {
                input->forget();
            }
        };

        if (nonempty.empty()) {
            auto result = dup();
            consume_all();
            return result;
        }
        if (nonempty.size() == 1u) {
            auto result = nonempty.front()->dup();
            consume_all();
            return result;
        }

        constexpr size_t kMaxTopologyPaths =
            static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1u;
        size_t total_paths = 0u;
        bool any_offloaded = false;
        bool joined_sticky_raw = false;
        for (PolygonSet* input : nonempty) {
            const size_t count = stored_path_count(*input);
            if (count > kMaxTopologyPaths - total_paths) {
                throw std::runtime_error(
                    "join_many result exceeds polygon topology index range");
            }
            total_paths += count;
            any_offloaded = any_offloaded ||
                (input->is_offloaded && !input->is_streaming);
            joined_sticky_raw = joined_sticky_raw || is_sticky_raw(*input);
        }

        const uint32_t result_layer_key = nonempty.front()->data.layer_key;
        // Consume an operand after its last occurrence without searching the
        // remaining operand list for every part of a row-wise operation.
        std::unordered_map<PolygonSet*, size_t> remaining;
        if (consume_inputs) {
            remaining.reserve(nonempty.size());
            for (auto* input : nonempty) ++remaining[input];
        }
        if (!any_offloaded) {
            davinci::geometry::LayerPolygons result_layer;
            result_layer.layer_key = result_layer_key;
            result_layer.paths.reserve(total_paths);
            result_layer.parent_idx.reserve(total_paths);
            result_layer.owner_idx.reserve(total_paths);

            for (size_t i = 0; i < nonempty.size(); ++i) {
                PolygonSet* input = nonempty[i];
                input->ensure_loaded();
                // A consumed operand listed only here has its paths MOVED in
                // and is released at once, so the geometry is never held
                // twice; one listed again later is copied, and released only
                // after its last copy.
                const bool used_again = consume_inputs && --remaining[input] != 0;
                if (consume_inputs && !used_again) {
                    append_layer_moved_with_shift(result_layer, input->data);
                    input->forget();
                } else {
                    append_layer_copy_with_shift(result_layer, input->data);
                }
            }
            davinci::geometry::probe_layer_memory("join_many.result", result_layer);

            result_layer.merge_normalized = false;
            result_layer.merge_sticky_raw = joined_sticky_raw;
            auto result = std::make_unique<PolygonSet>(std::move(result_layer));
            result->set_derived_layer(true);
            result->m_offload_merge_normalized = false;
            result->m_offload_merge_sticky_raw = joined_sticky_raw;
            return result;
        }

        auto result = std::make_unique<PolygonSet>(result_layer_key);
        result->set_derived_layer(true);
        result->begin_streaming();
        for (size_t i = 0; i < nonempty.size(); ++i) {
            PolygonSet* input = nonempty[i];
            input->append_join_operand_to(*result);
            if (consume_inputs) {
                const bool used_again = --remaining[input] != 0;
                if (!used_again) {
                    input->forget();
                }
            }
        }
        result->end_streaming();

        result->data.merge_normalized = false;
        result->data.merge_sticky_raw = joined_sticky_raw;
        result->m_offload_merge_normalized = false;
        result->m_offload_merge_sticky_raw = joined_sticky_raw;
        return result;
    }

    std::unique_ptr<PolygonSet> PolygonSet::distance_bbox_candidates(
        EdgeSet& partner_edges,
        int64_t distance_dbu
    ) {
        resolve_pending_translation_if_needed();

        // A partially written stream is not a stable polygon set. This state
        // is internal today, but treating it as "cannot reduce" prevents a
        // future caller from silently pruning it to an empty result.
        if (is_streaming) {
            return nullptr;
        }

        const bool source_offloaded = is_offloaded;
        const size_t input_count = source_offloaded
            ? m_streaming_count
            : data.paths.size();
        const bool debug_timing =
            debug_flag_enabled_local("DAVINCI_SEPARATION_DEBUG") ||
            debug_flag_enabled_local("DAVINCI_DEBUG");
        double index_seconds = 0.0;
        double mark_seconds = 0.0;
        double remap_seconds = 0.0;
        double copy_seconds = 0.0;

        auto log_timing = [&](const char* result) {
            if (!debug_timing) return;
            std::cout
                << "[SEPARATION-DEBUG][bbox_prefilter.native] storage="
                << (source_offloaded ? "offloaded" : "memory")
                << " index=" << index_seconds
                << " mark=" << mark_seconds
                << " remap=" << remap_seconds
                << " copy=" << copy_seconds
                << " result=" << result
                << std::endl;
        };

        auto empty_result = [&]() {
            auto result = std::make_unique<PolygonSet>(data.layer_key);
            result->set_derived_layer(true);
            return result;
        };

        if (input_count == 0u || partner_edges.size() == 0u) {
            log_timing("empty");
            return empty_result();
        }
        const bool source_merge_normalized = is_merge_normalized();

        // Properties and explicit raw mode expose input owner identity. The
        // distance prefilter is intentionally limited to ordinary merged
        // semantics, where reducing the union input is unobservable.
        if (has_output_properties() || is_merge_sticky_raw()) {
            log_timing("unsupported");
            return nullptr;
        }
        // Every public in-memory construction path establishes topology, but
        // pruning rings independently would be unsound if that invariant were
        // ever violated by a future internal caller.
        if (!source_offloaded && !data.has_valid_topology()) {
            log_timing("invalid-topology");
            return nullptr;
        }

        const auto index_started = SteadyClock::now();
        EdgeSpatialIndex partner_index;
        partner_index.build(partner_edges);
        index_seconds = seconds_since(index_started);
        if (partner_index.grid.empty()) {
            log_timing("empty");
            return empty_result();
        }

        const int64_t expansion = std::max<int64_t>(0, distance_dbu);
        // One byte per input path is bounded even for very large streamed
        // joins. Selection is per owner, so a polygon body and every one of
        // its holes survive or disappear together. This preserves grouping,
        // intra-body shielding, and union-boundary context for the eventual
        // merged distance check.
        std::vector<uint8_t> selected_owner(input_count, uint8_t{0});

        auto owner_for = [&](size_t path_index, int32_t owner_idx) -> size_t {
            const int32_t owner =
                davinci::geometry::topology::normalize_owner_index(
                    owner_idx, input_count, path_index);
            return owner >= 0 ? static_cast<size_t>(owner) : path_index;
        };

        auto bbox_can_reach_partner = [&](const Clipper2Lib::Point64* points,
                                          size_t point_count) -> bool {
            if (!points || point_count < 2u) return false;
            int64_t min_x = points[0].x;
            int64_t min_y = points[0].y;
            int64_t max_x = points[0].x;
            int64_t max_y = points[0].y;
            for (size_t i = 1; i < point_count; ++i) {
                min_x = std::min(min_x, points[i].x);
                min_y = std::min(min_y, points[i].y);
                max_x = std::max(max_x, points[i].x);
                max_y = std::max(max_y, points[i].y);
            }

            const BBox64 query{
                expand_bbox_low(min_x, expansion),
                expand_bbox_low(min_y, expansion),
                expand_bbox_high(max_x, expansion),
                expand_bbox_high(max_y, expansion),
                true,
            };
            bool found = false;
            partner_index.grid_walk(query, [&](size_t cell) {
                if (found) return;
                const uint32_t begin = partner_index.grid.offsets[cell];
                const uint32_t end = partner_index.grid.offsets[cell + 1u];
                for (uint32_t i = begin; i < end; ++i) {
                    const int32_t candidate = partner_index.grid.entries[i];
                    if (candidate < 0) continue;
                    const size_t segment_index = static_cast<size_t>(candidate);
                    if (segment_index >= partner_index.segments.size()) continue;
                    if (segment_bbox_overlaps(
                            partner_index.segments[segment_index], query)) {
                        found = true;
                        break;
                    }
                }
            });
            return found;
        };

        auto mark_candidate = [&](size_t path_index,
                                  const Clipper2Lib::Point64* points,
                                  size_t point_count,
                                  int32_t owner_idx) {
            const size_t owner = owner_for(path_index, owner_idx);
            if (owner < selected_owner.size() &&
                bbox_can_reach_partner(points, point_count)) {
                selected_owner[owner] = uint8_t{1};
            }
        };

        const auto mark_started = SteadyClock::now();
        if (source_offloaded) {
            std::ifstream scan(cache_path, std::ios::binary);
            if (!scan || !davinci::io::visit_polygon_cache_records_stream(
                    scan,
                    [&](size_t path_index,
                        const Clipper2Lib::Point64* points,
                        size_t point_count,
                        int32_t,
                        int32_t owner_idx) {
                        mark_candidate(
                            path_index, points, point_count, owner_idx);
                    })) {
                throw std::runtime_error(
                    "distance bbox prefilter failed to scan polygon cache");
            }
        } else {
            ensure_loaded();
            const bool topology_valid = data.has_valid_topology() &&
                                        data.owner_idx.size() == data.paths.size();
            for (size_t i = 0; i < data.paths.size(); ++i) {
                const int32_t owner = topology_valid
                    ? data.owner_idx[i]
                    : static_cast<int32_t>(i);
                mark_candidate(
                    i, data.paths[i].data(), data.paths[i].size(), owner);
            }
        }
        mark_seconds = seconds_since(mark_started);

        std::vector<uint8_t> keep;
        std::vector<int32_t> old_to_new;
        if (source_offloaded) {
            old_to_new.assign(input_count, int32_t{-1});
        } else {
            keep.assign(input_count, uint8_t{0});
        }
        size_t output_count = 0u;

        auto assign_candidate_index = [&](size_t path_index,
                                          int32_t owner_idx) {
            const size_t owner = owner_for(path_index, owner_idx);
            if (owner >= selected_owner.size() || !selected_owner[owner]) {
                return;
            }
            if (source_offloaded) {
                if (output_count >
                    static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                    throw std::runtime_error(
                        "distance bbox prefilter output exceeds topology range");
                }
                old_to_new[path_index] = static_cast<int32_t>(output_count);
            } else {
                keep[path_index] = uint8_t{1};
            }
            ++output_count;
        };

        const auto remap_started = SteadyClock::now();
        if (source_offloaded) {
            std::ifstream scan(cache_path, std::ios::binary);
            if (!scan || !davinci::io::visit_polygon_cache_records_stream(
                    scan,
                    [&](size_t path_index,
                        const Clipper2Lib::Point64*,
                        size_t,
                        int32_t,
                        int32_t owner_idx) {
                        assign_candidate_index(path_index, owner_idx);
                    })) {
                throw std::runtime_error(
                    "distance bbox prefilter failed to index candidates");
            }
        } else {
            const bool topology_valid = data.has_valid_topology() &&
                                        data.owner_idx.size() == data.paths.size();
            for (size_t i = 0; i < data.paths.size(); ++i) {
                assign_candidate_index(
                    i,
                    topology_valid
                        ? data.owner_idx[i]
                        : static_cast<int32_t>(i));
            }
        }
        remap_seconds = seconds_since(remap_started);

        if (output_count == 0u) {
            log_timing("empty");
            return empty_result();
        }
        if (output_count == input_count) {
            log_timing("unchanged");
            return nullptr;
        }
        if (!source_offloaded) {
            auto result = select_by_mask(keep);
            // A subset of disjoint merged owner groups remains merged. Keep
            // this flag so downstream edge extraction does not merge again.
            result->data.merge_normalized = source_merge_normalized;
            result->data.merge_sticky_raw = false;
            result->m_offload_merge_normalized = source_merge_normalized;
            result->m_offload_merge_sticky_raw = false;
            log_timing("reduced");
            return result;
        }

        // The mark and remap scans cannot be fused because a later ring may
        // select an earlier owner. The remap and copy scans also stay separate:
        // cache topology does not promise that parent/owner references point
        // backward, so every selected output index must exist before copying.
        const auto copy_started = SteadyClock::now();
        auto result = empty_result();
        result->data.merge_normalized = source_merge_normalized;
        result->data.merge_sticky_raw = false;
        result->begin_streaming();
        std::ifstream scan(cache_path, std::ios::binary);
        if (!scan || !davinci::io::visit_polygon_cache_records_stream(
                scan,
                [&](size_t path_index,
                    const Clipper2Lib::Point64* points,
                    size_t point_count,
                    int32_t parent_idx,
                    int32_t owner_idx) {
                    const int32_t output_index = old_to_new[path_index];
                    if (output_index < 0) return;

                    int32_t output_parent = -1;
                    if (parent_idx >= 0) {
                        if (static_cast<size_t>(parent_idx) >= old_to_new.size() ||
                            old_to_new[static_cast<size_t>(parent_idx)] < 0) {
                            throw std::runtime_error(
                                "distance bbox prefilter selected a ring without its parent");
                        }
                        output_parent = old_to_new[static_cast<size_t>(parent_idx)];
                    }
                    const size_t owner = owner_for(path_index, owner_idx);
                    int32_t output_owner = output_index;
                    if (owner < old_to_new.size() && old_to_new[owner] >= 0) {
                        output_owner = old_to_new[owner];
                    }

                    if (!write_polygon_cache_record(
                            result->m_stream_writer,
                            points,
                            point_count,
                            static_cast<size_t>(output_index),
                            output_parent,
                            output_owner)) {
                        throw std::runtime_error(
                            "distance bbox prefilter failed to write candidate");
                    }
                    ++result->m_streaming_count;
                })) {
            throw std::runtime_error(
                "distance bbox prefilter failed to copy candidates");
        }
        result->end_streaming();
        copy_seconds = seconds_since(copy_started);
        result->data.merge_normalized = source_merge_normalized;
        result->data.merge_sticky_raw = false;
        result->m_offload_merge_normalized = source_merge_normalized;
        result->m_offload_merge_sticky_raw = false;
        log_timing("reduced");
        return result;
    }

}  // namespace davinci::api
