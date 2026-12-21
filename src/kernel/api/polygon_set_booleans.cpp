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
#include "api/relation_lane.hpp"

namespace polygon_set_detail {

namespace {

    // A CPU RELATION'S TIME for the run feedback: reports the call's edges and seconds when it
    // ends (davinci::filtering::note_host_relation), from the point the device path would start
    // its own clock (both sets loaded, the receiver merged). O(1) here.
    struct HostRelationCall {
        const davinci::geometry::LayerPolygons& primary;
        const davinci::geometry::LayerPolygons& secondary;
        std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
        ~HostRelationCall() { davinci::filtering::note_host_relation(primary, secondary, began); }
    };

    std::vector<PropertyBooleanGroup> build_property_boolean_groups(
        const davinci::geometry::LayerPolygons& layer) {
        std::vector<PropertyBooleanGroup> groups;
        groups.reserve(layer.paths.size());

        std::unordered_map<std::string, size_t> signature_to_group;
        signature_to_group.reserve(layer.paths.size());

        for (size_t i = 0; i < layer.paths.size(); ++i) {
            const int32_t prop_idx = owner_property_set_idx_local(layer, i);
            const std::string signature =
                davinci::geometry::properties::canonical_property_signature(layer, prop_idx);

            auto it = signature_to_group.find(signature);
            if (it == signature_to_group.end()) {
                const size_t group_idx = groups.size();
                signature_to_group.emplace(signature, group_idx);
                PropertyBooleanGroup group;
                group.signature = signature;
                group.property_set_idx = prop_idx;
                groups.push_back(std::move(group));
                it = signature_to_group.find(signature);
            } else if (groups[it->second].property_set_idx < 0 && prop_idx >= 0) {
                groups[it->second].property_set_idx = prop_idx;
            }
            groups[it->second].paths.push_back(layer.paths[i]);
        }
        return groups;
    }

    bool property_group_match(
        davinci::geometry::PropertyConstraint pc,
        const std::string& lhs_signature,
        const std::string& rhs_signature) noexcept {
        switch (pc) {
            case davinci::geometry::PropertyConstraint::IgnoreProperties:
            case davinci::geometry::PropertyConstraint::NoPropertyConstraint:
                return true;
            case davinci::geometry::PropertyConstraint::SamePropertiesConstraint:
            case davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop:
                return lhs_signature == rhs_signature;
            case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraint:
            case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop:
                return lhs_signature != rhs_signature;
        }
        return true;
    }

    davinci::geometry::PropertyConstraint property_keep_variant(
        davinci::geometry::PropertyConstraint pc) noexcept {
        switch (pc) {
            case davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop:
                return davinci::geometry::PropertyConstraint::SamePropertiesConstraint;
            case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop:
                return davinci::geometry::PropertyConstraint::DifferentPropertiesConstraint;
            default:
                return pc;
        }
    }

    bool should_preserve_unmodified_not_sources(
        davinci::geometry::PropertyConstraint pc) noexcept {
        return pc == davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop ||
               pc == davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop;
    }

    Clipper2Lib::Paths64 collect_matching_group_paths(
        const PropertyBooleanGroup& subject_group,
        const std::vector<PropertyBooleanGroup>& clip_groups,
        davinci::geometry::PropertyConstraint pc) {
        size_t reserve_count = 0u;
        for (const auto& clip_group : clip_groups) {
            if (property_group_match(pc, subject_group.signature, clip_group.signature)) {
                reserve_count += clip_group.paths.size();
            }
        }

        Clipper2Lib::Paths64 out;
        out.reserve(reserve_count);
        for (const auto& clip_group : clip_groups) {
            if (!property_group_match(pc, subject_group.signature, clip_group.signature)) {
                continue;
            }
            out.insert(out.end(), clip_group.paths.begin(), clip_group.paths.end());
        }
        return out;
    }

    void split_paths_by_bbox_overlap(
        const Clipper2Lib::Paths64& subject_paths,
        const Clipper2Lib::Paths64& clip_paths,
        Clipper2Lib::Paths64& overlapping,
        Clipper2Lib::Paths64& non_overlapping) {
        std::vector<Clipper2Lib::Rect64> clip_bounds;
        clip_bounds.reserve(clip_paths.size());
        for (const auto& clip_path : clip_paths) {
            if (clip_path.empty()) {
                continue;
            }
            const auto bounds = Clipper2Lib::GetBounds(clip_path);
            if (!bounds.IsEmpty()) {
                clip_bounds.push_back(bounds);
            }
        }

        overlapping.clear();
        non_overlapping.clear();
        overlapping.reserve(subject_paths.size());
        non_overlapping.reserve(subject_paths.size());

        for (const auto& subject_path : subject_paths) {
            if (subject_path.empty() || clip_bounds.empty()) {
                non_overlapping.push_back(subject_path);
                continue;
            }

            const auto subject_bounds = Clipper2Lib::GetBounds(subject_path);
            bool intersects_clip = false;
            for (const auto& clip_bounds_item : clip_bounds) {
                if (subject_bounds.Intersects(clip_bounds_item)) {
                    intersects_clip = true;
                    break;
                }
            }

            if (intersects_clip) {
                overlapping.push_back(subject_path);
            } else {
                non_overlapping.push_back(subject_path);
            }
        }
    }

    void append_property_boolean_result(
        davinci::geometry::LayerPolygons& dst,
        Clipper2Lib::Paths64&& paths,
        const davinci::geometry::LayerPolygons& property_source,
        int32_t source_property_set_idx,
        davinci::geometry::PropertyConstraint pc) {
        if (paths.empty()) {
            return;
        }

        davinci::geometry::LayerPolygons group_layer;
        group_layer.layer_key = dst.layer_key;
        group_layer.paths = std::move(paths);
        attach_boolean_topology(group_layer);

        const size_t dst_begin = dst.paths.size();
        const size_t group_count = group_layer.paths.size();
        dst.paths.reserve(dst_begin + group_count);
        dst.parent_idx.reserve(dst_begin + group_count);
        dst.owner_idx.reserve(dst_begin + group_count);

        for (auto& path : group_layer.paths) {
            dst.paths.push_back(std::move(path));
        }
        for (const int32_t parent : group_layer.parent_idx) {
            dst.parent_idx.push_back(parent < 0 ? -1 : parent + static_cast<int32_t>(dst_begin));
        }
        for (const int32_t owner : group_layer.owner_idx) {
            dst.owner_idx.push_back(owner < 0 ? -1 : owner + static_cast<int32_t>(dst_begin));
        }

        if (!dst.property_sets.empty() || !dst.path_property_set_idx.empty() ||
            (davinci::geometry::pc_keep(pc) && source_property_set_idx >= 0)) {
            davinci::geometry::properties::ensure_path_property_index_size(dst);
        }

        if (davinci::geometry::pc_keep(pc) && source_property_set_idx >= 0) {
            const int32_t dst_property_set_idx =
                davinci::geometry::properties::clone_property_set(
                    dst,
                    property_source,
                    static_cast<size_t>(source_property_set_idx)
                );
            if (dst_property_set_idx >= 0) {
                for (size_t i = dst_begin; i < dst_begin + group_count; ++i) {
                    dst.path_property_set_idx[i] = dst_property_set_idx;
                }
            }
        }

        // Each property group is a separate logical polygon body; cross-group
        // nesting/overlap must not turn one property's rings into another's holes.
        dst.topology_valid = true;
    }

    // For a property-aware difference (NOT or ANDNOT), separates the subject
    // paths that pass through unmodified from those that must be sent to the
    // boolean engine. Passthrough paths are emitted to `dst` immediately with
    // keep semantics (so drop variants don't strip properties from polygons
    // the engine never touched). The returned paths are what the caller should
    // feed to Clipper; an empty return means the full subject was passthrough
    // and the engine call can be skipped entirely.
    Clipper2Lib::Paths64 split_subject_paths_for_property_difference(
        const PropertyBooleanGroup& subject_group,
        const Clipper2Lib::Paths64& clip_paths,
        davinci::geometry::PropertyConstraint property_constraint,
        const davinci::geometry::LayerPolygons& subject_data,
        davinci::geometry::LayerPolygons& dst) {
        if (clip_paths.empty()) {
            Clipper2Lib::Paths64 passthrough = subject_group.paths;
            append_property_boolean_result(
                dst,
                std::move(passthrough),
                subject_data,
                subject_group.property_set_idx,
                property_keep_variant(property_constraint)
            );
            return {};
        }

        if (!should_preserve_unmodified_not_sources(property_constraint)) {
            return subject_group.paths;
        }

        Clipper2Lib::Paths64 engine_subject;
        Clipper2Lib::Paths64 passthrough;
        split_paths_by_bbox_overlap(
            subject_group.paths,
            clip_paths,
            engine_subject,
            passthrough
        );

        if (!passthrough.empty()) {
            append_property_boolean_result(
                dst,
                std::move(passthrough),
                subject_data,
                subject_group.property_set_idx,
                property_keep_variant(property_constraint)
            );
        }

        return engine_subject;
    }

    std::pair<davinci::geometry::LayerPolygons, davinci::geometry::LayerPolygons>
    compute_property_andnot_layers(
        const davinci::geometry::LayerPolygons& subject_data,
        const std::vector<PropertyBooleanGroup>& subject_groups,
        const std::vector<PropertyBooleanGroup>& clip_groups,
        davinci::geometry::PropertyConstraint property_constraint) {
        davinci::geometry::LayerPolygons and_layer;
        and_layer.layer_key = subject_data.layer_key;
        davinci::geometry::LayerPolygons not_layer;
        not_layer.layer_key = subject_data.layer_key;

        for (const auto& subject_group : subject_groups) {
            auto clip_paths = collect_matching_group_paths(
                subject_group,
                clip_groups,
                property_constraint
            );

            auto engine_subject = split_subject_paths_for_property_difference(
                subject_group,
                clip_paths,
                property_constraint,
                subject_data,
                not_layer
            );
            if (engine_subject.empty()) {
                continue;
            }

            auto result_paths = davinci::geometry::BooleanEngine::compute_andnot(
                engine_subject,
                clip_paths
            );
            append_property_boolean_result(
                and_layer,
                std::move(result_paths.first),
                subject_data,
                subject_group.property_set_idx,
                property_constraint
            );
            append_property_boolean_result(
                not_layer,
                std::move(result_paths.second),
                subject_data,
                subject_group.property_set_idx,
                property_constraint
            );
        }

        if (!and_layer.topology_valid) {
            attach_boolean_topology(and_layer);
        }
        if (!not_layer.topology_valid) {
            attach_boolean_topology(not_layer);
        }
        return {std::move(and_layer), std::move(not_layer)};
    }

    // Coarse occupancy grid over a clip's filled region, for the sparse
    // difference's candidate test. A bbox test cannot serve a clip whose bounds
    // far exceed its material -- a seal ring's bbox can contain the whole
    // subject layer -- so this answers instead: is a subject that does not
    // straddle the boundary wholly inside the clip's material, or wholly out?
    //
    //   kBoundaryCell  a clip edge crosses it; nothing here is uniform
    //   kInsideCell    no clip edge, nonzero clip winding
    //   kOutsideCell   no clip edge, zero clip winding
    //
    // Segments are walked to mark kBoundaryCell, the rest is flood filled into
    // connected regions, and each region classified by one winding test at a
    // cell centre. Winding decides it, NOT reachability from the border: a
    // ring's hole is unreachable yet is not clip material, and treating it as
    // material would delete every shape the ring encloses. NonZero is the rule
    // BooleanEngine clips with.
    class ClipCoverage {
    public:
        enum Verdict : uint8_t {
            kEngine,  // straddles the clip boundary; only the engine can answer
            kKeep,    // provably clear of the clip; survives the difference as-is
            kDrop,    // provably covered by the clip; the difference erases it
        };

        // False when no useful grid can be built. The caller then falls back to
        // the plain bbox test, so this is always safe to decline.
        //
        // Only the paths with area count: fewer than three vertices, or bounds
        // that are a line or a point, enclose nothing, so they add no winding
        // at any cell centre and are left out of the grid's bounds. They are
        // left out of the edge walk and the winding test too (area_paths_):
        // a line far outside the bounds would otherwise be walked in steps of
        // one cell -- up to 2^62 of them, a CPU hang instead of an answer.
        bool build(const Clipper2Lib::Paths64& clip_paths) {
            size_t vertex_count = 0;
            bool have_bounds = false;
            area_paths_.clear();
            for (size_t index = 0; index < clip_paths.size(); ++index) {
                const auto& path = clip_paths[index];
                if (path.size() < 3) {
                    continue;
                }
                const auto path_bounds = Clipper2Lib::GetBounds(path);
                if (path_bounds.IsEmpty()) {
                    continue;
                }
                area_paths_.push_back(index);
                vertex_count += path.size();
                if (!have_bounds) {
                    bounds_ = path_bounds;
                    have_bounds = true;
                    continue;
                }
                bounds_.left = std::min(bounds_.left, path_bounds.left);
                bounds_.top = std::min(bounds_.top, path_bounds.top);
                bounds_.right = std::max(bounds_.right, path_bounds.right);
                bounds_.bottom = std::max(bounds_.bottom, path_bounds.bottom);
            }
            if (!have_bounds || vertex_count == 0 ||
                vertex_count > kMaxClipVertices) {
                return false;
            }
            // A clip beyond +-kMaxClipCoordinate is declined, which keeps
            // every quantity below in int64: spans <= 2^61, the grid's far
            // edge < 2^62, a segment's doubled reach <= 2^62. (int32
            // coordinates are 2^29 times inside the bound.)
            if (bounds_.left < -kMaxClipCoordinate || bounds_.top < -kMaxClipCoordinate ||
                bounds_.right > kMaxClipCoordinate || bounds_.bottom > kMaxClipCoordinate) {
                return false;
            }

            const int64_t span_x = bounds_.right - bounds_.left;
            const int64_t span_y = bounds_.bottom - bounds_.top;
            const int64_t span = std::max<int64_t>(std::max(span_x, span_y), 1);
            cell_ = std::max<int64_t>(1, (span + kAxisCells - 1) / kAxisCells);
            // One guard cell on each side, so the outermost ring is always
            // clip-free and can seed the fill.
            origin_x_ = bounds_.left - cell_;
            origin_y_ = bounds_.top - cell_;
            nx_ = span_x / cell_ + 3;
            ny_ = span_y / cell_ + 3;
            // nx_, ny_ <= kAxisCells + 3 by the choice of cell_; the product
            // is still checked before it is formed.
            if (nx_ <= 0 || ny_ <= 0 ||
                static_cast<uint64_t>(nx_) > kMaxCells / static_cast<uint64_t>(ny_)) {
                return false;
            }
            const size_t total = static_cast<size_t>(nx_) * static_cast<size_t>(ny_);
            grid_right_ = origin_x_ + nx_ * cell_;
            grid_bottom_ = origin_y_ + ny_ * cell_;
            cells_.assign(total, kOutsideCell);

            // Every vertex walked lies inside bounds_, so a segment's reach is
            // at most the span and its step count at most 2 * kAxisCells + 1.
            for (const size_t index : area_paths_) {
                const auto& path = clip_paths[index];
                const size_t n = path.size();
                for (size_t i = 0; i < n; ++i) {
                    mark_segment(path[i], path[(i + 1) % n]);
                }
            }

            return classify_regions(clip_paths, vertex_count);
        }

        // The verdict for a subject whose bbox is `box` (any int64 values):
        // kKeep / kDrop when every cell the box covers is uniformly outside
        // / inside the clip, kEngine when a covered cell holds a clip edge or
        // the box would cover more than kMaxQueryCells cells. Requires a
        // successful build(). O(cells covered).
        Verdict classify(const Clipper2Lib::Rect64& box) const {
            // Wholly off the grid, so wholly clear of the clip.
            if (box.right < origin_x_ || box.bottom < origin_y_ ||
                box.left > grid_right_ || box.top > grid_bottom_) {
                return kKeep;
            }
            // Anything reaching past the grid also covers ground the clip
            // cannot occupy.
            bool saw_outside = box.left < origin_x_ || box.top < origin_y_ ||
                               box.right >= grid_right_ || box.bottom >= grid_bottom_;

            const int64_t cx0 = cell_x(box.left);
            const int64_t cx1 = cell_x(box.right);
            const int64_t cy0 = cell_y(box.top);
            const int64_t cy1 = cell_y(box.bottom);
            if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > kMaxQueryCells) {
                return kEngine;
            }

            bool saw_inside = false;
            for (int64_t cy = cy0; cy <= cy1; ++cy) {
                const size_t row = static_cast<size_t>(cy) * static_cast<size_t>(nx_);
                for (int64_t cx = cx0; cx <= cx1; ++cx) {
                    const uint8_t state = cells_[row + static_cast<size_t>(cx)];
                    if (state == kBoundaryCell) {
                        return kEngine;
                    }
                    if (state == kInsideCell) {
                        saw_inside = true;
                    } else {
                        saw_outside = true;
                    }
                }
            }
            // A box holding both states without holding a boundary cell should
            // be impossible; treat it as unproven rather than trusting it.
            if (saw_inside && saw_outside) {
                return kEngine;
            }
            return saw_inside ? kDrop : kKeep;
        }

    private:
        static constexpr uint8_t kOutsideCell = 0;
        static constexpr uint8_t kInsideCell = 1;
        static constexpr uint8_t kBoundaryCell = 2;
        static constexpr uint8_t kUnvisitedCell = 3;

        static constexpr int64_t kAxisCells = 2048;
        static constexpr size_t kMaxCells = 8u << 20;
        static constexpr size_t kMaxClipVertices = 1u << 20;
        // Winding costs one pass over the clip per region, so bound the product
        // rather than either factor.
        static constexpr size_t kWindingBudget = 64u << 20;
        static constexpr int64_t kMaxQueryCells = 4096;
        static constexpr int64_t kMaxClipCoordinate = int64_t{1} << 60;

        // The column / row holding x / y, clamped to the grid. A value off
        // the grid is clamped BEFORE the subtraction, so a subject box at
        // the int64 extremes cannot overflow it.
        int64_t cell_x(int64_t x) const {
            if (x <= origin_x_) return 0;
            if (x >= grid_right_) return nx_ - 1;
            return std::min<int64_t>((x - origin_x_) / cell_, nx_ - 1);
        }
        int64_t cell_y(int64_t y) const {
            if (y <= origin_y_) return 0;
            if (y >= grid_bottom_) return ny_ - 1;
            return std::min<int64_t>((y - origin_y_) / cell_, ny_ - 1);
        }

        void mark_block(int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
            const int64_t cx0 = cell_x(std::min(x0, x1));
            const int64_t cx1 = cell_x(std::max(x0, x1));
            const int64_t cy0 = cell_y(std::min(y0, y1));
            const int64_t cy1 = cell_y(std::max(y0, y1));
            for (int64_t cy = cy0; cy <= cy1; ++cy) {
                const size_t row = static_cast<size_t>(cy) * static_cast<size_t>(nx_);
                for (int64_t cx = cx0; cx <= cx1; ++cx) {
                    cells_[row + static_cast<size_t>(cx)] = kBoundaryCell;
                }
            }
        }

        // Half-cell sampling: consecutive samples are at most one cell apart on
        // each axis, so marking the block spanning a sample and its predecessor
        // covers every cell the segment really crosses, including the diagonal
        // step a naive per-sample mark would skip.
        void mark_segment(const Clipper2Lib::Point64& a,
                          const Clipper2Lib::Point64& b) {
            const int64_t dx = b.x - a.x;
            const int64_t dy = b.y - a.y;
            const int64_t reach = std::max(dx < 0 ? -dx : dx, dy < 0 ? -dy : dy);
            const int64_t steps = std::max<int64_t>(1, (2 * reach) / cell_ + 1);
            int64_t px = a.x;
            int64_t py = a.y;
            for (int64_t s = 1; s <= steps; ++s) {
                const int64_t qx =
                    a.x + static_cast<int64_t>((static_cast<__int128>(dx) * s) / steps);
                const int64_t qy =
                    a.y + static_cast<int64_t>((static_cast<__int128>(dy) * s) / steps);
                mark_block(px, py, qx, qy);
                px = qx;
                py = qy;
            }
        }

        static int cross_sign(const Clipper2Lib::Point64& a,
                              const Clipper2Lib::Point64& b,
                              const Clipper2Lib::Point64& p) {
            const __int128 v = static_cast<__int128>(b.x - a.x) * (p.y - a.y) -
                               static_cast<__int128>(p.x - a.x) * (b.y - a.y);
            return v > 0 ? 1 : (v < 0 ? -1 : 0);
        }

        // True when the clip's nonzero winding number at `p` is not zero.
        // Walks the paths build() kept (area_paths_) only; the ones it left
        // out wind zero times around any point. O(vertices kept).
        bool nonzero_winding(const Clipper2Lib::Paths64& clip_paths,
                             const Clipper2Lib::Point64& p) const {
            int64_t winding = 0;
            for (const size_t index : area_paths_) {
                const auto& poly = clip_paths[index];
                const size_t n = poly.size();
                for (size_t i = 0; i < n; ++i) {
                    const auto& a = poly[i];
                    const auto& b = poly[(i + 1) % n];
                    if (a.y <= p.y) {
                        if (b.y > p.y && cross_sign(a, b, p) > 0) {
                            ++winding;
                        }
                    } else if (b.y <= p.y && cross_sign(a, b, p) < 0) {
                        --winding;
                    }
                }
            }
            return winding != 0;
        }

        bool classify_regions(const Clipper2Lib::Paths64& clip_paths,
                              size_t vertex_count) {
            const size_t total = cells_.size();
            for (size_t i = 0; i < total; ++i) {
                if (cells_[i] != kBoundaryCell) {
                    cells_[i] = kUnvisitedCell;
                }
            }

            size_t regions = 0;
            std::vector<size_t> stack;
            std::vector<size_t> members;
            for (size_t seed = 0; seed < total; ++seed) {
                if (cells_[seed] != kUnvisitedCell) {
                    continue;
                }
                if (++regions * vertex_count > kWindingBudget) {
                    return false;
                }
                members.clear();
                stack.clear();
                stack.push_back(seed);
                cells_[seed] = kOutsideCell;  // provisional; rewritten below
                while (!stack.empty()) {
                    const size_t cur = stack.back();
                    stack.pop_back();
                    members.push_back(cur);
                    const int64_t cx = static_cast<int64_t>(cur % static_cast<size_t>(nx_));
                    const int64_t cy = static_cast<int64_t>(cur / static_cast<size_t>(nx_));
                    const int64_t dxs[4] = {-1, 1, 0, 0};
                    const int64_t dys[4] = {0, 0, -1, 1};
                    for (int k = 0; k < 4; ++k) {
                        const int64_t ax = cx + dxs[k];
                        const int64_t ay = cy + dys[k];
                        if (ax < 0 || ay < 0 || ax >= nx_ || ay >= ny_) {
                            continue;
                        }
                        const size_t adj = static_cast<size_t>(ay) *
                                               static_cast<size_t>(nx_) +
                                           static_cast<size_t>(ax);
                        if (cells_[adj] != kUnvisitedCell) {
                            continue;
                        }
                        cells_[adj] = kOutsideCell;
                        stack.push_back(adj);
                    }
                }

                const int64_t sx = static_cast<int64_t>(seed % static_cast<size_t>(nx_));
                const int64_t sy = static_cast<int64_t>(seed / static_cast<size_t>(nx_));
                const Clipper2Lib::Point64 centre(
                    origin_x_ + sx * cell_ + cell_ / 2,
                    origin_y_ + sy * cell_ + cell_ / 2);
                if (nonzero_winding(clip_paths, centre)) {
                    for (const size_t member : members) {
                        cells_[member] = kInsideCell;
                    }
                }
            }
            return true;
        }

        Clipper2Lib::Rect64 bounds_{false};
        // Indices of the clip paths that enclose area (see build()): the only
        // ones walked and wound. 8 B per clip path, at most kMaxClipPaths.
        std::vector<size_t> area_paths_;
        std::vector<uint8_t> cells_;
        int64_t origin_x_ = 0;
        int64_t origin_y_ = 0;
        int64_t cell_ = 1;
        int64_t nx_ = 0;
        int64_t ny_ = 0;
        // origin + n * cell_ on each axis: the grid's far edges.
        int64_t grid_right_ = 0;
        int64_t grid_bottom_ = 0;
    };

    bool try_sparse_normalized_difference(
        const davinci::geometry::LayerPolygons& subject,
        const Clipper2Lib::Paths64& clip_paths,
        davinci::geometry::LayerPolygons& result) {
        constexpr size_t kMinSubjectPaths = 2048;
        constexpr size_t kMaxClipPaths = 64;

        const size_t subject_count = subject.paths.size();
        if (subject_count <= kMinSubjectPaths || clip_paths.empty() ||
            clip_paths.size() > kMaxClipPaths || !subject.merge_normalized ||
            !subject.has_valid_topology()) {
            return false;
        }

        std::vector<Clipper2Lib::Rect64> clip_bounds;
        clip_bounds.reserve(clip_paths.size());
        for (const auto& clip_path : clip_paths) {
            if (clip_path.empty()) {
                continue;
            }
            const auto bounds = Clipper2Lib::GetBounds(clip_path);
            if (!bounds.IsEmpty()) {
                clip_bounds.push_back(bounds);
            }
        }

        // Select complete PolyTree roots. In particular, a positive island
        // nested inside a hole has itself as owner but must still travel with
        // the outer/hole tree when that tree reaches the boolean engine.
        std::vector<int32_t> component_root(subject_count, -1);
        for (size_t i = 0; i < subject_count; ++i) {
            int32_t root = static_cast<int32_t>(i);
            int32_t parent = subject.parent_idx[i];
            while (parent >= 0) {
                root = parent;
                parent = subject.parent_idx[static_cast<size_t>(parent)];
            }
            component_root[i] = root;
        }

        // One verdict per component. kEngine wins over everything, and a
        // component whose own paths disagree is unproven, so it goes to the
        // engine too.
        std::vector<uint8_t> root_verdict(subject_count, ClipCoverage::kKeep);
        std::vector<uint8_t> root_seen(subject_count, 0);

        auto run_selection = [&](const ClipCoverage* coverage) {
            std::fill(root_verdict.begin(), root_verdict.end(), ClipCoverage::kKeep);
            std::fill(root_seen.begin(), root_seen.end(), 0);
            for (size_t i = 0; i < subject_count; ++i) {
                if (subject.paths[i].empty()) {
                    continue;
                }
                const auto subject_bounds = Clipper2Lib::GetBounds(subject.paths[i]);
                uint8_t verdict = ClipCoverage::kKeep;
                if (coverage != nullptr) {
                    verdict = coverage->classify(subject_bounds);
                } else {
                    for (const auto& clip_bounds_item : clip_bounds) {
                        if (subject_bounds.Intersects(clip_bounds_item)) {
                            verdict = ClipCoverage::kEngine;
                            break;
                        }
                    }
                }
                const size_t root = static_cast<size_t>(component_root[i]);
                if (root_seen[root] == 0) {
                    root_seen[root] = 1;
                    root_verdict[root] = verdict;
                } else if (root_verdict[root] != verdict) {
                    root_verdict[root] = ClipCoverage::kEngine;
                }
            }
        };

        size_t engine_path_count = 0;
        size_t drop_path_count = 0;
        auto count_verdicts = [&]() {
            engine_path_count = 0;
            drop_path_count = 0;
            for (size_t i = 0; i < subject_count; ++i) {
                const uint8_t verdict =
                    root_verdict[static_cast<size_t>(component_root[i])];
                if (verdict == ClipCoverage::kEngine) {
                    ++engine_path_count;
                } else if (verdict == ClipCoverage::kDrop) {
                    ++drop_path_count;
                }
            }
        };

        // Bbox first: a few Rect64 intersections per path, and it settles every
        // clip whose bounds approximate its material.
        run_selection(nullptr);
        count_verdicts();

        // Only a clip whose bounds far exceed its material reaches here.
        // ClipCoverage costs a multi-megabyte grid plus a flood fill PER CALL,
        // so it must stay a fallback -- building it on every difference cost
        // ~29% wall time on a full deck run. Here it is amortised against the
        // whole-layer boolean it avoids.
        if (engine_path_count * 2 >= subject_count) {
            ClipCoverage coverage;
            if (!coverage.build(clip_paths)) {
                return false;
            }
            run_selection(&coverage);
            count_verdicts();
        }

        // If the sparse proof cannot discard at least half of the input,
        // the regular spatial boolean is the better bounded implementation.
        if (engine_path_count * 2 >= subject_count) {
            return false;
        }

        result = {};
        result.layer_key = subject.layer_key;
        result.paths.reserve(subject_count - engine_path_count - drop_path_count);
        std::vector<int32_t> old_to_new(subject_count, -1);
        Clipper2Lib::Paths64 engine_subject;
        engine_subject.reserve(engine_path_count);

        for (size_t i = 0; i < subject_count; ++i) {
            const uint8_t verdict =
                root_verdict[static_cast<size_t>(component_root[i])];
            if (verdict == ClipCoverage::kEngine) {
                engine_subject.push_back(subject.paths[i]);
                continue;
            }
            if (verdict == ClipCoverage::kDrop) {
                // Wholly covered by the clip, so the difference erases it.
                // Leaving it out of old_to_new keeps the topology fixup below
                // from pointing at it.
                continue;
            }
            old_to_new[i] = static_cast<int32_t>(result.paths.size());
            result.paths.push_back(subject.paths[i]);
        }

        result.parent_idx.assign(result.paths.size(), -1);
        result.owner_idx.assign(result.paths.size(), -1);
        for (size_t old_idx = 0; old_idx < subject_count; ++old_idx) {
            const int32_t new_idx = old_to_new[old_idx];
            if (new_idx < 0) {
                continue;
            }

            const int32_t old_parent = subject.parent_idx[old_idx];
            if (old_parent >= 0) {
                result.parent_idx[static_cast<size_t>(new_idx)] =
                    old_to_new[static_cast<size_t>(old_parent)];
            }
            const int32_t old_owner =
                davinci::geometry::topology::normalize_owner_index(
                    subject.owner_idx[old_idx], subject_count, old_idx);
            result.owner_idx[static_cast<size_t>(new_idx)] =
                old_to_new[static_cast<size_t>(old_owner)];
        }
        result.topology_valid = true;
        result.merge_normalized = true;

        if (!engine_subject.empty()) {
            davinci::geometry::LayerPolygons engine_result;
            engine_result.layer_key = subject.layer_key;
            engine_result.paths = davinci::geometry::BooleanEngine::compute_difference(
                engine_subject,
                clip_paths
            );
            attach_boolean_topology(engine_result);
            append_layer_copy_with_shift(result, engine_result);
        }
        result.merge_normalized = true;
        return true;
    }

}  // namespace

}  // namespace polygon_set_detail

namespace davinci::api {

    std::unique_ptr<PolygonSet> PolygonSet::boolean_or(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        
        if (other.get_data().paths.empty()) {
            return this->dup();
        }
        if (this->data.paths.empty()) {
            return other.dup();
        }

        //  boolean OR takes a bounding-box shortcut: when the two
        // operands' bboxes do not overlap, the result is the plain
        // concatenation of both sides — still raw, intra-operand overlaps
        // preserved. The merging boolean runs only when the boxes overlap.
        // Match it so or-chains of marker layers keep  granularity.
        {
            const auto b1 = Clipper2Lib::GetBounds(this->data.paths);
            const auto b2 = Clipper2Lib::GetBounds(other.get_data().paths);
            const bool bbox_overlap =
                b1.left <= b2.right && b2.left <= b1.right &&
                b1.top <= b2.bottom && b2.top <= b1.bottom;
            if (!bbox_overlap) {
                davinci::geometry::LayerPolygons res_layer;
                res_layer.layer_key = this->data.layer_key;
                const size_t total_paths =
                    this->data.paths.size() + other.data.paths.size();
                res_layer.paths.reserve(total_paths);
                res_layer.parent_idx.reserve(total_paths);
                res_layer.owner_idx.reserve(total_paths);
                append_layer_copy_with_shift(res_layer, this->data);
                append_layer_copy_with_shift(res_layer, other.data);
                res_layer.merge_normalized = false;
                res_layer.merge_sticky_raw = false;
                auto out = std::make_unique<PolygonSet>(std::move(res_layer));
                out->set_derived_layer(true);
                return out;
            }
        }

        auto result_paths = davinci::geometry::BooleanEngine::compute_union(
            this->data.paths,
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        attach_boolean_topology(res_layer);
        
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_and(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        other.ensure_loaded();
        if (other.get_data().paths.empty()) {
            davinci::geometry::LayerPolygons res_layer;
            res_layer.layer_key = this->data.layer_key;
            attach_boolean_topology(res_layer);
            return std::make_unique<PolygonSet>(std::move(res_layer));
        }

        this->ensure_loaded();
        if (this->data.paths.empty()) {
            return this->dup();
        }

        auto result_paths = davinci::geometry::BooleanEngine::compute_intersection(
            this->data.paths, 
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        attach_boolean_topology(res_layer);

        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_and_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint) {
        if (davinci::geometry::pc_skip(property_constraint)) {
            return boolean_and(other);
        }

        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        other.ensure_loaded();
        if (other.get_data().paths.empty()) {
            davinci::geometry::LayerPolygons res_layer;
            res_layer.layer_key = this->data.layer_key;
            attach_boolean_topology(res_layer);
            return std::make_unique<PolygonSet>(std::move(res_layer));
        }

        this->ensure_loaded();
        if (this->data.paths.empty()) {
            return this->dup();
        }
        ensure_property_boolean_topology(this->data, "PolygonSet::boolean_and_with_properties");
        ensure_property_boolean_topology(other.data, "PolygonSet::boolean_and_with_properties");

        const auto subject_groups = build_property_boolean_groups(this->data);
        const auto clip_groups = build_property_boolean_groups(other.data);

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;

        for (const auto& subject_group : subject_groups) {
            auto clip_paths = collect_matching_group_paths(
                subject_group,
                clip_groups,
                property_constraint
            );
            if (clip_paths.empty()) {
                continue;
            }

            auto result_paths = davinci::geometry::BooleanEngine::compute_intersection(
                subject_group.paths,
                clip_paths
            );
            append_property_boolean_result(
                res_layer,
                std::move(result_paths),
                this->data,
                subject_group.property_set_idx,
                property_constraint
            );
        }

        if (!res_layer.topology_valid) {
            attach_boolean_topology(res_layer);
        }
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_not(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        // Clip first; the subject only once the clip is known non-empty. An
        // offloaded subject with an empty clip is then answered below without
        // materialising -- clone_storage() copies the cache file and leaves
        // both sides spilled.
        other.ensure_loaded();

        // Nothing to subtract: A - {} is the merged subject. Normalizing in
        // place answers that without the difference engine and caches the
        // union on the source layer, so the next consumer does not repeat it.
        //
        // This stays confined to the degenerate case on purpose. Normalizing
        // ahead of an ordinary clip would prepend a full union to a
        // difference that already unions the subject through NonZero fill --
        // measured 4x slower on a 50k-path subject with a 100-path clip --
        // and it would mutate a source layer the caller still holds.
        // ensure_merge_normalized() is a no-op for raw and property-bearing
        // layers, which fall through to the general path below.
        if (other.get_data().paths.empty()) {
            // Already spilled and normalized: the answer is a copy of the
            // cache. m_offload_merge_normalized is the spilled layer's record
            // of the flag, so this reads it without loading.
            if (is_offloaded && !is_streaming && m_offload_merge_normalized) {
                return dup();
            }
            this->ensure_loaded();
            this->ensure_merge_normalized();
            if (this->data.merge_normalized) {
                // A subject this large would cost a full second copy to return
                // geometry identical to its own. Spill the answer instead:
                // ensure_loaded() is the single materialisation chokepoint, so
                // a consumer needing points still gets them, while one needing
                // only bounds and winding (a collapsing erosion) reads the
                // packed cache. Size-gated: spilling a small result would trade
                // a cheap copy for disk.
                constexpr size_t kSpillEmptyClipResultPaths = 4u << 20;
                if (!data.has_output_properties() &&
                    data.paths.size() >= kSpillEmptyClipResultPaths) {
                    auto out = std::make_unique<PolygonSet>(data.layer_key);
                    out->set_derived_layer(m_is_derived_layer);
                    out->begin_streaming(data.merge_normalized);
                    out->append_paths(
                        data.paths,
                        &data.parent_idx,
                        &data.owner_idx,
                        &data.source_paths,
                        &data.source_path_idx
                    );
                    out->end_streaming();
                    return out;
                }
                return dup();
            }
        }

        this->ensure_loaded();

        davinci::geometry::LayerPolygons sparse_result;
        if (try_sparse_normalized_difference(
                this->data,
                other.get_data().paths,
                sparse_result)) {
            return std::make_unique<PolygonSet>(std::move(sparse_result));
        }

        bool output_has_self_topology = false;
        auto result_paths = davinci::geometry::BooleanEngine::compute_difference(
            this->data.paths,
            other.get_data().paths,
            &output_has_self_topology
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        if (output_has_self_topology) {
            davinci::geometry::topology::assign_self_topology(res_layer);
            res_layer.merge_normalized = true;
        } else {
            attach_boolean_topology(res_layer);
        }

        return std::make_unique<PolygonSet>(std::move(res_layer)); 
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_not_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint) {
        if (davinci::geometry::pc_skip(property_constraint)) {
            return boolean_not(other);
        }

        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        ensure_property_boolean_topology(this->data, "PolygonSet::boolean_not_with_properties");
        ensure_property_boolean_topology(other.data, "PolygonSet::boolean_not_with_properties");

        const auto subject_groups = build_property_boolean_groups(this->data);
        const auto clip_groups = build_property_boolean_groups(other.data);

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;

        for (const auto& subject_group : subject_groups) {
            auto clip_paths = collect_matching_group_paths(
                subject_group,
                clip_groups,
                property_constraint
            );

            auto engine_subject = split_subject_paths_for_property_difference(
                subject_group,
                clip_paths,
                property_constraint,
                this->data,
                res_layer
            );
            if (engine_subject.empty()) {
                continue;
            }

            auto result_paths = davinci::geometry::BooleanEngine::compute_difference(
                engine_subject,
                clip_paths
            );
            append_property_boolean_result(
                res_layer,
                std::move(result_paths),
                this->data,
                subject_group.property_set_idx,
                property_constraint
            );
        }

        if (!res_layer.topology_valid) {
            attach_boolean_topology(res_layer);
        }
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_xor(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_paths = davinci::geometry::BooleanEngine::compute_xor(
            this->data.paths,
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        attach_boolean_topology(res_layer);

        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::andnot(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_paths = davinci::geometry::BooleanEngine::compute_andnot(
            this->data.paths,
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons and_layer;
        and_layer.layer_key = this->data.layer_key;
        and_layer.paths = std::move(result_paths.first);
        attach_boolean_topology(and_layer);

        davinci::geometry::LayerPolygons not_layer;
        not_layer.layer_key = this->data.layer_key;
        not_layer.paths = std::move(result_paths.second);
        attach_boolean_topology(not_layer);

        return {
            std::make_unique<PolygonSet>(std::move(and_layer)),
            std::make_unique<PolygonSet>(std::move(not_layer))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>>
    PolygonSet::andnot_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint) {
        if (davinci::geometry::pc_skip(property_constraint)) {
            return andnot(other);
        }

        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        ensure_property_boolean_topology(this->data, "PolygonSet::andnot_with_properties");
        ensure_property_boolean_topology(other.data, "PolygonSet::andnot_with_properties");

        const auto subject_groups = build_property_boolean_groups(this->data);
        const auto clip_groups = build_property_boolean_groups(other.data);
        auto result_layers = compute_property_andnot_layers(
            this->data,
            subject_groups,
            clip_groups,
            property_constraint
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::unique_ptr<PolygonSet> PolygonSet::in_(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto res_layer = davinci::filtering::select_members_by_polygon_relation(
            this->membership_cache(),
            other.membership_cache()
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_in(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto res_layer = davinci::filtering::select_nonmembers_by_polygon_relation(
            this->membership_cache(),
            other.membership_cache()
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::in_and_out(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_members_and_nonmembers_by_polygon_relation(
            this->membership_cache(),
            other.membership_cache()
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_in_and_out_by_polygon_relation(
            this->data,
            other.get_data()
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_outside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_outside_and_not_outside_by_polygon_relation(
            this->data,
            other.get_data()
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_overlapping_and_not_overlapping_by_polygon_relation(
            this->data,
            other.get_data(),
            min_count,
            max_count
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        this->ensure_merge_normalized();

        auto result_layers = davinci::filtering::select_interacting_and_not_interacting_by_polygon_relation(
            this->data,
            other.get_data(),
            min_count,
            max_count
        );
        result_layers.first.merge_normalized = this->data.merge_normalized;
        result_layers.second.merge_normalized = this->data.merge_normalized;
        result_layers.first.merge_sticky_raw = this->data.merge_sticky_raw;
        result_layers.second.merge_sticky_raw = this->data.merge_sticky_raw;

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        this->ensure_loaded();
        this->ensure_merge_normalized();
        other.finalize_writes();

        EdgeSet* relation_edges = &other;
        std::unique_ptr<EdgeSet> merged_edges;
        if (relation_count_needs_merged_edges(min_count, max_count)) {
            merged_edges = other.boolean_or(other);
            relation_edges = merged_edges.get();
        }

        auto result_layers = davinci::filtering::split_interacting_polygons_by_edge_relation(
            *relation_edges,
            this->data,
            min_count,
            max_count
        );
        result_layers.first.merge_normalized = this->data.merge_normalized;
        result_layers.second.merge_normalized = this->data.merge_normalized;
        result_layers.first.merge_sticky_raw = this->data.merge_sticky_raw;
        result_layers.second.merge_sticky_raw = this->data.merge_sticky_raw;

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_covering", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_covering_and_not_covering_by_polygon_relation(
            this->data,
            other.get_data(),
            min_count,
            max_count
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::unique_ptr<PolygonSet> PolygonSet::outside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_outside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_outside(PolygonSet& other) {
        auto selected = outside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_outside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_not_outside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_outside(PolygonSet& other) {
        auto selected = not_outside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_inside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::pull_inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto res_layer = davinci::filtering::select_inside_by_polygon_relation(
            other.get_data(),
            this->data
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::pull_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("pull_overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        const auto& relation = other.relation_cache_for(*this);
        auto res_layer = davinci::filtering::select_overlapping_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::pull_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("pull_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        const auto& relation = other.relation_cache_for(*this);
        auto res_layer = davinci::filtering::select_interacting_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_inside(PolygonSet& other) {
        auto selected = inside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        
        if (other.get_data().paths.empty()) {
            return this->dup();
        }

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_not_inside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_inside(PolygonSet& other) {
        auto selected = not_inside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_overlapping_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = overlapping(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("not_overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_not_overlapping_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_overlapping(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        this->ensure_merge_normalized();
        const HostRelationCall timed{this->data, other.data};

        if (davinci::filtering::streamed_interacting_applies(this->data, other.data, min_count, max_count)) {
            // A counted window against a much larger argument: streamed,
            // nothing cached (the relation would index the argument).
            // false: the receiver's index is dense or the stream passed its
            // work budget -- the prepared relation answers below.
            davinci::geometry::LayerPolygons res_layer;
            if (davinci::filtering::select_interacting_streamed(
                    this->data, other.data, true, min_count, max_count, res_layer)) {
                res_layer.merge_normalized = this->data.merge_normalized;
                res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
                return std::make_unique<PolygonSet>(std::move(res_layer));
            }
        }
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_interacting_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> interacting_on_device(PolygonSet& mine, PolygonSet& other, int64_t min_count,
                                                      int64_t max_count, bool negate, int64_t lane_budget,
                                                      int64_t lane_min_rings, int64_t lane_min_join_rings,
                                                      int threads) {
        if (min_count < 0 || max_count < min_count || lane_min_rings <= 0) {
            return nullptr;
        }
        // the prologue of interacting: both loaded (a pending translation resolved), mine merged
        static_cast<void>(mine.get_data());
        static_cast<void>(other.get_data());
        mine.ensure_merge_normalized();
        const auto& primary = mine.get_data();
        const auto& secondary = other.get_data();
        davinci::connectivity::NetLaneOptions lane;
        lane.min_rings = lane_min_rings;
        lane.budget_bytes = lane_budget;
        lane.min_join_rings = std::max<int64_t>(lane_min_join_rings, 0);
        davinci::geometry::LayerPolygons res_layer;
        if (!davinci::filtering::select_interacting_on_device(primary, secondary, !negate, min_count, max_count,
                                                              threads, lane, res_layer)) {
            return nullptr;
        }
        res_layer.merge_normalized = primary.merge_normalized;
        res_layer.merge_sticky_raw = primary.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        this->ensure_loaded();
        this->ensure_merge_normalized();
        other.finalize_writes();

        EdgeSet* relation_edges = &other;
        std::unique_ptr<EdgeSet> merged_edges;
        if (relation_count_needs_merged_edges(min_count, max_count)) {
            merged_edges = other.boolean_or(other);
            relation_edges = merged_edges.get();
        }

        auto res_layer = davinci::filtering::pull_interacting_polygons_by_edge_relation(
            *relation_edges,
            this->data,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    PolygonSet& PolygonSet::select_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        auto selected = interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("not_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        this->ensure_merge_normalized();
        const HostRelationCall timed{this->data, other.data};

        if (davinci::filtering::streamed_interacting_applies(this->data, other.data, min_count, max_count)) {
            // false: the receiver's index is dense or the stream passed its
            // work budget -- the prepared relation answers below.
            davinci::geometry::LayerPolygons res_layer;
            if (davinci::filtering::select_interacting_streamed(
                    this->data, other.data, false, min_count, max_count, res_layer)) {
                res_layer.merge_normalized = this->data.merge_normalized;
                res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
                return std::make_unique<PolygonSet>(std::move(res_layer));
            }
        }
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_not_interacting_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        auto result = split_interacting(other, min_count, max_count);
        return std::move(result.second);
    }

    PolygonSet& PolygonSet::select_not_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    PolygonSet& PolygonSet::select_not_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("covering", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_covering_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = covering(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("not_covering", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_not_covering_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_covering(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> make_bbox_polygon_set(uint32_t layer_key,
                                                      int64_t min_x,
                                                      int64_t min_y,
                                                      int64_t max_x,
                                                      int64_t max_y) {
        if (min_x > max_x || min_y > max_y) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        davinci::geometry::LayerPolygons layer;
        layer.layer_key = layer_key;

        Clipper2Lib::Path64 path;
        path.reserve(4);
        path.push_back(Clipper2Lib::Point64(min_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, max_y));
        path.push_back(Clipper2Lib::Point64(min_x, max_y));
        layer.paths.push_back(std::move(path));

        assign_self_topology(layer);

        auto out = std::make_unique<PolygonSet>(std::move(layer));
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<PolygonSet> make_polygon_set(uint32_t layer_key,
                                                 const int64_t* xy_coords,
                                                 size_t point_count) {
        if (xy_coords == nullptr || point_count < 3) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        davinci::geometry::LayerPolygons layer;
        layer.layer_key = layer_key;

        Clipper2Lib::Path64 path;
        path.reserve(point_count);
        for (size_t i = 0; i < point_count; ++i) {
            const size_t idx = i * 2u;
            path.push_back(Clipper2Lib::Point64(xy_coords[idx], xy_coords[idx + 1u]));
        }

        if (path.size() >= 2u && path.front() == path.back()) {
            path.pop_back();
        }
        if (path.size() < 3u) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        if (Clipper2Lib::Area(path) < 0.0) {
            std::reverse(path.begin(), path.end());
        }
        if (Clipper2Lib::Area(path) == 0.0) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        layer.paths.push_back(std::move(path));
        assign_self_topology(layer);

        auto out = std::make_unique<PolygonSet>(std::move(layer));
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<PolygonSet> make_edge_pair_polygons_set(uint32_t layer_key,
                                                            const int32_t* source_a,
                                                            size_t source_a_count,
                                                            const int32_t* source_b,
                                                            size_t source_b_count,
                                                            const int32_t* indices,
                                                            size_t pair_count,
                                                            int64_t enlargement_dbu) {
        auto make_empty = [layer_key]() {
            auto out = std::make_unique<PolygonSet>(layer_key);
            out->set_derived_layer(true);
            return out;
        };

        if (source_a == nullptr || source_b == nullptr || indices == nullptr ||
            source_a_count == 0u || source_b_count == 0u || pair_count == 0u) {
            return make_empty();
        }

        davinci::geometry::LayerPolygons layer;
        layer.layer_key = layer_key;

        const bool use_parallel = pair_count >= 16384u;
        size_t chunk_count = 1u;
#ifdef _OPENMP
        if (use_parallel) {
            const int max_threads = std::max(1, omp_get_max_threads());
            chunk_count = std::min(pair_count, static_cast<size_t>(max_threads));
        }
#endif

        std::vector<Clipper2Lib::Paths64> chunk_paths(chunk_count);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(use_parallel)
#endif
        for (int64_t chunk_idx = 0; chunk_idx < static_cast<int64_t>(chunk_count); ++chunk_idx) {
            const size_t chunk = static_cast<size_t>(chunk_idx);
            const size_t begin = (pair_count * chunk) / chunk_count;
            const size_t end = (pair_count * (chunk + 1u)) / chunk_count;
            auto& local_paths = chunk_paths[chunk];
            local_paths.reserve(end - begin);

            for (size_t i = begin; i < end; ++i) {
                Clipper2Lib::Path64 marker;
                if (davinci::geometry::build_edge_pair_marker_polygon(
                        source_a,
                        source_a_count,
                        source_b,
                        source_b_count,
                        indices + i * 2u,
                        enlargement_dbu,
                        marker)) {
                    local_paths.push_back(std::move(marker));
                }
            }
        }

        size_t total_paths = 0u;
        for (const auto& paths : chunk_paths) {
            total_paths += paths.size();
        }
        if (total_paths == 0u) {
            return make_empty();
        }

        layer.paths.reserve(total_paths);
        layer.parent_idx.reserve(total_paths);
        layer.owner_idx.reserve(total_paths);
        for (auto& paths : chunk_paths) {
            for (auto& path : paths) {
                layer.paths.push_back(std::move(path));
                layer.parent_idx.push_back(-1);
                layer.owner_idx.push_back(static_cast<int32_t>(layer.owner_idx.size()));
            }
        }
        layer.topology_valid = true;

        auto out = std::make_unique<PolygonSet>(std::move(layer));
        out->set_derived_layer(true);
        return out;
    }

}  // namespace davinci::api
