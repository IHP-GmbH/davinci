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
#include <utility>
#include <vector>
#include <clipper2/clipper.h>
#include "geometry/types.hpp"

namespace davinci::geometry {

    enum class BooleanOp {
        UNION,
        INTERSECTION,
        DIFFERENCE,
        XOR
    };

    class BooleanEngine {
    public:
        static Clipper2Lib::Paths64 compute_union(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip
        );

        // Consuming one-operand union. Large inputs are decomposed into
        // conservative bounding-box-connected components so standalone
        // normalized contours bypass Clipper and independent interacting
        // components can be solved in parallel. Dense inputs fall back to the
        // global solver.
        //
        // owner_idx is the caller's ring topology (owner_idx[i] = the nearest
        // enclosing positive ring, or i for a ring that owns itself). Passing
        // it lets a ring's cover be its box minus its largest hole, which is
        // what keeps a die-sized frame from collapsing the whole layer into a
        // single component; without it every ring is covered by its box.
        static Clipper2Lib::Paths64 compute_union_consuming(
            Clipper2Lib::Paths64&& subject,
            const std::vector<int32_t>* owner_idx = nullptr
        );

        // Proves that unioning the paths cannot change their geometry or
        // partitioning, then applies the duplicate/collinear cleanup that a
        // real union would perform. Touching rectangles deliberately fail
        // this proof because Clipper merges them.
        static bool normalize_disjoint_positive_rectangles(
            Clipper2Lib::Paths64& paths
        );

        // Extends the proof above to a common mask-layout topology: one
        // frame (outer ring plus one hole) surrounding many independent
        // rectangles. The aggregate rectangle bounds must lie strictly
        // inside the hole, and the rectangles must be pairwise disjoint.
        static bool normalize_disjoint_rectangles_inside_single_hole(
            LayerPolygons& layer
        );

        static Clipper2Lib::Paths64 compute_intersection(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip
        );

        static Clipper2Lib::Paths64 compute_difference(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip,
            bool* output_has_self_topology = nullptr
        );

        static Clipper2Lib::Paths64 compute_xor(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip
        );

        static std::pair<Clipper2Lib::Paths64, Clipper2Lib::Paths64> compute_andnot(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip
        );

        // Returns encoded pairs: (subject_group_id << 32) | clip_group_id
        static std::vector<uint64_t> compute_intersection_group_pairs(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip,
            const std::vector<int32_t>& subject_ring_to_group,
            const std::vector<int32_t>& clip_ring_to_group
        );

        // Returns subject group IDs that have non-zero area in (subject - clip).
        static std::vector<int32_t> compute_difference_subject_groups(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip,
            const std::vector<int32_t>& subject_ring_to_group
        );

    private:
        struct BooleanTile {
            int64_t min_x, min_y, max_x, max_y;
            std::vector<size_t> subj_indices;
            std::vector<size_t> clip_indices;

            void init(int64_t x, int64_t y, int64_t w, int64_t h) {
                min_x = x; min_y = y; max_x = x + w; max_y = y + h;
            }
        };

        static void bin_paths(
            const Clipper2Lib::Paths64& paths,
            std::vector<BooleanTile>& tiles,
            int cols, int rows,
            int64_t grid_min_x, int64_t grid_min_y,
            int64_t tile_w, int64_t tile_h,
            bool is_clip_set
        );

        static Clipper2Lib::Paths64 execute_boolean(
            const Clipper2Lib::Paths64& subject, 
            const Clipper2Lib::Paths64& clip,
            BooleanOp op
        );

        // execute_boolean after the merge's snapping pass (merge_snap.hpp)
        // has run on a union's rings, or for an operation that has none.
        static Clipper2Lib::Paths64 execute_boolean_body(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip,
            BooleanOp op
        );

        static std::pair<Clipper2Lib::Paths64, Clipper2Lib::Paths64> execute_andnot(
            const Clipper2Lib::Paths64& subject,
            const Clipper2Lib::Paths64& clip
        );
    };
}
