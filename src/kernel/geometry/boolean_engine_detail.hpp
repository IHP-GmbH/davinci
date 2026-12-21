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

// What the parts of boolean_engine.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: boolean_engine.cpp, boolean_engine_groups.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "geometry/boolean_engine.hpp"
#include "geometry/merge_snap.hpp"
#include "geometry/polygon_healer.hpp"
#include "geometry/polygon_merger.hpp"
#include "geometry/precise_clipper_union.hpp"
#include "geometry/topology.hpp"
#include "geometry/union_snap_rounding.hpp"
#include "common/grid_math.hpp"
#include "common/types.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>

namespace davinci::geometry {

namespace boolean_engine_detail {}
using namespace boolean_engine_detail;

    using namespace Clipper2Lib;

    void remove_collinear_vertices(Paths64& paths);

namespace boolean_engine_detail {

        // The tile grid of a tiled boolean: square tiles of edge tile_dim,
        // cols x rows of them from the bbox's low corner.
        struct TileLayout {
            int64_t tile_dim = 1000;
            int cols = 1;
            int rows = 1;
        };

        TileLayout choose_tile_layout(int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y,
                                      double target_tiles);

        constexpr size_t kDirectBooleanMaxItems = 2048;

        using BooleanPathPair = std::pair<Paths64, Paths64>;

        inline double boolean_tile_density() {
            // Smaller tiles improve load balancing on large, irregular flat
            // layouts. The previous 2000-item target left too few tiles for
            // high-core-count machines and made the slowest tile dominate.
            constexpr double kDefaultDensity = 1000.0;
            const char* raw = std::getenv("DAVINCI_BOOLEAN_TILE_DENSITY");
            if (raw == nullptr || *raw == '\0') {
                return kDefaultDensity;
            }
            char* end = nullptr;
            const double value = std::strtod(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(value) ||
                value < 16.0 || value > 1'000'000.0) {
                return kDefaultDensity;
            }
            return value;
        }

        inline ClipType clip_type_for(BooleanOp op) {
            switch (op) {
                case BooleanOp::UNION:
                    return ClipType::Union;
                case BooleanOp::INTERSECTION:
                    return ClipType::Intersection;
                case BooleanOp::DIFFERENCE:
                    return ClipType::Difference;
                case BooleanOp::XOR:
                    return ClipType::Xor;
            }
            return ClipType::Union;
        }

        inline Paths64 execute_boolean_direct(
            const Paths64& subject,
            const Paths64& clip,
            BooleanOp op
        ) {
            Clipper64 clipper;
            clipper.PreserveCollinear(false);
            clipper.AddSubject(subject);
            clipper.AddClip(clip);

            // Only the geometry is consumed here, so ask Clipper for flat paths:
            // a PolyTree64 would copy every path twice and have its topology
            // discarded on the next line.
            Paths64 result;
            clipper.Execute(clip_type_for(op), FillRule::NonZero, result);
            remove_collinear_vertices(result);
            return result;
        }

        inline BooleanPathPair execute_andnot_direct(
            const Paths64& subject,
            const Paths64& clip
        ) {
            if (subject.empty()) {
                return {};
            }

            if (clip.empty()) {
                Paths64 not_result = subject;
                remove_collinear_vertices(not_result);
                return {Paths64{}, std::move(not_result)};
            }

            return {
                execute_boolean_direct(subject, clip, BooleanOp::INTERSECTION),
                execute_boolean_direct(subject, clip, BooleanOp::DIFFERENCE)
            };
        }

}  // namespace boolean_engine_detail

}  // namespace davinci::geometry
