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

#include "api/polygon_set.hpp"

#include "api/edge_set.hpp"
#include "geometry/boolean_engine.hpp"
#include "geometry/topology.hpp"
#include "io/polygon_cache_utils.hpp"
#include "machine/math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using davinci::io::PolygonCacheHeader;
using davinci::io::read_polygon_cache_header;
using davinci::io::read_polygon_cache_record;

constexpr size_t kPolygonStreamBufferBytesLocal = 8u * 1024u * 1024u;

struct SnapPathsResultLocal {
    bool changed = false;
};

bool coordinate_fits_i32_local(int64_t value) noexcept {
    return value >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
           value <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
}

bool ongrid_point_fails_local(const Clipper2Lib::Point64& point,
                              int64_t gx_dbu,
                              int64_t gy_dbu) noexcept {
    return (gx_dbu > 0 && (point.x % gx_dbu) != 0) ||
           (gy_dbu > 0 && (point.y % gy_dbu) != 0);
}

bool point_is_collinear_local(const Clipper2Lib::Point64& a,
                              const Clipper2Lib::Point64& b,
                              const Clipper2Lib::Point64& c) noexcept {
    const __int128 abx = static_cast<__int128>(b.x) - static_cast<__int128>(a.x);
    const __int128 aby = static_cast<__int128>(b.y) - static_cast<__int128>(a.y);
    const __int128 bcx = static_cast<__int128>(c.x) - static_cast<__int128>(b.x);
    const __int128 bcy = static_cast<__int128>(c.y) - static_cast<__int128>(b.y);
    return (abx * bcy - aby * bcx) == 0;
}

void compress_grid_path_local(Clipper2Lib::Path64& path) {
    if (path.size() >= 2u && path.front() == path.back()) {
        path.pop_back();
    }

    Clipper2Lib::Path64 deduped;
    deduped.reserve(path.size());
    for (const auto& point : path) {
        if (deduped.empty() || deduped.back() != point) {
            deduped.push_back(point);
        }
    }
    if (deduped.size() >= 2u && deduped.front() == deduped.back()) {
        deduped.pop_back();
    }
    path = std::move(deduped);

    Clipper2Lib::Path64 compacted;
    compacted.reserve(path.size());
    bool changed = true;
    while (changed && path.size() >= 3u) {
        changed = false;
        compacted.clear();
        for (size_t i = 0; i < path.size(); ++i) {
            const size_t prev = (i + path.size() - 1u) % path.size();
            const size_t next = (i + 1u) % path.size();
            if (path[i] == path[prev] ||
                path[i] == path[next] ||
                point_is_collinear_local(path[prev], path[i], path[next])) {
                changed = true;
                continue;
            }
            compacted.push_back(path[i]);
        }
        path.swap(compacted);
    }

    if (path.size() >= 2u && path.front() == path.back()) {
        path.pop_back();
    }
}

int64_t checked_grid_multiple_local(int64_t quotient, int64_t grid) {
    const __int128 wide =
        static_cast<__int128>(quotient) * static_cast<__int128>(grid);
    if (wide < static_cast<__int128>(std::numeric_limits<int64_t>::min()) ||
        wide > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error("snap coordinate is outside int64 range");
    }
    return static_cast<int64_t>(wide);
}

int64_t snap_coordinate_to_grid_local(int64_t value, int64_t grid) {
    if (grid <= 0) {
        return value;
    }

    int64_t quotient = value / grid;
    const int64_t remainder = value % grid;
    if (remainder == 0) {
        return value;
    }

    // A coordinate exactly half a grid off the grid rounds UP on either
    // sign, as the reference does (-25 -> 0 and 25 -> 50 on a grid of 50),
    // never away from zero: a negative remainder moves down only when it is
    // strictly past the half.
    const int64_t abs_remainder = remainder < 0 ? -remainder : remainder;
    const int64_t half = grid / 2;
    if (remainder > 0) {
        if (abs_remainder >= half + (grid % 2)) {
            quotient += 1;
        }
    } else if (abs_remainder > half) {
        quotient -= 1;
    }

    return checked_grid_multiple_local(quotient, grid);
}

SnapPathsResultLocal snap_paths_to_grid_local(Clipper2Lib::Paths64& paths,
                                              int64_t gx_dbu,
                                              int64_t gy_dbu) {
    SnapPathsResultLocal result;
    Clipper2Lib::Paths64 kept_paths;
    kept_paths.reserve(paths.size());

    for (auto& path : paths) {
        const size_t old_size = path.size();
        for (auto& point : path) {
            const int64_t next_x = snap_coordinate_to_grid_local(point.x, gx_dbu);
            const int64_t next_y = snap_coordinate_to_grid_local(point.y, gy_dbu);
            if (next_x != point.x || next_y != point.y) {
                point.x = next_x;
                point.y = next_y;
                result.changed = true;
            }
        }

        compress_grid_path_local(path);
        if (path.size() != old_size) {
            result.changed = true;
        }

        if (path.size() < 3u || Clipper2Lib::Area(path) == 0.0) {
            result.changed = true;
            continue;
        }
        kept_paths.push_back(std::move(path));
    }

    paths = std::move(kept_paths);
    return result;
}

void attach_grid_topology_local(davinci::geometry::LayerPolygons& layer) {
    davinci::geometry::topology::attach_or_throw(layer, "snap");
}

// Visit the off-grid vertices of one stored ring, in ring order. A closing
// repeat of the first point and a vertex equal to its predecessor are not
// vertices. A zero grid switches its axis off.
// O(ring size); allocates nothing.
template <typename VertexVisitor>
void visit_offgrid_vertices_local(const Clipper2Lib::Path64& path,
                                  int64_t gx_dbu,
                                  int64_t gy_dbu,
                                  VertexVisitor visit) {
    size_t n = path.size();
    if (n > 1u && path.front() == path.back()) {
        --n;
    }
    for (size_t i = 0; i < n; ++i) {
        const auto& point = path[i];
        if (n > 1u && point == path[(i + n - 1u) % n]) {
            continue;
        }
        if (ongrid_point_fails_local(point, gx_dbu, gy_dbu)) {
            visit(point);
        }
    }
}

// Visit every stored ring of a layer once, in storage order: the encoded
// cache of an offloaded layer record by record (one ring held at a time),
// otherwise the loaded paths. A cache that cannot be opened or holds no
// header reads as empty, as the marker command always treated it.
template <typename PathVisitor>
void visit_stored_paths_local(bool from_cache,
                              const std::string& cache_path,
                              const Clipper2Lib::Paths64& loaded,
                              PathVisitor visit) {
    if (!from_cache) {
        for (const auto& path : loaded) {
            visit(path);
        }
        return;
    }
    std::ifstream ifs;
    std::vector<char> read_buffer(kPolygonStreamBufferBytesLocal);
    ifs.rdbuf()->pubsetbuf(read_buffer.data(),
                           static_cast<std::streamsize>(read_buffer.size()));
    ifs.open(cache_path, std::ios::binary);
    if (!ifs) {
        return;
    }
    const PolygonCacheHeader header = read_polygon_cache_header(ifs);
    if (!header.ok || header.count == 0) {
        return;
    }
    Clipper2Lib::Path64 scratch_path;
    for (size_t i = 0; i < header.count; ++i) {
        if (!read_polygon_cache_record(ifs, header, i, scratch_path, nullptr, nullptr)) {
            throw std::runtime_error("ongrid failed to read offloaded polygon cache");
        }
        visit(scratch_path);
    }
}

} // namespace

namespace davinci::api {

std::unique_ptr<EdgeSet> PolygonSet::ongrid(int64_t gx_dbu, int64_t gy_dbu) {
    if (gx_dbu < 0 || gy_dbu < 0) {
        throw std::runtime_error("ongrid expects non-negative grid values");
    }

    resolve_pending_translation_if_needed();
    auto markers = std::make_unique<EdgeSet>(data.layer_key, false);
    if ((gx_dbu == 0 && gy_dbu == 0) || size() == 0) {
        markers->finalize_writes();
        return markers;
    }

    constexpr size_t kMarkerFlushCount = 131072;
    std::vector<int32_t> coord_buffer;
    coord_buffer.reserve(kMarkerFlushCount * 4u);

    auto flush_markers = [&]() {
        if (coord_buffer.empty()) {
            return;
        }
        markers->append_raw_edges(
            coord_buffer.data(),
            coord_buffer.size() / 4u,
            nullptr
        );
        coord_buffer.clear();
    };

    auto append_marker = [&](const Clipper2Lib::Point64& point) {
        if (!coordinate_fits_i32_local(point.x) || !coordinate_fits_i32_local(point.y)) {
            throw std::runtime_error("ongrid marker coordinate is outside int32 range");
        }

        const int32_t x = static_cast<int32_t>(point.x);
        const int32_t y = static_cast<int32_t>(point.y);
        coord_buffer.push_back(x);
        coord_buffer.push_back(y);
        coord_buffer.push_back(x);
        coord_buffer.push_back(y);

        if ((coord_buffer.size() / 4u) >= kMarkerFlushCount) {
            flush_markers();
        }
    };

    const bool from_cache = is_offloaded && !is_streaming;
    if (!from_cache) {
        ensure_loaded();
    }
    visit_stored_paths_local(from_cache, cache_path, data.paths,
        [&](const Clipper2Lib::Path64& path) {
            visit_offgrid_vertices_local(path, gx_dbu, gy_dbu, append_marker);
        });

    flush_markers();
    markers->finalize_writes();
    return markers;
}

std::vector<int64_t> PolygonSet::ongrid_points(int64_t gx_dbu, int64_t gy_dbu) {
    if (gx_dbu < 0 || gy_dbu < 0) {
        throw std::runtime_error("ongrid expects non-negative grid values");
    }

    resolve_pending_translation_if_needed();
    std::vector<int64_t> points;
    if ((gx_dbu == 0 && gy_dbu == 0) || size() == 0) {
        return points;
    }
    auto append_point = [&](const Clipper2Lib::Point64& p) {
        points.insert(points.end(), {p.x, p.y, p.x, p.y});
    };
    if (is_offloaded && !is_streaming) {
        // One record at a time: the answer is all this holds.
        visit_stored_paths_local(true, cache_path, data.paths,
            [&](const Clipper2Lib::Path64& path) {
                visit_offgrid_vertices_local(path, gx_dbu, gy_dbu, append_point);
            });
        return points;
    }

    // Loaded rings: count each ring's markers, turn the counts into output
    // windows with the math interface's exclusive scan, then write every
    // window -- two parallel passes over the rings, the answer in storage
    // order, 16 B a ring of scratch.
    ensure_loaded();
    const auto& paths = data.paths;
    const auto rings = static_cast<std::int64_t>(paths.size());
    if (rings == 0) {
        return points;
    }
    std::vector<std::int64_t> counts(paths.size(), 0), offsets(paths.size(), 0);
#pragma omp parallel for schedule(guided)
    for (std::int64_t r = 0; r < rings; ++r) {
        std::int64_t count = 0;
        visit_offgrid_vertices_local(paths[r], gx_dbu, gy_dbu,
                                     [&](const Clipper2Lib::Point64&) { count += 4; });
        counts[r] = count;
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::string why;
    if (!davinci::machine::math::make_cpu_backend(threads)->exclusive_scan(
            counts.data(), offsets.data(), rings, why)) {
        throw std::runtime_error("ongrid: marker offsets: " + why);
    }
    points.resize(static_cast<size_t>(offsets.back() + counts.back()));
#pragma omp parallel for schedule(guided)
    for (std::int64_t r = 0; r < rings; ++r) {
        size_t at = static_cast<size_t>(offsets[r]);
        visit_offgrid_vertices_local(paths[r], gx_dbu, gy_dbu,
            [&](const Clipper2Lib::Point64& p) {
                points[at++] = p.x; points[at++] = p.y;
                points[at++] = p.x; points[at++] = p.y;
            });
    }
    return points;
}

PolygonSet& PolygonSet::snap(int64_t gx_dbu, int64_t gy_dbu) {
    if (gx_dbu < 0 || gy_dbu < 0) {
        throw std::runtime_error("snap expects non-negative grid values");
    }
    if (gx_dbu == 0 && gy_dbu == 0) {
        return *this;
    }

    resolve_pending_translation_if_needed();
    ensure_loaded();
    if (data.paths.empty()) {
        return *this;
    }

    Clipper2Lib::Paths64 snapped_paths = data.paths;
    const SnapPathsResultLocal snap_result =
        snap_paths_to_grid_local(snapped_paths, gx_dbu, gy_dbu);
    if (!snap_result.changed && data.merge_normalized && data.has_valid_topology()) {
        return *this;
    }

    davinci::geometry::LayerPolygons res_layer;
    res_layer.layer_key = data.layer_key;
    res_layer.paths = davinci::geometry::BooleanEngine::compute_union(
        snapped_paths,
        Clipper2Lib::Paths64{}
    );
    if (!res_layer.paths.empty()) {
        attach_grid_topology_local(res_layer);
        res_layer.merge_normalized = true;
    } else {
        res_layer.invalidate_topology();
    }

    data = std::move(res_layer);
    is_offloaded = false;
    is_streaming = false;
    m_streaming_count = data.paths.size();
    m_pending_scale_value = 1.0L;
    m_pending_cos_value = 1.0L;
    m_pending_sin_value = 0.0L;
    m_pending_tx_dbu = 0.0L;
    m_pending_ty_dbu = 0.0L;
    invalidate_density_cache();
    return *this;
}

std::unique_ptr<PolygonSet> PolygonSet::snapped(int64_t gx_dbu, int64_t gy_dbu) {
    auto out = dup();
    out->snap(gx_dbu, gy_dbu);
    out->set_derived_layer(true);
    return out;
}

} // namespace davinci::api
