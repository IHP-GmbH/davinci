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

#include "api/edge_set.hpp"
#include "api/angle_filter.hpp"
#include "api/polygon_set.hpp"
#include "common/numeric_utils.hpp"
#include "filtering/edge_relation.hpp"
#include "io/stream_reader.hpp"
#include "io/memory_cache.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/topology.hpp"
#include "operations/edge_boolean_operation.hpp"
#include "operations/edge_extended_operation.hpp"
#include "operations/edge_polygon_set_clip_operation.hpp"
#include "operations/edge_segment_operation.hpp"
#include "operations/move_operation.hpp"
#include "operations/rotate_operation.hpp"
#include "operations/scale_operation.hpp"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <malloc.h>
#include <filesystem>
#include <fstream>
#include <ios>
#include <vector>
#include <stdexcept>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cerrno>
#include <sys/mman.h>
#include <sys/resource.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr size_t kAngleFilterChunkEdges = 262144;
constexpr size_t kEdgeJoinChunkEdges = 262144;

// A new in-memory edge cache (io/memory_cache.hpp): its path, and its
// descriptor in `fd`. One descriptor per live cache (its write handle is
// closed by finalize_writes). Throws std::ios_base::failure -- an OSError in
// Python, where the route hands the call to the command's interface, which
// refuses it -- past the cache budget.
std::string edge_cache_path(const char* name, int& fd) {
    fd = davinci::io::open_memory_cache(name);
    return davinci::io::memory_cache_path(fd);
}

long double edge_length_from_coords(int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
    const int64_t dx = static_cast<int64_t>(x2) - static_cast<int64_t>(x1);
    const int64_t dy = static_cast<int64_t>(y2) - static_cast<int64_t>(y1);

    if (dx == 0) {
        return static_cast<long double>(std::llabs(dy));
    }
    if (dy == 0) {
        return static_cast<long double>(std::llabs(dx));
    }

    const long double dx_ld = static_cast<long double>(dx);
    const long double dy_ld = static_cast<long double>(dy);
    return std::sqrt((dx_ld * dx_ld) + (dy_ld * dy_ld));
}

int64_t extent_min_coord_local(int64_t value, double enlargement_dbu) {
    return static_cast<int64_t>(
        std::floor(static_cast<double>(value) - enlargement_dbu)
    );
}

int64_t extent_max_coord_local(int64_t value, double enlargement_dbu) {
    return static_cast<int64_t>(
        std::ceil(static_cast<double>(value) + enlargement_dbu)
    );
}

int64_t round_half_up_to_int64_local(long double value, const char* context) {
    constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
    constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
    if (value < kInt64Min || value > kInt64Max) {
        throw std::runtime_error(std::string("extent_refs caused int64 overflow on ") + context);
    }
    return static_cast<int64_t>(std::floor(value + 0.5L));
}

void validate_extent_ref_fractions_local(double fx1, double fy1, double fx2, double fy2) {
    if (!std::isfinite(fx1) ||
        !std::isfinite(fy1) ||
        !std::isfinite(fx2) ||
        !std::isfinite(fy2)) {
        throw std::runtime_error("extent_refs expects finite relative coordinates");
    }
}

void normalize_edge_relation_count_bounds_local(
    const char* method,
    int64_t& min_count,
    int64_t& max_count
) {
    if (min_count < 0 || max_count < 0) {
        throw std::runtime_error(std::string(method) + " expects non-negative counts");
    }
    if (min_count < 1) {
        min_count = 1;
    }
}

int64_t extent_ref_coord_local(int64_t min_coord, int64_t max_coord, double fraction, const char* axis) {
    if (!std::isfinite(fraction)) {
        throw std::runtime_error("extent_refs expects finite relative coordinates");
    }

    const long double min_val = static_cast<long double>(min_coord);
    const long double max_val = static_cast<long double>(max_coord);
    const long double span = max_val - min_val;
    return round_half_up_to_int64_local(
        min_val + span * static_cast<long double>(fraction),
        axis
    );
}

Clipper2Lib::Path64 make_extent_box_path_local(
    int64_t min_x,
    int64_t min_y,
    int64_t max_x,
    int64_t max_y
) {
    Clipper2Lib::Path64 path;
    path.reserve(4);
    if (min_x == max_x && min_y != max_y) {
        path.push_back(Clipper2Lib::Point64(min_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, max_y));
        path.push_back(Clipper2Lib::Point64(max_x, max_y));
        path.push_back(Clipper2Lib::Point64(min_x, min_y));
        return path;
    }

    path.push_back(Clipper2Lib::Point64(min_x, min_y));
    path.push_back(Clipper2Lib::Point64(max_x, min_y));
    path.push_back(Clipper2Lib::Point64(max_x, max_y));
    path.push_back(Clipper2Lib::Point64(min_x, max_y));
    return path;
}

bool extent_ref_request_is_degenerate_local(double fx1, double fy1, double fx2, double fy2) {
    return fx1 == fx2 || fy1 == fy2;
}

template <typename Visitor>
void visit_edge_extent_ref_bounds_local(const std::string& edge_cache_path,
                                        size_t total_edges,
                                        Visitor visitor) {
    if (total_edges == 0) {
        return;
    }

    std::ifstream edge_in(edge_cache_path, std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("extent_refs failed to open edge cache for reading");
    }

    std::vector<int32_t> coords(kAngleFilterChunkEdges * 4u, 0);
    const std::streamsize coord_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    size_t processed = 0;
    while (edge_in && processed < total_edges) {
        const size_t remaining = total_edges - processed;
        const size_t edges_to_read = std::min(kAngleFilterChunkEdges, remaining);
        const std::streamsize bytes_to_read =
            static_cast<std::streamsize>(edges_to_read * 4u * sizeof(int32_t));
        edge_in.read(reinterpret_cast<char*>(coords.data()), bytes_to_read);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % coord_bytes_per_record) != 0) {
            throw std::runtime_error("extent_refs encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
        for (size_t i = 0; i < edges_read; ++i) {
            const size_t off = i * 4u;
            const int64_t x1 = coords[off];
            const int64_t y1 = coords[off + 1u];
            const int64_t x2 = coords[off + 2u];
            const int64_t y2 = coords[off + 3u];
            visitor(
                std::min(x1, x2),
                std::min(y1, y2),
                std::max(x1, x2),
                std::max(y1, y2)
            );
        }
        processed += edges_read;
    }

    if (processed != total_edges) {
        throw std::runtime_error("extent_refs encountered truncated edge cache");
    }
}

std::unique_ptr<davinci::api::EdgeSet> filter_edges_with_selector(
    davinci::api::EdgeSet& source,
    const davinci::api::detail::AngleSelector& selector,
    bool inverse = false
) {
    using davinci::api::detail::edge_matches_angle;
    using davinci::api::detail::validate_angle_selector;

    validate_angle_selector(selector);
    source.finalize_writes();

    auto output = std::make_unique<davinci::api::EdgeSet>(
        source.layer_key(),
        source.has_poly_ids(),
        source.has_properties()
    );
    if (source.has_properties()) {
        output->set_property_sets(source.property_sets());
    }
    if (source.size() == 0) {
        output->finalize_writes();
        return output;
    }

    std::ifstream edge_in(source.path(), std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("with_angle failed to open edge cache for reading");
    }

    const bool has_poly_ids = source.has_poly_ids();
    const bool has_properties = source.has_properties();
    std::ifstream ids_in;
    if (has_poly_ids) {
        ids_in.open(source.poly_ids_path(), std::ios::binary);
        if (!ids_in) {
            throw std::runtime_error("with_angle failed to open polygon-id cache for reading");
        }
    }
    std::ifstream prop_ids_in;
    if (has_properties) {
        prop_ids_in.open(source.property_ids_path(), std::ios::binary);
        if (!prop_ids_in) {
            throw std::runtime_error("with_angle failed to open property-id cache for reading");
        }
    }

    std::vector<int32_t> in_coords(kAngleFilterChunkEdges * 4u, 0);
    std::vector<int32_t> in_ids(kAngleFilterChunkEdges, 0);
    std::vector<int32_t> in_prop_ids(kAngleFilterChunkEdges, -1);
    std::vector<int32_t> out_coords;
    std::vector<int32_t> out_ids;
    std::vector<int32_t> out_prop_ids;
    out_coords.reserve(kAngleFilterChunkEdges * 4u);
    if (has_poly_ids) {
        out_ids.reserve(kAngleFilterChunkEdges);
    }
    if (has_properties) {
        out_prop_ids.reserve(kAngleFilterChunkEdges);
    }

    auto flush_output = [&]() {
        if (out_coords.empty()) {
            return;
        }
        const size_t edge_count = out_coords.size() / 4u;
        output->append_raw_edges(
            out_coords.data(),
            edge_count,
            has_poly_ids ? out_ids.data() : nullptr,
            has_properties ? out_prop_ids.data() : nullptr
        );
        out_coords.clear();
        out_ids.clear();
        out_prop_ids.clear();
    };

    const std::streamsize edge_chunk_bytes =
        static_cast<std::streamsize>(in_coords.size() * sizeof(int32_t));
    const std::streamsize edge_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    while (edge_in) {
        edge_in.read(reinterpret_cast<char*>(in_coords.data()), edge_chunk_bytes);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % edge_bytes_per_record) != 0) {
            throw std::runtime_error("with_angle encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / edge_bytes_per_record);
        if (has_poly_ids) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            ids_in.read(reinterpret_cast<char*>(in_ids.data()), ids_bytes);
            if (ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("with_angle encountered truncated polygon-id cache");
            }
        }
        if (has_properties) {
            const std::streamsize prop_ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            prop_ids_in.read(reinterpret_cast<char*>(in_prop_ids.data()), prop_ids_bytes);
            if (prop_ids_in.gcount() != prop_ids_bytes) {
                throw std::runtime_error("with_angle encountered truncated property-id cache");
            }
        }

        for (size_t i = 0; i < edges_read; ++i) {
            const size_t off = i * 4u;
            const int32_t x1 = in_coords[off];
            const int32_t y1 = in_coords[off + 1u];
            const int32_t x2 = in_coords[off + 2u];
            const int32_t y2 = in_coords[off + 3u];

            const bool matches = edge_matches_angle(x1, y1, x2, y2, selector);
            if ((x1 == x2 && y1 == y2) || matches == inverse) {
                continue;
            }

            out_coords.push_back(x1);
            out_coords.push_back(y1);
            out_coords.push_back(x2);
            out_coords.push_back(y2);
            if (has_poly_ids) {
                out_ids.push_back(in_ids[i]);
            }
            if (has_properties) {
                out_prop_ids.push_back(in_prop_ids[i]);
            }

            if ((out_coords.size() / 4u) >= kAngleFilterChunkEdges) {
                flush_output();
            }
        }
    }

    flush_output();
    output->finalize_writes();
    return output;
}

int32_t append_edge_set_into_output(
    davinci::api::EdgeSet& source,
    davinci::api::EdgeSet& output,
    bool output_has_poly_ids,
    int32_t polygon_id_shift,
    bool output_has_properties,
    int32_t property_id_shift
) {
    source.finalize_writes();
    if (source.size() == 0) {
        return -1;
    }

    std::ifstream edge_in(source.path(), std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("join failed to open edge cache for reading");
    }

    const bool source_has_poly_ids = source.has_poly_ids();
    const bool source_has_properties = source.has_properties();
    std::ifstream ids_in;
    if (source_has_poly_ids) {
        ids_in.open(source.poly_ids_path(), std::ios::binary);
        if (!ids_in) {
            throw std::runtime_error("join failed to open polygon-id cache for reading");
        }
    }
    std::ifstream prop_ids_in;
    if (source_has_properties) {
        prop_ids_in.open(source.property_ids_path(), std::ios::binary);
        if (!prop_ids_in) {
            throw std::runtime_error("join failed to open property-id cache for reading");
        }
    }

    std::vector<int32_t> coords(kEdgeJoinChunkEdges * 4u, 0);
    std::vector<int32_t> ids(kEdgeJoinChunkEdges, -1);
    std::vector<int32_t> prop_ids(kEdgeJoinChunkEdges, -1);
    std::vector<int32_t> output_ids;
    std::vector<int32_t> output_prop_ids;
    if (output_has_poly_ids) {
        output_ids.resize(kEdgeJoinChunkEdges, -1);
    }
    if (output_has_properties) {
        output_prop_ids.resize(kEdgeJoinChunkEdges, -1);
    }

    const std::streamsize coord_chunk_bytes =
        static_cast<std::streamsize>(coords.size() * sizeof(int32_t));
    const std::streamsize coord_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));
    int32_t max_seen_polygon_id = -1;

    while (edge_in) {
        edge_in.read(reinterpret_cast<char*>(coords.data()), coord_chunk_bytes);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % coord_bytes_per_record) != 0) {
            throw std::runtime_error("join encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
        const int32_t* ids_ptr = nullptr;
        const int32_t* prop_ids_ptr = nullptr;

        if (output_has_poly_ids) {
            if (source_has_poly_ids) {
                const std::streamsize ids_bytes =
                    static_cast<std::streamsize>(edges_read * sizeof(int32_t));
                ids_in.read(reinterpret_cast<char*>(ids.data()), ids_bytes);
                if (ids_in.gcount() != ids_bytes) {
                    throw std::runtime_error("join encountered truncated polygon-id cache");
                }

                for (size_t i = 0; i < edges_read; ++i) {
                    const int32_t raw_id = ids[i];
                    if (raw_id >= 0) {
                        max_seen_polygon_id = std::max(max_seen_polygon_id, raw_id);
                    }

                    int32_t shifted_id = raw_id;
                    if (raw_id >= 0 && polygon_id_shift != 0) {
                        if (raw_id > std::numeric_limits<int32_t>::max() - polygon_id_shift) {
                            throw std::runtime_error("join polygon-id shift overflow");
                        }
                        shifted_id = raw_id + polygon_id_shift;
                    }
                    output_ids[i] = shifted_id;
                }
            } else {
                std::fill(output_ids.begin(), output_ids.begin() + edges_read, -1);
            }
            ids_ptr = output_ids.data();
        }

        if (output_has_properties) {
            if (source_has_properties) {
                const std::streamsize prop_ids_bytes =
                    static_cast<std::streamsize>(edges_read * sizeof(int32_t));
                prop_ids_in.read(reinterpret_cast<char*>(prop_ids.data()), prop_ids_bytes);
                if (prop_ids_in.gcount() != prop_ids_bytes) {
                    throw std::runtime_error("join encountered truncated property-id cache");
                }

                for (size_t i = 0; i < edges_read; ++i) {
                    const int32_t raw_id = prop_ids[i];
                    int32_t shifted_id = raw_id;
                    if (raw_id >= 0 && property_id_shift != 0) {
                        if (raw_id > std::numeric_limits<int32_t>::max() - property_id_shift) {
                            throw std::runtime_error("join property-id shift overflow");
                        }
                        shifted_id = raw_id + property_id_shift;
                    }
                    output_prop_ids[i] = shifted_id;
                }
            } else {
                std::fill(output_prop_ids.begin(), output_prop_ids.begin() + edges_read, -1);
            }
            prop_ids_ptr = output_prop_ids.data();
        }

        output.append_raw_edges(coords.data(), edges_read, ids_ptr, prop_ids_ptr);
    }

    return max_seen_polygon_id;
}

}  // namespace

namespace davinci::api {

EdgeSet::EdgeSet(uint32_t layer_key, bool with_polygon_ids, bool with_properties)
    : m_layer_key(layer_key),
      m_has_poly_ids(with_polygon_ids),
      m_has_properties(with_properties) {
    // A CACHE THAT CANNOT BE MADE leaves none of the others open: the
    // destructor of a half-built set never runs.
    try {
        m_cache_path = edge_cache_path("dv_edges", m_edge_fd);
        if (m_has_poly_ids) {
            m_poly_ids_cache_path = edge_cache_path("dv_edge_poly_ids", m_poly_ids_fd);
        }
        if (m_has_properties) {
            m_property_ids_cache_path = edge_cache_path("dv_edge_property_ids", m_property_ids_fd);
        }
        ensure_files_open();
    } catch (...) {
        close_files();
        davinci::io::close_memory_cache(m_edge_fd);
        davinci::io::close_memory_cache(m_poly_ids_fd);
        davinci::io::close_memory_cache(m_property_ids_fd);
        throw;
    }
}

EdgeSet::~EdgeSet() {
    close_files();
    davinci::io::close_memory_cache(m_edge_fd);
    davinci::io::close_memory_cache(m_poly_ids_fd);
    davinci::io::close_memory_cache(m_property_ids_fd);
}

void EdgeSet::ensure_files_open() {
    if (!m_edge_file) {
        m_edge_file = std::fopen(m_cache_path.c_str(), "wb");
        if (!m_edge_file) {
            throw std::ios_base::failure("EdgeSet: failed to open edge cache file for writing");
        }
        m_edge_file_buffer.resize(4u * 1024u * 1024u);
        std::setvbuf(m_edge_file, m_edge_file_buffer.data(), _IOFBF, m_edge_file_buffer.size());
    }

    if (m_has_poly_ids && !m_poly_ids_file) {
        m_poly_ids_file = std::fopen(m_poly_ids_cache_path.c_str(), "wb");
        if (!m_poly_ids_file) {
            throw std::ios_base::failure("EdgeSet: failed to open polygon-id cache file for writing");
        }
        m_poly_ids_file_buffer.resize(1u * 1024u * 1024u);
        std::setvbuf(m_poly_ids_file, m_poly_ids_file_buffer.data(), _IOFBF, m_poly_ids_file_buffer.size());
    }

    if (m_has_properties && !m_property_ids_file) {
        m_property_ids_file = std::fopen(m_property_ids_cache_path.c_str(), "wb");
        if (!m_property_ids_file) {
            throw std::ios_base::failure("EdgeSet: failed to open property-id cache file for writing");
        }
        m_property_ids_file_buffer.resize(1u * 1024u * 1024u);
        std::setvbuf(
            m_property_ids_file,
            m_property_ids_file_buffer.data(),
            _IOFBF,
            m_property_ids_file_buffer.size()
        );
    }
}

void EdgeSet::close_files() {
    if (m_edge_file) {
        std::fclose(m_edge_file);
        m_edge_file = nullptr;
    }
    if (m_poly_ids_file) {
        std::fclose(m_poly_ids_file);
        m_poly_ids_file = nullptr;
    }
    if (m_property_ids_file) {
        std::fclose(m_property_ids_file);
        m_property_ids_file = nullptr;
    }
}

void EdgeSet::forget() {
    if (m_is_forgotten) {
        return;
    }
    close_files();
    davinci::io::close_memory_cache(m_edge_fd);
    davinci::io::close_memory_cache(m_poly_ids_fd);
    davinci::io::close_memory_cache(m_property_ids_fd);
    std::vector<char>().swap(m_edge_file_buffer);
    std::vector<char>().swap(m_poly_ids_file_buffer);
    std::vector<char>().swap(m_property_ids_file_buffer);
    std::vector<davinci::geometry::OutputPropertySet>().swap(m_property_sets);
    m_total_edges = 0;
    m_bbox_valid = false;
    m_is_forgotten = true;
    malloc_trim(0);
}

void EdgeSet::append_raw_edges(const int32_t* edge_coords,
                               size_t edge_count,
                               const int32_t* polygon_ids,
                               const int32_t* property_set_indices) {
    if (!edge_coords || edge_count == 0) return;
    ensure_files_open();

    const size_t coord_items = edge_count * 4u;
    const size_t coords_written = std::fwrite(
        edge_coords,
        sizeof(int32_t),
        coord_items,
        m_edge_file
    );
    if (coords_written != coord_items) {
        throw std::runtime_error("EdgeSet: failed writing edge coordinates");
    }

    if (m_has_poly_ids) {
        std::vector<int32_t> empty_ids;
        const int32_t* ids_ptr = polygon_ids;
        if (!ids_ptr) {
            empty_ids.assign(edge_count, -1);
            ids_ptr = empty_ids.data();
        }
        const size_t ids_written = std::fwrite(
            ids_ptr,
            sizeof(int32_t),
            edge_count,
            m_poly_ids_file
        );
        if (ids_written != edge_count) {
            throw std::runtime_error("EdgeSet: failed writing polygon ids");
        }
    }

    if (m_has_properties) {
        std::vector<int32_t> empty_property_ids;
        const int32_t* prop_ptr = property_set_indices;
        if (!prop_ptr) {
            empty_property_ids.assign(edge_count, -1);
            prop_ptr = empty_property_ids.data();
        }
        const size_t ids_written = std::fwrite(
            prop_ptr,
            sizeof(int32_t),
            edge_count,
            m_property_ids_file
        );
        if (ids_written != edge_count) {
            throw std::runtime_error("EdgeSet: failed writing property ids");
        }
    }

    if (m_bbox_valid) {
        for (size_t i = 0; i < edge_count; ++i) {
            const size_t off = i * 4u;
            m_bbox.update(edge_coords[off], edge_coords[off + 1u]);
            m_bbox.update(edge_coords[off + 2u], edge_coords[off + 3u]);
        }
    }
    m_total_edges += edge_count;
}

void EdgeSet::finalize_writes() {
    close_files();
    std::vector<char>().swap(m_edge_file_buffer);
    std::vector<char>().swap(m_poly_ids_file_buffer);
    std::vector<char>().swap(m_property_ids_file_buffer);
}

void EdgeSet::drop_polygon_ids() {
    if (!m_has_poly_ids) {
        return;
    }
    // The id stream is closed before its memory goes, so no buffered write
    // lands in a cache that no longer exists; every reader asks
    // has_poly_ids() first, as it does of a set made without ids.
    if (m_poly_ids_file) {
        std::fclose(m_poly_ids_file);
        m_poly_ids_file = nullptr;
    }
    std::vector<char>().swap(m_poly_ids_file_buffer);
    davinci::io::close_memory_cache(m_poly_ids_fd);
    m_poly_ids_cache_path.clear();
    m_has_poly_ids = false;
}


void EdgeSet::set_property_sets(std::vector<davinci::geometry::OutputPropertySet> property_sets) {
    if (!m_has_properties && !property_sets.empty()) {
        throw std::runtime_error("EdgeSet: cannot attach property sets without property sidecar");
    }
    m_property_sets = std::move(property_sets);
}

void EdgeSet::append_edges(const davinci::geometry::LayerEdges& edges) {
    if (edges.empty()) return;

    std::vector<int32_t> buffer;
    buffer.reserve(edges.size() * 4u);
    std::vector<int32_t> ids_buffer;
    if (m_has_poly_ids) {
        ids_buffer.reserve(edges.size());
    }

    for (const auto& e : edges) {
        buffer.push_back(static_cast<int32_t>(e.p1.x));
        buffer.push_back(static_cast<int32_t>(e.p1.y));
        buffer.push_back(static_cast<int32_t>(e.p2.x));
        buffer.push_back(static_cast<int32_t>(e.p2.y));
        if (m_has_poly_ids) {
            ids_buffer.push_back(e.polygon_id);
        }
    }

    append_raw_edges(
        buffer.data(),
        edges.size(),
        m_has_poly_ids ? ids_buffer.data() : nullptr
    );
}

double EdgeSet::total_length_dbu() {
    finalize_writes();
    if (m_total_edges == 0) {
        return 0.0;
    }

    const size_t expected_coord_count = m_total_edges * 4u;

    try {
        davinci::io::StreamReader reader(m_cache_path);
        const size_t available_bytes = reader.size();
        const size_t expected_bytes = expected_coord_count * sizeof(int32_t);
        if (available_bytes < expected_bytes) {
            throw std::runtime_error("length encountered truncated edge cache");
        }

        const int32_t* coords = reinterpret_cast<const int32_t*>(reader.data());
        long double total = 0.0L;
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:total) schedule(static) if(m_total_edges >= 262144)
        for (int64_t i = 0; i < static_cast<int64_t>(m_total_edges); ++i) {
            const size_t off = static_cast<size_t>(i) * 4u;
            total += edge_length_from_coords(
                coords[off],
                coords[off + 1u],
                coords[off + 2u],
                coords[off + 3u]
            );
        }
#else
        for (size_t i = 0; i < m_total_edges; ++i) {
            const size_t off = i * 4u;
            total += edge_length_from_coords(
                coords[off],
                coords[off + 1u],
                coords[off + 2u],
                coords[off + 3u]
            );
        }
#endif
        return static_cast<double>(total);
    } catch (const std::exception&) {
        std::ifstream edge_in(m_cache_path, std::ios::binary);
        if (!edge_in) {
            throw std::runtime_error("length failed to open edge cache for reading");
        }

        std::vector<int32_t> coords(kAngleFilterChunkEdges * 4u, 0);
        const std::streamsize coord_bytes_per_record =
            static_cast<std::streamsize>(4u * sizeof(int32_t));

        long double total = 0.0L;
        size_t processed = 0;
        while (edge_in && processed < m_total_edges) {
            const size_t remaining = m_total_edges - processed;
            const size_t edges_to_read = std::min(kAngleFilterChunkEdges, remaining);
            const std::streamsize bytes_to_read =
                static_cast<std::streamsize>(edges_to_read * 4u * sizeof(int32_t));
            edge_in.read(reinterpret_cast<char*>(coords.data()), bytes_to_read);
            const std::streamsize read_bytes = edge_in.gcount();
            if (read_bytes <= 0) {
                break;
            }

            if ((read_bytes % coord_bytes_per_record) != 0) {
                throw std::runtime_error("length encountered truncated edge cache");
            }

            const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
            for (size_t i = 0; i < edges_read; ++i) {
                const size_t off = i * 4u;
                total += edge_length_from_coords(
                    coords[off],
                    coords[off + 1u],
                    coords[off + 2u],
                    coords[off + 3u]
                );
            }
            processed += edges_read;
        }

        if (processed != m_total_edges) {
            throw std::runtime_error("length encountered truncated edge cache");
        }
        return static_cast<double>(total);
    }
}

davinci::common::BBox EdgeSet::compute_bbox_from_cache() const {
    davinci::common::BBox out;
    if (m_total_edges == 0) {
        return out;
    }

    std::ifstream edge_in(m_cache_path, std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("bbox failed to open edge cache for reading");
    }

    std::vector<int32_t> coords(kAngleFilterChunkEdges * 4u, 0);
    const std::streamsize coord_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    size_t processed = 0;
    while (edge_in && processed < m_total_edges) {
        const size_t remaining = m_total_edges - processed;
        const size_t edges_to_read = std::min(kAngleFilterChunkEdges, remaining);
        const std::streamsize bytes_to_read =
            static_cast<std::streamsize>(edges_to_read * 4u * sizeof(int32_t));
        edge_in.read(reinterpret_cast<char*>(coords.data()), bytes_to_read);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % coord_bytes_per_record) != 0) {
            throw std::runtime_error("bbox encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
        for (size_t i = 0; i < edges_read; ++i) {
            const size_t off = i * 4u;
            out.update(coords[off], coords[off + 1u]);
            out.update(coords[off + 2u], coords[off + 3u]);
        }
        processed += edges_read;
    }

    if (processed != m_total_edges) {
        throw std::runtime_error("bbox encountered truncated edge cache");
    }
    return out;
}

davinci::common::BBox EdgeSet::bbox() {
    finalize_writes();
    if (!m_bbox_valid) {
        m_bbox = compute_bbox_from_cache();
        m_bbox_valid = true;
    }
    return m_bbox;
}

    std::unique_ptr<EdgeSet> EdgeSet::with_angle_range(double min_val, double max_val, bool absolute) {
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Range;
        selector.min_deg = min_val;
        selector.max_deg = max_val;
        selector.absolute = absolute;
        return filter_edges_with_selector(*this, selector, false);
    }

    std::unique_ptr<EdgeSet> EdgeSet::with_angle_value(double value, bool absolute) {
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Exact;
        selector.min_deg = value;
        selector.absolute = absolute;
        return filter_edges_with_selector(*this, selector, false);
    }

    std::unique_ptr<EdgeSet> EdgeSet::with_angle_preset(int32_t preset) {
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Preset;
    selector.absolute = false;

    if (preset == static_cast<int32_t>(detail::AnglePreset::Ortho)) {
        selector.preset = detail::AnglePreset::Ortho;
    } else if (preset == static_cast<int32_t>(detail::AnglePreset::Diagonal)) {
        selector.preset = detail::AnglePreset::Diagonal;
    } else if (preset == static_cast<int32_t>(detail::AnglePreset::DiagonalOnly)) {
        selector.preset = detail::AnglePreset::DiagonalOnly;
        } else {
            throw std::runtime_error("with_angle expects a valid preset");
        }

        return filter_edges_with_selector(*this, selector, false);
    }

    std::unique_ptr<EdgeSet> EdgeSet::without_angle_range(double min_val, double max_val, bool absolute) {
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Range;
        selector.min_deg = min_val;
        selector.max_deg = max_val;
        selector.absolute = absolute;
        return filter_edges_with_selector(*this, selector, true);
    }

    std::unique_ptr<EdgeSet> EdgeSet::without_angle_value(double value, bool absolute) {
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Exact;
        selector.min_deg = value;
        selector.absolute = absolute;
        return filter_edges_with_selector(*this, selector, true);
    }

    std::unique_ptr<EdgeSet> EdgeSet::without_angle_preset(int32_t preset) {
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

        return filter_edges_with_selector(*this, selector, true);
    }

std::unique_ptr<EdgeSet> EdgeSet::clone_storage(bool include_properties, const char* operation_name) {
    finalize_writes();

    const bool clone_properties = include_properties && m_has_properties;
    auto out = std::make_unique<EdgeSet>(m_layer_key, m_has_poly_ids, clone_properties);
    out->finalize_writes();

    if (m_total_edges > 0) {
        // By stream, not std::filesystem::copy_file: both ends may be
        // /proc/self/fd names of memfds.
        davinci::io::copy_cache_contents(m_cache_path, out->m_cache_path, operation_name);
        if (m_has_poly_ids) {
            davinci::io::copy_cache_contents(m_poly_ids_cache_path, out->m_poly_ids_cache_path, operation_name);
        }
        if (clone_properties) {
            davinci::io::copy_cache_contents(m_property_ids_cache_path, out->m_property_ids_cache_path, operation_name);
        }
    }

    out->m_total_edges = m_total_edges;
    out->m_bbox = m_bbox;
    out->m_bbox_valid = m_bbox_valid;
    if (clone_properties) {
        out->m_property_sets = m_property_sets;
    }
    return out;
}

std::unique_ptr<EdgeSet> EdgeSet::dup() {
    return clone_storage(true, "dup");
}

std::unique_ptr<EdgeSet> EdgeSet::select_by_mask(const std::vector<uint8_t>& keep) {
    finalize_writes();

    if (keep.size() != m_total_edges) {
        throw std::runtime_error("select mask size does not match edge count");
    }

    auto output = std::make_unique<EdgeSet>(m_layer_key, m_has_poly_ids, m_has_properties);
    if (m_has_properties) {
        output->set_property_sets(m_property_sets);
    }

    if (m_total_edges == 0) {
        output->finalize_writes();
        return output;
    }

    std::ifstream edge_in(m_cache_path, std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("select failed to open edge cache for reading");
    }

    std::ifstream poly_ids_in;
    if (m_has_poly_ids) {
        poly_ids_in.open(m_poly_ids_cache_path, std::ios::binary);
        if (!poly_ids_in) {
            throw std::runtime_error("select failed to open polygon-id cache for reading");
        }
    }

    std::ifstream prop_ids_in;
    if (m_has_properties) {
        prop_ids_in.open(m_property_ids_cache_path, std::ios::binary);
        if (!prop_ids_in) {
            throw std::runtime_error("select failed to open property-id cache for reading");
        }
    }

    std::vector<int32_t> coords(kEdgeJoinChunkEdges * 4u, 0);
    std::vector<int32_t> poly_ids(kEdgeJoinChunkEdges, -1);
    std::vector<int32_t> prop_ids(kEdgeJoinChunkEdges, -1);
    std::vector<int32_t> out_coords;
    std::vector<int32_t> out_poly_ids;
    std::vector<int32_t> out_prop_ids;
    out_coords.reserve(kEdgeJoinChunkEdges * 4u);
    if (m_has_poly_ids) out_poly_ids.reserve(kEdgeJoinChunkEdges);
    if (m_has_properties) out_prop_ids.reserve(kEdgeJoinChunkEdges);

    const std::streamsize coord_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    size_t processed = 0;
    while (processed < m_total_edges) {
        const size_t remaining = m_total_edges - processed;
        const size_t edges_to_read = std::min(kEdgeJoinChunkEdges, remaining);
        const std::streamsize bytes_to_read =
            static_cast<std::streamsize>(edges_to_read * 4u * sizeof(int32_t));
        edge_in.read(reinterpret_cast<char*>(coords.data()), bytes_to_read);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }
        if ((read_bytes % coord_bytes_per_record) != 0) {
            throw std::runtime_error("select encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
        if (m_has_poly_ids) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            poly_ids_in.read(reinterpret_cast<char*>(poly_ids.data()), ids_bytes);
            if (poly_ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("select encountered truncated polygon-id cache");
            }
        }
        if (m_has_properties) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            prop_ids_in.read(reinterpret_cast<char*>(prop_ids.data()), ids_bytes);
            if (prop_ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("select encountered truncated property-id cache");
            }
        }

        out_coords.clear();
        out_poly_ids.clear();
        out_prop_ids.clear();
        for (size_t i = 0; i < edges_read; ++i) {
            if (!keep[processed + i]) {
                continue;
            }
            const size_t off = i * 4u;
            out_coords.push_back(coords[off]);
            out_coords.push_back(coords[off + 1u]);
            out_coords.push_back(coords[off + 2u]);
            out_coords.push_back(coords[off + 3u]);
            if (m_has_poly_ids) {
                out_poly_ids.push_back(poly_ids[i]);
            }
            if (m_has_properties) {
                out_prop_ids.push_back(prop_ids[i]);
            }
        }

        if (!out_coords.empty()) {
            output->append_raw_edges(
                out_coords.data(),
                out_coords.size() / 4u,
                m_has_poly_ids ? out_poly_ids.data() : nullptr,
                m_has_properties ? out_prop_ids.data() : nullptr
            );
        }
        processed += edges_read;
    }

    if (processed != m_total_edges) {
        throw std::runtime_error("select encountered truncated edge cache");
    }

    output->finalize_writes();
    return output;
}

std::unique_ptr<EdgeSet> EdgeSet::remove_props() {
    return clone_storage(false, "remove_props");
}

std::unique_ptr<EdgeSet> EdgeSet::select_props(const std::vector<std::string>& keys) {
    if (keys.empty()) {
        return remove_props();
    }

    return map_props_with_mappings(
        davinci::geometry::properties::identity_property_key_mappings(keys)
    );
}

std::unique_ptr<EdgeSet> EdgeSet::map_props(
    const std::vector<std::pair<std::string, std::string>>& key_map) {
    return map_props_with_mappings(
        davinci::geometry::properties::property_key_mappings_from_pairs(key_map)
    );
}

std::unique_ptr<EdgeSet> EdgeSet::map_props_with_mappings(
    const std::vector<davinci::geometry::properties::PropertyKeyMapping>& mappings) {
    finalize_writes();

    if (mappings.empty() || !m_has_properties || m_total_edges == 0) {
        return remove_props();
    }

    std::vector<davinci::geometry::OutputPropertySet> mapped_property_sets;
    std::vector<int32_t> property_set_remap =
        davinci::geometry::properties::build_property_set_key_remap(
            m_property_sets,
            mappings,
            mapped_property_sets
        );

    if (mapped_property_sets.empty()) {
        return remove_props();
    }

    auto output = std::make_unique<EdgeSet>(m_layer_key, m_has_poly_ids, true);
    output->set_property_sets(std::move(mapped_property_sets));

    std::ifstream edge_in(m_cache_path, std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("map_props failed to open edge cache for reading");
    }

    std::ifstream poly_ids_in;
    if (m_has_poly_ids) {
        poly_ids_in.open(m_poly_ids_cache_path, std::ios::binary);
        if (!poly_ids_in) {
            throw std::runtime_error("map_props failed to open polygon-id cache for reading");
        }
    }

    std::ifstream prop_ids_in(m_property_ids_cache_path, std::ios::binary);
    if (!prop_ids_in) {
        throw std::runtime_error("map_props failed to open property-id cache for reading");
    }

    std::vector<int32_t> coords(kEdgeJoinChunkEdges * 4u, 0);
    std::vector<int32_t> poly_ids(kEdgeJoinChunkEdges, -1);
    std::vector<int32_t> prop_ids(kEdgeJoinChunkEdges, -1);
    std::vector<int32_t> mapped_prop_ids(kEdgeJoinChunkEdges, -1);

    const std::streamsize coord_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    size_t processed = 0;
    while (processed < m_total_edges) {
        const size_t remaining = m_total_edges - processed;
        const size_t edges_to_read = std::min(kEdgeJoinChunkEdges, remaining);
        const std::streamsize bytes_to_read =
            static_cast<std::streamsize>(edges_to_read * 4u * sizeof(int32_t));
        edge_in.read(reinterpret_cast<char*>(coords.data()), bytes_to_read);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % coord_bytes_per_record) != 0) {
            throw std::runtime_error("map_props encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
        if (m_has_poly_ids) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            poly_ids_in.read(reinterpret_cast<char*>(poly_ids.data()), ids_bytes);
            if (poly_ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("map_props encountered truncated polygon-id cache");
            }
        }

        const std::streamsize prop_ids_bytes =
            static_cast<std::streamsize>(edges_read * sizeof(int32_t));
        prop_ids_in.read(reinterpret_cast<char*>(prop_ids.data()), prop_ids_bytes);
        if (prop_ids_in.gcount() != prop_ids_bytes) {
            throw std::runtime_error("map_props encountered truncated property-id cache");
        }

        for (size_t i = 0; i < edges_read; ++i) {
            const int32_t raw_id = prop_ids[i];
            if (raw_id < 0 || static_cast<size_t>(raw_id) >= property_set_remap.size()) {
                mapped_prop_ids[i] = -1;
            } else {
                mapped_prop_ids[i] = property_set_remap[static_cast<size_t>(raw_id)];
            }
        }

        output->append_raw_edges(
            coords.data(),
            edges_read,
            m_has_poly_ids ? poly_ids.data() : nullptr,
            mapped_prop_ids.data()
        );
        processed += edges_read;
    }

    if (processed != m_total_edges) {
        throw std::runtime_error("map_props encountered truncated edge cache");
    }

    output->finalize_writes();
    return output;
}

EdgeSet& EdgeSet::scale(double factor) {
    if (!std::isfinite(factor) || factor <= 0.0) {
        throw std::runtime_error("scale expects a finite factor > 0");
    }

    finalize_writes();
    if (size() == 0 || factor == 1.0) {
        return *this;
    }

    davinci::operations::scale_edge_cache_in_place(m_cache_path, m_total_edges, factor);
    m_bbox_valid = false;
    return *this;
}

std::unique_ptr<EdgeSet> EdgeSet::scaled(double factor) {
    finalize_writes();

    auto out = std::make_unique<EdgeSet>(m_layer_key, m_has_poly_ids, m_has_properties);
    out->finalize_writes();

    if (m_total_edges > 0) {
        std::error_code ec;
        std::filesystem::copy_file(
            m_cache_path,
            out->m_cache_path,
            std::filesystem::copy_options::overwrite_existing,
            ec
        );
        if (ec) {
            throw std::runtime_error("scaled failed while cloning edge cache");
        }

        if (m_has_poly_ids) {
            std::filesystem::copy_file(
                m_poly_ids_cache_path,
                out->m_poly_ids_cache_path,
                std::filesystem::copy_options::overwrite_existing,
                ec
            );
            if (ec) {
                throw std::runtime_error("scaled failed while cloning edge polygon-id cache");
            }
        }

        if (m_has_properties) {
            std::filesystem::copy_file(
                m_property_ids_cache_path,
                out->m_property_ids_cache_path,
                std::filesystem::copy_options::overwrite_existing,
                ec
            );
            if (ec) {
                throw std::runtime_error("scaled failed while cloning edge property-id cache");
            }
        }
    }

    out->m_total_edges = m_total_edges;
    out->m_bbox = m_bbox;
    out->m_bbox_valid = m_bbox_valid;
    out->m_property_sets = m_property_sets;
    out->scale(factor);
    return out;
}

EdgeSet& EdgeSet::move(double dx_dbu, double dy_dbu) {
    if (!std::isfinite(dx_dbu) || !std::isfinite(dy_dbu)) {
        throw std::runtime_error("move expects finite dx and dy");
    }

    finalize_writes();
    if (size() == 0) {
        return *this;
    }

    davinci::operations::translate_edge_cache_in_place(m_cache_path, m_total_edges, dx_dbu, dy_dbu);
    m_bbox_valid = false;
    return *this;
}

std::unique_ptr<EdgeSet> EdgeSet::moved(double dx_dbu, double dy_dbu) {
    finalize_writes();

    auto out = std::make_unique<EdgeSet>(m_layer_key, m_has_poly_ids, m_has_properties);
    out->finalize_writes();

    if (m_total_edges > 0) {
        std::error_code ec;
        std::filesystem::copy_file(
            m_cache_path,
            out->m_cache_path,
            std::filesystem::copy_options::overwrite_existing,
            ec
        );
        if (ec) {
            throw std::runtime_error("moved failed while cloning edge cache");
        }

        if (m_has_poly_ids) {
            std::filesystem::copy_file(
                m_poly_ids_cache_path,
                out->m_poly_ids_cache_path,
                std::filesystem::copy_options::overwrite_existing,
                ec
            );
            if (ec) {
                throw std::runtime_error("moved failed while cloning edge polygon-id cache");
            }
        }

        if (m_has_properties) {
            std::filesystem::copy_file(
                m_property_ids_cache_path,
                out->m_property_ids_cache_path,
                std::filesystem::copy_options::overwrite_existing,
                ec
            );
            if (ec) {
                throw std::runtime_error("moved failed while cloning edge property-id cache");
            }
        }
    }

    out->m_total_edges = m_total_edges;
    out->m_bbox = m_bbox;
    out->m_bbox_valid = m_bbox_valid;
    out->m_property_sets = m_property_sets;
    out->move(dx_dbu, dy_dbu);
    return out;
}

EdgeSet& EdgeSet::rotate(double angle_deg) {
    if (!std::isfinite(angle_deg)) {
        throw std::runtime_error("rotate expects a finite angle");
    }

    finalize_writes();
    if (size() == 0) {
        return *this;
    }

    davinci::operations::rotate_edge_cache_in_place(m_cache_path, m_total_edges, angle_deg);
    m_bbox_valid = false;
    return *this;
}

std::unique_ptr<EdgeSet> EdgeSet::rotated(double angle_deg) {
    finalize_writes();

    auto out = std::make_unique<EdgeSet>(m_layer_key, m_has_poly_ids, m_has_properties);
    out->finalize_writes();

    if (m_total_edges > 0) {
        std::error_code ec;
        std::filesystem::copy_file(
            m_cache_path,
            out->m_cache_path,
            std::filesystem::copy_options::overwrite_existing,
            ec
        );
        if (ec) {
            throw std::runtime_error("rotated failed while cloning edge cache");
        }

        if (m_has_poly_ids) {
            std::filesystem::copy_file(
                m_poly_ids_cache_path,
                out->m_poly_ids_cache_path,
                std::filesystem::copy_options::overwrite_existing,
                ec
            );
            if (ec) {
                throw std::runtime_error("rotated failed while cloning edge polygon-id cache");
            }
        }

        if (m_has_properties) {
            std::filesystem::copy_file(
                m_property_ids_cache_path,
                out->m_property_ids_cache_path,
                std::filesystem::copy_options::overwrite_existing,
                ec
            );
            if (ec) {
                throw std::runtime_error("rotated failed while cloning edge property-id cache");
            }
        }
    }

    out->m_total_edges = m_total_edges;
    out->m_bbox = m_bbox;
    out->m_bbox_valid = m_bbox_valid;
    out->m_property_sets = m_property_sets;
    out->rotate(angle_deg);
    return out;
}

std::unique_ptr<EdgeSet> EdgeSet::inside_part(PolygonSet& polygon_set) {
    return davinci::operations::clip_edges_against_polygon_set(
        *this,
        polygon_set.get_data(),
        davinci::operations::EdgePolygonSetClipMode::InsideOnly
    );
}

std::unique_ptr<EdgeSet> EdgeSet::inside_or_boundary_part(PolygonSet& polygon_set) {
    return davinci::operations::clip_edges_against_polygon_set(
        *this,
        polygon_set.get_data(),
        davinci::operations::EdgePolygonSetClipMode::InsideOrBoundary
    );
}

std::unique_ptr<EdgeSet> EdgeSet::outside_part(PolygonSet& polygon_set) {
    return davinci::operations::clip_edges_against_polygon_set(
        *this,
        polygon_set.get_data(),
        davinci::operations::EdgePolygonSetClipMode::OutsideOrBoundary
    );
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> EdgeSet::inside_outside_part(
    PolygonSet& polygon_set
) {
    return davinci::operations::clip_edges_inside_outside_polygon_set(
        *this,
        polygon_set.get_data()
    );
}

std::unique_ptr<PolygonSet> EdgeSet::extended(
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    bool joined
) {
    if (!std::isfinite(begin_dbu) ||
        !std::isfinite(end_dbu) ||
        !std::isfinite(outside_dbu) ||
        !std::isfinite(inside_dbu)) {
        throw std::runtime_error("extended expects finite begin, end, out, and inside values");
    }

    return davinci::operations::build_extended_polygons(
        *this,
        begin_dbu,
        end_dbu,
        outside_dbu,
        inside_dbu,
        joined
    );
}

std::unique_ptr<PolygonSet> EdgeSet::extended_in(double dist_dbu) {
    if (!std::isfinite(dist_dbu)) {
        throw std::runtime_error("extended_in expects a finite distance");
    }
    if (dist_dbu < 0.0) {
        throw std::runtime_error("extended_in expects a non-negative distance");
    }

    return davinci::operations::build_extended_polygons(
        *this,
        0.0,
        0.0,
        0.0,
        dist_dbu,
        false
    );
}

std::unique_ptr<PolygonSet> EdgeSet::extended_out(double dist_dbu) {
    if (!std::isfinite(dist_dbu)) {
        throw std::runtime_error("extended_out expects a finite distance");
    }
    if (dist_dbu < 0.0) {
        throw std::runtime_error("extended_out expects a non-negative distance");
    }

    return davinci::operations::build_extended_polygons(
        *this,
        0.0,
        0.0,
        dist_dbu,
        0.0,
        false
    );
}

std::unique_ptr<PolygonSet> EdgeSet::extents(double enlargement_dbu) {
    return extents(enlargement_dbu, enlargement_dbu);
}

std::unique_ptr<PolygonSet> EdgeSet::extents(double enlargement_x_dbu, double enlargement_y_dbu) {
    if (!std::isfinite(enlargement_x_dbu) || !std::isfinite(enlargement_y_dbu)) {
        throw std::runtime_error("extents expects finite enlargement values");
    }

    finalize_writes();

    davinci::geometry::LayerPolygons res_layer;
    res_layer.layer_key = m_layer_key;
    if (m_total_edges == 0) {
        auto out = std::make_unique<PolygonSet>(std::move(res_layer));
        out->set_derived_layer(true);
        return out;
    }

    std::ifstream edge_in(m_cache_path, std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("extents failed to open edge cache for reading");
    }

    std::vector<int32_t> coords(kAngleFilterChunkEdges * 4u, 0);
    const std::streamsize coord_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));

    res_layer.paths.reserve(m_total_edges);
    size_t processed = 0;
    while (edge_in && processed < m_total_edges) {
        const size_t remaining = m_total_edges - processed;
        const size_t edges_to_read = std::min(kAngleFilterChunkEdges, remaining);
        const std::streamsize bytes_to_read =
            static_cast<std::streamsize>(edges_to_read * 4u * sizeof(int32_t));
        edge_in.read(reinterpret_cast<char*>(coords.data()), bytes_to_read);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % coord_bytes_per_record) != 0) {
            throw std::runtime_error("extents encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / coord_bytes_per_record);
        for (size_t i = 0; i < edges_read; ++i) {
            const size_t off = i * 4u;
            const int64_t x1 = coords[off];
            const int64_t y1 = coords[off + 1u];
            const int64_t x2 = coords[off + 2u];
            const int64_t y2 = coords[off + 3u];
            const int64_t min_x = extent_min_coord_local(std::min(x1, x2), enlargement_x_dbu);
            const int64_t min_y = extent_min_coord_local(std::min(y1, y2), enlargement_y_dbu);
            const int64_t max_x = extent_max_coord_local(std::max(x1, x2), enlargement_x_dbu);
            const int64_t max_y = extent_max_coord_local(std::max(y1, y2), enlargement_y_dbu);
            if (min_x > max_x || min_y > max_y) {
                continue;
            }
            res_layer.paths.push_back(make_extent_box_path_local(min_x, min_y, max_x, max_y));
        }
        processed += edges_read;
    }

    if (processed != m_total_edges) {
        throw std::runtime_error("extents encountered truncated edge cache");
    }

    if (!res_layer.paths.empty()) {
        davinci::geometry::topology::assign_self_topology(res_layer);
    }

    auto out = std::make_unique<PolygonSet>(std::move(res_layer));
    out->set_derived_layer(true);
    return out;
}

std::unique_ptr<PolygonSet> EdgeSet::extent_refs_as_boxes(double fx1,
                                                          double fy1,
                                                          double fx2,
                                                          double fy2) {
    validate_extent_ref_fractions_local(fx1, fy1, fx2, fy2);
    finalize_writes();

    auto out = std::make_unique<PolygonSet>(m_layer_key);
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

    visit_edge_extent_ref_bounds_local(
        m_cache_path,
        m_total_edges,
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

std::unique_ptr<EdgeSet> EdgeSet::extent_refs_as_edges(double fx1,
                                                       double fy1,
                                                       double fx2,
                                                       double fy2) {
    validate_extent_ref_fractions_local(fx1, fy1, fx2, fy2);
    finalize_writes();

    auto out = std::make_unique<EdgeSet>(m_layer_key);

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

    visit_edge_extent_ref_bounds_local(
        m_cache_path,
        m_total_edges,
        [&](int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
            int64_t x1 = extent_ref_coord_local(min_x, max_x, fx1, "x coordinate");
            int64_t y1 = extent_ref_coord_local(min_y, max_y, fy1, "y coordinate");
            int64_t x2 = extent_ref_coord_local(min_x, max_x, fx2, "x coordinate");
            int64_t y2 = extent_ref_coord_local(min_y, max_y, fy2, "y coordinate");

            coord_buffer.push_back(davinci::common::clamp_i64_to_i32(x1));
            coord_buffer.push_back(davinci::common::clamp_i64_to_i32(y1));
            coord_buffer.push_back(davinci::common::clamp_i64_to_i32(x2));
            coord_buffer.push_back(davinci::common::clamp_i64_to_i32(y2));

            if ((coord_buffer.size() / 4u) >= kExtentRefChunkEdges) {
                flush_edges();
            }
        }
    );

    flush_edges();
    out->finalize_writes();
    return out;
}

std::unique_ptr<EdgeSet> EdgeSet::start_segments(double length_dbu, double fraction) {
    if (!std::isfinite(length_dbu) || !std::isfinite(fraction)) {
        throw std::runtime_error("start_segments expects finite length and fraction");
    }
    if (length_dbu < 0.0) {
        throw std::runtime_error("start_segments expects non-negative length");
    }
    if (fraction < 0.0) {
        throw std::runtime_error("start_segments expects non-negative fraction");
    }

    return davinci::operations::build_segment_subset(
        *this,
        length_dbu,
        fraction,
        davinci::operations::SegmentAnchor::Start
    );
}

std::unique_ptr<EdgeSet> EdgeSet::centers(double length_dbu, double fraction) {
    if (!std::isfinite(length_dbu) || !std::isfinite(fraction)) {
        throw std::runtime_error("centers expects finite length and fraction");
    }
    if (length_dbu < 0.0) {
        throw std::runtime_error("centers expects non-negative length");
    }
    if (fraction < 0.0) {
        throw std::runtime_error("centers expects non-negative fraction");
    }

    return davinci::operations::build_segment_subset(
        *this,
        length_dbu,
        fraction,
        davinci::operations::SegmentAnchor::Center
    );
}

std::unique_ptr<EdgeSet> EdgeSet::end_segments(double length_dbu, double fraction) {
    if (!std::isfinite(length_dbu) || !std::isfinite(fraction)) {
        throw std::runtime_error("end_segments expects finite length and fraction");
    }
    if (length_dbu < 0.0) {
        throw std::runtime_error("end_segments expects non-negative length");
    }
    if (fraction < 0.0) {
        throw std::runtime_error("end_segments expects non-negative fraction");
    }

    return davinci::operations::build_segment_subset(
        *this,
        length_dbu,
        fraction,
        davinci::operations::SegmentAnchor::End
    );
}

std::unique_ptr<EdgeSet> EdgeSet::join(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();

    const bool result_has_poly_ids = has_poly_ids() || other.has_poly_ids();
    const bool result_has_properties = has_properties() || other.has_properties();
    auto output = std::make_unique<EdgeSet>(
        layer_key(),
        result_has_poly_ids,
        result_has_properties
    );

    if (result_has_properties) {
        std::vector<davinci::geometry::OutputPropertySet> property_sets = m_property_sets;
        property_sets.insert(
            property_sets.end(),
            other.property_sets().begin(),
            other.property_sets().end()
        );
        output->set_property_sets(std::move(property_sets));
    }

    const int32_t self_property_shift = 0;
    const int32_t other_property_shift = static_cast<int32_t>(m_property_sets.size());

    const int32_t max_self_polygon_id = append_edge_set_into_output(
        *this,
        *output,
        result_has_poly_ids,
        0,
        result_has_properties,
        self_property_shift
    );
    int32_t other_shift = 0;
    if (max_self_polygon_id >= 0) {
        if (max_self_polygon_id == std::numeric_limits<int32_t>::max() &&
            other.has_poly_ids() &&
            other.size() > 0) {
            throw std::runtime_error("join polygon-id space exhausted");
        }
        other_shift = max_self_polygon_id + 1;
    }

    append_edge_set_into_output(
        other,
        *output,
        result_has_poly_ids,
        other_shift,
        result_has_properties,
        other_property_shift
    );
    output->finalize_writes();
    return output;
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_or(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::boolean_edges(
        *this,
        other,
        davinci::operations::EdgeBooleanOp::Or
    );
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_and(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::boolean_edges(
        *this,
        other,
        davinci::operations::EdgeBooleanOp::And
    );
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_and_with_properties(
    EdgeSet& other,
    davinci::geometry::PropertyConstraint property_constraint
) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::boolean_edges_with_properties(
        *this,
        other,
        davinci::operations::EdgeBooleanOp::And,
        property_constraint
    );
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_xor(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::boolean_edges(
        *this,
        other,
        davinci::operations::EdgeBooleanOp::Xor
    );
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_not(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::boolean_edges(
        *this,
        other,
        davinci::operations::EdgeBooleanOp::Not
    );
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_not(PolygonSet& other) {
    return davinci::operations::clip_edges_against_polygon_set(
        *this,
        other.get_data(),
        davinci::operations::EdgePolygonSetClipMode::OutsideOnly
    );
}

std::unique_ptr<EdgeSet> EdgeSet::boolean_not_with_properties(
    EdgeSet& other,
    davinci::geometry::PropertyConstraint property_constraint
) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::boolean_edges_with_properties(
        *this,
        other,
        davinci::operations::EdgeBooleanOp::Not,
        property_constraint
    );
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> EdgeSet::andnot(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::andnot_edges(*this, other);
}

std::unique_ptr<EdgeSet> EdgeSet::intersections(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::operations::intersections_edges(*this, other);
}

std::unique_ptr<EdgeSet> EdgeSet::in_(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_members_by_edge_relation(
        *this,
        other,
        davinci::filtering::EdgeRelationSelection::Matched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_in(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_members_by_edge_relation(
        *this,
        other,
        davinci::filtering::EdgeRelationSelection::Unmatched
    );
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> EdgeSet::in_and_out(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::split_members_and_nonmembers_by_edge_relation(*this, other);
}

void EdgeSet::swap_storage(EdgeSet& other) noexcept {
    using std::swap;
    close_files();
    other.close_files();
    swap(m_layer_key, other.m_layer_key);
    swap(m_total_edges, other.m_total_edges);
    swap(m_cache_path, other.m_cache_path);
    swap(m_poly_ids_cache_path, other.m_poly_ids_cache_path);
    swap(m_property_ids_cache_path, other.m_property_ids_cache_path);
    swap(m_edge_fd, other.m_edge_fd);
    swap(m_poly_ids_fd, other.m_poly_ids_fd);
    swap(m_property_ids_fd, other.m_property_ids_fd);
    swap(m_has_poly_ids, other.m_has_poly_ids);
    swap(m_has_properties, other.m_has_properties);
    swap(m_property_sets, other.m_property_sets);
    swap(m_bbox, other.m_bbox);
    swap(m_bbox_valid, other.m_bbox_valid);
    swap(m_edge_file_buffer, other.m_edge_file_buffer);
    swap(m_poly_ids_file_buffer, other.m_poly_ids_file_buffer);
    swap(m_property_ids_file_buffer, other.m_property_ids_file_buffer);
}

std::unique_ptr<EdgeSet> EdgeSet::inside(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Inside,
        davinci::filtering::EdgeRelationSelection::Matched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::inside(PolygonSet& other) {
    finalize_writes();
    return davinci::filtering::select_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Inside,
        davinci::filtering::EdgeRelationSelection::Matched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_inside(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Inside,
        davinci::filtering::EdgeRelationSelection::Unmatched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_inside(PolygonSet& other) {
    finalize_writes();
    return davinci::filtering::select_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Inside,
        davinci::filtering::EdgeRelationSelection::Unmatched
    );
}

EdgeSet& EdgeSet::select_inside(EdgeSet& other) {
    auto selected = inside(other);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_inside(PolygonSet& other) {
    auto selected = inside(other);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_not_inside(EdgeSet& other) {
    auto selected = not_inside(other);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_not_inside(PolygonSet& other) {
    auto selected = not_inside(other);
    swap_storage(*selected);
    return *this;
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>>
EdgeSet::split_inside(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::split_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Inside
    );
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>>
EdgeSet::split_inside(PolygonSet& other) {
    finalize_writes();
    return davinci::filtering::split_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Inside
    );
}

std::unique_ptr<EdgeSet> EdgeSet::outside(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Outside,
        davinci::filtering::EdgeRelationSelection::Matched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::outside(PolygonSet& other) {
    finalize_writes();
    return davinci::filtering::select_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Outside,
        davinci::filtering::EdgeRelationSelection::Matched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_outside(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Outside,
        davinci::filtering::EdgeRelationSelection::Unmatched
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_outside(PolygonSet& other) {
    finalize_writes();
    return davinci::filtering::select_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Outside,
        davinci::filtering::EdgeRelationSelection::Unmatched
    );
}

EdgeSet& EdgeSet::select_outside(EdgeSet& other) {
    auto selected = outside(other);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_outside(PolygonSet& other) {
    auto selected = outside(other);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_not_outside(EdgeSet& other) {
    auto selected = not_outside(other);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_not_outside(PolygonSet& other) {
    auto selected = not_outside(other);
    swap_storage(*selected);
    return *this;
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>>
EdgeSet::split_outside(EdgeSet& other) {
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::split_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Outside
    );
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>>
EdgeSet::split_outside(PolygonSet& other) {
    finalize_writes();
    return davinci::filtering::split_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Outside
    );
}

std::unique_ptr<EdgeSet> EdgeSet::interacting(
    EdgeSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("interacting", min_count, max_count);
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Interacting,
        davinci::filtering::EdgeRelationSelection::Matched,
        min_count,
        max_count
    );
}

std::unique_ptr<EdgeSet> EdgeSet::interacting(
    PolygonSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("interacting", min_count, max_count);
    finalize_writes();
    return davinci::filtering::select_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Interacting,
        davinci::filtering::EdgeRelationSelection::Matched,
        min_count,
        max_count
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_interacting(
    EdgeSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("not_interacting", min_count, max_count);
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Interacting,
        davinci::filtering::EdgeRelationSelection::Unmatched,
        min_count,
        max_count
    );
}

std::unique_ptr<EdgeSet> EdgeSet::not_interacting(
    PolygonSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("not_interacting", min_count, max_count);
    finalize_writes();
    return davinci::filtering::select_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Interacting,
        davinci::filtering::EdgeRelationSelection::Unmatched,
        min_count,
        max_count
    );
}

EdgeSet& EdgeSet::select_interacting(
    EdgeSet& other,
    int64_t min_count,
    int64_t max_count
) {
    auto selected = interacting(other, min_count, max_count);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_interacting(
    PolygonSet& other,
    int64_t min_count,
    int64_t max_count
) {
    auto selected = interacting(other, min_count, max_count);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_not_interacting(
    EdgeSet& other,
    int64_t min_count,
    int64_t max_count
) {
    auto selected = not_interacting(other, min_count, max_count);
    swap_storage(*selected);
    return *this;
}

EdgeSet& EdgeSet::select_not_interacting(
    PolygonSet& other,
    int64_t min_count,
    int64_t max_count
) {
    auto selected = not_interacting(other, min_count, max_count);
    swap_storage(*selected);
    return *this;
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>>
EdgeSet::split_interacting(
    EdgeSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("split_interacting", min_count, max_count);
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::split_by_edge_relation_mode(
        *this,
        other,
        davinci::filtering::EdgeRelationMode::Interacting,
        min_count,
        max_count
    );
}

std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>>
EdgeSet::split_interacting(
    PolygonSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("split_interacting", min_count, max_count);
    finalize_writes();
    return davinci::filtering::split_by_edge_polygon_relation_mode(
        *this,
        other.get_data(),
        davinci::filtering::EdgeRelationMode::Interacting,
        min_count,
        max_count
    );
}

std::unique_ptr<EdgeSet> EdgeSet::pull_interacting(
    EdgeSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("pull_interacting", min_count, max_count);
    finalize_writes();
    other.finalize_writes();
    return davinci::filtering::select_by_edge_relation_mode(
        other,
        *this,
        davinci::filtering::EdgeRelationMode::Interacting,
        davinci::filtering::EdgeRelationSelection::Matched,
        min_count,
        max_count
    );
}

std::unique_ptr<PolygonSet> EdgeSet::pull_interacting(
    PolygonSet& other,
    int64_t min_count,
    int64_t max_count
) {
    normalize_edge_relation_count_bounds_local("pull_interacting", min_count, max_count);
    finalize_writes();
    auto res_layer = davinci::filtering::pull_interacting_polygons_by_edge_relation(
        *this,
        other.get_data(),
        min_count,
        max_count
    );
    return std::make_unique<PolygonSet>(std::move(res_layer));
}

} // namespace davinci::api
