// Davinci
// Copyright (C) 2026  Davinci Authors
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//
// Byte accounting for a LayerPolygons, for the DAVINCI_MEM_PROBE trace.
// Diagnostic only: every function here walks the whole layer, so call it at
// stage boundaries, never inside a loop.
#pragma once

#include "common/mem_probe.hpp"
#include "geometry/types.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

namespace davinci::geometry {

struct LayerMemoryBreakdown {
    size_t path_objects = 0;   // the Paths64 array of vector objects
    size_t path_chunks = 0;    // one heap chunk per ring, as glibc rounds it
    size_t source_paths = 0;
    size_t sidecars = 0;       // parent/owner/source-path index arrays
    size_t property_index = 0; // path -> property-set index
    size_t property_sets = 0;  // the sets, their entry vectors and string heap
    size_t property_entries = 0;
    size_t property_string_heap = 0;

    size_t total() const {
        return path_objects + path_chunks + source_paths + sidecars +
               property_index + property_sets;
    }
};

// glibc rounds an allocation to a 16-byte-aligned chunk with an 8-byte header
// and a 32-byte minimum. Ring storage is dominated by that overhead when the
// rings are 4-point rectangles, so the accounting has to model it.
inline size_t malloc_chunk_bytes(size_t request) {
    return request == 0 ? 0 : std::max<size_t>(32, ((request + 8 + 15) / 16) * 16);
}

// Heap a std::string owns beyond the object itself (libstdc++ stores up to 15
// chars inline).
inline size_t string_heap_bytes(const std::string& s) {
    return s.capacity() < 16 ? 0 : malloc_chunk_bytes(s.capacity() + 1);
}

inline LayerMemoryBreakdown measure_layer_memory(const LayerPolygons& layer) {
    LayerMemoryBreakdown out;

    out.path_objects = layer.paths.capacity() * sizeof(Clipper2Lib::Path64);
    for (const auto& path : layer.paths) {
        out.path_chunks +=
            malloc_chunk_bytes(path.capacity() * sizeof(Clipper2Lib::Point64));
    }

    out.source_paths = layer.source_paths.capacity() * sizeof(Clipper2Lib::Path64);
    for (const auto& path : layer.source_paths) {
        out.source_paths +=
            malloc_chunk_bytes(path.capacity() * sizeof(Clipper2Lib::Point64));
    }

    out.sidecars = layer.parent_idx.capacity() * sizeof(int32_t) +
                   layer.owner_idx.capacity() * sizeof(int32_t) +
                   layer.source_path_idx.capacity() * sizeof(int32_t);

    out.property_index = layer.path_property_set_idx.capacity() * sizeof(int32_t);

    out.property_sets = layer.property_sets.capacity() * sizeof(OutputPropertySet);
    for (const auto& set : layer.property_sets) {
        out.property_sets +=
            malloc_chunk_bytes(set.entries.capacity() * sizeof(OutputProperty));
        out.property_entries += set.entries.size();
        for (const auto& entry : set.entries) {
            const size_t heap =
                string_heap_bytes(entry.name) + string_heap_bytes(entry.value);
            out.property_string_heap += heap;
            out.property_sets += heap;
        }
    }

    return out;
}

inline void probe_layer_memory(const char* tag, const LayerPolygons& layer) {
    if (!davinci::common::mem_probe_enabled()) {
        return;
    }
    const auto m = measure_layer_memory(layer);
    constexpr double kMiB = 1024.0 * 1024.0;
    davinci::common::mem_probe(
        "%s|rings=%zu|prop_sets=%zu|prop_entries=%zu"
        "|total=%.1f|path_objs=%.1f|path_chunks=%.1f|source_paths=%.1f|sidecars=%.1f"
        "|prop_index=%.1f|prop_sets_mib=%.1f|prop_strings=%.1f|bytes_per_ring=%.0f",
        tag,
        layer.paths.size(),
        layer.property_sets.size(),
        m.property_entries,
        static_cast<double>(m.total()) / kMiB,
        static_cast<double>(m.path_objects) / kMiB,
        static_cast<double>(m.path_chunks) / kMiB,
        static_cast<double>(m.source_paths) / kMiB,
        static_cast<double>(m.sidecars) / kMiB,
        static_cast<double>(m.property_index) / kMiB,
        static_cast<double>(m.property_sets) / kMiB,
        static_cast<double>(m.property_string_heap) / kMiB,
        layer.paths.empty()
            ? 0.0
            : static_cast<double>(m.total()) / static_cast<double>(layer.paths.size())
    );
}

} // namespace davinci::geometry
