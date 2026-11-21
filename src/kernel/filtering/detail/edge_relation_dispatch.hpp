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

#include "api/edge_set.hpp"
#include "filtering/edge_relation.hpp"
#include "io/stream_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace davinci::filtering::detail {

constexpr size_t kEdgeFilterFlushEdges = 65536;

template <typename Visitor>
// Streams all cached edges from an EdgeSet and calls visitor(x1, y1, x2, y2, index) for each one.
void stream_each_edge(
    davinci::api::EdgeSet& source,
    Visitor&& visitor
) {
    source.finalize_writes();
    if (source.size() == 0) {
        return;
    }
    davinci::io::StreamReader reader(source.path());
    const size_t expected_bytes = source.size() * 4u * sizeof(int32_t);
    if (reader.size() < expected_bytes) {
        throw std::runtime_error("edge filtering encountered truncated edge cache");
    }
    const int32_t* coords = reinterpret_cast<const int32_t*>(reader.data());
    for (size_t i = 0; i < source.size(); ++i) {
        const size_t off = i * 4u;
        visitor(
            coords[off],
            coords[off + 1u],
            coords[off + 2u],
            coords[off + 3u],
            i
        );
    }
}

inline void emit_edge_to_output(
    davinci::api::EdgeSet& output,
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    std::vector<int32_t>& buffer
) {
    buffer.push_back(x1);
    buffer.push_back(y1);
    buffer.push_back(x2);
    buffer.push_back(y2);
    if ((buffer.size() / 4u) >= kEdgeFilterFlushEdges) {
        output.append_raw_edges(buffer.data(), buffer.size() / 4u, nullptr);
        buffer.clear();
    }
}

inline void flush_output_buffer(
    davinci::api::EdgeSet& output,
    std::vector<int32_t>& buffer
) {
    if (buffer.empty()) return;
    output.append_raw_edges(buffer.data(), buffer.size() / 4u, nullptr);
    buffer.clear();
}



enum class EdgeRelationKnownResult : uint8_t { Unknown, AllMatch, NoMatch };

inline void copy_primary_edges_to_output(
    davinci::api::EdgeSet& primary,
    davinci::api::EdgeSet& output
) {
    std::vector<int32_t> buffer;
    buffer.reserve(kEdgeFilterFlushEdges * 4u);
    stream_each_edge(
        primary,
        [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, size_t) {
            emit_edge_to_output(output, x1, y1, x2, y2, buffer);
        }
    );
    flush_output_buffer(output, buffer);
}

template <typename Predicate>
void dispatch_edge_relation(
    davinci::api::EdgeSet& primary,
    Predicate& predicate,
    davinci::api::EdgeSet* matched_output,
    davinci::api::EdgeSet* unmatched_output
) {
    if (primary.size() == 0 || (!matched_output && !unmatched_output)) {
        return;
    }

    const EdgeRelationKnownResult known = predicate.known_result();
    if (known == EdgeRelationKnownResult::AllMatch) {
        if (matched_output) {
            copy_primary_edges_to_output(primary, *matched_output);
        }
        return;
    }
    if (known == EdgeRelationKnownResult::NoMatch) {
        if (unmatched_output) {
            copy_primary_edges_to_output(primary, *unmatched_output);
        }
        return;
    }

    std::vector<int32_t> matched_buffer;
    std::vector<int32_t> unmatched_buffer;
    if (matched_output) {
        matched_buffer.reserve(kEdgeFilterFlushEdges * 4u);
    }
    if (unmatched_output) {
        unmatched_buffer.reserve(kEdgeFilterFlushEdges * 4u);
    }

    stream_each_edge(
        primary,
        [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, size_t) {
            if (predicate(x1, y1, x2, y2)) {
                if (matched_output) {
                    emit_edge_to_output(*matched_output, x1, y1, x2, y2, matched_buffer);
                }
            } else if (unmatched_output) {
                emit_edge_to_output(*unmatched_output, x1, y1, x2, y2, unmatched_buffer);
            }
        }
    );

    if (matched_output) {
        flush_output_buffer(*matched_output, matched_buffer);
    }
    if (unmatched_output) {
        flush_output_buffer(*unmatched_output, unmatched_buffer);
    }
}

template <typename Predicate>
std::unique_ptr<davinci::api::EdgeSet> select_by_edge_relation(
    davinci::api::EdgeSet& primary,
    Predicate& predicate,
    EdgeRelationSelection selection
) {
    auto output = std::make_unique<davinci::api::EdgeSet>(primary.layer_key(), false);
    dispatch_edge_relation(
        primary,
        predicate,
        selection == EdgeRelationSelection::Matched ? output.get() : nullptr,
        selection == EdgeRelationSelection::Unmatched ? output.get() : nullptr
    );
    output->finalize_writes();
    return output;
}

template <typename Predicate>
std::pair<std::unique_ptr<davinci::api::EdgeSet>, std::unique_ptr<davinci::api::EdgeSet>>
split_by_edge_relation(
    davinci::api::EdgeSet& primary,
    Predicate& predicate
) {
    auto matched = std::make_unique<davinci::api::EdgeSet>(primary.layer_key(), false);
    auto unmatched = std::make_unique<davinci::api::EdgeSet>(primary.layer_key(), false);
    dispatch_edge_relation(primary, predicate, matched.get(), unmatched.get());
    matched->finalize_writes();
    unmatched->finalize_writes();
    return {std::move(matched), std::move(unmatched)};
}


} // namespace davinci::filtering::detail
