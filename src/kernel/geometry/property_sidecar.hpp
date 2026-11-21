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

#include "geometry/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace davinci::geometry::properties {

inline std::string canonical_property_signature(const OutputPropertySet& property_set);

struct PropertyKeyMapping {
    std::string from;
    std::string to;
};

inline std::vector<PropertyKeyMapping> identity_property_key_mappings(
    const std::vector<std::string>& keys) {
    std::vector<PropertyKeyMapping> mappings;
    mappings.reserve(keys.size());
    for (const auto& key : keys) {
        mappings.push_back(PropertyKeyMapping {key, key});
    }
    return mappings;
}

inline std::vector<PropertyKeyMapping> property_key_mappings_from_pairs(
    const std::vector<std::pair<std::string, std::string>>& key_map) {
    std::vector<PropertyKeyMapping> mappings;
    mappings.reserve(key_map.size());
    for (const auto& entry : key_map) {
        mappings.push_back(PropertyKeyMapping {entry.first, entry.second});
    }
    return mappings;
}

inline OutputPropertySet map_property_set_keys(
    const OutputPropertySet& src,
    const std::vector<PropertyKeyMapping>& mappings) {
    if (src.entries.empty() || mappings.empty()) {
        return {};
    }

    std::unordered_map<std::string, std::string> key_map;
    key_map.reserve(mappings.size());
    for (const auto& mapping : mappings) {
        key_map[mapping.from] = mapping.to;
    }

    OutputPropertySet out;
    out.entries.reserve(src.entries.size());
    for (const auto& prop : src.entries) {
        const auto it = key_map.find(prop.name);
        if (it == key_map.end()) {
            continue;
        }

        OutputProperty mapped = prop;
        mapped.name = it->second;
        out.entries.push_back(std::move(mapped));
    }
    return out;
}

inline std::vector<int32_t> build_property_set_key_remap(
    const std::vector<OutputPropertySet>& src_property_sets,
    const std::vector<PropertyKeyMapping>& mappings,
    std::vector<OutputPropertySet>& dst_property_sets) {
    dst_property_sets.clear();

    std::vector<int32_t> remap(src_property_sets.size(), -1);
    if (src_property_sets.empty() || mappings.empty()) {
        return remap;
    }

    std::unordered_map<std::string, int32_t> canonical_to_idx;
    canonical_to_idx.reserve(src_property_sets.size());
    for (size_t i = 0; i < src_property_sets.size(); ++i) {
        OutputPropertySet mapped = map_property_set_keys(src_property_sets[i], mappings);
        if (mapped.entries.empty()) {
            continue;
        }

        const std::string signature = canonical_property_signature(mapped);
        const auto inserted = canonical_to_idx.emplace(
            signature,
            static_cast<int32_t>(dst_property_sets.size())
        );
        if (inserted.second) {
            dst_property_sets.push_back(std::move(mapped));
        }
        remap[i] = inserted.first->second;
    }
    return remap;
}

inline void map_layer_property_keys(
    LayerPolygons& layer,
    const std::vector<PropertyKeyMapping>& mappings) {
    if (!layer.has_output_properties() || mappings.empty()) {
        layer.path_property_set_idx.clear();
        layer.property_sets.clear();
        return;
    }

    std::vector<OutputPropertySet> mapped_property_sets;
    std::vector<int32_t> property_set_remap = build_property_set_key_remap(
        layer.property_sets,
        mappings,
        mapped_property_sets
    );

    if (mapped_property_sets.empty()) {
        layer.path_property_set_idx.clear();
        layer.property_sets.clear();
        return;
    }

    for (int32_t& property_set_idx : layer.path_property_set_idx) {
        if (property_set_idx < 0 ||
            static_cast<size_t>(property_set_idx) >= property_set_remap.size()) {
            property_set_idx = -1;
            continue;
        }
        property_set_idx = property_set_remap[static_cast<size_t>(property_set_idx)];
    }
    layer.property_sets = std::move(mapped_property_sets);
}

inline void map_layer_property_keys_from_source(
    LayerPolygons& dst,
    const LayerPolygons& src,
    const std::vector<PropertyKeyMapping>& mappings,
    const char* context) {
    dst.path_property_set_idx.clear();
    dst.property_sets.clear();

    if (!src.has_output_properties() || mappings.empty()) {
        return;
    }
    if (dst.paths.size() != src.paths.size()) {
        throw std::runtime_error(
            std::string(context) + " destination path count does not match source paths"
        );
    }

    std::vector<OutputPropertySet> mapped_property_sets;
    std::vector<int32_t> property_set_remap = build_property_set_key_remap(
        src.property_sets,
        mappings,
        mapped_property_sets
    );

    if (mapped_property_sets.empty()) {
        return;
    }

    dst.path_property_set_idx.resize(src.path_property_set_idx.size(), -1);
    for (size_t i = 0; i < src.path_property_set_idx.size(); ++i) {
        const int32_t property_set_idx = src.path_property_set_idx[i];
        if (property_set_idx < 0 ||
            static_cast<size_t>(property_set_idx) >= property_set_remap.size()) {
            continue;
        }
        dst.path_property_set_idx[i] =
            property_set_remap[static_cast<size_t>(property_set_idx)];
    }
    dst.property_sets = std::move(mapped_property_sets);
}

inline void ensure_path_property_index_size(LayerPolygons& layer) {
    if (layer.path_property_set_idx.size() == layer.paths.size()) {
        return;
    }
    if (layer.path_property_set_idx.empty()) {
        layer.path_property_set_idx.assign(layer.paths.size(), -1);
        return;
    }
    if (layer.path_property_set_idx.size() < layer.paths.size()) {
        layer.path_property_set_idx.resize(layer.paths.size(), -1);
        return;
    }
    layer.path_property_set_idx.assign(layer.paths.size(), -1);
}

inline int32_t clone_property_set(
    LayerPolygons& dst,
    const LayerPolygons& src,
    size_t src_property_set_idx) {
    if (src_property_set_idx >= src.property_sets.size()) {
        return -1;
    }
    const int32_t dst_property_set_idx = static_cast<int32_t>(dst.property_sets.size());
    dst.property_sets.push_back(src.property_sets[src_property_set_idx]);
    return dst_property_set_idx;
}

inline void append_length_prefixed(std::string& out, const std::string& value) {
    out.append(std::to_string(value.size()));
    out.push_back(':');
    out.append(value);
}

inline std::string canonical_property_signature(const OutputPropertySet& property_set) {
    if (property_set.entries.empty()) {
        return {};
    }

    std::vector<std::string> entries;
    entries.reserve(property_set.entries.size());
    for (const auto& prop : property_set.entries) {
        const std::string kind = std::to_string(static_cast<int32_t>(prop.kind));
        std::string entry;
        entry.reserve(prop.name.size() + prop.value.size() + 16u);
        append_length_prefixed(entry, kind);
        append_length_prefixed(entry, prop.name);
        append_length_prefixed(entry, prop.value);
        entries.push_back(std::move(entry));
    }

    std::sort(entries.begin(), entries.end());

    std::string signature;
    for (const auto& entry : entries) {
        append_length_prefixed(signature, entry);
    }
    return signature;
}

// Deduplicating writer for a layer's property_sets.
//
// Expression evaluation calls put() per shape, and the shapes of one net share
// the same values, so appending a set per shape stores the same entries over
// and over: on an antenna ratio layer this turned 1,803 distinct sets into one
// set per polygon and grew the layer 9 MB -> 81 MB, entirely in duplicates.
// Interning collapses it back.
//
// The hash only selects candidates; every candidate is then compared entry for
// entry, so a collision costs a comparison and can never merge two sets that
// differ. Entry order is significant to callers, so sets differing only in
// order are kept apart -- which is what the per-shape writer produces anyway.
class PropertySetInterner {
public:
    // Returns the index of a set in `sets` equal to `entries`, appending one if
    // needed.
    int32_t intern(std::vector<OutputPropertySet>& sets,
                   const std::vector<OutputProperty>& entries) {
        const uint64_t hash = hash_entries(entries);
        auto& candidates = by_hash_[hash];
        for (const int32_t candidate : candidates) {
            if (static_cast<size_t>(candidate) < sets.size() &&
                entries_equal(sets[static_cast<size_t>(candidate)].entries, entries)) {
                return candidate;
            }
        }

        const int32_t idx = static_cast<int32_t>(sets.size());
        sets.push_back(OutputPropertySet {entries});
        candidates.push_back(idx);
        return idx;
    }

private:
    static bool entries_equal(const std::vector<OutputProperty>& lhs,
                              const std::vector<OutputProperty>& rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (size_t i = 0; i < lhs.size(); ++i) {
            if (lhs[i].kind != rhs[i].kind || lhs[i].name != rhs[i].name ||
                lhs[i].value != rhs[i].value) {
                return false;
            }
        }
        return true;
    }

    static void mix(uint64_t& h, uint64_t value) {
        h ^= value + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    }

    static uint64_t hash_entries(const std::vector<OutputProperty>& entries) {
        uint64_t h = 0xCBF29CE484222325ull;
        const std::hash<std::string> string_hash;
        for (const auto& prop : entries) {
            mix(h, static_cast<uint64_t>(prop.kind));
            mix(h, string_hash(prop.name));
            mix(h, string_hash(prop.value));
        }
        return h;
    }

    std::unordered_map<uint64_t, std::vector<int32_t>> by_hash_;
};

// Collapse a finished layer's property_sets to one set per distinct value tuple
// and remap path_property_set_idx onto it.
//
// For a writer that assembles a layer from many independently built pieces --
// evaluate_nets emits one small layer per net and concatenates them -- equal
// sets cannot be spotted while writing, so they are removed afterwards. On an
// antenna ratio layer that is 285k sets holding a few thousand distinct values.
inline void compact_property_sets(LayerPolygons& layer) {
    if (layer.property_sets.empty() || !layer.has_output_properties()) {
        return;
    }

    std::vector<OutputPropertySet> unique_sets;
    unique_sets.reserve(layer.property_sets.size());
    std::vector<int32_t> remap(layer.property_sets.size(), -1);

    PropertySetInterner interner;
    for (size_t i = 0; i < layer.property_sets.size(); ++i) {
        const auto& entries = layer.property_sets[i].entries;
        if (entries.empty()) {
            continue;
        }
        remap[i] = interner.intern(unique_sets, entries);
    }

    if (unique_sets.size() == layer.property_sets.size()) {
        return; // nothing shared; keep the originals rather than copy them back
    }

    for (int32_t& idx : layer.path_property_set_idx) {
        if (idx < 0 || static_cast<size_t>(idx) >= remap.size()) {
            idx = -1;
            continue;
        }
        idx = remap[static_cast<size_t>(idx)];
    }
    layer.property_sets = std::move(unique_sets);
}

inline std::string canonical_property_signature(
    const LayerPolygons& layer,
    int32_t property_set_idx) {
    if (property_set_idx < 0 ||
        static_cast<size_t>(property_set_idx) >= layer.property_sets.size()) {
        return {};
    }

    return canonical_property_signature(
        layer.property_sets[static_cast<size_t>(property_set_idx)]
    );
}

inline void copy_selected_path_properties(
    LayerPolygons& dst,
    const LayerPolygons& src,
    const std::vector<int32_t>& old_to_new,
    const char* context) {
    if (!src.has_output_properties()) {
        return;
    }
    if (old_to_new.size() != src.paths.size()) {
        throw std::runtime_error(
            std::string(context) + " property remap size does not match source paths"
        );
    }

    ensure_path_property_index_size(dst);
    std::vector<int32_t> property_set_remap(src.property_sets.size(), -1);
    for (size_t old_idx = 0; old_idx < old_to_new.size(); ++old_idx) {
        const int32_t new_idx = old_to_new[old_idx];
        if (new_idx < 0) {
            continue;
        }
        if (static_cast<size_t>(new_idx) >= dst.paths.size()) {
            throw std::runtime_error(
                std::string(context) + " property remap points outside output paths"
            );
        }

        const int32_t src_property_set_idx = src.path_property_set_idx[old_idx];
        if (src_property_set_idx < 0 ||
            static_cast<size_t>(src_property_set_idx) >= src.property_sets.size()) {
            continue;
        }

        int32_t& dst_property_set_idx =
            property_set_remap[static_cast<size_t>(src_property_set_idx)];
        if (dst_property_set_idx < 0) {
            dst_property_set_idx = clone_property_set(
                dst,
                src,
                static_cast<size_t>(src_property_set_idx)
            );
        }
        dst.path_property_set_idx[static_cast<size_t>(new_idx)] = dst_property_set_idx;
    }
}

inline void append_copied_path_properties(
    LayerPolygons& dst,
    const LayerPolygons& src,
    size_t dst_begin_path_idx,
    const char* context) {
    if (!src.has_output_properties()) {
        if (!dst.property_sets.empty()) {
            ensure_path_property_index_size(dst);
        }
        return;
    }
    if (dst_begin_path_idx + src.paths.size() > dst.paths.size()) {
        throw std::runtime_error(
            std::string(context) + " appended property range exceeds output paths"
        );
    }

    ensure_path_property_index_size(dst);
    std::vector<int32_t> property_set_remap(src.property_sets.size(), -1);
    for (size_t src_idx = 0; src_idx < src.paths.size(); ++src_idx) {
        const int32_t src_property_set_idx = src.path_property_set_idx[src_idx];
        if (src_property_set_idx < 0 ||
            static_cast<size_t>(src_property_set_idx) >= src.property_sets.size()) {
            continue;
        }

        int32_t& dst_property_set_idx =
            property_set_remap[static_cast<size_t>(src_property_set_idx)];
        if (dst_property_set_idx < 0) {
            dst_property_set_idx = clone_property_set(
                dst,
                src,
                static_cast<size_t>(src_property_set_idx)
            );
        }
        dst.path_property_set_idx[dst_begin_path_idx + src_idx] = dst_property_set_idx;
    }
}

inline bool parse_output_property_number(const OutputProperty& prop,
                                         double& out) noexcept {
    const char* begin = prop.value.c_str();
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin || end == nullptr || *end != '\0' || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

inline bool merged_property_candidate_is_greater(const OutputProperty& current,
                                                 const OutputProperty& candidate) noexcept {
    if (current.kind == OutputPropertyKind::Number &&
        candidate.kind == OutputPropertyKind::Number) {
        double current_value = 0.0;
        double candidate_value = 0.0;
        if (parse_output_property_number(current, current_value) &&
            parse_output_property_number(candidate, candidate_value)) {
            return candidate_value > current_value;
        }
    }
    if (current.kind != candidate.kind) {
        return candidate.kind == OutputPropertyKind::Number;
    }
    return candidate.value > current.value;
}

inline OutputPropertySet merge_property_sets_for_owner_paths(
    const LayerPolygons& src,
    const std::vector<int32_t>& source_owner_idx) {
    OutputPropertySet merged;
    if (!src.has_output_properties() || source_owner_idx.empty()) {
        return merged;
    }

    std::unordered_map<std::string, size_t> entry_by_name;
    entry_by_name.reserve(source_owner_idx.size());
    for (const int32_t owner_idx : source_owner_idx) {
        if (owner_idx < 0 || static_cast<size_t>(owner_idx) >= src.path_property_set_idx.size()) {
            continue;
        }
        const int32_t prop_idx = src.path_property_set_idx[static_cast<size_t>(owner_idx)];
        if (prop_idx < 0 || static_cast<size_t>(prop_idx) >= src.property_sets.size()) {
            continue;
        }

        const auto& prop_set = src.property_sets[static_cast<size_t>(prop_idx)];
        for (const auto& prop : prop_set.entries) {
            auto it = entry_by_name.find(prop.name);
            if (it == entry_by_name.end()) {
                const size_t entry_idx = merged.entries.size();
                entry_by_name.emplace(prop.name, entry_idx);
                merged.entries.push_back(prop);
                continue;
            }
            auto& current = merged.entries[it->second];
            if (merged_property_candidate_is_greater(current, prop)) {
                current = prop;
            }
        }
    }

    std::sort(merged.entries.begin(), merged.entries.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.name != rhs.name) return lhs.name < rhs.name;
        if (lhs.kind != rhs.kind) return static_cast<int>(lhs.kind) < static_cast<int>(rhs.kind);
        return lhs.value < rhs.value;
    });
    return merged;
}

inline int32_t intern_property_set_by_signature(
    LayerPolygons& dst,
    OutputPropertySet property_set,
    std::unordered_map<std::string, int32_t>& signature_to_idx) {
    if (property_set.entries.empty()) {
        return -1;
    }
    const std::string signature = canonical_property_signature(property_set);
    auto it = signature_to_idx.find(signature);
    if (it != signature_to_idx.end()) {
        return it->second;
    }
    const int32_t idx = static_cast<int32_t>(dst.property_sets.size());
    dst.property_sets.push_back(std::move(property_set));
    signature_to_idx.emplace(signature, idx);
    return idx;
}

inline void assign_merged_properties_from_source_owners(
    LayerPolygons& dst,
    const LayerPolygons& src,
    const std::vector<std::vector<int32_t>>& contributor_owner_idx,
    const char* context) {
    dst.path_property_set_idx.clear();
    dst.property_sets.clear();

    if (!src.has_output_properties() || dst.paths.empty()) {
        return;
    }
    if (contributor_owner_idx.size() != dst.paths.size()) {
        throw std::runtime_error(
            std::string(context) + " contributor count does not match output paths"
        );
    }

    dst.path_property_set_idx.assign(dst.paths.size(), -1);
    std::unordered_map<std::string, int32_t> signature_to_idx;
    signature_to_idx.reserve(dst.paths.size());

    for (size_t path_idx = 0; path_idx < dst.paths.size(); ++path_idx) {
        OutputPropertySet merged = merge_property_sets_for_owner_paths(
            src,
            contributor_owner_idx[path_idx]
        );
        const int32_t prop_idx = intern_property_set_by_signature(
            dst,
            std::move(merged),
            signature_to_idx
        );
        if (prop_idx >= 0) {
            dst.path_property_set_idx[path_idx] = prop_idx;
        }
    }

    if (dst.property_sets.empty()) {
        dst.path_property_set_idx.clear();
    }
}

} // namespace davinci::geometry::properties
