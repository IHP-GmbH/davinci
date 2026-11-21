/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "hierarchy/registries.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace davinci::hierarchy {

namespace {

// "8/0" for a polygon layer, "63/0 text" for a text one -- the type is only
// spelled out when it is not the ordinary case, so a stack of metal layers
// reads as a stack of metal layers.
[[nodiscard]] std::string file_layer_name(uint16_t layer, uint16_t datatype,
                                          LayerType type) {
    std::string name = std::to_string(layer) + "/" + std::to_string(datatype);
    if (type != LayerType::Polygon) {
        name += " ";
        name += layer_type_name(type);
    }
    return name;
}

} // namespace

uint32_t LayerRegistry::intern(uint16_t layer, uint16_t datatype,
                               LayerType type) {
    const uint64_t key = map_key(pack_layer_key(layer, datatype), type);
    const auto it = m_by_key.find(key);
    if (it != m_by_key.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(m_records.size());
    m_records.push_back(LayerRecord {id, type, layer, datatype, false,
                                     file_layer_name(layer, datatype, type)});
    m_by_key.emplace(key, id);
    return id;
}

// create_derived removed: no caller. It minted an unkeyed layer id for a
// derived result -- a consumer for that does not exist in this tree.

uint32_t LayerRegistry::find(uint16_t layer, uint16_t datatype,
                             LayerType type) const {
    const auto it = m_by_key.find(map_key(pack_layer_key(layer, datatype),
                                          type));
    return it == m_by_key.end() ? kInvalidHierarchyId : it->second;
}

const LayerRecord& LayerRegistry::get(uint32_t lay_id) const {
    if (lay_id >= m_records.size()) {
        throw std::out_of_range("layer registry: unknown lay_id");
    }
    return m_records[lay_id];
}

std::string CellTransRegistry::summarize(const CellTransform& t) {
    if (t.is_identity()) return "I";
    char buffer[64];
    // The angle is a float (R5) but only ever names a variant here; it never
    // reaches a coordinate. Quantizing to millidegrees keeps the name stable
    // and keeps two placements that differ by rounding noise from becoming
    // two variants.
    const long long milli =
        static_cast<long long>(std::llround(t.angle_degrees * 1000.0));
    const long long mag =
        static_cast<long long>(std::llround(t.magnification * 1000.0));
    std::snprintf(buffer, sizeof(buffer), "M%lld_R%lld%s",
                  mag, milli, t.x_reflection ? "_MX" : "");
    return std::string(buffer);
}

uint32_t CellTransRegistry::intern(CellId cell,
                                   const std::string& cell_name,
                                   const CellTransform& transform) {
    const std::string name = cell_name + "_" + summarize(transform);
    const auto it = m_by_key.find(name);
    if (it != m_by_key.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(m_records.size());
    m_records.push_back(CellTransRecord {id, cell, name});
    // The columns, same row: float64, in their own units. Neither is a
    // coordinate, so neither carries the run's width, and the value
    // stored is the value meant -- 2.0f is a doubling and 90.0f is a
    // quarter turn.
    m_mag.push_back(transform.magnification);
    m_angle.push_back(transform.angle_degrees);
    m_mirror.push_back(transform.x_reflection ? 1u : 0u);
    m_by_key.emplace(name, id);
    return id;
}

CellTransform CellTransRegistry::transform_of(uint32_t id) const {
    if (id >= m_records.size()) {
        throw std::out_of_range("cell-trans registry: unknown id");
    }
    CellTransform transform;
    transform.magnification = m_mag.at(id);
    transform.angle_degrees = m_angle.at(id);
    transform.x_reflection = m_mirror[id] != 0u;
    return transform;
}

const CellTransRecord& CellTransRegistry::get(uint32_t id) const {
    if (id >= m_records.size()) {
        throw std::out_of_range("cell-trans registry: unknown id");
    }
    return m_records[id];
}

} // namespace davinci::hierarchy
