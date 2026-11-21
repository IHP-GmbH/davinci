/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/coord_width.hpp"
#include "hierarchy/hierarchy_ids.hpp"

namespace davinci::hierarchy {

// ---------------------------------------------------------------- layers

struct LayerRecord {
    uint32_t lay_id = 0;
    LayerType type = LayerType::Polygon;

    // The FILE's numbers, and meaningless for a derived layer -- a boolean
    // result was not read from a (layer, datatype) and pretending it was
    // would invent provenance. `is_derived` says which half of this record
    // to believe.
    uint16_t layer = 0;
    uint16_t datatype = 0;
    bool is_derived = false;

    // Always set. For a file layer it is "8/0" or "63/0 text"; for a derived
    // layer it is the name the operation gave its result, and the only human
    // handle it has.
    std::string name;
};

// Allocates a dense uint32 lay_id per LAYER. A layer's identity is
// (layer, datatype, TYPE): layer 63/0 read as geometry and 63/0 read as text
// are two layers with two ids and two sets of tables. They shared one until
// 2026-08-16, which meant forgetting the geometry destroyed the labels.
//
// Everything downstream carries the id, not the triple -- an id indexes an
// array, a triple has to be unpacked and compared.
class LayerRegistry {
public:
    // A layer that came from the file. Idempotent: the same triple returns
    // the same id, which is what lets a re-read find its tables.
    uint32_t intern(uint16_t layer, uint16_t datatype, LayerType type);

    // A create_derived() for operation-produced layers used to sit here --
    // no (layer, datatype) to key on, a new id per call. Removed: nothing
    // in this tree produces a derived layer yet, so it had no caller.

    // The id for a triple, or kInvalidHierarchyId. Does NOT allocate: a
    // caller asking whether a layer exists wants an answer, not the layer
    // appearing as a side effect.
    [[nodiscard]] uint32_t find(uint16_t layer, uint16_t datatype,
                                LayerType type) const;

    [[nodiscard]] const LayerRecord& get(uint32_t lay_id) const;
    [[nodiscard]] size_t size() const noexcept { return m_records.size(); }
    [[nodiscard]] const std::vector<LayerRecord>& records() const noexcept {
        return m_records;
    }

private:
    // (packed layer key, type) -> lay_id. The type is not packed into the key
    // itself: both halves already spend 16 bits, and widening the key would
    // put a type on every call site that only ever means one.
    [[nodiscard]] static uint64_t map_key(uint32_t packed,
                                          LayerType type) noexcept {
        return (static_cast<uint64_t>(packed) << 8) |
               static_cast<uint64_t>(type);
    }

    std::vector<LayerRecord> m_records;
    std::unordered_map<uint64_t, uint32_t> m_by_key;
};

// ------------------------------------------------- cell x transformation

// The LINEAR part of a placement only: magnification, rotation, mirroring.
// TRANSLATION IS NOT PART OF THE KEY. A cell placed a million times at a
// million offsets is ONE variant placed a million times -- translation lives
// on the placement, so translated copies never create variants, and the
// variant count stays proportional to the distinct orientations in the
// design rather than to the number of placements.
struct CellTransform {
    double magnification = 1.0;
    double angle_degrees = 0.0;
    bool x_reflection = false;

    [[nodiscard]] bool is_identity() const noexcept {
        return magnification == 1.0 && angle_degrees == 0.0 && !x_reflection;
    }
};

struct CellTransRecord {
    uint32_t cell_trans_id = 0;
    CellId cell = kInvalidCellId;
    std::string name;          // <cell_name>_<transformation summary>
    // The transform LEFT this record (user directive 2026-08-20): it lives
    // in the registry's parallel columns, at the SAME ROW -- the mapping is
    // positional, cell_trans_id == row index, no stored link.
};

class CellTransRegistry {
public:
    // Interns (cell, linear transform). Identical combinations collapse.
    uint32_t intern(CellId cell, const std::string& cell_name,
                    const CellTransform& transform);
    [[nodiscard]] const CellTransRecord& get(uint32_t id) const;
    [[nodiscard]] size_t size() const noexcept { return m_records.size(); }
    [[nodiscard]] const std::vector<CellTransRecord>& records() const noexcept {
        return m_records;
    }

    // THE TRANSFORM COLUMNS, parallel to records(): row index ==
    // cell_trans_id. mag and angle are FLOAT64, IN THEIR OWN UNITS -- a
    // magnification of 2 is 2.0f and a quarter turn is 90.0f. mirror is
    // boolean. Zero-copy views hand these straight to numpy.
    //
    // NEITHER IS A COORDINATE (R9's species rule), so neither follows the
    // run's coordinate width and neither was ever going to be exact for
    // the values that matter. They used to be stored as value x dbu,
    // rounded once -- which bought nothing: a magnification is a scalar
    // and an angle is an angle, both authorised floats under R5, and the
    // scaling only added a quantization step and a unit nobody could read.
    //
    // THE EXACTNESS THAT MATTERS SURVIVES, because every angle anyone
    // builds a layout out of is exact in binary floating point: the
    // quarter turns 0/90/180/270, the eighth turns 45/135/225/315, and
    // 1.0. Sums of them are exact too, so a 45-then-45 chain still lands
    // on exactly 90.0 and is still RE-CLASSIFIED orthogonal -- the one
    // property the scaled-integer angle existed to guarantee, kept.
    //
    // Float therefore enters only on the NON-ORTHOGONAL path, where it
    // already lived: a 45 degree rotation needs cos(45), which is
    // irrational whatever the angle is stored in.
    //
    // The variant KEY is unaffected -- summarize() still quantizes to
    // millidegrees, so two placements differing by rounding noise remain
    // one variant.
    [[nodiscard]] const std::vector<double>& mag_column() const noexcept {
        return m_mag;
    }
    [[nodiscard]] const std::vector<double>& angle_column() const noexcept {
        return m_angle;
    }
    [[nodiscard]] const std::vector<uint8_t>& mirror_column() const noexcept {
        return m_mirror;
    }
    // The transform REASSEMBLED from the columns for R5 consumers.
    [[nodiscard]] CellTransform transform_of(uint32_t id) const;

    // "MAG1_R90_MX" style summary; identity is just the cell name.
    [[nodiscard]] static std::string summarize(const CellTransform& t);

private:
    std::vector<CellTransRecord> m_records;
    std::unordered_map<std::string, uint32_t> m_by_key;
    std::vector<double> m_mag;
    std::vector<double> m_angle;
    std::vector<uint8_t> m_mirror;
};

} // namespace davinci::hierarchy
