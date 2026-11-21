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
#include <vector>

#include "hierarchy/cell_layer_decoder.hpp"
#include "hierarchy/edge_array.hpp"
#include "hierarchy/registries.hpp"
#include "hierarchy/layout_database.hpp"

namespace davinci::hierarchy {

// Decode one cell's rings for a set of layer keys, from that cell's byte span.
// ONE dispatch point for both backends. When this lived inside read_layer
// alone, the lyrdb dump kept calling the GDS decoder and silently produced an
// empty report for OASIS.
void decode_cell_rings(const LayoutDatabase& database,
                       CellId cell,
                       const std::vector<uint32_t>& layer_keys,
                       std::vector<CellLayerRings>& out);

// Read one layer into THAT LAYER'S tables, evaluating every edge.
//
// The rows go into geometry().layer(lay_id) -- this layer's own edge and
// polygon tables -- and what comes back is a count, not a range. Nothing is
// returned by value that a caller has to own, and reading this layer appends
// nothing to any other.
//
// Reading a layer that has already been read throws std::runtime_error: a
// second handle onto the same tables would be invalidated by forgetting the
// first, so the caller is told to reuse the read it has. Nothing is decoded or
// appended twice.
//
// Unlike opening the file, this is NOT lazy: asking for a layer decodes it.
//
// This is the LOCAL read -- each cell's own geometry in its own frame, with no
// placement expansion and no cross-cell merge.
LayerRead read_layer(const LayoutDatabase& database, uint32_t layer_key);

// One cell's placement records, reconstructed FROM the design tables --
// nothing else holds them: the opens emit rows directly, with no staging.
// Singles come back first, then lattices; the in-file interleaving is not
// preserved.
void reconstruct_cell_instances(const LayoutDatabase& database, CellId cell,
                                std::vector<InstanceRef>& out);

// Read one text layer into that layer's text table.
LabelRead read_labels(const LayoutDatabase& database, uint32_t label_key);

// Every (layer, texttype) that carries a label, across every cell.
// Which GEOMETRY layers the file carries, as (layer << 16) | datatype,
// sorted and unique. Read from each cell's own key list; a cell whose list
// is empty contributes nothing, so this is complete only where the open
// recorded them.
[[nodiscard]] std::vector<uint32_t> geometry_layer_keys(
        const LayoutDatabase& database);

[[nodiscard]] std::vector<uint32_t> label_layer_keys(
    const LayoutDatabase& database);

// Every cell's LOCAL box -- its own polygons, paths and boxes on every
// geometry layer and its own texts on every label layer, each text as its
// point, in its own frame, placements not included -- one entry per cell
// id; a cell with neither keeps the empty sentinel.
//
// What a layout's extent is built from without reading a layer: each cell's
// span is walked ONCE for all its geometry layers (a read walks it once per
// layer) and every ring is bounded and dropped as it is decoded, so nothing
// is stored and no variant is interned; its texts are decoded once more and
// dropped likewise. The rings and texts are the ones a layer read and a
// label read would store, so the box is the box of the read rows, exactly.
// Cost: O(file) decode, 32 bytes per cell.
[[nodiscard]] std::vector<common::BBox> cell_geometry_boxes(
    const LayoutDatabase& database);

} // namespace davinci::hierarchy
