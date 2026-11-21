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
#include <functional>
#include <string>
#include <vector>

#include "common/types.hpp"
#include "hierarchy/layout_database.hpp"
#include "io/parsers/oasis_index.hpp"

namespace davinci::hierarchy {

// One cell's LOCAL rings on one layer, in the cell's own frame, BEFORE any
// merge. Split out of the layer reader deliberately: decoding depends only on
// the record format and the path stroker, so it builds and runs without the
// in-cell merge existing yet.
struct CellLayerRings {
    common::Rings rings;
    // Per ring: this ring has a sloped edge, so the merge should prefer its
    // precise union path.
    std::vector<uint8_t> precise_flags;
    // PATHS OF ZERO WIDTH, dropped rather than read. A path with no width
    // encloses no area; there is nothing to stroke and nothing to fill. It is
    // a centreline a tool left behind -- a guide, a route, a marker -- and
    // reading one is reading something the layout does not contain. Counted
    // so the layer read can say how many it dropped instead of silently
    // differing from a tool that drops them too.
    uint64_t zero_width_paths = 0;
    // XY PAYLOADS THAT ARE NOT A WHOLE NUMBER OF POINTS. A coordinate pair
    // is eight bytes, so a payload that is not a multiple of eight states
    // something the format cannot mean. The trailing bytes are dropped --
    // there is no defensible way to invent the rest of a point -- but the
    // element is NOT discarded, because the whole points before it are
    // still what the file says.
    //
    // Counted rather than merely tolerated: this is the shape of corruption
    // that reads back as a plausible, slightly different polygon, and a
    // silent one would send a user hunting a boolean bug that is really a
    // damaged file.
    uint64_t malformed_xy = 0;
    // Rings left with fewer than three points once coincident vertices
    // were stripped. Dropped -- two points are not a polygon -- and now
    // counted, because a silent drop and a shape that was never there
    // look identical from the other end.
    uint64_t degenerate_rings = 0;
    // Three or more distinct points on one line: exact integer area of
    // zero. A polygon by point count and not by area, so BOTH readers
    // drop it -- the GDS side did not, until the divergence showed up as
    // one design in two formats reporting two polygon counts.
    uint64_t collinear_rings = 0;
};

// A ring, the bucket it belongs to, and whether the merge should prefer its
// precise union path -- handed over one at a time. The GDS twin of
// geometry::OasisSubjectConsumer, and deliberately the same signature: the
// flat reader hands ONE lambda to whichever decoder the backend selects, so
// the two paths cannot drift into needing two callers.
using CellRingConsumer = std::function<void(common::Ring&&, size_t, bool)>;

// Decode a cell's local geometry straight off the raw GDS records -- no
// skeleton map, no tiling, no per-point transform (the local frame is the
// identity). BOUNDARY/BOX and PATH (including the 0x5A vendor record) collect
// XY; paths with width are stroked; windings are normalized to CLOCKWISE
// outer contours. GDS properties are never read: the deep path drops them.
//
// ONE walk fills every requested layer's bucket, so a multi-metal read shares
// the record walk instead of paying it once per layer. `out` must be sized
// like `layer_keys`.
//
// When `consume` is set, each accepted ring is delivered immediately instead
// of being retained in `out`; finding counters still accumulate there. This
// is the flat-reader lifetime path: the record walk, the stroking and the
// winding normalization all stay here, and only the cell-sized ring
// collection the caller would copy out of goes away.
void decode_cell_layers(const LayoutDatabase& database,
                        const CellRecord& cell,
                        const std::vector<uint32_t>& layer_keys,
                        std::vector<CellLayerRings>& out,
                        const CellRingConsumer& consume = {});

// One cell's LOCAL text labels on one label layer, decoded from the same
// byte span as the geometry. A probed open records no labels -- it records
// where each cell lives and nothing more -- so they are decoded here, on
// demand, exactly like polygons.
struct CellLayerTexts {
    std::vector<common::Point> origins;
    std::vector<std::string> strings;
};

// Placements are NOT decoded here. They come from the design tables via
// reconstruct_cell_instances (layer_reader.hpp) -- the opens emit those
// rows directly, so there is nothing left to decode from the byte span.

// Which label keys a GDS cell carries, by walking its raw record span: the
// fallback for a cell whose open recorded no keys. GDS ONLY -- an OASIS
// cell's keys come from the OASIS index (cell_label_keys in
// layer_reader.cpp, the dispatch); this walker over OASIS bytes reads a
// garbage record length and throws.
void decode_cell_label_keys(const LayoutDatabase& database,
                            const CellRecord& cell,
                            std::vector<uint32_t>& out_keys);

// Labels are keyed like geometry layers: (layer << 16) | texttype.
//
// RAW-GDS ONLY. It walks GDS records, so it finds nothing in an OASIS file --
// which is exactly what read_labels used to do to every OASIS design. Go
// through decode_cell_texts in layer_reader.cpp, which dispatches on the
// backend, rather than calling this directly.
void decode_cell_labels(const LayoutDatabase& database,
                        const CellRecord& cell,
                        const std::vector<uint32_t>& label_keys,
                        std::vector<CellLayerTexts>& out);

// The OASIS half of the same question, read from the index rather than from
// bytes: the scan already decoded every TEXT record's layer, type, position
// and string, so this only has to select the ones matching the requested
// keys and expand any repetition.
void collect_cell_texts(const io::parsers::oasis::OasisLayoutIndex& index,
                        const io::parsers::oasis::CellDescriptor& cell,
                        const std::vector<uint32_t>& label_keys,
                        std::vector<CellLayerTexts>& out);

} // namespace davinci::hierarchy
