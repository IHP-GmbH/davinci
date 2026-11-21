/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "hierarchy/cell_layer_decoder.hpp"
#include "hierarchy/hierarchy_reader_shared.hpp"

#include "geometry/path_stroke.hpp"
#include "geometry/types.hpp"
#include "io/parsers/gds_parser.hpp"

#include <algorithm>
#include <stdexcept>
#include <cstdlib>

namespace davinci::hierarchy {

// Decode complete XY pairs with persistent layer keys and shared path record ids.
// Short scalar payloads leave the previous field unchanged: a valid header
// bounds the record, but does not guarantee the field's bytes are present.
void decode_cell_layers(
    const LayoutDatabase& database,
    const CellRecord& cell,
    const std::vector<uint32_t>& layer_keys,
    std::vector<CellLayerRings>& out,
    const CellRingConsumer& consume) {
    using io::parsers::GdsParser;
    using io::parsers::GdsRecord;

    // THE ONE PLACE A DECODED RING LEAVES THIS WALK. Both accept sites go
    // through it -- the stroked path and the closed boundary -- so a ring
    // that reaches one caller reaches the other, and neither can grow a
    // third exit that the streaming reader never sees.
    const auto emit_ring = [&](common::Ring&& ring, size_t slot,
                               bool precise) {
        if (consume) {
            consume(std::move(ring), slot, precise);
            return;
        }
        out[slot].rings.push_back(std::move(ring));
        out[slot].precise_flags.push_back(precise ? 1u : 0u);
    };

    const uint8_t* ptr = database.span_data(cell.source_span);
    const uint8_t* end = ptr + cell.source_span.size;

    uint16_t layer = 0;
    uint16_t datatype = 0;
    bool in_geom = false;
    bool in_path = false;
    geometry::PathInfo path_info {};

    while (ptr < end) {
        uint32_t len = 0;
        GdsRecord type {};
        if (!GdsParser::read_record_header(ptr, end, len, type)) break;
        const uint8_t* data = ptr;
        const uint32_t data_len = len - 4u;
        ptr += data_len;

        switch (type) {
            case GdsRecord::BOUNDARY:
            case GdsRecord::BOX:
                in_geom = true; in_path = false; path_info = {};
                break;
            case GdsRecord::PATH:
            case GdsRecord::PATH_ALT:
                in_geom = true; in_path = true; path_info = {};
                break;
            case GdsRecord::ENDEL:
                in_geom = false; in_path = false;
                break;
            case GdsRecord::LAYER:
                if (data_len >= 2u) layer = GdsParser::read_be16(data);
                break;
            case GdsRecord::DATATYPE:
            case GdsRecord::BOXTYPE:
                if (data_len >= 2u) datatype = GdsParser::read_be16(data);
                break;
            case GdsRecord::WIDTH:
                if (data_len >= 4u) {
                    path_info.width = std::abs(GdsParser::read_be32(data));
                }
                break;
            case GdsRecord::PATHTYPE:
                if (data_len >= 2u) {
                    path_info.path_type = static_cast<geometry::PathType>(
                        GdsParser::read_be16(data)
                    );
                }
                break;
            // The extensions keep their SIGN. A negative one pulls the end
            // back inside the centreline -- it shortens the path, and past
            // the next vertex (or the whole path) the end runs on backwards
            // (path_stroke.hpp, stroke_path). Taking the magnitude here
            // lengthened every such path instead; the OASIS reader already
            // passed the sign through. A negative WIDTH, above, is another
            // matter: the sign only marks the width as absolute, so the
            // magnitude is the width.
            case GdsRecord::BGNEXTN:
                if (data_len >= 4u) path_info.bg_ext = GdsParser::read_be32(data);
                break;
            case GdsRecord::ENDEXTN:
                if (data_len >= 4u) path_info.end_ext = GdsParser::read_be32(data);
                break;
            case GdsRecord::XY: {
                if (!in_geom) break;
                const uint32_t key = pack_layer_key(layer, datatype);
                size_t slot = layer_keys.size();
                for (size_t k = 0; k < layer_keys.size(); ++k) {
                    if (layer_keys[k] == key) {
                        slot = k;
                        break;
                    }
                }
                if (slot == layer_keys.size()) break;
                CellLayerRings& bucket = out[slot];

                // A point is eight bytes. A payload that is not a multiple
                // of eight cannot mean what it says, so the remainder is
                // dropped and SAID -- see CellLayerRings::malformed_xy.
                if ((data_len % 8u) != 0u) {
                    ++bucket.malformed_xy;
                }
                const uint32_t num_pts = data_len / 8u;
                common::Ring poly;
                poly.reserve(num_pts);
                for (uint32_t i = 0; i < num_pts; ++i) {
                    poly.push_back(common::Point{
                        GdsParser::read_be32(data + i * 8u),
                        GdsParser::read_be32(data + i * 8u + 4u)
                    });
                }

                // A ZERO-WIDTH PATH IS NOT A POLYGON. Falling through to the
                // branch below closed its centreline into a ring and gave it
                // area the layout does not have -- on one photonics subject a
                // 101-point, 225 um centreline became 24 slivers covering
                // 896 um2 that KLayout does not report. Dropped and counted.
                if (in_path && path_info.width <= 0) {
                    ++bucket.zero_width_paths;
                    break;
                }
                if (in_path && path_info.width > 0) {
                    common::Rings stroked = geometry::stroke_path(
                        poly,
                        path_info.path_type,
                        path_info.width,
                        path_info.bg_ext,
                        path_info.end_ext
                    );
                    for (auto& stroke : stroked) {
                        if (stroke.size() >= 3u) {
                            emit_ring(std::move(stroke), slot, true);
                        }
                    }
                } else {
                    // A GDS BOUNDARY repeats its first vertex as the last.
                    // Left in place it becomes a zero-length closing edge in
                    // the edge table -- a rectangle would report 5 edges.
                    common::strip_duplicates(poly, true);
                    if (poly.size() < 3u) {
                        ++bucket.degenerate_rings;
                        break;
                    }
                    // Zero signed area can be two real, opposite-winding
                    // lobes. Preserve those raw polygons for winding checks;
                    // only a wholly collinear ring is discarded here.
                    if (common::signed_area_2x(poly) == 0 && common::is_collinear(poly)) {
                        ++bucket.collinear_rings;
                        break;
                    }
                    const bool precise =
                        geometry::path_has_sloped_edges(poly);
                    if (!common::is_clockwise(poly)) {
                        std::reverse(poly.begin(), poly.end());
                    }
                    emit_ring(std::move(poly), slot, precise);
                }
                break;
            }
            case GdsRecord::SREF:
            case GdsRecord::AREF: {
                in_geom = false;
                in_path = false;
                while (ptr < end) {
                    uint32_t sub_len = 0;
                    GdsRecord sub_type {};
                    if (!GdsParser::read_record_header(
                            ptr, end, sub_len, sub_type)) {
                        ptr = end;
                        break;
                    }
                    ptr += sub_len - 4u;
                    if (sub_type == GdsRecord::ENDEL) break;
                }
                break;
            }
            default:
                break;
        }
    }
}

// decode_cell_instances lived here: a second SREF/AREF decoder that
// walked a cell's raw byte span, on the premise stated in its header
// that "a probed open records no instances". That stopped being true.
// The opens now emit instance rows directly into the design tables --
// see reconstruct_cell_instances in layer_reader.cpp, whose header
// says "nothing else holds them" -- so re-decoding the bytes answered
// a question nobody asks any more, and nothing in the tree or the
// lyrdb2gds tool called it.

// Discover text keys without changing layer/type state on short payloads.
void decode_cell_label_keys(const LayoutDatabase& database,
                            const CellRecord& cell,
                            std::vector<uint32_t>& out_keys) {
    using io::parsers::GdsParser;
    using io::parsers::GdsRecord;

    const uint8_t* ptr = database.span_data(cell.source_span);
    const uint8_t* end = ptr + cell.source_span.size;
    uint16_t layer = 0;
    uint16_t texttype = 0;
    bool in_text = false;

    while (ptr < end) {
        uint32_t len = 0;
        GdsRecord type {};
        if (!GdsParser::read_record_header(ptr, end, len, type)) break;
        const uint8_t* data = ptr;
        const uint32_t data_len = len - 4u;
        ptr += data_len;
        switch (type) {
            case GdsRecord::TEXT:
                in_text = true; layer = 0; texttype = 0;
                break;
            case GdsRecord::LAYER:
                if (in_text && data_len >= 2u) layer = GdsParser::read_be16(data);
                break;
            case GdsRecord::TEXTTYPE:
                if (in_text && data_len >= 2u) texttype = GdsParser::read_be16(data);
                break;
            case GdsRecord::ENDEL:
                if (in_text) {
                    out_keys.push_back(pack_layer_key(layer, texttype));
                }
                in_text = false;
                break;
            default:
                break;
        }
    }
    std::sort(out_keys.begin(), out_keys.end());
    out_keys.erase(std::unique(out_keys.begin(), out_keys.end()),
                   out_keys.end());
}

// Decode labels from complete fields; short layer/type records retain state.
void decode_cell_labels(const LayoutDatabase& database,
                        const CellRecord& cell,
                        const std::vector<uint32_t>& label_keys,
                        std::vector<CellLayerTexts>& out) {
    using io::parsers::GdsParser;
    using io::parsers::GdsRecord;

    const uint8_t* ptr = database.span_data(cell.source_span);
    const uint8_t* end = ptr + cell.source_span.size;

    uint16_t layer = 0;
    uint16_t texttype = 0;
    bool in_text = false;
    bool have_origin = false;
    common::Point origin {0, 0};
    std::string body;

    while (ptr < end) {
        uint32_t len = 0;
        GdsRecord type {};
        if (!GdsParser::read_record_header(ptr, end, len, type)) break;
        const uint8_t* data = ptr;
        const uint32_t data_len = len - 4u;
        ptr += data_len;

        switch (type) {
            case GdsRecord::TEXT:
                in_text = true;
                have_origin = false;
                body.clear();
                layer = 0;
                texttype = 0;
                break;
            case GdsRecord::LAYER:
                if (in_text && data_len >= 2u) layer = GdsParser::read_be16(data);
                break;
            case GdsRecord::TEXTTYPE:
                if (in_text && data_len >= 2u) texttype = GdsParser::read_be16(data);
                break;
            case GdsRecord::XY:
                if (in_text && data_len >= 8u) {
                    origin = common::Point {
                        GdsParser::read_be32(data),
                        GdsParser::read_be32(data + 4u)
                    };
                    have_origin = true;
                }
                break;
            case GdsRecord::STRING:
                if (in_text) {
                    body.assign(reinterpret_cast<const char*>(data), data_len);
                    const size_t nul = body.find('\0');
                    if (nul != std::string::npos) body.resize(nul);
                }
                break;
            case GdsRecord::ENDEL: {
                if (in_text && have_origin) {
                    const uint32_t key = pack_layer_key(layer, texttype);
                    for (size_t k = 0; k < label_keys.size(); ++k) {
                        if (label_keys[k] == key) {
                            out[k].origins.push_back(origin);
                            out[k].strings.push_back(body);
                            break;
                        }
                    }
                }
                in_text = false;
                break;
            }
            default:
                break;
        }
    }
}


// The repetition a label is read under: `repetition` with every grid
// dimension whose step vector is zero cut to a single copy.
//
// A copy one ZERO STEP from the copy before it is read once. Flattening
// writers emit such steps for a label drawn twice at one place (on the GF180
// flat caravels about half the repeated pad labels of some layers), and
// KLayout 0.30.9 reads those copies once. Nothing else collapses: a grid with
// non-zero steps keeps every copy even where two coincide (v1 = v2), and two
// records on one site stay two labels. The explicit kinds come back
// unchanged; their zero steps are dropped one copy at a time during the
// expansion (collect_cell_texts). O(1).
static io::parsers::oasis::RepetitionDescriptor label_repetition(
    const io::parsers::oasis::RepetitionDescriptor& repetition) {
    using io::parsers::oasis::RepetitionKind;
    io::parsers::oasis::RepetitionDescriptor read_as = repetition;
    if (repetition.kind == RepetitionKind::Rectangular) {
        if (repetition.spacing_x == 0) read_as.columns = 1;
        if (repetition.spacing_y == 0) read_as.rows = 1;
    } else if (repetition.kind == RepetitionKind::Regular) {
        if (repetition.v1_x == 0 && repetition.v1_y == 0) read_as.columns = 1;
        if (repetition.v2_x == 0 && repetition.v2_y == 0) read_as.rows = 1;
    }
    return read_as;
}

// True for the repetition kinds that list each copy's displacement.
static bool is_explicit_list(const io::parsers::oasis::RepetitionDescriptor& repetition) {
    using io::parsers::oasis::RepetitionKind;
    return repetition.kind == RepetitionKind::ExplicitX ||
           repetition.kind == RepetitionKind::ExplicitY ||
           repetition.kind == RepetitionKind::Explicit;
}

// The OASIS half of decode_cell_labels. See the header.
//
// Nothing is parsed here: the index scan already decoded every TEXT record's
// textlayer, texttype, position and string in order to step over it, and now
// keeps them. This selects the records matching the requested keys and
// expands a repetition into one text per lattice site -- the same treatment
// an AREF gets, because a repeated label is genuinely several labels -- with
// a copy at a zero step read once (label_repetition).
void collect_cell_texts(const io::parsers::oasis::OasisLayoutIndex& index,
                        const io::parsers::oasis::CellDescriptor& cell,
                        const std::vector<uint32_t>& label_keys,
                        std::vector<CellLayerTexts>& out) {
    out.resize(label_keys.size());
    for (const uint32_t record_index : cell.text_record_indices) {
        if (record_index >= index.text_records.size()) continue;
        const io::parsers::oasis::TextRecord& text =
            index.text_records[record_index];

        // The index keys on 32-bit halves; a label key is 16-bit halves, so a
        // textlayer past 65535 simply matches nothing rather than aliasing
        // onto some other layer.
        if (text.textlayer > 0xFFFFu || text.texttype > 0xFFFFu) continue;
        const uint32_t key = pack_layer_key(
            static_cast<uint16_t>(text.textlayer),
            static_cast<uint16_t>(text.texttype));

        for (size_t k = 0; k < label_keys.size(); ++k) {
            if (label_keys[k] != key) continue;

            // Inline strings from their own table; a cited number through
            // find_text_string (dense table or overflow map).
            const std::string* named = io::parsers::oasis::text_string_of(index, text);
            const std::string body = named != nullptr ? *named : std::string();

            // One text per site, the record's own position first -- the
            // expansion a repeated shape gets. Reading only the stored
            // offsets lost every grid repetition (it stores none) and the
            // base copy of every explicit one.
            io::parsers::oasis::RepetitionDescriptor read_as;
            const io::parsers::oasis::RepetitionDescriptor* repetition = nullptr;
            if (text.repetition_index != io::parsers::oasis::kInvalidIndex) {
                if (text.repetition_index >= index.repetitions.size()) {
                    throw std::runtime_error(
                        "oasis label reader: invalid text repetition index");
                }
                read_as = label_repetition(index.repetitions[text.repetition_index]);
                repetition = &read_as;
            }
            const bool skip_zero_steps = repetition != nullptr && is_explicit_list(*repetition);
            // The base copy (offset (0, 0)) comes first and is always read.
            bool at_base = true;
            common::Point previous {0, 0};
            io::parsers::oasis::for_each_repetition_offset(
                index, repetition, [&](const common::Point& offset) {
                    if (skip_zero_steps && !at_base && offset == previous) return;
                    at_base = false;
                    previous = offset;
                    out[k].origins.push_back(common::Point {
                        common::checked_add(text.position.x, offset.x,
                                            "oasis repeated label x"),
                        common::checked_add(text.position.y, offset.y,
                                            "oasis repeated label y")});
                    out[k].strings.push_back(body);
                });
            break;
        }
    }
}

} // namespace davinci::hierarchy
