/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "hierarchy/layer_reader.hpp"
#include "hierarchy/read_polygon.hpp"
#include "hierarchy/read_span.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include <stdexcept>

#include "common/log.hpp"
#include "common/region_failure.hpp"
#include "common/settings.hpp"
#include "geometry/oasis_polygon_processor.hpp"
#include "hierarchy/hierarchy_ids.hpp"
#include "hierarchy/hierarchy_reader_shared.hpp"
#include "hierarchy/registries.hpp"
#include "io/parsers/oasis_index.hpp"

#include <omp.h>

namespace davinci::hierarchy {

// THE dispatch point. Both the layer read and the report writer come through
// here, so a backend can never be handled in one and forgotten in the other --
// which is exactly how the lyrdb dump once wrote 617 bytes for a 2.1M-polygon
// OASIS layer.
void decode_cell_rings(const LayoutDatabase& database,
                       CellId cell,
                       const std::vector<uint32_t>& layer_keys,
                       std::vector<CellLayerRings>& out) {
    if (database.backend() == LayoutDatabase::Backend::Oasis) {
        const io::parsers::oasis::OasisLayoutIndex* index =
            database.oasis_index();
        if (index == nullptr) {
            throw std::logic_error(
                "decode_cell_rings: OASIS database without an index");
        }
        // read_oasis builds one CellRecord per index cell, in index order,
        // so the ids coincide by construction.
        std::vector<geometry::OasisCellLocalSubjects> one(layer_keys.size());
        geometry::OasisPolygonProcessor::collect_cell_local_subjects(
            *index, index->cells[database.index_cell_of(cell)], layer_keys,
            one);
        for (size_t k = 0; k < layer_keys.size(); ++k) {
            out[k].rings = std::move(one[k].subjects);
            out[k].precise_flags = std::move(one[k].precise_flags);
            out[k].zero_width_paths = one[k].zero_width_paths;
            out[k].degenerate_rings = one[k].degenerate_rings;
            out[k].collinear_rings = one[k].collinear_rings;
        }
        return;
    }
    decode_cell_layers(database, database.cell(cell), layer_keys, out);
}

// THE dispatch point for LABELS, and the reason it exists.
//
// read_labels had no backend branch at all: it called the raw-GDS record
// decoder unconditionally, so reading a text layer from an OASIS file walked
// OASIS bytes with a GDS record walker and found nothing. Every OASIS label
// in every design silently read as zero texts -- not an error, just an empty
// layer, which is the failure that looks like a fact.
//
// Geometry has had this dispatch since the day the same bug bit it there
// (decode_cell_rings above, "the lyrdb dump once wrote 617 bytes for a 2.1M
// polygon OASIS layer"). Labels get the same shape so the two cannot drift
// apart again.
void decode_cell_texts(const LayoutDatabase& database,
                       CellId cell,
                       const std::vector<uint32_t>& label_keys,
                       std::vector<CellLayerTexts>& out) {
    if (database.backend() == LayoutDatabase::Backend::Oasis) {
        const io::parsers::oasis::OasisLayoutIndex* index =
            database.oasis_index();
        if (index == nullptr) {
            throw std::logic_error(
                "decode_cell_texts: OASIS database without an index");
        }
        collect_cell_texts(*index, index->cells[database.index_cell_of(cell)],
                           label_keys, out);
        return;
    }
    decode_cell_labels(database, database.cell(cell), label_keys, out);
}

namespace {

// THE dispatch point for LABEL DISCOVERY, the third of the shape above.
//
// label_layer_keys had the hole read_labels once had: a cell whose open
// recorded no label keys was handed to the raw-GDS record walker whatever
// the file's format. On OASIS bytes the walker reads a garbage record
// length and throws -- from inside a parallel for, which is
// std::terminate, not an exception -- so `Layout.core.label_layers` killed
// the process on every OASIS layout with one cell that carries no label.
// (A cell WITH labels never reached the walker: its keys were already in
// the record, copied from the index at open.)
//
// An OASIS cell's keys come from the OASIS reader's own record walk. The
// index notes every TEXT record's (textlayer, texttype) per cell as it
// scans the file, so an empty list there means the cell HAS no labels --
// not that nothing has looked yet, which is what an empty list means for
// a GDS cell and why the GDS arm still walks the span.
void cell_label_keys(const LayoutDatabase& database,
                     const CellRecord& cell,
                     std::vector<uint32_t>& out) {
    if (database.backend() == LayoutDatabase::Backend::Oasis) {
        const io::parsers::oasis::OasisLayoutIndex* index =
            database.oasis_index();
        if (index == nullptr) {
            throw std::logic_error(
                "cell_label_keys: OASIS database without an index");
        }
        const uint32_t index_cell = database.index_cell_of(cell.id);
        if (index_cell < index->cells.size()) {
            append_packed_keys(index->cells[index_cell].local_label_keys,
                               out);
        }
        return;
    }
    decode_cell_label_keys(database, cell, out);
}

std::string layer_label(uint32_t key) {
    return std::to_string(layer_of(key)) + "/" + std::to_string(datatype_of(key));
}

// Which cells might carry this key. A probed open has no per-cell layer index
// -- that is the trade that makes opening nearly free -- so every span is
// decoded. When an index IS present it prunes here.
std::vector<CellId> candidate_cells(const LayoutDatabase& database,
                                    uint32_t key,
                                    bool labels) {
    std::vector<CellId> candidates;
    for (const CellRecord& cell : database.cells()) {
        // a polygon read decodes only the cells the chosen top reaches
        // (LayoutDatabase::set_read_scope); a label read, every cell
        if (!labels && !database.in_read_scope(cell.id)) continue;
        const std::vector<uint32_t>& keys =
            labels ? cell.local_label_keys : cell.local_layer_keys;
        if (keys.empty() ||
            std::binary_search(keys.begin(), keys.end(), key)) {
            candidates.push_back(cell.id);
        }
    }
    return candidates;
}

// What a layer's tables currently hold. The tables ARE the record -- there is
// no separate span to keep in step with them.
[[nodiscard]] LayerRead summarize(const LayerTables& layer) {
    LayerRead read;
    read.lay_id = layer.lay_id;
    read.polygon_count = layer.polygon().polygons.size();
    read.edge_count = layer.polygon().verts.size();
    read.cells_with_geometry = layer.cells_with_content;
    return read;
}

[[nodiscard]] LabelRead summarize_labels(const LayerTables& layer) {
    LabelRead read;
    read.lay_id = layer.lay_id;
    read.text_count = layer.text().texts.size();
    read.cells_with_labels = layer.cells_with_content;
    return read;
}

// What each finding MEANS, in the message. The count and the layer are
// added by the caller; this is the half a user has to be able to act on,
// which is why every line says what the reader DID with what it found
// rather than only that it found it.
[[nodiscard]] const char* finding_detail(common::Finding finding) {
    switch (finding) {
        case common::Finding::ZeroWidthPath:
            return "path(s) of zero width -- DROPPED. A path with no "
                   "width encloses no area, so there is nothing to "
                   "stroke; it is a centreline, not geometry";
        case common::Finding::DegenerateRing:
            return "ring(s) left with fewer than three points once "
                   "coincident vertices were stripped -- DROPPED. Two "
                   "points are not a polygon";
        case common::Finding::CollinearRing:
            return "ring(s) of three or more points with an exact area "
                   "of zero -- DROPPED. Enough points to be a polygon "
                   "and no area to be one";
        case common::Finding::MalformedXy:
            return "XY record(s) that did not hold a whole number of "
                   "points -- the trailing bytes were dropped and the "
                   "element kept. This file is damaged, and what was "
                   "read from those elements is what survived, not what "
                   "was meant";
        case common::Finding::Count:
            break;
    }
    return "";
}

// Apply the user's policy to one layer's findings.
//
// ONE LINE PER FINDING PER LAYER, never one per occurrence: a layer with
// four million zero-width paths has one thing wrong with it, not four
// million, and a reader that says so four million times has told nobody
// anything.
//
// Error throws on the FIRST finding in enum order rather than collecting
// them all. The user asked for the read to stop; continuing to gather
// more reasons to stop is work nobody is waiting for.
void report_findings(const std::string& name, const uint64_t (&found)[4]) {
    for (size_t i = 0; i < 4; ++i) {
        if (found[i] == 0) continue;
        const auto finding = static_cast<common::Finding>(i);
        const common::Policy how = common::policy(finding);
        if (how == common::Policy::Ignore) continue;
        const std::string line =
            "layer " + name + ": " + log::count(found[i]) + " " +
            finding_detail(finding);
        if (how == common::Policy::Warn) {
            // Named so the line carries its own off switch.
            log::warn(line + " [settings.on_" +
                      common::finding_name(finding) + "=\"warn\"]");
            continue;
        }
        log::error(line);
        throw std::runtime_error(
            "layer " + name + ": " + log::count(found[i]) + " " +
            std::string(common::finding_name(finding)) +
            " finding(s), and settings.on_" +
            common::finding_name(finding) +
            " is \"error\" -- reading stopped. Set it to \"warn\" to "
            "read anyway, or \"ignore\" to read without the message.");
    }
}

// What one streamed read laid down, and what it found on the way.
//
// The findings are held INDEXED BY common::Finding rather than as either
// decoder's own struct, because the two disagree about how many there are:
// GDS can state a partial coordinate pair and OASIS cannot. Keeping the
// array is what gives malformed_xy somewhere to land -- carry the OASIS
// struct through here instead and the GDS fourth finding is dropped on the
// way past, which is the silent-difference failure this reader keeps
// finding new ways to have.
struct FlatRead {
    uint64_t polygons = 0;
    uint64_t vertices = 0;
    uint64_t found[4] = {0, 0, 0, 0};
};

// ONE CELL AND NO PLACEMENTS: the layer IS that cell's local geometry, so
// there is nothing to assemble across cells and no reason for the rings to
// exist as a collection at all. They go straight into this layer's tables as
// the record walk decodes them, and the cell-sized vector of rings -- plus
// the copy out of it -- never happens.
//
// TRUE OF EITHER BACKEND. The decoders differ; the shape of the read does
// not, so the gate does not name a format and the dispatch below is the only
// place that does.
[[nodiscard]] bool streams_flat(const LayoutDatabase& database,
                                const GeometryStore& store) noexcept {
    return database.cells().size() == 1u &&
           store.design.placement_records == 0;
}

[[nodiscard]] uint64_t append_polygon(PolygonContent& content,
                                      uint32_t variant,
                                      const common::Ring& ring) {
    const uint64_t start = content.verts.size();
    content.verts.append_ring(ring);
    const uint64_t added = content.verts.size() - start;
    if (added > 0) {
        content.polygons.append(variant, start,
                                static_cast<uint32_t>(added));
    }
    return added;
}

// Decode the one cell straight into the layer's tables.
//
// THE BACKEND IS CHOSEN HERE AND NOWHERE ELSE, for the reason the geometry
// dispatch at the top of this file states: a backend handled in one reader
// and forgotten in the other is this file's oldest bug, and a streaming path
// written per format would be two more places to forget it in. ONE consumer serves both
// decoders -- geometry::OasisSubjectConsumer and CellRingConsumer are the
// same signature on purpose -- so what a ring becomes is written once.
FlatRead stream_flat(const LayoutDatabase& database, uint32_t layer_key,
                     PolygonContent& content) {
    FlatRead result;
    const std::vector<CellId> cells =
        candidate_cells(database, layer_key, false);
    if (cells.empty()) return result;
    const CellId cell_id = cells.front();
    GeometryStore& store = database.geometry();
    uint32_t variant = kInvalidHierarchyId;
    const auto consume = [&](common::Ring&& ring, size_t slot, bool) {
        if (slot != 0) throw std::logic_error("flat read slot moved");
        // Interned on the FIRST ring rather than up front, so a layer this
        // cell turns out not to carry mints no variant for geometry that
        // never arrives.
        if (variant == kInvalidHierarchyId) {
            variant = store.design.variants.intern(
                cell_id, database.cell(cell_id).name, CellTransform {});
        }
        const uint64_t added = append_polygon(content, variant, ring);
        if (added > 0) ++result.polygons;
        result.vertices += added;
    };

    if (database.backend() == LayoutDatabase::Backend::Oasis) {
        const auto* index = database.oasis_index();
        if (index == nullptr) {
            throw std::logic_error("flat OASIS read without an index");
        }
        std::vector<geometry::OasisCellLocalSubjects> found(1);
        geometry::OasisPolygonProcessor::collect_cell_local_subjects(
            *index, index->cells[database.index_cell_of(cell_id)],
            {layer_key}, found, consume);
        result.found[0] = found[0].zero_width_paths;
        result.found[1] = found[0].degenerate_rings;
        result.found[2] = found[0].collinear_rings;
        // found[3] stays zero: an OASIS point list carries its own count, so
        // there is no partial coordinate pair for the format to state.
        return result;
    }

    std::vector<CellLayerRings> found(1);
    decode_cell_layers(database, database.cell(cell_id), {layer_key}, found,
                       consume);
    result.found[0] = found[0].zero_width_paths;
    result.found[1] = found[0].degenerate_rings;
    result.found[2] = found[0].collinear_rings;
    result.found[3] = found[0].malformed_xy;
    return result;
}

LayerRead finish_flat(const LayoutDatabase& database,
                      const std::string& name, LayerTables& layer,
                      const FlatRead& streamed) {
    if (streamed.polygons > 0) layer.cells_with_content = 1;
    log::info("layer " + name + " cell " + database.cells().front().name +
              ": " + log::count(streamed.polygons) + " polygons, " +
              log::count(streamed.vertices) + " vertices (streamed)");
    layer.read = true;
    const LayerRead read = summarize(layer);
    log::info("layer " + name + " TOTAL: " +
              log::count(read.polygon_count) + " polygons, " +
              log::count(read.edge_count) + " edges, from " +
              log::count(read.cells_with_geometry) + " cells");
    report_findings(name, streamed.found);
    return read;
}

// The two attempts the general path also gets, and the one way this differs
// from it: there the decode is already in hand when a coordinate overflows,
// so widening costs only a re-lay. Here the decode and the push are the same
// pass, so the retry re-reads the cell's records. That is the price of never
// holding the rings, and it is paid on a path that fires once per run at
// most.
LayerRead read_flat(const LayoutDatabase& database, uint32_t layer_key,
                    const std::string& name, LayerTables& layer,
                    PolygonContent& content) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        layer.clear();
        try {
            return finish_flat(
                database, name, layer,
                stream_flat(database, layer_key, content));
        } catch (const common::CoordOverflow& overflow) {
            if (attempt > 0) throw;
            log::info("layer " + name + ": coordinate " +
                      std::to_string(overflow.value()) +
                      " does not fit int32 -- widening the run and re-laying "
                      "this layer");
            layer.clear();
            database.promote_coord_width();
        }
    }
    return LayerRead {};
}

} // namespace

LayerRead read_layer(const LayoutDatabase& database, uint32_t layer_key) {
    GeometryStore& store = database.geometry();
    const std::string name = layer_label(layer_key);

    // Reading a layer ALLOCATES its id (spec 3.a); everything downstream
    // carries the id rather than the (layer, datatype) pair. The id is also
    // where this layer's tables live, so interning and finding the tables are
    // the same step.
    const uint32_t lay_id = store.layers.intern(
        layer_of(layer_key), datatype_of(layer_key), LayerType::Polygon);
    LayerTables& layer = store.layer(lay_id);
    PolygonContent& content = layer.polygon();
    // A SECOND READ IS A MISTAKE, NOT A CACHE HIT. It used to return the
    // tables it already had, which reads as a kindness and is not one:
    // the caller believes they hold a fresh layer, the arrays they were
    // handed the first time are the SAME arrays, and forgetting through
    // either handle invalidates both. Two handles onto one buffer is the
    // shape of a use-after-free, and the way to not have it is to not
    // hand out the second.
    //
    // The layout's own release of the layer (the engine's forget, which
    // the Python Layout reaches privately) destroys the LayerTables
    // outright, so the next intern builds one with read false and a read
    // is allowed again. The public Layer.forget() on a read does nothing
    // -- the read stays valid -- so the message does not offer forgetting
    // as a way back: it tells the caller to reuse the layer it already has.
    if (layer.read) {
        throw std::runtime_error(
            "layer " + name + " has already been read (" +
            log::count(content.polygons.size()) +
            " polygons). Reading it again would hand out a second handle "
            "onto the same arrays, and forgetting through either would "
            "invalidate both. The layer the first read returned is still "
            "valid (forget() does not release a read): reuse it.");
    }

    if (streams_flat(database, store)) {
        return read_flat(database, layer_key, name, layer, content);
    }

    const std::vector<uint32_t> keys {layer_key};
    const std::vector<CellId> candidates =
        candidate_cells(database, layer_key, false);

    // Each cell owns a disjoint byte span, so the decode is embarrassingly
    // parallel. Results are collected PER CELL and appended afterwards in cell
    // order, so polygon ids and the edge table are identical whatever the
    // thread count (R6 determinism).
    //
    // NOTHING HERE PUSHES A COORDINATE. Every push happens in the serial
    // assembly below, which is why an overflow can never escape this parallel
    // region -- and why, when one fires, the decode is still in hand and the
    // retry costs no re-decode. What a decode CAN throw -- a malformed
    // record, an allocation -- is carried out by the guard and rethrown
    // after the join: unwinding out of the region itself is std::terminate.
    std::vector<CellLayerRings> decoded(candidates.size());
    const int64_t count = static_cast<int64_t>(candidates.size());
    common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) if(count > 1)
    for (int64_t i = 0; i < count; ++i) {
        failure.guard([&] {
            std::vector<CellLayerRings> one(1);
            decode_cell_rings(database, candidates[i], keys, one);
            decoded[static_cast<size_t>(i)] = std::move(one[0]);
        });
    }
    failure.rethrow();

    // Assemble into THIS LAYER'S tables. At most two attempts: if a
    // coordinate does not fit the current width, empty them, widen the whole
    // run, and lay the layer down again.
    for (int attempt = 0; attempt < 2; ++attempt) {
        layer.clear();

        try {
            for (size_t i = 0; i < decoded.size(); ++i) {
                if (decoded[i].rings.empty()) continue;
                const size_t before = content.verts.size();
                // A cell's LOCAL geometry belongs to that cell's identity
                // variant; placed copies come from the instance rows, which
                // carry the translation.
                const uint32_t variant = store.design.variants.intern(
                    candidates[i], database.cell(candidates[i]).name,
                    CellTransform {});
                for (const common::Ring& ring : decoded[i].rings) {
                    // Where this ring's vertices begin, and how many it
                    // added. A ring too degenerate to bound area appends
                    // nothing and takes no polygon row -- so the polygon
                    // table addresses the vertex table directly and needs
                    // no owner column on the vertices at all.
                    const uint64_t start = content.verts.size();
                    content.verts.append_ring(ring);
                    const uint64_t added = content.verts.size() - start;
                    if (added > 0) {
                        content.polygons.append(variant, start,
                                              static_cast<uint32_t>(added));
                    }
                }
                ++layer.cells_with_content;
                log::info("layer " + name + " cell " +
                          database.cell(candidates[i]).name + ": " +
                          log::count(decoded[i].rings.size()) + " polygons, " +
                          log::count(content.verts.size() - before) + " vertices");
            }
        } catch (const common::CoordOverflow& overflow) {
            if (attempt > 0) throw;
            log::info("layer " + name + ": coordinate " +
                      std::to_string(overflow.value()) +
                      " does not fit int32 -- widening the run and re-laying "
                      "this layer");
            layer.clear();
            database.promote_coord_width();
            continue;
        }

        // Read, even if it produced nothing: a layer the file carries but
        // leaves empty must not be decoded again on the next ask.
        layer.read = true;
        const LayerRead read = summarize(layer);
        log::info("layer " + name + " TOTAL: " +
                  log::count(read.polygon_count) + " polygons, " +
                  log::count(read.edge_count) + " edges, from " +
                  log::count(read.cells_with_geometry) + " cells");
        // ONE REPORT PER FINDING PER LAYER, and what it does is the
        // user's choice -- see common::Policy. The handling of the
        // geometry is NOT the choice: what each reader already keeps or
        // drops it goes on keeping or dropping, and this decides only
        // whether anybody hears about it.
        //
        // Reported HERE, in the serial assembly, and not in the decode.
        // The decode is an OpenMP region; throwing out of one is
        // undefined, and a warning printed from N threads interleaves.
        // By this point the counts are summed and the run is single
        // threaded again.
        uint64_t found[4] = {0, 0, 0, 0};
        for (const CellLayerRings& bucket : decoded) {
            found[0] += bucket.zero_width_paths;
            found[1] += bucket.degenerate_rings;
            found[2] += bucket.collinear_rings;
            found[3] += bucket.malformed_xy;
        }
        report_findings(name, found);
        return read;
    }
    return LayerRead {};   // unreachable: attempt 1 rethrows
}

void reconstruct_cell_instances(const LayoutDatabase& database, CellId cell,
                                std::vector<InstanceRef>& out) {
    // Record-shaped rows, straight FROM the design tables -- nothing else
    // holds them. Rows were emitted per parent cell in ascending cell id,
    // so each table is sorted by the parent's CELL and the cell's run is
    // found by binary search (no stored spans; the mapping is positional
    // through the parent variant's cell). Interleaving of singles and
    // arrays within a cell is not preserved (singles first).
    const GeometryStore& store = database.geometry();
    const DesignRegistry& design = store.design;
    if (!design.instances_read) return;
    const auto parent_cell_of = [&design](const auto& table, size_t row) {
        return design.variants.get(table.parent_cell_trans_id[row]).cell;
    };
    const auto run_of = [&](const auto& table) {
        size_t lo = 0, hi = table.size();
        while (lo < hi) {   // first row with parent cell >= cell
            const size_t mid = (lo + hi) / 2;
            if (parent_cell_of(table, mid) < cell) lo = mid + 1; else hi = mid;
        }
        size_t lo2 = lo, hi2 = table.size();
        while (lo2 < hi2) { // first row with parent cell > cell
            const size_t mid = (lo2 + hi2) / 2;
            if (parent_cell_of(table, mid) <= cell) lo2 = mid + 1;
            else hi2 = mid;
        }
        return std::pair<size_t, size_t>(lo, lo2);
    };
    const auto as_ref = [&](uint32_t variant_id) {
        const CellTransRecord& variant = design.variants.get(variant_id);
        const CellTransform transform =
            design.variants.transform_of(variant_id);
        InstanceRef ref;
        ref.child = variant.cell;
        ref.strans_flags = transform.x_reflection
            ? uint16_t {0x8000u} : uint16_t {0u};
        ref.magnification = transform.magnification;
        ref.angle_degrees = transform.angle_degrees;
        return ref;
    };
    const auto [s0, s1] = run_of(design.instances);
    for (size_t k = s0; k < s1; ++k) {
        InstanceRef ref = as_ref(design.instances.ref_cell_trans_id[k]);
        ref.kind = InstanceKind::Sref;
        ref.origin = common::Point {design.instances.x.at(k),
                                    design.instances.y.at(k)};
        out.push_back(ref);
    }
    const auto [a0, a1] = run_of(design.arrays);
    for (size_t k = a0; k < a1; ++k) {
        InstanceRef ref = as_ref(design.arrays.ref_cell_trans_id[k]);
        ref.kind = InstanceKind::Aref;
        ref.origin = common::Point {design.arrays.x.at(k),
                                    design.arrays.y.at(k)};
        ref.repetition.columns =
            static_cast<uint16_t>(design.arrays.columns[k]);
        ref.repetition.rows = static_cast<uint16_t>(design.arrays.rows[k]);
        ref.repetition.column_step_x = design.arrays.col_step_x.at(k);
        ref.repetition.column_step_y = design.arrays.col_step_y.at(k);
        ref.repetition.row_step_x = design.arrays.row_step_x.at(k);
        ref.repetition.row_step_y = design.arrays.row_step_y.at(k);
        out.push_back(ref);
    }
}

namespace {

// One cell's local geometry box over `keys`, streamed: every ring the
// layer read would store is bounded and dropped at once, so the cell's
// geometry is never held -- a flat monster cell costs one ring of memory,
// not its whole content. Both backends, through the same consumer the
// streamed flat read uses, so the rings bounded here are exactly the rings
// a read stores.
void bound_cell_geometry(const LayoutDatabase& database, CellId cell_id,
                         const std::vector<uint32_t>& keys,
                         common::BBox& box) {
    const auto bound = [&box](common::Ring&& ring, size_t, bool) {
        for (const common::Point& point : ring) box.update(point.x, point.y);
    };
    if (database.backend() == LayoutDatabase::Backend::Oasis) {
        const auto* index = database.oasis_index();
        if (index == nullptr) {
            throw std::logic_error("cell boxes: OASIS read without an index");
        }
        std::vector<geometry::OasisCellLocalSubjects> found(keys.size());
        geometry::OasisPolygonProcessor::collect_cell_local_subjects(
            *index, index->cells[database.index_cell_of(cell_id)], keys,
            found, bound);
        return;
    }
    std::vector<CellLayerRings> found(keys.size());
    decode_cell_layers(database, database.cell(cell_id), keys, found, bound);
}

// Widen one cell's local box by every text it carries, each as its point.
//
// A label counts toward a cell's box exactly as the reference's cell box
// counts it: the GF180 IO corner cell's cell-name texts sit at its origin,
// 65 um outside the drawn frame, and a box of the geometry alone gave a die
// of 84,004 um2 where the reference's is 125,428 um2. The texts bounded are
// the ones a label read stores for this cell: its recorded label keys, or
// -- when the open recorded none -- the keys the format's own decoder finds
// in its span (cell_label_keys). Transient cost: the cell's decoded texts
// (an origin and a string each), dropped before the next cell.
void bound_cell_texts(const LayoutDatabase& database, CellId cell_id,
                      common::BBox& box) {
    const CellRecord& cell = database.cell(cell_id);
    std::vector<uint32_t> found_keys;
    if (cell.local_label_keys.empty()) {
        cell_label_keys(database, cell, found_keys);
    }
    const std::vector<uint32_t>& keys =
        cell.local_label_keys.empty() ? found_keys : cell.local_label_keys;
    if (keys.empty()) return;
    std::vector<CellLayerTexts> texts(keys.size());
    decode_cell_texts(database, cell_id, keys, texts);
    for (const CellLayerTexts& layer : texts) {
        for (const common::Point& origin : layer.origins) {
            box.update(origin.x, origin.y);
        }
    }
}

} // namespace

std::vector<common::BBox> cell_geometry_boxes(const LayoutDatabase& database) {
    // THE KEYS A LAYER READ WOULD DECODE A CELL FOR: its own list, or --
    // for a cell whose open recorded none -- every geometry layer of the
    // file, as candidate_cells hands such a cell to every layer's read.
    // A file with no geometry layer can still carry texts, so an empty key
    // list skips the geometry walk only, never the labels.
    const std::vector<uint32_t> every_key = geometry_layer_keys(database);
    const int64_t count = static_cast<int64_t>(database.cells().size());
    std::vector<common::BBox> boxes(database.cells().size());
    // Built once, here, before the threads ask for it (it is built on
    // first use).
    if (database.backend() == LayoutDatabase::Backend::Oasis) {
        (void) database.oasis_index();
    }
    common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) if(count > 1)
    for (int64_t i = 0; i < count; ++i) {
        failure.guard([&] {
            // a cell outside the read scope is one no layer read decodes:
            // it bounds nothing (and the chosen top does not reach it)
            if (!database.in_read_scope(static_cast<CellId>(i))) return;
            const CellRecord& cell = database.cell(static_cast<CellId>(i));
            const std::vector<uint32_t>& keys =
                cell.local_layer_keys.empty() ? every_key
                                              : cell.local_layer_keys;
            common::BBox& box = boxes[static_cast<size_t>(i)];
            if (!keys.empty()) {
                bound_cell_geometry(database, static_cast<CellId>(i), keys,
                                    box);
            }
            bound_cell_texts(database, static_cast<CellId>(i), box);
        });
    }
    failure.rethrow();
    return boxes;
}

std::vector<uint32_t> geometry_layer_keys(const LayoutDatabase& database) {
    std::vector<uint32_t> keys;
    for (const CellRecord& cell : database.cells()) {
        keys.insert(keys.end(), cell.local_layer_keys.begin(),
                    cell.local_layer_keys.end());
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

std::vector<uint32_t> label_layer_keys(const LayoutDatabase& database) {
    const int64_t count = static_cast<int64_t>(database.cells().size());
    std::vector<std::vector<uint32_t>> per_cell(database.cells().size());
    common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) if(count > 1)
    for (int64_t i = 0; i < count; ++i) {
        failure.guard([&] {
            // An open that recorded the keys already knows; otherwise the
            // format's own decoder answers (cell_label_keys above).
            const CellRecord& cell = database.cell(static_cast<CellId>(i));
            if (!cell.local_label_keys.empty()) {
                per_cell[static_cast<size_t>(i)] = cell.local_label_keys;
            } else {
                cell_label_keys(database, cell,
                                per_cell[static_cast<size_t>(i)]);
            }
        });
    }
    failure.rethrow();
    std::vector<uint32_t> keys;
    for (const auto& one : per_cell) {
        keys.insert(keys.end(), one.begin(), one.end());
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

LabelRead read_labels(const LayoutDatabase& database, uint32_t label_key) {
    GeometryStore& store = database.geometry();
    const std::string name = layer_label(label_key);

    // A TEXT LAYER IS ITS OWN LAYER. 63/0 read as geometry and 63/0 read
    // as labels are two layers with two ids and two sets of tables; they
    // shared one until 2026-08-16, so forgetting the geometry destroyed
    // the labels.
    const uint32_t lay_id = store.layers.intern(
        layer_of(label_key), datatype_of(label_key), LayerType::Text);
    LayerTables& layer = store.layer(lay_id);
    TextContent& content = layer.text();
    if (layer.read) {
        log::info("labels " + name + ": already read, " +
                  log::count(content.texts.size()) + " texts");
        return summarize_labels(layer);
    }

    const std::vector<uint32_t> keys {label_key};
    const std::vector<CellId> candidates =
        candidate_cells(database, label_key, true);

    std::vector<CellLayerTexts> decoded(candidates.size());
    const int64_t count = static_cast<int64_t>(candidates.size());
    common::RegionFailure failure;
#pragma omp parallel for schedule(dynamic, 1) if(count > 1)
    for (int64_t i = 0; i < count; ++i) {
        failure.guard([&] {
            std::vector<CellLayerTexts> one(1);
            decode_cell_texts(database, candidates[i], keys, one);
            decoded[static_cast<size_t>(i)] = std::move(one[0]);
        });
    }
    failure.rethrow();

    for (int attempt = 0; attempt < 2; ++attempt) {
        layer.clear();

        try {
            for (size_t i = 0; i < decoded.size(); ++i) {
                if (decoded[i].origins.empty()) continue;
                const uint32_t variant = store.design.variants.intern(
                    candidates[i], database.cell(candidates[i]).name,
                    CellTransform {});
                for (size_t k = 0; k < decoded[i].origins.size(); ++k) {
                    content.texts.append(
                        variant,
                        decoded[i].origins[k],
                        k < decoded[i].strings.size() ? decoded[i].strings[k]
                                                      : std::string());
                }
                ++layer.cells_with_content;
                log::info("labels " + name + " cell " +
                          database.cell(candidates[i]).name + ": " +
                          log::count(decoded[i].origins.size()) + " texts");
            }
        } catch (const common::CoordOverflow& overflow) {
            if (attempt > 0) throw;
            log::info("labels " + name + ": coordinate " +
                      std::to_string(overflow.value()) +
                      " does not fit int32 -- widening the run and re-laying "
                      "this layer");
            layer.clear();
            database.promote_coord_width();
            continue;
        }

        layer.read = true;
        const LabelRead read = summarize_labels(layer);
        log::info("labels " + name + " TOTAL: " +
                  log::count(read.text_count) + " texts, from " +
                  log::count(read.cells_with_labels) + " cells");
        return read;
    }
    return LabelRead {};   // unreachable: attempt 1 rethrows
}

ReadPolygon read_polygon_columns(LayoutDatabase& database, int layer, int datatype) {
    const auto key = (static_cast<uint32_t>(layer) << 16) | static_cast<uint32_t>(datatype);
    const bool started_narrow = database.coord_width() == common::CoordWidth::Int32;
    const auto read = read_layer(database, key);
    auto& store = database.geometry();
    const auto id = read.lay_id;
    if (!store.find_layer(id)) {
        throw std::runtime_error("layer " + std::to_string(layer) + "/" +
                                 std::to_string(datatype) + " read but has no tables");
    }
    const bool narrow = database.coord_width() == common::CoordWidth::Int32;
    auto& content = store.layer(id).polygon();
    auto& starts = content.polygons.vertex_start;
    // The reader has already computed each prefix. The public signed offsets
    // add the total as a sentinel and own their storage apart from the read.
    struct Offsets {
        OwnerGeneration owner{OwnerType::KernelColumn, 1};
        std::vector<int64_t> values;
    };
    auto offsets = std::make_shared<Offsets>();
    offsets->values.reserve(starts.size() + 1);
    offsets->values.insert(offsets->values.end(), starts.begin(), starts.end());
    offsets->values.push_back(static_cast<int64_t>(content.verts.x.size()));
    OwnerToken offset_owner(std::shared_ptr<const OwnerGeneration>(offsets, &offsets->owner));
    return {id, started_narrow && !narrow,
            store.polygon_column(id, PolygonColumn::X),
            store.polygon_column(id, PolygonColumn::Y),
            store.polygon_column(id, PolygonColumn::Sizes),
            TypedSpan::from_column(store.owner_token(id), content.polygons.cell_trans_id),
            TypedSpan::from_column(std::move(offset_owner), offsets->values),
            narrow ? store.track_promotion(id) : nullptr};
}

DesignColumns design_columns(OpenedLayout& layout, DesignTable table) {
    auto& design = layout.database().geometry().design;
    const auto owner = layout.token();
    const auto field = [&](auto& column) { return TypedSpan::from_column(owner, column); };
    const auto coord = [&](auto& column) { return coord_span(owner, column); };
    // The tables with fewer than 11 columns start from a value-initialized result and assign the
    // used columns. A braced list that names only the first columns of the array relies on the
    // compiler to construct the rest, and GCC 15.2 leaves them uninitialized (their owner
    // pointers are then released as garbage when the result is destroyed).
    DesignColumns out{};
    switch (table) {
        case DesignTable::Instances: {
            auto& rows = design.instances;
            out.columns[0] = field(rows.instance_id);
            out.columns[1] = field(rows.ref_cell_trans_id);
            out.columns[2] = field(rows.parent_cell_trans_id);
            out.columns[3] = coord(rows.x);
            out.columns[4] = coord(rows.y);
            return out;
        }
        case DesignTable::Arrays: {
            auto& rows = design.arrays;
            return {{field(rows.instance_id), field(rows.ref_cell_trans_id),
                     field(rows.parent_cell_trans_id), field(rows.columns), field(rows.rows),
                     coord(rows.x), coord(rows.y), coord(rows.col_step_x),
                     coord(rows.col_step_y), coord(rows.row_step_x), coord(rows.row_step_y)}};
        }
        case DesignTable::Edges:
            out.columns[0] = field(design.edge_parent_ct);
            out.columns[1] = field(design.edge_ref_ct);
            return out;
    }
    throw std::invalid_argument("unknown placement table");
}

ReadLabels read_label_columns(LayoutDatabase& database, int layer, int texttype) {
    const auto key = (static_cast<uint32_t>(layer) << 16) | static_cast<uint32_t>(texttype);
    const auto width = database.coord_width();
    const auto id = read_labels(database, key).lay_id;
    auto& store = database.geometry();
    if (!store.find_layer(id)) {
        throw std::runtime_error("text layer " + std::to_string(layer) + "/" +
                                 std::to_string(texttype) + " read but has no tables");
    }
    const auto owner = store.owner_token(id);
    auto& rows = store.layer(id).text().texts;
    return {id, width != database.coord_width(),
            TypedSpan::from_column(owner, rows.cell_trans_id),
            coord_span(owner, rows.x), coord_span(owner, rows.y), TextColumn(owner, rows.text)};
}

} // namespace davinci::hierarchy
