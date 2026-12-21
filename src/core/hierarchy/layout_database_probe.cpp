/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "common/checked_math.hpp"
#include "common/log.hpp"
#include "geometry/path_stroke.hpp"
#include "geometry/klayout_box.hpp"
#include "geometry/oasis_polygon_processor.hpp"
#include "hierarchy/hierarchy_reader_shared.hpp"
#include "hierarchy/layer_reader.hpp"
#include "hierarchy/layout_database.hpp"
#include "io/layout_probe.hpp"
#include "io/layout_probe_profile.hpp"
#include "io/oasis_probe.hpp"
#include "hierarchy/placement_tree.hpp"
#include "io/parsers/oasis_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace davinci::hierarchy {

namespace {

namespace oasis = io::parsers::oasis;

// Clamp a wide coordinate or extent to the signed coordinate range. O(1).
[[nodiscard]] int64_t clamp_coord(__int128 value) noexcept {
    return static_cast<int64_t>(std::clamp<__int128>(value, INT64_MIN, INT64_MAX));
}

// Reject an unrepresentable transformed coordinate instead of wrapping it.
[[nodiscard]] int64_t exact_coord(__int128 value) {
    if (value < INT64_MIN || value > INT64_MAX) {
        throw std::overflow_error("profile: transformed coordinate out of range");
    }
    return static_cast<int64_t>(value);
}

// Add counts with saturation; UINT64_MAX preserves overflow for totals.
[[nodiscard]] uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    uint64_t value;
    return __builtin_add_overflow(a, b, &value) ? UINT64_MAX : value;
}

// Multiply counts with saturation, including intermediate local tallies.
[[nodiscard]] uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
    uint64_t value;
    return __builtin_mul_overflow(a, b, &value) ? UINT64_MAX : value;
}

// What one OASIS geometry record becomes in a layer read, ONE copy of it: the
// rings kept, their points, and how many of those points are an estimate.
// The rules are the reader's (oasis_polygon_processor.cpp): a ring drops its
// repeated points and its closing point and is refused below three points or
// at zero area; paths use the actual stroker's acceptance. Fixed shapes
// use their constructed corners; polygon counters are cached on the point
// list. Outline points of paths, trapezoids and circles remain estimates.
// O(1) for fixed shapes/polygons; O(points) time and scratch for paths.
struct RecordYield {
    uint64_t polygons = 0;
    uint64_t points = 0;
    uint64_t estimated_points = 0;
};

// THE OPEN'S PHASES, timed when DAVINCI_OPEN_PROFILE is set (read once per
// open): mark() closes a phase, report() prints one stderr line --
// `[open-profile] <path> bytes=<image> image=<s> walk=<s> ... total=<s>`, the
// phases each probe marks (GDS: cells, instances; OASIS: index, instances;
// `image` only when the layout image is built first). Without the variable it
// costs one getenv per open.
class OpenPhaseTimer {
public:
    // The clock is read only when profiling is on.
    OpenPhaseTimer() : m_on(std::getenv("DAVINCI_OPEN_PROFILE") != nullptr) {
        if (m_on) m_start = m_last = std::chrono::steady_clock::now();
    }

    // Close the phase `name` at now. O(1).
    void mark(const char* name) {
        if (!m_on) return;
        const auto now = std::chrono::steady_clock::now();
        m_line += std::string(" ") + name + "=" +
                  std::to_string(std::chrono::duration<double>(now - m_last).count());
        m_last = now;
    }

    // Print the phases of this open (nothing when off).
    void report(const std::string& path, uint64_t image_bytes) const {
        if (!m_on) return;
        const double total =
            std::chrono::duration<double>(m_last - m_start).count();
        std::fprintf(stderr, "[open-profile] %s bytes=%llu%s total=%f\n", path.c_str(),
                     static_cast<unsigned long long>(image_bytes), m_line.c_str(), total);
    }

private:
    bool m_on;
    std::chrono::steady_clock::time_point m_start;
    std::chrono::steady_clock::time_point m_last;
    std::string m_line;
};

// Use cached exact polygon counters and the decoder construction for other shapes.
// Paths outside stroke range retain an estimated yield, deferring refusal to read.
[[nodiscard]] RecordYield oasis_record_yield(const oasis::OasisLayoutIndex& index,
                                             const oasis::GeometryRecord& record) {
    RecordYield yield;
    // Integer translations preserve closed-ring acceptance. Paths need their
    // actual outline; fixed shapes have at most 32 constructed points.
    if (record.kind != oasis::IndexedRecordKind::Polygon &&
        record.kind != oasis::IndexedRecordKind::Placement) {
        bool kept = false;
        bool stroke_range_refused = false;
        const common::Rings rings = geometry::oasis_record_rings(
            index, record, common::Transform::identity(), &stroke_range_refused);
        for (const auto& ring : rings) {
            io::RingCounter counter;
            for (const auto& point : ring) counter.add(point.x, point.y);
            kept |= record.kind == oasis::IndexedRecordKind::Path
                ? ring.size() >= 3u : counter.closed_ring_kept();
        }
        if (!kept && !stroke_range_refused) return yield;
    }
    const auto point_list = [&]() -> const oasis::PointListDescriptor* {
        if (record.point_list_index >= index.point_lists.size()) return nullptr;
        return &index.point_lists[record.point_list_index];
    };
    switch (record.kind) {
        case oasis::IndexedRecordKind::Rectangle:
            // Four corners; a zero extent collapses the ring below three
            // points and the reader drops it.
            if (record.dim_x != 0 && record.dim_y != 0) {
                yield.polygons = 1;
                yield.points = 4;
            }
            break;
        case oasis::IndexedRecordKind::Polygon:
            if (const oasis::PointListDescriptor* list = point_list();
                list != nullptr && !list->closed_ring_zero_area) {
                yield.polygons = 1;
                yield.points = list->closed_ring_points;
            }
            break;
        case oasis::IndexedRecordKind::Path:
            if (const oasis::PointListDescriptor* list = point_list();
                list != nullptr && record.path_halfwidth() > 0) {
                yield.polygons = 1;
                yield.points = io::estimated_path_outline_points(
                    list->distinct_points, false);
                yield.estimated_points = yield.points;
            }
            break;
        case oasis::IndexedRecordKind::Trapezoid:
        case oasis::IndexedRecordKind::CTrapezoid:
            if (record.dim_x != 0 || record.dim_y != 0) {
                // A compact trapezoid of types 16-23 is a triangle.
                const bool triangle =
                    record.kind == oasis::IndexedRecordKind::CTrapezoid &&
                    record.ctrapezoid_type >= 16u && record.ctrapezoid_type <= 23u;
                yield.polygons = 1;
                yield.points = triangle ? 3u : 4u;
                yield.estimated_points = yield.points;
            }
            break;
        case oasis::IndexedRecordKind::Circle:
            if (record.circle_radius() > 0) {
                yield.polygons = 1;
                yield.points =
                    static_cast<uint64_t>(geometry::detail::kCirclePoints);
                yield.estimated_points = yield.points;
            }
            break;
        case oasis::IndexedRecordKind::Placement:
            break;
    }
    return yield;
}

// The area of ONE copy's own box (dbu^2): what a fill ratio sums. The record's
// stored box spans its whole repetition, so it is not used for a repeated
// record; the copy's extent comes from its own dimensions or point list.
// O(1).
[[nodiscard]] double oasis_copy_box_area(const oasis::OasisLayoutIndex& index,
                                         const oasis::GeometryRecord& record) {
    // Expand a point-list extent without overflowing signed coordinate differences.
    const auto list_box = [&](long double margin) -> double {
        if (record.point_list_index >= index.point_lists.size()) return 0.0;
        const common::BBox& box = index.point_lists[record.point_list_index].local_bbox;
        if (box.is_empty()) return 0.0;
        return static_cast<double>(static_cast<long double>(box.max_x) - box.min_x + 2 * margin) *
               static_cast<double>(static_cast<long double>(box.max_y) - box.min_y + 2 * margin);
    };
    switch (record.kind) {
        case oasis::IndexedRecordKind::Rectangle:
        case oasis::IndexedRecordKind::Trapezoid:
        case oasis::IndexedRecordKind::CTrapezoid:
            return static_cast<double>(record.dim_x) * static_cast<double>(record.dim_y);
        case oasis::IndexedRecordKind::Polygon:
            return list_box(0);
        case oasis::IndexedRecordKind::Path:
            return list_box(static_cast<long double>(record.path_halfwidth()) +
                            std::max(std::fabs(static_cast<long double>(record.path_extension_start())),
                                     std::fabs(static_cast<long double>(record.path_extension_end()))));
        case oasis::IndexedRecordKind::Circle: {
            const double d = 2.0 * static_cast<double>(record.circle_radius());
            return d * d;
        }
        case oasis::IndexedRecordKind::Placement:
            break;
    }
    return 0.0;
}

// The repetition a record points at, or null for a single copy; throws on an
// index past the table, as the reader does.
[[nodiscard]] const oasis::RepetitionDescriptor* record_repetition(
    const oasis::OasisLayoutIndex& index, uint32_t repetition_index) {
    if (repetition_index == oasis::kInvalidIndex) return nullptr;
    if (repetition_index >= index.repetitions.size()) {
        throw std::runtime_error("oasis probe: invalid repetition index");
    }
    return &index.repetitions[repetition_index];
}

// One OASIS cell's counts per key, sorted by key (see io::LayerTally):
// every geometry record's yield times its repetition's copies, every text
// record's copies. Nothing is expanded. A text grid with a zero step reads
// one copy along that step, as the label reader does; an explicit text
// list is counted whole (the reader also drops a copy repeating the one
// before it, which the count cannot see). O(records + path points + L log L).
void tally_oasis_cell(const oasis::OasisLayoutIndex& index,
                      const oasis::CellDescriptor& cell,
                      std::vector<io::LayerTally>& layers,
                      std::vector<io::LabelTally>& labels) {
    std::unordered_map<uint32_t, size_t> layer_slot;
    for (const uint32_t record_index : cell.geometry_record_indices) {
        if (record_index >= index.geometry_records.size()) continue;
        const oasis::GeometryRecord& record = index.geometry_records[record_index];
        if (record.kind == oasis::IndexedRecordKind::Placement ||
            !record.layer_key_valid) {
            continue;
        }
        const auto slot = layer_slot.emplace(record.packed_layer_key, layers.size());
        if (slot.second) {
            io::LayerTally fresh;
            fresh.key = record.packed_layer_key;
            layers.push_back(fresh);
        }
        io::LayerTally& tally = layers[slot.first->second];
        const uint64_t copies = oasis::repetition_site_count(
            record_repetition(index, record.repetition_index));
        const RecordYield yield = oasis_record_yield(index, record);
        tally.polygons = sat_add(tally.polygons, sat_mul(yield.polygons, copies));
        tally.points = sat_add(tally.points, sat_mul(yield.points, copies));
        tally.estimated_points = sat_add(tally.estimated_points, sat_mul(yield.estimated_points, copies));
        // The record's box already spans its repetition and a path's margin.
        if (yield.polygons > 0 && !record.bbox.is_empty()) {
            tally.cover(record.bbox.min_x, record.bbox.min_y, record.bbox.max_x,
                        record.bbox.max_y);
            tally.shape_box_area +=
                oasis_copy_box_area(index, record) * static_cast<double>(copies);
        }
        // THE REFERENCE'S BOX of the record over its repetition, by its own
        // reader's keep rules (not the read's yield above): a rectangle always
        // (a zero side included); a polygon of three or more points; a circle
        // of positive radius; a path of two or more points, by the reference's
        // path box (hierarchy/klayout_extent); trapezoids as built.
        common::BBox kbox;
        switch (record.kind) {
            case oasis::IndexedRecordKind::Rectangle:
            case oasis::IndexedRecordKind::Trapezoid:
            case oasis::IndexedRecordKind::CTrapezoid:
                kbox = record.bbox;
                break;
            case oasis::IndexedRecordKind::Polygon:
                if (record.point_list_index < index.point_lists.size() &&
                    index.point_lists[record.point_list_index].point_count >= 3u) {
                    kbox = record.bbox;
                }
                break;
            case oasis::IndexedRecordKind::Circle:
                if (record.circle_radius() > 0) kbox = record.bbox;
                break;
            case oasis::IndexedRecordKind::Path:
                if (record.point_list_index < index.point_lists.size() &&
                    index.point_lists[record.point_list_index].point_count >= 2u) {
                    const common::Ring points = geometry::oasis_record_points(index, record);
                    const geometry::klayout::KBox copy = geometry::klayout::path_box(
                        points, common::checked_mul(record.path_halfwidth(), 2, "oasis path width"),
                        record.path_extension_start(), record.path_extension_end());
                    if (!copy.empty()) {
                        const common::BBox d = oasis::repetition_extent(index, record.repetition_index);
                        kbox = common::BBox {copy.x0 + d.min_x, copy.y0 + d.min_y,
                                             copy.x1 + d.max_x, copy.y1 + d.max_y};
                    }
                }
                break;
            default:
                break;
        }
        if (!kbox.is_empty()) tally.cover_k(kbox.min_x, kbox.min_y, kbox.max_x, kbox.max_y);
    }
    std::unordered_map<uint32_t, size_t> label_slot;
    for (const uint32_t record_index : cell.text_record_indices) {
        if (record_index >= index.text_records.size()) continue;
        const oasis::TextRecord& text = index.text_records[record_index];
        if (text.textlayer > 0xFFFFu || text.texttype > 0xFFFFu) continue;
        const uint32_t key = pack_layer_key(static_cast<uint16_t>(text.textlayer),
                                            static_cast<uint16_t>(text.texttype));
        const auto slot = label_slot.emplace(key, labels.size());
        if (slot.second) {
            io::LabelTally fresh;
            fresh.key = key;
            labels.push_back(fresh);
        }
        const oasis::RepetitionDescriptor* repetition =
            record_repetition(index, text.repetition_index);
        uint64_t copies = oasis::repetition_site_count(repetition);
        if (repetition != nullptr) {
            if (repetition->kind == oasis::RepetitionKind::Rectangular) {
                copies = sat_mul(repetition->spacing_x == 0 ? 1u : repetition->columns,
                                 repetition->spacing_y == 0 ? 1u : repetition->rows);
            } else if (repetition->kind == oasis::RepetitionKind::Regular) {
                const bool flat_u = repetition->v1_x == 0 && repetition->v1_y == 0;
                const bool flat_v = repetition->v2_x == 0 && repetition->v2_y == 0;
                copies = sat_mul(flat_u ? 1u : repetition->columns,
                                 flat_v ? 1u : repetition->rows);
            }
        }
        auto& texts = labels[slot.first->second].texts;
        texts = sat_add(texts, copies);
        // The reference's box of the text over its repetition: its point at
        // every copy.
        const common::BBox d = oasis::repetition_extent(index, text.repetition_index);
        labels[slot.first->second].cover_k(text.position.x + d.min_x, text.position.y + d.min_y,
                                           text.position.x + d.max_x, text.position.y + d.max_y);
    }
    const auto by_key = [](const auto& a, const auto& b) { return a.key < b.key; };
    std::sort(layers.begin(), layers.end(), by_key);
    std::sort(labels.begin(), labels.end(), by_key);
}

} // namespace


// Probe GDS once, retaining counts, local boxes and placement metadata.
LayoutDatabase LayoutDatabase::probe_file(const std::string& path) {
    // THE LAYOUT IMAGE (io::ImageMode): either the probe streams the file and
    // the reader maps it after, or the reader's bytes come first -- mapped,
    // copied, or (a .gz) inflated ONCE -- and the probe walks them.
    const io::ImageMode mode = io::image_mode();
    OpenPhaseTimer timer;
    std::shared_ptr<io::StreamReader> image;
    io::LayoutProbe probe;
    if (mode == io::ImageMode::Stream) {
        probe = io::probe_gds(path);
        timer.mark("walk");
    } else {
        image = std::make_shared<io::StreamReader>(path, mode == io::ImageMode::Copy);
        timer.mark("image");
        // Borrow payloads and use the runtime's thread count for cell walks.
        // SERIAL by measurement: splitting the walk by CELL bought ~20 % on
        // TTIHP25b (459 MB) but lost ~18 % on basilisk (1.73 GB) and nothing
        // on greyhound_09, whose bytes sit in one or two cells (12 threads,
        // interleaved against the serial walk). The parallel walk stays
        // available through probe_gds_bytes' thread count until it can split
        // inside a cell.
        probe = io::probe_gds_bytes(image->data(), image->size(), path, 1);
        timer.mark("walk");
    }

    LayoutDatabase database;
    database.m_backend = Backend::Gds;
    database.m_source_path = path;
    database.m_dbu = probe.dbu;

    // The mapping is created but NOT faulted in: pages are touched only when
    // a cell's span is decoded. This is the difference between an open that
    // costs megabytes and one that costs the size of the file.
    database.m_source = image ? image : std::make_shared<io::StreamReader>(path);

    // The PCell context cell is already gone: probe_gds drops it, and does not
    // count the reference it makes, so the top cell analysis there saw the
    // design as KLayout sees it. See io::is_pcell_context_cell.
    if (probe.context_cells_dropped > 0) {
        log::info("gds: dropped " + log::count(probe.context_cells_dropped) +
                  " PCell context cell(s), as KLayout does -- metadata about "
                  "how the layout was generated, never placed, and otherwise "
                  "read as a top cell the design does not have");
    }
    database.m_cells.reserve(probe.cells.size());
    for (size_t i = 0; i < probe.cells.size(); ++i) {
        CellRecord cell;
        cell.id = static_cast<CellId>(i);
        cell.name = probe.cells[i].name;
        cell.source_span = RawSpan {probe.cells[i].offset, probe.cells[i].size};
        // THE INDEX, stored at open. Without it candidate_cells cannot prune
        // and every layer read decodes every cell's span -- a seven-layer
        // stack walking the whole file seven times over.
        cell.local_layer_keys = probe.cells[i].layer_keys;
        cell.local_label_keys = probe.cells[i].label_keys;
        database.m_cell_by_name.emplace(cell.name, cell.id);
        database.m_cells.push_back(std::move(cell));
    }
    for (const size_t index : probe.top_cells) {
        database.m_top_cells.push_back(static_cast<CellId>(index));
    }
    if (database.m_top_cells.empty()) {
        throw std::runtime_error("layout probe: no top-level structure found");
    }

    // THE WIDTH IS THE FORMAT'S (R9): GDS XY records are 4-byte signed
    // integers, so a GDS run is int32 -- decided here, computed from
    // nothing. A composition that later leaves int32 takes the declared
    // promote/raise path; the open never reads a geometry payload to
    // find out.
    database.m_coord_width = common::CoordWidth::Int32;
    log::info("gds: coordinate width int32 -- the format's own (R9)");
    // The widest raw coordinate determines the source coordinate width.
    // Per-layer boxes below are retained separately for profile geometry.
    database.m_max_abs_coord = probe.max_abs_coord;
    // The per-cell local counts the probe took on the way past. Without
    // these the GDS path reported zero polygons for every cell.
    for (size_t i = 0; i < probe.cells.size() &&
                       i < database.m_cells.size(); ++i) {
        database.m_cells[i].local_element_count = probe.cells[i].local_elements;
        database.m_cells[i].local_vertex_count = probe.cells[i].local_vertices;
        database.m_cells[i].local_layer_tallies =
            std::move(probe.cells[i].layer_tallies);
        database.m_cells[i].local_label_tallies =
            std::move(probe.cells[i].label_tallies);
    }
    std::string tops;
    for (const CellId id : database.m_top_cells) {
        if (!tops.empty()) tops += ", ";
        tops += database.m_cells[id].name;
    }
    log::info("top cell" +
              std::string(database.m_top_cells.size() == 1 ? " " : "s ") + tops);

    // THE INSTANCE TABLES, from the same single pass. Every SREF/AREF the
    // hop met is already a full record on its ProbedCell; all that is left
    // is resolving child NAMES to cell ids -- done here, after every cell is
    // known, so a forward reference costs nothing -- and laying the records
    // onto the CellRecords as-is. No second walk over the file ever decodes
    // a placement again.
    // DIRECT EMISSION (user directive 2026-08-20): each probe record
    // becomes its table row RIGHT HERE -- no InstanceRef staging, no
    // per-cell vectors, nothing transient beyond the loop variables. The
    // uniquify happens in the same motion: intern() collapses each
    // (cell, transform) into cell_trans as its row is laid down.
    timer.mark("cells");
    GeometryStore& store = database.geometry();
    uint64_t kept_sref = 0;
    uint64_t kept_aref = 0;
    uint64_t dropped_refs = 0;
    uint64_t next_id = 0;
    std::unordered_set<uint64_t> seen_edges;
    const auto note_edge = [&](uint32_t parent_ct, uint32_t ref_ct) {
        const uint64_t key =
            (static_cast<uint64_t>(parent_ct) << 32) | ref_ct;
        if (seen_edges.insert(key).second) {
            store.design.edge_parent_ct.push_back(parent_ct);
            store.design.edge_ref_ct.push_back(ref_ct);
        }
    };
    // Child ordinals -> cell ids, resolved ONCE per distinct name -- the
    // probe interned the names, so this is one lookup per name, not per
    // placement.
    std::vector<CellId> cell_of_ordinal(probe.ref_names.size(),
                                        kInvalidCellId);
    for (size_t o = 0; o < probe.ref_names.size(); ++o) {
        const auto it = database.m_cell_by_name.find(probe.ref_names[o]);
        if (it != database.m_cell_by_name.end()) {
            cell_of_ordinal[o] = it->second;
        }
    }
    for (size_t i = 0; i < probe.cells.size(); ++i) {
        if (probe.cells[i].places.empty()) continue;
        const CellId parent = static_cast<CellId>(i);
        const uint32_t parent_variant = store.design.variants.intern(
            parent, database.m_cells[i].name, CellTransform {});
        for (const io::ProbedPlacement& place : probe.cells[i].places) {
            const CellId child = place.child < cell_of_ordinal.size()
                ? cell_of_ordinal[place.child] : kInvalidCellId;
            if (child == kInvalidCellId) {
                // A reference to a cell the file does not define -- the
                // PCell context cell is the known case -- or a malformed
                // element that never named one. Dropped, counted, reported.
                ++dropped_refs;
                continue;
            }
            CellTransform transform;
            transform.magnification = place.magnification;
            transform.angle_degrees = place.angle_degrees;
            transform.x_reflection = (place.strans & 0x8000u) != 0u;
            const uint32_t child_variant = store.design.variants.intern(
                child, database.m_cells[child].name, transform);
            note_edge(parent_variant, child_variant);
            CellRecord& parent_record = database.m_cells[i];
            ++parent_record.placement_rows;
            // Placement columns are populated at open, before the layer
            // reader's promotion/retry path can run. Check the complete
            // row before appending any columns: a failed partial append
            // would leave their lengths out of sync. GDS records remain
            // int32; the run widens only when its own placement data needs
            // the wider arithmetic window (including decoded AREF steps).
            const auto needs_wide = [](const common::Point& point) {
                return point.x < -common::kNarrowCoordLimit ||
                       point.x > common::kNarrowCoordLimit ||
                       point.y < -common::kNarrowCoordLimit ||
                       point.y > common::kNarrowCoordLimit;
            };
            if (database.m_coord_width == common::CoordWidth::Int32 &&
                (needs_wide(place.origin) ||
                 (place.is_aref && (needs_wide(place.col_step) ||
                                    needs_wide(place.row_step))))) {
                database.promote_coord_width();
            }
            if (place.is_aref) {
                const uint32_t columns = std::max<uint32_t>(place.columns, 1u);
                const uint32_t rows = std::max<uint32_t>(place.rows, 1u);
                parent_record.placement_sites +=
                    static_cast<uint64_t>(columns) * rows;
                store.design.arrays.append(
                    next_id++, child_variant, parent_variant, place.origin,
                    columns, rows, place.col_step, place.row_step);
                ++kept_aref;
            } else {
                ++parent_record.placement_sites;
                store.design.instances.append(
                    next_id++, child_variant, parent_variant, place.origin);
                ++kept_sref;
            }
        }
        // The probe's copy of this cell's records is dead the moment its
        // rows land -- freed here so the open's peak never holds both
        // forms at once.
        std::vector<io::ProbedPlacement>().swap(probe.cells[i].places);
    }
    // THE VERIFICATION: every record the pass counted is a row or an
    // accounted drop. GDS is exactly 1:1 -- an SREF is one instance row, an
    // AREF is one array row -- so any difference is a broken reader.
    const uint64_t found = probe.sref_records + probe.aref_records;
    if (kept_sref + kept_aref + dropped_refs != found) {
        throw std::runtime_error(
            "layout probe: " + std::to_string(found) +
            " instance/AREF records found but " +
            std::to_string(kept_sref + kept_aref) + " kept + " +
            std::to_string(dropped_refs) + " dropped -- records were lost");
    }
    log::info("gds instances: " + log::count(probe.sref_records) +
              " SREF + " + log::count(probe.aref_records) +
              " AREF records -> " + log::count(kept_sref) + " + " +
              log::count(kept_aref) + " rows" +
              (dropped_refs > 0
                   ? " (" + log::count(dropped_refs) +
                         " unresolved references dropped)"
                   : ""));
    if (probe.aref_step_remainders > 0) {
        log::info("gds instances: " +
                  log::count(probe.aref_step_remainders) +
                  " AREF lattice(s) had a span that is NOT a whole multiple "
                  "of the count -- steps rounded to nearest by remainder "
                  "(the file breaks the format's own guarantee)");
    }
    store.design.instances_read = true;
    store.design.placement_records = kept_sref + kept_aref;
    log::info("cell_trans: " + log::count(store.design.variants.size()) +
              " unique (cell, transform) combinations");
    timer.mark("instances");
    timer.report(path, image ? image->size() : 0);
    return database;
}

// The OASIS twin of probe_file. Same contract, and the same three things
// settled ONCE at open: a name and a byte span per cell, the unit and the top
// cell, and WHICH LAYERS EACH CELL CARRIES.
//
// The index used to be built on first use rather than here. That saved
// nothing for any run that reads a layer -- the build happens once either way
// -- and it cost the thing that matters: no per-cell layer keys reached the
// database, so candidate_cells could not prune and every layer read
// considered every cell. Reading a seven-layer stack meant seven full sweeps.
//
// The walks all run at open, over a stream or a reader image:
// the record-and-CBLOCK hop that finds the cells, the name tables that give
// them their names, and the per-cell content walk that records what they
// hold. A GDS file needs one pass for the same answer, because a GDS record
// carries its own length and the layer numbers sit in 2-byte records the hop
// can read as it goes.
// Build the OASIS index, retaining local counts, boxes and placement metadata.
// Input is a layout path; the returned database owns its reader and index.
// Map/Copy share the root image with the index in O(1) time and space; parsing
// cost follows the records and inflated CBLOCK content in every mode.
LayoutDatabase LayoutDatabase::probe_oasis(const std::string& path) {
    // Create the image before probing in Map/Copy mode. A compressed image is
    // expanded by the reader once; both the probe and index borrow its bytes.
    const io::ImageMode mode = io::image_mode();
    OpenPhaseTimer timer;
    std::shared_ptr<io::StreamReader> image;
    io::OasisProbe probe;
    if (mode == io::ImageMode::Stream) {
        probe = io::probe_oasis(path);
        timer.mark("walk");
    } else {
        image = std::make_shared<io::StreamReader>(path, mode == io::ImageMode::Copy);
        timer.mark("image");
        probe = io::probe_oasis_bytes(
            std::span<const uint8_t>(image->data(), image->size()), path);
        timer.mark("walk");
    }

    LayoutDatabase database;
    database.m_backend = Backend::Oasis;
    database.m_source_path = path;
    database.m_dbu = probe.dbu;
    database.m_source = image ? image : std::make_shared<io::StreamReader>(path);

    if (probe.cells.empty()) {
        throw std::runtime_error("oasis probe: layout contains no cells: " +
                                 path);
    }
    // Same drop as the GDS path, and for the same reason: KLayout writes its
    // PCell context cell into OASIS too, and removes it when it reads one
    // back. See io::is_pcell_context_cell.
    size_t dropped = 0;
    database.m_cells.reserve(probe.cells.size());
    for (size_t i = 0; i < probe.cells.size(); ++i) {
        if (io::is_pcell_context_cell(probe.cells[i].name)) {
            ++dropped;
            continue;
        }
        CellRecord cell;
        cell.id = static_cast<CellId>(database.m_cells.size());
        cell.name = probe.cells[i].name;
        cell.oasis_reference = probe.cells[i].reference;
        cell.has_oasis_reference = true;
        cell.source_span = RawSpan {probe.cells[i].offset, probe.cells[i].size};
        database.m_cell_by_name.emplace(cell.name, cell.id);
        database.m_cells.push_back(std::move(cell));
    }
    if (dropped > 0) {
        log::info("oasis: dropped " + log::count(dropped) +
                  " PCell context cell(s), as KLayout does");
    }
    // Dropping every cell would leave nothing to read, and the check above
    // ran before the drop.
    if (database.m_cells.empty()) {
        throw std::runtime_error("oasis probe: layout contains no cells other "
                                 "than PCell context: " + path);
    }

    // The top cell is named by S_TOP_CELL when the writer emitted one. When it
    // did not, the probe cannot say without a reference scan it deliberately
    // did not do, so fall back to the first cell and SAY so rather than
    // presenting a guess as a fact.
    CellId top = kInvalidCellId;
    if (!probe.top_cell.empty()) {
        top = database.find_cell(probe.top_cell);
    }
    if (top == kInvalidCellId) {
        top = 0;
        log::info("oasis probe: no S_TOP_CELL property; using the first cell "
                  "(" + database.m_cells[0].name + ") as top");
    }
    database.m_top_cells.push_back(top);

    log::info("probed OASIS " + path + ": " +
              log::count(database.m_cells.size()) + " cells, dbu " +
              std::to_string(database.m_dbu) + ", read " +
              log::count(probe.bytes_read) + " bytes, skipped " +
              log::count(probe.cblocks_skipped) + " CBLOCKs (" +
              log::count(probe.cblock_bytes_skipped) + " bytes)");
    if (probe.cell_offsets_from_property) {
        log::info("oasis probe: S_CELL_OFFSET agreed with the record walk on "
                  "every cell");
    }

    // THE INDEX IS BUILT HERE, at open, not on first use.
    //
    // It was lazy, and the cost of that was not the build -- which happens
    // once either way -- but that nothing carried the per-cell layer keys
    // across into the database. candidate_cells therefore pruned nothing, and
    // every layer read considered every cell in the design.
    //
    // The walk makes several passes over its source, and this is where
    // they are paid: the probe above hopped records and CBLOCKs to find the
    // cells, the name tables are inflated to give those cells their names,
    // and the index below walks each cell's content to record what it holds.
    if (image) {
        // Install the shared-image index before ensure_oasis_index builds the
        // cell mapping. The database is still local, so no lock is needed.
        log::info("oasis: building the geometry index (" + path + ")");
        database.m_oasis_index = std::make_shared<oasis::OasisLayoutIndex>(
            oasis::OasisHierarchyBuilder::build_index(oasis::OasisByteStore(image)));
    }
    const io::parsers::oasis::OasisLayoutIndex* index =
        database.ensure_oasis_index();
    timer.mark("index");

    // ADOPT THE INDEX'S NAME where the probe could only invent one.
    //
    // The probe resolves names from the CELLNAME table; a file need not
    // declare one, and may write its names where the probe does not look. The
    // index inflates everything and usually does resolve them. Carrying
    // "cell_11" instead of "Crossings" is not just cosmetic: a report names
    // its cells, and every consumer joins a report to a layout BY NAME, so a
    // placeholder makes the report unusable against the design it came from.
    //
    // Only a name the probe marked as invented is replaced, so a real name is
    // never overwritten by a disagreement.
    if (index != nullptr) {
        size_t adopted = 0;
        for (size_t i = 0; i < database.m_cells.size(); ++i) {
            if (!probe.cells[i].name_is_fallback) continue;
            const uint32_t index_cell = database.index_cell_of(
                static_cast<CellId>(i));
            if (index_cell >= index->cells.size()) continue;
            const std::string& better = index->cells[index_cell].name;
            if (better.empty() || better == database.m_cells[i].name) continue;
            database.m_cell_by_name.erase(database.m_cells[i].name);
            database.m_cells[i].name = better;
            database.m_cell_by_name.emplace(better,
                                            database.m_cells[i].id);
            ++adopted;
        }
        if (adopted > 0) {
            log::info("oasis: took " + log::count(adopted) +
                      " cell name(s) from the geometry index -- the file's "
                      "CELLNAME table did not give them to the probe");
        }
    }

    if (index != nullptr) {
        size_t indexed = 0;
        for (size_t i = 0; i < database.m_cells.size(); ++i) {
            const uint32_t index_cell = database.index_cell_of(
                static_cast<CellId>(i));
            if (index_cell >= index->cells.size()) continue;
            const io::parsers::oasis::CellDescriptor& source =
                index->cells[index_cell];
            append_packed_keys(source.local_layer_keys,
                               database.m_cells[i].local_layer_keys);
            append_packed_keys(source.local_label_keys,
                               database.m_cells[i].local_label_keys);
            tally_oasis_cell(*index, source,
                             database.m_cells[i].local_layer_tallies,
                             database.m_cells[i].local_label_tallies);
            ++indexed;
        }
        log::info("oasis index: layer keys stored for " +
                  log::count(indexed) + " cells");
    }

    // THE INSTANCE TABLES, from the index the open just built. The content
    // walk already parsed every PLACEMENT record and its repetition to get
    // past them; converting them to InstanceRefs is arithmetic over what is
    // already in memory -- the file is not touched again. Records stay
    // as-is: a lattice repetition is one Aref row (tiled only past the
    // 65,535 uint16 grid limit); an explicit-offset repetition is the one
    // case the FILE enumerates its sites, so it lands as that many single
    // rows.
    if (index == nullptr) {
        throw std::runtime_error(
            "oasis probe: geometry index unavailable -- instance tables "
            "cannot be built: " + path);
    }
    // OASIS WIDTH IS EVALUATED (R9): the widest |x-or-y| across every
    // cell's local box, every placement offset and every placed-placement
    // box the index composed at build. Decided BEFORE any table exists, so
    // every column is born at the right width; the declared promote path
    // stays as the guard beyond it.
    int64_t widest = 0;
    // |v| through uint64, so -2^63 (whose negation int64 cannot hold) widens
    // to INT64_MAX instead of being undefined: it needs the int64 width either way.
    const auto widen = [&widest](int64_t v) {
        const uint64_t a = std::min<uint64_t>(
            common::magnitude(v), static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
        if (a > static_cast<uint64_t>(widest)) widest = static_cast<int64_t>(a);
    };
    const auto widen_box = [&widen](const common::BBox& box) {
        if (box.is_empty()) return;
        widen(box.min_x); widen(box.min_y);
        widen(box.max_x); widen(box.max_y);
    };
    for (const auto& cell : index->cells) widen_box(cell.local_bbox);
    for (const auto& placement : index->placement_records) {
        widen(placement.transform.offset_x);
        widen(placement.transform.offset_y);
        widen_box(placement.bbox);
    }
    database.m_max_abs_coord = widest;
    database.m_coord_width = common::select_coord_width(widest);
    log::info(common::coord_width_decision(database.m_coord_width, widest,
                                           database.m_dbu));

    // DIRECT EMISSION (user directive 2026-08-20): each placement record's
    // rows are laid down as they decode -- ONE reused scratch holds one
    // cell's records at a time, nothing accumulates. The uniquify happens
    // in the same motion via intern(). The independent per-record expected
    // count PROVES nothing was lost.
    GeometryStore& store = database.geometry();
    uint64_t records_found = 0;
    uint64_t expected_rows = 0;
    uint64_t unresolved = 0;
    uint64_t kept_rows = 0;
    uint64_t next_id = 0;
    std::vector<InstanceRef> scratch;
    std::unordered_set<uint64_t> seen_edges;
    const auto note_edge = [&](uint32_t parent_ct, uint32_t ref_ct) {
        const uint64_t key =
            (static_cast<uint64_t>(parent_ct) << 32) | ref_ct;
        if (seen_edges.insert(key).second) {
            store.design.edge_parent_ct.push_back(parent_ct);
            store.design.edge_ref_ct.push_back(ref_ct);
        }
    };
    for (size_t i = 0; i < database.m_cells.size(); ++i) {
        const uint32_t source = database.index_cell_of(
            static_cast<CellId>(i));
        if (source < index->cells.size()) {
            for (const uint32_t placement_index :
                 index->cells[source].placement_record_indices) {
                if (placement_index >= index->placement_records.size()) {
                    continue;
                }
                ++records_found;
                const uint64_t rows = reader_detail::expected_instance_rows(
                    *index, index->placement_records[placement_index]);
                if (rows == 0) ++unresolved;
                expected_rows += rows;
            }
        }
        scratch.clear();
        reader_detail::decode_oasis_cell_instances(
            database, database.m_cells[i], scratch);
        if (scratch.empty()) continue;
        kept_rows += scratch.size();
        const CellId parent = static_cast<CellId>(i);
        const uint32_t parent_variant = store.design.variants.intern(
            parent, database.m_cells[i].name, CellTransform {});
        for (const InstanceRef& record : scratch) {
            // A CHILD THAT DID NOT RESOLVE IS DROPPED, NOT INDEXED. The
            // decoder writes kInvalidCellId when a placement names a
            // cell the file does not define, and m_cells[kInvalidCellId]
            // is a read hundreds of megabytes past the end -- it handed
            // intern() a std::string that was not one and the process
            // died with no exception. The GDS path above has always
            // dropped and counted these; this one indexed blind.
            if (record.child >= database.m_cells.size()) {
                ++unresolved;
                continue;
            }
            CellTransform transform;
            transform.magnification = record.magnification;
            transform.angle_degrees = record.angle_degrees;
            transform.x_reflection = record.x_reflection_flag();
            const uint32_t child_variant = store.design.variants.intern(
                record.child, database.m_cells[record.child].name,
                transform);
            note_edge(parent_variant, child_variant);
            ++database.m_cells[i].placement_rows;
            database.m_cells[i].placement_sites +=
                record.kind == InstanceKind::Aref
                    ? static_cast<uint64_t>(
                          std::max<uint32_t>(record.repetition.columns, 1u)) *
                          std::max<uint32_t>(record.repetition.rows, 1u)
                    : 1u;
            if (record.kind == InstanceKind::Aref) {
                store.design.arrays.append(
                    next_id++, child_variant, parent_variant, record.origin,
                    std::max<uint32_t>(record.repetition.columns, 1u),
                    std::max<uint32_t>(record.repetition.rows, 1u),
                    common::Point {record.repetition.column_step_x,
                                   record.repetition.column_step_y},
                    common::Point {record.repetition.row_step_x,
                                   record.repetition.row_step_y});
            } else {
                store.design.instances.append(
                    next_id++, child_variant, parent_variant, record.origin);
            }
        }
    }
    // THE VERIFICATION: the rows kept must be exactly the rows every record
    // is DEFINED to become -- counted independently, record by record, from
    // the repetition descriptors. A mismatch is a broken conversion.
    if (kept_rows != expected_rows) {
        throw std::runtime_error(
            "oasis probe: " + std::to_string(records_found) +
            " placement records must become " +
            std::to_string(expected_rows) + " rows but " +
            std::to_string(kept_rows) + " were kept -- records were lost");
    }
    log::info("oasis instances: " + log::count(records_found) +
              " placement records -> " + log::count(kept_rows) + " rows" +
              (unresolved > 0
                   ? " (" + log::count(unresolved) +
                         " unresolved targets dropped)"
                   : ""));
    store.design.instances_read = true;
    store.design.placement_records = records_found - unresolved;
    log::info("cell_trans: " + log::count(store.design.variants.size()) +
              " unique (cell, transform) combinations");
    // Converted and verified: the placement half of the index is dead
    // weight from here on.
    database.strip_placement_index();
    timer.mark("instances");
    timer.report(path, image ? image->size() : 0);
    return database;
}

// Count stored geometry only in the selected read scope, retaining the chosen
// top's flat counts. All products are checked before any scalar is published.
ReadLayerTotals LayoutDatabase::read_layer_totals(const PlacementTree& tree, uint32_t key) const {
    if (tree.multiplicity_overflowed()) throw std::overflow_error("read totals: multiplicity overflow");
    const auto& multiplicity = tree.multiplicity();
    const auto& reached = tree.reached();
    if (multiplicity.size() != m_cells.size() || reached.size() != m_cells.size() || !tree.matches_store())
        throw std::invalid_argument("read totals: stale placement tree");
    ReadLayerTotals totals;
    // Reject signed-size overflow, including saturated local probe counts.
    const auto add = [](uint64_t& sum, uint64_t value, uint64_t times) {
        uint64_t product, result;
        if (__builtin_mul_overflow(value, times, &product) ||
            __builtin_add_overflow(sum, product, &result) || result > uint64_t{INT64_MAX})
            throw std::overflow_error("read totals: probe count overflow");
        sum = result;
    };
    for (size_t cell = 0; cell < m_cells.size(); ++cell) {
        const uint64_t stored = reached[cell] && in_read_scope(static_cast<CellId>(cell)) ? 1 : 0;
        for (const auto& tally : m_cells[cell].local_layer_tallies) {
            if (tally.key != key) continue;
            add(totals.stored_polygons, tally.polygons, stored);
            add(totals.stored_points, tally.points, stored);
            add(totals.flat_polygons, tally.polygons, multiplicity[cell]);
            add(totals.flat_points, tally.points, multiplicity[cell]);
        }
    }
    return totals;
}

LayerReadCost LayoutDatabase::read_cost(
        uint32_t layer_key, const std::vector<uint8_t>* scope) const {
    if (scope != nullptr && !scope->empty() && scope->size() != m_cells.size()) {
        throw std::invalid_argument("read cost: scope must have one flag per cell");
    }
    LayerReadCost cost;
    const uint64_t bytes_per_point =
        m_coord_width == common::CoordWidth::Int32 ? 8u : 16u;
    const auto add = [](uint64_t& total, uint64_t value) {
        uint64_t sum;
        if (__builtin_add_overflow(total, value, &sum)) {
            throw std::overflow_error("read cost: count exceeds uint64_t");
        }
        total = sum;
    };
    const auto bytes = [](uint64_t count, uint64_t width) {
        uint64_t result;
        if (__builtin_mul_overflow(count, width, &result)) {
            throw std::overflow_error("read cost: table bytes exceed uint64_t");
        }
        return result;
    };
    for (size_t c = 0; c < m_cells.size(); ++c) {
        if (scope != nullptr) {
            if (!scope->empty() && (*scope)[c] == 0) continue;
        } else if (!in_read_scope(static_cast<CellId>(c))) {
            continue;
        }
        const CellRecord& cell = m_cells[c];
        if (!cell.local_layer_keys.empty() &&
            !std::binary_search(cell.local_layer_keys.begin(),
                                cell.local_layer_keys.end(), layer_key)) {
            continue;
        }
        add(cost.cells, 1u);
        add(cost.span_bytes_to_walk, cell.source_span.size);
        const auto tally = std::lower_bound(
            cell.local_layer_tallies.begin(), cell.local_layer_tallies.end(),
            layer_key, [](const io::LayerTally& row, uint32_t key) {
                return row.key < key;
            });
        if (tally == cell.local_layer_tallies.end() || tally->key != layer_key) {
            continue;
        }
        add(cost.points_to_decode, tally->points);
        add(cost.bytes_held, bytes(tally->points, bytes_per_point));
        add(cost.bytes_held, bytes(tally->polygons, 16u));
    }
    return cost;
}

// Aggregate local counts; saturation markers and signed-size overflow set overflow.
LayerCountTotals LayoutDatabase::layer_count_totals(const uint64_t* multiplicity,
                                                    size_t count) const {
    if (count != m_cells.size() || (count > 0 && multiplicity == nullptr)) {
        throw std::invalid_argument(
            "layer totals: " + std::to_string(count) + " multiplicities for " +
            std::to_string(m_cells.size()) + " cells");
    }
    // Rows are created per key on first sight, then sorted by key with the
    // columns permuted together. One row per distinct key: L x 64 B.
    LayerCountTotals totals;
    std::unordered_map<uint32_t, size_t> row_of_key;
    bool overflow = false;
    // a + b * m into `slot`, wrapping, with the overflow remembered.
    const auto add_product = [&overflow](uint64_t& slot, uint64_t value,
                                         uint64_t times) {
        uint64_t product = 0;
        uint64_t sum = 0;
        overflow |= __builtin_mul_overflow(value, times, &product);
        overflow |= __builtin_add_overflow(slot, product, &sum);
        slot = sum;
        overflow |= sum > static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    };
    for (size_t c = 0; c < m_cells.size(); ++c) {
        const uint64_t m = multiplicity[c];
        for (const io::LayerTally& tally : m_cells[c].local_layer_tallies) {
            const auto found = row_of_key.emplace(tally.key, totals.keys.size());
            if (found.second) {
                totals.keys.push_back(tally.key);
                totals.stored_polygons.push_back(0);
                totals.stored_points.push_back(0);
                totals.flat_polygons.push_back(0);
                totals.flat_points.push_back(0);
                totals.estimated_flat_points.push_back(0);
                totals.single_flat_polygons.push_back(0);
                totals.cells.push_back(0);
            }
            const size_t row = found.first->second;
            add_product(totals.stored_polygons[row], tally.polygons, 1u);
            add_product(totals.stored_points[row], tally.points, 1u);
            add_product(totals.flat_polygons[row], tally.polygons, m);
            add_product(totals.flat_points[row], tally.points, m);
            add_product(totals.estimated_flat_points[row], tally.estimated_points, m);
            if (m == 1u) add_product(totals.single_flat_polygons[row], tally.polygons, 1u);
            totals.cells[row] += 1u;
        }
    }
    totals.overflow = overflow;

    std::vector<size_t> order(totals.keys.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&totals](size_t a, size_t b) {
        return totals.keys[a] < totals.keys[b];
    });
    const auto permute = [&order](auto& column) {
        auto sorted = column;
        for (size_t i = 0; i < order.size(); ++i) sorted[i] = column[order[i]];
        column.swap(sorted);
    };
    permute(totals.keys);
    permute(totals.stored_polygons);
    permute(totals.stored_points);
    permute(totals.flat_polygons);
    permute(totals.flat_points);
    permute(totals.estimated_flat_points);
    permute(totals.single_flat_polygons);
    permute(totals.cells);
    return totals;
}

// =========================================================================
// Per-layer hierarchicalness (io/layout_probe_profile.hpp)
// =========================================================================

namespace {

// A closed box at 64 bits; empty when x0 > x1.
struct ProfileBox {
    int64_t x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    // Empty boxes have an inverted endpoint on either axis.
    [[nodiscard]] bool empty() const noexcept { return x0 > x1 || y0 > y1; }
    // Subtract exactly in wide integers before converting area factors to double.
    [[nodiscard]] double area() const noexcept {
        return empty() ? 0.0
                       : static_cast<double>(static_cast<__int128>(x1) - x0) *
                         static_cast<double>(static_cast<__int128>(y1) - y0);
    }
    // Largest extent, saturated when endpoints span more than INT64_MAX.
    [[nodiscard]] int64_t extent() const noexcept {
        return empty() ? 0 : clamp_coord(std::max(static_cast<__int128>(x1) - x0,
                                                   static_cast<__int128>(y1) - y0));
    }
};

// Copy an enclosing tree box without narrowing its coordinates.
[[nodiscard]] ProfileBox from_coord(const ProfileTreeBox& b) noexcept {
    return ProfileBox {b.x0, b.y0, b.x1, b.y1};
}

// Copy a local enclosing box to the tree interface.
[[nodiscard]] ProfileTreeBox to_coord(const ProfileBox& b) noexcept {
    return ProfileTreeBox {b.x0, b.y0, b.x1, b.y1};
}

// Enclose both boxes, preserving the nonempty operand when one is empty.
void unite(ProfileBox& a, const ProfileBox& b) noexcept {
    if (b.empty()) return;
    if (a.empty()) { a = b; return; }
    a.x0 = std::min(a.x0, b.x0); a.y0 = std::min(a.y0, b.y0);
    a.x1 = std::max(a.x1, b.x1); a.y1 = std::max(a.y1, b.y1);
}

// Grow by a nonnegative reach, saturating at coordinate limits. O(1).
[[nodiscard]] ProfileBox grown(const ProfileBox& b, int64_t r) noexcept {
    if (b.empty()) return b;
    return ProfileBox {clamp_coord(static_cast<__int128>(b.x0) - r),
                       clamp_coord(static_cast<__int128>(b.y0) - r),
                       clamp_coord(static_cast<__int128>(b.x1) + r),
                       clamp_coord(static_cast<__int128>(b.y1) + r)};
}

// Translate exactly in wide arithmetic; reject unrepresentable endpoints.
[[nodiscard]] ProfileBox shifted(const ProfileBox& b, __int128 dx, __int128 dy) {
    if (b.empty()) return b;
    return ProfileBox {exact_coord(b.x0 + dx), exact_coord(b.y0 + dy),
                       exact_coord(b.x1 + dx), exact_coord(b.y1 + dy)};
}

// The gap between two closed boxes: the floored Euclidean distance when they
// are apart, 0 when they touch, and minus the smaller overlap extent when
// their interiors overlap. A lower bound on the gap between any shapes the
// boxes cover. O(1).
[[nodiscard]] int64_t box_gap(const ProfileBox& a, const ProfileBox& b) noexcept {
    const __int128 dx = std::max({static_cast<__int128>(b.x0) - a.x1,
                                  static_cast<__int128>(a.x0) - b.x1, __int128{0}});
    const __int128 dy = std::max({static_cast<__int128>(b.y0) - a.y1,
                                  static_cast<__int128>(a.y0) - b.y1, __int128{0}});
    if (dx == 0 && dy == 0) {
        const __int128 ox = static_cast<__int128>(std::min(a.x1, b.x1)) - std::max(a.x0, b.x0);
        const __int128 oy = static_cast<__int128>(std::min(a.y1, b.y1)) - std::max(a.y0, b.y0);
        return clamp_coord(-std::min(ox, oy));
    }
    // Reserve INT64_MAX for the beyond-reach sentinel. Exact floor sqrt
    // avoids floating rounding turning a lower bound into an upper bound.
    constexpr int64_t limit = INT64_MAX - 1;
    if (dx >= limit || dy >= limit) return limit;
    if (dx == 0) return static_cast<int64_t>(dy);
    if (dy == 0) return static_cast<int64_t>(dx);
    const unsigned __int128 square = dx * dx + dy * dy;
    uint64_t lo = 0, hi = limit;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1) / 2;
        if (static_cast<unsigned __int128>(mid) * mid <= square) lo = mid;
        else hi = mid - 1;
    }
    return static_cast<int64_t>(lo);
}

// a + b for gaps, where kGapBeyondReach absorbs. Both non-negative or b
// beyond: the sum of an inset and a gap.
[[nodiscard]] int64_t gap_add(int64_t inset, int64_t gap) noexcept {
    if (gap == kGapBeyondReach) return kGapBeyondReach;
    int64_t sum = 0;
    if (__builtin_add_overflow(inset, gap, &sum)) return kGapBeyondReach;
    return sum;
}

// One placement's orthogonal transform into its parent's frame (a signed
// permutation matrix and an offset), or not orthogonal.
struct OrthoPlacement {
    bool orthogonal = false;
    int64_t m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    int64_t dx = 0, dy = 0;

    // The box of `b` in the parent frame; unrepresentable endpoints throw. O(1).
    [[nodiscard]] ProfileBox apply(const ProfileBox& b) const {
        if (b.empty()) return b;
        const int64_t xs[2] = {b.x0, b.x1};
        const int64_t ys[2] = {b.y0, b.y1};
        ProfileBox out;
        for (const __int128 x : xs) {
            for (const __int128 y : ys) {
                unite(out, ProfileBox {exact_coord(m00 * x + m01 * y + dx), exact_coord(m10 * x + m11 * y + dy),
                                       exact_coord(m00 * x + m01 * y + dx), exact_coord(m10 * x + m11 * y + dy)});
            }
        }
        return out;
    }

    // The box of `b` (parent frame) in the child frame: the transpose undoes
    // a signed permutation. Out-of-range endpoints throw. O(1).
    [[nodiscard]] ProfileBox unapply(const ProfileBox& b) const {
        if (b.empty()) return b;
        const __int128 xs[2] = {static_cast<__int128>(b.x0) - dx, static_cast<__int128>(b.x1) - dx};
        const __int128 ys[2] = {static_cast<__int128>(b.y0) - dy, static_cast<__int128>(b.y1) - dy};
        ProfileBox out;
        for (const __int128 x : xs) {
            for (const __int128 y : ys) {
                unite(out, ProfileBox {exact_coord(m00 * x + m10 * y), exact_coord(m01 * x + m11 * y),
                                       exact_coord(m00 * x + m10 * y), exact_coord(m01 * x + m11 * y)});
            }
        }
        return out;
    }
};

// The transform of one site of a placement, composed with the identity.
[[nodiscard]] OrthoPlacement site_transform(const ProfileTreeView& tree, uint32_t ref,
                                            uint64_t site) {
    const ProfileSite t = tree.site(ref, site);
    OrthoPlacement out;
    out.orthogonal = t.orthogonal;
    out.m00 = t.m00; out.m01 = t.m01; out.m10 = t.m10; out.m11 = t.m11;
    out.dx = t.dx; out.dy = t.dy;
    return out;
}

// AN OCCUPANCY FOOTPRINT of one sprawling (cell, layer): a bit per square
// tile over the own shapes' box, set where a shape's own box touches the
// tile. Never smaller than the shapes (a tile is set by any touch), so a gap
// measured to its set tiles is a lower bound on the gap to the shapes.
// Bitmap bytes: 8 * ceil(max(1, grid_tiles) / 64) at most, plus object overhead.
class OccupancyGrid {
public:
    // Admit positive dimensions in wide arithmetic before narrowing; empty boxes throw.
    OccupancyGrid(const ProfileBox& box, uint32_t max_tiles) : m_box(box) {
        if (box.empty()) throw std::invalid_argument("profile grid: empty box");
        const unsigned __int128 w = static_cast<__int128>(box.x1) - box.x0;
        const unsigned __int128 h = static_cast<__int128>(box.y1) - box.y0;
        const uint64_t budget = std::max<uint64_t>(1, max_tiles);
        m_tile = std::max<unsigned __int128>(1, static_cast<unsigned __int128>(
            std::ceil(std::sqrt((static_cast<long double>(w) + 1) *
                               (static_cast<long double>(h) + 1) / budget))));
        for (;;) {
            const unsigned __int128 nx = w / m_tile + 1;
            const unsigned __int128 ny = h / m_tile + 1;
            if (nx <= budget && ny <= budget && nx * ny <= budget) {
                m_nx = static_cast<uint32_t>(nx);
                m_ny = static_cast<uint32_t>(ny);
                break;
            }
            m_tile += std::max<unsigned __int128>(1, m_tile / 16);
        }
        m_bits.assign((static_cast<size_t>(m_nx) * m_ny + 63u) / 64u, 0u);
    }

    // Set every tile `b` touches. O(tiles touched).
    void mark(const ProfileBox& b) noexcept {
        uint32_t i0, i1, j0, j1;
        if (!tile_range(b, i0, i1, j0, j1)) return;
        for (uint32_t j = j0; j <= j1; ++j) {
            for (uint32_t i = i0; i <= i1; ++i) set(i, j);
        }
    }

    // The smallest gap from `q` to a set tile within `cap` of it, or
    // kGapBeyondReach. O(tiles in q grown by cap).
    [[nodiscard]] int64_t gap(const ProfileBox& q, int64_t cap) const noexcept {
        uint32_t i0, i1, j0, j1;
        if (!tile_range(grown(q, cap), i0, i1, j0, j1)) return kGapBeyondReach;
        int64_t best = kGapBeyondReach;
        for (uint32_t j = j0; j <= j1; ++j) {
            for (uint32_t i = i0; i <= i1; ++i) {
                if (!test(i, j)) continue;
                const ProfileBox tile {clamp_coord(static_cast<__int128>(m_box.x0) + static_cast<__int128>(i) * static_cast<__int128>(m_tile)),
                                       clamp_coord(static_cast<__int128>(m_box.y0) + static_cast<__int128>(j) * static_cast<__int128>(m_tile)),
                                       clamp_coord(static_cast<__int128>(m_box.x0) + static_cast<__int128>(i + 1) * static_cast<__int128>(m_tile)),
                                       clamp_coord(static_cast<__int128>(m_box.y0) + static_cast<__int128>(j + 1) * static_cast<__int128>(m_tile))};
                best = std::min(best, box_gap(q, tile));
            }
        }
        return best > cap ? kGapBeyondReach : best;
    }

    // Resident bitmap storage, including partial-word rounding.
    [[nodiscard]] size_t bytes() const noexcept { return m_bits.size() * 8u; }

private:
    // Clamp an intersecting box to admitted tile indices without signed overflow.
    [[nodiscard]] bool tile_range(const ProfileBox& b, uint32_t& i0, uint32_t& i1,
                                  uint32_t& j0, uint32_t& j1) const noexcept {
        if (b.empty() || b.x1 < m_box.x0 || b.x0 > m_box.x1 || b.y1 < m_box.y0 ||
            b.y0 > m_box.y1) {
            return false;
        }
        // Convert a coordinate to a clamped, previously admitted tile index.
        const auto index = [this](int64_t v, int64_t lo, uint32_t n) {
            const __int128 k = (static_cast<__int128>(std::max(v, lo)) - lo) / m_tile;
            return static_cast<uint32_t>(std::min<__int128>(k, static_cast<int64_t>(n) - 1));
        };
        i0 = index(b.x0, m_box.x0, m_nx); i1 = index(b.x1, m_box.x0, m_nx);
        j0 = index(b.y0, m_box.y0, m_ny); j1 = index(b.y1, m_box.y0, m_ny);
        return true;
    }
    // Set an admitted tile index; callers provide in-range indices.
    void set(uint32_t i, uint32_t j) noexcept {
        const size_t bit = static_cast<size_t>(j) * m_nx + i;
        m_bits[bit / 64u] |= uint64_t {1} << (bit % 64u);
    }
    // Read an admitted tile index; callers provide in-range indices.
    [[nodiscard]] bool test(uint32_t i, uint32_t j) const noexcept {
        const size_t bit = static_cast<size_t>(j) * m_nx + i;
        return (m_bits[bit / 64u] >> (bit % 64u)) & 1u;
    }

    ProfileBox m_box;
    unsigned __int128 m_tile = 1;
    uint32_t m_nx = 1, m_ny = 1;
    std::vector<uint64_t> m_bits;
};

// Pack a cell and layer key into a unique grid lookup key.
[[nodiscard]] uint64_t grid_key(uint32_t cell, uint32_t layer_key) noexcept {
    return (static_cast<uint64_t>(cell) << 32) | layer_key;
}

// Fill requested GDS grids from complete coordinate pairs and persistent
// layer/datatype state. Paths share the decoder's stroke bounds and acceptance;
// boundaries conservatively mark their point boxes. O(span bytes + stroke work)
// time, with O(largest path) transient scratch. Short scalar payloads preserve
// the previous field, matching the geometry decoder without reading past data.
void fill_gds_grids(const LayoutDatabase& database, const CellRecord& cell,
                    std::unordered_map<uint32_t, OccupancyGrid*>& by_key,
                    uint64_t& shapes) {
    using io::parsers::GdsParser;
    using io::parsers::GdsRecord;
    const uint8_t* ptr = database.span_data(cell.source_span);
    const uint8_t* end = ptr + cell.source_span.size;
    uint16_t layer = 0, datatype = 0, path_type = 0;
    bool in_geom = false, in_path = false;
    int64_t width = 0, bg_ext = 0, end_ext = 0;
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
                in_geom = true; in_path = false; width = bg_ext = end_ext = 0; path_type = 0;
                break;
            case GdsRecord::PATH:
            case GdsRecord::PATH_ALT:
                in_geom = true; in_path = true; width = bg_ext = end_ext = 0; path_type = 0;
                break;
            case GdsRecord::ENDEL:
            case GdsRecord::SREF:
            case GdsRecord::AREF:
            case GdsRecord::TEXT:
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
                if (data_len >= 4u) width = std::llabs(GdsParser::read_be32(data));
                break;
            case GdsRecord::PATHTYPE:
                if (data_len >= 2u) path_type = GdsParser::read_be16(data);
                break;
            case GdsRecord::BGNEXTN:
                if (data_len >= 4u) bg_ext = GdsParser::read_be32(data);
                break;
            case GdsRecord::ENDEXTN:
                if (data_len >= 4u) end_ext = GdsParser::read_be32(data);
                break;
            case GdsRecord::XY: {
                if (!in_geom || data_len < 8u) break;
                const auto found = by_key.find(pack_layer_key(layer, datatype));
                if (found == by_key.end()) break;
                if (in_path && width <= 0) break;
                ProfileBox box;
                common::Ring centerline;
                if (in_path) centerline.reserve(data_len / 8u);
                for (uint32_t i = 0; i + 8u <= data_len; i += 8u) {
                    const int64_t x = GdsParser::read_be32(data + i);
                    const int64_t y = GdsParser::read_be32(data + i + 4u);
                    unite(box, ProfileBox {x, y, x, y});
                    if (in_path) centerline.push_back({x, y});
                }
                if (in_path) {
                    const io::LayerTally stroke = io::gds_path_tally(
                        centerline, path_type, width, bg_ext, end_ext);
                    if (stroke.polygons == 0) break;
                    box = {stroke.x0, stroke.y0, stroke.x1, stroke.y1};
                }
                found->second->mark(box);
                ++shapes;
                break;
            }
            default:
                break;
        }
    }
}

// Fill the grids of one OASIS cell from its index records: each copy's box
// (a repetition of more than 4,096 copies marks its whole span). O(records +
// copies marked + path points), with O(largest path) transient scratch.
void fill_oasis_grids(const io::parsers::oasis::OasisLayoutIndex& index,
                      const io::parsers::oasis::CellDescriptor& cell,
                      std::unordered_map<uint32_t, OccupancyGrid*>& by_key,
                      uint64_t& shapes) {
    for (const uint32_t record_index : cell.geometry_record_indices) {
        if (record_index >= index.geometry_records.size()) continue;
        const oasis::GeometryRecord& record = index.geometry_records[record_index];
        if (record.kind == oasis::IndexedRecordKind::Placement ||
            !record.layer_key_valid || record.bbox.is_empty()) {
            continue;
        }
        const auto found = by_key.find(record.packed_layer_key);
        if (found == by_key.end()) continue;
        if (oasis_record_yield(index, record).polygons == 0) continue;
        const ProfileBox span {record.bbox.min_x, record.bbox.min_y,
                               record.bbox.max_x, record.bbox.max_y};
        const oasis::RepetitionDescriptor* repetition =
            record_repetition(index, record.repetition_index);
        const uint64_t copies = oasis::repetition_site_count(repetition);
        if (repetition == nullptr || copies > 4096u) {
            found->second->mark(span);
            shapes += 1;
            continue;
        }
        // One copy's box: the span less the repetition's extreme offsets.
        int64_t lo_x = 0, lo_y = 0, hi_x = 0, hi_y = 0;
        oasis::for_each_repetition_offset(index, repetition, [&](const common::Point& p) {
            lo_x = std::min(lo_x, p.x); lo_y = std::min(lo_y, p.y);
            hi_x = std::max(hi_x, p.x); hi_y = std::max(hi_y, p.y);
        });
        const ProfileBox one {exact_coord(static_cast<__int128>(span.x0) - lo_x), exact_coord(static_cast<__int128>(span.y0) - lo_y), exact_coord(static_cast<__int128>(span.x1) - hi_x), exact_coord(static_cast<__int128>(span.y1) - hi_y)};
        oasis::for_each_repetition_offset(index, repetition, [&](const common::Point& p) {
            found->second->mark(shifted(one, p.x, p.y));
        });
        shapes += copies;
    }
}

// Whether `values` (sorted, unique) are an arithmetic progression; its step
// in `step` (0 for one value). O(n).
[[nodiscard]] bool arithmetic(const std::vector<int64_t>& values, int64_t& step) {
    const __int128 delta = values.size() > 1 ? static_cast<__int128>(values[1]) - values[0] : 0;
    if (delta > INT64_MAX || delta < INT64_MIN) return false;
    step = static_cast<int64_t>(delta);
    for (size_t i = 2; i < values.size(); ++i) {
        if (static_cast<__int128>(values[i]) - values[i - 1] != step) return false;
    }
    return true;
}

} // namespace

// THE ONE PASS behind both calls. `only_keys` null: the probe-only profile of
// every layer (counts, profiles, classes, co-occurrence, pseudo-arrays; no
// neighbour work). `only_keys` set: the neighbour geometry checks of those
// layers alone (occupancy grids of their sprawling pairs, gaps, isolation,
// unit saving). The shared parts -- the chip box, the array rows, one layer's
// subtree boxes -- are the same code either way.
static HierProfile profile_pass(const LayoutDatabase& database, const ProfileTreeView& tree,
                                HierProfileOptions options,
                                const std::vector<uint32_t>* only_keys) {
    const bool neighbours = only_keys != nullptr;
    HierProfile out;
    std::vector<int64_t>& reaches = options.reaches;
    std::sort(reaches.begin(), reaches.end());
    reaches.erase(std::unique(reaches.begin(), reaches.end()), reaches.end());
    const size_t R = reaches.size();
    out.reaches = reaches;
    out.reach_count = R;
    if (R != 0 && (reaches.front() < 0 || reaches.back() >= INT64_MAX - 1)) {
        throw std::invalid_argument("profile: reach must be in [0, INT64_MAX - 2]");
    }
    const int64_t cap = R == 0 ? 0 : reaches.back() + 1;

    const std::vector<CellRecord>& cells = database.cells();
    const size_t n = cells.size();
    if (tree.cell_count() != n) {
        throw std::invalid_argument("hierarchy profile: the tree is not this layout's");
    }
    const std::vector<uint64_t>& mult = tree.multiplicity();
    const std::vector<uint16_t>& level = tree.levels();
    const std::vector<uint8_t>& reached = tree.reached();
    const uint32_t top = tree.top_cell();
    out.depth = tree.max_level();

    // Cells the top reaches, by level: parents always above children.
    std::vector<uint32_t> by_level;
    for (uint32_t c = 0; c < n; ++c) {
        if (reached[c]) by_level.push_back(c);
    }
    std::stable_sort(by_level.begin(), by_level.end(),
                     [&level](uint32_t a, uint32_t b) { return level[a] < level[b]; });
    const auto rows_of = [&tree](uint32_t c) {
        return std::pair<const uint32_t*, const uint32_t*>(tree.outgoing_begin(c),
                                                           tree.outgoing_end(c));
    };

    // ---- the chip box: every layer's own boxes composed up to the top ----
    {
        std::vector<ProfileBox> all(n);
        for (uint32_t c = 0; c < n; ++c) {
            for (const io::LayerTally& t : cells[c].local_layer_tallies) {
                unite(all[c], ProfileBox {t.x0, t.y0, t.x1, t.y1});
            }
        }
        for (auto it = by_level.rbegin(); it != by_level.rend(); ++it) {
            const auto [b, e] = rows_of(*it);
            for (const uint32_t* r = b; r != e; ++r) {
                const ProfileBox& child = all[tree.child_cell(*r)];
                if (!child.empty()) {
                    unite(all[*it], from_coord(tree.box_through_placement(*r, to_coord(child))));
                }
            }
        }
        const ProfileBox chip = all[top];
        out.chip_box[0] = chip.x0; out.chip_box[1] = chip.y0;
        out.chip_box[2] = chip.x1; out.chip_box[3] = chip.y1;
        if (!neighbours) {
            out.cell_box.reserve(4 * n);
            for (uint32_t c = 0; c < n; ++c) {
                out.cell_box.insert(out.cell_box.end(),
                                    {all[c].x0, all[c].y0, all[c].x1, all[c].y1});
            }
        }
    }
    ProfileBox chip {out.chip_box[0], out.chip_box[1], out.chip_box[2], out.chip_box[3]};
    if (!std::isfinite(options.large_share) || options.large_share < 0) {
        throw std::invalid_argument("profile: large_share must be finite and nonnegative");
    }
    const long double large_threshold = options.large_share * static_cast<long double>(chip.extent());
    const int64_t large_from = options.sprawl_extent > 0
        ? options.sprawl_extent
        : large_threshold >= static_cast<long double>(INT64_MAX)
            ? INT64_MAX : static_cast<int64_t>(large_threshold);
    const auto is_large = [large_from](const ProfileBox& b) {
        return !b.empty() && b.extent() >= large_from && large_from > 0;
    };

    // ---- array placements: lattices and pseudo-arrays ---------------------
    // m_lat: flat occurrences reached through an array placement. A row is an
    // array row when it is a lattice of more than one site, or one of a
    // pseudo-array group.
    std::vector<uint8_t> array_row(tree.single_row_count() + tree.lattice_row_count(), 0);
    for (const uint32_t p : by_level) {
        const auto [b, e] = rows_of(p);
        std::unordered_map<uint32_t, std::vector<uint32_t>> singles_of_child;
        for (const uint32_t* r = b; r != e; ++r) {
            if (tree.is_lattice(*r)) {
                if (tree.site_count(*r) > 1) array_row[*r] = 1;
            } else {
                singles_of_child[tree.child_cell(*r)].push_back(*r);
            }
        }
        for (auto& [child, refs] : singles_of_child) {
            if (refs.size() < options.pseudo_array_min) continue;
            std::vector<int64_t> xs, ys;
            std::vector<std::pair<int64_t, int64_t>> origins;
            uint64_t key_linear = UINT64_MAX;
            bool one_orientation = true;
            for (const uint32_t r : refs) {
                const OrthoPlacement t = site_transform(tree, r, 0);
                const uint64_t lin = (static_cast<uint64_t>(t.m00 + 1) << 6) |
                                     (static_cast<uint64_t>(t.m01 + 1) << 4) |
                                     (static_cast<uint64_t>(t.m10 + 1) << 2) |
                                     static_cast<uint64_t>(t.m11 + 1);
                if (!t.orthogonal || (key_linear != UINT64_MAX && lin != key_linear)) {
                    one_orientation = false;
                    break;
                }
                key_linear = lin;
                xs.push_back(t.dx); ys.push_back(t.dy);
                origins.emplace_back(t.dx, t.dy);
            }
            if (!one_orientation || refs.empty()) continue;
            std::sort(xs.begin(), xs.end()); xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
            std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
            std::sort(origins.begin(), origins.end());
            origins.erase(std::unique(origins.begin(), origins.end()), origins.end());
            int64_t px = 0, py = 0;
            // A FULL grid: every (x, y) of the two progressions occupied once.
            if (origins.size() != refs.size() ||
                static_cast<uint64_t>(xs.size()) * ys.size() != origins.size() ||
                !arithmetic(xs, px) || !arithmetic(ys, py)) {
                continue;
            }
            if (!neighbours) {
                out.pseudo_parent.push_back(p);
                out.pseudo_child.push_back(child);
                out.pseudo_nx.push_back(static_cast<uint32_t>(xs.size()));
                out.pseudo_ny.push_back(static_cast<uint32_t>(ys.size()));
                out.pseudo_pitch_x.push_back(px);
                out.pseudo_pitch_y.push_back(py);
            }
            for (const uint32_t r : refs) array_row[r] = 1;
        }
    }
    std::vector<uint64_t> m_lat(n, 0);
    // The most copies a cell has in one parent, and whether every placement
    // of it is an array row: the classes a non-isolated unit can have.
    std::vector<uint64_t> most_in_one_parent(n, 0);
    std::vector<uint8_t> only_arrays(n, 1);
    for (const uint32_t p : by_level) {
        const auto [b, e] = rows_of(p);
        std::unordered_map<uint32_t, uint64_t> sites_in_p;
        for (const uint32_t* r = b; r != e; ++r) {
            const uint32_t child = tree.child_cell(*r);
            const uint64_t sites = tree.site_count(*r);
            m_lat[child] = sat_add(m_lat[child], sat_mul(sites, array_row[*r] ? mult[p] : m_lat[p]));
            sites_in_p[child] = sat_add(sites_in_p[child], sites);
            if (!array_row[*r]) only_arrays[child] = 0;
        }
        for (const auto& [child, sites] : sites_in_p) {
            most_in_one_parent[child] = std::max(most_in_one_parent[child], sites);
        }
    }

    // ---- per-layer own entries, and the sprawling own (cell, layer) pairs --
    std::vector<uint32_t> keys;
    std::unordered_map<uint32_t, size_t> layer_of_key;
    std::vector<std::vector<std::pair<uint32_t, const io::LayerTally*>>> own_of_layer;
    std::unordered_map<uint64_t, OccupancyGrid> grids;
    std::unordered_set<uint32_t> asked;
    if (neighbours) asked.insert(only_keys->begin(), only_keys->end());
    for (uint32_t c = 0; c < n; ++c) {
        std::unordered_map<uint32_t, OccupancyGrid*> wanted;
        for (const io::LayerTally& t : cells[c].local_layer_tallies) {
            if (t.polygons == 0) continue;
            if (neighbours && asked.count(t.key) == 0) continue;
            const auto found = layer_of_key.emplace(t.key, keys.size());
            if (found.second) {
                keys.push_back(t.key);
                own_of_layer.emplace_back();
            }
            own_of_layer[found.first->second].emplace_back(c, &t);
            const ProfileBox box {t.x0, t.y0, t.x1, t.y1};
            const double fill = box.area() > 0.0 ? t.shape_box_area / box.area() : 1.0;
            if (neighbours && reached[c] && is_large(box) && fill < options.fill_min) {
                OccupancyGrid& grid = grids.emplace(grid_key(c, t.key),
                                                    OccupancyGrid(box, options.grid_tiles))
                                          .first->second;
                wanted.emplace(t.key, &grid);
            }
        }
        if (wanted.empty()) continue;
        if (database.backend() == LayoutDatabase::Backend::Oasis) {
            const auto* index = database.oasis_index();
            if (index != nullptr) {
                fill_oasis_grids(*index, index->cells[database.index_cell_of(c)], wanted,
                                 out.grid_shapes);
            }
        } else {
            fill_gds_grids(database, cells[c], wanted, out.grid_shapes);
        }
    }
    for (const auto& [k, g] : grids) {
        ++out.grids;
        out.grid_bytes += g.bytes();
    }
    // Layers sorted by key, the order of layer_count_totals.
    std::vector<size_t> layer_order(keys.size());
    for (size_t i = 0; i < layer_order.size(); ++i) layer_order[i] = i;
    std::sort(layer_order.begin(), layer_order.end(),
              [&keys](size_t a, size_t b) { return keys[a] < keys[b]; });

    // ---- co-occurrence per cell --------------------------------------------
    if (!neighbours) {
        std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> pairs;
        for (uint32_t c = 0; c < n && out.pairs_complete; ++c) {
            const auto& tallies = cells[c].local_layer_tallies;
            std::vector<uint32_t> active_keys;
            for (const auto& tally : tallies) {
                if (tally.polygons != 0) active_keys.push_back(tally.key);
            }
            for (size_t a = 0; a < active_keys.size() && out.pairs_complete; ++a) {
                for (size_t b = a + 1; b < active_keys.size(); ++b) {
                    const uint64_t pair = (static_cast<uint64_t>(active_keys[a]) << 32) | active_keys[b];
                    if (pairs.size() >= options.max_pairs && pairs.find(pair) == pairs.end()) {
                        out.pairs_complete = false;
                        break;
                    }
                    auto& slot = pairs[pair];
                    slot.first = sat_add(slot.first, 1);
                    slot.second = sat_add(slot.second, mult[c]);
                }
            }
        }
        std::vector<uint64_t> ordered;
        ordered.reserve(pairs.size());
        for (const auto& kv : pairs) ordered.push_back(kv.first);
        std::sort(ordered.begin(), ordered.end());
        for (const uint64_t k : ordered) {
            out.pair_a.push_back(static_cast<uint32_t>(k >> 32));
            out.pair_b.push_back(static_cast<uint32_t>(k & 0xFFFFFFFFu));
            out.pair_cells.push_back(pairs[k].first);
            out.pair_occurrences.push_back(pairs[k].second);
        }
    }

    const size_t L = keys.size();
    const size_t D = out.depth + 1;
    out.keys.resize(L);
    out.mult_profile.assign(L * kMultiplicityBins, 0);
    out.unit_profile.assign(L * kUnitBins, 0);
    out.depth_profile.assign(L * D, 0);
    out.array_flat_polygons.assign(L, 0);
    out.iso_flat_polygons.assign(L * R, 0);
    out.unit_saving.assign(L * R, 0);
    out.lc_offsets.assign(1, 0);

    // Per-layer scratch, reused.
    std::vector<uint64_t> own_polys(n), sub_polys(n), lat_polys(n);
    std::vector<ProfileBox> own_box(n), sub_box(n);
    std::vector<double> own_area(n), foot_area(n);
    std::vector<uint8_t> sprawl_item(n), own_sprawl(n);
    std::vector<int64_t> gap(n);
    std::vector<uint64_t> iso(n * std::max<size_t>(R, 1));
    std::vector<int64_t> row_gap(array_row.size(), kGapBeyondReach);
    // A refined footprint gap alone does not establish box separation.
    std::vector<uint8_t> row_outside(array_row.size(), 1);
    std::vector<ProfileBox> row_box(array_row.size());
    std::vector<uint32_t> stamp;
    std::vector<uint8_t> down_mark(n), up_mark(n);

    for (size_t out_index = 0; out_index < L; ++out_index) {
        const size_t li = layer_order[out_index];
        const uint32_t key = keys[li];
        out.keys[out_index] = key;
        std::fill(own_polys.begin(), own_polys.end(), 0);
        std::fill(sub_polys.begin(), sub_polys.end(), 0);
        std::fill(lat_polys.begin(), lat_polys.end(), 0);
        std::fill(own_box.begin(), own_box.end(), ProfileBox {});
        std::fill(own_area.begin(), own_area.end(), 0.0);
        std::fill(foot_area.begin(), foot_area.end(), 0.0);
        std::fill(own_sprawl.begin(), own_sprawl.end(), 0);
        for (const auto& [c, t] : own_of_layer[li]) {
            own_polys[c] = t->polygons;
            own_box[c] = ProfileBox {t->x0, t->y0, t->x1, t->y1};
            own_area[c] = t->shape_box_area;
            // SPRAWLING: a large box (against the chip's) with a low fill.
            const double area = own_box[c].area();
            const double fill = area > 0.0 ? own_area[c] / area : 1.0;
            own_sprawl[c] = is_large(own_box[c]) && fill < options.fill_min ? 1 : 0;
        }
        // Bottom-up: subtree polygons, boxes, array-delivered polygons and
        // the children's footprint area.
        for (auto it = by_level.rbegin(); it != by_level.rend(); ++it) {
            const uint32_t c = *it;
            sub_polys[c] = own_polys[c];
            sub_box[c] = own_box[c];
            const auto [b, e] = rows_of(c);
            for (const uint32_t* r = b; r != e; ++r) {
                const uint32_t child = tree.child_cell(*r);
                ++out.rows_visited;
                if (sub_polys[child] == 0) continue;
                const uint64_t delivered = sat_mul(tree.site_count(*r), sub_polys[child]);
                sub_polys[c] = sat_add(sub_polys[c], delivered);
                if (array_row[*r]) lat_polys[c] = sat_add(lat_polys[c], delivered);
                const ProfileBox placed =
                    from_coord(tree.box_through_placement(*r, to_coord(sub_box[child])));
                row_box[*r] = placed;
                unite(sub_box[c], placed);
                foot_area[c] += placed.area();
            }
            // A subtree whose content fills its box no better than a
            // sprawling layer is represented one level down, never by its box.
            const double sub_fill = sub_box[c].area() > 0.0
                ? (own_area[c] + foot_area[c]) / sub_box[c].area() : 1.0;
            sprawl_item[c] = own_sprawl[c] ||
                             (is_large(sub_box[c]) && sub_fill < options.fill_min);
        }

        // The gap from a box `q` (parent frame) to a sprawling child placed
        // by `ref`: its own grid or box and its children's boxes, one level
        // down, in the child's frame. A lattice of several sites falls back
        // to its box.
        const auto sprawl_gap = [&](uint32_t ref, const ProfileBox& q) -> int64_t {
            const uint32_t child = tree.child_cell(ref);
            if (tree.site_count(ref) != 1) return box_gap(q, row_box[ref]);
            const OrthoPlacement t = site_transform(tree, ref, 0);
            if (!t.orthogonal) return box_gap(q, row_box[ref]);
            const ProfileBox local = t.unapply(q);
            int64_t best = kGapBeyondReach;
            const auto grid = grids.find(grid_key(child, key));
            if (grid != grids.end()) {
                best = grid->second.gap(local, cap);
            } else if (!own_box[child].empty()) {
                best = std::min(best, box_gap(local, own_box[child]));
            }
            const auto [b, e] = rows_of(child);
            for (const uint32_t* r = b; r != e; ++r) {
                if (sub_polys[tree.child_cell(*r)] == 0) continue;
                ++out.box_pairs_tested;
                best = std::min(best, box_gap(local, row_box[*r]));
            }
            return best;
        };

        // Local gaps, one parent at a time: every placement carrying the
        // layer against its siblings and its parent's own shapes, plus an
        // array's lattice neighbours. Neighbour geometry checks only.
        for (const uint32_t p : (neighbours ? by_level : std::vector<uint32_t> {})) {
            const auto [b, e] = rows_of(p);
            std::vector<uint32_t> items;
            for (const uint32_t* r = b; r != e; ++r) {
                if (sub_polys[tree.child_cell(*r)] > 0) items.push_back(*r);
            }
            if (items.empty()) continue;
            const auto parent_grid = grids.find(grid_key(p, key));
            const auto against_parent = [&](const ProfileBox& q) -> int64_t {
                if (parent_grid != grids.end()) return parent_grid->second.gap(q, cap);
                if (own_box[p].empty()) return kGapBeyondReach;
                return box_gap(q, own_box[p]);
            };
            // Bins over the items' boxes: each item in the bins its box
            // covers (a box over more than 64 bins goes on the scanned list).
            ProfileBox extent;
            for (const uint32_t r : items) unite(extent, row_box[r]);
            const size_t k = items.size();
            const int64_t nb = std::max<int64_t>(
                1, std::min<int64_t>(512, static_cast<int64_t>(std::ceil(std::sqrt(static_cast<double>(k))))));
            const int64_t bw = std::max<int64_t>(1, clamp_coord((static_cast<__int128>(extent.x1) - extent.x0) / nb + 1));
            const int64_t bh = std::max<int64_t>(1, clamp_coord((static_cast<__int128>(extent.y1) - extent.y0) / nb + 1));
            std::vector<std::vector<uint32_t>> bins(static_cast<size_t>(nb * nb));
            std::vector<uint32_t> wide;
            // Clamp wide coordinate differences to the finite bin domain.
            const auto bin_range = [&](const ProfileBox& q, int64_t& i0, int64_t& i1,
                                       int64_t& j0, int64_t& j1) {
                i0 = std::clamp<__int128>((static_cast<__int128>(q.x0) - extent.x0) / bw, 0, nb - 1);
                i1 = std::clamp<__int128>((static_cast<__int128>(q.x1) - extent.x0) / bw, 0, nb - 1);
                j0 = std::clamp<__int128>((static_cast<__int128>(q.y0) - extent.y0) / bh, 0, nb - 1);
                j1 = std::clamp<__int128>((static_cast<__int128>(q.y1) - extent.y0) / bh, 0, nb - 1);
            };
            for (uint32_t i = 0; i < k; ++i) {
                int64_t i0, i1, j0, j1;
                bin_range(row_box[items[i]], i0, i1, j0, j1);
                if ((i1 - i0 + 1) * (j1 - j0 + 1) > 64) {
                    wide.push_back(i);
                    continue;
                }
                for (int64_t j = j0; j <= j1; ++j) {
                    for (int64_t ii = i0; ii <= i1; ++ii) bins[static_cast<size_t>(j * nb + ii)].push_back(i);
                }
            }
            stamp.assign(k, UINT32_MAX);
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t r = items[i];
                const ProfileBox& bi = row_box[r];
                int64_t g = against_parent(bi);
                bool outside = own_box[p].empty() || box_gap(bi, own_box[p]) > 0;
                // Refine a candidate gap while retaining raw box-overlap evidence.
                const auto consider = [&](uint32_t j) {
                    if (j == i || stamp[j] == i) return;
                    stamp[j] = i;
                    ++out.box_pairs_tested;
                    const uint32_t rj = items[j];
                    int64_t d = box_gap(bi, row_box[rj]);
                    if (d <= 0) outside = false;
                    if (d > cap || d >= g) return;
                    if (sprawl_item[tree.child_cell(rj)]) {
                        d = sprawl_gap(rj, bi);
                    } else if (sprawl_item[tree.child_cell(r)]) {
                        d = sprawl_gap(r, row_box[rj]);
                    }
                    g = std::min(g, d);
                };
                int64_t i0, i1, j0, j1;
                bin_range(grown(bi, cap), i0, i1, j0, j1);
                for (int64_t j = j0; j <= j1; ++j) {
                    for (int64_t ii = i0; ii <= i1; ++ii) {
                        for (const uint32_t other : bins[static_cast<size_t>(j * nb + ii)]) consider(other);
                    }
                }
                for (const uint32_t other : wide) consider(other);
                // Immediate steps suffice for one-dimensional or axis-aligned
                // rectangular lattices; other bases conservatively fail isolation.
                if (tree.is_lattice(r) && tree.site_count(r) > 1) {
                    const OrthoPlacement t0 = site_transform(tree, r, 0);
                    if (!t0.orthogonal) {
                        g = std::min<int64_t>(g, 0);
                    } else {
                        const uint64_t columns = tree.lattice_columns(r);
                        const uint64_t lines = tree.lattice_rows(r);
                        const ProfileBox site0 = t0.apply(sub_box[tree.child_cell(r)]);
                        std::vector<std::pair<__int128, __int128>> steps;
                        __int128 cx = 0, cy = 0, rx = 0, ry = 0;
                        if (columns > 1) {
                            const OrthoPlacement t1 = site_transform(tree, r, 1);
                            cx = static_cast<__int128>(t1.dx) - t0.dx; cy = static_cast<__int128>(t1.dy) - t0.dy;
                            steps.emplace_back(cx, cy);
                        }
                        if (lines > 1) {
                            const OrthoPlacement tr = site_transform(tree, r, columns);
                            rx = static_cast<__int128>(tr.dx) - t0.dx; ry = static_cast<__int128>(tr.dy) - t0.dy;
                            steps.emplace_back(rx, ry);
                        }
                        if (columns > 1 && lines > 1 &&
                            !((cy == 0 && rx == 0 && cx != 0 && ry != 0) ||
                              (cx == 0 && ry == 0 && cy != 0 && rx != 0))) {
                            // General skew bases can have close sites at distant
                            // indices. Without a lattice search, refuse the proof.
                            g = std::min<int64_t>(g, 0);
                            steps.clear();
                        } else if (columns > 1 && lines > 1) {
                            steps.emplace_back(cx + rx, cy + ry);
                            steps.emplace_back(cx - rx, cy - ry);
                        }
                        for (const auto& [sx, sy] : steps) {
                            g = std::min(g, box_gap(site0, shifted(site0, sx, sy)));
                        }
                    }
                }
                row_gap[r] = g > cap ? kGapBeyondReach : g;
                row_outside[r] = outside && g > 0;
            }
        }

        // Top-down: an inset improves an external gap only when that gap
        // proves foreign geometry is outside the ancestor box. Distances
        // stay comparable only along paths consisting entirely of isometries.
        std::fill(gap.begin(), gap.end(), kGapBeyondReach);
        std::fill(iso.begin(), iso.end(), 0);
        for (size_t kk = 0; kk < R; ++kk) iso[static_cast<size_t>(top) * R + kk] = 1;
        std::vector<uint8_t> seen(n, 0), external_outside(n, 1);
        seen[top] = 1;
        std::vector<uint8_t> isometric(n, 1);
        for (const uint32_t p : by_level) {
            const auto [b, e] = rows_of(p);
            for (const uint32_t* r = b; r != e; ++r) {
                if (!isometric[p] || !site_transform(tree, *r, 0).orthogonal) {
                    isometric[tree.child_cell(*r)] = 0;
                }
            }
        }
        for (const uint32_t p : by_level) {
            if (!neighbours) break;
            const auto [b, e] = rows_of(p);
            const ProfileBox& s = sub_box[p];
            for (const uint32_t* r = b; r != e; ++r) {
                const uint32_t child = tree.child_cell(*r);
                if (sub_polys[child] == 0) continue;
                const ProfileBox& bx = row_box[*r];
                const int64_t inset = std::max<int64_t>(
                    0, clamp_coord(std::min({static_cast<__int128>(bx.x0) - s.x0, static_cast<__int128>(s.x1) - bx.x1, static_cast<__int128>(bx.y0) - s.y0, static_cast<__int128>(s.y1) - bx.y1})));
                const int64_t local = row_gap[*r];
                const int64_t through = p == top ? kGapBeyondReach
                    : external_outside[p] && gap[p] > 0 ? gap_add(inset, gap[p]) : gap[p];
                const int64_t effective = isometric[child]
                    ? std::min(local, through) : std::min<int64_t>(0, std::min(local, through));
                gap[child] = seen[child] ? std::min(gap[child], effective) : effective;
                seen[child] = 1;
                external_outside[child] &= isometric[child] && external_outside[p] && row_outside[*r];
                const uint64_t sites = tree.site_count(*r);
                for (size_t kk = 0; kk < R; ++kk) {
                    if (!isometric[child] || local <= reaches[kk]) continue;
                    const uint64_t occurrences = (p == top ||
                        (external_outside[p] && gap[p] > 0 && through > reaches[kk]))
                        ? mult[p] : iso[static_cast<size_t>(p) * R + kk];
                    iso[static_cast<size_t>(child) * R + kk] = sat_add(iso[static_cast<size_t>(child) * R + kk], sat_mul(sites, occurrences));
                }
            }
        }

        // Per-layer aggregates.
        for (const uint32_t c : by_level) {
            const uint64_t own = own_polys[c];
            if (own == 0) continue;
            const uint64_t flat = sat_mul(own, mult[c]);
            const uint64_t m = mult[c];
            const size_t mb = m < 2 ? 0 : m < 10 ? 1 : m < 100 ? 2 : m < 1000 ? 3 : m < 10000 ? 4 : 5;
            const size_t ub = own < 2 ? 0 : own < 10 ? 1 : own < 100 ? 2 : 3;
            out.mult_profile[out_index * kMultiplicityBins + mb] = sat_add(out.mult_profile[out_index * kMultiplicityBins + mb], flat);
            out.unit_profile[out_index * kUnitBins + ub] = sat_add(out.unit_profile[out_index * kUnitBins + ub], flat);
            out.depth_profile[out_index * D + std::min<size_t>(level[c], D - 1)] = sat_add(out.depth_profile[out_index * D + std::min<size_t>(level[c], D - 1)], flat);
            out.array_flat_polygons[out_index] = sat_add(out.array_flat_polygons[out_index], sat_mul(own, m_lat[c]));
            if (c == top || !neighbours) continue;
            for (size_t kk = 0; kk < R; ++kk) {
                out.iso_flat_polygons[out_index * R + kk] = sat_add(out.iso_flat_polygons[out_index * R + kk], sat_mul(own, iso[static_cast<size_t>(c) * R + kk]));
            }
        }

        // Unit saving per reach: the greedy non-nested pick. Sorting is
        // O(cells log cells). Each cell's adjacency expands once per direction;
        // shared children may still be pushed and popped per incoming row.
        // Both graph walks together cost O(cells + rows), not two stack visits
        // per cell.
        for (size_t kk = 0; neighbours && kk < R; ++kk) {
            std::vector<std::pair<uint64_t, uint32_t>> candidates;
            for (const uint32_t c : by_level) {
                if (c == top || sub_polys[c] == 0 || mult[c] < 2) continue;
                uint64_t classes = 0;
                if (gap[c] > reaches[kk]) {
                    classes = 1;
                } else if (only_arrays[c]) {
                    classes = std::min<uint64_t>(mult[c], 9);
                } else {
                    classes = std::min<uint64_t>(mult[c], std::max<uint64_t>(9, most_in_one_parent[c]));
                }
                if (classes >= mult[c]) continue;
                candidates.emplace_back(sat_mul(mult[c] - classes, sub_polys[c]), c);
            }
            std::sort(candidates.begin(), candidates.end(), std::greater<>());
            std::fill(down_mark.begin(), down_mark.end(), 0);
            std::fill(up_mark.begin(), up_mark.end(), 0);
            uint64_t saving = 0;
            std::vector<uint32_t> stack;
            for (const auto& [save, c] : candidates) {
                if (down_mark[c] || up_mark[c]) continue;
                saving = sat_add(saving, save);
                stack.assign(1, c);
                while (!stack.empty()) {               // descendants
                    const uint32_t v = stack.back();
                    stack.pop_back();
                    if (down_mark[v]) continue;
                    down_mark[v] = 1;
                    const auto [b, e] = rows_of(v);
                    for (const uint32_t* r = b; r != e; ++r) stack.push_back(tree.child_cell(*r));
                }
                stack.assign(1, c);
                while (!stack.empty()) {               // ancestors
                    const uint32_t v = stack.back();
                    stack.pop_back();
                    if (up_mark[v]) continue;
                    up_mark[v] = 1;
                    for (const uint32_t* r = tree.incoming_begin(v); r != tree.incoming_end(v); ++r) {
                        stack.push_back(tree.parent_cell(*r));
                    }
                }
            }
            out.unit_saving[out_index * R + kk] = saving;
        }

        // The (layer, cell) entries.
        for (const uint32_t c : by_level) {
            if (sub_polys[c] == 0) continue;
            out.lc_cell.push_back(c);
            out.lc_sub_polygons.push_back(sub_polys[c]);
            out.lc_sub_box.insert(out.lc_sub_box.end(),
                                  {sub_box[c].x0, sub_box[c].y0, sub_box[c].x1, sub_box[c].y1});
            if (neighbours) out.lc_gap.push_back(c == top ? kGapBeyondReach : gap[c]);
            const double fill = own_box[c].area() > 0.0 ? own_area[c] / own_box[c].area()
                                                        : (own_polys[c] > 0 ? 1.0 : 0.0);
            out.lc_chip_share.push_back(chip.extent() > 0
                ? static_cast<float>(static_cast<double>(own_box[c].extent()) /
                                     static_cast<double>(chip.extent()))
                : 0.0f);
            CellLayerClass cls = CellLayerClass::Compact;
            if (own_polys[c] == 0) {
                cls = lat_polys[c] >= sub_polys[c] / 2 + sub_polys[c] % 2 ? CellLayerClass::Array
                                                       : CellLayerClass::ChildrenOnly;
            } else if (own_sprawl[c]) {
                cls = CellLayerClass::Sprawling;
            } else if (lat_polys[c] >= sub_polys[c] / 2 + sub_polys[c] % 2) {
                cls = CellLayerClass::Array;
            }
            out.lc_class.push_back(static_cast<uint8_t>(cls));
            out.lc_fill.push_back(static_cast<float>(fill));
        }
        out.lc_offsets.push_back(out.lc_cell.size());
    }
    if (!neighbours) {
        out.iso_flat_polygons.clear();
        out.unit_saving.clear();
    }
    return out;
}

// Produce the bounded probe-only profile described by HierProfileOptions.
HierProfile hierarchy_profile(const LayoutDatabase& database, const ProfileTreeView& tree,
                              HierProfileOptions options) {
    return profile_pass(database, tree, std::move(options), nullptr);
}

// Compute conservative gaps and isolation for the requested layer keys.
HierProfile neighbour_checks(const LayoutDatabase& database, const ProfileTreeView& tree,
                             const std::vector<uint32_t>& layer_keys,
                             HierProfileOptions options) {
    return profile_pass(database, tree, std::move(options), &layer_keys);
}

namespace {
template<class T>
void append_profile_slice(std::vector<T>& dest, const std::vector<T>& source, size_t lo, size_t hi) {
    dest.insert(dest.end(), source.begin()+lo, source.begin()+hi);
}
}

HierProfile NeighbourProfileCache::get(const LayoutDatabase& database, const ProfileTreeView& tree,
                                      std::vector<uint32_t> keys, HierProfileOptions options,
                                      double& seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::sort(keys.begin(),keys.end());
    keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    std::sort(options.reaches.begin(),options.reaches.end());
    options.reaches.erase(std::unique(options.reaches.begin(),options.reaches.end()),options.reaches.end());
    // A freshly boxed NaN was never equal to an earlier Python cache key.
    // Keep those calls uncached; NaNs also cannot order a std::map key.
    std::map<uint32_t,std::shared_ptr<const HierProfile>> uncached;
    auto& cache=(std::isnan(options.fill_min) || std::isnan(options.large_share))
        ?uncached:cached_[Settings{options.reaches,options.fill_min,options.large_share,
                                  options.sprawl_extent,options.grid_tiles}];
    std::vector<uint32_t> missing;
    for (auto key:keys) if (!cache.count(key)) missing.push_back(key);
    HierProfile out;
    out.reaches=options.reaches;
    out.reach_count=out.reaches.size();
    out.lc_offsets.push_back(0);
    seconds=0;
    if (!missing.empty()) {
        auto start=std::chrono::steady_clock::now();
        auto got=std::make_shared<HierProfile>(neighbour_checks(database,tree,missing,options));
        seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        out.rows_visited=got->rows_visited;out.box_pairs_tested=got->box_pairs_tested;
        out.grids=got->grids;out.grid_bytes=got->grid_bytes;out.grid_shapes=got->grid_shapes;
        for (auto key:missing) cache.emplace(key,std::binary_search(got->keys.begin(),got->keys.end(),key)?got:nullptr);
    }
    for (auto key:keys) {
        auto held=cache.at(key);
        if (!held) continue;
        const auto& p=*held;
        auto row=std::lower_bound(p.keys.begin(),p.keys.end(),key)-p.keys.begin();
        size_t lo=p.lc_offsets[row],hi=p.lc_offsets[row+1],R=out.reach_count;
        out.keys.push_back(key);
        append_profile_slice(out.iso_flat_polygons,p.iso_flat_polygons,row*R,(row+1)*R);
        append_profile_slice(out.unit_saving,p.unit_saving,row*R,(row+1)*R);
        append_profile_slice(out.lc_cell,p.lc_cell,lo,hi);
        append_profile_slice(out.lc_gap,p.lc_gap,lo,hi);
        append_profile_slice(out.lc_class,p.lc_class,lo,hi);
        append_profile_slice(out.lc_sub_polygons,p.lc_sub_polygons,lo,hi);
        out.lc_offsets.push_back(out.lc_cell.size());
    }
    return out;
}

} // namespace davinci::hierarchy
