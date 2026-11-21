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
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "hierarchy/layout_database.hpp"
#include "hierarchy/layer_reader.hpp"
#include "hierarchy/layout_database.hpp"

namespace davinci::io {

struct LyrdbFormatProbeResult {
    int64_t elapsed_ns = 0;
    uint64_t bytes = 0;
};

// A bounded synthetic polygon stream through the same integer/XML formatter
// used by LyrdbReport.  The Python calibration layer repeats this in balanced
// width order and measures destination durability separately.
[[nodiscard]] LyrdbFormatProbeResult lyrdb_format_probe(int threads,
                                                        size_t items);
[[nodiscard]] int lyrdb_runtime_thread_cap() noexcept;

// The smallest formatting chunk. An output of at most this many items is one
// chunk, formatted by one thread whatever the width -- so a width is only
// worth choosing, and calibrating, for a larger output.
inline constexpr size_t kLyrdbMinChunk = 1024;

// What one output holds. There is ONE entry point for every kind -- the
// caller does not choose a writer, it hands over an output and the writer
// formats whatever that output turned out to be.
//
// This mirrors davinci.layer.Layer.lay_type, which is where the value comes
// from: Python reads it off the Layer and passes it down, so a deck never
// names a kind and never can name the wrong one.
enum class OutputKind : uint8_t {
    Polygon = 0,   // rings. Everything read from a layout is this.
    Edge = 1,      // edges, as a derived layer
    EdgePair = 2,  // edge pairs, as produced by a two-edge check
    // Present so the writer's kinds mirror Layer's four types exactly, and
    // REFUSED when it arrives: the format has no text item. See add_output.
    Text = 3,
};

[[nodiscard]] const char* output_kind_name(OutputKind kind) noexcept;

// VALUES BESIDE THE GEOMETRY -- what a density marker says about its
// window, what an antenna marker measured. An item may carry any number
// of values after its geometry value; KLayout's browser shows them
// stacked under the marker. Flattened into three arrays: `text` holds
// every note's UTF-8 bytes back to back, `note_off` (n_note + 1 entries)
// cuts it into notes, and `item_off` (n_item + 1 entries) says which
// notes are item k's, in item order -- item k owns notes [item_off[k],
// item_off[k + 1]). `kind`, one byte per note, says how a note is
// written: 0 is a TEXT value, escaped and wrapped as `text: '...'` here;
// 1 is a VERBATIM value, the note's bytes between `<value>` and
// `</value>` exactly as given -- the reference's tagged property values,
// `[#ratio] float: 34`, whose text part the python side has already
// escaped. A null `kind` means every note is text, which keeps every
// caller that predates it byte for byte. A default-constructed ItemNotes
// carries nothing, which is what every caller that has no values passes.
struct ItemNotes {
    const char* text = nullptr;
    const uint64_t* note_off = nullptr;
    const uint64_t* item_off = nullptr;
    const uint8_t* kind = nullptr;
    [[nodiscard]] bool any() const noexcept { return item_off != nullptr; }
};

// ONE report for a whole run, built a layer at a time.
//
// This replaces the single-shot writer that produced one file per layer. That
// shape could not express what a run actually is: a report holds a CATEGORY
// per layer, and opening the output with fopen(..., "wb") once per layer left
// only the last layer in the file. Reports were then merged after the fact,
// which is XML surgery on our own output.
//
//     LyrdbReport report(path, title);
//     report.add_output(key_a, db, "layer_8_0", kind);   // serialised NOW
//     db.forget_layer(key_a);                            // released NOW
//     report.add_output(key_b, db, "layer_10_0", kind);
//     db.forget_layer(key_b);
//     report.save(db);                               // header + cells + items
//
// ONE ENTRY POINT FOR EVERY KIND. add_output takes what the output IS, not
// which writer to use, so a caller cannot pick the wrong formatter for the
// thing it is holding. Python passes the kind straight from
// davinci.layer.Layer.lay_type.
//
// EAGER SERIALISATION IS THE POINT. add_output() formats that output's items
// and writes them to a side file immediately, holding nothing but counters
// and the list of cells that contributed. So a caller can forget the layer's
// geometry the moment it has been added, and peak memory is one layer rather
// than the whole stack. Nothing is buffered until save().
//
// save() writes the header, the categories, the <cells> block -- with the
// <references> that make the report HIERARCHICAL -- and then STITCHES the
// items file in verbatim. The cells block cannot be written earlier because
// it is the union of every layer's contributing cells plus the transitive
// closure of their parents, and that is not known until the last layer has
// been added.
//
// Nothing here flattens. The <cells>/<references> blocks carry the design's
// structure, read straight off the open's own tables -- the deduplicated
// variant edge list and the as-is instance/AREF tables; hierarchical=false
// lists the cells and states plainly that it has no placements, rather
// than pretending geometry is all in one cell.
class LyrdbReport {
public:
    // `title` becomes the report's <description>. The items side file is
    // created immediately, under davinci::common::temp_dir().
    LyrdbReport(std::string output_path, std::string title, int threads);
    ~LyrdbReport();

    LyrdbReport(const LyrdbReport&) = delete;
    LyrdbReport& operator=(const LyrdbReport&) = delete;

    // Format one output and write it to the items file now. Returns the
    // number of items written.
    //
    // ONE ENTRY POINT FOR EVERY KIND. `kind` says what the output holds, and
    // the formatter is chosen from it -- polygons become polygon items,
    // edges become edge items, edge pairs become edge-pair items. A caller
    // never picks a writer, so it can never pick the wrong one for the
    // output it is holding.
    //
    // Every kind takes the same fast path: the array is cut into ranges,
    // ranges are formatted in parallel, and written back in index order so
    // the file is identical whatever the thread count.
    //
    // Takes the LAYER KEY -- the packed (layer << 16 | datatype) that
    // read_layer takes -- and looks the tables up itself. It does NOT read:
    // the layer must already have been read and not yet forgotten, and it
    // throws otherwise.
    //
    // That is deliberate, and it is the difference between an error and a
    // silent cost. An earlier version took a LayerRead, which the caller got
    // by calling read_layer -- so adding a layer AFTER forgetting it quietly
    // decoded the whole layer a second time, and the guard could never fire.
    // Writing is writing; if an output is not there, that is a mistake in the
    // caller's order of operations and it should say so.
    // A ROW SELECTION (use_rows=true) writes only `rows` -- strictly
    // ascending indices into this layer's own arrays -- so a COMPUTED
    // selection (with_area and friends) rides the same parallel path as a
    // whole layer. An empty selection declares the category with zero
    // items, so an empty result PRINTS rather than disappearing.
    // `category_description` is the human-readable rule message emitted
    // beside the category name. `notes` are indexed by EMITTED position:
    // item k of the output, whether or not `rows` selected it.
    size_t add_output(uint32_t layer_key,
                      const hierarchy::LayoutDatabase& database,
                      const std::string& category_name,
                      OutputKind kind,
                      const std::string& category_description = std::string(),
                      const uint64_t* rows = nullptr,
                      size_t row_count = 0,
                      bool use_rows = false,
                      const ItemNotes& notes = ItemNotes {});

    // Format polygon items from CALLER ARRAYS -- the command layer's
    // computed geometry (merged rows), which lives outside the layer
    // tables. Rings are ragged: polygon p owns rings
    // [ring_off[p], ring_off[p+1]), ring r owns vertices
    // [vert_off[r], vert_off[r+1]); ring 0 is the hull, the rest are
    // holes ("(hull/hole1/...)", KLayout's own string). `poly_cell`
    // attributes each polygon to a REAL CellId of the database.
    // Coordinates are int32 (wide=false) or int64 (wide=true) at the
    // run width. Same wave-parallel path, same determinism.
    size_t add_output_arrays(const hierarchy::LayoutDatabase& database,
                             const std::string& category_name,
                             const std::string& category_description,
                             const uint32_t* poly_cell,
                             const uint64_t* ring_off,
                             const uint64_t* vert_off,
                             const void* xs, const void* ys,
                             bool wide,
                             size_t n_poly,
                             const ItemNotes& notes = ItemNotes {});

    // Format generated edge items from caller-owned SoA columns. `edge_cell`
    // contains REAL CellIds, one per edge; endpoints retain the run's int32
    // or int64 coordinate width. This is the report route for an owning
    // EdgeArray, whose fresh Python registry id deliberately has no native
    // read-table alias. Records use KLayout's lexical-minimal XML infoset:
    // default Item metadata is omitted, repeated category/cell wrappers are
    // internal XML entities, and coordinates use their shortest exact decimal
    // spelling. Entity expansion leaves category, cell and geometry explicit.
    size_t add_output_edges(const hierarchy::LayoutDatabase& database,
                            const std::string& category_name,
                            const std::string& category_description,
                            const uint32_t* edge_cell,
                            const void* x1, const void* y1,
                            const void* x2, const void* y2,
                            bool wide,
                            size_t n_edge,
                            const ItemNotes& notes = ItemNotes {});

    // Format generated EDGE-PAIR items from caller-owned SoA columns. This is
    // the report route for an owning EdgePairArray, which no layer read
    // produces: a two-edge check computes the pairs in Python and they are
    // not in the layout database's tables at all. `pair_cell` holds REAL
    // CellIds, one per pair; the eight endpoint columns retain the run's
    // int32 or int64 width; `symmetric` is one byte per pair.
    //
    // THE FORMAT IS THE REFERENCE'S, byte for byte. KLayout writes a
    // symmetric pair -- a single-layer check's output, where the two edges
    // are commutable -- as `lesser|greater`, ordering the two edges by
    // (p1, p2) with points ordered (y, x); an asymmetric pair is written
    // `first/second` in the order the check produced it. Matching the
    // separator and the order is what lets a report be compared against
    // the reference's text without a normalising step in between.
    size_t add_output_edge_pairs(const hierarchy::LayoutDatabase& database,
                                 const std::string& category_name,
                                 const std::string& category_description,
                                 const uint32_t* pair_cell,
                                 const void* ax1, const void* ay1,
                                 const void* ax2, const void* ay2,
                                 const void* bx1, const void* by1,
                                 const void* bx2, const void* by2,
                                 const uint8_t* symmetric,
                                 bool wide,
                                 size_t n_pair,
                                 const ItemNotes& notes = ItemNotes {});

    // Write the report and close it. Returns the total item count.
    //
    // The <references> block comes from the database's OWN design tables
    // (the open's deduplicated edge list and as-is placements); pass
    // hierarchical=false only for a report that genuinely has no
    // hierarchy to describe.
    //
    // After save() the report is closed; add_output() then throws rather than
    // appending to a file that already has its closing tag.
    //
    // `top_cell` is the cell the report is ABOUT -- the one the run settled
    // on -- and is written as <top-cell>. Left invalid, the file's first
    // top cell is written, which is the only answer a single-top layout
    // has; on a testbench file with forty tops it named cell 0 whatever
    // the run was about, and KLayout could not place the markers.
    size_t save(const hierarchy::LayoutDatabase& database,
                bool hierarchical = true,
                hierarchy::CellId top_cell = hierarchy::kInvalidCellId);

    [[nodiscard]] size_t item_count() const noexcept { return m_total; }
    [[nodiscard]] size_t layer_count() const noexcept {
        return m_categories.size();
    }
    [[nodiscard]] bool saved() const noexcept { return m_saved; }
    [[nodiscard]] int threads() const noexcept { return m_threads; }
    // The formatter width, set when the report learns it needs one (see
    // kLyrdbMinChunk). Every width writes the same bytes.
    void set_threads(int threads);

private:
    void close_items() noexcept;

    std::string m_path;
    std::string m_title;
    std::string m_items_path;
    std::FILE* m_items = nullptr;

    // One per add_output, in the order the outputs were added: the
    // category NAME and its human-readable DESCRIPTION (rule message).
    std::vector<std::pair<std::string, std::string>> m_categories;

    // Internal XML entity NAME and replacement text. Generated edges repeat
    // the same category/cell wrappers tens of millions of times; declaring
    // each distinct wrapper once preserves the parsed XML while keeping the
    // stored report proportional to geometry rather than metadata.
    std::vector<std::pair<std::string, std::string>> m_entities;

    // Union of every added layer's contributing cells, kept sorted and
    // unique. Sorted by CellId here; save() orders the emitted block
    // topologically and breaks ties by name, so the file does not depend on
    // interning order (R6).
    std::vector<hierarchy::CellId> m_cells;

    size_t m_total = 0;
    int m_threads = 1;
    bool m_saved = false;
};

} // namespace davinci::io
