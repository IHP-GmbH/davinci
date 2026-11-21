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
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "common/coord_width.hpp"
#include "common/types.hpp"
#include "hierarchy/hierarchy_ids.hpp"

namespace davinci::hierarchy {

// The arrays a read fills. All struct-of-arrays, so every column is a
// contiguous buffer a numpy array wraps without a copy.
//
// GEOMETRY IS HELD PER LAYER (LayerTables, at the bottom of this file). One
// edge table and one polygon table PER LAYER, not one for the design: reading
// layer 34 fills layer 34's tables and touches no other layer's. Placements
// are the exception and stay design-wide, because a placement carries a cell
// and no layer at all.
//
// THE COORDINATE WIDTH IS ONE DECISION FOR THE WHOLE RUN. It is made once at
// load (LayoutDatabase::coord_width) and every coordinate column of every
// layer uses it -- edges, instances and texts alike. That is why each array
// must be CONSTRUCTED from a width and has no setter: there is no way to
// build one whose columns disagree with the run, or with each other. Per-layer
// tables do not weaken this; they only mean a promotion walks every layer
// rather than one table, and that a table created after a promotion is created
// wide. See GeometryStore::promote.

// One row per EDGE OF A POLYGON -- the backing store of a polygon layer.
//
// NOT the array of an `edge` layer. That is EdgeArray below, and the two are
// separate types on purpose: this one is reached THROUGH a polygon and so
// needs no cell of its own, while an edge layer's rows are addressed
// directly and must carry one. Keeping them apart means neither struct has a
// column it never uses, and neither role can be mistaken for the other.
struct RingVertexArray {
    RingVertexArray() = delete;
    explicit RingVertexArray(common::CoordWidth width) {
        x.width = y.width = width;
    }

    // ONE ROW PER VERTEX, in ring order, first point NOT repeated. The
    // ring closes implicitly, so a ring of N vertices is N rows and N
    // edges.
    //
    // NO poly_id and NO cell. The owning polygon is found the other way
    // round -- PolygonArray carries vertex_start/vertex_count -- which
    // is what lets this table drop a uint64 per row on the largest
    // table in the design.
    //
    // THE EDGES ARE NOT STORED. Storing (x1,y1,x2,y2) per edge writes
    // every interior vertex TWICE and adds the owner column: 24 bytes
    // per edge at int32 against 8 bytes per vertex here, a 3x table.
    // An edge is vertex i to vertex i+1 of the same ring, and building
    // that when it is wanted is a shift, not a table.
    common::CoordColumn x, y;

    [[nodiscard]] size_t size() const noexcept { return x.size(); }

    void promote() { x.promote(); y.promote(); }

    void truncate(size_t n) { x.truncate(n); y.truncate(n); }

    void reserve(size_t vertices) { x.reserve(vertices); y.reserve(vertices); }

    // Every vertex of one closed ring. Degenerate rings are dropped, as
    // before -- a ring of fewer than three points bounds no area.
    void append_ring(const common::Ring& ring) {
        const size_t count = ring.size();
        if (count < 3u) return;
        for (size_t i = 0; i < count; ++i) {
            x.push(ring[i].x);
            y.push(ring[i].y);
        }
    }
};

// One row per EDGE of an `edge` layer -- the primary array of a layer whose
// content IS edges, produced by an operation rather than read from a file.
//
// It carries its own cell_trans_id, unlike RingVertexArray. Its rows are
// addressed directly as (layer_id, cell_trans_id, array_index) with nothing
// to look through: there are no polygons behind a derived edge layer, so
// there is no cell to borrow. Without this column the report writer would
// have to attribute every edge to the top cell, which is a flat report by
// construction -- the previous engine did exactly that.
struct EdgeArray {
    EdgeArray() = delete;
    explicit EdgeArray(common::CoordWidth width) {
        x1.width = y1.width = x2.width = y2.width = width;
    }

    std::vector<uint32_t> cell_trans_id;   // the variant that owns the edge
    common::CoordColumn x1, y1, x2, y2;

    [[nodiscard]] size_t size() const noexcept { return cell_trans_id.size(); }

    void promote() { x1.promote(); y1.promote(); x2.promote(); y2.promote(); }

    void truncate(size_t n) {
        cell_trans_id.resize(n);
        x1.truncate(n); y1.truncate(n); x2.truncate(n); y2.truncate(n);
    }

    void reserve(size_t edges) {
        cell_trans_id.reserve(edges);
        x1.reserve(edges); y1.reserve(edges);
        x2.reserve(edges); y2.reserve(edges);
    }

    // Direction is meaningful and preserved: an edge reversed is a different
    // edge for any check that cares which side its material is on.
    void append(uint32_t variant, const common::Point& start,
                const common::Point& end) {
        cell_trans_id.push_back(variant);
        x1.push(start.x); y1.push(start.y);
        x2.push(end.x);   y2.push(end.y);
    }
};

// One row per placement.
struct InstanceArray {
    InstanceArray() = delete;
    explicit InstanceArray(common::CoordWidth width) {
        x.width = y.width = width;
    }

    std::vector<uint64_t> instance_id;
    std::vector<uint32_t> ref_cell_trans_id;     // the variant being placed
    std::vector<uint32_t> parent_cell_trans_id;  // the variant it sits in
    // hier_depth LEFT C++ (user directive 2026-08-20): depth is not
    // evaluated at read; a consumer that needs levels derives them from the
    // tables (the python walk already computes its own).
    // THE TRANSLATION LIVES HERE, on the instance -- never in the variant.
    // That is what keeps a cell placed a million times at a million offsets
    // to ONE variant.
    common::CoordColumn x, y;

    [[nodiscard]] size_t size() const noexcept { return instance_id.size(); }

    void promote() { x.promote(); y.promote(); }

    void reserve(size_t n) {
        instance_id.reserve(n);
        ref_cell_trans_id.reserve(n);
        parent_cell_trans_id.reserve(n);
    }

    void truncate(size_t n) {
        instance_id.resize(n);
        ref_cell_trans_id.resize(n);
        parent_cell_trans_id.resize(n);
        x.truncate(n); y.truncate(n);
    }

    void append(uint64_t id, uint32_t ref_variant, uint32_t parent_variant,
                const common::Point& origin) {
        instance_id.push_back(id);
        ref_cell_trans_id.push_back(ref_variant);
        parent_cell_trans_id.push_back(parent_variant);
        x.push(origin.x);
        y.push(origin.y);
    }
};

// One row per POLYGON of ONE layer. This is what the writer indexes by: a
// polygon's edges are contiguous in EdgeArray (they are appended ring by
// ring), so a polygon is a start offset and a count. That turns "emit polygon
// N" into random access, which is what lets the report be written in parallel
// over ranges of the polygon array.
//
// NEITHER A poly_id NOR A lay_id COLUMN. The table belongs to one layer, so a
// lay_id would repeat a single value on every row; and a polygon's id IS its
// row index, because a row is appended exactly when a ring produced edges --
// so a poly_id column would store i at position i. Together they are 12 bytes
// per polygon that say nothing the caller does not already have.
struct PolygonArray {
    std::vector<uint32_t> cell_trans_id;  // the variant that owns the geometry
    std::vector<uint64_t> vertex_start;   // index into this layer's vertices
    std::vector<uint32_t> vertex_count;   // vertices in this ring == its edges

    [[nodiscard]] size_t size() const noexcept { return vertex_start.size(); }

    void truncate(size_t n) {
        cell_trans_id.resize(n);
        vertex_start.resize(n);
        vertex_count.resize(n);
    }

    void reserve(size_t polygons) {
        cell_trans_id.reserve(polygons);
        vertex_start.reserve(polygons);
        vertex_count.reserve(polygons);
    }

    void append(uint32_t variant, uint64_t start,
                uint32_t count) {
        cell_trans_id.push_back(variant);
        vertex_start.push_back(start);
        vertex_count.push_back(count);
    }
};

// One row per EDGE PAIR. A width or space violation is TWO edges -- not a
// polygon, and not a single edge -- so it needs a table of its own.
//
// STRUCT OF ARRAYS, and at the RUN'S WIDTH. The previous engine held this as
// an array of 8 hard int32 fields per record (api::EdgePairRecord). Both
// halves of that are wrong here: a record-per-row cannot be handed to a
// tensor kernel as columns, and a hard int32 contradicts the run-wide width
// that every other coordinate in the design follows. These are CoordColumns,
// so a promotion widens them with everything else and a pair can hold any
// coordinate a polygon can.
//
// THE CELL IS CARRIED. An edge pair is a derived result: the edges it names
// may come from different polygons, and it can outlive both. Unlike EdgeArray
// -- which finds its cell through poly_id -- there is nothing to look through,
// so the owning variant is stored per row. Without it every pair would have
// to be attributed to the top cell, which is what the old writer did, and
// that is a flat report by construction.
struct EdgePairArray {
    EdgePairArray() = delete;
    explicit EdgePairArray(common::CoordWidth width) {
        ax1.width = ay1.width = ax2.width = ay2.width = width;
        bx1.width = by1.width = bx2.width = by2.width = width;
    }

    std::vector<uint32_t> cell_trans_id;   // the variant that owns the pair
    common::CoordColumn ax1, ay1, ax2, ay2;   // the first edge
    common::CoordColumn bx1, by1, bx2, by2;   // the second edge

    [[nodiscard]] size_t size() const noexcept { return cell_trans_id.size(); }

    void promote() {
        ax1.promote(); ay1.promote(); ax2.promote(); ay2.promote();
        bx1.promote(); by1.promote(); bx2.promote(); by2.promote();
    }

    void truncate(size_t n) {
        cell_trans_id.resize(n);
        ax1.truncate(n); ay1.truncate(n); ax2.truncate(n); ay2.truncate(n);
        bx1.truncate(n); by1.truncate(n); bx2.truncate(n); by2.truncate(n);
    }

    void reserve(size_t pairs) {
        cell_trans_id.reserve(pairs);
        ax1.reserve(pairs); ay1.reserve(pairs);
        ax2.reserve(pairs); ay2.reserve(pairs);
        bx1.reserve(pairs); by1.reserve(pairs);
        bx2.reserve(pairs); by2.reserve(pairs);
    }

    // Both edges of one pair. Order is meaningful for a directional check and
    // is preserved exactly as given -- an "a" that became a "b" would flip
    // which side of a rule the violation was reported against.
    void append(uint32_t variant,
                const common::Point& a_start, const common::Point& a_end,
                const common::Point& b_start, const common::Point& b_end) {
        cell_trans_id.push_back(variant);
        ax1.push(a_start.x); ay1.push(a_start.y);
        ax2.push(a_end.x);   ay2.push(a_end.y);
        bx1.push(b_start.x); by1.push(b_start.y);
        bx2.push(b_end.x);   by2.push(b_end.y);
    }
};

// One row per AREF -- an ARRAY of placements kept as the lattice it is,
// rather than expanded.
//
// An AREF of 200x200 is 40,000 placements but ONE record. Expanding it into
// InstanceArray would cost 40,000 rows to say what four integers already say,
// and would throw away the fact that they are a regular array -- which is
// exactly the structure a hierarchical engine wants to exploit. The step
// vectors are coordinate deltas, so they carry the run-wide width like every
// other coordinate.
struct ArrayInstanceArray {
    ArrayInstanceArray() = delete;
    explicit ArrayInstanceArray(common::CoordWidth width) {
        x.width = y.width = width;
        col_step_x.width = col_step_y.width = width;
        row_step_x.width = row_step_y.width = width;
    }

    std::vector<uint64_t> instance_id;
    std::vector<uint32_t> ref_cell_trans_id;
    std::vector<uint32_t> parent_cell_trans_id;
    std::vector<uint32_t> columns;
    std::vector<uint32_t> rows;
    common::CoordColumn x, y;                    // lattice origin
    common::CoordColumn col_step_x, col_step_y;  // step per column
    common::CoordColumn row_step_x, row_step_y;  // step per row

    [[nodiscard]] size_t size() const noexcept { return instance_id.size(); }

    void promote() {
        x.promote(); y.promote();
        col_step_x.promote(); col_step_y.promote();
        row_step_x.promote(); row_step_y.promote();
    }

    void reserve(size_t n) {
        instance_id.reserve(n);
        ref_cell_trans_id.reserve(n);
        parent_cell_trans_id.reserve(n);
        columns.reserve(n);
        rows.reserve(n);
    }

    void truncate(size_t n) {
        instance_id.resize(n);
        ref_cell_trans_id.resize(n);
        parent_cell_trans_id.resize(n);
        columns.resize(n);
        rows.resize(n);
        x.truncate(n); y.truncate(n);
        col_step_x.truncate(n); col_step_y.truncate(n);
        row_step_x.truncate(n); row_step_y.truncate(n);
    }

    // Total placements this array stands for.
    [[nodiscard]] uint64_t placement_count() const noexcept {
        uint64_t total = 0;
        for (size_t i = 0; i < columns.size(); ++i) {
            total += static_cast<uint64_t>(columns[i]) * rows[i];
        }
        return total;
    }

    void append(uint64_t id, uint32_t ref_variant, uint32_t parent_variant,
                const common::Point& origin,
                uint32_t cols, uint32_t rws,
                const common::Point& col_step,
                const common::Point& row_step) {
        instance_id.push_back(id);
        ref_cell_trans_id.push_back(ref_variant);
        parent_cell_trans_id.push_back(parent_variant);
        columns.push_back(cols);
        rows.push_back(rws);
        x.push(origin.x);          y.push(origin.y);
        col_step_x.push(col_step.x); col_step_y.push(col_step.y);
        row_step_x.push(row_step.x); row_step_y.push(row_step.y);
    }
};

// One row per text label of ONE layer. Same reasoning as PolygonArray: no
// lay_id, because the table is the layer, and no text_id, because it is the
// row index.
struct TextArray {
    TextArray() = delete;
    explicit TextArray(common::CoordWidth width) {
        x.width = y.width = width;
    }

    std::vector<uint32_t> cell_trans_id;
    std::vector<std::string> text;              // the label itself
    common::CoordColumn x, y;

    // NO transform column. There was one, and every row of it was identity,
    // because the label decoder never reads STRANS/MAG/ANGLE/PRESENTATION off
    // a TEXT record -- so the column asserted a placement the reader had not
    // determined. A column that is always the same value is not data; it is a
    // claim. It comes back as SoA columns (magnification, angle,
    // x_reflection) when the decoder actually fills them.
    //
    // Removing it also leaves every table in the engine struct-of-arrays:
    // this was the last array-of-structs column.

    [[nodiscard]] size_t size() const noexcept { return cell_trans_id.size(); }

    void promote() { x.promote(); y.promote(); }

    void truncate(size_t n) {
        cell_trans_id.resize(n);
        text.resize(n);
        x.truncate(n); y.truncate(n);
    }

    void reserve(size_t texts) {
        cell_trans_id.reserve(texts);
        text.reserve(texts);
        x.reserve(texts); y.reserve(texts);
    }

    void append(uint32_t variant, const common::Point& origin,
                std::string body) {
        cell_trans_id.push_back(variant);
        text.push_back(std::move(body));
        x.push(origin.x);
        y.push(origin.y);
    }
};

// ONE LAYER'S TABLES -- the unit the design's geometry is now held in.
//
// WHY PER LAYER RATHER THAN ONE TABLE FOR THE DESIGN. A DRC command operates
// on a layer: it takes one layer's polygons, or two layers' and compares them.
// With design-wide tables every such command starts by finding its rows, and
// the tables only stay usable while each layer happens to occupy one
// contiguous range of them. Per layer, a command is handed exactly the
// buffers it needs -- already contiguous, already the whole tensor -- so
// there is nothing to slice, nothing to filter on lay_id, and no way for one
// layer's rows to be read as another's.
//
// It also makes a layer INDEPENDENT. Rolling a layer back is emptying its own
// tables rather than truncating shared ones to a remembered offset; and a
// layer can be dropped when a command is done with it, which a design-wide
// table cannot do without leaving a hole.
//
// `read` is not `size() > 0`: a layer that is present in the file but carries
// no geometry reads to zero rows, and must not be decoded again on every
// subsequent ask.
// ONE LAYER, ONE TYPE, ONE ARRAY. The tables used to carry polygons AND
// edges AND pairs AND texts, with two read-flags and two counters, because a
// single lay_id had to serve every purpose at once. Now a layer's type is
// part of its identity, so exactly one of these is live and the rest do not
// exist -- which is also what makes forgetting a layer unambiguous.
//
// A polygon layer is the one case with two arrays, and they are not two
// contents: `edges` is where `polygons` keeps its vertices, reached only
// through vertex_start/vertex_count, never handed out on its own.
struct PolygonContent {
    explicit PolygonContent(common::CoordWidth width) : verts(width) {}
    PolygonArray polygons;
    RingVertexArray verts;
};
struct EdgeContent {
    explicit EdgeContent(common::CoordWidth width) : edges(width) {}
    EdgeArray edges;
};
struct EdgePairContent {
    explicit EdgePairContent(common::CoordWidth width) : pairs(width) {}
    EdgePairArray pairs;
};
struct TextContent {
    explicit TextContent(common::CoordWidth width) : texts(width) {}
    TextArray texts;
};

struct LayerTables {
    LayerTables() = delete;
    LayerTables(uint32_t layer_id, LayerType layer_type,
                common::CoordWidth width)
        : lay_id(layer_id), type(layer_type),
          content(make_content(layer_type, width)) {}

    uint32_t lay_id = 0;
    LayerType type = LayerType::Polygon;

    std::variant<PolygonContent, EdgeContent, EdgePairContent, TextContent>
        content;

    bool read = false;
    uint64_t cells_with_content = 0;

    // Typed access. Asking a text layer for its polygons is a mistake in the
    // caller, not a state to handle, so these throw rather than return an
    // empty table that would read as "this layer has nothing".
    [[nodiscard]] PolygonContent& polygon() { return get<PolygonContent>(); }
    [[nodiscard]] const PolygonContent& polygon() const {
        return get<PolygonContent>();
    }
    [[nodiscard]] EdgeContent& edge() { return get<EdgeContent>(); }
    [[nodiscard]] const EdgeContent& edge() const { return get<EdgeContent>(); }
    [[nodiscard]] EdgePairContent& edge_pair() {
        return get<EdgePairContent>();
    }
    [[nodiscard]] const EdgePairContent& edge_pair() const {
        return get<EdgePairContent>();
    }
    [[nodiscard]] TextContent& text() { return get<TextContent>(); }
    [[nodiscard]] const TextContent& text() const { return get<TextContent>(); }

    // How many of whatever this layer holds -- always its own content, never
    // a polygon layer's backing edges.
    [[nodiscard]] size_t size() const noexcept {
        switch (type) {
            case LayerType::Polygon:
                return std::get<PolygonContent>(content).polygons.size();
            case LayerType::Edge:
                return std::get<EdgeContent>(content).edges.size();
            case LayerType::EdgePair:
                return std::get<EdgePairContent>(content).pairs.size();
            case LayerType::Text:
                return std::get<TextContent>(content).texts.size();
        }
        return 0;
    }

    // Widen this layer's coordinate columns. Called for EVERY layer when the
    // run promotes -- one layer widening alone is exactly the state the
    // run-wide width forbids.
    void promote() {
        std::visit([](auto& c) { promote_content(c); }, content);
    }

    // Empty this layer's tables without releasing anything else. The rollback
    // an overflow needs; per layer it is the whole table rather than a
    // truncate to a remembered offset.
    void clear() {
        std::visit([](auto& c) { clear_content(c); }, content);
        read = false;
        cells_with_content = 0;
    }

private:
    template <typename T>
    [[nodiscard]] T& get() {
        T* held = std::get_if<T>(&content);
        if (held == nullptr) {
            throw std::runtime_error(
                std::string("layer ") + std::to_string(lay_id) + " is a " +
                layer_type_name(type) + " layer and holds no such table");
        }
        return *held;
    }
    template <typename T>
    [[nodiscard]] const T& get() const {
        const T* held = std::get_if<T>(&content);
        if (held == nullptr) {
            throw std::runtime_error(
                std::string("layer ") + std::to_string(lay_id) + " is a " +
                layer_type_name(type) + " layer and holds no such table");
        }
        return *held;
    }

    static std::variant<PolygonContent, EdgeContent, EdgePairContent,
                        TextContent>
    make_content(LayerType type, common::CoordWidth width) {
        switch (type) {
            case LayerType::Edge:     return EdgeContent(width);
            case LayerType::EdgePair: return EdgePairContent(width);
            case LayerType::Text:     return TextContent(width);
            case LayerType::Polygon:  break;
        }
        return PolygonContent(width);
    }

    static void promote_content(PolygonContent& c) { c.verts.promote(); }
    static void promote_content(EdgeContent& c) { c.edges.promote(); }
    static void promote_content(EdgePairContent& c) { c.pairs.promote(); }
    static void promote_content(TextContent& c) { c.texts.promote(); }

    static void clear_content(PolygonContent& c) {
        c.polygons.truncate(0);
        c.verts.truncate(0);
    }
    static void clear_content(EdgeContent& c) { c.edges.truncate(0); }
    static void clear_content(EdgePairContent& c) { c.pairs.truncate(0); }
    static void clear_content(TextContent& c) { c.texts.truncate(0); }
};

} // namespace davinci::hierarchy
