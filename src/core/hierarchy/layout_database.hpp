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

#include "common/coord_width.hpp"
#include "common/types.hpp"
#include "hierarchy/edge_array.hpp"
#include "hierarchy/hierarchy_ids.hpp"
#include "hierarchy/owner_view.hpp"
#include "hierarchy/read_promotion.hpp"
#include "hierarchy/registries.hpp"
#include "io/layout_probe.hpp"
#include "io/parsers/gds_parser.hpp"
#include "io/stream_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
// malloc_trim: a glibc extension, and the difference between a freed heap and
// a smaller process. See GeometryStore::forget.
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace davinci::io::parsers::oasis {
struct OasisLayoutIndex;
} // namespace davinci::io::parsers::oasis

namespace davinci::hierarchy {

class PlacementTree;

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view value) const noexcept {
        return std::hash<std::string_view> {}(value);
    }
};

// A byte range in the memory-mapped source. This is what makes the read lazy:
// a cell records WHERE its geometry lives, never the geometry itself.
struct RawSpan {
    uint64_t offset = 0;
    uint64_t size = 0;

    [[nodiscard]] bool empty() const noexcept { return size == 0; }
};

enum class InstanceKind : uint8_t {
    Sref,
    Aref,
};

// An AREF lattice. The steps are COORDINATE DELTAS, so they are integers
// (R1) -- both GDS and OASIS store them that way.
struct Repetition {
    uint16_t columns = 1;
    uint16_t rows = 1;
    int64_t column_step_x = 0;
    int64_t column_step_y = 0;
    int64_t row_step_x = 0;
    int64_t row_step_y = 0;
};

// One placement of a child cell. magnification and angle stay floating point
// under R5 (a rotation is an angle, a magnification is a per-placement
// scalar); the ORIGIN is a coordinate and is therefore integer.
struct InstanceRef {
    InstanceKind kind = InstanceKind::Sref;
    CellId child = kInvalidCellId;

    uint16_t strans_flags = 0;
    double magnification = 1.0;
    double angle_degrees = 0.0;

    common::Point origin {0, 0};
    Repetition repetition {};

    // GDS STRANS bit 15 is the mirror-about-x flag.
    [[nodiscard]] bool x_reflection_flag() const noexcept {
        return (strans_flags & 0x8000u) != 0u;
    }
};

struct CellRecord {
    CellId id = kInvalidCellId;
    std::string name;
    // THE CELL RECORD'S OWN REFERENCE NUMBER, for OASIS. Both passes cite it
    // and neither has to resolve anything to know it, which is what makes it
    // a reliable join key when a NAME cannot be resolved on one side.
    uint64_t oasis_reference = 0;
    bool has_oasis_reference = false;
    RawSpan source_span {};
    // Local geometry boxes live in the per-layer tallies below. The source
    // width decision uses the probe's running maximum raw coordinate.
    common::BBox local_label_bbox {};
    common::BBox total_bbox {};
    common::BBox total_label_bbox {};
    std::vector<uint32_t> local_layer_keys;
    std::vector<uint32_t> local_label_keys;
    std::vector<uint32_t> subtree_layer_keys;
    std::vector<uint32_t> subtree_label_keys;
    // The instances vector is GONE (user directive 2026-08-20): records are
    // routed straight from the open's transient forms into the design
    // tables; record-shaped rows come back via reconstruct_cell_instances.
    size_t local_element_count = 0;
    // Counted during the structural scan, which already walks every XY
    // point for the bbox -- so the read log costs one increment per point.
    uint64_t local_vertex_count = 0;
    // THE PROBE'S COUNTS for this cell's own geometry and labels, per key,
    // sorted by key -- what a layer read of the cell will hold, never
    // multiplied by placements (see io::LayerTally). Filled at open by both
    // probes; 104 B per (cell, layer) pair and 48 B per (cell, text layer).
    std::vector<io::LayerTally> local_layer_tallies;
    std::vector<io::LabelTally> local_label_tallies;
    // This cell's placement rows (an AREF or an OASIS lattice is one row) and
    // the child images they place one level down (a row's sites).
    uint64_t placement_rows = 0;
    uint64_t placement_sites = 0;
};

// Per-layer totals over the probe's counts, for one multiplicity per cell
// (how many times each cell appears flat under the chosen top). Exact
// integer sums from the multiplicities -- nothing is expanded. One row per
// polygon layer key the design carries, sorted by key.
//
//   stored_*        sum over cells of the cell's own count (each cell once)
//   flat_*          sum over cells of count x multiplicity
//   cells           cells carrying the key (with any count, even zero)
//   single_flat_polygons  the part of flat_polygons in cells placed once
//                   (multiplicity 1, the top among them): geometry that
//                   repetition does not share
//   estimated_flat_points the part of flat_points that is an estimate
//
// `overflow` includes local saturated counts and sums/products beyond the
// signed size limit. Local overflow saturates at UINT64_MAX; aggregate sums
// may wrap. No count may be used as an allocation size when overflow is set.
struct LayerCountTotals {
    std::vector<uint32_t> keys;
    std::vector<uint64_t> stored_polygons;
    std::vector<uint64_t> stored_points;
    std::vector<uint64_t> flat_polygons;
    std::vector<uint64_t> flat_points;
    std::vector<uint64_t> estimated_flat_points;
    std::vector<uint64_t> single_flat_polygons;
    std::vector<uint64_t> cells;
    bool overflow = false;
};

// One requested read layer's scalar counts; columns remain inside the database.
struct ReadLayerTotals {
    uint64_t stored_polygons = 0, stored_points = 0;
    uint64_t flat_polygons = 0, flat_points = 0;
};

// Work and table payload for one polygon read, from the probe's tallies.
// Counts describe local geometry once per cell, never placed copies.
struct LayerReadCost {
    uint64_t bytes_held = 0;
    uint64_t points_to_decode = 0;
    uint64_t span_bytes_to_walk = 0;
    uint64_t cells = 0;
};

// What one layer read produced. NOT a range: a layer owns its tables outright
// (LayerTables), so `lay_id` is the whole handle and the counts are simply
// those tables' sizes. There is no start offset because there is nothing for
// the layer to be offset INTO.
struct LayerRead {
    uint32_t lay_id = 0;
    uint64_t polygon_count = 0;
    uint64_t edge_count = 0;
    uint64_t cells_with_geometry = 0;
};

// What one text layer read produced.
struct LabelRead {
    uint32_t lay_id = 0;
    uint64_t text_count = 0;
    uint64_t cells_with_labels = 0;
};

// THE geometry of the design, HELD PER LAYER. One edge table and one polygon
// table PER LAYER -- not one per cell, and not one for the whole layout.
// `layer(lay_id)` hands back that layer's tables; nothing has to be filtered
// on a lay_id column, because no such column exists.
//
// Placements are NOT per layer and stay here. A placement puts a cell inside
// another cell -- it carries no layer at all -- so splitting the instance
// tables per layer would either duplicate every row into every layer or
// invent a layer a placement does not have.
//
// THE RUN-WIDE COORDINATE WIDTH SURVIVES THE SPLIT, and `width` is what makes
// it survive. The invariant is not "one table" but "every column in the run
// has the same width at every instant", and two things hold it:
//
//   * promote() widens EVERY layer that exists, together, in one call;
//   * `width` records the result, and layer() builds any table created
//     afterwards at that width -- so a layer first read after a promotion is
//     born wide rather than starting narrow and having to be caught.
//
// Without the second, a promotion during layer 3 would leave a layer 4 read
// later narrow again, and the run would hold two widths at once.
// THE DESIGN. Which cells exist, in what orientations, and where they are
// placed. None of it belongs to a layer: a placement carries a cell and no
// layer at all, and a cell exists whether or not any layer has been read.
struct DesignRegistry {
    DesignRegistry() = delete;
    DesignRegistry(common::CoordWidth run_width, int64_t dbu_scale)
        : instances(run_width), arrays(run_width) {
        // dbu_scale no longer reaches the variant registry: mag and
        // angle are float32 in their own units and were never
        // coordinates. Kept in the signature because the placement
        // tables below still take the run width.
        (void)dbu_scale;
    }

    CellTransRegistry variants;      // cell x linear transform
    InstanceArray instances;         // one row per single placement
    ArrayInstanceArray arrays;       // one row per AREF, kept as a lattice
    // THE VARIANT EDGE LIST, deduplicated: one (parent, referenced)
    // cell_trans pair per DISTINCT relation, a free by-product of the
    // emission loop that already interns every row. basilisk: 8.38M rows
    // collapse to ~600 entries -- the graph builder reads THIS, never the
    // row tables. First-occurrence order, deterministic.
    std::vector<uint32_t> edge_parent_ct;
    std::vector<uint32_t> edge_ref_ct;
    bool instances_read = false;
    uint64_t placement_records = 0;  // SREF + AREF records the file held

    // The variant registry is NOT promoted: mag and angle are float64
    // and mirror is a bool, so it holds no coordinate to widen.
    void promote() {
        instances.promote(); arrays.promote();
    }
};

enum class PolygonColumn : uint8_t { X, Y, Sizes };

// THE LAYERS. What was read, and the rows it produced.
struct GeometryStore {
    GeometryStore() = delete;
    GeometryStore(common::CoordWidth run_width, int64_t dbu_scale)
        : width(run_width), design(run_width, dbu_scale) {}
    GeometryStore(const GeometryStore&) = delete;
    GeometryStore& operator=(const GeometryStore&) = delete;
    GeometryStore(GeometryStore&&) = default;
    GeometryStore& operator=(GeometryStore&&) = default;

    // The width every table here was built at, and every future one will be.
    common::CoordWidth width;

    // The two registries of the model. Held together only because one object
    // owns the run's width and must widen both halves in step.
    DesignRegistry design;
    LayerRegistry layers;

    // One entry per lay_id. Held by pointer so that reading a new layer never
    // moves the tables of a layer already read -- a caller holding a
    // LayerTables& across a second read would otherwise be left dangling, and
    // handing out those buffers is the entire point of struct-of-arrays.
private:
    struct ReadTables : LayerTables {
        ReadTables(const LayerRecord& record, common::CoordWidth width,
                   uint64_t generation)
            : LayerTables(record.lay_id, record.type, width),
              owner{OwnerType::CoreLayer, generation, record.layer, record.datatype} {}

        OwnerGeneration owner;
        std::weak_ptr<ReadPromotion> promotion;
    };
    struct LayerSlot {
        uint64_t generation = 1;
        std::shared_ptr<ReadTables> current;
    };
    std::vector<LayerSlot> tables;

public:

    // This layer's tables, created empty at the run width if this is the
    // first time the layer has been asked for. The TYPE comes from the
    // registry, so a layer's tables can only ever be the shape its identity
    // says they are.
    [[nodiscard]] LayerTables& layer(uint32_t lay_id) {
        if (lay_id < tables.size() && tables[lay_id].current) {
            return *tables[lay_id].current;
        }
        const auto& record = layers.get(lay_id);
        if (tables.size() <= lay_id) tables.resize(static_cast<size_t>(lay_id) + 1);
        LayerSlot& slot = tables[lay_id];
        slot.current = std::make_shared<ReadTables>(record, width, slot.generation);
        return *slot.current;
    }

    // This layer's tables, or null when the layer has never been read. Does
    // NOT create -- a reader asking about a layer that was never read wants
    // an answer, not an empty table appearing as a side effect.
    [[nodiscard]] const LayerTables* find_layer(uint32_t lay_id) const {
        return lay_id < tables.size() ? tables[lay_id].current.get() : nullptr;
    }

    // Called under the store writer's serialization (the GIL in _core).
    // Once issued, the token and its column can be used without the store.
    [[nodiscard]] OwnerToken owner_token(uint32_t lay_id) const {
        const auto& record = layers.get(lay_id);
        const LayerTables* layer = find_layer(lay_id);
        if (!layer || !layer->read) {
            throw std::runtime_error("layer " + std::to_string(record.layer) +
                "/" + std::to_string(record.datatype) + " has not been read");
        }
        const auto& held = tables[lay_id].current;
        return OwnerToken(std::shared_ptr<const OwnerGeneration>(held, &held->owner));
    }

    [[nodiscard]] std::shared_ptr<ReadPromotion> track_promotion(uint32_t lay_id) {
        auto observer = std::make_shared<ReadPromotion>();
        tables.at(lay_id).current->promotion = observer;
        return observer;
    }

    [[nodiscard]] TypedSpan polygon_column(uint32_t lay_id, PolygonColumn column) const {
        OwnerToken owner = owner_token(lay_id);
        auto& content = tables[lay_id].current->polygon();
        if (column == PolygonColumn::Sizes) {
            return TypedSpan::from_column(std::move(owner), content.polygons.vertex_count);
        }
        if (column != PolygonColumn::X && column != PolygonColumn::Y) {
            throw std::invalid_argument("unknown polygon column");
        }
        auto& coord = column == PolygonColumn::X ? content.verts.x : content.verts.y;
        if (coord.width == common::CoordWidth::Int32) {
            return TypedSpan::from_column(std::move(owner), coord.v32);
        }
        return TypedSpan::from_column(std::move(owner), coord.v64);
    }

    // Release one layer's tables and return whether there was anything to
    // release. This is the memory lever: a deck reads a layer, writes it out,
    // and forgets it, so peak is one layer rather than the whole stack.
    //
    // The vector is NOT shrunk. `lay_id` indexes it, so erasing an element
    // would renumber every layer above it and silently repoint every id the
    // caller still holds. Detaching keeps the slot for its next generation.
    //
    // A forgotten layer becomes indistinguishable from one never read:
    // find_layer() returns null, and layer() rebuilds it empty AT THE CURRENT
    // RUN WIDTH if it is read again. That is what makes forget safe to pair
    // with a re-read -- `read` lives on LayerTables, so releasing them clears
    // it too, and the second read does the work rather than reporting the
    // counts of tables that are no longer there.
    //
    // The layer's ID SURVIVES, in the registry. Forgetting a layer's rows is
    // not forgetting that the layer exists, and re-interning would hand out a
    // second id for the same triple.
    //
    // ONLY THIS LAYER. A layer of another type on the same (layer, datatype)
    // is a different lay_id with its own tables and is untouched -- reading
    // metal1 and its labels, then forgetting the geometry, used to destroy
    // the labels too.
    //
    // FREEING IS NOT RETURNING. Unpinned vectors return their buffers to
    // the allocator when detached, but glibc keeps freed
    // blocks in its arenas, so the process does not get smaller and a forget
    // looks like it did nothing. malloc_trim releases what it can back to the
    // OS, which is the difference between a smaller heap and a smaller
    // process. Guarded because it is a glibc extension.
    bool forget(uint32_t lay_id) {
        if (!detach(lay_id)) return false;
#if defined(__GLIBC__)
        ::malloc_trim(0);
#endif
        return true;
    }

    // Take one layer's tables OUT of the store, whole, and hand them to the
    // caller; null when the layer holds none. For the store the layer is
    // then exactly as forget() leaves it -- find_layer() is null and a
    // re-read builds new tables -- but the buffers are not freed: whoever
    // still views them (a column handed to Python) keeps them, unmoved and
    // unchanged, until it lets go. O(1): a pointer moves, no row does.
    //
    // A detached layer is not promoted with the run (promote() walks the
    // store), which is right: its viewers were built at its own width.
    [[nodiscard]] std::shared_ptr<LayerTables> detach(uint32_t lay_id) {
        if (!find_layer(lay_id)) return nullptr;
        LayerSlot& slot = tables[lay_id];
        slot.current->owner.generation.store(++slot.generation);
        return std::move(slot.current);
    }

    // Widen every coordinate column of every layer, and every placement,
    // together -- then remember the width so later layers are born wide.
    void promote() {
        width = common::CoordWidth::Int64;
        design.promote();
        for (const LayerSlot& slot : tables) {
            if (!slot.current) continue;
            slot.current->promote();
            if (auto observer = slot.current->promotion.lock()) {
                OwnerToken owner(std::shared_ptr<const OwnerGeneration>(
                    slot.current, &slot.current->owner));
                auto& vertices = slot.current->polygon().verts;
                observer->rebind(TypedSpan::from_column(owner, vertices.x.v64),
                                 TypedSpan::from_column(owner, vertices.y.v64));
            }
        }
    }
};

class LayoutDatabase {
public:
    enum class Backend : uint8_t {
        Gds,
        Oasis,
    };


    // OPENING A LAYOUT PROBES IT. The file is walked once, header to header,
    // reading only UNITS, the structure names, the SNAMEs that identify the
    // top cell, and the XY records needed for the run-wide width decision.
    // Every geometry payload is skipped. What survives is a name and a byte
    // span per cell -- no instances, no labels, no bboxes, no layer keys.
    // Those are decoded from a cell's span when a layer is actually read.
    static LayoutDatabase probe_file(const std::string& path);
    static LayoutDatabase probe_oasis(const std::string& path);

    // A database OWNS the design's geometry, so it is move-only: copying one
    // would duplicate every edge in the layout. Language bindings that cannot
    // express a move take these instead, and own what comes back.
    static LayoutDatabase* probe_file_alloc(const std::string& path);
    static LayoutDatabase* probe_oasis_alloc(const std::string& path);

    LayoutDatabase() = default;
    LayoutDatabase(LayoutDatabase&&) noexcept = default;
    LayoutDatabase& operator=(LayoutDatabase&&) noexcept = default;
    LayoutDatabase(const LayoutDatabase&) = delete;
    LayoutDatabase& operator=(const LayoutDatabase&) = delete;

    [[nodiscard]] Backend backend() const noexcept { return m_backend; }
    // Database units per micron -- 1000 for a nanometre grid. An INTEGER
    // (R1): it scales every coordinate, so a float here would put a float
    // upstream of every predicate that compares against a rule value.
    [[nodiscard]] int64_t dbu() const noexcept { return m_dbu; }
    // The TWO computed products the open is sanctioned to keep (R9
    // addendum): the widest |x-or-y| in the file and the per-cell local
    // bboxes -- both serving the DYNAMIC TYPING of coordinates. The chip
    // bbox is NOT an open product; threading composes it later from these.
    [[nodiscard]] int64_t max_abs_coord() const noexcept {
        return m_max_abs_coord;
    }

    // THE run-wide coordinate width. Chosen at load from what the probe could
    // see (times a safety factor), and PROMOTABLE once from int32 to int64 if
    // a coordinate turns out not to fit. Every coordinate column of every
    // table carries this one value at every instant.
    [[nodiscard]] common::CoordWidth coord_width() const noexcept {
        return m_coord_width;
    }

    // The design's geometry. Created on first use at the run width, because
    // the tables have no nullary constructor -- a table without a width is
    // exactly the state this design makes unrepresentable.
    [[nodiscard]] GeometryStore& geometry() const {
        if (!m_geometry) {
            m_geometry = std::make_unique<GeometryStore>(m_coord_width,
                                                         m_dbu);
        }
        return *m_geometry;
    }

    // Release one layer's rows. Takes the packed (layer << 16 | datatype)
    // that read_layer takes PLUS the type, because those three together are
    // what identifies a layer -- forgetting "63/0" alone cannot say whether
    // the polygons or the labels are meant.
    //
    // Returns whether there was anything to release. Const because it
    // releases rows rather than changing the design, the same reason
    // geometry() is const.
    //
    // Uses find(), not intern(): asking to forget a layer that was never read
    // must not bring it into existence. A derived layer is forgotten by id
    // through geometry().forget() instead, having no triple to look up.
    bool forget_layer(uint32_t layer_key, LayerType type) const {
        GeometryStore& store = geometry();
        const uint32_t lay_id = store.layers.find(
            static_cast<uint16_t>(layer_key >> 16),
            static_cast<uint16_t>(layer_key & 0xFFFFu), type);
        if (lay_id == kInvalidHierarchyId) return false;
        return store.forget(lay_id);
    }

    // Release one layer's rows from the database WITHOUT freeing them: the
    // tables come back to the caller, who frees them when the last view of
    // them goes (GeometryStore::detach). Same key, type and find() rule as
    // forget_layer; null when there was nothing to release.
    [[nodiscard]] std::shared_ptr<LayerTables> detach_layer(
            uint32_t layer_key, LayerType type) const {
        GeometryStore& store = geometry();
        const uint32_t lay_id = store.layers.find(
            static_cast<uint16_t>(layer_key >> 16),
            static_cast<uint16_t>(layer_key & 0xFFFFu), type);
        if (lay_id == kInvalidHierarchyId) return nullptr;
        return store.detach(lay_id);
    }

    // Widen the run. Monotone (int32 -> int64, never back) and idempotent, so
    // it is safe to call from anywhere that discovers an overflow. Promoting
    // rewrites storage, never values: a promoted run and a run that started
    // wide produce identical numbers.
    void promote_coord_width() const;
    [[nodiscard]] const std::string& source_path() const noexcept {
        return m_source_path;
    }
    [[nodiscard]] const std::vector<CellRecord>& cells() const noexcept {
        return m_cells;
    }
    [[nodiscard]] const std::vector<CellId>& top_cells() const noexcept {
        return m_top_cells;
    }

    // An unset choice is distinct from an explicitly empty list.
    void set_chosen_tops(std::vector<CellId> ids) {
        m_chosen_tops = std::make_shared<const std::vector<CellId>>(std::move(ids));
    }
    void clear_chosen_tops() noexcept { m_chosen_tops.reset(); }
    std::shared_ptr<const std::vector<CellId>> chosen_tops() const noexcept {
        return m_chosen_tops;
    }
    void set_read_scope_column(const uint8_t* flags, size_t count);
    uint64_t cells_with_content(uint16_t layer, uint16_t datatype, LayerType type) const;

    // Per-layer totals of the probe's counts (see LayerCountTotals), for
    // `multiplicity[c]` flat appearances of cell c; `multiplicity` holds one
    // value per cell (cells().size()), or the call throws
    // std::invalid_argument. A cell with multiplicity zero (not under the
    // chosen top) adds to the stored sums only. O(cells x layers per cell +
    // L log L).
    [[nodiscard]] LayerCountTotals layer_count_totals(
        const uint64_t* multiplicity, size_t count) const;

    // Aggregate through native layout/tree handles; return four scalars only.
    [[nodiscard]] ReadLayerTotals read_layer_totals(const PlacementTree& tree, uint32_t key) const;
    // No source access or geometry allocation. Null scope uses the active
    // read scope; an explicit scope overrides it (empty means every cell,
    // otherwise one flag per cell). Visits cells once and looks up the key
    // in each cell's sorted keys/tallies. Cells with no recorded keys are
    // candidates too, matching the layer reader's fallback. `cells` counts
    // those candidates, including ones with no output geometry.
    // Payload: 8/16 bytes per point at int32/int64, plus 16 per polygon.
    // Point estimates in the probe remain estimates here. Throws on an
    // invalid scope length or a count that cannot fit uint64_t.
    [[nodiscard]] LayerReadCost read_cost(
        uint32_t layer_key, const std::vector<uint8_t>* scope = nullptr) const;

    // THE CELLS A POLYGON READ DECODES, when a caller chose a top below the
    // file's own: one flag per cell id (non-zero = decode it), or empty for
    // every cell. A cell the chosen top does not reach contributes nothing
    // to any answer about that top, so decoding it is pure cost -- on a
    // 20 MB GF180 chip read for one 44 k-shape sub cell, the whole file was
    // decoded layer by layer and the foreign cells dropped afterwards.
    // Set before the first layer is read; a layer read earlier keeps the
    // cells it decoded.
    void set_read_scope(std::vector<uint8_t> scope) noexcept {
        m_read_scope = std::move(scope);
    }
    [[nodiscard]] bool in_read_scope(CellId id) const noexcept {
        return m_read_scope.empty() ||
               (id < m_read_scope.size() && m_read_scope[id] != 0);
    }
    [[nodiscard]] const CellRecord& cell(CellId id) const;
    [[nodiscard]] std::vector<CellId> cell_name_rows(const std::string& name) const;
    [[nodiscard]] CellId find_cell(std::string_view name) const noexcept;
    [[nodiscard]] const uint8_t* source_data() const noexcept;
    [[nodiscard]] size_t source_size() const noexcept;
    [[nodiscard]] const io::StreamReader& source_reader() const;

    // Union of every cell's LOCAL geometry bbox: the raw, unplaced coordinate
    // extent of the file. The placed extent is the top cells' total_bbox.
    // Together they bound every coordinate the read can materialize, which is
    // what the run-wide int32/int64 width decision needs (MATH_REQUIREMENTS
    // Q1: max|coord| <= 2^29 * (1000/dbu) selects a 32-bit run).
    //
    // A placed_extent() accessor returning that union used to sit here. It
    // had no caller: the width decision reads the top cells' total_bbox
    // directly.

    [[nodiscard]] const uint8_t* span_data(const RawSpan& span) const;

    // Populated only for Backend::Oasis: the parsed index the per-cell local
    // layer decode reads geometry from. Null for GDS databases.
    // Built during an OASIS open for the local tallies and layer index;
    // access also initializes it if a database was created without probing.
    // Cell ids are the PROBE's, so `index_cell_of` translates them -- the two
    // orders need not agree and must not be assumed to.
    [[nodiscard]] const io::parsers::oasis::OasisLayoutIndex* oasis_index() const;
    [[nodiscard]] uint32_t index_cell_of(CellId cell) const;
    [[nodiscard]] CellId cell_of_index(uint32_t index_cell) const;

private:
    // Builds the index AND the probe-id -> index-id map, once, under one
    // lock, and hands back the index.
    //
    // THE LOCK IS NOT OPTIONAL. Both are built lazily, and both are first
    // asked for from INSIDE a parallel region -- every thread decoding a
    // cell needs them. Unguarded, that is 24 threads racing to construct the
    // same multi-hundred-megabyte index and assign it over each other, and
    // 24 threads calling assign() on the same vector. It is undefined
    // behaviour, and what it looked like was the process vanishing with no
    // exception on the second layer of a hierarchical OASIS read.
    //
    // Every public accessor goes through here, so by the time any thread
    // reads either structure the build has completed and the lock supplies
    // the happens-before edge -- reads afterwards need no lock.
    const io::parsers::oasis::OasisLayoutIndex* ensure_oasis_index() const;

    // Reclaim the placement half of the OASIS index -- placement_records and
    // each cell's placement_record_indices -- once the open has converted
    // and VERIFIED them into the instance tables. The geometry half
    // (geometry records, point lists, repetitions, byte store, names) stays:
    // layer reads decode from it, and the repetition pool is shared with
    // geometry records, so it is NOT placement-exclusive.
    void strip_placement_index();

    Backend m_backend = Backend::Gds;
    std::string m_source_path;
    std::shared_ptr<io::StreamReader> m_source;
    int64_t m_dbu = 1;
    // Mutable because a promotion is a widening of how the run STORES what it
    // already decided, not a change to the layout. Reads take the database by
    // const reference and must be able to widen it on overflow.
    mutable common::CoordWidth m_coord_width = common::CoordWidth::Int32;
    mutable std::unique_ptr<GeometryStore> m_geometry;
    std::vector<CellRecord> m_cells;
    std::unordered_map<
        std::string,
        CellId,
        TransparentStringHash,
        std::equal_to<>
    > m_cell_by_name;
    std::vector<CellId> m_top_cells;
    std::shared_ptr<const std::vector<CellId>> m_chosen_tops;
    // set_read_scope: one flag per cell id, empty = every cell.
    std::vector<uint8_t> m_read_scope;
    int64_t m_max_abs_coord = 0;
    // Stored NON-const so the open can strip the placement half once the
    // instance tables are built; every accessor still hands out const.
    mutable std::shared_ptr<io::parsers::oasis::OasisLayoutIndex>
        m_oasis_index;
    mutable std::vector<uint32_t> m_index_cell_of;   // CellId -> index cell
    // Held by pointer because a mutex is not movable and a database is.
    mutable std::unique_ptr<std::mutex> m_oasis_lock =
        std::make_unique<std::mutex>();

};

} // namespace davinci::hierarchy
