/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "hierarchy/opened_layout.hpp"

#include <limits>
#include <unordered_map>
#include <stdexcept>

#include "common/log.hpp"
#include "hierarchy/cell_layer_decoder.hpp"
#include "io/parsers/oasis_index.hpp"

namespace davinci::hierarchy {

LayoutInput LayoutInput::inspect(const std::string& path) {
    LayoutInput input{io::detect_layout_format(path), {}, {}};
    const auto claimed = io::layout_format_from_name(path);
    if (claimed != io::LayoutFormat::Unknown && input.format != claimed) {
        input.warning = std::string(" is named like ") + io::layout_format_name(claimed) +
            " but its magic says " + io::layout_format_name(input.format);
        if (input.format != io::LayoutFormat::Unknown) input.warning += "; reading it as what it is";
    }
    if (input.format == io::LayoutFormat::Unknown) {
        input.error = ": not a layout this reader recognises -- its first bytes are neither "
                      "a GDS HEADER record nor the OASIS magic";
        if (claimed != io::LayoutFormat::Unknown) {
            input.error += std::string(", and the name claims ") + io::layout_format_name(claimed);
        }
    }
    return input;
}

std::shared_ptr<OpenedLayout> LayoutInput::open(const std::string& path) const {
    return std::make_shared<OpenedLayout>(format == io::LayoutFormat::Oasis
        ? LayoutDatabase::probe_oasis(path) : LayoutDatabase::probe_file(path));
}

void LayoutDatabase::set_read_scope_column(const uint8_t* flags, size_t count) {
    if (!count) {
        set_read_scope({});
        return;
    }
    set_read_scope({flags, flags + count});
}

uint64_t LayoutDatabase::cells_with_content(uint16_t layer, uint16_t datatype,
                                            LayerType type) const {
    auto& store = geometry();
    const auto* table = store.find_layer(store.layers.find(layer, datatype, type));
    return table ? table->cells_with_content : 0;
}

LayoutDatabase* LayoutDatabase::probe_file_alloc(const std::string& path) {
    return new LayoutDatabase(probe_file(path));
}

LayoutDatabase* LayoutDatabase::probe_oasis_alloc(const std::string& path) {
    return new LayoutDatabase(probe_oasis(path));
}

const io::parsers::oasis::OasisLayoutIndex*
LayoutDatabase::ensure_oasis_index() const {
    if (m_backend != Backend::Oasis) return nullptr;
    // A moved-from database has no lock. It also has no cells, so nothing
    // will ask it for geometry -- return what it holds rather than crash.
    if (!m_oasis_lock) return m_oasis_index.get();

    const std::lock_guard<std::mutex> guard(*m_oasis_lock);
    if (!m_oasis_index) {
        // Normally built by probe_oasis, at open. Reaching it from anywhere
        // else means a database was constructed by another route, so the
        // message says WHERE rather than claiming a policy that is no longer
        // the policy -- it used to read "on first use", and did not.
        log::info("oasis: building the geometry index (" + m_source_path + ")");
        m_oasis_index = std::make_shared<
            io::parsers::oasis::OasisLayoutIndex>(
                io::parsers::oasis::OasisHierarchyBuilder::build_index(
                    m_source_path));
    }
    // The probe numbers cells in the order it met them, the index numbers
    // them in its own, and nothing makes the two agree -- so the crossing is
    // a map, built here so it is covered by the same lock as the index it is
    // derived from.
    if (m_index_cell_of.empty() && !m_cells.empty()) {
        m_index_cell_of.assign(m_cells.size(),
                               std::numeric_limits<uint32_t>::max());
        // BY REFERENCE NUMBER FIRST, name second.
        //
        // The two passes are independent, and a name is something each has to
        // RESOLVE -- through a CELLNAME table that a file need not have, at an
        // offset it need not declare, possibly inside a block one pass does
        // not inflate. When one side resolves it and the other falls back to
        // "cell_<reference>", a join on names cannot match and the read fails
        // with "cell 'cell_11' is not in the geometry index". That was 33
        // subjects of a photonics corpus.
        //
        // The reference number is not resolved, it is READ: the CELL record
        // states it and both passes record it verbatim. Matching on it needs
        // neither side to have understood the name.
        std::unordered_map<uint64_t, uint32_t> by_reference;
        for (size_t k = 0; k < m_oasis_index->cells.size(); ++k) {
            const auto& descriptor = m_oasis_index->cells[k];
            if (descriptor.has_name_ref) {
                by_reference.emplace(descriptor.name_ref,
                                     static_cast<uint32_t>(k));
            }
        }
        size_t by_ref_used = 0;
        for (size_t i = 0; i < m_cells.size(); ++i) {
            const auto it = m_oasis_index->cell_map.find(m_cells[i].name);
            if (it != m_oasis_index->cell_map.end()) {
                m_index_cell_of[i] = it->second;
                continue;
            }
            if (m_cells[i].has_oasis_reference) {
                const auto ref = by_reference.find(m_cells[i].oasis_reference);
                if (ref != by_reference.end()) {
                    m_index_cell_of[i] = ref->second;
                    ++by_ref_used;
                }
            }
        }
        if (by_ref_used > 0) {
            log::info("oasis: matched " + log::count(by_ref_used) +
                      " cell(s) to the geometry index by reference number -- "
                      "their names could not be resolved from the file's "
                      "tables");
        }
    }
    return m_oasis_index.get();
}

void LayoutDatabase::strip_placement_index() {
    if (!m_oasis_index) return;
    io::parsers::oasis::OasisLayoutIndex& index = *m_oasis_index;
    size_t freed = index.placement_records.size();
    std::vector<io::parsers::oasis::PlacementRecord>().swap(
        index.placement_records);
    for (auto& cell : index.cells) {
        freed += cell.placement_record_indices.size();
        std::vector<uint32_t>().swap(cell.placement_record_indices);
    }
    if (freed > 0) {
        log::info("oasis index: placement half released (" +
                  log::count(freed) + " entries) -- the instance tables "
                  "carry them now");
    }
}

const io::parsers::oasis::OasisLayoutIndex* LayoutDatabase::oasis_index() const {
    return ensure_oasis_index();
}

// Going the other way: an index cell number to the database's own id. Uses
// the index's name table rather than assuming the two numberings line up --
// an assumption that would silently decode the WRONG cell's geometry.
CellId LayoutDatabase::cell_of_index(uint32_t index_cell) const {
    const io::parsers::oasis::OasisLayoutIndex* index = ensure_oasis_index();
    if (index == nullptr || index_cell >= index->cells.size()) {
        return kInvalidCellId;
    }
    // A CELL RECORD NAMES ITS CELL ONE OF TWO WAYS and both have to be
    // read here. Record 13 (CELL_REF_NUM) carries a reference INTO the
    // CELLNAME table; record 14 (CELL) carries the name inline, and a
    // file written that way has no CELLNAME table at all -- which is
    // legal, and is what davinci's own OASIS writer emits.
    //
    // Only the first was handled. On an inline-named file every
    // placement therefore resolved to kInvalidCellId, and the probe
    // then indexed m_cells with it: davinci SEGFAULTED reading a file
    // davinci had just written. Found by the first test ever to send
    // davinci-lyrdb2layout's OASIS output back through the reader.
    const auto& cell = index->cells[index_cell];
    if (cell.has_name_ref) {
        if (const std::string* name = index->find_cell_name(cell.name_ref)) {
            return find_cell(*name);
        }
        return kInvalidCellId;
    }
    if (!cell.name.empty()) {
        return find_cell(cell.name);
    }
    return kInvalidCellId;
}

uint32_t LayoutDatabase::index_cell_of(CellId cell) const {
    // Builds the map too, under the lock -- see ensure_oasis_index. After it
    // returns, m_index_cell_of is complete and read-only.
    if (ensure_oasis_index() == nullptr) {
        throw std::logic_error("index_cell_of: not an OASIS database");
    }
    if (cell >= m_index_cell_of.size() ||
        m_index_cell_of[cell] == std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("oasis: cell '" + m_cells[cell].name +
                                 "' is not in the geometry index");
    }
    return m_index_cell_of[cell];
}

void LayoutDatabase::promote_coord_width() const {
    if (m_coord_width == common::CoordWidth::Int64) return;
    m_coord_width = common::CoordWidth::Int64;
    if (m_geometry) m_geometry->promote();
    log::info("coordinates: PROMOTED to int64 for the whole run -- a "
              "coordinate did not fit int32; every table widened in place");
}

const CellRecord& LayoutDatabase::cell(CellId id) const {
    if (id >= m_cells.size()) {
        throw std::out_of_range(
            "LayoutDatabase::cell: cell id is out of range"
        );
    }
    return m_cells[id];
}

CellId LayoutDatabase::find_cell(std::string_view name) const noexcept {
    const auto it = m_cell_by_name.find(name);
    return it == m_cell_by_name.end() ? kInvalidCellId : it->second;
}

const uint8_t* LayoutDatabase::source_data() const noexcept {
    return m_source ? m_source->data() : nullptr;
}

size_t LayoutDatabase::source_size() const noexcept {
    return m_source ? m_source->size() : 0u;
}

const io::StreamReader& LayoutDatabase::source_reader() const {
    if (!m_source) {
        throw std::runtime_error(
            "LayoutDatabase::source_reader: source is not available"
        );
    }
    return *m_source;
}

// placed_extent removed: no caller in the tree or the lyrdb2gds tool.
// The union of the top cells' total_bbox, which nothing asked for.

const uint8_t* LayoutDatabase::span_data(const RawSpan& span) const {
    const size_t size = source_size();
    if (span.offset > size ||
        span.size > static_cast<uint64_t>(size) - span.offset) {
        throw std::out_of_range(
            "LayoutDatabase::span_data: raw span is out of range"
        );
    }
    return source_data() + span.offset;
}

} // namespace davinci::hierarchy
