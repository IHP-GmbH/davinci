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

#include "hierarchy/extent_columns.hpp"
#include <algorithm>

namespace davinci::hierarchy {

inline bool read_design_flat(const LayoutDatabase& db) {
    return db.cells().size() == 1 && db.geometry().design.edge_ref_ct.empty();
}

inline TypedSpan named_read_cells(const LayoutDatabase& db, const std::string& wanted) {
    auto ids = std::make_shared<std::vector<CellId>>(db.cell_name_rows(wanted));
    return TypedSpan::from_result<OwnerType::CoreLayout>(ids, std::span<const CellId>(*ids));
}

inline std::span<const uint32_t> read_ids(const TypedSpan& ids) {
    const auto pin = ids.view(ColumnKind::UInt32, sizeof(uint32_t), 0, ids.length());
    if (pin.stride != 1) throw std::invalid_argument("Buffer not C contiguous.");
    return {static_cast<const uint32_t*>(pin.data), pin.length};
}

// Only the first eight names are displayed, in file order.
inline std::string read_top_names(const LayoutDatabase& db, const TypedSpan& ids) {
    const auto rows = read_ids(ids);
    std::string result;
    for (size_t i = 0; i < std::min<size_t>(8, rows.size()); ++i) {
        if (i) result += ", ";
        result += db.cells().at(rows[i]).name;
    }
    if (rows.size() > 8) result += ", ...";
    return result;
}

enum class TopStatus { Chosen, Missing, Ambiguous };

struct ReadTop {
    TypedSpan ids;
    TopStatus status;
    std::string shown;
};

inline ReadTop choose_read_top(const LayoutDatabase& db, const TypedSpan& candidates,
                               const std::string* requested) {
    if (requested) {
        auto ids = named_read_cells(db, *requested);
        return {ids, ids.length() ? TopStatus::Chosen : TopStatus::Missing, {}};
    }
    const auto status = candidates.length() > 1 ? TopStatus::Ambiguous : TopStatus::Chosen;
    return {candidates, status, read_top_names(db, candidates)};
}

inline void install_read_tops(LayoutDatabase& db, const TypedSpan& ids) {
    const auto rows = read_ids(ids);
    std::vector<CellId> chosen;
    chosen.reserve(rows.size());
    std::ranges::transform(rows, std::back_inserter(chosen), [&](CellId id) {
        if (id >= db.cells().size()) {
            throw std::invalid_argument("chosen top cell id " + std::to_string(id) +
                " is not a cell of this layout (" + std::to_string(db.cells().size()) + " cells)");
        }
        return id;
    });
    db.set_chosen_tops(std::move(chosen));
}

struct ReadMatrixColumns {
    TypedSpan fields[4];
    int64_t cells = 0;
};

inline ReadMatrixColumns read_variant_snapshot(const LayoutDatabase& db) {
    ReadMatrixColumns result;
    result.cells = snapshot_variant_columns(db.geometry().design.variants, result.fields);
    return result;
}

inline ReadMatrixColumns read_linear_entries(const LayoutDatabase& db, const TypedSpan& selected) {
    const auto rows = selected.view(ColumnKind::Int64, sizeof(int64_t), 0, selected.length());
    if (rows.stride != 1) throw std::invalid_argument("Buffer not C contiguous.");
    const size_t n = rows.length;
    ReadMatrixColumns result;
    std::array<double*, 4> outputs;
    for (size_t k = 0; k < outputs.size(); ++k) {
        auto data = std::make_shared_for_overwrite<double[]>(n);
        outputs[k] = data.get();
        result.fields[k] = TypedSpan::from_result<OwnerType::CoreLayout>(data, std::span(data.get(), n));
    }
    if (n) registry_entries(db.geometry().design.variants, static_cast<const int64_t*>(rows.data), n,
                            outputs[0], outputs[1], outputs[2], outputs[3]);
    return result;
}

} // namespace davinci::hierarchy
