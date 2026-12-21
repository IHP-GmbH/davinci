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

#include "io/lyrdb_dump.hpp"
#include "hierarchy/owner_view.hpp"
#include "hierarchy/projection_columns.hpp"

namespace davinci::io::report_input {

using hierarchy::TypedSpan;
using hierarchy::CheckedView;

hierarchy::CellId first_top(const hierarchy::LayoutDatabase& db);

hierarchy::projection::ProjectedColumns project(
    const hierarchy::PlacementTree& tree, const std::vector<TypedSpan>& columns,
    int threads, const hierarchy::projection::Options& options);

// Views stay admitted across note callbacks, category conversion and calibration.
class Batch {
public:
    Batch(OutputKind kind, const std::vector<TypedSpan>& columns);
    size_t size() const noexcept { return fields_[0].length; }
    bool lengths_valid() const noexcept;
    bool coordinate_type_valid() const noexcept;
    bool flags_valid() const noexcept;
    size_t write(LyrdbReport& report, const hierarchy::LayoutDatabase& db,
                 const std::string& category, const std::string& description,
                 const ItemNotes& notes) const;
private:
    void check_polygon_offsets() const;
    OutputKind kind_;
    std::vector<CheckedView> fields_;
};

enum class Route { Stored, Polygons, Edges, Pairs };
Route route(OutputKind kind, bool generated) noexcept;

class Report : public LyrdbReport {
public:
    Report(std::string path, std::string title, int user_threads)
        : LyrdbReport(std::move(path), std::move(title), 1), requested(user_threads) {}
    const int requested;
    bool needs_width(size_t items) const noexcept { return !calibrated && items > kLyrdbMinChunk; }
    void apply_width(int width) { set_threads(width); calibrated = true; }
private:
    bool calibrated = false;
};

} // namespace davinci::io::report_input
