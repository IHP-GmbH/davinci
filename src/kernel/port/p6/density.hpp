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
#include "api/polygon_set.hpp"
#include "../core/hierarchy/owner_view.hpp"
#include <memory>
#include <string>
#include <vector>
namespace davinci::port::p6 {
struct DensityOptions {
    int64_t sw=0, sh=0, px=0, py=0, ox=0, oy=0, nx=0, ny=0;
    bool origin=false, count=false, ignore=false, inverse=false, raw=false;
    int bits=64;
    std::string lo, hi;
};
struct DensityResult {
    std::unique_ptr<api::PolygonSet> windows;
    std::vector<int64_t> numerator, denominator;
};
DensityResult density(api::PolygonSet& input, api::PolygonSet* boundary,
                      const DensityOptions& options, api::PolygonSet* other,
                      api::PolygonSet* overlap);
std::vector<hierarchy::TypedSpan> take_box_columns(std::vector<int64_t>& boxes);
size_t note_width(const std::vector<std::string>& lines);
void write_note_grid(const std::vector<std::string>& lines, size_t width, uint32_t* grid);

// {scans, rectilinear copies}: the scans run, and the times a scan copied a layer's rectilinear
// polygons apart from its sloped ones (only when the in-place window sum refused).
std::vector<uint64_t> stats(bool reset);
}
