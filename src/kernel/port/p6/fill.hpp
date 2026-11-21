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
#include <memory>
#include <vector>
namespace davinci::port::p6 {
struct FillOptions {
    int64_t x0=0,y0=0,x1=0,y1=0,mx=0,my=0,rx=0,ry=0,cx=0,cy=0,ox=0,oy=0;
    int64_t bx0=0,by0=0,bx1=0,by1=0;
    bool fixed=false,multi=false,left=false,initial_box=false;
    int bits=64;
};
struct FillResult {
    std::unique_ptr<api::PolygonSet> placed, remaining;
};
FillResult fill(api::PolygonSet& input, api::PolygonSet* exclude, const FillOptions& options,
                api::PolygonSet* remainder_rows=nullptr);
std::vector<uint64_t> fill_stats(bool reset);
}
