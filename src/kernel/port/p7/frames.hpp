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
#include "port/p7/rows.hpp"

namespace davinci::port::p7 {
struct FrameView {
    const void *x, *y;
    const i64 *first, *sizes, *owner;
    i64 vertices, rows;
    bool wide;
};
struct FrameResult {
    std::vector<i64> x, y, first, sizes, owner;
    std::vector<u8> hole;
    bool changed = false;
};
FrameResult merge_frames(const FrameView& view, const i64* picked, const i64* cells,
                          i64 n, i64 gap, i64 limit);
FrameResult resolve_frames(const FrameView& view, const u8* chosen, i64 nc,
                            const i64* cell_of, i64 nv, i64 gap, i64 limit);
std::vector<u8> counter_clockwise(const FrameView& view);
}  // namespace davinci::port::p7
