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
#include "bridge/rings.hpp"
#include "port/p2/owned_column.hpp"
#include "port/stream/columns.hpp"

namespace davinci::port::p2 {
struct FrameSizing {
    std::vector<bridge::RingStream> answers;
    std::vector<int64_t> frames;
    uint64_t fallbacks_before, fallen_rings_before;
    int32_t refusal;
};

FrameSizing sized_per_frame(uint32_t key, stream::StreamColumn x, stream::StreamColumn y,
                            stream::StreamColumn sizes, stream::StreamColumn frames, bool narrow,
                            int64_t dx, int64_t dy, int32_t mode);

struct FrameStream {
    hierarchy::TypedSpan x, y, sizes, frames;
};
FrameStream gather_sized_frames(std::vector<bridge::RingStream>& answers,
                               const std::vector<int64_t>& frames, bool narrow);
}  // namespace davinci::port::p2
