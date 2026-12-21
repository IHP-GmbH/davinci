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
#include "hier/index.hpp"
#include "port/stream/columns.hpp"
#include <utility>

namespace davinci::hier::command {

using port::stream::StreamColumn;

// An admitted column borrows the pinned source whenever its representation
// matches. Converted words and the validated ring-size snapshot live here.
class Column {
public:
    void integers(StreamColumn source, size_t width, bool snapshot);
    void snapshot_words(int64_t count);
    void boolean_numbers(StreamColumn source, bool real);
    void bytes(StreamColumn source, bool mask, bool floating, bool borrow);
    void reals(StreamColumn source, bool floating);
    std::vector<double> take_reals(size_t count) {
        if (!count || !reals_.empty()) return std::move(reals_);
        const auto* begin = static_cast<const double*>(data);
        return {begin, begin + count};
    }
    bool float_integers(StreamColumn source, bool byte);
    const void* data = nullptr;
    const int64_t* words() const { return static_cast<const int64_t*>(data); }
    bool tiles(int64_t count, int64_t nx, int64_t ny) const noexcept;

private:
    port::stream::StreamBuffer buffer_;
    std::vector<int64_t> snapshot_;
    std::vector<uint8_t> bytes_;
    std::vector<double> reals_;
};

struct Coordinates {
    std::vector<int32_t> x32, y32;
    std::vector<int64_t> x64, y64, sizes;
};

void corners(uint32_t key, const Column& x, const Column& y, bool narrow,
             const Column& sizes, size_t rings, size_t vertices,
             const Column& frames, uint32_t wanted, int64_t half,
             std::vector<bridge::RingStream>& answers, std::vector<int64_t>& ids);
bool extend(const Column& x1, const Column& y1, const Column& x2, const Column& y2,
            bool narrow, int64_t count, int64_t before, int64_t after,
            int64_t outside, int64_t inside, int threads, Coordinates& out);
void tidy(const Column& x, const Column& y, bool narrow, const Column& sizes,
          int64_t rings, bool compress, bool orient, int threads, Coordinates& out);

RowsView ring_view(const Column& x, const Column& y, bool wide, const Column& sizes,
                   int64_t rings, int64_t vertices);
HierarchyView hierarchy_view(int64_t cells, const Column& tops, int64_t top_count,
                             const int64_t* const* fields, int64_t singles, int64_t arrays);

}  // namespace davinci::hier::command
