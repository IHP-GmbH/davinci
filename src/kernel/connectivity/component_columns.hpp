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

#include "connectivity/component_totals.hpp"
#include "connectivity/net_components.hpp"
#include "hier/command_columns.hpp"
#include "../core/hierarchy/owner_view.hpp"

namespace davinci::connectivity {

// A call owns every checked size and wide coordinate while subsequent
// external arguments are converted. Native int32 geometry is read in place.
// With `borrow` (the caller holds plain arrays whose later conversions run no
// code that could change them), plain int64 words -- native order, signed,
// contiguous, aligned -- are read in place too: no copy of the stack's sizes
// or wide coordinates, as release 1.3.1 read them.
class ComponentColumns {
public:
    using Column = port::stream::StreamColumn;
    using Result = port::stream::Result;
    Result coordinates(Column x, Column y, bool narrow, bool borrow);
    Result sizes(Column source, int64_t vertices, bool net, bool borrow);
    RingSpan layer;

private:
    hier::command::Column x_, y_;
    std::vector<int64_t> sizes_;
};

enum class ComponentMethod { Sweep, Split, Merge };

class ComponentMeasure {
public:
    // `borrow`: the labels are plain int64 words the caller holds for the call
    // (see ComponentColumns), read where they lie instead of copied.
    void prepare(RingSpan layer, ComponentColumns::Column ids, int count, ComponentMethod method,
                 bool borrow = false);
    int32_t run(bool perimeter, int threads, uint64_t band, uint64_t batch, const uint8_t* take);
    const char* name() const noexcept;
    std::vector<int64_t> area, boundary;
    std::vector<uint8_t> sloped, near;

private:
    ComponentMethod method_ = ComponentMethod::Sweep;
    ComponentRings rings_;
    std::vector<int64_t> ids_;
};

class NetStack {
public:
    void append(RingSpan layer);
    hierarchy::TypedSpan label(const std::vector<std::pair<uint32_t, uint32_t>>& links,
                               int threads, NetLaneOptions lane, NetComponentStats& stats) const;
    // The labels of a stack read on demand (net_components.hpp, LayerSource): the
    // source's summaries give the ring total; nothing appended here is read.
    static hierarchy::TypedSpan label_source(const LayerSource& source,
                                             const std::vector<std::pair<uint32_t, uint32_t>>& links,
                                             int threads, NetLaneOptions lane, NetComponentStats& stats);

private:
    std::vector<RingSpan> layers_;
    uint64_t total_ = 0;
};

}  // namespace davinci::connectivity
