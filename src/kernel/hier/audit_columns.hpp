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

#include "hier/command_columns.hpp"
#include "hier/image_relation.hpp"
#include "hier/merge_audit.hpp"
#include "port/p8/columns.hpp"
#include "port/stream/result_column.hpp"

namespace davinci::hier::audit {

struct Inputs {
    std::vector<command::Column> columns;
    std::vector<hierarchy::CheckedView> pins;
    void take(command::Column& column);
};

std::shared_ptr<MergeAudit> open(Inputs& inputs, const HierarchyView& hierarchy,
                                 const RowsView& rows, int threads, SharedPlacements placements);
enum class Field { Dirty, Boxes, Kinds, Area2, Axes, Multiplicity, Twins };
hierarchy::TypedSpan column(const std::shared_ptr<MergeAudit>& owner, Field field);
hierarchy::TypedSpan narrow_coordinates(std::vector<i64>& values, bool& fits);

hierarchy::TypedSpan take_boxes(std::vector<Box>& boxes);
class Queries {
public:
    void prepare(const MergeAudit& audit, port::p8::Column rows, port::p8::Column boxes);
    std::vector<uint8_t> relate(MergeAudit& audit, const EdgeGrid& region, const uint8_t* keep,
                                int threads, bool touching, bool contexts) const;
    std::shared_ptr<port::p8::Buffer> ordered(const std::vector<uint8_t>& flags) const;

private:
    port::p8::Buffers columns_;
};

}  // namespace davinci::hier::audit
