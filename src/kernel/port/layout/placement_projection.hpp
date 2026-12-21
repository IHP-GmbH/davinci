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

#include "placement_snapshot.hpp"
#include "hierarchy/deep_scalar.hpp"
#include <variant>

namespace davinci::port::layout {

// Every view retains its allocation through frame selection, expansion and final fill.
class RingColumns {
public:
    RingColumns(const std::vector<TypedSpan>& columns, const std::string& operation) {
        for (const auto& span : columns) fields_.push_back(admit(span));
        if (fields_.size() != 5 && fields_.size() != 6)
            throw std::invalid_argument("invalid ring column schema");
        const auto lengths = hierarchy::ring_length_error(fields_[0].length, fields_[1].length,
            fields_[2].length, fields_[3].length, fields_[4].length);
        if (lengths == hierarchy::RingLengthError::Rows)
            throw std::invalid_argument(operation + ": start, size and owner need one entry per ring");
        if (lengths == hierarchy::RingLengthError::Vertices)
            throw std::invalid_argument(operation + ": x and y hold " + std::to_string(fields_[0].length)
                                        + " and " + std::to_string(fields_[1].length) + " vertices");
        if (fields_.size() == 6 && fields_[5].length != fields_[3].length)
            throw std::invalid_argument("project: one hole mark per ring");
        if (fields_[0].kind != fields_[1].kind ||
            (fields_[0].kind != ColumnKind::Int32 && fields_[0].kind != ColumnKind::Int64) ||
            fields_[2].kind != ColumnKind::Int64 || fields_[3].kind != ColumnKind::Int64 ||
            fields_[4].kind != ColumnKind::UInt32 ||
            (fields_.size() == 6 && fields_[5].kind != ColumnKind::UInt8))
            throw std::invalid_argument("invalid placement column type");
        for (const auto& field : fields_)
            if (field.length && field.stride != 1) throw std::invalid_argument("column is not contiguous");
    }
    bool wide() const { return fields_[0].kind == ColumnKind::Int64; }
    template<class T>
    hierarchy::LayerRings<T> rings() const {
        return {static_cast<const T*>(fields_[0].data), static_cast<const T*>(fields_[1].data),
                static_cast<const int64_t*>(fields_[2].data), static_cast<const int64_t*>(fields_[3].data),
                static_cast<const uint32_t*>(fields_[4].data),
                fields_.size() == 6 ? static_cast<const uint8_t*>(fields_[5].data) : nullptr,
                fields_[3].length, fields_[0].length};
    }
    TypedSpan frame_cells(const PlacementTree& tree) const {
        return own(wide() ? hierarchy::cells_resolved_in_own_frame(tree, rings<int64_t>())
                          : hierarchy::cells_resolved_in_own_frame(tree, rings<int32_t>()));
    }
private:
    std::vector<CheckedView> fields_;
};

class Projection {
    template<class T> using Expansion = hierarchy::LayerExpansion<T>;
public:
    Projection(const PlacementTree& tree, const RingColumns& columns,
               const hierarchy::WindowSet* windows, int threads) {
        if (columns.wide()) plan_ = std::make_unique<Expansion<int64_t>>(tree, columns.rings<int64_t>(), windows, threads);
        else plan_ = std::make_unique<Expansion<int32_t>>(tree, columns.rings<int32_t>(), windows, threads);
    }
    uint64_t rows() const { return std::visit([](const auto& p) { return p->ring_total(); }, plan_); }
    uint64_t vertices() const { return std::visit([](const auto& p) { return p->vertex_total(); }, plan_); }
    uint64_t total() const { return std::visit([](const auto& p) { return p->unwindowed_ring_total(); }, plan_); }
    double extent() const { return std::visit([](const auto& p) { return p->extent_bound(); }, plan_); }
    void fill(void* x, void* y, int64_t* sizes, int64_t* source, int threads) const {
        if (plan_.index() == 1)
            std::get<1>(plan_)->fill(static_cast<int64_t*>(x), static_cast<int64_t*>(y), sizes, source, threads);
        else
            std::get<0>(plan_)->fill(static_cast<int32_t*>(x), static_cast<int32_t*>(y), sizes, source, threads);
    }
private:
    // unique_ptr keeps the plan stationary while its constructor indexes the tree.
    std::variant<std::unique_ptr<Expansion<int32_t>>, std::unique_ptr<Expansion<int64_t>>> plan_;
};
} // namespace davinci::port::layout
