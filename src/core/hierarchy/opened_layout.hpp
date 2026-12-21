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

#include "hierarchy/layout_database.hpp"

namespace davinci::hierarchy {

// The design, its immutable placement buffers and their shared allocation pin.
class OpenedLayout : public std::enable_shared_from_this<OpenedLayout> {
public:
    explicit OpenedLayout(LayoutDatabase db) : database_(std::move(db)) {}
    LayoutDatabase& database() noexcept { return database_; }
    OwnerToken token() const {
        return OwnerToken(std::shared_ptr<const OwnerGeneration>(shared_from_this(), &owner_));
    }

private:
    LayoutDatabase database_;
    OwnerGeneration owner_{OwnerType::CoreLayout, 1};
};

// The filename is a hint. Sniff the magic first and return any diagnostic
// suffixes so the interface can format a path with its original text.
struct LayoutInput {
    io::LayoutFormat format;
    std::string warning, error;
    static LayoutInput inspect(const std::string& path);
    std::shared_ptr<OpenedLayout> open(const std::string& path) const;
};

} // namespace davinci::hierarchy
