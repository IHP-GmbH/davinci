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

#include "port/stream/columns.hpp"

namespace davinci::bridge {

// Validation and geometry consume the same words, including across a Python
// argument conversion or while the kernel runs without the interpreter lock.
class PredicateWords {
public:
    void assign(port::stream::StreamColumn source, bool pinned_readonly);
    port::stream::Result range(port::stream::Field field) const noexcept;
    port::stream::Result sizes(int64_t vertices) const noexcept;
    const int64_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return count_; }

private:
    static constexpr int64_t empty_ = 0;
    std::unique_ptr<int64_t[]> words_;
    const int64_t* data_ = &empty_;
    size_t count_ = 0;
    bool check_range_ = false;
    bool unsigned_ = false;
};

bool checked_ring_crosses(const PredicateWords& x, const PredicateWords& y);

void check_ring_pair_side(const PredicateWords& x, const PredicateWords& y,
                          const PredicateWords& sizes, bool receiver);

}  // namespace davinci::bridge
