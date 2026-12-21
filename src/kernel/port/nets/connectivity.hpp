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

#include "port/connectivity/session.hpp"

namespace davinci::port::p5 { struct NameRule; }

struct _object;

namespace davinci::port::nets {

// The session keeps the canonical registrations, declarations, and current generation.
class ConnectivityState : public connectivity::ConnectivitySession {
    using Rules = std::vector<p5::NameRule>;
    std::shared_ptr<Rules> implicit_, explicit_;
public:
    void clear();
    std::shared_ptr<Rules> rules(bool implicit) const noexcept { return implicit ? implicit_ : explicit_; }
    enum class Base { None, Previous, Current };
    static Base extension_base(bool named, bool deep, bool extracted) noexcept;
    static bool same_prefix(_object* const* previous, size_t length,
                            _object* const* current, size_t available) noexcept;
    // A join runs only for declarations that have labels or texts to join.
    static bool joins(bool declared, bool joinable) noexcept { return declared && joinable; }
    // The first remap is kept as it is; a later one is composed with it by a gather.
    enum class Compose { Keep, Gather };
    static Compose compose(bool prior) noexcept { return prior ? Compose::Gather : Compose::Keep; }
    static bool any_deep(const uint8_t* preferences, size_t count) noexcept;
    static hierarchy::TypedSpan row_indices(int64_t count);

    static std::vector<std::pair<uint32_t, uint32_t>> links(
        const std::vector<connectivity::Link>& pairs, size_t layers);

    // Layer slices share a single admitted allocation, including empty layers.
    static std::vector<hierarchy::TypedSpan> partition(
        const hierarchy::TypedSpan& labels, const std::vector<int64_t>& lengths);
    static hierarchy::TypedSpan copy_labels(const hierarchy::TypedSpan& labels,
                                            int64_t first, int64_t count);
};

} // namespace davinci::port::nets
