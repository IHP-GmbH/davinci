/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include <clipper2/clipper.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace davinci::api::detail {

std::vector<int32_t> compute_component_roots(const Clipper2Lib::Paths64& paths);
std::vector<Clipper2Lib::Paths64> group_paths_by_component(const Clipper2Lib::Paths64& paths);
std::vector<Clipper2Lib::Paths64> group_paths_by_owner(
    const Clipper2Lib::Paths64& paths,
    const std::vector<int32_t>& owner_idx
);

} // namespace davinci::api::detail
