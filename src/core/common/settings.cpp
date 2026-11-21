/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "common/settings.hpp"

#include <cstddef>

namespace davinci::common {

namespace {
// Set once from Python before a run starts and read-only thereafter, so no
// lock is needed on the read path.
std::string g_temp_dir;

// One policy per finding, indexed by the enum. Warn by default: a
// finding the user never hears about is one they discover by diffing
// against another tool, which is the expensive way to learn it.
Policy g_policy[static_cast<size_t>(Finding::Count)] = {
    Policy::Warn, Policy::Warn, Policy::Warn, Policy::Warn};
} // namespace

const std::string& temp_dir() { return g_temp_dir; }

void set_temp_dir(std::string path) { g_temp_dir = std::move(path); }

Policy policy(Finding finding) {
    const auto i = static_cast<size_t>(finding);
    if (i >= static_cast<size_t>(Finding::Count)) return Policy::Warn;
    return g_policy[i];
}

// set_policy(Finding, Policy) removed: no caller. It set the same
// global as set_finding_policy below by a different route -- and
// without that one's check on the POLICY value, so the two were
// already not the same function.

void set_finding_policy(int finding, int how) {
    if (finding < 0 || finding >= static_cast<int>(Finding::Count)) return;
    if (how < static_cast<int>(Policy::Ignore) ||
        how > static_cast<int>(Policy::Error)) return;
    g_policy[static_cast<size_t>(finding)] = static_cast<Policy>(how);
}

const char* finding_name(Finding finding) {
    switch (finding) {
        case Finding::ZeroWidthPath:  return "zero_width_path";
        case Finding::DegenerateRing: return "degenerate_ring";
        case Finding::CollinearRing:  return "collinear_ring";
        case Finding::MalformedXy:    return "malformed_xy";
        case Finding::Count:          break;
    }
    return "unknown";
}

} // namespace davinci::common
