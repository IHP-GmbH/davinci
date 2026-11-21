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

// Test-only observations and a condition-controlled clock, used by scratch source copies.
#pragma once
#include <chrono>
#include <filesystem>
#include <string>

namespace test_timing {
inline double seconds = 0;
inline bool force_lock_timeout = false;
inline std::string readiness_file;

// Work timings are supplied separately. Real time remains in use except for deadline tests.
inline std::chrono::steady_clock::time_point now() {
    using Clock = std::chrono::steady_clock;
    if (force_lock_timeout) {
        static auto tick = Clock::time_point{};
        tick += std::chrono::seconds(121);
        return tick;
    }
    if (!readiness_file.empty())
        return Clock::time_point{} + std::chrono::seconds(std::filesystem::exists(readiness_file) ? 2 : 0);
    return Clock::now();
}
} // namespace test_timing
