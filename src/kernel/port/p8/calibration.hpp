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
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace davinci::port::p8 {
// Hexadecimal strings preserve the interface's unbounded integer arithmetic.
std::vector<std::string> calibration_widths(const std::string& cap);
std::vector<std::vector<size_t>> calibration_orders(size_t count);
std::string calibration_median(const std::vector<std::string>& values);
std::string calibration_select(const std::vector<std::string>& widths,
    const std::vector<std::string>& times, const std::string& bytes,
    bool durable, const std::string& rate, const std::string& tolerance);
std::string calibration_availability(const std::vector<std::string>& counts);
std::string calibration_cap(const std::string& available, const std::string& threads,
    const std::string& runtime);
std::string calibration_required(const std::string& bytes, const std::string& reserve);
std::string calibration_rate(const std::string& bytes, const std::string& write_ns,
    const std::string& sync_ns);
using FormatProbe = int (*)(void*, int64_t, int64_t, int64_t*, uint64_t*);
struct FormatMeasurements {
    std::vector<int64_t> widths;
    std::vector<std::vector<int64_t>> samples;
    std::vector<int64_t> medians;
    uint64_t bytes = 0;
    bool ok = false;
};
// Reuse the installed native formatter through its existing interface; no
// second formatter or hard dependency between the two extensions is needed.
FormatMeasurements calibration_measure(const std::vector<int64_t>& widths,
    int64_t items, FormatProbe probe, void* context);
}
