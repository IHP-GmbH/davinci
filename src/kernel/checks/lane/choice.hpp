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

// Internal selection records. Device handles stay in the driver; choices and measurements
// use stable identities so a later process can open only its cached winner.
#pragma once
#include "checks/lane/lane.hpp"
#include "checks/lane/payback.hpp"

namespace davinci::checks::lane {
// Child atfork hook: abandon inherited CPU-cache container without touching its nodes. O(1).
void reset_cpu_cache_after_fork();

struct DeviceIdentity {
    int platform_index = 0, device_index = 0;
    std::string platform, name, driver, pci, platform_version, build_options;
    bool gpu = false, cpu = false, fp64 = false, int64 = false;
    // Stable cache identity; indices disambiguate devices that publish no PCI address. O(text).
    std::string key() const;
};
struct OperationChoice {
    int chosen = -1;
    std::string report;
    std::vector<std::size_t> rejected;  // measured inexact/declined devices cannot be forced later
    std::vector<OperationCost> costs;
    std::vector<DeviceIdentity> identities;
};
// Read verified measurements without loading or enumerating a driver. O(cache bytes).
OperationChoice cached_operation(Op op, const std::string& source, const std::string& directory,
                                 int threads, const std::string& selector);
// Match any complete index/PCI token or name substring. Empty selector matches all. O(tokens * text).
bool selector_matches(const std::string& selector, const DeviceIdentity& device);
// Choose within candidates, using a callback that activates a private trial before measurement.
// Only test mode bypasses calibration. An explicit device waives the speed gate, never exactness.
// Otherwise warm + best of two at two sizes and a marker-heavy space point, verify
// exact answers and cache under
// an interprocess lock. Run admission uses the fitted crossover and start-up cost.
// The callback must leave its trial alive until replaced or the caller finishes. O(calibration).
OperationChoice choose_operation(Op op, const std::vector<DeviceIdentity>& candidates,
                                 const std::string& source, const std::string& directory,
                                 int threads, bool forced, bool test_mode,
                                 const std::function<bool(std::size_t, std::string&)>& activate,
                                 const std::function<double(std::size_t)>& startup = {});
}  // namespace davinci::checks::lane
