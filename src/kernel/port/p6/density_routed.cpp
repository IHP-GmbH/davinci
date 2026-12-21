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

#include "port/p6/density_routed.hpp"

#include "api/polygon_set.hpp"
#include "checks/lane/lane.hpp"
#include "machine/column_ops.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <string>

namespace davinci::port::p6 {

namespace {

std::atomic<std::uint64_t> routed_scans{0};
std::atomic<std::uint64_t> device_scans{0};
std::atomic<std::uint64_t> declined_scans{0};

// The window scan's own domain (bridge/window_area.cpp): offsets and extents inside +-2^45, at
// most 2^28 windows. Mirrored so a plan is made only where that scan answers too.
constexpr std::int64_t kOffsetLimit = std::int64_t{1} << 45;
constexpr std::int64_t kMostWindows = std::int64_t{1} << 28;

bool within(__int128 v) { return v > -kOffsetLimit && v < kOffsetLimit; }

// Whether DAVINCI_DENSITY_WINDOWS_HOST asks for the router's CPU form too. O(1).
bool host_form_named() {
    const char* given = std::getenv("DAVINCI_DENSITY_WINDOWS_HOST");
    return given != nullptr && std::strcmp(given, "1") == 0;
}

// The fewest cells the nets' lane sums: DAVINCI_LANE_DENSITY_MIN_CELLS (tests only), else 1 --
// an exact device path is taken wherever the lane is open. O(1).
std::int64_t lane_min_cells() {
    const char* given = std::getenv("DAVINCI_LANE_DENSITY_MIN_CELLS");
    if (given == nullptr || *given == '\0') return 1;
    char* end = nullptr;
    const long long value = std::strtoll(given, &end, 10);
    return end != nullptr && *end == '\0' && value > 0 ? static_cast<std::int64_t>(value) : 1;
}

// Whether every edge of every path `skip` does not flag is horizontal or vertical. O(vertices).
bool rectilinear(api::PolygonSet& set, const std::vector<std::uint8_t>* skip) {
    const auto& paths = set.get_data().paths;
    if (skip && skip->size() != paths.size()) return false;
    bool sloped = false;
    const auto count = static_cast<std::int64_t>(paths.size());
#pragma omp parallel for schedule(dynamic, 256) reduction(|| : sloped)
    for (std::int64_t k = 0; k < count; ++k) {
        if (skip && (*skip)[static_cast<std::size_t>(k)]) continue;
        const auto& path = paths[static_cast<std::size_t>(k)];
        for (std::size_t e = 0; e < path.size(); ++e) {
            const auto& a = path[e];
            const auto& b = path[(e + 1) % path.size()];
            if (a.x != b.x && a.y != b.y) {
                sloped = true;
                break;
            }
        }
    }
    return !sloped;
}

}  // namespace

bool cell_plan(const bridge::WindowGrid& g, CellPlan& plan) {
    if (g.nx < 1 || g.ny < 1 || g.px <= 0 || g.py <= 0 || g.sw < g.px || g.sh < g.py) return false;
    if (g.nx > kMostWindows / g.ny) return false;
    if (!within(g.sw) || !within(g.sh) || !within(static_cast<__int128>(g.nx) * g.px + g.sw) ||
        !within(static_cast<__int128>(g.ny) * g.py + g.sh) || !within(g.ox) || !within(g.oy)) {
        return false;
    }
    const std::int64_t cx = std::gcd(g.px, g.sw), cy = std::gcd(g.py, g.sh);
    const std::int64_t kw = g.sw / cx, kh = g.sh / cy, sx = g.px / cx, sy = g.py / cy;
    if (kw == 1 && kh == 1) return false;  // every window is one cell: nothing to sum
    const __int128 nxc = static_cast<__int128>(g.nx - 1) * sx + kw;
    const __int128 nyc = static_cast<__int128>(g.ny - 1) * sy + kh;
    const __int128 windows = static_cast<__int128>(g.nx) * g.ny;
    if (nxc > kMostWindows || nyc > kMostWindows || nxc * nyc > 4 * windows + 64) return false;
    plan.cells = bridge::WindowGrid{g.ox, g.oy, static_cast<std::int64_t>(nxc), static_cast<std::int64_t>(nyc),
                                    cx, cy, cx, cy};
    plan.spec.rows = static_cast<std::int64_t>(nxc);
    plan.spec.cols = static_cast<std::int64_t>(nyc);
    plan.spec.window_rows = kw;
    plan.spec.window_cols = kh;
    plan.spec.step_rows = sx;
    plan.spec.step_cols = sy;
    return plan.spec.out_rows() == g.nx && plan.spec.out_cols() == g.ny;
}

bool cells_bounded(const std::vector<std::int64_t>& cells) {
    __int128 total = 0;
    for (const std::int64_t value : cells) {
        total += value < 0 ? -static_cast<__int128>(value) : static_cast<__int128>(value);
        if (total > std::numeric_limits<std::int64_t>::max()) return false;
    }
    return true;
}

bool routed_window_twice_areas(api::PolygonSet& set, const bridge::WindowGrid& grid,
                               std::vector<std::int64_t>& twice_area, const std::vector<std::uint8_t>* skip) {
    // the nets' lane, open in this process and free (never opened or waited for here), and the
    // router a run installed; with neither, the CPU scan untouched -- a host-only run stops here
    bool lane = checks::lane::merge_lane_open();
    machine::math::Router* router = machine::math::active_router();
    if (!lane && router == nullptr) return false;
    const auto decline = [&twice_area] {
        twice_area.clear();
        declined_scans.fetch_add(1, std::memory_order_relaxed);
        return false;
    };
    CellPlan plan;
    if (!cell_plan(grid, plan)) return decline();
    const std::int64_t cells_count = plan.spec.rows * plan.spec.cols;
    lane = lane && cells_count >= lane_min_cells();
    // the router's measured choice for this many cells: a device, or (named) its CPU form
    const bool use_router = router != nullptr &&
        (&router->choose(machine::math::Op::WindowSum2D, cells_count) != &router->cpu() || host_form_named());
    if ((!lane && !use_router) || !rectilinear(set, skip)) return decline();
    std::vector<std::int64_t> cells;
    if (!bridge::window_twice_areas(set, plan.cells, cells, skip) || !cells_bounded(cells)) return decline();
    twice_area.assign(static_cast<std::size_t>(grid.nx * grid.ny), 0);
    std::string reason;
    if (lane && checks::lane::density_window_sums(plan.spec.rows, plan.spec.cols, cells.data(), plan.spec.window_rows,
                                                  plan.spec.window_cols, plan.spec.step_rows, plan.spec.step_cols,
                                                  twice_area.data(), reason)) {
        routed_scans.fetch_add(1, std::memory_order_relaxed);
        device_scans.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (!use_router) return decline();  // the lane busy or past its budgets: the CPU scan
    std::string ran_on;
    try {
        router->window_sum_2d(cells.data(), plan.spec, twice_area.data(), &ran_on);
    } catch (const std::exception&) {
        return decline();
    }
    routed_scans.fetch_add(1, std::memory_order_relaxed);
    if (ran_on != "cpu") device_scans.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::vector<std::uint64_t> routed_stats(bool reset) {
    if (reset) {
        return {routed_scans.exchange(0), device_scans.exchange(0), declined_scans.exchange(0)};
    }
    return {routed_scans.load(), device_scans.load(), declined_scans.load()};
}

}  // namespace davinci::port::p6
