/*
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */
#pragma once

#include "io/layout_probe_profile.hpp"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace davinci::io {

// Seconds/work and bytes/count; alpha floors stored-point keyed work.
// The historical per-cell coefficient now charges each carrying placement.
struct RouteCosts {
    double flat_seconds_per_work = 1e-8;
    double hier_seconds_per_point = 2.8e-7;
    double hier_seconds_per_cell = 2e-5;
    double hier_fixed_seconds = 0.1;
    double flat_bytes_per_point = 16;
    double flat_bytes_per_polygon = 144;
    double stored_bytes_per_point = 8;
    double stored_bytes_per_polygon = 24;
    double audit_bytes_per_placement = 110;
    double alpha = 0.4;
};
struct RouteClassWork {
    double work = 0, extent = 0, fill = 1, chip_share = 0;
};
struct LayerRouteMetrics {
    uint32_t key = 0;
    uint64_t stored_polygons = 0, stored_points = 0;
    uint64_t flat_polygons = 0, flat_points = 0, cells = 0;
    uint64_t audit_placements = 0; // K: own-layer carrying cells' multiplicities
    double single_share = 0, sprawling_share = 0;
    std::vector<RouteClassWork> class_work;
};
// Native neighbour profile; shares and curve validation stay in the engine.
using NeighbourResult = hierarchy::HierProfile;
enum class RouteInputs { Probe, ProbeNeighbourChecks };
struct RouteChoice {
    bool hierarchical = false;
    double flat_seconds = 0, hier_seconds = 0;
    uint64_t flat_bytes = 0, hier_bytes = 0;
};
struct RouteCounts {
    uint64_t flat = 0, hier = 0, profiles = 0, neighbours = 0;
    uint64_t fallback_unknown_key = 0;
};

// Price metrics at reach under budget; return both estimates and choice.
// O(class rows + neighbour curve size), O(1) temporary memory; rejects bad inputs.
[[nodiscard]] RouteChoice choose_route(const LayerRouteMetrics& metrics,
    int64_t reach_dbu, uint64_t budget_bytes, const RouteCosts& costs,
    RouteInputs inputs, const NeighbourResult* neighbour = nullptr);

// SHA-256 of decimal packed key ':' canonical integer seed, first-byte low bit.
// Returns true for hierarchy; O(seed length) time/memory, no engine reads.
[[nodiscard]] bool fuzz_route(uint32_t layer_key, const std::string& seed);

// One selector belongs to one layout/tree pair. Replacing the tree destroys
// its selector, so neither profiles nor neighbour results survive replacement.
class RouteSelector {
public:
    // From scalar gate parameters and native handles, return the route and
    // count it. Constants/fuzz: O(1)/O(seed); first probe: native profile cost
    // plus O((tallies + layer-cell rows) log layers); cached probe: O(class rows).
    // Missing or absent keys use constants in probe modes and count the fallback.
    [[nodiscard]] bool gate(const hierarchy::LayoutDatabase& database,
        const hierarchy::ProfileTreeView& tree, uint32_t key,
        uint64_t stored, uint64_t flat, const std::string& mode,
        const std::string& seed, uint64_t budget_bytes, bool has_key = true);
    // Return small counters at an explicit reporting boundary; O(1).
    [[nodiscard]] RouteCounts counts() const { return m_counts; }
private:
    // Build all metrics directly from native totals, local tallies and profile.
    // O(native profile cost + (tallies + layer-cell rows) log layers); no expansion.
    void prepare(const hierarchy::LayoutDatabase& database,
                 const hierarchy::ProfileTreeView& tree);
    bool m_ready = false;
    std::map<uint32_t, LayerRouteMetrics> m_metrics;
    std::map<uint32_t, NeighbourResult> m_neighbours;
    RouteCounts m_counts;
};
} // namespace davinci::io
