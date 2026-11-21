/*
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */
#include "io/route_select.hpp"
#include "hierarchy/layout_database.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace davinci::io {
namespace {
// Bounded part/whole, zero for no work; scalar inputs/output, O(1).
double share(double part, double whole) {
    return whole ? std::clamp(part / whole, 0.0, 1.0) : 0.0;
}
// Round finite non-negative byte estimates upward, saturating on overflow;
// reject invalid intermediate costs before integer conversion. O(1).
uint64_t bytes(double value) {
    if (!std::isfinite(value) || value < 0)
        throw std::invalid_argument("route byte estimate must be finite and non-negative");
    if (value >= static_cast<double>(UINT64_MAX)) return UINT64_MAX;
    return static_cast<uint64_t>(std::ceil(value));
}
// Reusable fraction from classes or native measured curve; preserve ordinary
// arithmetic order, scaling on sum overflow or fractional underflow. O(rows + curve).
double isolation(const LayerRouteMetrics& m, int64_t reach, RouteInputs inputs,
                 const NeighbourResult* n) {
    const double reusable = std::max(0.0, 1 - m.single_share - m.sprawling_share);
    if (inputs == RouteInputs::Probe) {
        double weight = 0, penalty = 0;
        double scale = 0;
        for (const auto& row : m.class_work) {
            scale = std::max(scale, row.work);
            weight += row.work;
        }
        if (!scale) return reusable;
        // Accumulate in the established order and detect products losing normal precision.
        const auto accumulate = [&](bool scaled) {
            bool tiny = false;
            penalty = 0;
            if (scaled) weight = 0;
            for (const auto& row : m.class_work) {
                const double sizing = row.extent ? row.extent / (row.extent + 2.0 * reach)
                                                : static_cast<double>(reach == 0);
                const double confidence = 1 - std::min(1.0, row.chip_share) *
                    (1 - std::clamp(row.fill, 0.0, 1.0));
                const double work = scaled ? row.work / scale : row.work;
                const double sized = work * sizing, contribution = sized * confidence;
                tiny |= (work > 0 && sizing > 0 && sized < std::numeric_limits<double>::min()) ||
                    (sized > 0 && confidence > 0 && contribution < std::numeric_limits<double>::min());
                if (scaled) weight += work;
                penalty += contribution;
            }
            return tiny || (reusable > 0 && penalty > 0 &&
                            reusable * penalty < std::numeric_limits<double>::min());
        };
        bool scaled = !std::isfinite(weight);
        if (accumulate(scaled) && !scaled) {
            scaled = true;
            accumulate(true);
        }
        // Multiplication before division preserves ordinary byte rounding.
        return scaled ? reusable * std::clamp(penalty / weight, 0.0, 1.0)
                      : reusable * penalty / weight;
    }
    if (inputs != RouteInputs::ProbeNeighbourChecks)
        throw std::invalid_argument("route inputs must be probe or probe_neighbour_checks");
    if (!n) throw std::invalid_argument("neighbour mode requires an isolation curve");
    const auto& reaches = n->reaches;
    if (reaches.empty() || reaches.front() < 0 || reach > reaches.back() ||
        !std::is_sorted(reaches.begin(), reaches.end()) ||
        std::adjacent_find(reaches.begin(), reaches.end()) != reaches.end())
        throw std::invalid_argument("isolation curve must be sorted and cover reach");
    auto found = std::find(n->keys.begin(), n->keys.end(), m.key);
    if (found == n->keys.end()) throw std::invalid_argument("isolation curve lacks layer key");
    const size_t row = static_cast<size_t>(found - n->keys.begin());
    const size_t index = row * reaches.size() +
        static_cast<size_t>(std::lower_bound(reaches.begin(), reaches.end(), reach) - reaches.begin());
    if (n->iso_flat_polygons.size() != n->keys.size() * reaches.size() ||
        (!n->unit_saving.empty() && n->unit_saving.size() != n->iso_flat_polygons.size()))
        throw std::invalid_argument("isolation curve has inconsistent columns");
    double fraction = share(n->iso_flat_polygons[index], m.flat_polygons);
    if (!n->unit_saving.empty()) fraction = std::min(fraction,
        share(n->unit_saving[index], m.flat_polygons));
    return std::min(fraction, reusable);
}
// Reject invalid model coefficients and synthetic metric fractions; O(rows).
void validate(const LayerRouteMetrics& m, const RouteCosts& c) {
    for (double value : {c.flat_seconds_per_work, c.hier_seconds_per_point,
         c.hier_seconds_per_cell, c.hier_fixed_seconds, c.flat_bytes_per_point,
         c.flat_bytes_per_polygon, c.stored_bytes_per_point,
         c.stored_bytes_per_polygon, c.audit_bytes_per_placement, c.alpha}) {
        if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument("route coefficients must be finite and non-negative");
    }
    for (double value : {m.single_share, m.sprawling_share}) {
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument("route shares must be finite fractions");
    }
    for (const auto& row : m.class_work) {
        for (double value : {row.work, row.extent, row.fill, row.chip_share}) {
            if (!std::isfinite(value) || value < 0)
                throw std::invalid_argument("route class values must be finite and non-negative");
        }
    }
}
} // namespace

// From layer metrics/reach/budget/costs, return both predictions and route;
// saturate final byte counts independently, retaining overflow for admission.
// Non-finite computed costs throw invalid_argument; no such route is admitted.
// O(class rows + curve entries) time and O(1) temporary memory.
RouteChoice choose_route(const LayerRouteMetrics& m, int64_t reach, uint64_t budget,
                         const RouteCosts& c, RouteInputs inputs, const NeighbourResult* n) {
    if (reach < 0) throw std::invalid_argument("reach must be non-negative");
    validate(m, c);
    const double residual = 1 - isolation(m, reach, inputs, n);
    const double points = static_cast<double>(m.flat_points);
    const double residual_points = residual * points;
    RouteChoice out;
    const double flat_bytes = c.flat_bytes_per_point * points +
        c.flat_bytes_per_polygon * m.flat_polygons;
    out.flat_bytes = bytes(flat_bytes);
    out.flat_seconds = c.flat_seconds_per_work * points * std::log2(std::max(2.0, points));
    out.hier_seconds = c.hier_fixed_seconds + c.hier_seconds_per_point *
        std::max(static_cast<double>(m.stored_points), c.alpha * residual_points) +
        c.hier_seconds_per_cell * m.audit_placements + c.flat_seconds_per_work *
        residual_points * std::log2(std::max(2.0, residual_points));
    const double hier_bytes = c.stored_bytes_per_point * m.stored_points +
        c.stored_bytes_per_polygon * m.stored_polygons +
        c.audit_bytes_per_placement * m.audit_placements + residual * flat_bytes;
    out.hier_bytes = bytes(hier_bytes);
    if (!std::isfinite(out.flat_seconds) || !std::isfinite(out.hier_seconds))
        throw std::invalid_argument("route time estimate must be finite");
    // Compare against the exact budget, rather than its rounded double value.
    const bool flat_fits = static_cast<long double>(flat_bytes) <= budget;
    const bool hier_fits = static_cast<long double>(hier_bytes) <= budget;
    if (flat_fits != hier_fits) out.hierarchical = hier_fits;
    else if (flat_fits) out.hierarchical =
        std::tie(out.hier_seconds, out.hier_bytes) < std::tie(out.flat_seconds, out.flat_bytes);
    else out.hierarchical =
        std::tie(out.hier_bytes, out.hier_seconds) < std::tie(out.flat_bytes, out.flat_seconds);
    return out;
}

// Hash the packed key and signed decimal seed; return the hierarchy bit.
// O(seed length) time and temporary memory, independent of engine geometry.
bool fuzz_route(uint32_t key, const std::string& seed) {
    // Canonicalize arbitrary-width signed decimal seeds without narrowing.
    size_t start = !seed.empty() && (seed[0] == '-' || seed[0] == '+') ? 1 : 0;
    if (start == seed.size() || seed.empty()) throw std::invalid_argument("invalid fuzz seed");
    for (size_t i = start; i < seed.size(); ++i)
        if (seed[i] < '0' || seed[i] > '9') throw std::invalid_argument("invalid fuzz seed");
    start = seed.find_first_not_of('0', start);
    std::string canonical = start == std::string::npos ? "0" :
        (seed[0] == '-' ? "-" : "") + seed.substr(start);
    const std::string token = std::to_string(key) + ":" + canonical;
    std::vector<uint8_t> data(token.begin(), token.end());
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
    data.push_back(0x80);
    while (data.size() % 64 != 56) data.push_back(0);
    for (int shift = 56; shift >= 0; shift -= 8) data.push_back(static_cast<uint8_t>(bits >> shift));
    constexpr uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::array<uint32_t,8> h = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    for (size_t block = 0; block < data.size(); block += 64) {
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            const size_t j = block + 4 * i;
            w[i] = uint32_t(data[j]) << 24 | uint32_t(data[j+1]) << 16 |
                uint32_t(data[j+2]) << 8 | uint32_t(data[j+3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i-15],7) ^ std::rotr(w[i-15],18) ^ (w[i-15] >> 3);
            const uint32_t s1 = std::rotr(w[i-2],17) ^ std::rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        auto [a,b,c,d,e,f,g,v] = h;
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = std::rotr(e,6) ^ std::rotr(e,11) ^ std::rotr(e,25);
            const uint32_t t1 = v + s1 + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t s0 = std::rotr(a,2) ^ std::rotr(a,13) ^ std::rotr(a,22);
            const uint32_t t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            v=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=v;
    }
    return ((h[0] >> 24) & 1) != 0;
}

// Read native counts/profile once and store layer metrics; no Python inputs.
// O(profile cost + (tallies + layer-cell rows) log layers) time; O(tallies + rows) memory.
void RouteSelector::prepare(const hierarchy::LayoutDatabase& db,
                            const hierarchy::ProfileTreeView& tree) {
    const auto& mult = tree.multiplicity();
    const auto totals = db.layer_count_totals(mult.data(), mult.size());
    if (totals.overflow) throw std::invalid_argument("overflowed layer totals cannot be costed");
    hierarchy::HierProfileOptions options;
    options.fill_min = 0.05; options.large_share = 0.1;
    const auto profile = hierarchy::hierarchy_profile(db, tree, options);
    std::map<uint32_t, LayerRouteMetrics> metrics;
    std::unordered_map<uint64_t, uint64_t> own;
    for (uint32_t cell = 0; cell < db.cells().size(); ++cell) {
        for (const auto& tally : db.cells()[cell].local_layer_tallies) {
            if (!tally.polygons) continue;
            own[(uint64_t(cell) << 32) | tally.key] = tally.polygons;
            auto& m = metrics[tally.key];
            if (__builtin_add_overflow(m.audit_placements, mult[cell], &m.audit_placements))
                throw std::invalid_argument("overflowed placement keys cannot be costed");
        }
    }
    for (size_t i = 0; i < totals.keys.size(); ++i) {
        auto& m = metrics[totals.keys[i]];
        m.key = totals.keys[i];
        m.stored_polygons = totals.stored_polygons[i]; m.stored_points = totals.stored_points[i];
        m.flat_polygons = totals.flat_polygons[i]; m.flat_points = totals.flat_points[i];
        m.cells = totals.cells[i];
        m.single_share = share(totals.single_flat_polygons[i], m.flat_polygons);
    }
    for (size_t i = 0; i < profile.keys.size(); ++i) {
        auto& m = metrics.at(profile.keys[i]);
        double sprawling = 0;
        for (size_t j = profile.lc_offsets[i]; j < profile.lc_offsets[i+1]; ++j) {
            const uint32_t cell = profile.lc_cell[j];
            const auto found = own.find((uint64_t(cell) << 32) | m.key);
            const double work = found == own.end() ? 0 :
                static_cast<double>(found->second) * mult[cell];
            const auto kind = static_cast<hierarchy::CellLayerClass>(profile.lc_class[j]);
            if (kind == hierarchy::CellLayerClass::Sprawling) sprawling += work;
            else if (kind != hierarchy::CellLayerClass::ChildrenOnly) {
                const double dx = static_cast<double>(profile.lc_sub_box[4*j+2]) -
                                  static_cast<double>(profile.lc_sub_box[4*j]);
                const double dy = static_cast<double>(profile.lc_sub_box[4*j+3]) -
                                  static_cast<double>(profile.lc_sub_box[4*j+1]);
                m.class_work.push_back({work, std::max(0.0, std::min(dx,dy)),
                    profile.lc_fill[j], profile.lc_chip_share[j]});
            }
        }
        m.sprawling_share = share(sprawling, m.flat_polygons);
    }
    m_metrics.swap(metrics);
    m_ready = true;
    ++m_counts.profiles;
}

// Decide from native handles and scalar settings; return bool and count it.
// Missing or absent probe keys use the constants gate and count the fallback.
// First probe pays prepare; cached probe O(class rows), fuzz O(seed length).
bool RouteSelector::gate(const hierarchy::LayoutDatabase& db,
    const hierarchy::ProfileTreeView& tree, uint32_t key, uint64_t stored, uint64_t flat,
    const std::string& mode, const std::string& seed, uint64_t budget, bool has_key) {
    const bool constants = flat >= 250000 && static_cast<__uint128_t>(flat) >=
        static_cast<__uint128_t>(3) * stored;
    if (mode == "constants") return constants;
    bool hier;
    if (mode == "fuzz") hier = fuzz_route(key, seed);
    else {
        if (mode != "probe" && mode != "probe_neighbour_checks")
            throw std::invalid_argument("invalid route mode");
        if (!m_ready) prepare(db, tree);
        const auto found = has_key ? m_metrics.find(key) : m_metrics.end();
        if (found == m_metrics.end()) {
            ++m_counts.fallback_unknown_key;
            if (constants) ++m_counts.hier; else ++m_counts.flat;
            return constants;
        }
        const NeighbourResult* neighbour = nullptr;
        if (mode == "probe_neighbour_checks") {
            auto n = m_neighbours.find(key);
            if (n == m_neighbours.end()) {
                hierarchy::HierProfileOptions options;
                options.fill_min = 0.05; options.large_share = 0.1; options.reaches = {0};
                auto result = hierarchy::neighbour_checks(db, tree, {key}, options);
                n = m_neighbours.emplace(key, std::move(result)).first;
                ++m_counts.neighbours;
            }
            neighbour = &n->second;
        }
        hier = choose_route(found->second, 0, budget, RouteCosts{},
            neighbour ? RouteInputs::ProbeNeighbourChecks : RouteInputs::Probe, neighbour).hierarchical;
    }
    if (hier) ++m_counts.hier; else ++m_counts.flat;
    return hier;
}
} // namespace davinci::io
