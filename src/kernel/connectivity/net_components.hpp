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

// FLAT NET EXTRACTION: which rings of a layer stack are electrically one net.
//
// The input is every connectivity layer's FLAT rings (one ring per placed
// copy of a stored shape) and the declared layer pairs that conduct. Two rings
// conduct when they share at least one point -- an edge crossing, a vertex on
// the other's outline, or one inside the other -- and they are on one layer
// (every layer conducts within itself) or on a declared pair. A net is a
// connected component of that relation over the whole stack.
//
// How it runs: each layer is PREPARED ONCE (ring boxes, a packed box tree, an
// edge index for every large ring); each declared pair is ONE parallel join
// of two prepared layers (the layer with more rings queries the other's tree);
// every touching pair found is united at once in a shared disjoint-set
// forest. A host join builds nothing per pair of layers or per touch (a
// device join still returns the pairs it leaves to the host). A layer is
// prepared just before its first join and released after its last; the
// cross joins run in stack order, each layer's self join right before its
// first cross join, so a chain stack (diffusion - contact - metal1 - ...)
// holds two layers' preparation at a time (about 54 B per ring), not the
// whole stack's: on the IHP deck's stack of a 29.9 M-ring test chip the
// preparation peaked at 0.32 GB, against 1.67 GB with every layer prepared.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace davinci::connectivity {

/// One layer's flat rings, read in place from the caller's buffers.
/// `x` / `y` hold `vertices` coordinates, int64 when `wide`, int32 otherwise;
/// `sizes` holds `rings` vertex counts that add up to `vertices`.
struct RingSpan {
    const void* x = nullptr;
    const void* y = nullptr;
    bool wide = false;
    const int64_t* sizes = nullptr;
    size_t rings = 0;
    uint64_t vertices = 0;
};

/// Rings with more vertices than this get an edge index when a layer is
/// prepared; below it a pair of rings is tested edge against edge.
constexpr uint64_t kIndexedRingVertices = 32;

/// What an extraction knows of a layer BEFORE its rings are read: its ring
/// count (every ring's position in the labels), its vertices and the vertices
/// of the rings an edge index would hold (`estimate_host_bytes`, the device
/// admission). `summarize` takes it from a span, O(rings).
struct LayerSummary {
    uint64_t rings = 0;
    uint64_t vertices = 0;
    uint64_t banded_edges = 0;  ///< vertices of the rings past kIndexedRingVertices
};
LayerSummary summarize(const RingSpan& span);

/// A stack read ON DEMAND. `acquire(ctx, k, out)` fills layer k's span and is
/// called just before the layer's first join; `release(ctx, k)` follows its
/// last join, so a chain stack (diffusion - contact - metal1 - ...) holds the
/// spans of two or three layers at a time instead of every layer's -- the deep
/// extraction's expanded copies, 10.9 GiB for the 26 layers of the IHP deck's
/// stack on basilisk, were held through all 52 joins. `summaries` (one per
/// layer, known upfront) fix the labels' positions and the join order; a span
/// acquired must hold exactly summaries[k].rings rings (std::invalid_argument).
/// `acquire` answers false when the layer cannot be read; the extraction then
/// throws std::runtime_error (the caller keeps why). Every span acquired is
/// released before the call returns, on an exception too. The device path
/// needs the whole stack at once: when the lane admits the stack (an estimate
/// from the summaries), every layer is acquired before it is uploaded.
struct LayerSource {
    void* ctx = nullptr;
    const LayerSummary* summaries = nullptr;
    size_t layers = 0;
    bool (*acquire)(void* ctx, uint32_t k, RingSpan* out) = nullptr;
    void (*release)(void* ctx, uint32_t k) = nullptr;
};

/// What one extraction did, for the caller's report. `exact_tests` and
/// `touching_pairs` depend on the thread schedule (a pair already joined
/// earlier in the same join is skipped, and a positive test may find two rings
/// another worker is joining at that moment); nets and the labels do not.
struct NetComponentStats {
    uint64_t box_candidates = 0;   ///< ring pairs whose boxes meet
    uint64_t exact_tests = 0;      ///< of them, tested exactly (not yet joined)
    uint64_t touching_pairs = 0;   ///< of them, sharing a point (each a union attempt)
    uint64_t indexed_rings = 0;    ///< rings given an edge index
    uint64_t index_entries = 0;    ///< edge slots over all those indexes
    uint64_t peak_prepared_bytes = 0;  ///< the most preparation held at once
    uint64_t nets = 0;             ///< nets over the stack
    uint64_t device_joins = 0;     ///< joins the device lane answered (the rest ran here)
    double device_stack_seconds = 0.0;  ///< preparing and uploading the stack for the device
    double device_join_seconds = 0.0;   ///< the device's joins, their transfers included
    double device_startup_seconds = 0.0;  ///< the lane's start-up this call paid (opening the device)
    double host_join_seconds = 0.0;     ///< everything else of the joins: host joins, unions, flattening
    double prepare_seconds = 0;    ///< wall time preparing layers (boxes, trees, edge indexes)
    double join_seconds = 0;       ///< wall time in the host's parallel searches and their unions
    double unite_seconds = 0;      ///< wall time flattening the forest after each join (serial)
};

/// The device lane's part in one extraction (checks/lane/lane.hpp, NetSession): with
/// `min_rings` > 0, a stack of at least that many rings, every coordinate inside +-2^29 and
/// a configured lane, each join runs on the device and the pairs it leaves undecided here;
/// the nets are the same either way. 0 keeps every join on the host.
struct NetLaneOptions {
    int64_t min_rings = 0;     ///< the smallest stack the device takes; 0: never
    int64_t budget_bytes = 0;  ///< host bytes the device session may pin
    /// The smallest join (rings of both sides) the device takes once it holds the stack; a
    /// smaller one runs on the host. The device's launches and its one wait cost a few
    /// milliseconds a join, more than such a join takes here (measured on a laptop GPU:
    /// 3,000-14,000-ring self joins of a captured 26-layer stack took 5-7 ms each there).
    int64_t min_join_rings = 16384;
    /// The host bytes the caller's own host path would hold instead of this work (a relation's
    /// CPU relation), which an automatic run's admission compares the device path with; -1
    /// (the default): the extraction's host join, estimated from the ring sizes.
    int64_t host_path_bytes = -1;
    /// Host bytes the caller holds for the device path beside the stack (a relation's int32
    /// columns), added to the device path's estimate.
    int64_t caller_device_bytes = 0;
};

/// Label every ring of the stack with its net.
///
/// Inputs: `layers`, the stack in registration order (ring i of layer k is
/// global ring `sum of earlier layers' rings + i`); `pairs`, the conducting
/// layer pairs -- `(k, k)` for a layer's own touches, `(a, b)` with a != b
/// for a declared connection (either order; duplicates allowed); `threads`,
/// the OpenMP team size, 0 for the runtime's default.
/// Output: `component[g]` for every global ring g = its net, dense from 0 and
/// numbered in the order of each net's smallest global ring, so equal labels
/// mean one net and the labelling does not depend on the order joins ran in.
/// `stats` is filled (`stats.nets` is the net count).
/// Refusals, each before the layer is read through a bad offset: total rings
/// >= 2^32 - 1 throws std::length_error; a coordinate beyond +-2^60 or a ring
/// above 2^32 / 8 vertices with an edge index throws std::overflow_error; a
/// negative size, or sizes that do not add up to the layer's vertex count,
/// std::invalid_argument; a layer index past the stack std::out_of_range.
/// Complexity: per join O(Q log T) box queries plus the
/// exact tests of the box candidates; an exact test of an m-vertex ring
/// against an n-vertex one costs O(m n) for small rings and O(m (1 + k)) with
/// k the indexed edges near each edge for a large ring.
/// `lane` (NetLaneOptions) lets the device lane answer the joins; the labels are
/// the same, and `stats.device_joins` counts the joins it answered (the
/// candidate and test counts then cover only the host's joins and the pairs the
/// device left to the host).
void net_components(const std::vector<RingSpan>& layers,
                    const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                    int threads, int64_t* component, NetComponentStats& stats,
                    const NetLaneOptions& lane = NetLaneOptions());

/// The same extraction over a stack read on demand (LayerSource): the labels,
/// the stats and the refusals are those of the span form over the same rings.
void net_components(const LayerSource& source,
                    const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                    int threads, int64_t* component, NetComponentStats& stats,
                    const NetLaneOptions& lane = NetLaneOptions());

/// THE RING PAIRS OF TWO LAYERS THAT SHARE A POINT, on the device lane: the extraction's one
/// cross join (`first` against `second`) run on its device path -- the same exact test as
/// every join here (closed outlines meet, or one ring holds the other's first vertex), the
/// pairs the device leaves undecided and the query rings it leaves whole finished on the host.
/// EVERY PAIR THE DEVICE DECIDED IS RE-DERIVED on the host with that test before the answer
/// counts; one it does not confirm rejects the answer (counted, warned once).
/// True with `pairs` = every meeting pair as (ring of `first`, ring of `second`), in each
/// layer's own ring numbering, in no particular order (a pair at most once from the device,
/// though callers should not rely on it); false with `pairs` empty when the device did not
/// answer -- `lane.min_rings` 0, fewer rings than `lane.min_rings` or `lane.min_join_rings` over
/// both layers, an empty layer, a coordinate outside the device's +-2^29 window, the lane not
/// configured or declining (admission, memory, a device failure) -- the caller then answers on
/// the CPU. A ring of size 0 meets nothing. Validates the sizes as `net_components` does (the
/// same exceptions). `stats` is filled as for one extraction of one device join.
/// O(vertices) host work for the stack plus the device's join and the host's re-derivation
/// (one exact test per device pair).
/// `classes` (optional) receives, per pair in `pairs`' order, HOW the two rings share a point
/// (the host's re-derivation already decides it): kOutlinesMeet, else kSecondHoldsFirst (the
/// `second` ring holds the `first` ring's first vertex) and/or kFirstHoldsSecond (the `first`
/// ring holds the `second` ring's first vertex) -- what a caller needs to tell, between
/// polygons of several rings, a point shared from a polygon lying in another's hole.
bool device_meeting_pairs(const RingSpan& first, const RingSpan& second, int threads, const NetLaneOptions& lane,
                          std::vector<std::pair<uint32_t, uint32_t>>& pairs, NetComponentStats& stats,
                          std::vector<uint8_t>* classes = nullptr);

/// The classes of a meeting ring pair (device_meeting_pairs' `classes`), as bits.
constexpr uint8_t kOutlinesMeet = 1, kSecondHoldsFirst = 2, kFirstHoldsSecond = 4;

/// Passes of the layers' preparation long enough for a thread team, since the process began
/// (one thread per 65,536 rings asked, checks::detail::kTeamGrain). Tests only.
uint64_t prepare_team_regions_count();

/// Connected components of an integer edge list using the net join's forest.
/// Labels are dense in smallest-member order, or smallest-member roots when
/// dense is false. In active_only mode isolated nodes get -1.
/// Validates every endpoint before entering the parallel union pass.
int64_t edge_components(size_t nodes, const int64_t* a, const int64_t* b,
                        size_t edges, int64_t offset_b, bool active_only,
                        bool dense, int threads, int64_t* labels);

}  // namespace davinci::connectivity
