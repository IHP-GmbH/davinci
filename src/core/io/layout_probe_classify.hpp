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

#include <cstddef>
#include <cstdint>
#include <vector>

// FLAT, HIER OR NOT YET KNOWN: each layer's form decided from the open's
// counts alone, before a single shape is read.
//
// A hierarchical form pays when the layer's geometry is reused -- when the
// flat count (every placement of every cell expanded) is much larger than
// the stored count (each cell once). The counts give that ratio exactly,
// from the multiplicities, without expanding anything. What the counts
// cannot see is whether the stored shapes ABUT across cell borders (a layer
// drawn in tiles that meet), which decides whether the hierarchical rows
// are each a whole merged polygon; that stays with the merge audit, which
// runs on the layer once it is read.
//
// The thresholds are inputs: the planner computes them per run from its
// calibrated costs and the machine (see ClassifierThresholds). Defaults are
// not given here on purpose -- a constant would be a guess presented as a
// fact.

namespace davinci::io {

enum class LayerForm : uint8_t {
    Flat = 0,          // expand: hierarchy costs more than it saves
    Hier = 1,          // keep the hierarchy (abutment still audited)
    Undetermined = 2,  // the counts cannot decide; plan for both
};

// Why a layer got its form, one reason per layer -- the first rule that
// decided it, in the order the rules are applied.
enum class LayerFormReason : uint8_t {
    Preconditions = 0,  // flat: more than one top or a non-orthogonal
                        // placement -- the hierarchical routes refuse those
    Empty = 1,          // flat: nothing under the top
    SmallFlat = 2,      // flat: the expanded layer is small
    LowReuse = 3,       // flat: repetition below r_min
    TopCell = 4,        // flat: the layer lives in cells placed once
    StrongReuse = 5,    // hier: repetition at or above r_strong
    ReuseAndSize = 6,   // hier: repetition >= r_hier and flat too large
    Between = 7,        // undetermined
};

// The classifier's per-run thresholds. Computed by the planner's cost model;
// see the header of this file.
struct ClassifierThresholds {
    // Reuse (flat / stored) below which a layer is expanded, at or above
    // which (with size) it stays hierarchical, at or above which it stays
    // hierarchical whatever its size.
    double r_min = 0.0;
    double r_hier = 0.0;
    double r_strong = 0.0;
    // A layer whose flat points are at most this is expanded: done before
    // a hierarchical route has started. 0 disables the rule.
    uint64_t f_small_points = 0;
    // The same floor on flat POLYGONS instead of points (0 = not used);
    // either floor may refuse.
    uint64_t f_small_polygons = 0;
    // The flat form's bytes above which it is a memory problem.
    uint64_t m_flat_bytes = 0;
    // A layer with at least 1 - eps of its flat polygons in cells placed
    // once lives in the top: nothing to share.
    double top_share_eps = 0.0;
    // Measure reuse on polygons (true) or on points (false).
    bool reuse_on_polygons = false;
    // Bytes of a flat layer: per point and per polygon.
    double bytes_per_point = 8.0;
    double bytes_per_polygon = 24.0;
};

// One layer's counts, as LayoutDatabase::layer_count_totals gives them.
struct LayerCountsRow {
    uint64_t stored_polygons = 0;
    uint64_t stored_points = 0;
    uint64_t flat_polygons = 0;
    uint64_t flat_points = 0;
    uint64_t single_flat_polygons = 0;
};

// The decision for one layer, with the numbers it was taken on.
struct LayerFormDecision {
    LayerForm form = LayerForm::Undetermined;
    LayerFormReason reason = LayerFormReason::Between;
    double reuse = 0.0;        // flat / stored, on the basis chosen
    double top_share = 0.0;    // single_flat_polygons / flat_polygons
    double flat_bytes = 0.0;   // the flat form's size by the byte model
};

// Decide every layer's form. `hierarchy_usable` is false when the layout's
// placements cannot be taken hierarchically at all (several tops, a
// non-orthogonal placement): every layer is then flat for that reason.
// Rules in order, the first that applies decides:
//   empty, small flat, low reuse, top cell -> Flat;
//   strong reuse, reuse and size -> Hier;
//   otherwise Undetermined.
// O(layers).
[[nodiscard]] std::vector<LayerFormDecision> classify_layers(
    const std::vector<LayerCountsRow>& layers,
    const ClassifierThresholds& thresholds,
    bool hierarchy_usable);

[[nodiscard]] const char* layer_form_name(LayerForm form) noexcept;
[[nodiscard]] const char* layer_form_reason_name(LayerFormReason reason) noexcept;

} // namespace davinci::io
