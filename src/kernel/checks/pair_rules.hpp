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

// THE PAIR RULES OF THE DISTANCE CHECKS -- the one seam between the check pipeline and
// the rules that decide a single edge pair.
//
// The pipeline (pipeline.cpp, distance_checks.cpp) finds the candidate pairs, offers
// the shielding edges and assembles the answer; it asks exactly two questions of the
// rules, both declared here and nowhere else:
//   1. PairRules::find_marker -- does this edge pair violate the check, and which part
//      of each edge is reported?
//   2. shields_marker -- does this edge hide that reported pair?
// The contracts below are written in the terms of the distance specification, whose
// sections are cited as "spec s.N".
//
// ONE implementation file defines everything declared here: it is the only source that
// knows how a pair is decided, and it may be replaced by another implementation of
// this header without touching any other file. Nothing else may include or call into it
// (testing/unit/test_pair_rules_seam.py fails if anything does).
//
// BUILD. Every source under src/kernel/checks/ is compiled with -fwrapv -ffp-contract=off
// and never with -ffast-math (python/setup.py, CHECKS_EXTRA_FLAGS): an implementation
// may rely on both.
//
// NUMBERS. Coordinates arrive as int64: the pipeline stores the layout's
// int32 (or, for an int64 layout, int64) coordinates and widens them per pair. Every
// decision the rules take must be exact for the coordinate range of the run -- int32
// values for an int32 layout (so a product of two coordinate differences needs 64
// bits; a product of three or four needs __int128), up to 2^61 for an int64 layout.
// Doubles may be used only where the answer is a rounded marker coordinate.

#pragma once

#include <cstdint>
#include <memory>

namespace davinci::checks {

// A directed edge in dbu, from (x1, y1) to (x2, y2). A polygon's edges are directed so
// that its MATERIAL lies on the RIGHT (y axis up: hulls clockwise, holes
// counter-clockwise), spec s.1.2. Zero length (a point) is allowed.
struct Edge {
    std::int64_t x1, y1, x2, y2;
};

// A reported violation: the part of the first edge and the part of the second edge
// (spec s.4, "the reported marker"), each in its source edge's ORIGINAL direction.
struct Marker {
    Edge first;
    Edge second;
};

// Across which side an edge of a pair faces its partner (spec s.2): its material side
// (M in the spec) or its non-material side (N).
enum class FacingSide : std::uint8_t { Material = 0, Empty = 1 };

// The distance measure of a check (spec s.4, the metric table).
enum class Metric : std::uint8_t { Euclidean = 0, Square = 1, Projection = 2 };

// When points exactly ON the partner's line count as facing it (spec s.3.3), from the
// strictest mode to the most permissive.
enum class ZeroDistance : std::uint8_t {
    Never = 0,        // never
    Overlapping = 1,  // collinear edges sharing a piece of positive length
    Collinear = 2,    // collinear edges sharing at least one point
    Touching = 3,     // as Collinear, or one endpoint on the line where the edges meet (the default)
    Always = 4,       // always
};

// Everything one check asks of a pair besides the two edges.
struct PairQuery {
    // The facing sides of the first (receiver) edge and of the second (partner) edge:
    // spec s.2's table, e.g. width = Material / Material, space = Empty / Empty,
    // enclosing = Material / Empty, enclosed = Empty / Material.
    FacingSide first_faces = FacingSide::Empty;
    FacingSide second_faces = FacingSide::Empty;
    // d, in dbu, >= 0 (spec s.1.4): a pair violates when it is closer than d, strictly
    // (spec s.4.1). A "<=" check passes d + 1.
    std::int64_t distance = 0;
    Metric metric = Metric::Euclidean;
    // The angle limit A in degrees, 0 <= A <= 180 (spec s.3.1).
    double angle_limit_deg = 90.0;
    // The projection window [min_projection, max_projection) in dbu (spec s.3.2);
    // min_projection 0 is no lower bound, max_projection -1 no upper bound.
    std::int64_t min_projection = 0;
    std::int64_t max_projection = -1;
    ZeroDistance zero_distance = ZeroDistance::Touching;
    // Report whole source edges instead of their parts (spec s.5.7).
    bool whole_edges = false;
};

// The pair rules of one check, prepared once from its query and then asked about every
// candidate pair. Construction may precompute whatever the implementation wants (a
// cosine, a squared distance); the object is immutable afterwards, and its const
// members may be called from any number of threads at once. O(1) memory.
class PairRules {
public:
    // Prepares the rules of `query`. Throws std::invalid_argument for a query outside
    // the ranges documented on PairQuery.
    explicit PairRules(const PairQuery& query);
    ~PairRules();
    PairRules(PairRules&&) noexcept;
    PairRules& operator=(PairRules&&) noexcept;
    PairRules(const PairRules&) = delete;
    PairRules& operator=(const PairRules&) = delete;

    // The query these rules were prepared from.
    const PairQuery& query() const { return query_; }

    // Whether the pair (first, second) is reported, and if so its marker.
    //
    // `first` is an edge of the receiver layer, `second` its partner (spec s.2: the
    // pipeline has already chosen the pair as a candidate -- same or different polygon,
    // other layer -- and offers each candidate once). Both are directed as Edge says.
    //
    // Returns true iff the pair is admitted and both near parts exist:
    //   - admission: the angle limit (spec s.3.1, strictly below A; a zero-length edge
    //     skips the test, but two identical zero-length edges are refused under Never,
    //     Collinear and Overlapping), the projection window (s.3.2), zero distance
    //     (s.3.3);
    //   - the near parts N(first|second) and N(second|first) both of positive length,
    //     or a point under s.4.4 (s.4 with s.4.1 strictly below d, s.4.2 the metrics,
    //     s.4.3 exactly parallel pairs compared at their rounded gap, s.4.5 no test of
    //     what lies between).
    // On true, `marker` holds (part of first, part of second): endpoints on the grid
    // (s.5.1, half-dbu ties away from the base s.5.2, a part that starts at the
    // partner's line starts at the rounded crossing s.5.3), each in its source edge's
    // original direction (s.5.4); with whole_edges the two whole input edges (s.5.7).
    // On false, `marker` is unspecified.
    //
    // THE PROJECTION WINDOW (spec s.3.2): the projections are measured between the two
    // WHOLE input edges, for every facing combination -- also when both sides face Empty
    // (space, notch, isolated, separation), where the reported parts would give a
    // different answer (KLayout 0.30.9 measured: the whole edges agree on every windowed
    // pair tried, the parts disagree on a sixth of the Empty/Empty ones). Pinned by
    // test_pair_rules_klayout.py's random scenes seed 11 scene 19, seed 12 scenes 26 / 36 /
    // 83, seed 13 scene 133, seed 14 scenes 20 / 38 / 43, by test_cmd_width's stored
    // answers for layers 9/0 and 19/0, and by test_cpproute_distance's
    // width-projection-window.
    //
    // Order and symmetry: marker.first always comes from `first` (spec s.5.5). When both
    // sides face the same way, offering (second, first) instead must give the same
    // marker with its parts swapped -- the pipeline asks each unordered pair once.
    // Identical markers from different pairs are de-duplicated by the pipeline
    // (s.5.6), and shielding (s.6) is asked separately, below.
    //
    // The pipeline offers only pairs whose bounding boxes lie closer than d in the
    // Chebyshev (max-coordinate) distance; a pair outside that is never asked.
    bool find_marker(const Edge& first, const Edge& second, Marker& marker) const;

private:
    struct Prepared;  // whatever the implementation precomputes; defined with it
    PairQuery query_;
    std::unique_ptr<const Prepared> prepared_;
};

// Whether the edge `shield` hides the reported `marker` (spec s.6.2): it meets both
// connectors of the marker's quadrilateral, at two different grid points -- or at one,
// where `shield` neither starts on the second connector's line nor ends on the first's.
// The connectors are named on the quadrilateral taken the larger-area way round and
// oriented clockwise (spec amendment A1), so the order of marker.first and
// marker.second matters.
// Amendment A2 (05 Dec 2026): a shield that runs ALONG one of the marker's parts in that
// part's own direction -- collinear, sharing length, so that the material it bounds lies on
// the part's material side -- hides nothing when the other part lies on the part's empty
// side: that material is behind the part, not between the two. (Two layers sharing an edge,
// the second derived from the first: metal1 against its own wide parts. KLayout 0.30.14
// hides such a pair whenever the twin edge meets both connectors, so flat always, and deep
// wherever the hierarchy leaves the twin edge whole -- a true violation lost; the owner's
// ruling on IHP M1.e, FMD_QNC_07a.) A pair measured across material (enclosing, enclosed,
// overlap) and a touching pair keep the connector rule.
// The answer is all or nothing for the marker (a shield never shortens it). `marker` is
// exactly what PairRules::find_marker returned (whole edges under whole_edges).
//
// Which edges are offered is the pipeline's part (spec s.6.1 when, s.6.3 which); it
// never offers the marker's own two source edges, and it skips an edge whose bounding
// box does not reach the marker's (which therefore must be answered false). Pure
// function of its arguments, any thread.
bool shields_marker(const Marker& marker, const Edge& shield);

// What `shield` does to `marker` in EACH order of the marker's two parts: the order
// (marker.first, marker.second) as given, and (marker.second, marker.first). The two
// verdicts of shields_marker differ in one case only -- `shield` meets both connectors at
// one grid point, where the corner rule depends on which connector is C1 -- so a caller
// that does not know which part leads asks this once and decides the order only when the
// answer is AsGiven or Swapped (rare: about 1 marker in 4,000 on random convex scenes).
enum class Shielding : std::uint8_t {
    None = 0,     // hides the marker in neither order
    Always = 1,   // hides it in both
    AsGiven = 2,  // hides it only when marker.first leads
    Swapped = 3,  // hides it only when marker.second leads
};
// O(1); `Always` or `AsGiven` exactly when shields_marker(marker, shield) is true. Pure
// function of its arguments, any thread.
Shielding shielding_of(const Marker& marker, const Edge& shield);

}  // namespace davinci::checks
