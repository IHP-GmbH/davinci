# Davinci vendor patches for Clipper2

Local modifications to the vendored Clipper2 sources that must be re-applied
whenever `src/third_party/clipper2` is updated from upstream.

Re-apply after an upstream update with (from the repository root; the
patch paths are rooted at `src/third_party/`):

```bash
git apply src/third_party/clipper2/patches/0001-rectclip-exact-rect-edge-coordinates.patch
git apply src/third_party/clipper2/patches/0002-checksplitowner-pts-less-cycle-guard.patch
git apply src/third_party/clipper2/patches/0003-crossings-rounded-to-nearest.patch
git apply src/third_party/clipper2/patches/0004-small-triangle-kept-unless-collinear.patch
git apply src/third_party/clipper2/patches/0005-triangle-dropped-where-snapping-collapses-it.patch
git apply src/third_party/clipper2/patches/0006-input-vertex-joins-only-an-edge-through-it.patch
git apply src/third_party/clipper2/patches/0007-edges-from-one-vertex-cross-at-it.patch
git apply src/third_party/clipper2/patches/0008-input-vertex-joins-a-one-unit-contact.patch
git apply src/third_party/clipper2/patches/0009-integer-area-exact.patch
git apply src/third_party/clipper2/patches/0010-rounded-tie-decided-exactly.patch
git apply src/third_party/clipper2/patches/0011-insertion-walk-starts-at-the-scanline-hint.patch
git apply src/third_party/clipper2/patches/0012-maxima-pair-found-by-the-vertex-count.patch
git apply src/third_party/clipper2/patches/0013-owner-walks-skipped-or-memoised.patch
git apply src/third_party/clipper2/patches/0014-previous-hot-edge-from-an-ordered-map.patch
git apply src/third_party/clipper2/patches/0015-horizontal-run-ends-found-once-a-pass.patch
git apply src/third_party/clipper2/patches/0016-sweep-counts-flushed-only-while-a-test-reads-them.patch
```

If a patch no longer applies cleanly, re-implement it by hand — each patch is
deliberately small — and regenerate the file with
`git diff -- src/third_party/clipper2/src/<file> > src/third_party/clipper2/patches/<name>.patch`.

## What is vendored, and every local change

The base is **Clipper2 2.0.1** (`include/clipper2/clipper.version.h`).
Upstream 2.0.1 with patches 0001 to 0016 applied, in that order, is the
vendored tree file for file; nothing else is changed. Checked on 2026-10-20
against the first vendoring of 2.0.1 in this repository's history (0001-0003);
0004 and 0005 were added on 2026-10-22 on top of that tree, 0006 and 0007 on
2026-10-24, 0008 on 2026-10-26, 0009 on 2026-11-04, 0010 on 2026-11-09, 0011
to 0016 on 2026-11-13.

- **Compiled** (`python/setup.py`): `src/clipper.engine.cpp` and
  `src/clipper.rectclip.cpp`, with the headers under `include/clipper2/`.
- **`src/clipper.offset.cpp`** is upstream's, unchanged, and NOT compiled:
  nothing built here offsets a polygon. Its header stays because `clipper.h`
  includes it.
- **`src/clipper.triangulation.cpp`** is not vendored (nothing calls the
  triangulation); its header is kept because `clipper.h` includes it.
- **Removed local changes** (2026-10-20, with the geometry core's sizer, their
  only user): a `JoinType::SquareLimit` offset join with its
  `SquareLimitExtent` setting (`clipper.offset.h/.cpp`), and a thread-local
  "intersection snap" rounding flag in `clipper.core.h`, which changed how
  `Point` construction from doubles, `GetLineIntersectPt`'s floating-point
  branch and `GetClosestPointOnSegment` rounded while a sizer had it set. Both
  files read as upstream again (apart from 0003).

---

## 0001-rectclip-exact-rect-edge-coordinates.patch

**File:** `src/clipper.rectclip.cpp` (upstream version at time of patch: 2.0.1)

**Bug:** `RectClip` computes segment/rect-edge intersections through the
general `GetLineIntersectPt`, which evaluates the intersection point in
`double` and converts to `int64_t` with `static_cast` — truncation toward
zero. For negative coordinates this rounds *up*, so an intersection with the
rectangle edge `x = -78671` can come back as `x = -78670`, i.e. 1 integer
unit *inside* the clip rectangle. Positive coordinates truncate downward and
happen to stay on the boundary.

In Davinci this corrupted tile-fractured polygons: fragments clipped to a
tile whose lower-left boundary is negative started 1 DBU inside the tile, the
polygon healer could not pair the resulting caps across the seam, and merged
layers were left with 1-DBU cracks / unstitched fragments. Observed on IHP
sg13g2 (FMD_QNC_Lumos.gds) as 9 false-positive DRC rules: M1.b, M2.b–M5.b,
TM1.b, TM2.b (space across a seam crack), V1.c (enclosure against a crack
edge), CntB.a1 (area of an unhealed fragment).

**Minimal reproduction (upstream, unpatched):**

```cpp
using namespace Clipper2Lib;
Path64 wire = {{-339425,-310120},{-339425,-305920},{678375,-305920},{678375,-310120}};
Paths64 out = RectClip(Rect64(-78671,-316462,-55013,-292804), Paths64{wire});
// out[0] min x == -78670, expected -78671
```

**Fix:** every intersection computed inside `GetIntersection` is against one
of the four axis-aligned rectangle edges, so one coordinate of the result is
known exactly (the rectangle boundary itself). A wrapper
`GetSegmentIntersectionWithRectEdge` restores that coordinate after the
general intersection; all 16 call sites in `GetIntersection` go through it.
No other Clipper2 behavior is touched.

**Regression test:** `python/test_rectclip_boundary.py`
(unit cases: negative/positive boundaries on all four edges, corners,
horizontal/vertical segments) — run automatically with the Python test suite.

**Upstream:** worth reporting to https://github.com/AngusJohnson/Clipper2 —
the repro above is self-contained. Until it is fixed upstream, keep this
patch.

---

## 0002-checksplitowner-pts-less-cycle-guard.patch

**File:** `src/clipper.engine.cpp` (upstream version at time of patch: `main`
as of 21 February 2026 — the fix is *not* upstream, the function there is
byte-identical to the unpatched vendored copy)

**Bug:** `ClipperBase::CheckSplitOwner` guards against revisiting a split
record with `split->recursive_split = outrec`, using the `outrec` pointer as a
per-walk visit token. But the mark is applied *after* `GetRealOutRec(split)`,
and `GetRealOutRec` walks the `owner` chain until it reaches a node with
points — so the mark only ever lands on nodes where `pts != nullptr`.

The `#942` branch at the top of the loop recurses into `split->splits`
precisely when `!split->pts`. Those pts-less nodes are therefore never
marked, and a cycle among them recurses until the thread stack is exhausted.
Linux delivers `SIGSEGV`; it looks like a crash or an OOM, not a hang.

Observed on IHP sg13g2 (`asicone_202508.gds`, TO_Sep2025) as a deterministic
segfault in the `pactiv = activ_drw & psd_drw` derivation — ~130,700 stack
frames of `CheckSplitOwner`, cycling through a repeating group of four
`splits` list pointers. Reproduces at `--mp=1` and is not thread-dependent.
`CheckSplitOwner` is only reachable from `RecursiveCheckOwners`, i.e. only
when building a `PolyTree64`, which Davinci does for every tiled boolean pass
via `execute_clipper64_with_topology`.

**Fix:** guard the `#942` descent with an *active-stack* token. Reuse the
existing `recursive_split` field: save its previous value, set it to `outrec`
before descending, and restore it on return. The token is therefore live only
while that record's own descent is on the call stack, so it fires only on a
genuine back edge. Shared acyclic subgraphs (DAG diamonds) clear before a
second branch reaches them and are still traversed exactly as upstream does —
only true cycles are cut, and a cut cycle yields the natural "no owner found"
result.

The guard wraps *only* the recursion; control still falls through to
`GetRealOutRec` and the containment test below, so no candidate is skipped.
Cutting the cycle never required skipping the ownership test, and an earlier
draft of this patch that did (`continue` on an already-marked node) changed
more behaviour than the fix needs.

No struct, ABI or memory change — `recursive_split` already exists and already
defaults to `nullptr`. A dedicated `bool` field on `OutRec` would work too, but
costs 8 bytes per record unless it is placed next to the existing `is_open`
(anywhere between two 8-aligned members it takes 1 byte plus 7 of padding), and
turns this into a header change that rebuilds every translation unit.

Reusing the field is a hair more aggressive than a dedicated flag in one case:
if the node was already marked by the *second* guard below earlier in the same
walk, this descent is skipped as well. That is the memoisation upstream already
applies to the same `splits` list at the second recursion, so it is consistent
with existing behaviour rather than new.

Note the mark *cannot* simply be hoisted to the top of the loop body: when
`split->pts != nullptr`, `GetRealOutRec` returns `split` unchanged, so the
guard on the next line would see the mark just written, `continue`, and skip
every candidate — the function would never assign an owner.

**Validation:** `activ_drw & psd_drw` on `asicone_202508.gds` completes and
returns 6313 polygons / 290207.9541 um^2; KLayout's `activ & psd` on the same
input reports the identical area (6033 polygons — Davinci's result is
tile-fractured, KLayout's is merged). `R - activ_drw` and `R - psd_drw` are
both empty, which together with the exact area match pins the result as
geometrically equal to the reference.

**Regression test:** none yet — unlike 0001 there is no self-contained fixture,
because reproducing the cycle needs the specific tile geometry that produces a
cyclic split graph. Until one exists, an upstream refresh that drops this guard
would not be caught by the test suite. To build one: instrument the guard with a
counter, find the tile that trips it, and dump that tile's subject/clip paths.

**Upstream:** worth reporting to https://github.com/AngusJohnson/Clipper2.
Until it is fixed upstream, keep this patch.

---

## 0003-crossings-rounded-to-nearest.patch

**Files:** `include/clipper2/clipper.core.h` (`GetLineIntersectPt`, plus the
helpers `NearestQuotient` and `NearestOfDouble`), `src/clipper.engine.cpp`
(`TopX`). Upstream version at time of patch: 2.0.1, as vendored; the patch is
made against upstream's own text.

**Bug:** every point Clipper2 computes where two edges cross is cut to the
integer grid by TRUNCATION toward zero (`GetLineIntersectPt`'s integer branch
casts the floating-point crossing with `static_cast`), and a sloped edge's x on a scanline -- the vertex
a horizontal edge's crossing takes -- by `nearbyint` of a floating-point
product (ties to even, and a near-tie can round the wrong way). A truncated
crossing lies up to sqrt(2) units off the true boundary, always toward zero.
The reference DRC tool (KLayout 0.30.9, deep mode, measured with twin cases)
rounds every crossing of its merge and of all four booleans to the NEAREST
grid point, an exact tie (k + 1/2) going to the LOWER coordinate, in both x and
y and on both signs. Patch 0001 fixed the truncation for `RectClip`'s
rectangle-edge coordinate only.

In Davinci this moved sloped boolean and merge answers of the C++ route: on the
photonics design `edukit_rp_oas` the crossing of `(681472,-84989)-(683404,-85373)`
and `(680487,-85637)-(700000,-78515)` (exactly (681983.73, -85090.71)) came out
`(681983,-85090)` where the reference puts `(681984,-85091)`, and four
rules failed at the 1-unit tolerance (OR, INT, ANG90, ANGW). On a sliver under
a unit wide it also turned a loop inside out (an outer of area -0.5, the cause
of the route's F7 export refusal). Axis-parallel edges cross on grid points, so
no Manhattan answer is affected.

**Minimal reproduction (upstream, unpatched):**

```cpp
using namespace Clipper2Lib;
Point64 ip;
GetLineIntersectPt(Point64(683404,-85373), Point64(681472,-84989),
                   Point64(680487,-85637), Point64(700000,-78515), ip);
// ip == (681983,-85090); nearest is (681984,-85091)
```

**Fix:** the crossing is computed in exact integer arithmetic: the parameter
along the first edge stays the fraction `along / det` of two 128-bit products,
and each coordinate is the first point plus `along * d / det` rounded once, to
nearest with a tie down. A floating-point estimate answers wherever it provably
decides (`NearestIfDecided`: its relative error is about 2^-51, so a value
more than 2^-50 of its magnitude from a half-way point cannot round wrongly);
a tie or near-tie takes `NearestQuotient`, one 128-bit division with no
floating point. Exact while every coordinate difference involved is under 2^31
units; wider operands take the floating-point path, which now rounds to
nearest (`NearestOfDouble`) instead of truncating. `TopX` uses the same pair.
No struct or ABI change; no
extra memory. Cost, measured on 20,000 random sets of overlapping sloped
triangles (dense crossings; Clipper2 alone): about +12 % of Clipper2's time; a
first version without the floating-point decision in `GetLineIntersectPt` and
with a branchy `TopX` cost +24 % for the same, identical, answers.

**Behaviour on Manhattan input: unchanged.** `TopX` returns an endpoint for a
vertical edge and for a horizontal one at its own y; the sweep's crossings of
axis-parallel edges happen in horizontal processing, not in
`GetLineIntersectPt`; and where an axis-parallel pair does reach it (the
self-intersection repair, `DoSplitOp`) the crossing is a grid point, which the
exact path returns as it is. Measured: 4,000 random rectilinear subject/clip sets x 5 operations
(union, intersection, difference, xor, merge): all 20,000 PolyTree answers
byte-identical before and after.

**Regression tests:** `testing/unit/test_cpproute_regressions.py`
`TestASlopedCrossingIsRoundedToNearest` (the photonics cut against the stored
reference answer, the tie cases, a randomized sloped comparison with the torch
route).

**Upstream:** a behaviour choice upstream (it trades accuracy for speed), so
probably not reportable as a bug; keep this patch.

---

## 0004-small-triangle-kept-unless-collinear.patch

**File:** `src/clipper.engine.cpp` (`IsVerySmallTriangle`). Upstream version
at time of patch: 2.0.1, as vendored with 0001-0003.

**Bug:** `IsVerySmallTriangle` called a three-point output path degenerate
whenever any two of its points lie within one unit of each other in both x and
y. `IsValidClosedPath` (read by `CleanCollinear`) and both `BuildPath`s then
discard it -- a triangle of positive area included. Such a triangle is what a
SELF-CROSSING input ring leaves: a drawn 45-degree rectangle whose corners
carry 1-unit jogs (GF180's poly2 resistors, `lres` / `pres` unit testcases)
crosses itself at each jog, the crossing is rounded to the grid (0003), and the
lobe beyond it is a right triangle with 1-unit legs, area 0.5. The reference
DRC tool (KLayout 0.30.9, deep mode) keeps that lobe as a polygon of its own
in `a & b` and flags it in the deck's `width(0.8, euclidean)`; the C++ route
dropped it, so LRES.1 and PRES.1 lost 9 of their golden markers each.

**Minimal reproduction:** the ring `(0,567) (0,566) (1132,1698) (1131,1698)
(1698,1131) (1698,1132) (566,0) (567,0)` intersected with a box around it: the
reference answers three polygons -- `(566,0) (0,566) (1131,1697) (1697,1131)`
and the lobes `(1131,1697) (1131,1698) (1132,1698)` and `(1697,1131)
(1698,1132) (1698,1131)`; upstream answers the first alone.

**Fix:** a triangle is degenerate only when its three points are collinear,
decided exactly (three coordinate differences, two 128-bit products). No
struct or ABI change; no extra memory.

**Not the whole rule.** The reference does NOT keep every lobe with area: a
lobe its snapping of the crossing cancels is not in its answer, and keeping
it was wrong -- on a photonics waveguide end, `sized(+50 dbu)` then grew it
2,009 dbu^2 beyond the 1-unit tolerance. Which non-collinear triangles survive is
decided by patch 0005; this patch only stops discarding them unconditionally.
(One side effect upstream had no stake in: `BuildPathD`, unguarded for open
paths upstream too, now drops a collinear three-point OPEN path whatever its
length. Nothing here clips open paths or uses `ClipperD`.)

**Behaviour on Manhattan input: unchanged.** A triangle cannot have only
axis-parallel edges unless its points are collinear, so every Manhattan
answer is the same as before.

**Regression tests:** `testing/unit/test_cpproute_regressions.py`
`TestASelfCrossingRingKeepsItsLobes`.

**Upstream:** a heuristic upstream (it removes rounding debris), so probably
not reportable as a bug; keep this patch.

---

## 0005-triangle-dropped-where-snapping-collapses-it.patch

**Files:** `include/clipper2/clipper.core.h` (`SegmentPassesThroughPixel`),
`include/clipper2/clipper.engine.h` (`SlopedCrossing`, three `ClipperBase`
members), `src/clipper.engine.cpp` (the record, the test, its call in
`CleanCollinear`; the 0004 comment corrected). Upstream version at time of
patch: 2.0.1, as vendored with 0001-0004.

**Bug:** with 0004, every three-point output path with area was kept. The
reference DRC tool (KLayout 0.30.9, deep mode) keeps some such lobes and drops
others, with the same winding structure: the GF180 jogged ring's lobes (an
exact half-unit crossing) are kept; the lobe of the ring
`(-300,5) (-218,2) (1,0) (0,1) (0,-384) (-300,-384)` (crossing 0.009 units off
the grid point (0,0)) is not -- in `merged`, `&`, `-` and `sized`. Kept, a
sizing grew it past the 1-unit tolerance.

**The reference's rule** (established on twin rings against the reference
binary: 3,048 lobes, every fraction class, eight orientations, both ring
directions; the rule matches 3,047): a crossing is rounded to its nearest grid
point V, a tie down (0003). V then acts on EVERY edge whose path passes through
V's pixel -- the half-open square (V - 1/2, V + 1/2] in both axes: that edge is
routed through V. An input vertex inside an edge's pixel is routed into the
edge only when the edge is already bent off its line at such a V. Edges routed
back and forth cancel. A lobe (V, Q, R) left by a crossing therefore vanishes
when one corner lands on the side opposite it: V on the short side Q-R (the
waveguide end: Q-R passes the pixel's (+1/2, +1/2) corner), or Q on the lobe's
piece of the crossing edge through R, or R likewise. The same ring turned 180
degrees passes the pixel's (-1/2, -1/2) corner, outside the half-open square,
and its lobe is kept. "A crossing near a grid point" is not the criterion; the
pixel is.

**Fix:** the sweep records each crossing that involves a sloped edge -- the
rounded point and the two input edges by their input vertices
(`SlopedCrossing`, 48 bytes, 56 with USINGZ; held for one `Execute`, sorted
once when the sweep ends, released in `CleanUp`) -- at the two places
crossings are made (`ProcessIntersectList`, the horizontal sweep in
`DoHorizontal`). `CleanCollinear` then asks `SnappingCollapsesTriangle` of
every path cleaned down to three points: the triangle is dropped when one of
its corners is routed onto the opposite side under the rule above, the side's
input edge found among the crossings recorded at its ends (or the side itself
when neither end is a crossing). Two conditions the lobe twins cannot
separate (a lobe's V projects inside its short side, and no crossing edge
runs through the opposite corner) and a sizing twin did: the corner must
PROJECT INSIDE the side -- routed onto the edge beyond the side's ends, it
leaves the side whole; and an edge that runs through the tested corner itself
(a crossing recorded there) is not the side's carrier -- its path is
y -> x -> z, two sides of the triangle. The twin: a self-crossing spike
(-9,1)-(19,11)-(-8,2) over a triangle whose edge crosses the spike's long edge
at (-5,2); the spike triangle (-7,2) (19,11) (-5,2) has that long edge running
through both (-7,2) and (-5,2), and without the second condition it was read
as the carrier of the side (-7,2)-(19,11) and the triangle dropped --
`sized(+37 dbu)` then lost a region tens of units wide. A triangle with no crossing corner is kept,
as a lone input triangle is by the reference. All tests exact in 128-bit
integers. Cost: one record per sloped crossing and an O(log n) lookup per
three-point path; nothing on axis-parallel input.

**Behaviour on Manhattan input: unchanged.** No crossing of axis-parallel
edges is recorded, and the test answers "keep" when nothing is recorded; a
Manhattan triangle is collinear and was already dropped by 0004.

**Shared with the bridge:** `SegmentPassesThroughPixel` is also how
`with_stranded_holes_placed` (`src/kernel/bridge/rings.cpp`) routes a hull edge
through a hole corner Clipper2 left a fraction of a unit outside it -- the same
rule applied where the export could otherwise not place the hole. A kept
triangle can also be a hole that lies across two outers touching at one
rounded point (a triangle subtracted across the point where two outers meet,
filed under one of them); there the bridge merges the polygons around it
again under the positive fill rule, which cuts the hole from both.

**Not covered -- a third edge through the pixel (a false marker):** the test
looks for the side's carrier only among the input edges
recorded at the triangle's own corners. Where ANOTHER edge -- of the other
operand, or another ring -- passes through the pixel of a corner's rounded
crossing without crossing there, the reference routes it through that point
as well, and that can cancel a triangle the test keeps: e.g. `a - b` with a
the ring (20,-9) (9,-7) (-1,-2) (0,-3) (12,-5) and b the triangle (-6,-7)
(10,2) (11,0) keeps the lobe (0,-3) (-1,-2) (1,-3), which the reference does
not have. Such a triangle is under one unit wide, but it is a marker that
touches nothing of the reference's answer: a false marker, not a difference
within one unit of the reference's answer. Measured on twins aimed at the rule's edges
(9,600 tiles x 8 operations, KLayout 0.30.9 deep; each compared with the
engine without patches 0004 and 0005, counted where one of the two equals
the reference exactly): with the second layer a box over the case, the two
patches are worse on 9 tile-operations and better on 979; with the second
layer a small triangle whose edges pass through the lobe's pixel, worse on
383 and better on 1,906. Nearly all of
the worse ones are triangles kept since patch 0004 that this test does not
collapse. The torch route answers these as the reference does. A fix would
test the triangle against every recorded edge whose pixel holds one of its
corners, not only the edges recorded AT its corners.

**Not covered -- a corner that is an input vertex, on a carrier bent only on
its own line:** the reference also routes an edge through an input VERTEX in
its pixel when the edge is cut only at points on its own line -- measured:
the triangle (-1,-1) (2,-3) (-1,1) against (4,-21) (-7,19) (6,-20), `&`, is
empty in the reference's answer, the edge (-7,19)-(6,-20) passing exactly
through (-1,1) and the rounded crossing (0,-2), and through the pixel of the
vertex (-1,-1) by its (+1/2, +1/2) corner; this patch keeps (0,-2) (-1,-1)
(-1,1). The lobe twins said the opposite for a lobe's own end vertex (kept
when the crossing lies exactly on the edge), so the condition that separates
the two is not established yet. The same triangle comes from a ring
crossing itself exactly at (-1,-1): the route merges each operand before
the boolean, so that crossing reaches the boolean as a vertex. Counting an
edge as running through a corner that lies exactly on it (an input vertex
the sweep records no crossing at) does not reach this case, and on the
twins aimed at the rule's edges it fixed 1 tile-operation and broke 4 (two
triangles the reference drops kept, one marker of the reference's
unmatched, one sizing beyond 1 unit), so it is not part of this patch.
The kept triangle is a false marker -- it touches nothing of the
reference's answer -- and the engine without patches 0004 and 0005 matched
the reference here, so this is a regression against it, pinned by
`test_a_corner_that_was_a_crossing_before_the_merge` (an expected failure
on the C++ route). The rate of this class was not measured: the only number
is that rejected change's 1 fixed / 4 broken on the twins aimed at the
rule's edges (76,800 tile-operations).

**Also not covered:** the general snapping of a LONGER output edge through a
hot pixel it passes (the reference bends it; Clipper2 leaves it straight): a
difference under one unit, except where it strands a hole (the bridge
repairs above). A triangle split off by `FixSelfIntersects` after the test is
not re-tested.

**Regression tests:** `testing/unit/test_cpproute_regressions.py`
`TestASnappedCrossingDecidesTheLobe` (the waveguide-end ring, the same ring
turned 180 degrees, the jogged ring: `&`, `-`, merged, sized against the
reference on both routes), `TestAHoleCornerOutsideItsHull`,
`TestAHoleAcrossTwoHulls`, and `TestAnEdgeThroughTheCrossingsPixel` (both
classes above as strict expected failures on the C++ route; the torch
route matches the reference on all three).

**Upstream:** a behaviour choice (matching another tool's snapping), not a
bug upstream; keep this patch.

---

## 0006-input-vertex-joins-only-an-edge-through-it.patch

**Files:** `src/clipper.engine.cpp` (`OnEdgeLine`, new; `CheckJoinLeft`,
`CheckJoinRight` and four of their call sites), `include/clipper2/clipper.engine.h`
(the two declarations). Upstream version at time of patch: 2.0.1, as vendored
with 0001-0005.

**Bug:** the sweep joins an output edge to its neighbour in the active list
where the two touch: `CheckJoinLeft` / `CheckJoinRight` take a point as ON
the neighbour when it lies within 0.5 (left) or 0.59 (right) units of the
neighbour's line, or where both edges' x on the scanline round to the same
integer, and then test the two edges for collinearity through their TOP
points. Two edges that converge on one shared top point pass that test
whatever their directions. So at the middle vertex of a SLIVER -- a triangle
whose long edge passes a fraction of a unit from the opposite vertex -- the
sweep joined the two converging edges of the same polygon there and split it
into two pieces of no area, which were dropped: the lone triangle
`(2440,10094) (2009,10851) (2395,10173)` (area 8, its long edge 0.021 units
from the middle vertex, no crossing anywhere) came back EMPTY from a union,
and as the hole of a plate the hole came back filled. The reference DRC tool
(KLayout 0.30.9) keeps it exactly. (A sliver corner in a keyhole ring had a
second, separate fault: patch 0007.)

**Fix:** at the four call sites whose point is an INPUT vertex -- a local
minimum entering the active list (two sites) and an edge advancing to its next
vertex (`UpdateEdgeIntoAEL`, two sites) -- a join needs the vertex to lie
EXACTLY on the neighbour's line (`OnEdgeLine`: one 128-bit cross product of
coordinate differences); the tolerance is kept where the point is a crossing
rounded to the grid (the intersection list and the horizontal sweep), which
is what it was written for. A vertex exactly on its neighbour's line still
joins, so touching polygons sharing an edge are joined as before. The
reference routes an edge through an input vertex only when the edge is already
bent at a rounded crossing (patch 0005's notes), never for a vertex merely
near it. No struct or ABI change; no extra memory; one cross product per join
test at those sites.

**Measured** (3,000 random sets of 2-6 slivers, each a triangle whose third
vertex lies within 1.5 units of the line through the other two, against
KLayout 0.30.9; with the patch / without it): their merge is exact on 2,609 /
736, `- box` on 2,396 / 991, `& box` on 2,314 / 2,071; beyond the 1-unit
tolerance on 6 / 5, 4 / 4, 5 / 5 (two merges and two differences come within 1
unit). Three cases (merge, and two of them in `-` too) go from within 1 unit
to beyond it, all of one kind: a sliver about 0.01 units
thin crossed by another sliver, whose part beyond the crossing the reference's
snapping removes -- the unpatched join dropped the whole thin sliver and so
matched by accident; it is kept now. That is patch 0005's open class (a
crossing's snapping that cancels material), not this join.

**Behaviour on Manhattan input: unchanged.** A vertical neighbour's x rounds
to its own exact x, so a vertex passes the old tests only when it lies on the
neighbour's line, which is the new test's answer too (horizontal edges never
take these tests).

**Regression tests:** `testing/unit/test_exact_merge_sliver_holes.py` (the
lone sliver, the sliver as a hole -- hull and hole, and one keyhole ring --
upright and mirrored, and a read layer merged flat and deep, against KLayout
0.30.9 exactly).

**Upstream:** a heuristic upstream (joins over rounding noise); probably
reportable for the converging-edges case; keep this patch.

---

## 0007-edges-from-one-vertex-cross-at-it.patch

**File:** `src/clipper.engine.cpp` (`AddNewIntersectNode`). Upstream version
at time of patch: 2.0.1, as vendored with 0001-0006.

**Bug:** two edges that leave the same vertex can enter the active list in the
wrong order: where a keyhole ring's two coincident cut edges end at a vertex
and hand over to the two edges leaving it, the order of the cut edges (which
is arbitrary -- they coincide) becomes the order of the edges after them. The
sweep repairs a wrong order as a crossing. But when the two edges diverge by
less than a unit over the first scanbeam, their x on its far scanline rounds
to the same integer and the swap is found one scanbeam LATER; the crossing
of their lines is then the shared vertex, outside that scanbeam, and the
"rounding error" correction below moved it into the scanbeam -- onto the next
scanline, with the x of one edge there. So a sharp corner of a hole entered
by a cut at that corner came back moved along its edges to the next vertex
row of the whole input: the sliver hole `(18119,16663) (18092,17458)
(17997,16824)` with its apex at `(18092,17455)`, another hole's row, 183
units^2 lost (the 35-vertex ring in the regression test). The reference DRC
tool (KLayout 0.30.9) keeps the corner.

**Fix:** two edges with the same bottom vertex meet nowhere else (or, if
collinear, along a line through it), so their crossing is that vertex,
exactly; it is recorded as such and the scanbeam correction is not applied.
No struct or ABI change; no memory; one point comparison per crossing.

**Behaviour on Manhattan input: unchanged.** Two axis-parallel edges leaving
one vertex are a horizontal and a vertical one or overlap; horizontal edges are
crossed in horizontal processing, not here, and two coincident vertical edges
keep the same x at every scanline, so they are never found out of order.

**Regression tests:** `testing/unit/test_exact_merge_sliver_holes.py`
`test_a_cut_ending_at_a_sliver_apex_keeps_the_apex` (the ring in four quarter
turns, merged by `from_rings` and `from_spans`, against KLayout 0.30.9
exactly).

**Upstream:** probably reportable (the scanbeam correction assumes the
crossing is a rounding artefact, which a shared vertex is not); keep this
patch.

## 0008-input-vertex-joins-a-one-unit-contact.patch

**File:** `src/clipper.engine.cpp` (`CheckJoinLeft`, `CheckJoinRight`).
Upstream version at time of patch: 2.0.1, as vendored with 0001-0007.

**Bug:** the two join checks return early, as "trivial", when the join
point lies less than two units below the top of either edge while either
edge started below it. At a local minimum (an input vertex) that is the
case of every contact ONE unit long: a 1-unit tab on a plate's right side
(`(0,0;10,10)` + `(10,4;11,5)`), a 1-unit bridge between two plates, a
1-unit square at a plate's right corner. The tab's left edge runs along the
plate's right edge for one unit and is not joined to it, so the union
returns two polygons sharing a 1-unit edge -- the same area, but a false
internal edge that width and space checks then measure. A contact of two
units, or on the left, top or bottom side (joined elsewhere in the sweep),
came back as one polygon. On dense scenes of 1 to 12 unit boxes, 134 of 600
merges left such a pair. The reference DRC tool (KLayout 0.30.9) merges each
into one polygon.

**Fix:** at an input vertex the join is exact since 0006 -- the point lies
on the neighbour's line (a 128-bit cross product) and the two edges run up
from it collinear -- so the "trivial" early return is skipped there and a
contact of any length is joined; the join is split again where the edges
part, as for a longer contact. Joins elsewhere (crossings, horizontals) keep
the early return. No struct or ABI change; no memory.

**Behaviour:** a merge whose answer held such a pair now answers one polygon
where it answered two; the covered area is unchanged (no dense scene above
changed its area).

**Regression tests:** `testing/unit/test_exact_merge_one_unit_contact.py`
(nine contact scenes and sixty dense random scenes, merged by `from_rings`
and `from_spans`, against KLayout 0.30.9: same polygon count, empty XOR).

**Upstream:** probably reportable (the "trivial join" shortcut drops a
genuine 1-unit edge contact); keep this patch.

## 0009-integer-area-exact.patch

**File:** `include/clipper2/clipper.core.h` (`Area(const Path<T>&)`, and so
`IsPositive`). Upstream version at time of patch: 2.0.1, as vendored with
0001-0008.

**Bug:** `Area` sums `(y1 + y2) * (x2 - x1)` in doubles. Once |y| passes
about 2^51 a y sum no longer fits the double's 53-bit mantissa, its low bits
are lost, and the sign of a small path's area is noise. Every orientation
test built on it then misreads the path: the engine's reader orients each
input ring positive by its area, the merges read a hole by its negative area,
and the ring export emits a hull clockwise by it. Measured on 36 small scenes
(boxes, L shapes, keyholes, sloped triangles) shifted along y, against the
same scenes at the origin: every merge exact up to |y| = 2^50; from 2^52 on
answers went wrong -- a triangle at y = -2^52 wound negative and cancelled out
of a union, a box overlapping a triangle at y = 2^54 gained a phantom hole,
two boxes at y = -2^58 came back wound the wrong way -- and by 2^59 nearly
every scene. Shifts along x left every answer exact (x enters only as a
difference). The coordinate range the engine accepts is +-2^60.

**Fix:** for an integral `T`, twice the area is the shoelace fanned from the
path's first vertex, exact: in 64-bit wrapping arithmetic when every vertex
lies within 2^29 of the first (each product fits 58 bits and twice the area is
far below 2^63, so the wrapped sum is the true one -- every ring of a real
layout, at the cost of the double version), otherwise in 128-bit wrapping
arithmetic (differences within 2^62, products within 2^124). The value is
converted to double once, so its sign and its zero are exact and its
magnitude is correctly rounded. `PathD` keeps upstream's sum. The engine's
internal `Area(OutPt*)` (used only by `DoSplitOp`) is unchanged.

**Behaviour:** on coordinates within +-2^50 the sign of every area is what it
was (the double sum was right there); magnitudes may differ from upstream's
by its rounding. Beyond 2^51 in y, orientation tests are now right.

**Regression tests:** `testing/unit/test_cpproute_far_coordinates.py` (scenes
merged at the origin and shifted along y and x up to 2^59, through the rings
merge, the spans merge, the keyhole export and the antenna totals: the same
answer as at the origin).

**Upstream:** reportable as a precision limit (upstream documents a range of
+-4.6e18 for `Path64`); keep this patch.

## 0010-rounded-tie-decided-exactly.patch

**File:** `src/clipper.engine.cpp` (`BuildIntersectList`, and the new helper
`ExactlyLeftAtY`). Upstream version at time of patch: 2.0.1, as vendored with
0001-0009.

**Bug:** the intersection pass finds edges out of order by comparing their
ROUNDED x on the top of the scanbeam (`curr_x`). Two sloped edges leaving one
vertex at slightly different slopes can cross there and still round to the
same integer x on the next scanline; the pair is then never found out of
order, the active edge list keeps the wrong order, and a maximum further up
whose two bounds are no longer adjacent forces the crossing at its own vertex
-- which puts that vertex on an edge that never passes through it. Measured
on the seven-point ring (2061,3720) (2017,3658) (2016,3657) (2002,3667)
(2017,3658) (1976,3591) (1900,3700): the edges (2017,3658)-(2016,3657) and
(2017,3658)-(1976,3591) both sit at x = 2016 on y = 3657 once rounded (2016
and 2016.39 exactly); the union answered a boundary through (2016,3657), the
reference (KLayout 0.30.9's merge of the same ring) runs straight from
(2017,3658) to (1976,3591). A growth's swept rings make this configuration at
concave joints of curves.

**Fix:** where the rounded positions tie, decide the order from the exact
positions: the difference of the two x values scaled by both edges' y extents,
one 128-bit sum of products of three coordinate differences, for coordinates
within +-2^40 (beyond that the rounded comparison stands). A tie in exact
terms stays a tie. Once found, the pair crosses where 0007 puts two edges from
one vertex: at that vertex.

**Scope: the Positive fill rule only** -- in this engine, the sizer's swept
rings (`ExactOp::MergePositive` / `MergePositiveEach`). The NonZero merges keep
upstream's rounded order: their point-touch stitching (`bridge/exact.cpp`) is
built on it, and deciding ties exactly there split the four random touches of
`test_merge_sloped_point_touch.py::test_random_touches_stay_one_polygon` into
two polygons where the reference has one (measured on this patch's first,
unscoped form).

**Behaviour:** sizing answers change only where two sloped edges of the swept
rings tie on a scanline after rounding but not exactly, and then towards the
exact order; every other boolean is unchanged.

**Regression tests:** `testing/unit/test_wave_c1_growth_pixels.py`
(`test_the_tie_joint_of_the_curve_hole`, and the curve growths it makes
exact).

**Upstream:** a robustness issue of the rounded scanline; reportable; keep
this patch.

---

## 0011-insertion-walk-starts-at-the-scanline-hint.patch

**Files:** `include/clipper2/clipper.engine.h`, `src/clipper.engine.cpp`
(`InsertLeftEdge`, `InsertLocalMinimaIntoAEL`, `ExecuteInternal`, and the new
`SetDavinciFastSweep`, `SetDavinciSweepChecks`, `GetDavinciSweepCounts`,
`AelInXOrder`). Upstream version at time of patch: 2.0.1, as vendored with
0001-0010.

**Bug (performance):** every left bound a scanline inserts is placed by a walk
of the active edge list from its head, so a scanline whose local minima are
the bottoms of n boxes costs n walks of up to n edges. Measured on a row of n
overlapping 100 x 100 boxes (each at (50 k, 50 (k mod 2)), one 8-vertex polygon
merged): 75 M steps at 10,000 boxes, 675 M at 30,000 (a loop counter, x9 for
x3 the boxes). KLayout 0.30.9 merges the same row in 0.18 s at 30,000 boxes.

**Fix:** the walk starts at the last resident whose `curr_x` is strictly below
the newcomer's, found from the left bound inserted last on this scanline
(`insert_hint_`, reset at each `InsertLocalMinimaIntoAEL`): one scanline's
local minima come in ascending x (`LocMinSorter`: y descending, then x
ascending), so it is usually found in a step or two; only residents tied with
the newcomer in `curr_x` are stepped over back from the hint. With no
resident strictly left, upstream's walk from the head.

**Why the same edge is found:** `IsValidAelOrder(resident, newcomer)` answers
`newcomer.curr_x > resident.curr_x` wherever the two differ, and the active
edge list is in non-decreasing `curr_x` order at a scanline's bottom. Every
resident up to the start passes upstream's test, so upstream's walk reaches
the start too and, from there, both run the same test over the same residents
(the `join_with == Right` step after it unchanged): the same `e2`, the same
list, and every later decision of the sweep the same.

**The oracle, in the same build:** `SetDavinciFastSweep(false)` runs upstream's
walk (the patch adds only a step counter to it). The switch is a
`std::atomic<bool>` read once per `Execute` (relaxed); production never sets
it, and a test sets it only while no sweep runs. `SetDavinciSweepChecks(true)`
verifies the precondition -- the list in `curr_x` order -- by a full scan at
every use of the hint and counts violations (`GetDavinciSweepCounts`; off in
production).

**Behaviour:** none: the same answer, byte for byte.

**Measured:** the row of boxes at 30,000: 30.2 s against 35.8 s (upstream's
walk, same build); the insertion steps linear in the boxes. The rest of that
sweep's time is in `GetMaximaPair` and the owner chains (patches to follow).

**Regression tests:** `testing/unit/test_clipper_fast_sweep.py` -- the merge
and the four booleans, fast against upstream byte for byte with the
precondition checked at every use and zero violations: a row of boxes, the row
turned, a staircase, abutting rows sharing edges, donuts as keyholes,
photonics-like rings (112-vertex circles, rotated rectangles, triangles),
empty and degenerate rows, 80 random seeds (axis-parallel, turned and sloped);
a check that can fail; and the insertion steps counted, linear in the boxes
where upstream's grow with their square.

**Upstream:** a performance issue on scanlines holding many edges; reportable.

## 0012-maxima-pair-found-by-the-vertex-count.patch

**Files:** `include/clipper2/clipper.engine.h`, `src/clipper.engine.cpp`
(`Vertex::active_tops`; `GetMaximaPair`, now a member of `ClipperBase`; every
assignment of `Active::vertex_top`, through the new `MoveActiveTop`:
`InsertLocalMinimaIntoAEL` for both bounds, `TrimHorz`, `UpdateEdgeIntoAEL`;
and the two places an active edge is freed, `DeleteFromAEL` and
`DeleteEdges`). Upstream version at time of patch: 2.0.1, as vendored with
0001-0011.

**Bug (performance):** `GetMaximaPair(e)` walks right from `e` to the end of
the active edge list for an edge with the same `vertex_top`, and returns
nullptr when it reaches the end. At a box's top the pair is the box's top
horizontal, which lies left of `e`, so the walk ran to the end of the list at
every box of a scanline. The row of n overlapping boxes (as in 0011): 75 M
steps at 10,000 boxes, 675 M at 30,000.

**Fix:** each vertex counts the active edges whose `vertex_top` it is
(`active_tops`, `e` included); every write of `vertex_top` goes through
`MoveActiveTop`, which moves the count, and freeing an active edge takes its
count back, so after an `Execute` (or the clean-up of a failed one) every count
is zero again. With a count below two there is no other edge to find: nullptr
at once. With exactly two there is exactly one: walk left and right of `e` in
step until it is met.

**Why the same answer:** upstream returns the first edge right of `e` with the
same `vertex_top`, or nullptr. With one other such edge in the list, met on the
right it is that first edge; met on the left, there is none on the right and
upstream returns nullptr. A vertex is the top of at most its two incident
edges, so a count above two does not occur; were it to, upstream's walk runs
unchanged. The cost is at most twice the distance to the pair.

**The oracle, in the same build:** as 0011 -- `SetDavinciFastSweep(false)`
runs upstream's walk (with a step counter added); with
`SetDavinciSweepChecks(true)` every call compares the count with a full scan of
the list and counts a mismatch as a violation.

**Behaviour:** none: the same answer, byte for byte.

**Measured** (laptop, one process, the same build both ways, md5 of the merged
rings equal): the row of boxes at 10,000: 29,995 pair-search steps against
74,980,001, 1.52 s against 2.17 s; at 30,000: 89,995 against 674,940,001,
25.2 s against 36.4 s (both walks fast against both upstream). The rest of that
sweep's time is in the owner chains (`GetRealOutRec`, `SetOwner`; a patch to
follow).

**Regression tests:** `testing/unit/test_clipper_fast_sweep.py` -- the
fixtures and the 80 seeds of 0011, now with the count checked at every pair
search and zero violations; and the pair-search steps counted, linear in the
boxes where upstream's grow with their square.

**Upstream:** a performance issue on scanlines holding many maxima; reportable.

## 0013-owner-walks-skipped-or-memoised.patch

**Files:** `include/clipper2/clipper.engine.h`, `src/clipper.engine.cpp`
(`OutRec::real`, `OutRec::real_stamp`; `SetOwner`, now a member of
`ClipperBase`; the new `LinkOwner` and `RealOutRecInPass`; every write of
`OutRec::owner` -- `AddLocalMinPoly`, `AddLocalMaxPoly`, `DoSplitOp`,
`ProcessHorzJoins`, `CheckSplitOwner`, `RecursiveCheckOwners` -- now through
`LinkOwner`; `UpdateHorzSegment` takes its record from the caller;
`ConvertHorzSegsToJoins`; `DisposeAllOutRecs`). Upstream version at time of
patch: 2.0.1, as vendored with 0001-0012.

**Bug (performance):** two walks along output records' owner links grow with
the records made so far. (1) `SetOwner(outrec, new_owner)` guards against a
cycle by walking `new_owner`'s owner chain to its end looking for `outrec`.
A row of boxes gives each new box's record the previous one as its owner
(`AddLocalMinPoly`), so the chain is as long as the boxes so far, and
`JoinOutrecPaths` walks it again. (2) `UpdateHorzSegment` resolves its
OutPt's record with `GetRealOutRec`, which walks from a record without points
through owner links to one with points, and the joins leave long chains of
emptied records. The row of n overlapping boxes (as in 0011): 62.5 M steps
at 10,000 boxes, 563 M at 30,000.

**Fix (1), and the cycle-check argument:** a record's `idx` is its creation
order and never changes. A link from a record to one created no earlier
(`owner->idx >= outrec->idx`) is *backward*. `LinkOwner`, through which every
write of `owner` now goes, keeps `backward_owners_`, the number of backward
links there are now (it takes the old link's contribution off before adding
the new one's; `NewOutRec`'s `nullptr` adds nothing, and `DisposeAllOutRecs`
sets it to zero with the records). While it is zero, every owner chain
descends strictly in `idx`, so every record on `new_owner`'s chain has
`idx <= new_owner->idx`. The cycle check asks only whether `outrec` is on that
chain; when `outrec->idx > new_owner->idx` it is not: upstream's walk would
end at `nullptr` and leave `new_owner->owner` as it is. The walk is skipped
then (the GetRealOutRec step before it is kept, as upstream does it first),
and otherwise runs unchanged. A new box's record is the newest and
`JoinOutrecPaths` empties the newer of its two records into the older, so on
the row of boxes the skip applies to nearly every check (what is left is one
owner step per box).

**Fix (2):** `ConvertHorzSegsToJoins`' pass over its segments writes no
`owner` and no `pts` (`UpdateHorzSegment` and `SetHorzSegHeadingForward`
write only the segment and `OutPt::horz`), so `GetRealOutRec`'s answer for a
record is the same throughout the pass. `RealOutRecInPass` walks as upstream
does but stops at the first record stamped in this pass and takes its stored
answer, then stamps every record it walked with the answer; the stamp
(`real_stamp_`) is advanced once per pass, so an answer is never read in a
later pass. A record is walked at most once a pass.

**The oracle, in the same build:** as 0011 -- `SetDavinciFastSweep(false)`
runs upstream's walks (with a step counter, `owner_steps`); with
`SetDavinciSweepChecks(true)`, every skip runs the walk anyway and counts a
contradiction, `backward_owners_` is compared with a scan of every record,
and every memoised answer is compared with `GetRealOutRec`.

**Behaviour:** none: the same answer, byte for byte.

**Measured** (laptop, one process, same build both ways, md5 of the merged
rings equal): the row of boxes at 10,000: 10,000 owner steps against
62,517,499; at 30,000: 30,000 against 562,552,499. The sweep's time at 30,000
(26 s with 0011-0013, 36 s upstream) is then in `GetPrevHotEdge`'s walk over
cold edges and in `UpdateHorzSegment`'s walk along a horizontal run (patches
to follow).

**Regression tests:** `testing/unit/test_clipper_fast_sweep.py` -- the
fixtures and the 80 seeds of 0011 with all of 0013's checks on and zero
violations; the owner steps counted, linear in the boxes where upstream's grow
with their square.

**Upstream:** a performance issue in polytree output on rows of overlapping
polygons; reportable.

## 0014-previous-hot-edge-from-an-ordered-map.patch

**Files:** `include/clipper2/clipper.engine.h`, `src/clipper.engine.cpp`
(`Active::ael_label`; `GetPrevHotEdge`, `SwapOutrecs` and `UncoupleOutRec`,
now members of `ClipperBase`; the new `SetEdgeOutRec`,
`InvalidateHotLabels`, `RelabelHotEdges`, `HotLabelsAreRight`; every write of
`Active::outrec`; the active edge list's insertions (`InsertLeftEdge`, the
`InsertRightEdge` call), deletions (`DeleteFromAEL`, `DeleteEdges`), swaps
(`SwapPositionsInAEL`) and `Reset`). Upstream version at time of patch:
2.0.1, as vendored with 0001-0013.

**Bug (performance):** `GetPrevHotEdge(e)` walks left from `e` to the
first hot closed edge (an edge with an output record, not open). It runs for
every new output record (`AddLocalMinPoly`) and every closing one
(`AddLocalMaxPoly`). On a row of overlapping boxes the edges between the
outline's two ends are all cold, and each box's new record sits next to its
hot partner far from the outline's left end, so every walk crossed the row:
200 M steps at 10,000 boxes, 1.8 G at 30,000 (a loop census of the whole
sweep found this and 0015's walk the only loops growing with the square).

**Fix:** the active edges carry labels, numbers increasing left to right, and
`hot_by_label_` (a `std::map`) holds the hot closed edges by label. While the
labels are valid, the answer is the map's entry with the largest label below
`e`'s. The walk runs as upstream for 16 steps first, and the map is used
only after that.

**Why the same edge:** the invariant, while `hot_labels_valid_`, is that
(i) the labels strictly increase along the list, and (ii) the map holds
exactly the active edges with an outrec that are not open, each at its own
label. Then the entry with the largest label below `e`'s is the nearest such
edge left of `e` -- the edge upstream's walk stops at, or none. The
invariant is kept:

- (i) **Relabelling** numbers the list 0, 1, 2, ... and fills the map in one
  pass. **Insertion** into the list (`InsertLeftEdge`, `InsertRightEdge`)
  makes the labels invalid (the map is cleared). **Deletion**
  (`DeleteFromAEL`) leaves a gap, which keeps the order, and erases a hot
  edge's entry. **`SwapPositionsInAEL`** exchanges two neighbours, so they
  exchange labels and the map moves the hot one(s). Nothing else moves an
  edge in the list. `UpdateEdgeIntoAEL` keeps the same `Active` in its place.
  `Reset` and `DeleteEdges` empty the list and invalidate the labels.
- (ii) **Every write of `Active::outrec` goes through `SetEdgeOutRec`**, which
  enters an edge in the map when it becomes hot and erases it when it stops
  being hot (an edge's openness never changes). That covers 15 writes:
  `SwapOutrecs` (2), `UncoupleOutRec` (2), `AddLocalMinPoly` (2),
  `JoinOutrecPaths` (4), `StartOpenPath`, `IntersectEdges`' open-path branch
  (2), `DoHorizontal`, `DoMaxima`. The proof is a grep:
  `grep -nE "\boutrec\s*=[^=]" src/clipper.engine.cpp`. Every hit is one of
  the following, and none of them is an `Active`'s `outrec`:
  - the one assignment inside `SetEdgeOutRec`;
  - a local `OutRec*` variable;
  - an `OutPt`'s `outrec` (`splitOp`, `opCurr`, `op`, `or1->pts`).

**Cost bound:** stale labels are renewed (`RelabelHotEdges`, O(list)) only
once the walks since the last numbering have stepped over as many edges as
the list holds; until then the walk continues as upstream. A numbering
therefore costs no more than the walking before it, and the patched search
is at most about twice upstream's work plus O(log h) per map use (h hot
edges). While labels are valid, each swap or hot change involving a hot edge
costs O(log h).

**The oracle, in the same build:** as 0011 -- `SetDavinciFastSweep(false)`
runs upstream's walk (with a step counter, `prev_hot_steps`); with
`SetDavinciSweepChecks(true)`, every map answer is compared with the full
walk, and the invariant (i)+(ii) is checked by a scan of the list.

**Behaviour:** none: the same answer, byte for byte.

**Measured** (laptop, one process, same build both ways, md5 of the merged
rings equal): the row of boxes at 10,000: 359,786 steps (walks plus
numbering) against 199,920,008, 0.62 s against 2.42 s; at 30,000: 1,079,786
against 1,799,760,008, 7.4 s against 38.0 s. The rest is `UpdateHorzSegment`
(0015).

**Regression tests:** `testing/unit/test_clipper_fast_sweep.py` -- the
fixtures and 80 seeds with every map answer and the invariant checked and
zero violations; the steps linear in the boxes (upstream's quadratic).

**Upstream:** a performance issue on scanlines holding long runs of cold
edges; reportable.

## 0015-horizontal-run-ends-found-once-a-pass.patch

**Files:** `include/clipper2/clipper.engine.h`, `src/clipper.engine.cpp`
(`OutPt::run_pass`, `OutPt::run_index`; `UpdateHorzSegment`, now a member of
`ClipperBase`, with `run_ends_`, `run_pass_`; `ConvertHorzSegsToJoins`).
Upstream version at time of patch: 2.0.1, as vendored with 0001-0014.

**Bug (performance):** for every trial horizontal segment,
`UpdateHorzSegment` walks from the segment's point back (`opP`) and forward
(`opN`) to the two ends of the horizontal run of output points it lies in.
The outline of a row of boxes has horizontal runs of many points, with a
trial segment at nearly every point, so every segment walked the whole run:
150 M steps at 10,000 boxes in a row, 1.35 G at 30,000; three abutting rows
of 30,000 boxes each, 16.2 G (148 s).

**Fix:** a walk's two stopping points do not depend on where in the run it
starts:

- With edges, the walks stop at `opZ` / `opA` (fixed by the record) or where
  the run's y ends.
- Without edges, they stop where the run's y ends.

The exception is a ring lying wholly at one y with no edges: its walks stop
short of wrapping onto their own start, so where they stop depends on the
start.

So once a walk has found both ends, every point between them (all at that y,
reached from the start by the same steps) has the same two ends. They are
recorded once (`run_ends_`, for this pass and this record), and every point
from one end to the other is stamped with the record's index and the pass.
A later segment whose point is stamped in this pass, for the same record,
takes the ends at once. A ring wholly at one y without edges is not recorded
and is walked as upstream. The pass changes no OutPt link (`UpdateHorzSegment`
and `SetHorzSegHeadingForward` write only the segment and `OutPt::horz`;
`DuplicateOp` runs after it), and the pass number advances with every pass,
so a stamp is never read in a later pass.

The memo stops at the last 32-bit pass number: from then on, upstream's
walks. Points are made and freed within one `Execute`.

The extra memory is 8 bytes per output point; the vendored `OutPt` grows
from 48 to 56 bytes.

**The oracle, in the same build:** as 0011 -- `SetDavinciFastSweep(false)`
runs upstream's walks (with a step counter, `run_steps`); with
`SetDavinciSweepChecks(true)`, every recorded answer used is compared with
the full walk.

**Behaviour:** none: the same answer, byte for byte.

**Measured** (laptop, one process, same build both ways, md5 of the merged
rings equal):

| case | run steps, patched | run steps, upstream | wall, patched | wall, upstream |
|---|---|---|---|---|
| row of boxes, 10,000 | 40,004 | 149,985,002 | | |
| row of boxes, 30,000 | 120,004 | 1,349,955,002 | 0.05 s | 38.0 s (0011-0015 all off) |
| three abutting rows of 30,000 | | | 0.16 s | 148 s |

With 0011-0015 the row of boxes merges in 0.26 s at 100,000, 0.90 s at
300,000 and 3.27 s at 1,000,000. KLayout 0.30.9 (deep) takes 0.63 s, 2.26 s
and 7.56 s.

**Regression tests:** `testing/unit/test_clipper_fast_sweep.py` -- the
fixtures and 80 seeds with every recorded answer checked and zero
violations; the run steps linear in the boxes on the row of boxes and on
abutting rows (upstream's quadratic).

**Upstream:** a performance issue on long horizontal output runs;
reportable.

## 0016-sweep-counts-flushed-only-while-a-test-reads-them.patch

**Files:** `include/clipper2/clipper.engine.h`, `src/clipper.engine.cpp`
(the new `SetDavinciSweepCounting`; `ExecuteInternal`'s count flush).
Upstream version at time of patch: 2.0.1, as vendored with 0001-0015.

**Bug (performance, introduced by 0011-0015):** every `Execute` added its
walk counts (0011-0015's W324 counters, six of them) to process-wide
atomics on its way out. A merge of a million small clusters calls Clipper2
a million times on every thread, and those shared additions contended:
1.1 M pairs of boxes took 8% more CPU and 3% more wall than without the
patches (a 24-core / 48-thread x86-64 machine, five interleaved runs).

**Fix:** a third test-only switch, `SetDavinciSweepCounting`, read once per
`Execute` like the other two. The counts reach the totals only while a test
counts (this switch) or checks (`SetDavinciSweepChecks`, whose violation
count the oracle reads). Production sets neither, so a sweep makes no shared
atomic write. The per-step counts are plain members of the engine and stay.

**Behaviour:** none (the answer is untouched; only when counts are
published changes).

**Measured** (laptop, 1.1 M pairs, 9 runs in one process): CPU median 3.39 s
against 3.96 s with 0011-0015's unconditional flush.

**Regression tests:** `testing/unit/test_clipper_fast_sweep.py` -- with
neither switch on a merge leaves the totals unchanged, with counting on it
adds to them; the W324 tests count with the switch on; the oracle's
violation counts (checks on) are unchanged.
