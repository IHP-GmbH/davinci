# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""Every place the two engines answer a flat command differently.

WHY THIS EXISTS. Each per-command suite already PINS its own
divergences -- the fixture carries both numbers, and a new one appearing
or a declared one vanishing fails there. What none of them carried was
an ATTRIBUTION: which side matches what the constructed geometry
predicts. This file adds that, and asserts the set is closed, so the
seven entries below are the whole of it.

THE STANDARD IS THE CONSTRUCTION, NOT EITHER ENGINE. Every case here is
a pattern this campaign generated: the geometry was placed to make one
answer correct before either engine ran. A disagreement is therefore
adjudicable, and it is adjudicated -- in whichever direction the
reasoning falls. KLayout is a second opinion of known-high quality, not
the definition of the answer, and davinci is not presumed wrong.

FOUR VERDICTS, and they are not interchangeable:

``davinci_defect``
    davinci does not match the construction and the reference does.
    **This is a bug, not a record**: the suite REFUSES to carry one, so
    an entry with this verdict fails :mod:`test_flatoracle_divergences`
    until it is fixed.
``klayout_not_correct``
    davinci matches the construction and the reference does not. Not a
    davinci failure. Recorded for the user, never self-resolved.
``convention``
    Neither is wrong. The construction does not decide the answer,
    because the two engines read a different but defensible convention
    -- reader normalisation, a merged-versus-raw intermediate, the
    rounding of an irrational cut point. Mislabelling one of these as a
    defect is worse than recording it plainly.
``not_adjudicable``
    The reference measurement cannot decide anything -- it measured a
    different question, or there is no counterpart to measure.

NOTHING HERE IS SELF-RESOLVED: a verdict changes only by a ruling on
the case, never by the suite.

A DIVERGENCE THAT HAS ENDED IS RETIRED, NOT RE-PINNED. When a user
ruling adopts one side's convention, or a defect is fixed, the entry
leaves this tuple for :data:`RETIRED` with the date and the resolution:
an entry that outlives its divergence is a false statement about the
engine, whatever number it carries.
"""

VERDICTS = ("davinci_defect", "klayout_not_correct", "convention",
            "not_adjudicable")

# RETIRED, NOT RE-PINNED. Nothing here is a divergence: each command's
# own suite holds the engine to the reference on every row the entry
# once counted, and the entry stays only as the record of what was
# resolved, how, and when.
RETIRED = (
    dict(
        command="polygons",
        case="layer_262_0",
        was="convention",
        resolved="2026-12-07",
        how=("`a.space(0.501).polygons(0.05).merged`: the enlarged pairs of "
             "the 45-degree bars overlap along sloped edges and their "
             "irrational crossing was rounded a unit apart by the two "
             "merges (300 dbu^2 of 9.5 million). Decision 309 named the "
             "rounding: the merge rounds and snaps as KLayout's edge "
             "processor does (geometry/merge_snap.hpp), and the C++ route "
             "answers the reference's 9,509,509 dbu^2 exactly."),
    ),
    dict(
        command="polygons",
        case="layer_218_0",
        was="convention",
        resolved="2026-09-16",
        how=("Two shapes touching at ONE vertex merge into one polygon here "
             "as they do on the reference, and a RING of them -- four "
             "corner triangles around a diamond void, every vertex of the "
             "void on the outline -- keeps its hole: a hole the leftward "
             "ray misses is joined at the vertices it shares, the keyhole "
             "of zero length. Measured identical to the reference: 56 "
             "polygons, 17,402,868 dbu^2, seven holes, an empty XOR."),
    ),
    dict(
        command="inside",
        case="chain",
        was="convention",
        resolved="2026-09-16",
        how=("Every command reads its receiver through its MERGED "
             "polygons, the reference's merged semantics, so a DERIVED "
             "layer is merged when the next command consumes it here as "
             "there: the two chained hops answer the reference's 0 and 1, "
             "and the two that ask about the rows as drawn still agree."),
    ),
    dict(
        command="polygons",
        case="layer_202_0",
        was="convention",
        resolved="2026-09-16",
        how=("Two shapes touching at ONE vertex merge into one polygon here as they do on the reference (the kissing-corner rows of the GF180 campaign, 2026-09-16): the union joins the acute corner's triangles the way the reference's merge writes them, so the merged count and area are the stored ones and nothing is held to a davinci number."),
    ),
    dict(
        command="polygons",
        case="layer_210_0",
        was="convention",
        resolved="2026-09-16",
        how=("Two shapes touching at ONE vertex merge into one polygon here as they do on the reference (the kissing-corner rows of the GF180 campaign, 2026-09-16): the union joins the acute corner's triangles the way the reference's merge writes them, so the merged count and area are the stored ones and nothing is held to a davinci number."),
    ),
    dict(
        command="polygons",
        case="layer_220_0",
        was="convention",
        resolved="2026-09-16",
        how=("Two shapes touching at ONE vertex merge into one polygon here as they do on the reference (the kissing-corner rows of the GF180 campaign, 2026-09-16): the union joins the acute corner's triangles the way the reference's merge writes them, so the merged count and area are the stored ones and nothing is held to a davinci number."),
    ),
    dict(
        command="polygons",
        case="layer_234_0",
        was="convention",
        resolved="2026-09-16",
        how=("Two shapes touching at ONE vertex merge into one polygon here as they do on the reference (the kissing-corner rows of the GF180 campaign, 2026-09-16): the union joins the acute corner's triangles the way the reference's merge writes them, so the merged count and area are the stored ones and nothing is held to a davinci number."),
    ),
    dict(
        command="with_length",
        case="pair_table_sloped_rounding",
        was="convention",
        resolved="2026-09-04",
        how=("The reference's INTEGER edge length -- rounded_distance of "
             "the root -- was adopted as the contract for the edge form "
             "and the pair form alike, in integer arithmetic: isqrt of "
             "the squared length, plus one where the remainder passes "
             "the root. The decks are ports whose thresholds were "
             "authored against that rounded length, so a sloped edge at "
             "a bound must read as the signoff tool reads it. The 665 "
             "pair-table verdicts and the 628 edge-table verdicts the "
             "exact squares read the other way now match the reference, "
             "recounted by the suite from the stored lengths; the EDGE "
             "form's stored oracle was regenerated against 0.30.9 by "
             "binary path and did not move."),
    ),
)

# Every entry: which command, which generated pattern, what the
# construction PREDICTS and why, what each engine answered, and the
# verdict that follows. ``davinci`` is the live answer the command's own
# suite asserts; ``klayout`` is the one-time 0.30.9 measurement.
DIVERGENCES = (
    dict(
        command="covering",
        case="cov_var1_scaled",
        verdict="klayout_not_correct",
        predicts=1,
        davinci=1,
        klayout=0,
        why=("Containment is invariant under scale: the nested square "
             "selects at ordinary coordinates, so it must select at "
             "extents reaching 2**29. The half-covered subject is "
             "DESELECTED by the overlap veto (ruling 2026-09-06): its "
             "full intruder overlaps it uncovered."),
        reasoning=("The reference returned 0 for the WHOLE FILE, which "
                   "is neither the raw-row answer (2), the merged one "
                   "(2), nor the veto answer (1) -- no reading of "
                   "`covering` yields an empty result for a file that "
                   "contains a strictly nested pair. A product formed "
                   "at the stored width wraps at 2**60 here and at no "
                   "smaller magnitude, which is what an arithmetic "
                   "failure looks like and not what a semantics choice "
                   "looks like."),
        changes_my_mind=("A documented KLayout coordinate limit below "
                         "2**29 for DRC input. It answered without "
                         "raising, and probe2 measured a bit-identical "
                         "cell pattern for the scaled and the translated "
                         "case, so neither extent nor offset magnitude "
                         "is the trigger -- strict NESTING is."),
    ),
    dict(
        command="covering",
        case="cov_var1_translated",
        verdict="klayout_not_correct",
        predicts=1,
        davinci=1,
        klayout=0,
        why=("Containment is invariant under translation: tiny squares "
             "nested at a 2**29 offset are the same relation as tiny "
             "squares nested at the origin. As in the scaled twin, the "
             "half-covered subject is deselected by the overlap veto, "
             "so ONE row is the answer under either semantics that "
             "reads the file at all."),
        reasoning=("The same failure from the other side -- small shapes "
                   "at a huge origin rather than large shapes at the "
                   "origin. R7 says rebase to a local origin before any "
                   "product; the reference evidently does not, and "
                   "returns 0 where the relation plainly holds."),
        changes_my_mind=("The same documented limit would relabel both "
                         "entries as a convention rather than an error."),
    ),
    dict(
        command="nets",
        case="comb",
        verdict="convention",
        predicts=None,
        davinci=1,
        klayout=11,
        why=("The construction does not decide how many ROWS a net's "
             "shapes occupy: a 42-vertex comb is one polygon in the file, "
             "and both engines give that net the same area, the same box "
             "and the same partition. Whether it is held as one row or as "
             "pieces is a question about the STORE, not the net."),
        reasoning=("The reference registers a flat layer for netlisting "
                   "through its deep shape store, whose "
                   "ReducingHierarchyBuilderShapeReceiver SPLITS a "
                   "half-Manhattan polygon past 16 vertices and an "
                   "area ratio past 3 into pieces (dbHierarchyBuilder.cc:"
                   "706): the comb comes back as its base bar and ten "
                   "teeth, 11 rows, from Region#nets. davinci keeps the "
                   "row as read: 1. The 14-vertex comb beside it is one "
                   "row on both engines, which is what shows the split "
                   "is the reducer's threshold and not a merge. Nothing "
                   "downstream can tell: the area and perimeter the "
                   "antenna check sums are over the merged net, and a "
                   "check merges its input per net."),
        changes_my_mind=("A reference statement that Region#nets promises "
                         "the registered shapes unchanged, which would "
                         "make the split a defect there rather than an "
                         "implementation device; or a deck site that "
                         "counts the rows of a net layer."),
    ),
    dict(
        command="in",
        case="c4_repeated",
        verdict="convention",
        predicts=None,
        davinci=4,
        klayout=2,
        why=("The construction deliberately does NOT decide this: four "
             "tiles whose subject and argument rings differ only in "
             "whether a vertex is REPEATED. Whether that is the same "
             "polygon is a question about the READER, not the relation."),
        reasoning=("davinci's reader drops the duplicate point at load, "
                   "so all eight rings arrive as the plain box and every "
                   "subject has an exact partner: 4. The reference "
                   "compares the rings as written and keeps the two "
                   "SAME-SPELLING tiles: 2. Neither is a geometry error "
                   "-- and the proof is that davinci's own kernel, given "
                   "the UNREDUCED rings, returns the reference's 2 and "
                   "the reference's two boxes exactly. The kernels "
                   "agree; only the load-time normalisation differs."),
        changes_my_mind=("A DRC-reference statement that `in` is defined "
                         "on the point set rather than the vertex list "
                         "would make the reference's 2 wrong; the "
                         "reference documents equality of polygons and "
                         "does not say which."),
    ),
    dict(
        command="inside",
        case="qi4_self",
        verdict="not_adjudicable",
        predicts=7,
        davinci=7,
        klayout=1,
        why=("Eight rows, every one inside the union of all of them, "
             "with exactly one byte-identical pair that collapses -- so "
             "seven survive."),
        reasoning=("The reference's number cannot adjudicate: its self "
                   "call ran FIRST against a SHARED layer, and the "
                   "reference's `select_*` family mutates its receiver "
                   "in place (group 5, Q2). Its 1 is consistent with the "
                   "operand having been consumed. Re-run the honest way "
                   "-- two separate files with identical bytes -- the "
                   "question has a construction answer and davinci gives "
                   "it."),
        changes_my_mind=("A reference run with two independent operands "
                         "that still answered 1 would make this a real "
                         "disagreement and put it back in play."),
    ),
    dict(
        command="inside",
        case="mag_beyond",
        verdict="not_adjudicable",
        predicts="OverflowError",
        davinci="OverflowError",
        klayout=None,
        why=("Past the coordinate bound of 2**29 a product formed at the "
             "run width can wrap, so the only safe answer is a refusal."),
        reasoning=("davinci-only. The guard RAISES rather than widening "
                   "or truncating; the reference has no analogue to "
                   "disagree with, so there is nothing to adjudicate."),
        changes_my_mind=("Nothing -- there is no second measurement."),
    ),
    dict(
        command="sized",
        case="22/0",
        verdict="convention",
        predicts=None,
        davinci=2_412_748_524,
        klayout=2_413_353_109,
        why=("An ANISOTROPIC size of a SLOPED edge has no single answer "
             "the construction forces: the corner cap is an "
             "implementation choice, and the reference does not document "
             "which one it makes."),
        reasoning=("Every rectilinear shape in the case agrees exactly. "
                   "The whole 604,585 dbu^2 is one right triangle's 45 "
                   "degree corner, and the two constructions part company "
                   "at the second cut point, not at the edge offset. "
                   "Held to the measured gap, so it cannot grow; the "
                   "count and the bounding box still match exactly."),
        changes_my_mind=("A documented construction for the reference's "
                         "anisotropic corner. All 56 `.sized(` sites in "
                         "the three deck trees are Manhattan, where the "
                         "two agree exactly."),
    ),
    dict(
        command="sized",
        case="25/0",
        verdict="convention",
        predicts=None,
        davinci=2_486_364_641,
        klayout=2_486_365_642,
        why=("The octagon cap is d*tan(22.5 deg) = d*(sqrt(2)-1), which "
             "is IRRATIONAL: no integer cut point is exactly right, so "
             "the construction cannot prefer either answer."),
        reasoning=("One dbu on each of two cut points, 1,001 dbu^2 in "
                   "total. davinci takes the value with `isqrt` and "
                   "rounds once, half away from zero; the reference uses "
                   "a float the integer-only rule forbids. At the "
                   "campaign's own tol=1 the comparison is WITHIN_TOL."),
        changes_my_mind=("A rule that named the rounding direction would "
                         "make one of the two answers wrong; chapter 08 "
                         "raises this as Q11 and it is still open."),
    ),
    # ---- the edge-pair conversions. Every RAW `polygons` category is
    # exact; what follows is the two MERGES over identical raw rings,
    # and which edge of a symmetric pair is "first".
    dict(
        command="polygons",
        case="layer_222_0",
        verdict="convention",
        predicts=None,
        davinci=(24236296, [-50, -50, 206050, 8050]),
        klayout=(24237513, [-50, -71, 206050, 8050]),   # KLayout 0.30.9 re-run (native build and wheel agree), 15 Dec 2026
        why=("`a.width(0.5, angle_limit(180)).polygons(0.05).merged`: "
             "one raw ring -- exact on both engines -- is a SELF-"
             "INTERSECTING quad, because the 50 dbu enlargement of a "
             "skewed corner pair moves its two connecting edges across "
             "each other. A bow-tie has no area the construction "
             "predicts: its two lobes wind opposite ways."),
        reasoning=("The reference's merge fills both lobes (a non-zero "
                   "rule: the small lobe reaching y = -71 survives, so "
                   "its bbox is 21 dbu lower); davinci's union keeps the "
                   "positively wound lobe only, 1,218 dbu^2 less. Every "
                   "other difference in the category is a pinch. The "
                   "union's fill rule for a self-intersecting input ring "
                   "is protected merge code and is NOT changed here; it "
                   "is an open question for the user, because a deck's "
                   "`.polygons(e)` on a skewed pair covers less under "
                   "davinci."),
        changes_my_mind=("A ruling that davinci's union should fill by the "
                         "non-zero rule -- then this becomes a defect in "
                         "`compute/union.py`, not a convention, and this "
                         "entry goes."),
    ),
    dict(
        command="polygons",
        case="layer_266_0",
        verdict="convention",
        predicts=None,
        davinci=4523000,
        klayout=4522500,
        why=("`a.space(0.5, square).polygons.merged`: the metric block's "
             "two corner-to-corner pairs make two quads with a diagonal "
             "side each, and the diagonals cross at a half-integer point."),
        reasoning=("Same count (8), same bbox; the reference rounds the "
                   "crossing one way and davinci's union the other, 500 "
                   "dbu^2 of 4.5 million. Both raw quads are exact."),
        changes_my_mind=("A rule naming the rounding direction of a merged "
                         "intersection (as decision 309 did for layer_262_0)."),
    ),
    dict(
        command="first_edges",
        case="symmetric_split",
        verdict="convention",
        predicts=None,
        davinci="for a pair of TWO polygons (space, isolated) the edge of the "
                "polygon met first; for one polygon's two edges the reference's "
                "own pick (since decision 349)",
        klayout="the box scanner's first edge: for two polygons the one its "
                "local processor visits first, differing between space and "
                "isolated over the same two edges",
        why=("KLayout keeps as a pair's first edge the object its box scanner "
             "reports first. For two edges of ONE polygon that is the edge "
             "earlier in the polygon's stored order (up to 100 edges) or the "
             "scanner's sweep order (above), and davinci replays it exactly "
             "(checks/pipeline.cpp, one_polygon_order; test_first_edges_pick "
             "holds it on scenes that tell the rules apart). For two "
             "polygons the order follows the reference's local processor -- "
             "which subject it visits first -- measured to flip between "
             "`space` and `isolated` over the same geometry."),
        reasoning=("The owner ruled any fixed pick fine for a two-polygon "
                   "pair (15 Dec 2026: 'for space, it should randomly pick "
                   "one and give the other'); no deck reads the split of a "
                   "space or isolated pair. The union of first and second is "
                   "compared exactly on every category, and the one-polygon "
                   "split exactly against the reference's own lists."),
        changes_my_mind=("A rule for the reference's visiting order of two "
                         "polygons that holds on its own answers -- then the "
                         "two-polygon split follows it too."),
    ),
    dict(
        command="first_edges",
        case="scanner_split",
        verdict="convention",
        predicts=None,
        davinci="the kernel's candidate order for the 27 single-layer "
                "edge-receiver pairs (width_e, space_e)",
        klayout="the box scanner's visiting order for the same 27 pairs",
        why=("A single-layer check on an EDGE receiver yields asymmetric "
             "pairs in the scanner's own order, which group 7 already "
             "stores `unordered`; the split inherits that."),
        reasoning=("Only the union is comparable, and it is compared "
                   "exactly; each engine's first and second together are "
                   "the pairs' edges."),
        changes_my_mind=("As for symmetric_split: a documented rule for "
                         "which edge of such a pair is first."),
    ),
    dict(
        command="second_edges",
        case="symmetric_split",
        verdict="convention",
        predicts=None,
        davinci="for two polygons the edge of the polygon met second; for one "
                "polygon's two edges the reference's own pick",
        klayout="the box scanner's second edge: for two polygons the one its "
                "local processor visits second",
        why=("The other half of first_edges/symmetric_split: the edge the "
             "reference's scanner reports second, which for two polygons "
             "follows its local processor's visiting order."),
        reasoning=("As for first_edges/symmetric_split: one edge per pair, "
                   "the one-polygon split exact against the reference's own "
                   "lists, the two-polygon split a fixed pick the owner ruled "
                   "fine, the union of the two sides exact on every category."),
        changes_my_mind=("As for first_edges/symmetric_split: a rule for the "
                         "reference's visiting order of two polygons."),
    ),
    dict(
        command="second_edges",
        case="scanner_split",
        verdict="convention",
        predicts=None,
        davinci="the kernel's candidate order for the 27 single-layer "
                "edge-receiver pairs",
        klayout="the box scanner's visiting order for the same 27 pairs",
        why=("The other half of first_edges/scanner_split."),
        reasoning=("As for first_edges/scanner_split: only the union is "
                   "comparable, and it is compared exactly."),
        changes_my_mind=("As for symmetric_split: a documented rule for "
                         "which edge of such a pair is first."),
    ),
)


def by_command():
    """The registry keyed by command.

    Returns
    -------
    dict
        Command name to the tuple of its entries, in fixture order.
    """
    out = {}
    for entry in DIVERGENCES:                       # loop-ok: fixed set
        out.setdefault(entry["command"], []).append(entry)
    return {k: tuple(v) for k, v in out.items()}


def with_verdict(verdict):
    """Every entry carrying one verdict.

    Parameters
    ----------
    verdict : str
        One of :data:`VERDICTS`.

    Returns
    -------
    tuple
        The matching entries.
    """
    return tuple(e for e in DIVERGENCES if e["verdict"] == verdict)
