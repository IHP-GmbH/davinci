# Known differences from KLayout 0.30.9

Davinci's reference is KLayout 0.30.9 in deep mode: every rule of the IHP SG13G2 and GF180MCU decks is compared with the
reference deck's own report, marker by marker, on full chips and on the decks' test layouts. The differences below are
deliberate or come from the reference itself. Each has an identifier; a test that keeps one of them names it.

A marker comparison has two steps: every marker of one tool must touch a marker of the other (both ways), and for rules
that write exact geometry the merged markers must agree within one database unit. Marker counts are not compared.

## Spacing beside a wide shape

| id | what differs | rules |
|---|---|---|
| KI-A2-01, KI-A2-02, KI-A2-03, KI-A2-04 | **Davinci reports, KLayout does not.** A two-layer spacing check between a layer and the wide part of the same layer (`metal.separation(wide, d, ...)`), or against a layer whose edge runs collinear with the receiver's own: KLayout lets the other layer's copy of the receiver's own edge shield the pair across the gap, so a real gap goes unreported (KLayout's `transparent` mode reports it). Davinci never lets a shape's own outline shield its pairs. For NBL.c and NBL.d, some of these extra markers repeat a gap already reported or lie inside one nBuLay shape: check them on the layout. | IHP SG13G2 M1–M5.e, M1–M5.f, TM2.bR, NBL.c, NBL.d; GF180MCU MDN.5b |
| KI-TW-01, KI-TW-02 | **KLayout reports, Davinci does not.** The same checks never measure a shape against its own outline drawn on the other layer across one of its own slots or notches (a gap inside one merged shape). KLayout pairs the two sides of such a slot. | the same IHP SG13G2 rules; GF180MCU MIM.1, MIMTM.1 |

## Deep mode in the reference

| id | what differs | rules |
|---|---|---|
| KI-DS-01, KI-DS-02, KI-DS-03 | KLayout's deep mode splits a polygon where it meets a cell boundary and reports a marker its own flat mode does not, or misses one its flat mode reports. Davinci follows merged semantics, as KLayout's flat mode does. | IHP SG13G2 NW.b1; GF180MCU M2.2b, HRES.12a, LPW.2a_LV, LPW.2a_MV |
| KI-DS-04 | KLayout's deep mode counts the area of a density layer again where placements overlap: on IHP SG13G2 rdiv its GatPoly area is 20.64 um2 in deep mode against 6.88 um2 in its own flat mode. Davinci measures the merged area, as KLayout's flat mode does; the chip area agrees. | IHP SG13G2 GFil.g (rdiv) |
| KI-U-04 | Under an oblique or magnified placement KLayout's deep mode measures each shape in its own cell frame, where its corners are off the grid, and decides inside and outside parts per cell. Davinci measures the placed shapes. | any command on such placements |

## Which edge of a one-layer pair is first

`first_edges` / `second_edges` hand a pair out in its own order, as KLayout does. For two edges of one polygon (`width`,
`notch`) Davinci reproduces KLayout's pick exactly: the edge its box scanner reports first -- the earlier edge in the
polygon's stored order up to 100 edges, the scanner's sweep order above. Both sides together are always the same edges.

| id | what differs | rules |
|---|---|---|
| KI-ORD-01 | A `space` or `isolated` pair of TWO polygons: Davinci puts the edge of the polygon it meets first first; KLayout's choice follows its local processor's visiting order (it differs between `space` and `isolated` over the same two edges). No deck reads the split of such a pair. | none in the decks |
| KI-ORD-02 | A layout whose cells are placed turned or mirrored at right angles is checked flat by Davinci, so a one-polygon pair is split in the top frame -- KLayout's flat answer; KLayout's deep mode splits it in the cell's own frame. Where a rule reads one side alone (an end-of-line chain), a jog next to a polygon's first vertex can then decide differently: the GF180 contact test case's CO.6a, 2 markers in two cells placed at 90 degrees. | GF180 CO.6a, V1-V4.3c, V1-V4.4b, MT30.6 (no marker on the full chips compared) |

## Faults and limits of the reference (unit level)

| id | what differs |
|---|---|
| KI-U-01 | A two-step sizing (closing minus input) on a curve: KLayout's second step moves by more than one database unit when its first step moves by one. Each step alone agrees within one unit. |
| KI-U-02 | Edge cover (`outside`, `not_outside` on edges): KLayout drops a crossing that falls off the grid. |
| KI-U-03 | `raw()` edges: KLayout reports a repeated, coincident edge once. |
| KI-U-05 | Reference limits, not differences: KLayout's net shapes box an oblique rectangle, and it cannot read markers beyond 32-bit coordinates. |
| KI-U-06 | One-layer `space` on sloped edges: KLayout reads the merged polygons' edges through its edge merge, which joins two consecutive edges into one when their shared vertex lies within half a database unit of the line through their outer ends, and measures the joined edge. Davinci measures the polygon's own edges (as KLayout's `isolated` and raw checks do). |

## Maximal rules (IHP SG13G2)

| id | what differs |
|---|---|
| KI-MAX-01, KI-MAX-02 | The maximal rules are off by default and judged by the design rule manual's wording, on the deck's own maximal test layouts. KLayout's extra-rules deck is not their reference. Regular rules on the same layouts are compared like everywhere else. |
