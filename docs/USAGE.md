# Using Davinci

This guide describes the Davinci 1.4.0 API. What a command accepts depends on the receiver
and the options, and the restrictions stated beside each command are part of its
contract; where a capability is not yet built, the guide says so.

**[Back to the README](../README.md)** · **[Building](BUILDING.md)** · **[Contributing](../CONTRIBUTING.md)**

---

## Contents

0. [A first run](#0-a-first-run)
1. [The mental model](#1-the-mental-model)
   - [Where the work runs, and dependencies](#where-the-work-runs-and-dependencies)
2. [Opening a layout](#2-opening-a-layout)
3. [Reading a layer](#3-reading-a-layer)
4. [The column blocks](#4-the-column-blocks)
5. [Bounding boxes, and the whole-layer answers](#5-bounding-boxes-and-the-whole-layer-answers)
6. [Building geometry](#6-building-geometry)
7. [Selecting rows](#7-selecting-rows)
8. [The interaction map](#8-the-interaction-map)
9. [Interaction groups](#9-interaction-groups)
   - [Connectivity: `connect`, `nets`, the property constraints, `antenna_check`](#connectivity)
10. [The hierarchical merge](#10-the-hierarchical-merge)
11. [Flattening, when you actually want it](#11-flattening-when-you-actually-want-it)
12. [Writing a report](#12-writing-a-report)
13. [Writing a layout](#13-writing-a-layout)
14. [Labels](#14-labels)
    - [Properties: `evaluate`, `selected_if`, `merged_props`, `evaluate_nets`](#properties)
15. [Settings](#15-settings)
16. [Memory and lifecycle](#16-memory-and-lifecycle)
17. [Logging](#17-logging)
18. [Not built yet](#18-not-built-yet)

---

## 0. A first run

The repository ships a five-rule deck and a tiny layout to run it on,
[`examples/quick_start.py`](../examples/quick_start.py) and `examples/example.gds`
(metal1 on 8/0, via1 on 19/0, one deliberate violation per rule):

```bash
cd examples
python quick_start.py     # writes drc.lyrdb: one marker under each of M1.1 M1.2 M1.4 V1.3 V1.1
```

Open `drc.lyrdb` in KLayout's marker browser, beside `example.gds`, to see each marker
on its shape. The sections below explain what each line of that script does; the
examples in §2 open the same file, so they can be pasted into a Python prompt started
in `examples/`.

## 1. The mental model

Three ideas explain most of the API.

**A layer *is* its arrays.** There is no shape object and no per-polygon Python
class. A polygon layer holds one ragged vertex stream — `x`, `y`, `sizes` — and
`sizes` is what cuts it into rings. Those arrays are NumPy views straight onto the
engine's own buffers; nothing was copied.

**A polygon is stored once**, in its own cell's coordinates, however many times that
cell is placed. The engine answers most commands from the layer's merged region in
the top cell's frame, built once per layer, and keeps an answer at stored size where
it can prove that is enough.

**The flat projection is a question, not a state.** You can ask what the design
covers without ever materialising it — and when you genuinely want it flat,
`flatten()` gives you that as a separate layer, leaving the original untouched.

### Where the work runs, and dependencies

C++ reads the layout and holds the hierarchy, and does the geometry work on the CPU —
the geometry core in the second extension, `davinci._kernel`. Every command runs when
it is called and returns a finished result. On a run that may use a GPU (`settings.device` `"auto"`, the default, or `"gpu"`)
the eligible large one-layer `space` / `isolated` checks and net extractions are
offered to an optional OpenCL device, where its measurements predict a saving;
everything else runs on the CPU as on a CPU run.

**What the C++ commands answered.** A run prints, at exit, a summary to stderr — the
calls answered in C++, by command — and
`davinci.cpproute.route_counts()` returns the same counts as
`{"cpp": {name: n}, "fallback": {name: n}}`; `fallback` counts calls
refused by the command interface.
`davinci.cpproute.log_summary()` writes the same counts on demand as `[ROUTE]` lines,
with the hierarchical answers and refusals and the totals of instrumented builds.
Instrumented region builds and cached host-view builds emit `[FLAT]` lines on
stderr naming the layer, command and reason, with size, time and memory
(`DAVINCI_FLAT_LOG=0` silences them). Direct polygon `flatten()` calls and
property-row projections do not emit these events and are not counted in those totals.

**Dependencies.** `pip install .` (from `python/`) installs Davinci with NumPy, its only
Python runtime dependency. Read columns and answers are NumPy arrays or the
engine's own column views: the extraction's `net_ids`, the `ortho` / `ring` columns,
the bounding-box arrays, `multiplicity` and the interaction tables included.

[The C++ route](internals/cpp_route.rst) is the page on what the C++ commands answer
and how a command reaches them; [Settings](guide/settings.rst) lists every setting.

## 2. Opening a layout

```python
import davinci

layout = davinci.Layout("example.gds")       # GDSII or OASIS -- the magic decides
```

The format is settled by the **first bytes**, not the file name. A corpus really
does contain GDS files named `.oas`; both are read, and the disagreement is logged.

```python
# inputs: layout
layout.top_cell        # the settled top, as a name
layout.cell_count      # cells in the file
layout.dbu             # database units per micron, e.g. 1000
layout.path            # what was opened
layout.coord_width     # "int32" or "int64" -- the run's integer width
layout.max_abs_coord   # the widest coordinate seen
layout.totals()        # (polygons, edges) over every cell's local geometry
```

**Multiple tops are a hard stop, on purpose.** The top decides every downstream
answer, so the engine refuses to pick one for you:

```python
layout = davinci.Layout("design.gds", top_cell="TOP")
```

Three derived structures come with the open:

```python
# inputs: layout
layout.cell_graph      # CSR held in C++ (indptr, indices, data): rows = referenced cell, cols = parent
layout.hier_depth      # uint8 depth per cell, from the chosen top
layout.variant_matrix  # exact transforms per cell-transform variant
```

### Cells

```python
# inputs: layout
layout.cells.size                  # how many
layout.cells.names                 # every name, in cell-id order
layout.cells.name(7)               # one name
layout.cells.with_geometry(5, 0)   # how many cells hold geometry on this layer
layout.cells.with_labels(63, 0)    # how many hold labels on it
layout.cells.local_polygons[3]     # a cell's OWN polygon count (an array, per cell)
layout.cells.local_vertices[3]
```

`with_geometry` reports what the engine currently **holds**, not what it once
decoded — so it tracks reads and releases.

### The placement tables

Emitted at open, as zero-copy columns, exactly as the file states them:

```python
# inputs: layout
layout.instance_columns()        # one row per SREF
layout.array_instance_columns()  # one row per AREF -- columns/rows/steps kept SYMBOLIC
layout.cell_trans_columns()      # the uniquified (cell, transform) variants
layout.variant_edges()           # the deduplicated parent -> child edge list
```

**An AREF is never expanded** into one row per element. A 200×200 array is one row
carrying its lattice; the geometry questions are answered by arithmetic on that
lattice instead.

## 3. Reading a layer

Opening a file decodes no layer. Reading a layer does — asking for it decodes it.

**A read is NOT merged, ever.** The rows come back exactly as the file
stores them: overlapping shapes stay separate rows, and duplicates stay
duplicates. Most geometry commands nevertheless apply merged semantics when
they consume the layer, through a cached merged view, as the reference does;
`raw()` switches that off where a command must see the rows separately, and
`layer.merged()` ([§11](#11-flattening-when-you-actually-want-it)) gives you the
merged layer itself.

> This differs from KLayout, deliberately. Its `input(l, d)` hands back
> a region with merged semantics already applied and you need `.raw` to
> see the stored rows; `read_layer` is always the stored rows.

```python
# inputs: layout
layer = layout.read_layer(5, 0)      # layer 5, datatype 0 -- AS STORED

layer.lay_type        # "polygon"
layer.layer, layer.datatype
layer.coord_dtype     # int32 or int64 -- one width for the whole run, always a numpy dtype
layer.valid           # False once forgotten

layer.size            # polygons -- an int
```

The read is complete when `read_layer` returns. Deck calls are synchronous,
but a union can keep its operands until a later command or column access
needs its polygon rows. That access can incur the cost or raise an error.
See [the execution model](execution/index.rst).

The geometry:

```python
# inputs: layer
layer.x, layer.y      # the ragged vertex stream
layer.sizes           # vertices per polygon -- and therefore edges, the ring closes implicitly
layer.offsets         # exclusive scan of sizes, total as its last row

layer.vertices_of(0)  # (N, 2) coordinates of one polygon -- the supported way to read
layer.edges()         # (x1, y1, x2, y2) of the rows AS STORED, placed in the top frame, built on demand
edge_layer = layer.to_edges()  # the MERGED boundary, as a registered edge layer
```

**A selection may answer as a reference** (`interacting`, `inside`,
`outside`, ... do): no geometry is copied. A reference's owner may be
the receiver's merged flat view. Its `x` / `y` / `offsets` are the **owner's**
columns while `sizes` / `starts` describe the selected rows, so the three
columns are not one stream.

`vertices_of(i)` reads stored-frame coordinates without projecting placements.
`flatten()` of a selection of a read layer exports the selected polygons in the
top cell's frame: a selected row of a child cell comes out once per placed copy
(on the demo layout of the guide, the child's one square selected alone flattens to
its six placed copies), and an empty selection flattens to an empty layer. Its
answer owns a stream: `flat.x` / `flat.y` / `flat.sizes` describe those polygons
(§13).

A polygon's backing edges are **not** a table: storing them writes every interior
vertex twice and needs an owner column beside it — 24 bytes per edge against 8 per
vertex — so `edges()` derives them transiently, one edge per stored vertex of each
placed copy, in the top cell's frame. `to_edges()` is the
explicit materialising command, and it has **merged semantics**: its edges are the
boundaries of the receiver's merged polygons, so a wall between two abutting rows is
not an edge and a keyhole's cut line is dropped (`raw().to_edges()` projects the drawn
rows). Its result owns `edge_array`, carries polygon ids, and receives a fresh
registry id so `edge_layer.select(rows)` is an `edge_ref`.

**Row `j` ends at vertex `j`.** That is the one implicit-edge convention of
`edges()`, so each ring's row 0 is its *closing* edge — arriving at the ring's first
vertex from its last. `edges()` and `to_edges()` are different streams and agree only
on rows that neither overlap, abut nor carry a cut line; both accept a polygon
reference.

**A second read of a live layer is refused.** Two handles onto one buffer is the
shape of a use-after-free, so the engine declines rather than handing out the second.

## 4. The column blocks

```python
# inputs: layer
pa = layer.polygon_array
pa.cell_trans_id   # uint32 owning variant, per polygon
pa.vertex_count    # uint32 vertices in this ring
pa.ortho           # bool: is every edge axis-aligned
pa.ring            # bool: does this outline enclose a hole
```

`ortho` and `ring` are derived once, the first time either is read, because almost
every check wants them and recomputing either is a vertex pass each time.

**Neither format has a hole record.** A polygon with one arrives as a single closed
outline with a *cut line* stitched from the outer boundary to the inner, so the loop
visits one vertex twice. That repeated vertex is the only marker there is, and
`ring` is what reports it. Nothing is removed or reordered — the cut stays exactly
where the file put it.

`EdgeArray`, `EdgePairArray` and `TextArray` are the blocks for the other layer
types; a reader only ever makes rings, so an edge layer comes from an operation
and an edge-pair layer from a distance check ([§6](#6-building-geometry)).

## 5. Bounding boxes, and the whole-layer answers

```python
# inputs: layer
layer.local_bbox_array   # per variant: what its OWN geometry spans
layer.deep_bbox_array    # per variant: what its whole SUBTREE spans
```

Both are one row per cell-transform variant:

```python
# inputs: layer, variant_id
b = layer.deep_bbox_array
b.x_ll, b.y_ll, b.x_ur, b.y_ur
b.has                    # bool: does this variant's subtree carry any of this layer
b.of(variant_id)         # one box
```

The deep boxes are computed by a level pass, never by expanding placements — an
array contributes its span arithmetically, so a 200×200 lattice costs two minima and
two maxima rather than 40,000 placements.

### The three commands that return a value, not a layer

```python
# inputs: layer
layer.area()          # ScaledInteger -- the exact total, in square microns
layer.bbox            # Box -- the whole layer's box, or an explicitly empty one
layer.is_empty()      # bool -- are there any rows at all
```

`bbox` is a **property** and `is_empty` is a **method**, because that is how the
PDK decks spell them (`chip_bbox = CHIP.bbox`, `seal_l_l1.is_empty()`). `bbox`
accepts a polygon layer OR an edge layer, and bounds both endpoints of every edge,
so `layer.bbox == layer.to_edges().bbox`.

**`area` splits on its arity.** With no argument it is the whole-layer reduction
above. With one or two bounds it is the FILTER and delegates to
`Layer.with_area`, returning a layer — which is what
`contbar.area(0.0, cntb_a1_area)` in a deck means. KLayout keeps the same two
meanings under `Region#area` and `with_area`, and so does this.

```python
# inputs: layer, part, whole
total = layer.area()
total.value           # int -- exact, in square DBU
total.microns         # Fraction -- exact, in square microns
part.area() / whole.area()      # Fraction -- the deck's ratio, unrounded

selected = layer.area(0.0, 0.5)  # a polygon_ref, NOT a number
```

Area follows the integer DBU convention: each polygon's doubled area is floored
to whole square DBU before the sum, and `.microns` converts that integer exactly —
it does not recover a discarded half square DBU. Nothing here is a float. An area's total in square microns is rarely a
representable one, and every deck use of it is a ratio where the scale cancels —
so the value carries an integer numerator beside its scale and divides only when
asked, exactly.

```python
# inputs: layer
box = layer.bbox
box.empty                  # True when the layer has no vertex to bound
box.coords_dbu             # (x_ll, y_ll, x_ur, y_ur) integers, or None
box.width, box.height      # ScaledInteger, microns, exact
box.left, box.bottom, box.right, box.top
str(box)                   # "(0,-0.003;0.105,0.02)", or "()" when empty
```

**An empty box is not the point box at the origin.** A layer with no vertices has
no box and says so; `(0,0,0,0)` is a real answer a different layer really gives.
The corners are coordinates copied straight out of the columns — no difference is
taken to build one — so a layer spanning the whole signed range reports it exactly.

**Object emptiness is not geometric emptiness.** `is_empty()` asks whether there are
ROWS, and answers from the row count without reading a coordinate. A row with no
vertices has an empty bounding box; a point or collinear row has the bounding box of
its coordinates (a point, or a zero-width or zero-height box), even though its area is
zero.

## 6. Building geometry

Everything above answers a question ABOUT a layer. These commands make a new
one: the result owns its coordinates, registers at birth with a fresh id, and is
an ordinary polygon layer in every way — the same accessors, the same filters,
the same report path. (The result holds a C++ geometry handle and builds its
columns only when something reads them.) `xor`, `extended_out`,
`start_segments` / `end_segments` and the rest of the family are in
[SYNTAX.md](SYNTAX.md).

```python
# inputs: layout, f
from davinci import octagon_limit
a, b = layout.read_layer(55, 0), layout.read_layer(56, 0)

a & b            # intersection            a.and_(b)
a - b            # difference              a.not_(b)
a | b            # union of coverage       a.or_(b)
a.join(b)        # CONCATENATION -- not merged, not deduplicated.
                 # Merging it would make it `or`. See section 11 for
                 # which commands merge their output and which do not.

a.sized(0.5)                      # grow by 0.5 um, square corners
a.sized(-0.3)                     # shrink
a.sized(0.5, 0.25)                # x and y by different amounts
a.sized(0.5, octagon_limit)       # a corner mode, imported from davinci

a.extents()      # one bounding box per object, as a layer
a.holes()        # the holes inside the polygons, as polygons
a.corners(-90.0) # 2x2 dbu markers on the convex corners
a.middle()       # a 2x2 dbu marker on each row's bounding-box CENTRE

e = a.to_edges()
e.extended(0, 0, 0.5, 0.5)   # each edge extruded: begin, end, outside, inside
e.extended(inside=0.5)       # the same four, by name
e.extended_in(0.5)           # exactly extended(0, 0, 0, d)
e.join(f)                    # edges concatenated
e | f                        # edges merged, coincident parts collapsed
e & f                        # the parts of e's edges COINCIDENT with f's
e - f                        # the parts of e's edges on NONE of f's
```

**`and`, `or` and `not` are Python reserved words**, so the OPERATORS are the
surface — `a & b`, `a | b`, `a - b` — and `and_`, `or_`, `not_` are the named
aliases, following `in_`. There is no `a.and(b)`: it is a SyntaxError, not a
naming preference.

**`join` is not `or`.** `join` concatenates rows and leaves them overlapping;
`or` unions coverage. `a.join(a)` has twice the rows of `a`; on a flat layer
`a | a` has the merged rows of `a`. Both cover the same ground, so only a COUNT
or a raw area shows the difference — which is exactly why they are two
commands. (On a hierarchical operand pair the answer is the geometry core's
pieces, or stored rows the engine keeps at stored size, read merged by later
commands; see SYNTAX.md §2.)

**On two edge layers the three booleans are about COINCIDENCE, not area.** Two
edges that merely cross contribute nothing; what `e & f` keeps is the parts of
`e`'s edges that lie ON `f`'s edges, and `e - f` the parts that lie on none of
them — KLayout's `Edges#&` and `Edges#-`, replayed exactly from the committed
oracle. Three facts decide every answer, and each has a test in
`testing/unit/test_cmd_and.py` rather than a sentence here:

- **Each operand is wound on its own first.** Two coincident edges of ONE
  operand running opposite ways cancel and neither reaches the operator — the
  raw edges of two abutting boxes hold their shared wall twice, and
  `(box1 + box2).to_edges() & other` finds nothing on that wall. Three copies
  net to one and survive. A caller who calls `merged()` on an operand first
  changes nothing.
- **Between the operands direction is not compared.** An edge of `f` running
  the other way along an edge of `e` is coincident all the same, which is what
  `comp.not(poly).edges & tgate.edges` relies on: the gate's edge and the
  source/drain's edge share a line with material on opposite sides.
- **The answer runs the receiver's way.** `e & f` and `f & e` cover the same
  points with opposite directions; `e | f` is a fresh merged collection with a
  direction of its own.

`e & f` and `e - f` are answered in C++, one line at a time, on the same three
facts (abutting kept stretches joined into one edge).

`edges & region` is a different command again — edge CLIPPING: with an edge receiver
and a polygon argument, `edges & region` keeps the parts of the edges inside the
region, boundary included, and `edges - region` the parts strictly outside. A
polygon receiver with an edge argument, or a mixed `|`, is refused with a
`TypeError` rather than guessed at.

```python
# inputs: a
from davinci import diamond_limit, octagon_limit, square_limit
from davinci import acute_limit, no_limit
a.sized(0.2, "square_limit")      # the string spelling works too
```

**The corner modes are miter CAPS.** Each offset edge's foot is extended by
`d · tan(θ/2)` before the two are joined, where θ is the mode's bend angle:
`diamond_limit` 0°, `octagon_limit` 45°, `square_limit` 90° (the default),
`acute_limit` 135°, and `no_limit`. A corner whose full miter needs less than
that lands on the miter point; one that needs more is cut at the cap. The
modes act on the side the offset OPENS -- a convex corner under growth, a
concave one under a shrink; on the side it closes there is no mode to choose.

**A shrink keeps what the offset leaves.** A feature thinner than twice an
inward offset is consumed -- a 4 um square offset by -5 um is nothing, and so
is a 1 um line under `sized(-0.6)` -- and a feature that is PART of a shape is
consumed on its own: a U whose base is thinner than twice the offset comes back
as its two arms, a plate with a slit as the cores on either side of it, a
dumbbell as its two heads. That is the reference's answer and it is reached the
reference's way: at every corner the offset closes, the outline runs from one
offset foot back through the original vertex to the other, and the self-union's
positive-winding rule -- covered means winding at least one -- cancels every
loop that winds against the material. `(metal - slit).sized(-15).sized(15)` and
`vias.sized(+d).sized(-d)` therefore mean what the decks that write them mean.

**`middle` and `extents` do not merge their output.** `middle()` returns one marker
per object and `extents()` one bounding box per object, degenerate boxes included.
That is measured, not chosen: nineteen edges give the reference nineteen `middle`
markers even where four of them overlap. One marker per row is also what the command
is for — a deck measuring a pad pitch needs both pads.

**Under bending placements the cell's own frame is the measure.** Where copies of a
cell are placed with a rotation off the quarter turns or with a magnification, and
lie apart from one another, `extents`, `extent_refs`, the box, square and
rectilinear predicates, the corners, rounded corners, area, perimeter and `middle`
are measured in each cell's own frame, as KLayout does in deep mode, and `move` /
`moved` act in each copy's cell frame.

**Merged semantics applies where the reference applies it**, and that is almost
everywhere: `and`, `not`, `or`, `sized`, `holes`, `extents` and `corners` merge the
receiver first, and so do the row filters, the relations, `with_holes`, the edge
filters and relations and `to_edges`. `join` concatenates stored rows. Polygon
membership respects the raw or merged semantics of each operand. A merge
CHANGES THE VERTEX SET, which is why `corners` on ten stored rings reports
seven concave corners and not the six the stored vertices have.

**`raw()` is the escape from merged semantics, and it is the reference's.** Output
merging is command-specific -- `extents`, `middle` and the `extended` family keep
individual output objects, `join` concatenates rows -- and `polygons(e)` keeps its
computed marker rows reachable through `raw()`: two `space` markers meeting at a
corner become one polygon once `polygons(0.001)` has enlarged them -- and one polygon straddling a boundary is `inside` nothing,
where each marker alone might be. `raw()` hands back the rows as the command
computed them, before that merge, and every command then reads them AS IS: each
row alone in `inside`, `interacting` and the row filters, each counted, each
sized on its own with the results left unmerged, its own corners in `corners`
and `with_angle`. That is `merged_semantics = false` in the reference, measured
on it command by command, and it is what gf180's `NAT.6` writes:

```python
# inputs: nets, nat
from davinci import props_ne
markers = nets.space(20, prop_constraint=props_ne, transparent=True).polygons(0.001)
markers.raw().inside(nat)         # each marker alone: the one nat contains
markers.inside(nat)               # the merged L straddles nat's edge: nothing
```

On a layer nobody post-merged -- a read layer, a `join`, a boolean's result --
`raw()` is a reference over all of its rows, flagged. The state does not travel:
a select, a sizing or a boolean of a raw layer is a clean layer holding the rows
the raw operation produced, exactly as the reference's results come back clean;
only `join` keeps its left operand's state, as `+` does there. A distance check
on a raw layer is REFUSED: the reference measures each raw polygon against
itself and the others, inner edges and cut lines included, and this engine
measures the merged region, so the answer would differ rather than merely cost
more. No shipped PDK deck checks a raw layer.

**A generated layer is indistinguishable from a read one.** Same ragged vertex
stream, same per-polygon columns, holes written the same way — one outline with
a cut line back to the outer boundary — and the same clockwise winding. That is
what lets a boolean's result be a boolean's operand.

```python
# inputs: m1, m2, blocked, rep (a report, section 12)
metal = (m1 | m2).sized(0.15) - blocked
metal.size, metal.area(), metal.bbox      # an ordinary layer
rep.add_output(metal, category="M1.5", description="...")
```

**Rule values are microns**, converted once from their printed digits and
rounded half away from zero — never through a float.

## 7. Selecting rows

A select keeps some of a layer's rows and changes no coordinate. The answer is a
REFERENCE — a `polygon_ref` or an `edge_ref` — which owns nothing, names the rows
it kept, and is an ordinary layer everywhere else. A select of a select stays one
hop. Under merged semantics a filter or a relation reads its receiver's merged view,
built once per layer, and the rows it names are that view's; on a `raw()` receiver
they are the stored rows. `select(rows)` names exactly the rows you give it.

```python
# inputs: layout
a, b = layout.read_layer(55, 0), layout.read_layer(56, 0)

a.interacting(b)          # shares at least one point with b
a.inside(b)               # lies wholly inside b's merged region
a.outside(b)              # shares no AREA with b -- a touch is still outside
a.covering(b)             # wholly encloses a row of b, sharing area
a.overlapping(b)          # shares non-zero area
a.in_(b)                  # its ring is one of b's values, exactly
```

Each has a `not_` twin, and `select_inside` / `select_not_inside` are `inside` and
`not_inside` under the reference's in-place names. `interacting`,
`not_interacting`, `covering` and `not_covering` also take a partner COUNT — one
bound for `>= N`, two for a closed window, and the count is over the argument's
MERGED polygons, as the reference counts them — two abutting argument boxes are one
partner.

```python
# inputs: a, b
a.interacting(b, 2)       # at least two distinct partners
a.interacting(b, 1, 2)    # one or two, both bounds inclusive
a.not_interacting(b, 1, 1)   # count < 1 OR count > 1 -- not the plain complement
```

### Filtering polygons by what they measure

These keep rows by a number or a shape rather than by a relation to another
layer. They are per-row over the receiver's merged polygons (the stored rows under
`raw()`), they change no coordinate, and the answer is a `polygon_ref` like every
other select.

```python
# inputs: a
a.with_area(0.5, 2.0)             # area in square microns
a.with_perimeter(4.0, None)       # perimeter in microns
a.with_bbox_width(None, 3.0)      # the X extent of the bounding box
a.with_bbox_height(1.0, 2.0)      # the Y extent
a.with_bbox_max(2.0)              # the LARGER of the two sides, exactly
a.with_bbox_min(0.5, None)        # the smaller of the two
a.with_holes()                    # at least one hole -- see below
a.without_holes()                 # none at all

a.with_area_ratio(1.270, 1.276)         # bbox area / polygon area
a.with_bbox_aspect_ratio(1, 1)          # larger bbox side / smaller
a.area_ratio(1.270, 1.276)              # the deck spelling of the same two
a.bbox_aspect_ratio(1, 1)

a.squares()                       # four points, axis-parallel, w == h
a.rectangles()                    # four points, axis-parallel
a.rectilinear()                   # every edge axis-parallel
a.non_squares(); a.non_rectangles(); a.non_rectilinear()
```

Every one of the `with_*` filters has a `without_*` twin, which is the PLAIN
COMPLEMENT of the same window and never a second predicate. One bound is an
EXACT match; two are `(min, max)` with `None` for an open bound.

**There are two window conventions and both are the reference's.** A LENGTH or
an AREA window is half-open — `min <= v < max`, so a row exactly on the upper
bound is dropped. A RATIO window closes BOTH ends, because the reference
registers its ratio filters with `min_included` and `max_included` defaulting to
true. `with_bbox_height(1.0, 2.0)` drops a row two microns tall;
`with_area_ratio(1, 2)` keeps a row whose ratio is exactly 2.

**`area_ratio` is the BOX over the POLYGON.** A rectangle reads 1, an L reads
1.5625, a triangle reads 2 — a bigger number is a WORSE fit. It is what both PDK
decks use to find a circle: a 64-sided polygon reads about 1.2753, inside their
`(1.270, 1.276)` window, and a vertex-first octagon reads 1.4142, outside it. An
empty polygon reads 0 by definition rather than by a division.

**`bbox_aspect_ratio` is LARGER over SMALLER, not width over height.** A
2000 × 1000 row and a 1000 × 2000 row both read 2.0. A bounding box whose
smaller side is under one dbu reads 0, which is the reference's own guard.

**The comparison is in floating point.** The ratio filters take double bounds and
compute these ratios in floating point. Do not assume exact decimal
cross-multiplication, above all at a boundary.

**`with_holes` counts the holes of the MERGED polygons.** Neither GDS nor OASIS
has a hole record: a ring with a hole arrives as ONE outline with a cut stitched to
the inner boundary. The merge reads that outline back into its rings, so a read
keyhole donut has one hole, as the reference's merged region has. Only on a `raw()`
layer, where each stored outline is read as it is, is there no second ring to count
and `with_holes` empty.

**`rectangles` counts VERTICES, not area.** A rectangle written with one extra
COLLINEAR vertex has an area exactly equal to its bounding box and is a
non-rectangle as STORED — which is what a `raw()` receiver measures. Under merged
semantics the filter measures the merged polygons, and a **generated** ring carries
no such vertex: `merged()`, the booleans and `sized` drop every collinear joint on
the way out, exactly as the reference compresses a polygon it constructs, so the same
rectangle read without `raw()` IS a box, and so is a gap box cut out of a merged via
array (the IHP `V4.b1` derivation rests on that). `rectilinear` is weaker: an L, a
staircase and a cut-line donut all pass it and none of them is a box.

### The same relations on an edge layer

`to_edges()` gives an edge layer, and twelve of those relations answer for it too,
against either a polygon layer or another edge layer.

```python
# inputs: layout, b, other_edges
edges = layout.read_layer(55, 0).to_edges()

edges.interacting(b)      # shares a point with the region
edges.inside(b)           # no part of the edge lies strictly OUTSIDE b
edges.outside(b)          # no part of it lies strictly INSIDE b
edges.not_outside(b)      # some part of it is strictly inside
edges.in_(other_edges)    # the same edge, endpoint for endpoint and in order
```

Three things about this differ from the polygon case, and all three are the
reference's behaviour rather than ours:

- **`inside` and `outside` are not complements.** An edge lying exactly ON the
  argument's outline has no part strictly outside AND no part strictly inside, so
  it is both. `not_inside` and `not_outside` ARE the plain complements.
- **`covering`, `not_covering`, `overlapping` and `not_overlapping` are refused.**
  They are area relations and an edge has no area.
- **`interacting`, `inside`, `outside` and their `not_` twins read the receiver
  MERGED**, as the reference does, and answer merged edges: two abutting pieces
  of one line are one edge, a repeated edge is one edge, an edge and its reverse
  cancel. So is an edge `to_edges()` split where another polygon's corner
  touches it. A zero-length edge (`start_segments(0, 0)`, `centers(0, 0)`) is
  dropped where a merged edge holds its point and kept otherwise, once per
  point. `raw()` keeps the rows as they stand. `in_` takes the rows you called
  it on as they are, so its answer is a subset of what you had.
- **Against an EDGE argument** (read merged as well), `inside` is "lies on one
  argument edge" -- two abutting argument edges of one direction cover what
  spans both, two of opposite directions do not -- and `not_outside` is "shares
  a positive length with an argument edge, or is crossed by one"; a touch is
  `outside`. A lone point is `inside` (and `outside`) when it lies on an argument
  edge or on an equal point.
- **A lone point against a POLYGON** is `inside` only when it lies strictly in
  the interior; on the outline it is `outside` and not `inside` -- unlike an edge
  of positive length lying on the outline, which is both.
- **Known difference, sloped edges only.** Two sloped edges can cross at a point
  off the grid (two 45-degree edges at (1.5, 1.5)). The reference counts such a
  crossing only when the point, rounded to the grid, lies within half a unit of
  both edges; this engine counts every crossing exactly, so where the rounded
  point falls farther off it answers `not_outside` and the reference `outside`.
  A crossing where either edge is horizontal or vertical is not affected, so a
  Manhattan layout cannot meet the difference.

### Filtering edges by angle and by length

```python
# inputs: edges
from davinci import ortho, diagonal, diagonal_only, absolute

edges.with_angle(45)              # EXACTLY 45 degrees
edges.with_angle(25, 65)          # the half-open window [25, 65)
edges.with_angle(45, absolute)    # |angle| == 45, so both diagonals
edges.with_angle(45, True)        # the same thing, as the PDK decks write it
edges.with_angle(ortho)           # horizontal or vertical
edges.without_angle(45)           # the complement, over the non-degenerate rows

edges.with_length(0.5)            # EXACTLY 0.5 um
edges.with_length(0.5, None)      # at least 0.5 um
edges.with_length(None, 0.5)      # shorter than 0.5 um -- the max is exclusive
edges.without_length(0.5)         # the complement
```

A length is the reference's **rounded integer** in database units -- `Edge#length`
is `rounded_distance` of the root -- and the window tests that integer, so a
45-degree edge of 2 dbu (2.83 long) reads 3 and `with_length(3, 4)` in dbu keeps it,
exactly as KLayout does. davinci forms the same integer with `isqrt` and never a
float; an edge of integer length answers the same either way, and the decks'
thresholds were authored against the rounded reading (pinned on 1,857 hand-built
edges and 1,034 pairs in `testing/unit/data/with_length`).

**`with_length` and `without_length` read the receiver MERGED**, as the
reference does: two abutting 0.5 um pieces of one line are one 1 um edge, so
`with_length(None, 0.6)` keeps neither and `with_length(1.0)` keeps the joined
edge, which is what you get back. That includes an edge `to_edges()` split where
another polygon's corner touches it, and the same on a sloped edge. A layer that
`merged()` made, or a selection of one, is not merged again; `raw()` keeps the
rows as they stand (KLayout's `raw` mode). Measured against KLayout 0.30.9 in
`testing/unit/data/edge_receiver_merged`.

An angle is measured WITHOUT the edge's direction, so the range is `(-90, 90]` and
a vertical edge reads `+90` whichever way it was written. A single bound is an
EXACT match and two are a half-open window — the same split `with_area` makes.
Nothing here forms an angle: the test is a comparison of cross and dot products
between two integer directions, so a 45-degree edge is classified exactly at any
coordinate magnitude. An exact match against an angle with no rational tangent
raises rather than approximating.

**A zero-length edge passes no filter, in either direction.** It satisfies every
angle equality at once, which is not an answer, so it is dropped from `with_*` and
from `without_*` alike — which means the two halves partition only the rows that
are really edges.

**On a POLYGON receiver, `with_angle` is a different command with the same
name: the CORNER filter.** It answers edge PAIRS -- the two edges that meet at
every corner whose angle falls in the window, written incoming edge first and
outgoing edge second -- and the angle is
the corner's, not an edge's: 180 is a straight continuation, a right-angle convex
corner reads 90 and a concave one 270, so the window runs over the whole circle.
`polygons.with_angle(0, 87)` is the acute-corner rule the IHP decks
write, and `polygons.without_angle(0, 87)` is its complement over the corners
the shape has. The receiver is merged first, as the reference merges it, and a
vertex whose two edges are collinear -- a merge seam, the foot of a hole's cut
line, a zero-width spike's fold -- is not a corner in either half, because the
reference's compressed polygons never contain one. `absolute` and the family
words are refused on a polygon, as the reference refuses them.

```python
# inputs: polys
polys.with_angle(0.0, 87.0)       # every corner sharper than 87 degrees, as edge pairs
polys.with_angle(270.0)           # the concave right angles
polys.without_angle(0.0, 87.0)    # every corner that is NOT acute
```

### Clipping edges to a region, and taking their centres

`inside` and `outside` keep WHOLE edges. These four CUT each edge at the
region's boundary and return the pieces, so an edge half in and half out
contributes nothing to the first pair and one piece to these.

```python
# inputs: layout, b
edges = layout.read_layer(55, 0).to_edges()

edges.inside_part(b)      # the parts STRICTLY inside b
edges.outside_part(b)     # everything else -- the boundary included
edges & b                 # the parts inside b OR on its outline
edges - b                 # the parts strictly outside it
```

**The boundary is where the four differ, and the reference splits it two
different ways.** An edge lying exactly ON the region's outline is KEPT by `&`
and by `outside_part`, and DROPPED by `-` and by `inside_part`. So `&` is not
`inside_part`, `-` is not `outside_part`, and neither pair is the other's
complement — although both pairs partition the same cut.

**The pieces are not joined.** An edge laid across a notched region comes back
in THREE pieces, cut at the notch's two vertices as well as at the two
crossings, even where two neighbouring pieces are on the same side. The cut is
the region's vertices plus the proper crossings; `inside_part` and
`outside_part` of an argument read from the layout also cut at the argument's drawn
edges, not only at its merged outline, as the reference does. A crossing that does not
land on the grid is rounded to the nearest grid point, each coordinate on its
own, a half going toward minus infinity. A `width` of the
clipped edges reads them as MERGED edges again, as the reference does: collinear pieces of the same direction that touch
or overlap count as one edge, so an edge cut at a region vertex with material
on both sides gives one marker, not two. More generally the width reads each
line of an edge collection as a signed cover, as the reference does: an edge
and its reverse cancel where they overlap, and a zero-length edge on a merged
stretch is nothing. One difference is known: the engine drops EVERY
zero-length edge, while the reference keeps one that no merged stretch holds
and pairs it as a point. Such edges come from `centers(0, 0)` and the zero-length
segment commands (`start_segments(0, 0)`, ...) as well as from an edge collection you
build yourself, so a check after one of them can differ from a reference that keeps
the isolated points.

**The argument is merged and the receiver is not.** A region's interior is only
defined once it is merged; the receiver is your own rows, per section 11.

**Open: where the cut can differ from the reference's on arbitrary angles.**
On Manhattan and 45-degree inputs the pieces equal the reference's. Where a
crossing is neither, these differences are known, so a marker count on such a
layout can differ by one or a few: a rounded crossing can leave a 1-dbu piece
next to it that the reference does not keep (and a `width` of the pieces then has
one more marker); for a generated argument, the cut does not include the
argument's UNMERGED internal edges, where the reference's does — on a sloped edge
those cuts are rounded and kink the reference's pieces so that its merged `width`
cannot join them again; and the merged region is on the grid, so a region edge of a tiny
slope (1 in 100,000) is snapped before the cut, where the reference cuts the
raw edge (a cut thousands of dbu away on that one edge).

```python
# inputs: edges
edges.centers(0, 0.95)    # the middle 95% of each edge
edges.centers(0, 0.99)    # the middle 99%
edges.centers(0.1)        # the middle 0.1 um, whatever the edge is
```

**`centers` takes a LENGTH first and a FRACTION second** — not two fractions.
The part is `max(edge_length * fraction, length)` long, centred on the edge's
midpoint, and `length` is in microns like every other dimension here. Both PDK
decks spell it `centers(0, 0.95)`. One row comes out per row in, always:
`centers(0, 0)` is the midpoint as a degenerate edge and `centers(0, 1.0)` is
the edge itself.

## 8. The interaction map

**The central question**: which stored polygons touch or overlap somewhere in the
flat projection — in one cell, or across any number of levels — *without* flattening
and *without* computing a union.

```python
# inputs: layer
pairs = layer.find_polygon_interactions()

pairs.size             # how many
pairs.pid_1, pairs.pid_2   # both index THIS layer's polygon_array
```

Every row has `pid_1 < pid_2`, no row repeats, and no polygon pairs with itself.
The table is in **stored-index space**, so its size is the size of your design
rather than of its flat projection.

It is cached, and finding it can be real work — so it has a name and is not hidden
behind an attribute access. It is an inspection of stored rows. `halo=` (in dbu) gives the
candidate map of rows within that distance, a superset of the touching pairs.

### The distance checks

```python
# inputs: layout
from davinci import euclidian, square, projection, angle_limit, projection_limits
from davinci import projecting, whole_edges, transparent, shielded
from davinci import without_touching_corners, without_touching_edges
from davinci import one_side_allowed, two_opposite_sides_allowed   # the rectangle error filter

m1 = layout.read_layer(8, 0).merged()          # optional: a check reads its receiver merged
via = layout.read_layer(19, 0).merged()

m1.width(0.5)                                  # one polygon's edges facing each other
m1.space(0.5)                                  # outside sides facing, intra AND inter polygon
m1.isolated(0.5)                               # the same between DIFFERENT polygons only
m1.separation(via, 0.3)                        # two layers, receiver first; `sep` is the same
via.enclosed(m1, 0.1)                          # the receiver inside the other by less than 0.1
m1.enclosing(via, 0.1)                         # the same seen from outside
m1.overlap(via, 0.2)                           # the two overlapping by less than 0.2
m1.ongrid(0.005)                               # one point marker per vertex off the grid

m1.space(0.5, euclidian)                       # the default metric; `square`, `projection`
m1.width(0.5, angle_limit(180))                # corners up to this angle are checked; 90 by default
m1.space(0.5, projection_limits(0.3, None))    # only pairs projecting at least 0.3 on each other
m1.space(0.5, projecting >= 0.3)               # the same, the reference's other spelling
m1.space(0.5, whole_edges)                     # report the whole edges, not the near parts
m1.space(0.5, transparent)                     # no shielding; `shielded` is the default
m1.separation(via, 0.3, without_touching_corners)
m1.separation(via, 0.3, without_touching_edges)
m1.width(0.5, metric=square, angle_limit=180)  # every marker by keyword too, as the decks spell it
via.enclosed(m1, 0.05, projection, whole_edges,
             one_side_allowed, two_opposite_sides_allowed)   # the endcap rule: see below
via.enclosed(m1, 0.05, metric=projection, whole_edges=True,
             rect_filter=("one_side_allowed", "two_opposite_sides_allowed"))
```

**The rectangle error filter** — `one_side_allowed`, `two_sides_allowed`,
`two_connected_sides_allowed`, `two_opposite_sides_allowed`,
`three_sides_allowed`, `four_sides_allowed`, several at once — is how the
reference states IHP's endcap rules (`V4.c1`, `M5.c1`: *at a metal corner at
least one side must be treated as an endcap*). A receiver polygon that is a
**box** has its markers waived when the sides they sit on form an allowed
configuration; a box under the endcap value on one side alone, or on two
opposite sides, is clean, and one under it on two ADJACENT sides is a corner
and reported. Measured against the reference, and matched: a marker counts
for a side only when its first edge **is** that whole side (a partial marker
counts for nothing and survives — give `whole_edges` so every marker counts),
a receiver that is not a box is never filtered, the waiver is per polygon, and
a `negative` answer is filtered like a positive one. It is available on the
polygon checks `width`, `space`, `separation`, `overlap`, `enclosing` and
`enclosed`. It is refused on `isolated`, `notch` and edge receivers.

Every check answers an **edge-pair layer** — `lay_type == "edge_pair"` — one marker
per violation: the two facing edges, each clipped to the part inside the rule (the
near part), and a `symmetric` flag that is set for the single-layer checks, where
the two edges play the same role, and clear where the first edge is the receiver's.
The columns are `layer.edge_pair_array`; `add_output` writes the layer as
`edge-pair` items the way the reference writes its own, `(lesser)|(greater)` for a
symmetric pair. Every one of these commands takes the SAME receiver on an edge
layer — `m1.to_edges().merged().width(0.5)` — except `notch`, `isolated` and
`ongrid`, which the reference refuses there too; an edge receiver's pairs are never
symmetric and cannot be shielded. A two-layer check of an edge receiver
(`separation`, `overlap`, `enclosing`, `enclosed`) takes an EDGE partner — the
same type on both sides — and reads BOTH collections as merged
edges, as the reference does (and as an edge `width` of clipped pieces does): a
receiver edge cut in two, or listed twice, gives the markers of one edge.

**Where a check runs.** `width`, `space`, `notch`, `isolated`,
`separation`, `overlap`, `enclosing` and `enclosed` run in `davinci._kernel` on the
receiver's and the partner's merged regions, with every metric, `angle_limit`,
projection window, `whole_edges`, shielding and zero-distance mode, the rectangle
error filter, the `negative` output and, on layers that carry nets, the property
constraints. The `filtering_option=` keyword runs natively through bounded checks,
and `separation(davinci.foreign, ...)` uses the native isolated scanner. A distance
past `2**30` dbu raises `OverflowError`; shielding and the rectangle error filter
on an edge receiver raise `TypeError`. A GPU run sends a one-layer
`space` or `isolated` to the C++ kernels' OpenCL device lane where the machine's cached
measurements predict a saving (no size cutoff by default;
`settings.gpu_distance_min_edges` is an optional restriction).

The answers are KLayout's, measured: the distance is **rounded to a database unit**
before it is compared (two edges 499.6 units apart pass a 500-unit rule), a pair is
looked at only when the two edges' boxes are strictly closer than the rule, a
corner where two shapes kiss is two collinear pairs and not a point, and
**shielding hides a pair only when a foreign edge crosses BOTH of its connecting
edges** — a shorter wire lying between two longer ones hides nothing. What the
engine does NOT do: the arithmetic is exact — no float decides a marker — so the
rule is refused past `2**30` database units. A `negative` output works on a polygon
receiver; on an edge receiver it is refused (`TypeError`). Two consequences of exactness differ from the reference
by design: a marker end whose exact position lies on a half unit is rounded
exactly, where the reference's floating point can land one unit off; and edges
that are only within rounding of one line — directions `(1000, 1)` and
`(999, 1)` from one point — are not collinear here, while the reference merges
them as collinear (so `[(0,0,1000,1)] & [(0,0,999,1)]` is empty here and
`(0,0,999,1)` there). The property constraints — `props_eq`, `props_ne`,
`props_copy` — need a receiver that carries nets; see
[Connectivity](#connectivity) below.

### From pairs to polygons and edges

A check's answer is a layer of edge pairs, and three commands turn it back into
the two kinds the rest of the surface knows -- the reference's `EdgePairs`
accessors, and the forms used throughout the IHP SG13G2 and GF180MCU decks:

```python
# inputs: via, m1, contact
enc = via.enclosed(m1, 0.01)              # an edge-pair layer

enc.polygons()                            # each pair as the polygon between its edges
enc.polygons(0.001)                       # ... enlarged by 0.001 um, so a zero-area pair survives
enc.first_edges()                         # the first edge of every pair, as an edge layer
enc.second_edges()                        # the second edge of every pair

co6 = contact.enclosed(m1, 0.005).polygons(0.001)     # the commonest deck shape
eol = (m1.width(0.341).first_edges() | m1.width(0.341).second_edges()).extents()
```

**`polygons(e)` is the reference's shape, exactly.** The pair is normalised (the
two edges antiparallel, the loop clockwise), each non-degenerate edge is extended
by `e` at both ends and moved outwards by `e`, and the four endpoints are a hull.
A hull the compression leaves with fewer than three vertices is **dropped**: at
`e = 0` a coincident pair, a point pair (`ongrid`'s markers) and a pair sharing a
line produce nothing, which is why the decks write `.polygons(0.001)` at every
enclosure check. `e` is in microns and may be negative. The arithmetic is exact
-- the enlargement of a sloped edge is one integer rounding per coordinate, with
no float -- and the result matches the reference on the committed fixture of 1,034
hand-built pairs at six enlargements, start point and direction included
(`testing/unit/test_cmd_polygons.py`).

**The output is merged** for `polygons(e)` (two pairs at one corner overlap).
The reference's region holds one raw polygon per
pair under merged semantics, so anything asked of the layer later reads the same
covered area; only a raw row count would differ. Two merges over identical raw
rings can still differ where the union itself does: the intersection of two sloped
edges can round a unit apart. The recorded point-touch cases (two pieces touching
at a single vertex) now merge exactly as the reference does; the active entries in
`testing/unit/_flatdivergence.py` list what still differs.

**Which edge is first** is the pair's own order, as the reference hands it out
(KLayout 0.30.9). A two-layer check puts the receiver's edge first on both engines
(`a.separation(b, d).first_edges()` are `a`'s). A one-layer check puts first the
edge the reference's box scanner reports first. For two edges of one polygon
(`width`, `notch`, a `space` notch) that is the edge earlier in the polygon's
stored order -- the outer contour, then the holes by edge count and then by their
points, each contour from its lowest, then leftmost, vertex -- when the polygon
has at most 100 edges, and the scanner's sweep order above that; a hierarchical
run picks it in the frame the polygon is held in, as the reference's deep mode
does in the cell's frame. For two polygons (`space`, `isolated`) the polygon met
first gives the first edge, a fixed pick the reference's own may differ from.
Either way each pair contributes exactly one edge to each, and the two together are
every edge of the pairs. An edge taken from a pair carries the **pair's row** as
its `poly_id` and the pair layer as its owner, and the report attributes it to
the top cell as it attributes the pair.

### Filtering pairs by edge length

`with_length` and `without_length` take an edge-pair layer as well as an edge
layer, and answer a **reference into it** -- the pairs whose edges pass, nothing
converted, nothing generated:

```python
# inputs: m1
from davinci import both
narrow = m1.width(0.341)                         # an edge-pair layer
narrow.with_length(0.28, None)                   # pairs with AT LEAST ONE edge >= 0.28 um
narrow.with_length(0.28, None, both=True)        # pairs whose edges are BOTH >= 0.28 um
narrow.with_length(0.28, None, both)             # the reference's spelling: `from davinci import both`
narrow.without_length(0.28, None)                # at least one edge SHORTER than 0.28 um
narrow.without_length(0.28, None, both=True)     # both edges shorter
```

`both` is a **connective, not a second window**: the same half-open test runs on
each edge of the pair and the pair is kept when either passes, or, with `both`,
when both do. `without_length` inverts the test **per edge** before the two are
joined, so its `both` form is "both edges outside" and its default is "at least
one outside" -- which makes `without_length(v, both=True)` the complement of
`with_length(v)` on pairs, not `without_length(v)`. That is the reference's own
reading (its DRC guide says so under `without_angle`, and its source joins the two
edge verdicts with `||` when one must match and `&&` when both must), measured on
0.30.9 and pinned in `testing/unit/data/with_length`. An edge of a pair that is a
**point** -- a corner facing a corner -- is measured at length zero and takes part,
where the edge form drops a degenerate row; both measured. Each edge's length is
the reference's rounded integer here as in the edge form (above). The eleven GF180
end-of-line rules are the reason this exists: `metal.width(0.341).with_length(0.28,
None, both=True)` is a narrow line whose two facing edges are both long enough to be
a line rather than a stub, and converting to edges first would lose the pairing that
`both` tests.

### Self-touches and arrays

A ring can touch **its own image**, across an array's lattice or across two ordinary
placements of one cell. A table of two stored indices cannot state that — it would
be `(p, p)` — so it goes in a second table:

```python
# inputs: layer
lat = layer.lattice_interactions_array
lat.pid_1, lat.pid_2   # the two rings
lat.aref               # which array record, where applicable
lat.dcol, lat.drow     # the lattice offset at which they meet
lat.cell               # the cell the two images share
```

### Connectivity

`connect`, `nets`, `antenna_check` and the property constraints are one subsystem,
spelled the way the ported decks spell it:

```python
# inputs: layout, poly, contact, metal1, via1, metal2, nwell, nwell2, gate, diode
from davinci import props_eq, props_ne, props_copy, perimeter_only

connectivity = layout.connectivity()          # a fresh netter -- the reference's `netter`
connectivity.connect(poly, contact)           # shapes that touch or overlap are one net
connectivity.connect(contact, metal1)         # connections accumulate; both operands are
connectivity.connect(metal1, via1)            #   connected to themselves as well
connectivity.connect(via1, metal2)
connectivity.connect(nwell, nwell)            # example connections; a deck uses its process's
connectivity.connect(nwell2, nwell2)          #   own -- a layer must be connected before
connectivity.connect(gate, poly)              #   nets() or antenna_check() can use it
connectivity.connect(diode, metal1)

nwell_nets = connectivity.nets(nwell)         # nwell's shapes, each carrying its net id
nwell_nets = nwell.nets()                     # the reference's spelling: the newest netter
nwell_nets.net_ids                            # int64 per returned row, one id space per extraction

nw = nwell_nets.merged()                      # the caller merges; the ids survive it
nw.space(0.62, props_eq)                      # only pairs of the SAME net are checked
nw.space(1.4, prop_constraint=props_ne)       # only pairs of DIFFERENT nets
nw.sep(nwell2.nets().merged(), 1.0, props_ne) # both receivers carry nets
nw.space(0.62, props_copy)                    # unconstrained; markers carry the subject's net
nw.space(0.62, props_eq + props_copy)         # both (props_copy on a hierarchy: see below)

gate_ok = connectivity.antenna_check(gate, metal1, 400)                  # metal area / gate area > 400
connectivity.antenna_check(gate, perimeter_only(metal1, 0.54), 400)      # metal area is P * 0.54
connectivity.antenna_check(gate, metal1, 400, [diode, 800])              # + 800 per um^2 of diode
connectivity.antenna_check(gate, metal1, 400, diode)                     # a bare diode skips the net
```

**What connects.** Every layer named in a `connect` is registered and connected to
itself; two shapes are one net when they share an edge, a corner or any area — the
`interacting` relation, which is the reference's own clustering test. Nets are the
connected components of that relation across the whole stack, labelled
`0..N-1`, and the same id means the same net on every layer of one extraction. The
extraction runs on the first `nets` or `antenna_check` after a `connect`, and a later
`connect` runs it again; `extract()` runs it now, and `cache_rule_pairs(...)` is
accepted and ignored — neither exists in the reference, both are spellings of the
ported decks. `clear_connections()` forgets everything. `layout.connectivity()` is a
NEW object each call and the newest is what a bare `layer.nets()` resolves, so a rule
module that makes its own and clears it does not wipe the entrypoint's.

**What carries the net.** `nets(layer)` returns the layer's shapes annotated with
extraction-local net ids, in a per-row `net_ids` column. A stored shape whose
placements belong to different nets can come back as separate copies in resolution
frames, so index `net_ids` against the returned layer's rows, not against the original
read's row positions. The column follows every select (`with_area`,
`interacting`, `select`, ...), survives `merged()` (each merged ring takes its
group's net), and is DROPPED by every builder — a boolean, `sized`, `extents`,
`join` — exactly as the reference erases properties under its default
`IgnoreProperties`. A check with `props_eq` or `props_ne` on a layer that carries no
nets is **refused**: the reference would silently check everything (`props_eq`) or
nothing (`props_ne`) with every shape at property 0, measured. `width` refuses the
two constraints and takes `props_copy`, as the reference does. Over a deep receiver
`props_copy` needs a net per placed marker: it is answered when the net labels
give one, and refused otherwise. The netter also has `connect_global`, `soft_connect`,
`soft_connect_global`, `connect_implicit` and `connect_explicit`; see
[SYNTAX.md §11](SYNTAX.md#11-connectivity-and-antenna).

**Where the net test lives.** Inside the kernel's scope, not on the answer: a pair
of edges — a same-polygon pair included, so a notch is reported under `props_eq`
and not under `props_ne` — is checked only if its two nets satisfy the constraint,
and a polygon shields a pair only if it is in the subject's scanner, which under a
constraint only matching nets are. So a different-net wire lying between two
same-net wires does not hide their `props_eq` pair. `props_copy` stamps every marker
with its subject polygon's net and, as the reference's result set does, emits a
symmetric pair between two nets once per net. All measured against KLayout 0.30.9:
`testing/unit/data/props_eq/`.

**The antenna rule** is the reference's, per net: the effective area of the gate
shapes on the net against the effective area of the metal shapes, where the
effective area of a layer is `A * area_factor + P * perimeter_factor` in square
microns — `perimeter_only(L, t)` is `(0, t)`, `area_and_perimeter(L, t)` is `(1, t)`,
a bare layer or `area_only(L)` is `(1, 0)`. Areas and perimeters are of the net's
shapes MERGED, so overlapping raw shapes count once. Each contour's sloped
perimeter is rounded to integer dbu first, then those integers are summed per
net, including hole contours. A `[diode, f]` raises the
allowed ratio by `f` per square micron of diode on the net; a bare diode layer
skips any net it touches, as does a factor whose magnitude is below the
reference epsilon. A net whose gate area does not exceed one dbu² is skipped.
The answer is the merged metal of every violating net, a polygon layer carrying its
net ids — empty when nothing violates. Every quantity is an integer sum and the
verdict one exact comparison of wide integers; the factors are the exact rationals
the deck wrote (`0.54` is `27/50`). The exact strict `>` verdict is deliberate;
the baked real cases do not expose a reference-epsilon flip. Measured:
`testing/unit/data/antenna_check/`, `testing/unit/data/perimeter_only/` and
`testing/unit/data/antenna_exact/`.

**Marker values.** Every violating marker carries `ratio`. A rule limit above
the reference epsilon carries `max_ratio`; `max_ratio_eff` appears only when
the diode-adjusted limit differs by the reference's relative epsilon. A default
`(1, 0)` operand carries `agate` or `ametal`. A non-default operand carries each applicable raw
area/perimeter and factor (`agate`, `agate_factor`, `pgate`,
`pgate_factor`, and the metal counterparts), plus `agate_eff` or `ametal_eff`.
Diode operands add `adiodes` and `diode_factors`, parenthesised in operand order.
Integer areas are converted in the reference's double operation order before
formatting. The report writer emits properties in deterministic **name-sorted
order** and spells floats with `%.12g`; compare by name, never by item-value
position.

Connectivity extraction, `antenna_check` and `evaluate_nets` work on flat and
hierarchical layouts alike; hierarchy does not require a pre-flattened layout. The
nets are extracted flat, in one C++ pass over the placed shapes.

## 9. Interaction groups

Turn "these two touch" into "these N are one merged polygon":

```python
# inputs: layer
groups = layer.find_interaction_groups()

groups["group_ptr"]   # CSR: group g owns members[group_ptr[g]:group_ptr[g+1]]
groups["members"]     # a permutation of every polygon
groups["group_of"]    # the group of each polygon
groups["top_cell"]    # the cell each group resolves in
groups["top_level"]   # that cell's hierarchy level
groups["indptr"], groups["indices"]   # the adjacency, cast from the pairs
```

**Every polygon is in exactly one group**, including the ones that touch nothing — a
ring that merges with nothing is a merged polygon of one. So `members` is a
permutation and you never have to ask whether an index is present.

`top_cell` is the deepest cell that **dominates** every member — not merely an
ancestor of them. Resolving in cell `c` emits the result in `c`'s frame and
replicates it wherever `c` is placed, so it covers exactly the images beneath `c`; a
member also placed *outside* `c` would have those images covered by nothing.

## 10. The hierarchical merge

`merge_interaction_groups()` is an inspection view of a deep merge by interaction
groups. `merged()` does not call it: `merged()` answers the layer's merged region,
built in C++ from the flat projection, except, on a CPU run, for a deep layer under
bending placements (a rotation off the quarter turns, or a magnification), which is
merged per cell in C++, the touching and overlapping copies included.

```python
# inputs: layer
merged = layer.merge_interaction_groups()

merged["x"], merged["y"], merged["sizes"]   # the merged rings, same ragged shape
merged["cell_trans_id"]                     # the variant each ring was resolved at
merged["group"]                             # which group produced it
```

Resolve only part of the layer — the normal case, since a check that cares about ten
groups should not pay for the whole design:

```python
# inputs: layer
merged = layer.merge_interaction_groups(select=[0, 2, 7])   # any integer sequence
```

Two things worth knowing:

- **A merge is a question, not a change.** The layer's own rings read back exactly as
  before, and the hierarchy is not forked or modified.
- **A group may produce more than one ring**, and that is correct rather than a
  failure: its members' other images sit apart in the resolving frame. So
  `cell_trans_id` is per *ring*, not per group.

Output rings are **clockwise**, matching the reader's convention, and holes are cut
in along the existing face trace rather than returned as separate rings.

## 11. Flattening, when you actually want it

```python
# inputs: layer
flat = layer.flatten()     # a Layer, in the top cell's frame, UNMERGED
```

Same class a read returns — it differs in whose frame the coordinates are in, not in
how they are held. It registers at birth, so it can be selected from and turned into
edges. A hierarchical source is composed into new columns the answer **owns**, so it
outlives the layer it came from; a source whose rows are already flat is its own
projection, and the answer views the source's columns and is invalidated with it.

Placements are composed first and geometry expanded once, so every flat vertex is
written exactly once instead of once per traversed level, and subtrees without this
layer's content are pruned from the composition entirely.

Counting without materialising:

```python
# inputs: layer
layer.multiplicity          # how many times each cell appears in the flat projection, per cell
layer.multiplicity_totals() # (flat row count, doubled area) -- no flatten
```

`multiplicity_totals()` answers for **every** receiver kind. The second element is
the doubled area for a polygon layer and **`None`** for a kind that has none —
`None`, not `0`, because zero is an area. An **edge-pair** receiver answers
`(count, None)` too: a marker has no area.

### Reusing a merged polygon layer

```python
# inputs: layer
clean = layer.merged()      # the merged result: a registered polygon Layer
```

A polygon read exposes the file's rows. Commands normally use the merged
region, which the engine can cache and rebuild after eviction. For polygon
membership, `in_` and `not_in` compare each operand using its own semantics.
Apply `raw()` to either operand whose individual drawn rows you want compared.
`join` concatenates stored rows. Output merging depends on the command.
Booleans, `sized`, `holes` and `corners` merge their outputs. Commands such as
`extents` and `middle` keep one output object per input object.

**A distance check reads the receiver's merged region**, so calling `merged()`
first changes nothing. A `raw()` receiver is refused.

**Which commands merge their output is decided by what the command
does**, not by which one it is:

| kind of command | what it does | merges its output? |
|---|---|---|
| **generation** | computes coordinates the input did not have — `holes`, `sized`, `corners`, the booleans | **yes** |
| **per-object generation** | one output object per input object — `extents`, `middle`, `extended`, `extended_in`, `extended_out` | **no** — degenerate rows kept |
| **selection** | tests a predicate and keeps matching rows, as in `with_area` | **no** |
| **derivation** | re-presents or concatenates rows — `to_edges` (the merged boundary), `join` (rows as stored) | **no** |
| **any edge answer** | whatever the kind | **no** |

A row selection can share the owner's coordinates by storing indices.
If placements of one stored polygon disagree on `inside()`, the result can
hold the selected rings. Check the command's return type. For example,
`with_density` creates tiles and polygon `with_angle` creates corner markers.

`join` is the one that catches people out. It is **concatenation** —
merging its answer would make it `or`.

**A generated ring carries no collinear vertex.** The reference compresses
every polygon it constructs, and a merge, a boolean or a sizing constructs its
answer; here the union keeps the vertex where two input edges met along a line
— a merge seam — and an offset moves such a joint without removing it, so a
merged via array once read 22 vertices where the reference reads 4. So the
commands that normalize polygon outlines -- `merged()`, the booleans, `sized` --
drop their rings' straight joints on the way out, and a box is a box again for
`rectangles`, `corners`, `edges` and the checks. This is not universal: `extents`
and edge extrusion deliberately keep degenerate output rows. Two things are left
exactly as they are: a **read** row (the reference keeps a drawn collinear vertex
too), and the two feet of a hole's cut line, which a keyhole ring needs to be read
back into its rings.

**An edge answer is not merged on the way out**: `a.raw().to_edges()` on a
layer of touching shapes returns more rows than the merged boundary has,
because the walls between them are still there. `merged()` on an edge
layer is how you collapse them, and it is a **winding** — two coincident
edges running opposite ways CANCEL, so what comes back is the boundary
of the merged region. The edge filters read their receiver merged too, so
the difference shows only once merged semantics is off:

```python
# inputs: a
e = a.raw().to_edges()      # the drawn edges in the flat projection, walls included
b = e.merged()              # the boundary of the region, walls cancelled
e.raw().with_length(5.0)    # two abutting 5um edges: selects BOTH
b.with_length(5.0)          # they are one 10um edge here: selects NEITHER
```

`merged` takes a polygon layer, a polygon reference or an edge layer and
returns a **registered** layer, so you can select from its answer. It is
idempotent: `a.merged().merged()` has the same rings as `a.merged()`. Do not
assume it is an independent owning copy: it is a view of the
receiver's merged region, which the receiver keeps, and a layer that is already
merged may come back as itself.

**The two ends of the rule are not symmetric**, and that is the point:

| | merged? | who decides |
|---|---|---|
| `read_layer` / `read_labels` | **no** — exactly as stored; commands read it merged | you, by calling `merged()` or `raw()` |
| a **generating** command's output | **yes** for the booleans, `sized`, `holes`, `corners`; **no** for `extents`, `middle`, the `extended` family | the command |
| a **selection**'s output | rows of the receiver's merged view (stored rows under `raw()`) | you, upstream |
| `join`'s output | **no** — it is concatenation | — |
| any **edge** output | **no** | you, by calling `merged()` |

### The flatness ratio, and how a command routes on it

```python
# inputs: layer
layer.flatness_ratio        # stored rows / the rows the flat projection would hold
layer.as_flat()             # this layer as the rows a flat command runs on (refuses at or below the threshold)
davinci.settings.flat_ratio_force_flattening = 0.9      # the default
```

Davinci stores read geometry in cell coordinates, and each command chooses the
internal representation that suits it; the public API is the same either way. The
ratio does not govern every command.

The ratio is **how close the stored form already is to the flat one**, which is
exactly how expensive flattening it would be — and neither operand needs a flatten
to know. A design with no reuse stores what it draws, so its ratio is `1.0`; a cell
of a thousand shapes placed a thousand times stores a thousand and projects a
million, so its ratio is `0.001`.

**Most commands do not route on the ratio.** The engine answers most commands from
the layer's merged region in the top cell's frame, built once per layer from the
flat projection and kept. It keeps an answer at stored size where it can prove that
is enough — per-polygon questions on via and contact layers whose every row is a
whole merged polygon, booleans of abutting standard-cell layers, a deep `&` / `-` of
two layers the ratio sends deep, which it lifts into the cells, and a `join` of two
hierarchical reads, which stays hierarchical so that a boolean after it is answered
in the cells. The command bodies that do route on the ratio (`as_flat()` among them)
follow one comparison:

| ratio | what happens |
|---|---|
| **above** `flat_ratio_force_flattening` | the layer is FLATTENED and the flat kernel runs on the flattened rows |
| **at or below** it | the **deep** form runs on the stored rows, in the cells' own frames — nothing is materialised; `as_flat()` refuses |

The threshold is strict: at the default `0.9`, a layer at exactly `0.9` goes deep.
It **picks the cheaper form and no longer grants permission** — above it the flat
projection is within about `1.11x` of the stored rows and the flat kernel is the
fastest way to the same answer; below it that projection is exactly what the deep
route exists to avoid building.

Two receivers are deep at any ratio, because the flat route cannot serve them at
all: a **reference** (flattening renumbers the rows a reference names) and an
**edge owner whose rows sit in cell frames** (an edge stream has no flat
projection). `layer.as_flat()` is the flat route's own materialisation and refuses
on both. `layer.flatten()` projects polygon owners and polygon references (a
selected child-cell row comes out once per placed copy, §3); for an edge operation,
flatten the polygon source and regenerate its edges. A projection whose columns are already in
the top frame may share those columns.

The transforms, `hulls`, `middle`, `smoothed`, `rounded_corners`, `extent_refs`,
`intersections`, the polygon corner filter, the `props_copy` option of a check and
the `==` expression form with the rectangle error filter answer on a deep receiver
too — some keeping the layer in its cells, the others on the flattened layer
(`props_copy` with the condition stated in [Connectivity](#connectivity)). The full
table is in [SYNTAX.md](SYNTAX.md#geometry-placement-and-execution). A refusal of
`as_flat()` names the layer, the ratio and the threshold, so it never leaves you
guessing which of the two it was.

A ratio of `1.0` does **not** by itself skip the flatten. The ratio counts ROWS; a
cell placed exactly once has a ratio of `1.0` while its rows still sit in the
child's frame. Only a flat layout, or rows a command generated, are returned
unchanged.

The flattened view is **cached on the layer** and registered, so a deck that runs
twenty commands over one near-flat layer flattens it once, and a select over it can
still build a reference.

## 12. Writing a report

Davinci writes KLayout-readable `.lyrdb` marker databases.

```python
# inputs: layout, layer
from davinci.report import report

rep = report("out.lyrdb", layout, "run description", threads=12)
layer.output("layer_5_0", "every polygon on 5/0")
rep.save()
```

> Import it as `from davinci.report import report`. The name `davinci.report` is
> both a module and a function; this form is the one that accepts either a `Layout`
> wrapper or the core object.

A **subset** of a layer, rather than all of it — strictly ascending indices:

```python
# inputs: rep, layer
import numpy as np
rep.add_output(layer, "wide_metal", "metal wider than the rule",
               rows=np.array([3, 17, 42]))
```

An empty selection still declares the category, with zero items, so an empty result
prints rather than vanishing.

**Text beside the geometry.** An item may carry text values after its shape -- what
a density window measured, an antenna ratio -- and KLayout's marker browser shows
them stacked under the marker. `notes=` writes them, one sequence of lines per row:

```python
# inputs: m1, chip
windows = m1.with_density(0.0, 0.25, tile_size=800, tile_step=400)
windows.output("M1.j", "min. metal1 density")       # eight lines per window, by default
windows.output("M1.j", "min. metal1 density", notes=None)          # the bare window
chip.output("M1.j", "global metal1 density", notes=[               # one row, its lines
    "Global Density Violation", "ratio_percent     : 12.345"])
```

A density result writes, without being asked, the block the upstream IHP deck
writes: the window box, its area, the material's area inside it, the ratio in
percent, the limit and its mode, the gap to the limit and the area that gap stands
for -- from the exact integers the scan attached to the rows (`density_num2`,
`density_den2`, the band in ppm and the mode; see SYNTAX.md §13). In the browser a
marker then reads:

```
Local Density Window Violation
window_bbox_um    : (0.000,0.000) - (800.000,800.000)
window_area_um2   : 640000.000
layer_area_um2    : 128000.000
ratio_percent     : 20.000
limit_percent     : 25.000 (min)
gap_percent       : 5.000 (below limit)
area_gap_um2      : 32000.000
```

`notes` also takes the name of a STRING property column or a callable
`row -> lines`; `rows=` subsets the notes with the geometry, and a count that
matches neither the layer nor the subset raises. For a global density marker
`davinci.writer.density_notes.global_density_notes(...)` builds the same eight lines
from the deck's own scalars. Under the default, a layer whose properties are not a
density block writes them as KLayout tagged values in name order — the antenna
markers' `ratio`, `agate`, ... An explicit `notes=` needs rows in the top cell's
frame, and is refused on a deep-generated polygon layer or a deep edge layer.

Generated owning edges and either kind of `edge_ref` use the same entry point:

```python
# inputs: layer, rep
edges = layer.to_edges()
rep.add_output(edges, "boundaries", "directed polygon boundaries")
```

The generated layer keeps its fresh registry identity. The report maps its integer
`poly_id` provenance back to the source cells and writes exact `edge:` values; it
does not register the generated rows as if they had been read from the layout. A
deep-generated polygon layer or a deep edge layer is projected through its placements
before it is written, one marker per placed image.

**Computed geometry** — rings you produced rather than read:

```python
# inputs: rep, cell_ids, ring_off, vert_off, xs, ys
rep.add_output_arrays("merged", "merged metal1",
                      cell_ids, ring_off, vert_off, xs, ys)
```

`add_output_edge_arrays` and `add_output_edge_pair_arrays` are the same for computed
edges and edge pairs.

```python
# inputs: rep
rep.item_count      # requires completed sinks; returns items written
rep.layer_count     # requires completed sinks
rep.saved           # requires completed sinks; reports save state
# A report is saved ONCE (a second save raises), so these are the two ways to end a run:
# rep.save()                     # returns the total item count
# rep.save(hierarchical=False)   # the cells written without their placements
```

A report is **declared against a layout**, and adding a layer read from a different
one is refused: cell ids are indices into one particular open, and they mean nothing
in another.

`threads` is a hard cap, not a fixed writer width. Zero (the default) caps at the
CPUs available to the process and the OpenMP runtime. The width is chosen when the
report first needs one: at its first output of a whole read layer (whatever its
size), at its first counted output — `rows=`, generated rows, the array entry points
— of more than 1,024 items, or when `rep.threads` or `rep.calibration` is read. A
smaller counted output is formatted by one thread at any width. On the first
calibration for a machine/build/runtime/destination-device combination, Davinci runs
the real native formatter in repeated forward/reverse width order and separately
performs a bounded same-filesystem bulk-write plus durability probe. It selects the
smallest width within 5% of the best predicted end-to-end rate and caches that
decision. Low free space skips the storage probe safely, and probe files are removed
on success and failure. `rep.threads` and `rep.calibration` expose the selected width
and evidence.

## 13. Writing a layout

```python
# inputs: layer, layout
from davinci.writer import write_oasis

flat = layer.flatten()               # rows in the top cell's frame
written = write_oasis("out.oas", "TOP", layout.dbu,
                      [(5, 0, flat.x, flat.y, flat.sizes)],
                      threads=8)     # returns the polygons written
```

Layers are `(layer, datatype, x, y, sizes)` — integer vertices at the run's width,
NumPy columns, written into a single named cell **in the frame
they are in**. A read layer's rows sit in their own cells' frames, so a hierarchical
read written as it is comes out unplaced; flatten it first, as above.

To turn a report back into a layout, use the command-line tool rather than doing it
in Python; it never holds either whole:

```bash
davinci-lyrdb2layout --report out.lyrdb --layout design.gds --out markers.oas
```

## 14. Labels

```python
# inputs: layout
layout.label_layers               # TEXT layers present, as (layer, texttype) -- a property
labels = layout.read_labels(63, 0)
labels.lay_type                   # "text"
labels.text_array.text            # ["VDD", "VSS", ...]
```

**63/0 as geometry and 63/0 as labels are two different layers**, with separate
tables.

A text layer cannot be written to a `.lyrdb`: the format has no text item, and a
label is not a shape — so it refuses rather than inventing a box.

<a id="properties"></a>
### Properties: `evaluate`, `selected_if`, `merged_props`, `evaluate_nets`

A row can carry named **user properties** — one value per row, a number or a
string. Nothing a file was read into carries any; `evaluate`, `evaluate_nets`,
`map_props`, `with_density` (its `density_*` columns) and `antenna_check` (its marker
values) put them there, and `selected_if` / `select_if` / `split_if`,
`select_props`, `remove_props` and `merged_props` read, filter or join them. On a
deep layer, `select_props`, `map_props`, `remove_props`, `merged_props` and a `join`
of property-carrying rows answer on the flattened rows (one per placement, so
`.size` can grow). The three
below are the core; [SYNTAX.md §12](SYNTAX.md#12-properties) has the rest.

The work is written as a **program**, in KLayout's expression notation, because
that is how the reference takes it:

```python
# inputs: layout
p = layout.read_layer(57, 0)
p.evaluate("scales(\"put('ar', shape.area)\")")   # writes, IN PLACE
p.props                                          # {'ar': [1.0, 4.0, 25.0, 100.0]}
big = p.selected_if("value('ar') > 10.0")        # reads: the rows it holds for
big.props                                        # the kept rows keep their values
```

The language is a closed list and everything outside it raises rather than being
approximated — `var` and `;`, arithmetic, the six comparisons, `&& || !`, the
ternary, `put`, `skip`, `value` and the bare-name shortcut, and the measurements
`shape.area`, `shape.perimeter`, `shape.holes`, `shape.bbox.width`,
`shape.bbox.height`. Values are in **microns**, computed from an exact integer
and divided once. A `scales(...)`, `aniso(...)` or `aniso_and_scales(...)`
wrapper is accepted and ignored: a measurement is taken once per stored row, in its
cell's frame, and no per-magnification variants are formed for the hint to name.

**A property no row carries compares FALSE**, for equality and for ordering
alike — absent is NaN, and that is the reference's answer too.

`merged_props` merges and joins what merged, taking the **maximum** per name:

```python
# inputs: p, rows
left  = p.select(rows).evaluate("put('A', 17); put('C', 2.5)")
right = p.select(rows).evaluate("put('A', 1); put('B', 5)")
left.join(right).merged_props().props     # {'A': [17.0, ...], 'B': [5.0, ...], 'C': [2.5, ...]}
```

`props` is a dictionary of name to a list with one entry per row.

`merged(N)` takes an **overlap count**: the ground at least `N` input polygons
share, so `merged()` is the union and `merged(2)` is what two overlapping shapes
have in common.

`evaluate_nets` runs one program **per net**, on flat and deep layers alike, and answers a NEW layer of the primary layer's merged rings
carrying what it put — the antenna pattern, and the producer of properties a deck
spells most. Its full form is `evaluate_nets(primary_layer, secondary_layers,
expression, variables=None, into=None)`, `secondary_layers` a dictionary mapping
expression names to layers; `into=` names an earlier answer to accumulate into,
which it reads and never modifies, so rebind it (`acc = evaluate_nets(..., into=acc)`):

```python
# inputs: layout, gate, metal
netter = layout.connectivity()
netter.connect(gate, metal)
ratio = davinci.evaluate_nets(gate, {"m": metal}, "put('ar', area(m) / area)")
ratio.props["ar"]                 # one value per gate ring, the SAME for one net
```

Inside it, `area` and `perimeter` are the primary's per-net totals and
`area(sym)`/`perimeter(sym)` are a named secondary's. `skip(flag)` drops a net's
rows. The `copy(...)` output spellings are **not** implemented.

## 15. Settings

Configuration is `davinci.settings`. Six defaults may come from the environment —
`DAVINCI_DEVICE`, `DAVINCI_GPU_DISTANCE_MIN_EDGES`, `DAVINCI_GPU`, `DAVINCI_GPU_DEVICES`,
`DAVINCI_MAX_GPU_MEMORY_GB` and `DAVINCI_MACHINE_PROBE` — and assigning the setting still
wins. [The settings guide](guide/settings.rst) is the full page: every
setting with its default and effect, and the environment variables the engine
reads.

```python
import davinci

davinci.settings.device = "cpu"             # the host only; "auto" is the default
davinci.settings.max_threads = 2            # a ceiling, not a request
davinci.settings.max_memory_gb = 2          # a run-wide ceiling
davinci.settings.temp_dir = "/fast/scratch"  # on a fast local disk; created if missing, must be writable
```

| Setting | Default | Meaning |
|---|---|---|
| `device` | `"auto"` | `"auto"` (the OpenCL GPU where it is measured faster, the CPU everywhere else, the same answers; a CPU run on a machine without a usable GPU), `"cpu"` (every command on the host) or `"gpu"` (asks for the device: every eligible distance check and net join goes to it, whatever the measured costs predict; a warning once when none is usable) |
| `gpu_distance_min_edges` | `0` | An optional lower bound, in edges of the merged operand, below which a run keeps a one-layer distance check (`space`, `isolated`) off the C++ kernels' OpenCL device lane; `0` sets no fixed cutoff (the lane's own measured policy decides), `None` keeps every check on the host |
| `threads` | `None` | Explicit size of the run's thread pool, still capped by `max_threads` |
| `max_threads` | `None` | Hard ceiling on that pool |
| `max_memory_gb` | `None` | Memory budget for the run in GiB, which participating projections, batches and caches are planned under (not a hard limit); `None` uses machine headroom |
| `memory_headroom()` | (a query) | Bytes still available under `max_memory_gb`; `None` with no ceiling |
| `gpu`, `gpu_devices`, `max_gpu_memory_gb`, `machine_probe` | `"auto"`, `None`, `None`, `"cached"` | Inputs of the resource planner `davinci.machine.resources()`: the GPU policy (`"auto"`, `"on"`, `"off"`), device selectors, a per-device GiB ceiling, and how the machine is probed (`"cached"`, `"measure"`, `"skip"`). The switch `gpu` also gates GPU execution: `"off"` opens no device library and keeps every command on the host whatever `device` says, `"on"` asks for the GPU. `gpu_devices` also restricts the OpenCL lane's candidate devices when `DAVINCI_OPENCL_DEVICE` is unset |
| `mode` | `"deep"` | Compatibility hierarchy-semantics setting. `"deep"` is the only accepted value: `"flat"` raises `NotImplementedError`, anything else `ValueError` |
| `flat_ratio_force_flattening` | `0.9` | The materialisation threshold of [§11](#the-flatness-ratio-and-how-a-command-routes-on-it), used by the command bodies that route on it (not by every C++ command): flatness strictly above it flattens, at or below it runs on the stored rows; band `[0.0, 1.0)` |
| `temp_dir` / `resolve_temp_dir()` | `None` | Where spill files go; `None` is the platform temp directory |
| `on_zero_width_path`, `on_degenerate_ring`, `on_collinear_ring`, `on_malformed_xy` | `"warn"` | Policy for a malformed-input finding: `"ignore"`, `"warn"` or `"error"` |

The limit names are deliberate: **ceilings are not requests**. With
`max_threads = 8`, the engine may choose 1, 5, or 8 threads but never 9. With
both `threads = 12` and `max_threads = 8`, the pool is 8. If an embedding
application already sized the pool to 5, a ceiling of 8 does not raise it.

`max_memory_gb` tightens participating projection, batch and resident-cache
plans. A projection exceeding its allocation budget can be refused before
allocation; caches can release held regions for rebuilding later. This is
a planning budget, not a process RSS limit: temporary allocations and other
held data can exceed it. There is no run-wide slab watchdog.

The four policies decide whether a finding is logged (`"warn"`), passed over
silently (`"ignore"`) or refused (`"error"`); none of them changes the
geometry that is kept. With `"error"` a file that lies about itself fails
loudly instead of producing a plausible wrong answer.

### The one pool chosen for the run

The run has one thread pool: one OpenMP runtime serves the C++ kernels. Every
parallel operation splits across the pool and
ends on a barrier, so it costs what its **slowest share** costs. Sized to every core, there is always
a slow share, and the program pays for it once per operation. That is why the
engine's thread rule takes two thirds of the cores it plans for rather than all
of them. The pool size is meant to change only the time, not the answer. (The
two-thirds rule was chosen from a thread sweep of one merge on an earlier version;
it has not been re-measured since.)

The C++ context chooses the same default before an API command and a deck
run. `davinci.run_setup()` reports that decision. `usable_cores` is the number
of CPUs allowed by process affinity, further limited by the cgroup v2 CPU quota
rounded up; `machine_cores` remains the machine's logical CPU count.

The process keeps a reserve of 2 usable CPUs, or 4 from 48 usable CPUs.
The idle fraction is measured once from two `/proc/stat` samples 0.2 seconds
apart and scaled to the usable count, rounded down to at least one. With
`u = min(max(1, usable - reserve), idle)`, the automatic team is
`max(1, u - u // 3)`. The budget is recalculated when usable CPUs change.
A host application's original OpenMP team that differs from the usable count
is adopted and never raised. Explicit `threads` wins over the default;
`max_threads` caps either choice.

So under the rule an idle 24-thread laptop gives a pool of about 15, and the same laptop already
running two deck regressions gives a much smaller one — which is the right
answer, because the cores it would otherwise have asked for are not there.

Use `threads` only when an application wants an explicit preference; use
`max_threads` to box a run:

```python
davinci.settings.threads = 8       # explicit preference
davinci.settings.max_threads = 4   # effective pool: 4
davinci.settings.threads = None    # back to the engine's choice, still <= 4
```

If your application has already sized the pool, the rule adopts that and does
not raise it. It reads the size from the engine's own OpenMP runtime.

`davinci.run_setup()` returns the decision as a plain dictionary and logs the
same data once at INFO:

```python
{
    "device": "cpu",
    "threads": 2,
    "max_threads": 2,
    "max_memory_gb": 2.0,
    "machine_cores": 24,
    "usable_cores": 24,
    "idle_cores": 21,
    "reserve_cores": 2,
}
```

## 16. Memory and lifecycle

`forget()` releases what nobody else needs. A reference drops its index array and
becomes invalid; a command's answer (a generated owner) drops its columns, caches
and C++ handles and becomes invalid. On a layer read from the layout `forget()`
does nothing: the read keeps its rows, its merged view and its flat region, and
stays usable until the layout closes:

```python
# inputs: layout
layer = layout.read_layer(8, 0)
layer.forget()                  # None -- nothing happened; a read stays whole
layer.merged().forget()         # None -- a view the layer keeps stays with it
```

A reference and a generated owner go when they are forgotten:

```python
# inputs: layer
sel = layer.select([0, 2, 5])   # a "polygon_ref"
sel.forget()                    # False -- the reference was invalidated
grown = layer.sized(0.1)        # a generated owner
part = grown.select([0])
grown.forget()                  # True -- released; `part` still reads its rows
```

The merged view `merged()` hands out and the flat view `as_flat()` hands out are
kept by the layer they came from and go with it; `forget()` leaves them alone,
because selections of a view name its rows and a rebuilt view would be other
rows to them. A command may also answer its own receiver -- `merged()` of an
empty layer, `as_flat()` of a flat one, `evaluate()` with nothing to skip -- and
then `forget()` on the answer forgets the receiver.

A generated layer's rows live in the layout's store for as long as some layer
names them: its owner, a reference into it, or an edge layer derived from it.
When the last of them dies or is forgotten, the rows go too. A reference
copies no geometry.
[Memory and lifecycle](guide/memory_lifecycle.rst) has the same rules as a table.

## 17. Logging

The engine writes nothing to stdout of its own. Its Python diagnostics go to the
`davinci` logger:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
logging.getLogger("davinci").setLevel(logging.DEBUG)
```

At INFO it logs the run setup once (device, thread pool, ceilings); at WARNING a GPU
run that finds no GPU and a GPU memory back-off; at DEBUG the engine's heap
bookkeeping and a GPU run's note that the OpenCL device lane is off, with the
reason.

Three things go to **stderr** regardless of the logging configuration: the compiled
reader's summary of every open and every layer read (`[davinci] probed ...`,
`[davinci] layer 8/0 TOTAL: ...`, and `[davinci] WARNING: ...` for a malformed-input
finding under the `"warn"` policy); one `[FLAT]` line each time a hierarchical layer
is flattened (`DAVINCI_FLAT_LOG=0` silences them); and, at exit, the summary of
[Where the work runs](#where-the-work-runs-and-dependencies). [Logging](guide/logging.rst) has
examples.

## 18. Not built yet

Stated plainly so nothing above reads as a promise. The commands on this page take
flat and hierarchical designs, within the receiver restrictions stated beside each
command and the gaps below.

**Not implemented at all** — the five named gaps of
[SYNTAX.md §18](SYNTAX.md#18-what-is-not-implemented): the `switch` selector, the
directional half of `soft_connect` (soft connections are declared and honoured,
but joined like hard ones), `as_dots` on `texts`, `{a,b}` alternation in text
globs, and `fill_cell`. `count()` and `hier_count()` count raw objects on purpose,
per the reference's own wording, and `rounded_corners` takes its radii in microns,
float inputs included, with a plain integer `points >= 3`.

A `negative` output on an edge receiver is refused (`TypeError`). Which commands
keep a deep layer in its cells and which answer on the flattened layer is in
[SYNTAX.md § Geometry placement and execution](SYNTAX.md#geometry-placement-and-execution).

**Refused by name** — the `drc` function's shape and boolean expression nodes; the
check and length expressions are implemented.

**Out of scope, deliberately** — LVS device extraction and netlists, the
engine-configuration and tiling family, the `Source` object, the
iteration/collection statements, and the `clean`/`strict`/`non_strict` state model.

**Missing conveniences** — `.lyrdb` *reading* in Python (the
[`davinci-lyrdb2layout`](TOOLS.md) tool reads reports, the package does not), and
wheels on PyPI and hosted docs. Install with `install.sh` — a release bundle carries
prebuilt wheels ([INSTALLING.md](INSTALLING.md)) — or build from source
([BUILDING.md](BUILDING.md)).
