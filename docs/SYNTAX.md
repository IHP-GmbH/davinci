# Davinci — command reference

Every command the engine exposes, what it answers, and the options it takes.

This file is the **reference**: one entry per command, grouped by what it does.
[`USAGE.md`](USAGE.md) is the **guide** — it explains the model, the column
blocks, the memory lifecycle, and the reasoning behind the semantics that are
merely stated here. Read that one first if you are new; come back to this one to
look something up.

---

## How to read this

**Everything is a `Layer`.** `Layout.read_layer` returns one, every geometric
command returns one, and a command's result is a valid receiver for the next.
There is no separate result type to unwrap. (The object may be a subclass of
`Layer` the C++ implementation adds -- `isinstance(x, davinci.Layer)` holds.)
The exceptions are named where they occur: the measurements of §14 return
numbers, `split_*`, `andnot` and `fill_with_left` return tuples of layers, and
`edges()` returns columns.

**Four kinds of layer**, and a command accepts some and refuses the others:

| kind | holds | made by |
|---|---|---|
| **polygon** | closed rings, holes written as a cut line to the outer boundary | `read_layer`, booleans, `sized`, `extents`, … |
| **edge** | directed segments | `to_edges`, `first_edges`, `centers`, … |
| **edge pair** | two edges and the space between them | the distance checks and `ongrid` |
| **label** | text at a point | `read_labels` |

**Lengths are in microns.** Lengths, coordinates, sizing distances and grid
pitches (`ongrid`'s included) are in µm; area bounds are in µm²; angles are in
degrees; ratios and counts have no unit. A number may be an int or a float. Length
and area bounds are converted to database units with the layout's own `dbu`;
ratio and count windows keep their own conventions.

**Windows take one or two bounds, and the two-bound window is half-open.**
`with_area(2.0)` is an exact match; `with_area(2.0, 8.0)` keeps `2.0 <= area <
8.0`, the reference's own rule, so a shape exactly on the upper bound is out;
`None` opens either end (`float("inf")` is accepted for the upper one). A bound
is converted to database units once, exactly (a decimal fraction times the dbu,
rounded half away from zero), so `with_length(50.000001)` at a 1 nm dbu is the
bound `50000` and a rule that means "strictly more than 50 µm" is spelled
`50 + 1 / layout.dbu`. The ratio filters (§4) are the exception: their window
closes **both** ends. Every `with_*` has a `without_*` complement over the
same rows.

**A command reads its receiver merged unless it says otherwise.** This is the
reference's model, not a convenience: merged semantics is the default, and
`raw()` is the documented escape from it. A polygon layer's rows are its
MERGED polygons wherever a command reads them — `to_edges` gives the merged
boundaries (no interior seam, no keyhole cut line), `area` counts an overlap
once, a selection or a row filter keeps or drops a merged polygon, a count
window counts merged argument polygons, two shapes touching at one point are
one polygon. The engine can cache a merged region or rebuild it after eviction.
Polygon membership (`in_` and `not_in`) uses each operand's own semantics.
`join` concatenates stored rows, which may overlap until a later merge. The distance checks read their receiver merged too.

**The merge snaps as the reference does.** Before the union, every crossing of
two edges is rounded to the grid (nearest, a tie downwards) and cut into every
sloped edge whose line passes through the unit pixel around it; a vertex lying
within half a dbu of a sloped edge (its distance under 0.5 dbu where an end of
that edge lies on the vertex's own edge, or where the edge has such a cut
already) is cut into the edge too, so the merged boundary passes through the
vertex instead of keeping the edge whole. Horizontal and vertical edges are
never moved: their cuts are exactly on them. The rule, read from the
reference's edge processor, is written out in `src/kernel/geometry/merge_snap.hpp`.

**Properties, not calls.** Most of the surface is called; these are read as attributes,
without parentheses:

`size` `bbox` `props` `is_ref` `valid` `coord_dtype` `lay_type` `layer`
`datatype` `index_ref` `net_ids` `multiplicity` `flatness_ratio` `x` `y` `sizes`

Note that `is_empty()`, `is_edge_pairs()` and `is_raw()` **are** calls, despite
reading like the others.

**Layer data.** Beside the commands, a layer exposes its columns and identity.
Some are stored columns; others (the merged and bounding-box arrays, the
interactions, the projections) are computed on first use and cached, and can be
real work. None of them is a rule:

| name | what it is |
|---|---|
| `polygon_array` · `edge_array` · `edge_pair_array` · `text_array` | The column block of the layer's kind (`davinci.PolygonArray`, `EdgeArray`, `EdgePairArray`, `TextArray`); the wrong kind raises `TypeError`. **Properties.** |
| `merged_polygon_array` | The merged view's column block. **A property.** |
| `rows_with_vertices(at_least=None, exactly=None)` | Native int64 row positions matching the ring vertex count, in row order. `exactly` takes precedence. Pass the result to `select`. |
| `x` · `y` · `sizes` · `offsets` · `starts` | The vertex columns and the ring sizes and starts. **Properties.** On a reference, `x` / `y` / `offsets` are its owner's columns; `sizes` / `starts` describe the selected rows. See the frame restrictions below. |
| `vertices_of(i)` · `row_vertices()` | One row's coordinates; every row's vertices in row order. |
| `layout` · `lay_id` · `edge_owner_id` | The layout the layer belongs to, its registry id, and an edge layer's polygon owner. **Properties.** |
| `local_bbox_array` · `deep_bbox_array` | One bounding box per cell-transform variant: its local geometry, or its whole subtree. Index with `cell_trans_id`, not a polygon row. **Properties**, NumPy columns. |
| `merge_route` | `"deep"` or `"flat"`: where the merge of this layer runs. **A property.** |
| `multiplicity_totals()` | `(projected_row_count, doubled_area_dbu2)` for polygons, `(projected_row_count, None)` for kinds without area -- without flattening. The area can differ after non-orthogonal placement rounding. |
| `as_flat()` · `flatten()` | The flat view the router uses; an owning flat copy, registered in the layout. |
| `select(rows)` · `select_edges(rows)` | A reference over row positions; over edge positions. |
| `Layer.from_vertices(...)` · `Layer.from_rings(...)` · `Layer.from_edge_array(...)` · `Layer.from_edge_pairs(...)` | Build a layer from columns. Class methods. |
| `find_polygon_interactions(halo=0)` · `polygon_interactions_array` · `lattice_interactions_array` · `find_interaction_groups()` · `interaction_groups_csr` · `merge_interaction_groups(select=None, overlap=1)` | The interaction map: which rows touch which, the connected groups, and a merge per group. NumPy columns. |

A reference's owner may be the receiver's merged flat view.
`vertices_of(i)` reads stored-frame coordinates without projecting placements.
`flatten()` exports the selected polygons and their properties, including empty
selections and top-cell rows. Selected child-cell rows are projected through
their cell-transform variants, once per placed copy, into the top-cell frame;
the existing subset is preserved without selecting again on a flat owner.

**Geometry-changing commands return new layers.** `moved`, `sized`, `rotated`
return new layers. The reference's in-place spellings (`move`, `snap`, `rotate`,
`select_*`, `merge_props`) exist under their own names for deck compatibility and
are noted as such — in this engine they return a new layer too. `evaluate()` is
the exception for properties: it writes its columns onto the receiver and returns
the receiver, or a selection of it when its program skips rows.

---

### Probe point count

`design.placed_points()` returns the exact integer sum of each cell's probed
points over all layers times its multiplicity under the chosen top. It reads
only probe and placement tables, never flattened geometry. Unlike a float64
weighted sum, the native result stays exact beyond 2^53 and int64.

For vertex-count selection, use
`layer.select(layer.rows_with_vertices(at_least=16))` or
`layer.select(layer.rows_with_vertices(exactly=8))`. Positions follow the
receiver's `sizes` order, including references and raw polygon rings.


## Geometry placement and execution

Davinci keeps the layout hierarchy and chooses an internal representation for
each operation; the command spelling does not change. Every command runs when
it is called and returns a finished result. The receiver restrictions below say
where an operation needs projected geometry.

**What answers a command.** The commands `davinci.cpproute` routes run in C++ —
the geometry core in the second extension, `davinci._kernel`. The list
`davinci._cppops.ROUTED_COMMANDS` has 157 `Layer` command names, operators included: the booleans, `join` and
`merged`, sizing, the transforms and morphology, the row filters and shape
classes, the relational selectors, the edge and edge-pair commands, `corners`
and `with_angle`, the distance checks, `ongrid` and `drc`, `texts`, `nets`, the
property commands, density, fill, and the measurements. Outside that list,
`output` writes through the native report, the two interaction-map/group
finding calls use the compiled p5 kernels, and the `from_*` constructors
register geometry. The group merge is routed; `evaluate` runs its native
property program. On a run that may use a GPU (`"auto"`, the default, or `"gpu"`) the
one-layer distance checks and large net extractions may use the C++ kernels'
OpenCL device lane; everything else runs on the CPU as on a CPU run.

**How the C++ route holds a polygon read.** The read is kept at its stored rows —
each answered once in its own cell — only when the router admits it: in Davinci 1.4.0
it must project to at least 250,000 placed rows, at least 3 placed rows per
stored row, and at most half of its placed rows may need to go flat (rows whose
placed images cross or abut another's, projected and merged once beside the
stored ones). Any other read is flattened and merged in C++ the first time a
routed command needs it, so its answers hold one row per placed polygon. On the
documentation's demo layout (written by `docs/fixtures/make_doc_fixtures.py`),
`metal1` stores 5 rows that project to 10, so
`metal1.with_area(1.0).size` is `6` — the six placed copies of a 1 µm² row —
and `metal1.merged().size` is `10`. `size` and `hier_count()` of an answer
therefore depend on the way the read went; `count()` is the placed count
either way. With `DAVINCI_FLAT_LOG` on (the default; `0` silences it),
instrumented region builds and cached host-view builds log `[FLAT]` lines naming
the layer, command and reason. Direct polygon `flatten()` calls and property-row
projections do not emit these events. Below the router's sizes some answers
still stay in their cells: `merged()` of a deep polygon layer under bending placements (a
rotation off the quarter turns, or a magnification) on a CPU run merges each
cell's rows in that cell's frame in C++ and places the merged clusters into each
parent with one rounding per level (on a 30°-rotated and 2×-magnified test
layout, 8 placed rows merged to 2 stored rows); and the commands the table
under *Commands that keep a deep layer in its cells* marks "keeping the layer
in its cells".

`davinci.cpproute.route_counts()` says how many calls each routed command
answered, and a routed run prints that summary at exit.

**The flatness ratio.** There is no deep spelling of a command and no flat one;
you write `metal.width(0.23)` and the engine decides where to run it. One number
it can read without flattening anything is the layer's flatness ratio:

```python
# inputs: layer
layer.flatness_ratio        # stored rows / the rows the flat projection would hold
```

`settings.flat_ratio_force_flattening` (default `0.9`) is the threshold the
command bodies that route on it compare that ratio with — `as_flat()` among
them; not every C++ command reads it:

| ratio vs `settings.flat_ratio_force_flattening` (default `0.9`) | route |
|---|---|
| **above** the threshold | the layer is flattened and the flat kernel runs — the flat form is then at most about `1.11×` the stored rows, so it is simply cheaper |
| **at or below** it | the **deep** form runs on the stored rows, in the cells' own frames; `as_flat()` refuses |

**What is deep.** The merge; every boolean and `join`; `sized` with every corner
mode; `holes`, `extents`, `corners`, `extended`/`extended_in`/`extended_out`; the
row filters and the shape classes; every relational selector including the count
windows, `in_` and `covering`; `if_all`/`if_any`/`if_none`; the whole edge
surface (`to_edges`, the winding merge and the edge booleans, `centers`, the
anchored segments, `inside_part`/`outside_part`, `with_length`, the edge
`with_angle`); every distance check with `negative`, `props_eq`/`props_ne`,
`projecting`, the metrics and the rectangle error filter; `ongrid`; the `==`
and `!=` expression forms;
`nets`, the globals, `antenna_check` and `evaluate_nets`; `with_density` and `fill`; `texts`; and
`area`, `perimeter`, `count`, `hier_count`, `bbox` — plus `output`, which
expands a deep answer through its placements as it writes.

**Commands that keep a deep layer in its cells, and those that flatten it.**
Checked on the 1.3.1 build against the demo layout's `metal1` (5 stored rows,
10 placed, its child cell placed by translations only); under bending placements
see the paragraph after the table:

| command or option | on a deep layer |
|---|---|
| `smoothed` `hulls` `middle` `extent_refs` | answers, keeping the layer in its cells |
| `moved` `transformed` `snapped` | answers, keeping the layer in its cells |
| `rounded_corners` `rotated` `scaled` | answers on the flattened layer |
| `with_angle` / `without_angle` on a **polygon** receiver | answers on the flattened layer |
| `intersections` | answers on the flattened layers |
| the `==` expression form with the rectangle error filter, a property constraint, or a deep **edge** receiver | answers on the flattened layer |
| `props_copy` as a check option | answers on the flattened layer; like `props_eq` / `props_ne` it needs a net-carrying receiver (`connectivity.nets(layer)`) |

`negative` is not in this table: an edge receiver takes no `negative` (§9).

**Bending placements.** With a magnified placement, a placement off a quarter
turn, or a row whose images genuinely disagree (one image's edge is horizontal,
another's vertical), `extents`, `extent_refs`, `middle` and the box, square and
rectilinear predicates are measured in each cell's own frame, as KLayout does in
deep mode. On a test layout with one copy rotated by 30° and one magnified 2×,
each command in the table above and `sized`, the
filters, `corners` and `width` answered without a refusal: `merged()` in the cells (as
described above), `extents`, `extent_refs`, `middle`, `rectangles` and
`rectilinear` in the cells, the others on the flattened layer.

---

## 1. Opening a layout

```python
import davinci

layout = davinci.Layout("design.gds")            # or .oas -- the magic decides
layout = davinci.Layout("design.gds", "TOP")     # name the top cell
```

| command | answers |
|---|---|
| `Layout(path, top_cell=None)` | Open a layout and settle its hierarchy. |
| `.read_layer(layer, datatype)` | Read one layer — scoped, and under any global transform. |
| `.read_labels(layer, texttype)` | Read one label layer; refuses under a global transform. |
| `.global_transform(rotation, magnification, mirror, dx, dy)` | Set — or, called bare, reset — a transform every subsequent read applies. |
| `.layers` · `.label_layers` | The `(layer, datatype)` pairs the file actually holds, and the label ones. **Properties**, no parentheses. |
| `.extent` | The reference's `extent` — **a property**, returning a `Box`: the chosen top cell's box over **every** layer and text of the file, read or not (texts as their points, children through their placements, arrays included), built by **probing** the boxes the open already holds — no layer is read and no read moves it; empty for a top with nothing beneath it. `layout.extent.to_polygon_set()` is the chip rectangle a density or antenna deck divides by (`CHIP = extent.sized(0.0)`). Under `global_transform` the box is carried as the reference carries its extent. |
| `.file_extent` | The same box as `.extent` (its 1.3.x name). |
| `.netter()` / `.connectivity()` | A fresh netter. Both names work; `netter` is the reference's. |
| `.dbu` | Database units per micron. An **integer** — see the note below. |
| `.top_cell` · `.cell_count` | The settled top cell's name, and how many cells the layout holds. |
| `.cells` | The cell table, a `davinci.Cells`: `size`, `names`, `name(cell_id)`, `with_geometry(layer, datatype=0)`, `with_labels(layer, texttype=0)`, `local_polygons`, `local_vertices`. |
| `.path` · `.coord_width` · `.max_abs_coord` | What was opened, the run's integer width (`"int32"` or `"int64"`), and the widest coordinate seen. |
| `.totals()` | `(polygons, edges)` over every cell's local geometry. |
| `.instance_columns()` · `.array_instance_columns()` · `.cell_trans_columns()` · `.variant_edges()` | The placement tables, as zero-copy columns. |
| `.cell_graph` · `.hier_depth` · `.variant_matrix` · `.is_flat` | What the open derives: the child-by-parent cell graph (a compressed sparse row matrix held in C++, with `data` / `indices` / `indptr` / `shape` and `tocsr()`), each cell's depth, the per-variant transforms, and whether the design is flat. |
| `.top_cells` · `.chosen_top_cells` · `.placed_extent(tops=None)` · `.cell_geometry_boxes()` · `.set_read_scope(reach)` · `.store` | The core layout's own surface, forwarded by the wrapper: every top, the chosen ones, the placed box, per-cell boxes, the read scope, the layer registry. |
| `.core` · `davinci.CoreLayout` | The compiled layout the wrapper holds (`davinci._core.Layout`), for callers that want the bare open. |

`dbu` is an integer by design. A float `dbu` would put a float upstream of every
coordinate in the run; the reader and the geometry hold integer coordinates.

**A layer may be read only ONCE per `Layout`.** A second `read_layer` of the same
layer/datatype raises rather than handing out a second handle onto the same
arrays. Keep the handle you have. `forget()` releases a reference or a
generated layer and leaves a read layer (and the merged or flat view a layer
keeps) usable, so it never enables a second read.

**Every command runs when it is called.** Layout opening, layer reading and
every command execute in the call and return a finished result; a count or an
area is a plain Python value. [`execution/index.rst`](execution/index.rst)
describes the model.

---

## 2. Combining layers

| command | answers |
|---|---|
| `a.and_(b)` · `a & b` | The polygons covered by **both** layers, or the edges on both. |
| `a.not_(b)` · `a - b` | The polygons of `a` that `b` does not cover. |
| `a.or_(b)` · `a \| b` | Both layers' coverage, as one layer. |
| `a.xor(b)` | The area covered by exactly **one** of the two. `a ^ b` is accepted on the layers the C++ commands return; elsewhere spell it `xor`. |
| `a.andnot(b)` | `(a & b, a - b)` as a tuple of two layers. A supported deep polygon path computes both in one pass; other paths run the two operations separately. |
| `a.join(b)` · `a + b` | Both layers' rows in one layer, **concatenated and not merged**. |
| `a.merged(overlap_count=1)` | Merge this layer. **The** merge, and a command in its own right. |
| `a.raw()` | This layer's rows as produced, to be read **as is** — the escape from merged semantics. |

**The polygon booleans answer pieces.** They run in the C++ geometry core,
which answers its pieces as the rows (KLayout's answer) — kept in their cells
where the engine can prove that, flat otherwise — and a command that reads
merged polygons reads their merged view.

**The deep answer is hierarchical.** On a layout placed in quarter turns and
mirrors (both PDKs), a piece is answered in the cell its subject row is
stored in, against that cell's own subtree, and kept there — one row, shown
by every placement of the cell — unless some placement puts geometry from
outside the subtree over it; only such pieces are carried up, a copy per
placement, to the parent that sees both. That is how the computation holds
the answer; for report output a deep-generated polygon or edge layer is
projected through its placements, so the report has a marker for each placed
image. Any other layout answers per placed copy, in the top cell.

**`join` is not `or_`.** `join` concatenates rows and computes nothing;
`or_` unions coverage. Decks compose layers with `join` precisely because the
merge is not free, and a merge that nobody asked for shows up as time in a phase
that was supposed to measure something else. A `join` of reads
the router keeps hierarchical stays hierarchical, so a boolean after it is
answered in the cells rather than on flattened geometry.

`merged(overlap_count=n)` keeps points covered by at least `max(1,n)` source
polygons. For raw source ring `r`, let `w_r(p)` be its integer winding at a
point off its edges. Coverage is exactly `sum_r [w_r(p) != 0]`: each source
counts once, regardless of winding sign or magnitude. Both lobes of a
self-crossing figure eight are covered; a loop traced twice still counts
once, while two copies count twice. Opposite windings of different sources
never cancel. A hole, including one reached by an antiparallel keyhole cut,
has zero winding in its own source and contributes nothing. Already merged
outer/hole streams retain their signed topology when reused internally.

This follows KLayout's documented nonzero interpretation of each polygon
and its merge minimum polygon overlap count: fill each polygon where its
winding is nonzero, then count those polygon interiors. Applying nonzero or
absolute winding to the aggregate layer would allow cancellation between
sources or count a source's repeated traversal more than once. Only rings
whose winding can leave `{0,s}` for one sign `s` need a native per-ring
resolution; ordinary layers use the same merge and keep identical bytes.

**`raw()` and what it changes.** A raw layer's rows are read individually by
every subsequent command: each one alone in `inside`, `interacting` and the row
filters, each counted, each sized on its own with the results left unmerged.
The state does not travel — a select, a sizing or a boolean of a raw layer
returns a clean layer. Only `join` keeps its left operand's state. **A distance
check on a raw layer is refused**, because the reference measures each raw
polygon against itself and the others while this engine measures the merged
region; the answers would differ rather than merely cost more.

---

## 3. Sizing, transforms and morphology

| command | answers |
|---|---|
| `sized(d)` · `sized(dx, dy)` · `sized(d, mode)` | Polygons offset outward, or inward if negative. **Merged before and after** — except that two shapes which come to touch at a single point stay two polygons, as the reference's sizing keeps them. |
| `smoothed(d, hv_keep=False)` | Vertices removed while the outline stays within `d`. `hv_keep` preserves vertices on horizontal or vertical edges. |
| `rounded_corners(inner, outer, points)` | Corners replaced by circle segments. `inner` is the concave radius, `outer` the convex (microns), `points` the segments per full circle: a plain integer of at least 3. |
| `moved(dx, dy)` · `move(dx, dy)` | The layer shifted by a vector. |
| `rotated(degrees)` · `rotate(degrees)` | Rotated counter-clockwise by `degrees`. |
| `scaled(factor)` | Magnified. |
| `transformed(rotation, magnification, mirror, dx, dy)` | One affine transformation. |
| `snapped(*grids)` · `snap(*grids)` | Every vertex forced onto a grid. |
| `hulls()` | The outer boundaries, holes gone. |
| `holes()` | The holes inside the polygons, as polygons. |
| `extents()` | Every merged polygon's bounding box, as a polygon layer — one box per row, **not merged**. |
| `middle()` | A two-by-two dbu box on every row's bounding-box centre. |

**On a hierarchical layer.** `moved(dx, dy)` shifts every placed copy by the
same vector in the layout's frame: on a test layout with a copy rotated by 90°
and one rotated by 30° and magnified 2×, each placed copy's box moved by exactly
`(dx, dy)`. Placed with an off-quarter rotation or a
magnification, `extents()`, `middle()` and `extent_refs()` are measured in each
cell's own frame, as KLayout does in deep mode. Which of these commands keep a
deep layer in its cells, and which answer on the flattened layer, is in
[Geometry placement and execution](#geometry-placement-and-execution).

### `sized` corner modes

The mode names the cap applied where the offset **opens** a corner — convex
under growth, concave under a shrink. On the side it closes there is no mode to
choose.

| mode | bend angle |
|---|---|
| `diamond_limit` | 0° |
| `octagon_limit` | 45° |
| `square_limit` | 90° — **the default** |
| `acute_limit` | 135° |
| `no_limit` | unlimited miter |

Both spellings work: `a.sized(0.2, davinci.square_limit)` and
`a.sized(0.2, "square_limit")`.

**A shrink keeps what the offset leaves.** A feature thinner than twice an
inward offset is consumed, and a feature that is *part* of a shape is consumed
on its own: a U whose base is too thin comes back as its two arms, a plate with
a slit as the cores either side of it. That is the reference's answer, so
`(metal - slit).sized(-15).sized(15)` and `vias.sized(+d).sized(-d)` mean what
the decks that write them mean.

---

## 4. Row filters — selecting by a shape's own properties

Each returns the rows whose measurement falls in the window. Every one has a
`without_*` complement over the same rows.

### Size and extent

| command | measures |
|---|---|
| `with_area` / `without_area` | Polygon area. |
| `with_perimeter` / `without_perimeter` | Polygon perimeter. |
| `with_bbox_width` / `without_bbox_width` | Bounding-box X extent. |
| `with_bbox_height` / `without_bbox_height` | Bounding-box Y extent. |
| `with_bbox_min` / `without_bbox_min` | The **smaller** bbox side. |
| `with_bbox_max` / `without_bbox_max` | The **larger** bbox side. |
| `with_holes` / `without_holes` | How many holes the outline encloses. |

### Ratios

| command | measures |
|---|---|
| `with_area_ratio` / `without_area_ratio` · `area_ratio` | Bbox area over polygon area. |
| `with_bbox_aspect_ratio` / `without_bbox_aspect_ratio` · `bbox_aspect_ratio` | Bbox longer side over shorter. |
| `with_relative_height` / `without_relative_height` | Bbox height over width. |

`area_ratio` and `bbox_aspect_ratio` are the deck spellings of the `with_`
forms. A ratio window **closes both ends** — the reference registers its ratio
filters that way — so `with_area_ratio(1, 1)` keeps every rectangle.

`with_holes()` with no bound keeps the polygons with at least one hole. It
counts the holes of the **merged** polygons, so a keyhole donut read from a
file has one, and so does a ring drawn as four abutting bars; under `raw()`
a file-read outline has none.

### Shape class

These take no arguments.

| command | keeps |
|---|---|
| `rectangles()` / `non_rectangles()` | Four-point axis-parallel rectangles. |
| `squares()` / `non_squares()` | Four-point axis-parallel squares. |
| `rectilinear()` / `non_rectilinear()` | Every edge axis-parallel / at least one sloped edge. |

**`rectangles` counts vertices, not area.** A stored rectangle with one extra
collinear vertex is a non-rectangle under `raw().rectangles()`. Under the default
merged semantics the filter sees the merged outline, and a **generated** ring
carries no such vertex — `merged()`, the booleans and `sized` drop every collinear
joint on the way out — so the same rectangle **is** a box there, with or without an
explicit `merged()`.
`rectilinear` is weaker: an L, a staircase and a cut-line donut all pass it and
none of them is a box.

---

## 5. Relational selectors — against another layer

Every relation comes in up to four spellings. They answer the same question and
differ only in what they hand back:

| spelling | returns |
|---|---|
| `interacting(b)` | the rows that match |
| `not_interacting(b)` | the rows that do not |
| `select_interacting(b)` | the reference's in-place name for `interacting` |
| `split_interacting(b)` | **both** halves, as a tuple |

| relation | keeps the rows that … |
|---|---|
| `interacting` / `not_interacting` | share at least one point with `b`. |
| `overlapping` / `not_overlapping` | share non-zero **area** with `b`. |
| `inside` / `not_inside` | lie wholly inside `b`'s region. |
| `outside` / `not_outside` | lie outside `b`'s region. |
| `covering` / `not_covering` | wholly **cover** rows of `b`. |
| `in_` / `not_in` | have a ring that **is** one of `b`'s values. |

`interacting`, `not_interacting`, `covering` and `not_covering` take an optional
count window after the operand: `a.interacting(b, 2)` for at least two,
`a.interacting(b, 2, 5)` for a range. The count is over the argument's
MERGED polygons, as the reference counts: two abutting argument rows count
once, and a `raw()` argument counts each row as drawn.

**`split_*` returns a tuple**, in the documented order (matching, not matching):

```python
# inputs: metal, via
touching, clear = metal.split_interacting(via)
```

Available as `split_interacting`, `split_overlapping`, `split_covering`,
`split_inside`, `split_outside`, plus `in_and_out` for `in_` and
`inside_outside_part` for `inside_part`.

**`select_*`** exists for five relations and their `not_` twins:
`select_interacting`, `select_not_interacting`, `select_overlapping`,
`select_not_overlapping`, `select_inside`, `select_not_inside`,
`select_outside`, `select_not_outside`, `select_covering`,
`select_not_covering`. Each returns a new layer, the same rows as the plain
spelling.

**`pull_*` reverses the direction** — it returns the **other** layer's shapes,
not this one's:

| command | returns |
|---|---|
| `pull_interacting(b)` | `b`'s shapes that touch or overlap this layer. |
| `pull_overlapping(b)` | `b`'s shapes that overlap this layer. |
| `pull_inside(b)` | `b`'s shapes lying wholly inside this layer. |

**`if_all` / `if_any` / `if_none` return whole receiver shapes, never a cut
piece.** A condition that is a selection of the *same* layer combines by row
identity; any other result layer — a check's edge pairs above all — is
attributed to the receiver's shapes by contact. A reference to an unrelated
owner is refused:

```python
# inputs: metal, via
metal.if_any(metal.interacting(via), metal.with_area(0, 2.0))
```

`if_all` keeps the rows every condition selected, `if_any` the rows any did,
`if_none` the rows none did. Use these rather than `&` when the operands are
selections of one layer: `&` is a **geometric** intersection and will cut.

---

## 6. Edge commands

Get edges with `to_edges()` (a registered edge layer) or `edges()` (a tuple of
`(x1, y1, x2, y2)` columns, built now rather than stored — not a layer).

| command | answers |
|---|---|
| `inside_part(b)` / `outside_part(b)` | The parts of the edges strictly inside / not strictly inside a region. **Cuts** each edge at the boundary. |
| `centers(length, fraction)` | The centre part of every edge. |
| `start_segments(length, fraction)` | The part at the beginning of every edge. |
| `end_segments(length, fraction)` | The part at the end of every edge. |
| `extended(begin, end, outside, inside)` | Each edge extruded into a quadrilateral, one per edge, **not merged**. |
| `extended_in(d)` | Each edge extruded inward, into the polygon it bounds. |
| `extended_out(d)` | Polygons hugging each edge's outside, one per edge. |
| `intersections(b)` | The AND parts **plus the crossing points** of two edge layers, as point edges; a point on the AND part, its ends included, is not added, so a layer against itself answers its own edges and no corner points (as KLayout 0.30.9). |
| `with_length` / `without_length` | The edges whose length falls in a window. |
| `with_angle` / `without_angle` | The edges at an angle — see below. |
| `extent_refs(spec, mode)` | Bbox-relative points, lines or partial boxes, one per row. |

**`inside` and `outside` keep whole edges; `inside_part` and `outside_part`
cut them.** That is the distinction to reach for when a rule is about the part
of a boundary in a region rather than about which boundaries are in it.

`extended` takes its four distances positionally in the reference's order —
`begin`, `end`, `outside`, `inside` — or by name. Looking from an edge's start
to its end, the **inside is to the right** and the outside to the left; the
store's winding puts material to the right, so `inside` really is into the
polygon the edge came from.

`extent_refs` takes a named reference (`"center"`, `"bl"`, `"left"`, with or
without the reference's leading colon), or two relative coordinates for a point,
or four for a box or line — 0 for the box bottom/left, 1 for its top/right —
plus at most one output mode: `davinci.as_boxes` (the default) makes polygons,
`davinci.as_dots` makes edges.

---

## 7. Edge-pair commands

The distance checks and `ongrid` return edge-pair layers (a check expression with
`==` / `!=`, and every length expression, return edges -- section 9). These read them.

| command | answers |
|---|---|
| `polygons(e=0)` | Each pair as the polygon between its two edges, enlarged by `e`. |
| `first_edges()` | The first edge of every pair, as an edge layer -- the reference's `first_edges`, with its meaning (below). |
| `second_edges()` | The second edge of every pair. |
| `to_edges()` | Both edges of every pair as one edge layer, the first then the second, pair by pair: the reference's `edges` on an edge-pair collection, the order-free spelling of a pair. |
| `with_distance` / `without_distance` | The pairs whose edge-to-edge distance is in a window. |
| `with_internal_angle` / `without_internal_angle` | The pairs whose edges enclose an angle in a window. |
| `with_length(*bounds, both=False)` | The pairs whose length falls in a window; `both=True` requires both edges to qualify. |
| `is_edge_pairs()` | Whether this layer holds edge-pair rows. |

**Which edge is first** is the reference's choice, so `first_edges()` and
`second_edges()` select the same edges as in KLayout 0.30.9:

- a **two-layer** check (`separation`, `overlap`, `enclosing`, `enclosed`, ...) puts
  the edge of the layer the check is called on first and the other layer's edge
  second;
- a **one-layer** check (`width`, `space`, `notch`, `isolated`) between two edges
  of **one polygon** puts first the edge that comes earlier in the polygon's
  stored edge order (its contour starts at the lowest, then leftmost point; above
  100 edges the reference's own box-scanner order, which Davinci replays);
- a one-layer pair of **two polygons** puts first the edge of the polygon met
  first (`docs/KNOWN_DIFFERENCES.md`, KI-ORD-01: KLayout's choice there follows its
  internal processing order).

A layout placed turned or mirrored at right angles is checked in the top frame,
which is KLayout's flat answer; KLayout's deep mode picks in the cell's frame
(KI-ORD-02).

**`.polygons()` discards a zero-width answer.** A zero enclosure is a real edge
pair of zero area, so `.polygons()` drops it while the pair itself is there. When
a rule asks whether a check found *anything*, test the edge-pair layer — via
`first_edges()`, or `count()` — rather than its polygons.

**`.polygons()` also merges touching markers** where the reference keeps them
separate. Measured on `enclosing`: this engine returns 1 polygon where KLayout
returns 4, at **identical area**, and KLayout's own `.merge()` collapses its 4
to exactly this engine's 1. Marker *count* is what deck harnesses compare, so
this can read as a mismatch on a rule whose area is right.

---

## 8. Corners and angles

**`with_angle` is two different commands sharing one name**, chosen by the
receiver.

**On an edge layer** it filters edges by their own direction:

```python
# inputs: edges
edges.with_angle(45.0)                  # exact
edges.with_angle(0.0, 45.0)             # the half-open window [min, max)
edges.with_angle(45.0, davinci.absolute)  # compare the MAGNITUDE
edges.with_angle("ortho")               # a named family
```

The named families are `ortho`, `diagonal` and `diagonal_only`. The edge
form's window is **half-open** `[min, max)`, like every two-bound window; the
angle is the edge's direction without its sense, so a vertical edge reads `+90`
whichever way it runs.

**On a polygon layer it is the corner filter.** It answers edge **pairs** — the
incoming and outgoing edge at every corner whose angle falls in the window — and
the angle is the corner's, measured over the whole circle: 180 is a straight
continuation, a convex right angle reads 90 and a concave one 270.

```python
# inputs: polys
polys.with_angle(0.0, 87.0)      # every corner sharper than 87 degrees
polys.with_angle(270.0)          # the concave right angles
polys.without_angle(0.0, 87.0)   # every corner that is NOT acute
```

The receiver is merged first, and a vertex whose two edges are collinear — a
merge seam, the foot of a hole's cut line — is not a corner in either half.
`absolute` and the family words are refused on a polygon, as the reference
refuses them. On a deep layer the polygon form answers on the flattened layer
(see [Geometry placement and execution](#geometry-placement-and-execution)).

**`corners(*bounds)` is the marker form**: square markers on the corners whose
turn matches, one angle for an exact match or two for an inclusive range. Its
sign convention is the reference's — **a positive angle is a concave corner**,
which is not the convention `with_angle` uses. They are different commands.

---

## 9. DRC checks

The eight distance checks (and `sep`, an alias of `separation`), plus
`ongrid`. Each returns an edge-pair layer (the expression form below also has
edge answers). A check reads its receiver merged. A check on a `raw()` layer is
refused.

| check | asks |
|---|---|
| `width(d, …)` | Edges of **one** polygon facing each other closer than `d`. |
| `space(d, …)` | Outside sides facing each other — intra **and** inter polygon. |
| `notch(d, …)` | The space check **within one polygon only**. Polygon layers only. |
| `isolated(d, …)` | The space check between **different** polygons only. Polygon layers only. |
| `separation(b, d, …)` · `sep(b, d, …)` | The space check between this layer and another. |
| `overlap(b, d, …)` | The two-layer width check: this layer must overlap `b` by `d`. |
| `enclosing(b, d, …)` | This layer must enclose `b` by `d`. |
| `enclosed(b, d, …)` | This layer must be enclosed **by** `b` by `d`. |
| `ongrid(*grid)` | One single-point marker per vertex off the grid, in microns (`(gx, gy)` for two axes, `0` switches an axis off). It reads the merged corners. |
| `drc(expr)` | The reference's expression form: any comparison of a check or a length against a value — see below. |

### The options

The options share one syntax, **keyword and positional-flag form**, but which apply
depends on the check and the receiver: `props_eq` / `props_ne` are not available on
`width` and `notch`; an edge receiver takes no property constraint, no explicit
shielding, no `negative` and no rectangle filter; `negative` cannot be combined with a
property constraint; the rectangle filters apply to a polygon receiver's
`width`, `space`, `separation`, `overlap`, `enclosing` and `enclosed`. A combination that does not apply
is refused.

| option | effect |
|---|---|
| `euclidian` (`euclidean`) | Straight-line distance. **The default.** |
| `square` | Square metric. |
| `projection` | Projected distance only. |
| `angle_limit(deg)` | Ignore corners past this angle. |
| `projecting`, `projection_limits(…)` | Require the projected overlap to fall in a range. |
| `whole_edges` | Report whole edges rather than the overlapping part. |
| `shielded` / `transparent` | Whether intervening material blocks a measurement. `shielded` is the default. |
| `without_touching_corners` | Drop markers that only touch at a corner. |
| `without_touching_edges` | Drop markers that only touch along an edge. |
| `negative` | Return the complement — what passes rather than what fails. |
| `props_eq` / `props_ne` / `props_copy` | Constrain or carry the shapes' computed properties. |
| `one_side_allowed`, `two_sides_allowed`, `two_connected_sides_allowed`, `two_opposite_sides_allowed`, `three_sides_allowed`, `four_sides_allowed` | The rectangle error filter — see below. |

`foreign` is not one of these options: it takes the partner's place,
`layer.separation(davinci.foreign, d)`, and compares each polygon with the receiver's
other polygons (the `isolated` behaviour). Other two-layer checks do not take it.

Both spellings work wherever an option applies:

```python
# inputs: m1
m1.width(0.5, davinci.square, davinci.whole_edges)
m1.width(0.5, metric=davinci.square, whole_edges=True)
```

`projecting` supports comparison syntax, including the chained form:

```python
# inputs: m1, via
m1.separation(via, 0.3, davinci.projecting < 0.5)
m1.separation(via, 0.3, 0.5 <= davinci.projecting < 2.0)
```

### `drc(...)` — the expression form, and the polarity it buys

`a.width(0.5)` reports where the width is **below** 0.5. The reference's
universal `drc` function lets you ask the other questions, and it is here for
the check and length expressions:

```python
# inputs: m1, via
m1.drc(davinci.width < 0.5)                              # an edge-PAIR layer
m1.drc(davinci.width == 0.2)                             # an EDGE layer
m1.drc(davinci.width != 0.2)                             # both sides, EDGES
m1.drc(davinci.space > 0.1)
m1.drc(davinci.enclosing(via, davinci.projection) == 0.05)
m1.drc(davinci.length > 0.5)                             # the length filter
```

| operator | answers |
|---|---|
| `<` `<=` `>` `>=` on a check | an **edge-pair** layer, like the check itself |
| `==` `!=` on a check | an **edge** layer — these are a difference and a union of EDGES, not of pairs |
| any comparison on `length` | an **edge** layer (or edge reference) |

The receiver must be polygons; the reference refuses an edge receiver here too,
because the whole form is a compound-region operation. The ported decks spell
the same call as `a.width(0.5, filtering_option="==")`, and the two are one code
path.

**What is not here:** the reference's `drc` also takes shape and boolean
expressions — `if_any`, `interacting`, `&` and `|` over expression nodes. No
rule in the shipped decks (IHP SG13G2 and GF180MCU) writes one; compose the
supported layer commands in Python instead. A node this does not recognise is
refused by name rather than approximated.

### The rectangle error filter

How the reference states endcap rules — *at a metal corner at least one side
must be treated as an endcap*. A receiver polygon that is a **box** has its
markers waived when the sides they sit on form an allowed configuration: under
the endcap value on one side alone, or on two opposite sides, is clean; on two
**adjacent** sides is a corner and is reported.

```python
# inputs: via, m1
via.enclosed(m1, 0.05, davinci.projection, davinci.whole_edges,
             davinci.one_side_allowed, davinci.two_opposite_sides_allowed)
```

A marker counts for a side only when its first edge **is** that whole side, so
pass `whole_edges` or a partial marker counts for nothing and survives. A
receiver that is not a box is never filtered, and the waiver is per polygon.
Matching compares exact directed lattice endpoints: a rounded piece equal to
another box's whole side is matched to that box. A corner touch alone is not
a side match. Holes, notches and oblique sides make a polygon a non-box.
Available on `width`, `space`, `separation`, `overlap`, `enclosing` and
`enclosed`; refused on `notch`, `isolated` and edge receivers. The single-layer
forms apply the same first-edge side test as the two-layer forms. Negative
output is filtered after forming the complement.

---

## 10. Labels

```python
# inputs: layout
labels = layout.read_labels(63, 0)
labels.texts("VDD*")                     # a glob, as the reference reads a bare string
labels.texts(davinci.text("VDD"))        # a literal
labels.texts(davinci.pattern("VDD*"))    # glob, said out loud
labels.texts("VDD*", davinci.as_boxes)   # as boxes rather than labels
labels.texts_not("VSS*")                 # the complement
```

`texts(*args)` and `texts_not(*args)` take their arguments positionally: at
most one pattern, then at most one output mode. With no pattern, every label
matches. The glob alphabet is `*`, `?` and `[...]`; `{a,b}` alternation is
refused by name. `davinci.as_dots` is refused too: a generated edge layer takes
its polygon owner from its source, and a label layer has none. `read_labels`
refuses under a global transform.

---

## 11. Connectivity and antenna

`layout.connectivity()` returns a `davinci.Connectivity`, the netter:

```python
# inputs: layout, m1, via1, substrate
conn = layout.connectivity()             # or layout.netter()
conn.connect(m1, via1)
conn.connect_global(substrate, "SUBSTRATE")
conn.extract()
m1_nets = conn.nets(m1)                  # every row carries its net id
```

| command | does |
|---|---|
| `connect(a, b)` | Declare two layers electrically joined where their shapes touch. |
| `connect_global(layer, name)` | Join every shape of a layer into one named global net. |
| `soft_connect(a, b)` | Declare a soft connection — **joined like a hard one here**. |
| `soft_connect_global(layer, name)` | Soft-connect a layer to a named global net. |
| `connect_implicit(*patterns)` | Join same-named subnets whose label matches a glob. |
| `connect_explicit(*args)` | Join the listed net names, connected or not. |
| `clear_connections()` | Forget every layer, pair and declaration. |
| `extract()` | Run the net extraction now. |
| `nets(layer)` | The layer's shapes, each carrying its net id (see below). |
| `antenna_check(gate, metal, ratio, *diodes)` | The antenna rule: effective metal area against effective gate area, per net. Every marker carries the named values described below. |
| `evaluate_nets(primary_layer, secondary_layers, expression, variables=None, into=None)` | Run one expression per net and annotate the primary's shapes; `secondary_layers` maps expression names to layers. A method of the netter, and `davinci.evaluate_nets(...)` on the layout's newest netter. |

The antenna operands: a bare layer or `davinci.area_only(L)` counts area,
`davinci.perimeter_only(L, t)` counts `t` times perimeter, and
`davinci.area_and_perimeter(L, t)` counts both.

An antenna marker always has `ratio`. A limit above the reference epsilon adds
`max_ratio`, and adds `max_ratio_eff` only when diode area changes it by at
least the reference's relative epsilon. A default operand has `agate` or
`ametal`; a non-default operand has the applicable raw `a*`/`p*` values and
factors plus `a*_eff`.
Diode operands add the name-matched text values `adiodes` and
`diode_factors`. Sloped perimeter is rounded independently for each polygon
contour, then those integers are summed per net. `output` emits tagged values
in deterministic **name order**, so report comparison must match names rather
than positions; floats use `%.12g`.

`top_level(v)`, `name_prefix(p)` and `cache_rule_pairs(enabled)` are accepted for
deck compatibility and consume nothing.

**`layer.nets(connectivity)` returns the shapes annotated with net ids**, not merged.
If placements of one stored shape belong to different nets, the answer holds separate
copies in resolution frames; its `net_ids` column follows the returned rows. See
`USAGE.md`.

---

## 12. Properties

**These are computed annotations, not GDS `PROPATTR`.** A property is a
key/value pair a command attaches — net identity being the worked example.
Nothing here reads or writes the layout's own property records.

| command | does |
|---|---|
| `props` | The user property columns this layer carries. **A property**, no parentheses. |
| `evaluate(expression, variables, keep_properties=False)` | Run an expression over every row for what it writes. |
| `selected_if(expression, variables)` · `select_if` | The rows an expression is true of. |
| `split_if(expression, variables)` | Both halves, as the documented tuple. |
| `select_props(*keys)` | A new layer keeping only the named property columns. |
| `map_props(mapping)` | A new layer with property keys remapped; others dropped. |
| `remove_props()` | A new layer with every property removed. |
| `merged_props(overlap_count)` · `merge_props` | Merge, joining the properties of what merged. |

The expression notation is the reference's; `davinci.expressions` documents
exactly what is supported. A `scales(...)`, `aniso(...)` or
`aniso_and_scales(...)` wrapper is accepted and ignored.

**Aggregates need no command.** KLayout needs `area_sum`, `perimeter_sum` and
`length_sum` because its expressions are declarative. A Davinci deck is Python,
so `if layer.area() >= x:` is ordinary control flow over scalars that already
exist.

---

## 13. Density

```python
# inputs: m1
m1.with_density(0.2, 0.7, davinci.tile_size(100.0), davinci.padding_zero)
m1.without_density(0.0, 0.2, davinci.tile_size(100.0))
```

| command | answers |
|---|---|
| `with_density(*args, **kwargs)` | The tiles whose density falls inside a range. |
| `without_density(*args, **kwargs)` | The tiles whose density falls outside it. |

Options: `tile_size`, `tile_step`, `tile_origin`, `tile_count`, `tile_boundary`,
and the padding policy `padding_zero` or `padding_ignore`.

**What a density marker carries.** Every window a scan answers carries its
measurements as row properties -- `density_num2` and `density_den2` (twice the
material area inside the window and twice the window's denominator, in square dbu,
exact), `density_lo_ppm` / `density_hi_ppm` (the band, in parts per million) and
`density_mode` (0 for `with_density`, 1 for `without_density`). They survive
`select`, `join` and the property commands, and `output()` writes them beside the
window as the eight text lines the upstream IHP deck writes:

```
Local Density Window Violation
window_bbox_um    : (x1,y1) - (x2,y2)
window_area_um2   : W
layer_area_um2    : A
ratio_percent     : R
limit_percent     : L (min|max)
gap_percent       : G (below|above limit)
area_gap_um2      : G * W
```

Which bound is the limit is read off the band, the way the decks spell their rules:
`with_density(0, L)` is a **min** rule at `L` (the window is below it),
`with_density(L, 1)` a **max** rule at `L`, `without_density(lo, hi)` names the
bound the window fell outside, and a band open on neither side reports the nearer
bound with a gap of zero. Every percent is the exact rational of the integers,
rounded once to three decimals (half to even) -- the reference formats a double, so
the last digit can differ where the double was not exact; the integers are the
contract. `output(..., notes=None)` writes the bare window, `notes=[...]` replaces
the block (see §16).

---

## 14. Scalars and measurement

These return numbers, not layers.

| command | answers |
|---|---|
| `area()` | Total area, an exact `davinci.ScaledInteger`. With bounds, the polygons whose area fits. |
| `perimeter()` | Total perimeter, a `ScaledInteger`. With bounds, the polygons whose perimeter fits. |
| `count()` | How many raw objects the **flat projection** holds. |
| `hier_count()` | How many raw objects there are with each cell counted **once**. |
| `size` · `len(layer)` | How many rows this layer holds. **A property**, no parentheses. |
| `bbox` | The `davinci.Box` bounding every row. **A property**, no parentheses. |
| `is_empty()` | Whether the layer holds no rows. |

`size`, `bbox` and `props` are properties; everything else here is called.
`area` and `perimeter` are overloaded on purpose: bare, they are the scalar;
with bounds, they are the row filter.

**`count()` does not flatten.** The number comes from the multiplicity totals
the flatness machinery already keeps, which makes it exact and cheap — a bug in
the flattener cannot bend a count that never runs it. Both counts are **raw
objects, not merged regions**, so overlapping rows count separately. `count()`
is the placed count; `size` and `hier_count()` of a command's
answer depend on whether the engine kept the read in its cells (see
[Geometry placement and execution](#geometry-placement-and-execution)): on the
demo layout `metal1.size` is `5` and `metal1.count()` `10`, while
`metal1.with_area(1.0)` — answered on the flattened read — has `size` and
`hier_count()` both `6`.

---

## 15. Fill

```python
# inputs: m1, keepout
m1.fill((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0, exclude=keepout, margin=0.5)
placed, left = m1.fill_with_left((0, 0, 2.0, 2.0), hstep=3.0, vstep=3.0)
```

| command | answers |
|---|---|
| `fill(box, hstep, vstep, origin, exclude, margin, multi)` | Place a footprint on a step lattice wherever it fits inside. |
| `fill_with_left(...)` | `fill`, and the area it could not cover, together. |

`box` is `(x0, y0, x1, y1)` in microns — the fill cell's footprint **relative to
a placement point**. `hstep`/`vstep` default to the footprint's own width and
height; a bare number is an axis-aligned step, a tuple adds skew. `origin` is a
fixed lattice anchor, or `None` for the reference's auto origin — anchored per
island at its normalized first hull vertex. `exclude` is a polygon layer
subtracted from the fillable region.

---

## 16. Output

```python
# inputs: layout, violations
from davinci.report import report

rep = report("run.lyrdb", layout, "the run's title")
violations.output("M1.1", "Min metal1 width 0.23 um")
rep.save()
```

**Import `report` from `davinci.report`.** The attribute `davinci.report` is the native
function until something imports the submodule, after which it is the module — and the
native one refuses a `Layout` wrapper, taking only the core object. The explicit import
above is unambiguous and accepts either.

| command | does |
|---|---|
| `davinci.report.report(path, layout, description=None, threads=0)` | Declare the run's report against a layout. (The compiled `davinci.report` function spells the third argument `title`.) |
| `Layer.output(category, description, rows=None, notes=...)` | Write this layer into the **currently declared** report. Returns the item count it wrote. |
| `Report.save(hierarchical=True)` | Write the report and close it. Returns the total item count. A second `save` raises. |
| `Report.item_count` · `.layer_count` · `.saved` | Items and categories written so far, and whether `save` has run. **Properties.** |
| `Report.threads` · `.calibration` · `.layout` | The writer width chosen for this machine, the evidence behind it, and the core layout the report describes. **Properties.** |
| `Report.add_output(layer, category, description, ...)` · `.add_output_arrays(...)` · `.add_output_edge_arrays(...)` · `.add_output_edge_pair_arrays(...)` | The report-first writers `output` is bound to, and their array forms for columns built outside a layer. |

**Declaring a report is a statement, not an argument.** A later `output` writes into
whichever report was declared last, which is why it is not threaded through every check.
`output` raises if no report has been declared.

**`notes=` writes text values beside the geometry.** A `.lyrdb` item holds a list of
values and only the first has to be a shape; KLayout's marker browser shows the text
values stacked under the marker. `notes` takes, per row of the layer: `None` (no
text -- also how a deck suppresses the block a density result carries by default),
the name of a STRING property column, one sequence of str per row, or -- for a
one-row output such as a global density marker -- the row's lines themselves. A
callable is refused. `notes_format="..."` (instead of `notes=`) writes one line per
row from the row's own values, filled in C++: a printf-style line whose every
placeholder names its value, `%(name)<flags><width>.<precision><conversion>` --
flags `-+ #0`, conversions `d i` (a number's integer part), `f F e E g G` and `s`
(text), `%%` a percent sign. A name is a property column of the layer, else `row`
(the row's position in the layer), else a measure of the row in microns: `left`,
`bottom`, `right`, `top` on every kind, `area` (um^2) on polygons, `length` on edges,
`distance` on edge pairs (the shortest distance between the two edges). A row whose
named property is absent gets no line; an unknown name or a conversion that does not
fit its value raises before anything is written, naming the placeholder:
`width.output("M1.1", "min width", notes_format="width %(distance).3f um at
(%(left).3f, %(bottom).3f)")`. `rows=` subsets the notes as it subsets the geometry,
and a count that matches neither raises. The text is escaped exactly as KLayout's own
writer escapes it (`text: '...'`, backslash and quote escaped, control and non-ASCII
bytes as octal), so the file reads back whole. `davinci.writer.density_notes.
global_density_notes(bbox, chip_area, layer_area, ratio, limit, mode)` builds the
eight lines of a global density marker from the scalars a deck already has.

`save(hierarchical=True)` is the default and the one to use: it includes the design's
placement references in the report; `False` writes the cells without them (it does not
flatten the report). Both use the same native writer. The result is a KLayout-readable
`.lyrdb` marker database.

The `davinci-lyrdb2layout` tool converts a report back to GDS or OASIS, which is
how the output gets compared *geometrically* — against KLayout, or against the
design it came from. See [`TOOLS.md`](TOOLS.md).

---

## 17. Settings

Every setting is an attribute of `davinci.settings` (one `davinci.Settings` per
process). The full page — every default, its effect and the environment — is
[`guide/settings.rst`](guide/settings.rst); this table agrees with it.

```python
davinci.settings.device = "cpu"       # "auto" (default), "cpu", or "gpu"
davinci.settings.max_threads = 8      # hard ceiling
davinci.settings.max_memory_gb = 16   # memory budget, GiB
```

| setting | controls |
|---|---|
| `device` | Run device: `"auto"` (default: the OpenCL GPU where it is measured faster, the CPU everywhere else, the same answers; a CPU run on a machine without a usable GPU), `"cpu"` (every command on the host) or `"gpu"` (asks for the device: every eligible distance check and net join goes to it, whatever the measured costs predict; a warning once when none is usable). `DAVINCI_DEVICE` sets the default; an assignment wins. |
| `gpu_distance_min_edges` | On a run that may use the device, the merged operand size (edges) from which a one-layer distance check (`space`, `isolated`) is offered to the C++ kernels' OpenCL device lane, whose measured crossover and start-up policy then decides; default `0` (no fixed size cutoff), `None` keeps every distance check on the host. `DAVINCI_GPU_DISTANCE_MIN_EDGES` sets the default (`none` for never). |
| `threads` | Explicit pool size, or `None` (default) for the engine's choice; capped by `max_threads`. One OpenMP pool serves the C++ kernels. |
| `max_threads` | Hard ceiling on the pool, or `None`. |
| `max_memory_gb` | Memory budget in GiB that participating projections, batches and caches are planned under — not a hard limit (a command can grow past it between checks); `None` (default) uses machine headroom. `memory_headroom()` reports the bytes left under it. |
| `memory_ceiling_gb` | A deprecated spelling of `max_memory_gb`, kept for existing decks without a warning; new code uses `max_memory_gb`. |
| `temp_dir` | Directory for the engine's intermediate spill files; `resolve_temp_dir()` names the one in use. |
| `mode` | Compatibility hierarchy-semantics setting. `"deep"` is the only value; `"flat"` raises `NotImplementedError`, anything else `ValueError`. |
| `gpu`, `gpu_devices`, `max_gpu_memory_gb`, `machine_probe` | Inputs of the resource planner `davinci.machine.resources()`: GPU policy `"auto"` (default), `"on"` or `"off"`; device selectors or `None`; a positive per-device GiB ceiling or `None`; machine probe `"cached"` (default), `"measure"` or `"skip"`. `DAVINCI_GPU`, `DAVINCI_GPU_DEVICES`, `DAVINCI_MAX_GPU_MEMORY_GB` and `DAVINCI_MACHINE_PROBE` set the defaults. The switch `gpu` also gates GPU execution: `"off"` opens no device library and keeps every command on the host whatever `device` says, `"on"` asks for the GPU; the tests and CI name their path with it (`"off"` CPU, `"on"` GPU). `gpu_devices` also restricts the OpenCL lane's candidate devices when `DAVINCI_OPENCL_DEVICE` is unset. |
| `flat_ratio_force_flattening` | The materialisation threshold of the command bodies that route on it (`as_flat()` among them; not every C++ command): flatness strictly above it flattens and runs the flat kernel, at or below it runs the deep form. Default `0.9`, band `[0.0, 1.0)`. |

**`mode` and `flat_ratio_force_flattening` are different things.** `mode` is
a compatibility setting with one legal value; the ratio setting chooses, per
layer, whether a command body that routes on it materialises the flat projection
or runs on the stored rows. See [Geometry placement and execution](#geometry-placement-and-execution).

**Malformed-input policy.** Four settings say what the reader does with a
finding rather than letting it guess. Each takes `"warn"` (the default),
`"ignore"` or `"error"`:

`on_zero_width_path`, `on_degenerate_ring`, `on_collinear_ring`,
`on_malformed_xy`.

**Ceilings are not requests.** If `threads = 12` and `max_threads = 8`, the
pool is 8. If an application already chose a 5-thread pool, `max_threads = 8`
does not raise it. With no explicit preference, the engine chooses once: two
thirds, rounded up, of the smaller of the measured idle cores and the cores left after a
reserve for machine services (2 cores, 4 at 48 cores and up); it does not
resize the process-global pool between commands.

`max_memory_gb` supplies a budget to participating projection, batch and
resident-cache planners. A projection exceeding its allocation budget can
be refused before allocation. This does not enforce a process RSS limit;
temporary allocations and other held data can exceed the budget.

`davinci.run_setup()` returns a plain dictionary with `device`, `threads`,
both `max_*` ceilings, `machine_cores`, `idle_cores`, and `reserve_cores`.
The same dictionary is logged once per run at INFO.

`davinci.apply_settings(temp_dir="", findings=None)` is the binding that
mirrors `temp_dir` and the four malformed-input policies into the compiled
reader. `davinci.settings` calls it whenever one of those changes; a deck
never needs to.

---

## 18. What is not implemented

These gaps are deliberate and named. What is present but refuses an option
says so by name rather than answering approximately.

| gap | state |
|---|---|
| **`switch`** | The N-case conditional selector. Deferred — no analogue and no obvious composition. Not present. |
| **`soft_connect`'s directional check** | Soft connections are declared and honoured, but joined exactly like hard ones. The check that a soft connection must not join two nets in a particular direction is not implemented. |
| **`as_dots` on `texts`** | Refused: a generated edge layer takes its polygon owner from its source, and a label layer has none. |
| **`{a,b}` glob alternation** | Refused in `texts` patterns; `*`, `?` and `[...]` work. |
| **`fill_cell`** | No counterpart: Davinci writes markers, not cells. `fill` places footprints. |

Two behaviours read like gaps and are not: `count` / `hier_count` exist and
are exact, counting **raw objects** per the reference's own wording rather than
merged regions; `rounded_corners` takes its radii in microns, and `points` must
be a plain Python integer of at least 3 (booleans are refused).

**Ruled out of scope, not missing:** LVS device extraction and netlists, the
engine-configuration and tiling family, the `Source` object, the
iteration/collection statements, and the `clean`/`strict`/`non_strict` state
model. The reference's `enc` / `iso` aliases are not provided — write
`enclosing` / `isolated`. The `^` operator works on the layers the C++
commands return; `xor` works everywhere.

**The `drc` universal function is here for the check and length expressions**
(see [§9](#drc--the-expression-form-and-the-polarity-it-buys)); its shape and
boolean expression nodes are not, and are refused by name. A deck is Python, so
what such a declarative expression tree states is written as ordinary control
flow over the commands above.

---

## 19. The polygon validity check — `strange_polygon_check()`

`layer.strange_polygon_check()` returns a polygon marker layer computed from
each raw input polygon alone, before any merge with other polygons, regardless
of merged semantics.
Let `w` be that polygon's integer winding number away from its edges. If
both positive and negative winding regions exist, the markers cover its
entire nonzero-winding support, including both lobes of a figure eight.
Otherwise orient its nonzero winding positively and report exactly `w > 1`.
A legal rectangle, concave polygon or keyhole donut produces nothing.
The readers retain noncollinear zero-signed-area boundaries, including
equal-lobe bow ties; collinear boundaries are discarded.
Coincident antiparallel cut edges cancel; zero-width spikes and zero-area
parts produce no area marker. Same-winding lobes touching only at a vertex
are legal; opposite-winding lobes are non-orientable and are reported even
when they meet only at a vertex. Crossings round to the nearest database
grid point in the native sweep.

In hierarchy, each cell's own polygons are checked once and markers are
reported in that cell's context. Rotation, mirror and magnification preserve
the source-cell verdict. Rounding of a projected placement can change its
topology: flatten the input first to check that rounded projection instead.
The check runs in C++. A deck can call `metal1.strange_polygon_check().output("self_intersections")`.

---

## See also

- [`USAGE.md`](USAGE.md) — the guide: the model, the column blocks, the memory
  lifecycle, and the reasoning behind these semantics.
- [Geometry placement and execution](#geometry-placement-and-execution) — where a command runs on
  a hierarchical design, and which commands flatten a deep layer.
- [`internals/cpp_route.rst`](internals/cpp_route.rst) — the C++ route: what it
  answers and how a command reaches it.
- [`guide/settings.rst`](guide/settings.rst) — every setting, its default and
  the environment.
- [`TOOLS.md`](TOOLS.md) — the command-line tools.
- [`BUILDING.md`](BUILDING.md) — building the extensions.
