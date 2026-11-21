The hierarchy model
===================

A polygon is stored once, in its own cell's coordinates, however many times
that cell is placed; a deep command answers on the stored rows and never
materialises the flat projection behind the caller's back. This page is how
that is kept: what the placement tables are, how the engine finds which stored
polygons interact without flattening, where a group of them is resolved, how
a deep command is built from the flat kernels, how the router decides between
the two forms, and which of those pieces run in C++. It is for a contributor
adding or changing a command; the user's view is
:doc:`../commands/deep_and_flat` and :doc:`../guide/flattening`.

The C++ route (:doc:`cpp_route`) reads a layer as one flat merged region
unless one of its deep forms keeps the rows stored -- the merge audit of cut
layers, the cover route of abutting layers, the lift of a deep ``&`` / ``-``,
the merge under bending placements (all below), and the per-row commands that
answer in each cell's frame (``hulls``, ``smoothed``, ``middle``,
``extent_refs``, ``moved``, ``snapped``, ...); it extracts nets flat by
design.

.. contents:: On this page
   :local:
   :depth: 1

Cells, placements, variants
---------------------------

The layout database records, exactly as the file states them, one row per
``SREF`` and one row per ``AREF`` -- with the array's columns, rows and steps
kept symbolic, as integer coordinate deltas. The retained placement table
does not expand an array reference into its elements. Two elements of a
lattice interact when
``|dc * step_c + dr * step_r| <= span`` per axis, a property of the lattice,
so the answer costs a few offsets however many elements exist, where
expanding the array costs one placement per element.

The placements are uniquified into ``(cell, transform)`` **variants**, and a
polygon's ``cell_trans_id`` is its cell's identity variant -- geometry is
attached there and nowhere else. The Python :class:`davinci.Layout` derives
``hier_depth`` (each cell's shallowest level from the settled top) at open
and retains the child/parent edge columns. It constructs ``cell_graph``
(a native CSR over cells, child to parent, with duplicate multiplicities)
on first access. ``python/davinci/_cpphier_tables.py`` adapts the layout
columns for the compiled hierarchy drivers.

.. doctest::

   >>> layout = davinci.Layout("demo.gds")
   >>> layout.hier_depth
   array([1, 0], dtype=uint8)
   >>> layout.array_instance_columns()["columns"], layout.array_instance_columns()["rows"]
   (array([2], dtype=uint32), array([2], dtype=uint32))
   >>> metal1 = layout.read_layer(8, 0)
   >>> metal1.size, metal1.count(), metal1.hier_count()
   (5, 10, 5)

Finding what interacts
----------------------

The central question is which stored polygons touch or overlap somewhere in
the flat projection, including across cell boundaries. The public
:meth:`~davinci.Layer.find_polygon_interactions` and
:meth:`~davinci.Layer.find_interaction_groups` calls enter
``python/davinci/_port_p5_cmds.py``. The compiled map in
``src/kernel/port/p5/interactions.cpp`` retains stored-row attribution and
placement frames. A separate lattice table represents contacts between
placed copies, including two copies of the same stored row.

The group builder forms connected components of the stored-row pairs. It
chooses the deepest cell that dominates the members, then raises the group
for its lattice contacts. A merely shared ancestor is insufficient: resolving
in a cell replicates the result wherever that cell is placed, and must cover
the member images outside a particular occurrence as well.

:meth:`~davinci.Layer.merge_interaction_groups` lifts the selected groups and
unions them through the compiled group kernels. Ordinary
:meth:`~davinci.Layer.merged` uses the read merge described below instead of
consulting these groups.

.. warning::

   The three interaction-map/group calls support magnified and
   off-quarter-turn placements, and layouts with several top cells
   (using the top chosen at open). A nonzero halo across a magnified
   placement is still refused; see :doc:`../changelog`.

The deep core in C++
--------------------

The C++ route asks the geometry core for a stored-row answer where a native
driver can provide it. ``davinci._cppresolve`` binds the hierarchy index
(``src/kernel/hier/index.hpp``) and the placement columns from
``davinci.placement.host_plan``:

- **The halo map** (``halo_pairs``, ``src/kernel/hier/halo_map.cpp``) finds
  stored-row pairs whose images come within the requested distance, including
  contacts across sibling placements and array elements.
- **The resolve** (``resolved``, ``src/kernel/hier/resolve.cpp``) lifts group
  members into resolution frames and returns materialised ring columns
  tagged by frame. Frame tags keep independent cell coordinate systems apart.
- **The lift** (``lifted``, ``src/kernel/hier/lift_clip.cpp``) answers deep
  ``&`` and ``-`` in their subject cells against the intruders that reach
  them. Its regular placement form takes unmagnified quarter turns and
  mirrors. ``davinci._cppresolve.LIFT_MIN_COPIES`` gates its use; a declined
  lift leaves the dispatcher to try another supported native form.
- **The ring tidy** (``src/kernel/bridge/ring_tidy.cpp``) removes straight
  joints and winds generated rings before they are stored.

A native form can decline because of placement, attribution, coordinate or
work-budget limits. The dispatcher can then try another native form, including
the flat region where the command supports it. If no native form answers,
the command's interface validates the call and raises; it does no geometry
work. ``route_counts()["fallback"]`` counts those interface refusals
(:doc:`cpp_route`). A driver's decline alone does not imply a refused public
call.

The deep forms, family by family
--------------------------------

.. list-table::
   :header-rows: 1

   * - module
     - role
   * - ``_cpphier_tables.py``
     - layout placement columns, variants and acceptance checks for native drivers
   * - ``_port_p5_cmds.py``
     - interaction maps, groups and group merge adapters
   * - ``_cppresolve.py``
     - halo maps, group resolution and the deep boolean lift
   * - ``_cpphier.py``, ``_cpphier_cover.py``, ``_cpphier_join.py``
     - merge audits, context checks, partial booleans, cover and join forms
   * - ``_cpphmerge.py``
     - hierarchical merging, including bending placements
   * - ``_native_builders.py``, ``_hostforms.py``
     - adapters for attributed rows and validated command arguments
   * - ``cppnets.py``
     - flat net extraction through ``_kernel.net_components``
       (``src/kernel/connectivity/net_components.cpp``); the antenna's
       per-component area and perimeter sweep is in
       ``src/kernel/connectivity/component_totals.cpp``
   * - ``flatness.py``
     - the ratio and explicit deep/flat routing queries

Net extraction expands the connectivity layers to flat copies and closes
their touches in a compiled union-find. Net-constrained checks therefore use
flat net identity; compare two net-bearing answers only when the same
extraction made both (:doc:`../guide/connectivity_and_antenna`).

A deep-generated layer is attributed per row by its ``cell_trans_id`` (a
polygon) or a variant column (an edge), and the report expands it through the
placements as it writes. A placement group carries a construction only when
the transform preserves it: quarter turns and mirrors do, magnification and
off-quarter-turn placements do not, and a row whose images genuinely disagree
refuses by name.

The router and the refusals
---------------------------

:attr:`davinci.Layer.flatness_ratio` is the rows a layer stores over the rows
its flat projection would hold -- how close the stored form already is to the
flat one, which is exactly how expensive flattening it would be, and neither
operand needs a flatten to know. The router is one comparison: strictly above
:attr:`davinci.Settings.flat_ratio_force_flattening` (default 0.9) the layer is
flattened and the flat command runs on the flattened rows; at or below it, a
command that **declared** a deep variant runs it on the stored rows, and one
that has none **refuses** by name, saying what to do instead.

.. warning::

   **A new command declares its route.** ``flatness.route(layer, deep=True)``
   says the caller has a deep form; ``flatness.prefers_deep(layer)`` says this
   receiver should take it. A command that passes neither keeps the router's
   named refusal, so nothing ever silently takes a route that does not exist
   for it. If your command cannot answer deep yet, refuse by name -- a refusal
   that names the layer, the ratio and the threshold is a usable answer where
   a wrong one is not -- and never flatten behind the caller's back.

On the C++ route a deep layer is answered in its cells or on its flat merged
region (the sections below), so a command with a deep form answers where the
router alone would refuse -- ``hulls`` keeps the five stored rows, in their
cells:

.. doctest::

   >>> metal1.flatness_ratio
   0.5
   >>> metal1.merged().width(0.23).size
   1
   >>> metal1.hulls().size
   5

Two receivers are deep at any ratio: a reference (flattening renumbers the
rows it names) and an edge owner whose rows sit in cell frames (an edge
stream has no flat projection). The flattened view is cached on the layer, so
a deck that runs twenty commands over one near-flat layer flattens it once.

The C++ route: cut layers at stored size
----------------------------------------

A routed command reads a layer as one flat merged region. For a via or contact layer that is most of
the work: on an IHP test chip via2 stores 18,927 squares that stand for
5,357,445 flat ones. The **merge audit** (``src/kernel/hier/merge_audit.hpp``)
proves, without flattening, that every stored row is in every placement one
whole merged polygon: every pair of row occurrences that touch -- a shared
edge or corner counts -- is found in the one cell where the two belong to
different items (an own row, a placement), and it must be the same
axis-parallel rectangle on the same spot (a *twin*, which the merge folds into
one). Two identical placement records of one parent are *ties* and are not
searched; members of one array are searched once per lattice offset at which
their boxes touch, and so are two records on one lattice that place different
children. A twin pair of two different rows is kept once per pair, not once
per occurrence. A row that is not an axis-parallel rectangle stays only
when it is a simple polygon (at most 64 vertices, no self-touch) that touches
nothing. Any other touching pair is a *crossing*: both rows -- with every row
twin-connected to them, and every row that is neither a rectangle nor a simple
polygon -- go **flat**, in every placement, and are merged and answered by the
flat route; every other row stays stored. A seal ring's chamfered corners
abutting its bars are the usual case: one cell placed once, and the rest of
the layer stays at stored size. When more than half of a layer's flat rows
would go flat, the layer keeps the flat route.

On an audited layer (``davinci._cpphier``) ``squares``, ``non_squares``, the
``bbox_min`` / ``bbox_max`` / ``bbox_width`` / ``bbox_height`` and ``area``
windows, ``a - b`` and ``a & b`` against an empty or non-overlapping ``b``,
and ``join`` of two subsets answer once per stored row, and the answer is a
subset of the stored rows -- never a flat copy. A quarter turn trades the
axes, so a width or height is measured in the axis classes the row's cell
occurs in, and a row whose classes disagree sends the command to the flat
route. ``not_outside`` / ``outside`` and the uncounted ``interacting`` /
``not_interacting`` against a polygon layer read the same image relation as
the partial booleans: a rectangle image inside the other layer, or one whose
box its boundary crosses (for ``interacting``: meets, border included), meets
it; one outside does not. A row decided the same way in every image stays
stored, the rest go flat with their twin groups. ``to_edges`` of rectangles
is deferred: an exact 0 / 90 degree angle filter, or a length filter that
keeps neither the width nor the height of any kept rectangle (a side's
length is the same in every unmagnified orthogonal placement), removes the
stored rows' edges without reading one. Any other edge command makes the
edges from the flat merged region; a subset that has not built that region
makes it for its edges alone and does not keep it, and a whole read that
holds no region yet does the same. An edge relation (``not_outside``,
``inside``, ``interacting`` and their negations) or a distance check of
deferred edges reads a copy of them made for that call: the layer stays
deferred, and a relation's answer owns its kept edges instead of naming rows
of the copy. A read's region taken as another command's argument is likewise
built for that reader while the read holds none. Each later reader pays the
build again, and the flat sets do not stay for the rest of the deck: on
caravel_180056c6 the contacts' flat region would hold 13.76 million squares
(at 112.5 bytes each) and their 55 million edges (16 bytes each), about
2.4 GB. Any other command builds the flat merged region from the subset's own
rows on first use: the stored rows' projection and the flat part, which never
touch, joined side by side -- never re-merged through a ring export, which can
fill a hole whose corners are polygons meeting at a point. Layers whose flat
count is below 250,000 rows (``davinci._cpphier.F_SMALL``) or below 3 times
their stored rows (``davinci._cpphier.MIN_REUSE``) are not audited at all. The audit's per-row columns reach Python as read-only views of
its own vectors, and an audit lives as long as the read it audits.

``space`` and ``enclosed`` on an audited layer run on the **context pass**
(``src/kernel/hier/two_layer.hpp``) instead. Its subject is the kept rows
plus the flat part's merged polygons, as rows of the top cell, so every subject
shape is one whole merged polygon. A row is one ring, so a polygon with holes
enters as a keyhole ring, merged back where the pass reads it; the flat part
(and a derived enclosing layer, below) is written by
``Region.vertex_keyhole_rings``, whose cuts round no landing (:doc:`writer`):
a cut rounded onto a sloped edge between grid points would, merged back, bend
that edge by up to half a dbu. Joining a polygon's holes by vertex cuts can
cost its holes times its vertices, so the call takes a work bound
(``KEYHOLE_WORK`` in ``_cpphier.py``) and, past it, the check takes the flat
route. For every placement of a cell the pass
gathers the *foreign* shapes within reach -- those not drawn by that
placement's own subtree -- in the cell's frame; placements with the same
foreign geometry share one *context*, and array members are classified by
their distance to the array's border rather than keyed one by one. An array
inside a parent cell placed many times (the vias of a standard cell) is keyed
once per placement and parent orientation, not once per occurrence of the
parent: one query over the array's windows asks whether anything outside that
parent occurrence comes within reach, and where nothing does, every member's
foreign geometry lies in the parent's own subtree, the same relative to the
member in every such occurrence. The order of two twins' occurrences, the one
absolute input of a context, is kept by a common translation, hence the
orientation in the key. Arrays something outside reaches keep their own
keying (on OpenTestChip, 449,032 of via1's 461,657 arrays share one). An
``enclosed`` against routed metal gains nothing yet: the routing over a standard cell reaches every array in it,
so each still keys its own. Each cell's
own shapes are then checked **once** against what every placement shares (the
cell's own shapes and its subtree's within reach), and **once more per
context** for the shapes something foreign reaches; a shape nothing foreign
reaches keeps the first answer in every placement, because whatever could
change a pair of it -- a partner or a shield -- lies within the rule distance
of it. For ``space`` the shapes of other placements within reach are partners
(not only those touching), each pair is found from both of its shapes and kept
once. A partner from another placement enters a context as its **edges that
reach the cell's shapes** -- each edge whole, a horizontal or vertical one cut
to the cell's box grown by twice the reach along its own line -- so placements
that see the same local geometry share one context (20,000 members of an
array beside one 2,002-vertex polygon share 3 contexts; a partner held whole
would differ per member and make one context each). An edge whose box misses every
window pairs with nothing and shields nothing; sloped edges are never cut, so
no line moves. ``whole_edges`` and a projection window read whole edges: for
those the pass keeps every partner edge uncut. Memory of ``space``'s answer,
measured on a 1,000 x 1,000 array (2.0 million pairs): 194 B per distinct pair
at the peak -- each pair found twice (128 B), the order of the found rows that
drops the repeats (8 B), the answer (64 B) -- and 36 B per pair held
afterwards; the flat route on the same layer peaks at 409 B and holds 162 B.
For ``enclosed`` the other layer is read as stored rows (or, for a
small derived layer, as its flat region in the top cell; a large one keeps
the flat route) and clipped near each subject shape, its sloped edges whole: a
clip box that would cut a sloped edge off the dbu grid is first grown over that
edge (a rounded cut moves the edge's line by up to half a dbu, and a pair
across it came back split in two). A polygon of more than 64 vertices is read
through a box tree over runs of 32 of its edges: a subject shape's clip keeps
the runs it meets and replaces every run it misses by one segment between the
run's ends, which lies in the run's box and so leaves the polygon's inside near
the shape as it is -- no seam is ever cut into the polygon (16 B a vertex and
64 B a run, for the pass). The markers are placed per placement into the flat answer. A
square metric, a net constraint, and for ``enclosed`` ``whole_edges`` or a
projection window keep the flat route, as does -- for ``space`` -- a large or
hollow flat-part polygon whose box reaches more than 100,000 row images (a seal
ring's frame, whose reach would be the whole chip; its diagonal corner bars are
taken). ``enclosed`` never puts the flat part in the pass: an enclosed pair
belongs to one subject polygon, so the flat part is answered on the flat route
beside it.

**Partial booleans.** ``a & b`` and ``a - b`` where ``b`` overlaps some of the
kept rows (an active or poly layer under a contact layer) ask, per stored row,
how its images lie against ``b`` in *every* placement
(``src/kernel/hier/image_relation.hpp``): an image is *cut* when an edge of
``b``'s merged region meets its open interior, otherwise wholly inside or
wholly outside, by the side of its centre (a ray towards +x, read at the first
crossings that do not cancel). The placements are walked from the top; a
subtree whose placed box no edge of ``b`` enters is marked once per cell, not
once per placement. Where edges do enter -- a standard cell's own gates lie
among its own contacts -- the cell's own rows are answered once per *local
context*: the edges of ``b`` that meet the open window around those rows,
mapped back into the cell's frame (a mirrored placement's edges reversed, an
axis-parallel edge clipped to the window) and sorted, are the occurrence's
key; occurrences with the same key, in any orientation, see the same region
inside the window and reuse one answer, so a cell is tested image by image
once per context it is placed in, not once per placement (a window no edge
meets is answered by its centre). When ``b`` is related as its placed images,
never merged (the *union form*: rings that may abut, overlap and nest), an
edge can lie inside the region, and the edges in the window fix only how the
winding sum changes there, not its value; the key then also holds the sum at
one reference point of the window (the same point in the cell's frame for
every occurrence, on no key edge), which settles the union everywhere in the
window. Per thread it keeps 32 B a key edge, 8 B a key's level and 1 B an own
row per distinct key, under 64 MiB. The key pays where a cell holds many asked
rows (a standard cell's contacts); a caller whose rows are a few a cell asks
for none (``contexts=False``): the cover booleans and the small-receiver route
relate placed images unkeyed, because there the key's window edges and its
winding count cost more than the image tests it saved (measured on the
greyhound_09 ``nactiv`` / ``pactiv`` derivations). A
row whose images all lie
inside stays stored in ``a & b`` and leaves ``a - b``; one whose images all lie outside the reverse;
a row with a cut image, or images on both sides, goes flat with its whole
*twin group* (rows drawing one rectangle on one spot must leave together, or
the clean ones would draw it again beside the flat part), and the flat part
takes the boolean the flat route's way. On SRAMBlocksTest_filled
``cont_sq & nactiv`` keeps 239,420 of the contact rows stored and
``cont_sq & pactiv`` 344,226; 2,281 rows go flat over the three booleans of
the contact table. Memory: ``b``'s edge grid (16 B an edge, 4 B per bin entry,
12 B a bin; an edge enters only the bins its segment passes through, so a long
sloped edge costs its length in bins, not its box's area), 1 B a row and a cell
per thread, then the flat rows' images. The
grid is built in parallel -- counted, then filled through atomic slots, each
bin's ids sorted afterwards so the grid is the same for every thread count.

**Joins.** ``a.join(b)`` of an audited layer and any other polygon layer
(``activ.join(gatpoly).join(cont)``, which every command reads merged) asks the
same question with *touching* counted as cut: an image that shares an edge or a
corner with ``b`` merges with it in the union. A row whose images all lie
inside ``b`` is absorbed by the union and drops out; one whose images all lie
apart from ``b`` -- not even touching -- is a merged polygon of its own and
stays stored; the rest go flat (with any twin that would otherwise stay) and
join ``b``'s rows in the flat part, which is held unmerged and merged once, when
a command reads it, not united into a merged region at every step of a chain.
The part holds rows as the read stored them -- the rows
going flat and a flat part that is the projection of read rows, placed -- and
never a merged region's ring export, so the part is merged once, from the
rows as read (:doc:`writer` has the export's keyhole cut rule). When
both operands are audited reads, the one placing more
images stays stored. The answer keeps its operands: its *rows* -- what
``output`` writes and ``size`` counts, every operand's rows unmerged -- are the
route's own, built only if something reads them, while every other command
reads the kept rows and the flat part. A ``separation`` of the answer runs tile
by tile, as below; the part, like each tile, merges only the rows the other
layer reaches (the route's near-merge, asked whatever the partner's count).
On SRAMBlocksTest_filled the GatPoly:filler union
``activ.join(gatpoly).join(cont)...`` absorbs 583,914 contact rows, sends
2,986 flat and keeps none.

**Shape filters of a cut layer.** When every kept row is a rectangle, the
angle and circle checks are answered per stored row: ``area_ratio`` (1 for a
rectangle), ``bbox_aspect_ratio`` (a value within 1e-9 of a bound keeps the
flat route), ``with_holes`` / ``without_holes`` (a clean row has none), and
corners (``with_angle`` on polygons) from the flat part alone when the window
certainly excludes -- negated, holds -- 90 degrees. ``to_edges()`` is
deferred: an exact absolute 0 or 90 degree edge filter narrows which of the
rectangles' edges remain without reading one, and once none remain the layer
is that filter chain on the flat part's edges alone; anything else turns it
into the route's own answer of the recorded chain first.

**Tiled two-layer checks.** ``enclosed`` against a large derived layer (which
the context pass refuses) and ``separation`` run the flat route's own check
tile by tile over the kept rows' images, never over the whole flat region: a
tile gathers the images within a halo of it (the reach plus the largest image)
and keeps the pairs whose subject edge's midpoint lies in it (half-open tiles),
which is exact because a pair is decided by its subject image and what lies
within reach of that image. The other layer's polygon boxes are bucketed once
by the tile grid (8 B an entry); a tile no polygon comes near is skipped
unread, and every other tile checks against only the polygons within its halo,
whole (a pair's partner edge and every shield lie within reach of an image
touching the tile) -- never the whole other layer once per tile, and the layer
itself, not a copy, when every polygon is near. Within a tile only the images
in the grid cells (eight halos a side) that a partner box grown by the reach
meets are gathered, one placement-tree query per run of such cells along a
grid row: an image no partner edge reaches pairs with nothing and shields
nothing, and twins share a box, so both come. The reached cells are painted
on a difference array of the grid (4 B a cell, at most 1,024 cells a side;
64 B a partner box), so their memory does not grow with the partner boxes'
area -- a merged net or a plate spans every cell of every tile; listing each
box's cells would take 17.5 million entries for 100 boxes spanning a 1 mm
tile. When every cell is reached the tile takes its whole grown box in one
query -- only then: a filler reaching most cells can miss the dense array
among them. Each tile is handed over as an unmerged carrier, so the check
merges only the images the partner reaches. A tile holds at most a million
images. The answer's pairs are not bounded by a tile: a pair-dense check
keeps every pair, as the flat route does -- the saving is the merged flat
region, not the pairs.

**Off-grid vertices.** ``ongrid`` of a cut read whose kept rows are all
rectangles is certified without placing an image: when every kept rectangle's
corners lie on both grids in its cell's frame and every placement of the layout
(origin, and both steps of an array) does too, every image's corners do under
any orthogonal placement, and a kept rectangle is its own merged polygon -- so
only the flat part is checked. Otherwise the route answers.

**Shrinks.** ``sized`` with both offsets negative drops, without placing an
image, every kept rectangle whose narrower side is at most twice the smaller
shrink: a kept row is a merged polygon of its own, apart from everything, so it
shrinks alone, and such a rectangle shrinks to nothing in every corner mode
under every orthogonal placement. The flat part, and any kept row that
survives, are sized on the route. The decks find over-wide contacts as
``cont.sized(-d).sized(d)`` with ``2 d`` the contact's width; on
SRAMBlocksTest_filled every one of the 14.7 million contact images vanishes
this way without being placed. A growth of kept rows takes the route.

**Counts.** ``size``, ``len`` and ``is_empty`` of an audited layer whose flat
region is not built come from the rows: the sum of the kept rows' occurrences
when the audit met no twin and no tie, otherwise the distinct image boxes,
counted tile by tile -- plus the flat part's count.

The C++ route: booleans of abutting layers (the cover route)
------------------------------------------------------------

A standard-cell layer -- active, an implant, Metal1 -- is a few hundred stored
rows placed tens of millions of times, and the rows of neighbouring cells
abut, so the merge audit cannot prove each row a whole merged polygon and
declines the read. A boolean needs no merge: the stored rows' images *cover*
the layer, overlapping and abutting as they may, and ``a - b`` is the union
over the images of ``image - b`` (``a & b`` likewise). ``davinci._cpphier_cover``
answers so:

- **A row decided in every image.** An image whose interior shares no area
  with ``b`` is its own piece of ``a - b`` and adds nothing to ``a & b``; one
  inside ``b`` the reverse. A row whose images all lie on one side answers for
  every one of them as stored, whatever its neighbours are; the images are
  related to ``b`` as in the partial booleans above
  (``src/kernel/hier/image_relation.hpp``).
- **A cut shared by every image is taken in the cell.** A row cut by ``b`` is
  usually cut by ``b``'s rows that its own cell draws (an implant over half a
  tap). With ``o`` those rows and ``q = row - o`` in the cell's frame: when no
  image of ``q`` shares area with ``b``, every image has ``row - b = q`` and
  ``row & b = row & o`` -- computed once, in the cell, and kept as rows of it.
- **The flat part.** Only the rows of cells where that fails are projected,
  merged and taken flat.

The answer, a ``HierCoverLayer``, is a small row table -- rows in their cells'
frames, each with the cell and the placement variant it is projected through
-- and the flat part, which may touch the rows' images. Every command other
than ``-`` / ``&`` reads its merged region (the images and the part merged
together), built on first read. The net extraction never builds it: a deep
stack places the cover's stored rows itself and answers the cover per placed
copy. A read whose flat region an earlier command built still stays a deep
operand of ``&``, ``-`` and ``join``: it is lifted where the cover route would
take the pair. Memory: the kept rows' vertices
(two coordinates each) and 24 B a row; while relating, the partner's edge grid
(16 B an edge) and the placement index, released after; the flat rows' images;
nothing per kept image.

The C++ route: the merge under bending placements
-------------------------------------------------

A placement that turns off the quarter turns or magnifies -- a *bending*
placement, common in photonics layouts -- does not carry a construction from
its cell into the parent unchanged: a rotated or scaled image of a polygon
lands on the grid only after rounding. On a CPU run, ``merged()`` of a deep
polygon layer whose plan bends a placement over its own rows
(``davinci._cppbent.merges_in_clusters``) is the **cluster pass**,
``_kernel.bent_merge`` (``src/kernel/hier/bent_merge.hpp``), and builds no
flat view:

- **Items, from the leaves up.** A cell's items are its own rows merged in its
  frame and the images of its children's items under each of its placements,
  each image placed with that one placement and rounded at this level.
- **Contact.** Two items of a cell that share area, a stretch of boundary or a
  single point form one group; contact is decided shape pair by shape pair on
  the raw rows, each placed from its own cell by the composed transform with
  one rounding. A group of one image passes it up unchanged; any other group
  is merged in the cell's frame, and the images in it are lifted out of their
  children.
- **Roots.** A merged group no parent lifts is emitted once, in the frame of
  its cell, and attributed to that cell, so a consumer places it like any
  stored row. A cluster that meets nothing in any placement stays in its own
  cell.

It declines -- and the route's other merge answers -- when a row is not held
in its cell's identity frame. Memory: the rows once more, each item's polygons
at its level (a passed item holds its placed image), and per member about 100
bytes a part and 48 bytes a raw shape for the contact test. Tested by
``testing/unit/test_wave_c_bent_merge.py`` and
``testing/unit/test_bent_merge_contact.py``; the hierarchy corpus
(``testing/hiercorpus/``, whose ``magnified``, ``oblique`` and ``angles``
families place copies so, and whose default selection runs ``merged`` on every
family) compares the answer with the flattened copy and with KLayout 0.30.9's
deep merge, with known differences listed as strict expected failures.

The C++ route: a read merge per cell (switched off)
---------------------------------------------------

The route's read merge projects every stored ring flat and unions all of it:
on a 6 x 5 mm digital chip's Metal1, 53,513 stored polygons become 13.56
million flat rings before the union. ``davinci._cpphmerge``
(``src/kernel/hier/hier_merge.hpp``) merges per cell instead. It is behind a
switch (``set_enabled``, off by default); switched on, the route's read
(``_cppcmds._bridged_region``) takes it for a deep read.

**Per cell.** Every cell's own rows are merged in the cell's frame through the
same span merge the route uses, one cell per thread, the biggest first. A
cell's merged polygons are disjoint, so nothing of one instance is merged
again.

**What touches across instances.** Two merged polygons of different instances
that touch or overlap part their placement paths in exactly one cell, where
they belong to different items: an own polygon, or a member of a placement.
So every reached cell is searched once, in its own frame -- own polygons
against the members they touch, placements against placements, an array
against itself by member offset -- on the hierarchy index of the merge audit.
A box hit is refined inside the common box: the polygons of both subtrees
that reach it, each pair tested exactly (an edge pair meeting, or one polygon
holding a vertex of the other). Both polygons of a touching pair are marked,
and a mark belongs to the cell's polygon, not to a path: a polygon that touches
in one placement leaves its cell in every placement. Two members whose
children and relative transform repeat therefore mark the same polygons, and
such a constellation is refined once; a descent into a child under a window is
cached too. Two large subtrees meeting are refined by splitting the larger
where it reaches the other, never by listing a side; a subtree lying wholly
inside a polygon is taken whole. The memos stop growing at a byte budget
(``_cppheld.HIER_MERGE_MEMO_BUDGET``).

**Clusters where the pieces meet.** Every touching pair is recorded with each
side's placement path from the cell where it was found -- a constellation's
pairs once, and every member pair that repeats it as a hit. A cell's items are
its merged polygons and the images of its children's items that leave them: a
pair found in cell P joins the two items of P that hold its sides, and every
item on a side's path below P leaves its cell. Children before parents, each
cell's joined items form its clusters; a cluster of one item is a reference,
a larger one is unioned once in the cell's frame and reused by every instance
of the cell. A cluster holding a leaving item leaves the cell in every
placement; the others are final there. So two rails abutting inside a row cell
are one polygon of the row, held once per row cell, not once per placement.

**The flat view.** Every cell occurrence places its final clusters and the
images of its children's leaving clusters that no touch reached, with nothing
merged in the view. Switched on, the route holds it as a merged region with no
union over it. It is the flat merge's answer polygon for polygon, with one
exception:

- **A crossing of sloped edges between grid points.** Where sloped edges of
  two placements cross off the grid, the cluster's union rounds the crossing
  in the frame of the cell where the two meet, and the cell's instances then
  place that union by their transforms; the flat merge rounds the same
  crossing once, in the top's frame. Under a mirror or a quarter turn the two
  roundings need not agree, so the answers can differ there by 1 dbu -- within
  a 1-dbu opening of their difference, never an area. KLayout 0.30.9's deep
  and flat merges differ in exactly this way. On a random hierarchy of boxes
  and right triangles placed in all eight orientations, a crossing the
  hierarchical merge places at (693, 110) the flat merge places at
  (692, 110); KLayout's deep merge answers (693, 110) and its flat merge
  (692, 110).

A point touch has one form in both, because the merge has one: material
touching at a point is joined into one polygon, and each empty region it
encloses is a hole of its own (an edge a vertex lies on is split there before
the boundary is walked, so the form does not depend on how the union drew the
touch). A diamond kissing a square hole at its four corners is one polygon
with four triangular holes, whether the frame and the diamond are rows of one
cell or of two instances.

That is how it is tested -- ``test_hier_merge_oracle.py`` compares the two as
multisets of canonical polygons (each a hull ring and the multiset of its hole
rings; a ring with collinear vertices dropped, one orientation, one start
vertex, so a hole filed under the wrong hull is a difference) on fixtures of
abutting arrays, turned and mirrored placements, a
piece that touches in one placement only, a cluster across three levels,
filled and untouched holes, covered pieces and covered subtrees, rows meeting
inside a cell and across cells, two large overlapping blocks, and checks that
the comparison fails when the search is skipped.

How it is tested
----------------

**A hierarchical answer is checked against the flat one.** They answer the same
question in two places, so the flat answer is the oracle:
``testing/unit/test_deep_*.py`` run both on a hierarchical fixture and its flattened copy
and compare exactly. Where the two legitimately differ -- a half-dbu tie that
rounds in the cell's frame rather than the top's -- KLayout is asked rather
than a side picked, and the answer is pinned. ``test_lazy_merge.py``,
``test_hier.py``, ``test_hier_merge.py``, ``test_merge_invariant.py`` and
``test_merge_route.py`` pin the walk, the merge and the router;
``test_flatness.py`` pins the ratio; the interaction walk is checked against
a flat expansion written in plain Python that shares nothing with it.

The C++ forms are pinned by ``test_cppresolve_halo.py`` (the halo map and
resolve), ``test_cpplift.py`` (the lift, and its slab sweep against the exact
boolean), ``test_cpproute_pair_polygons.py``, ``test_edge_extend.py``,
``test_edgefilter_host.py`` and
``test_texts_host.py`` (the host ports); ``test_cpphier*.py`` pin the audit,
the context pass, the partial booleans, the joins and the cover route;
``test_cpp_nets.py`` the flat extraction.

.. seealso::

   :doc:`../guide/checks`, :doc:`../guide/interaction_groups`, :doc:`../guide/hierarchical_merge`, :doc:`../guide/flattening`
      The same machinery from the user's side.
   :doc:`../commands/deep_and_flat`
      Which commands are deep today and which refuse.
   :doc:`cpp_route`
      The C++ route these deep forms belong to.
   :doc:`device_path`
      The device lane the deep context pass hands large problems to on a GPU
      run.
