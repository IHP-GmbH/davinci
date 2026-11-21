.. _usage-11-flattening-when-you-actually-want-it:

Flattening, when you actually want it
=====================================

Flattening answers what the hierarchy covers in the top cell's frame, while
:meth:`~davinci.Layer.merged` answers what overlapping rows cover without
changing the original layer. This page separates those two operations,
explains the engine's merged semantics, and shows how the flatness ratio
routes a command without making the deck maintain two APIs.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   layer = layout.read_layer(8, 0)

.. doctest::

   >>> flat = layer.flatten()     # a Layer, in the top cell's frame, unmerged
   >>> flat.size, layer.size      # a new owner; the original stays stored
   (10, 5)

Same class a read returns — it differs in whose frame the coordinates are in, not in
how they are held. It registers at birth, so it can be selected from and turned into
edges. A hierarchical source is composed into new columns the answer **owns**, so it
outlives the layer it came from; a source whose rows are already flat is its own
projection, and the answer views the source's columns and is invalidated with it.
``flatten`` runs in C++.

Placements are composed first and geometry expanded once, so every flat vertex is
written exactly once instead of once per traversed level, and subtrees without this
layer's content are pruned from the composition entirely. A chain of placements
that rotates or magnifies is applied to each point with one rounding, as KLayout
does in deep mode, rather than rounding at every level.

Counting without materialising:

.. doctest::

   >>> layer.multiplicity.tolist()          # placements per cell (a NumPy array)
   [6, 1]
   >>> layer.multiplicity_totals()          # (flat rows, doubled area in dbu^2)
   (10, 58200000)

``multiplicity_totals()`` answers for **every** receiver kind. The second element is
the doubled area for a polygon layer and **``None``** for a kind that has none —
``None``, not ``0``, because zero is an area. An **edge-pair** receiver answers
``(count, None)`` too: a marker has no area.

.. _usage-merged-the-one-command-that-merges-and-the-caller-calls-it:

``merged`` — the explicit merge a check's caller supplies
---------------------------------------------------------

.. code-block:: python

   clean = layer.merged()      # the merged result: a registered polygon Layer

**A read is never merged, and merged semantics is on by default.** The rows a
read hands you are the file's; every command then reads its receiver
**merged**, as the reference does: the generating commands (a boolean,
sizing, extents, holes, corners), the row filters and relations, the edge
relations, ``to_edges`` and ``with_holes``. ``raw()`` switches merged
semantics off for a layer; ``join`` and ``in_`` / ``not_in`` read rows as
stored. Output merging depends on the generator: ``sized`` merges its
polygons, while ``extents`` and ``middle`` retain per-object output rows
without a union.

**A distance check reads its receiver merged.** A check always reads the
receiver's merged region; every deck rule also calls ``merged()`` first, which
changes nothing. A ``raw()`` receiver is refused: measuring each raw polygon
alone is a different answer, not the same one more slowly.

**Which commands merge their output is decided by what the command
does**, not by which one it is:

.. list-table::
   :header-rows: 1

   * - kind of command
     - what it does
     - merges its output?
   * - **generation**
     - computes coordinates the input did not have — ``extents``, ``holes``,
       ``sized``, ``corners``, ``extended``, ``extended_in``, the booleans
     - command-dependent; ``extents`` and ``middle`` do not union their output rows
   * - **selection**
     - names a subset of the receiver's rows — of its merged view, unless it is ``raw()`` — every ``with_*``, every relation, every row filter
     - **no**
   * - **derivation**
     - re-presents or concatenates rows — ``to_edges`` (the merged boundary), ``join`` (rows as stored)
     - **no**
   * - **any edge answer**
     - whatever the kind
     - **no**

A **selection produces no new geometry.** A filter or a relation reads its
receiver's merged view -- built once per layer and kept -- and answers a
reference naming rows of that view; under ``raw()`` it names the stored rows
instead. ``select(rows)`` names exactly the rows you give it. Either way the
answer copies no coordinate.

``join`` is the one that catches people out. It is **concatenation** —
merging its answer would make it ``or``. Where the C++ route answers two
reads in their cells (it does so only where a read's reuse is large enough to
pay for it; the small ``demo.gds`` is answered flat), their ``join`` stays
hierarchical too, so a boolean after it is answered in the cells.

**Merged polygon output is compressed.** A merge, a boolean or a sizing
removes collinear vertices from its result, including straight joints where
input edges met. This lets a box be recognised by ``rectangles``, ``corners``,
``edges`` and the checks. Per-object outputs such as ``extents`` and
``middle`` are not unioned merely because their commands generate geometry.
Two things are left exactly as they are: a **read** row (the reference keeps
a drawn collinear vertex too), and the two feet of a hole's
cut line, which a keyhole ring needs to be read back into its rings.

**An edge answer is not merged on the way out**: ``a.raw().to_edges()`` on a
layer of touching shapes returns more rows than the merged boundary has,
because the walls between them are still there. ``merged()`` on an edge
layer is how you collapse them, and it is a **winding** — two coincident
edges running opposite ways CANCEL, so what comes back is the boundary
of the merged region. The edge filters read their receiver merged too, so
the difference shows only once merged semantics is off:

.. code-block:: python

   e = a.raw().to_edges()      # the drawn edges in the flat projection, walls included
   b = e.merged()              # the boundary of the region, walls cancelled
   e.raw().with_length(5.0)    # two abutting 5um edges: selects BOTH
   b.with_length(5.0)          # they are one 10um edge here: selects NEITHER

``merged`` takes a polygon layer, a polygon reference or an edge layer and
returns a **registered** layer, so you can select from its answer. It is
idempotent: ``a.merged().merged()`` has the same rings as ``a.merged()``. Do not
assume it is an independent owning copy: on the C++ route it is a view of the
receiver's merged region, which the receiver keeps, and a layer that is already
merged may come back as itself.

**The two ends of the rule are not symmetric**, and that is the point:

.. list-table::
   :header-rows: 1

   * -
     - merged?
     - who decides
   * - ``read_layer`` / ``read_labels``
     - **no** — exactly as stored
     - you, by calling ``merged()``
   * - a **generating** command's output
     - command-dependent; ``extents`` and ``middle`` retain per-object rows
     - the command; call ``merged()`` when a union is needed
   * - a **selection**'s output
     - **no** — your rows, unchanged
     - you, upstream
   * - ``join``'s output
     - **no** — it is concatenation
     - —
   * - any **edge** output
     - **no**
     - you, by calling ``merged()``

.. _usage-the-flatness-ratio-and-how-a-command-routes-on-it:

The flatness ratio, and how a command routes on it
--------------------------------------------------

.. code-block:: python

   layer.flatness_ratio        # stored rows / the rows the flat projection would hold
   layer.as_flat()             # this layer as the rows a flat command runs on
   davinci.settings.flat_ratio_force_flattening = 0.9      # the default

The ratio is **how close the stored form already is to the flat one**, which is
exactly how expensive flattening it would be — and neither operand needs a flatten
to know. A design with no reuse stores what it draws, so its ratio is ``1.0``; a cell
of a thousand shapes placed a thousand times stores a thousand and projects a
million, so its ratio is ``0.001``.

**Where a command routes on it, the rule is one comparison** (what the C++
route answers without it is described after the table):

.. list-table::
   :header-rows: 1

   * - ratio
     - what happens
   * - **above** ``flat_ratio_force_flattening``
     - the layer is FLATTENED and the flat kernel runs on the flattened rows
   * - **at or below** it
     - the **deep** form runs on the stored rows, in the cells' own frames — nothing is materialised

The threshold is strict: at the default ``0.9``, a layer at exactly ``0.9`` goes deep.
It **picks the cheaper form and no longer grants permission** — above it the flat
projection is within about ``1.11x`` of the stored rows and the flat kernel is the
cheaper way to the same answer; below it that projection is exactly what the deep
route exists to avoid building.

**The C++ route does not route every command on the ratio.** It answers most
commands from the layer's merged region in the top cell's frame, built once
per layer from the flat projection and kept; a filter or relation on a deep
read therefore names rows of that flat view (on ``demo.gds`` metal1,
``with_area(1.0)`` names the six placed copies of the child square). It keeps an answer at stored size
where it can prove that is enough -- per-polygon questions on via and contact
layers whose every row is a whole merged polygon, booleans of abutting
standard-cell layers, a deep ``&`` / ``-`` of two layers the ratio sends
deep, which it lifts into the cells, and the shape generators it can show
commute with the placements (``moved`` and ``transformed`` by a shift,
``snapped``, ``hulls``, ``middle``, ``smoothed``, ``extent_refs``). A layout
with a bending placement (a rotation off the quarter turns, or a
magnification) is merged per cell (:doc:`hierarchical_merge`), and on such
copies lying apart from one another ``extents``, ``extent_refs``, the box, square and rectilinear
predicates, corners, rounded corners, area, perimeter and ``middle`` are
measured in each cell's own frame, as KLayout does in deep mode. A command it
does not answer through a supported native form is refused by its
interface. The ratio alone does not guarantee a supported form.
:doc:`../internals/cpp_route` is the page on the route.

Two receivers are deep at any ratio, because the flat route cannot serve them at
all: a **reference** (flattening renumbers the rows a reference names) and an
**edge owner whose rows sit in cell frames** (an edge stream has no flat
projection). ``layer.as_flat()`` is the flat route's own materialisation and refuses
on both. ``layer.flatten()`` projects polygon owners and polygon references,
including empty selections. A selected child-cell polygon row is expanded
through its own cell-transform variant once per placed copy, retaining its
properties; selecting again on a flattened complete owner is not required.

The transforms, ``hulls``, ``middle``, ``smoothed``, ``rounded_corners``,
``extent_refs``, ``intersections``, the polygon corner filter, and the
``props_copy`` option of a check answer a deep layer: the ones named in the
paragraph above keep it in its cells, and ``rotated``, ``scaled``,
``transformed`` with a rotation or magnification, ``rounded_corners``,
``intersections`` and the polygon corner filter answer on the flat
projection. (Checked on ``demo.gds`` metal1 with 1.3.1.) The full table is in
:ref:`SYNTAX.md <syntax-deep-and-flat-where-a-command-runs>`. A refusal on a
deep receiver names the layer, the ratio and the threshold, so it does not
leave you guessing which of the two it was.

A ratio of ``1.0`` does **not** by itself skip the flatten. The ratio counts ROWS; a
cell placed exactly once has a ratio of ``1.0`` while its rows still sit in the
child's frame. Only a flat layout, or rows a command generated, are returned
unchanged.

The flattened view is **cached on the layer** and registered, so a deck that runs
twenty commands over one near-flat layer flattens it once, and a select over it can
still build a reference.

.. seealso::

   KLayout DRC: ``Region#flatten`` materialises placements and
   ``Region#merged`` applies merged semantics; Davinci keeps those operations
   explicit and routes commands per layer. :doc:`hierarchical_merge` explains
   how a merge stays hierarchical, :doc:`../commands/deep_and_flat` gives the
   routing table, and :doc:`building_geometry` lists which builders merge
   their results.
