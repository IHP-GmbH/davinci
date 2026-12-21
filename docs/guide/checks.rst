.. _usage-8-the-interaction-map:

The interaction map
===================

The interaction map answers which stored polygons can meet anywhere in the
placed design without expanding that design first. The rest of this chapter
builds on that answer: distance checks, edge-pair accessors, pair filters,
self-touches across arrays, and electrical connectivity. Use it when you need
the mechanics behind :doc:`../commands/checks`, rather than only a signature.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   via = layout.read_layer(19, 0)
   poly = layout.read_layer(30, 0)
   touching = davinci.Layout("merge.gds").read_layer(8, 0)

**The central question**: which stored polygons touch or overlap somewhere in the
flat projection — in one cell, or across any number of levels — *without* flattening
and *without* computing a union.

.. doctest::

   >>> pairs = touching.find_polygon_interactions()
   >>> pairs.size
   3
   >>> pairs.pid_1.tolist(), pairs.pid_2.tolist()
   ([0, 0, 1], [1, 3, 3])

Every row has ``pid_1 < pid_2``, no row repeats, and no polygon pairs with itself.
The table is in **stored-index space**, so its size is the size of your design
rather than of its flat projection.

It is cached, and finding it is the expensive half of a merge — so it has a name and
is not hidden behind an attribute access. ``find_polygon_interactions(halo=d)``, with
``d`` in database units, answers the **halo map** instead: the stored pairs whose
boxes come within ``d`` somewhere in the flat projection, a superset cached at the
largest halo asked for. The map is built in C++ and its columns are NumPy
arrays (``pairs.pid_1.tolist()`` above).

.. _usage-the-distance-checks:

The distance checks
-------------------

.. code-block:: python

   import davinci
   from davinci import euclidian, square, projection, angle_limit, projection_limits
   from davinci import projecting, whole_edges, transparent, shielded
   from davinci import without_touching_corners, without_touching_edges
   from davinci import one_side_allowed, two_opposite_sides_allowed   # the rectangle error filter

   layout = davinci.Layout("demo.gds")
   m1 = layout.read_layer(8, 0).merged()          # merged, as the check reads it -- see below
   via = layout.read_layer(19, 0).merged()

   m1.width(0.5)                                  # one polygon's edges facing each other
   m1.space(0.5)                                  # outside sides facing, intra AND inter polygon
   m1.notch(0.5)                                  # the same within ONE polygon only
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

   from davinci import negative, foreign
   m1.space(0.5, negative)                        # the complement: where the rule holds
   m1.width(0.5, filtering_option="==")           # the expression form's comparison, by keyword
   m1.sep(foreign, 0.5)                           # every OTHER polygon of m1 -- separation / sep only

``zero_distance=`` names the zero-distance mode by keyword (``"touching"``, the
default, ``"always"``, ``"never"``, ``"overlapping"``, ``"collinear_touching"``);
``without_touching_corners`` is ``"overlapping"`` and ``without_touching_edges`` is
``"never"``. ``foreign`` is accepted
only as the other layer of ``separation`` / ``sep``; every other check refuses it
by name.

**What is merged.** On a CPU run and on a GPU run alike (see
:doc:`../internals/cpp_route`) the distance checks are answered in C++, the
metrics, projection windows, zero-distance modes, ``negative``, the rectangle
error filter, ``filtering_option``, ``foreign`` and the property constraints
included, and a check reads its operands **merged**, as the reference does. A
distance past ``2**30`` database units and a check on a ``raw()`` layer are
refused. On a run that may use the device (``device`` ``"auto"``, the default, or
``"gpu"``) a large one-layer check may be handed to the C++ kernels'
OpenCL device lane, at or above
:attr:`~davinci.Settings.gpu_distance_min_edges` edges and the lane's measured
crossover; see :doc:`hardware`.

**The rectangle error filter** — ``one_side_allowed``, ``two_sides_allowed``,
``two_connected_sides_allowed``, ``two_opposite_sides_allowed``,
``three_sides_allowed``, ``four_sides_allowed``, several at once — is how the
reference states IHP's endcap rules (``V4.c1``, ``M5.c1``: *at a metal corner at
least one side must be treated as an endcap*). A receiver polygon that is a
**box** has its markers waived when the sides they sit on form an allowed
configuration; a box under the endcap value on one side alone, or on two
opposite sides, is clean, and one under it on two ADJACENT sides is a corner
and reported. Measured against the reference, and matched: a marker counts
for a side only when its first edge **is** that whole side (a partial marker
counts for nothing and survives — give ``whole_edges`` so every marker counts),
a receiver that is not a box is never filtered, the waiver is per polygon, and
a ``negative`` answer is filtered like a positive one. It is available on the
polygon checks ``width``, ``space``, ``separation``, ``overlap``, ``enclosing``
and ``enclosed``. It is refused on ``isolated``, ``notch`` and edge receivers.

Every check answers an **edge-pair layer** — ``lay_type == "edge_pair"`` — one marker
per violation: the two facing edges, each clipped to the part inside the rule (the
near part), and a ``symmetric`` flag that is set for the single-layer checks, where
the two edges play the same role, and clear where the first edge is the receiver's.
The columns are ``layer.edge_pair_array``; :meth:`~davinci.Layer.output` (or
:meth:`davinci.Report.add_output`) writes the layer as
``edge-pair`` items the way the reference writes its own, ``(lesser)|(greater)`` for a
symmetric pair. Every one of these commands takes the SAME receiver on an edge
layer — ``m1.to_edges().merged().width(0.5)`` — except ``notch``, ``isolated`` and
``ongrid``, which the reference refuses there too; an edge receiver's pairs are never
symmetric and cannot be shielded.

The answers are KLayout's, measured: the distance is **rounded to a database unit**
before it is compared (two edges 499.6 units apart pass a 500-unit rule), a pair is
looked at only when the two edges' boxes are strictly closer than the rule, a
corner where two shapes kiss is two collinear pairs and not a point, and
**shielding hides a pair only when a foreign edge crosses both of its connecting
edges** — a shorter wire lying between two longer ones hides nothing. What the
engine does NOT do: the arithmetic is exact — no float decides a marker — so the
rule is refused past ``2**30`` database units. :data:`~davinci.negative` is
polygon-only -- an edge receiver refuses it, as the reference does -- and it
cannot be combined with a property constraint or with ``filtering_option``, which
decides the polarity itself. The property constraints — :data:`~davinci.props_eq`,
:data:`~davinci.props_ne`, :data:`~davinci.props_copy` — need a receiver that
carries nets; see
:ref:`Connectivity <usage-connectivity>` below.

.. _usage-from-pairs-to-polygons-and-edges:

From pairs to polygons and edges
--------------------------------

A check's answer is a layer of edge pairs, and three commands turn it back into
the two kinds the rest of the surface knows -- the reference's ``EdgePairs``
accessors, and the forms used throughout the IHP SG13G2 and GF180MCU decks:

.. code-block:: python

   enc = via.enclosed(m1, 0.01)              # an edge-pair layer

   enc.polygons()                            # each pair as the polygon between its edges
   enc.polygons(0.001)                       # ... enlarged by 0.001 um, so a zero-area pair survives
   enc.first_edges()                         # the first edge of every pair, as an edge layer
   enc.second_edges()                        # the second edge of every pair

   co6 = contact.enclosed(m1, 0.005).polygons(0.001)     # the commonest deck shape
   eol = (m1.width(0.341).first_edges() | m1.width(0.341).second_edges()).extents()

**``polygons(e)`` is the reference's shape, exactly.** The pair is normalised (the
two edges antiparallel, the loop clockwise), each non-degenerate edge is extended
by ``e`` at both ends and moved outwards by ``e``, and the four endpoints are a hull.
A hull the compression leaves with fewer than three vertices is **dropped**: at
``e = 0`` a coincident pair, a point pair (``ongrid``'s markers) and a pair sharing a
line produce nothing, which is why the decks write ``.polygons(0.001)`` at every
enclosure check. ``e`` is in microns and may be negative. The arithmetic is exact
-- the enlargement of a sloped edge is one integer rounding per coordinate, with
no float -- and the result matches the reference on the committed fixture of 1,034
hand-built pairs at six enlargements, start point and direction included
(``testing/unit/test_cmd_polygons.py``).

**The output is merged** for ``polygons(e)`` (two pairs at one corner overlap).
The reference's region holds one raw polygon per
pair under merged semantics, so anything asked of the layer later reads the same
covered area; only a raw row count would differ. Two merges over identical raw
rings can still differ where the union itself does: the intersection of two sloped
edges can round a unit apart. The recorded point-touch cases (two pieces touching
at a single vertex) now merge exactly as the reference does; the active entries in
``testing/unit/_flatdivergence.py`` list what still differs.

**Which edge is first** is the pair's own order, as the reference hands it out
(KLayout 0.30.9). A two-layer check puts the receiver's edge first on both engines
(``a.separation(b, d).first_edges()`` are ``a``'s). A one-layer check puts first the
edge the reference's box scanner reports first. For two edges of one polygon
(``width``, ``notch``, a ``space`` notch) that is the edge earlier in the polygon's
stored order -- the outer contour, then the holes by edge count and then by their
points, each contour from its lowest, then leftmost, vertex -- when the polygon
has at most 100 edges, and the scanner's sweep order above that; a hierarchical
run picks it in the frame the polygon is held in, as the reference's deep mode
does in the cell's frame. For two polygons (``space``, ``isolated``) the polygon met
first gives the first edge, a fixed pick the reference's own may differ from.
Either way each pair contributes exactly one edge to each, and the two together are
every edge of the pairs. An edge taken from a pair carries the **pair's row** as
its ``poly_id`` and the pair layer as its owner, and the report attributes it to
the top cell as it attributes the pair.

.. _usage-filtering-pairs-by-edge-length:

Filtering pairs by edge length
------------------------------

``with_length`` and ``without_length`` take an edge-pair layer as well as an edge
layer, and answer a **reference into it** -- the pairs whose edges pass, nothing
converted, nothing generated:

.. code-block:: python

   narrow = m1.width(0.341)                         # an edge-pair layer
   narrow.with_length(0.28, None)                   # pairs with AT LEAST ONE edge >= 0.28 um
   narrow.with_length(0.28, None, both=True)        # pairs whose edges are BOTH >= 0.28 um
   narrow.with_length(0.28, None, both)             # the reference's spelling: `from davinci import both`
   narrow.without_length(0.28, None)                # at least one edge SHORTER than 0.28 um
   narrow.without_length(0.28, None, both=True)     # both edges shorter

``both`` is a **connective, not a second window**: the same half-open test runs on
each edge of the pair and the pair is kept when either passes, or, with ``both``,
when both do. ``without_length`` inverts the test **per edge** before the two are
joined, so its ``both`` form is "both edges outside" and its default is "at least
one outside" -- which makes ``without_length(v, both=True)`` the complement of
``with_length(v)`` on pairs, not ``without_length(v)``. That is the reference's own
reading (its DRC guide says so under ``without_angle``, and its source joins the two
edge verdicts with ``||`` when one must match and ``&&`` when both must), measured on
0.30.9 across 1,857 hand-built edges and 1,034 pairs. An edge of a pair that is a
**point** -- a corner facing a corner -- is measured at length zero and takes part,
where the edge form drops a degenerate row; both measured. Each edge's length is
the reference's rounded integer here as in the edge form (above). The eleven GF180
end-of-line rules are the reason this exists: `metal.width(0.341).with_length(0.28,
None, both=True)` is a narrow line whose two facing edges are both long enough to be
a line rather than a stub, and converting to edges first would lose the pairing that
``both`` tests.

.. _usage-self-touches-and-arrays:

Self-touches and arrays
-----------------------

A ring can touch **its own image**, across an array's lattice or across two ordinary
placements of one cell. A table of two stored indices cannot state that — it would
be ``(p, p)`` — so it goes in a second table:

.. code-block:: python

   lat = layer.lattice_interactions_array
   lat.pid_1, lat.pid_2   # the two rings
   lat.aref               # which array record, where applicable
   lat.dcol, lat.drow     # the lattice offset at which they meet
   lat.cell               # the cell the two images share

.. _usage-connectivity:

Connectivity
------------

``connect``, ``nets``, ``antenna_check`` and the property constraints are one subsystem,
spelled the way the PDK decks spell it:

.. code-block:: python

   from davinci import props_eq, props_ne, props_copy, perimeter_only

   connectivity = layout.connectivity()          # a fresh netter -- the reference's `netter`
   connectivity.connect(poly, contact)           # shapes that touch or overlap are one net
   connectivity.connect(contact, metal1)         # connections accumulate; both operands are
   connectivity.connect(metal1, via1)            #   connected to themselves as well
   connectivity.connect(via1, metal2)

   nwell_nets = connectivity.nets(nwell)         # every row of nwell, carrying its net id
   nwell_nets = nwell.nets()                     # the reference's spelling: the newest netter
   nwell_nets.net_ids                            # int64 per row, one id space per extraction

   nw = nwell_nets.merged()                      # the caller merges; the ids survive it
   nw.space(0.62, props_eq)                      # only pairs of the SAME net are checked
   nw.space(1.4, prop_constraint=props_ne)       # only pairs of DIFFERENT nets
   nw.sep(nwell2.nets().merged(), 1.0, props_ne) # both receivers carry nets
   nw.space(0.62, props_copy)                    # unconstrained; markers carry the subject's net
   nw.space(0.62, props_eq + props_copy)         # both

   violations = connectivity.antenna_check(gate, metal1, 400)               # metal area / gate area > 400
   connectivity.antenna_check(gate, perimeter_only(metal1, 0.54), 400)      # metal area is P * 0.54
   connectivity.antenna_check(gate, metal1, 400, [diode, 800])              # + 800 per um^2 of diode
   connectivity.antenna_check(gate, metal1, 400, diode)                     # a bare diode skips the net

**What connects.** Every layer named in a ``connect`` is registered and connected to
itself; two shapes are one net when they share an edge, a corner or any area — the
``interacting`` relation, which is the reference's own clustering test. Nets are the
connected components of that relation across the whole stack, labelled
``0..N-1``, and the same id means the same net on every layer of one extraction. The
extraction runs on the first ``nets`` or ``antenna_check`` after a ``connect``; a later
``connect`` invalidates it and the next query extracts again; ``extract()`` runs it now, and ``cache_rule_pairs(...)`` is
accepted and ignored — neither exists in the reference, both are compatibility
spellings used by the PDK decks. ``clear_connections()`` forgets everything.
``layout.connectivity()`` is a new object each call and the newest is what a bare ``layer.nets()`` resolves, so a rule
module that makes its own and clears it does not wipe the entrypoint's.

**What carries the net.** ``nets(layer)`` is a reference over EVERY row of the layer
with a per-row ``net_ids`` column. The column follows every select (``with_area``,
``interacting``, ``select``, ...), survives ``merged()`` (each merged ring takes its
group's net), and is DROPPED by every builder — a boolean, ``sized``, ``extents``,
``join`` — exactly as the reference erases properties under its default
``IgnoreProperties``. A check with ``props_eq`` or ``props_ne`` on a layer that carries no
nets is **refused**: the reference would silently check everything (``props_eq``) or
nothing (``props_ne``) with every shape at property 0, measured. ``width`` refuses the
two constraints and takes ``props_copy``, as the reference does.

**Where the net test lives.** Inside the kernel's scope, not on the answer: a pair
of edges — a same-polygon pair included, so a notch is reported under ``props_eq``
and not under ``props_ne`` — is checked only if its two nets satisfy the constraint,
and a polygon shields a pair only if it is in the subject's scanner, which under a
constraint only matching nets are. So a different-net wire lying between two
same-net wires does not hide their ``props_eq`` pair. ``props_copy`` stamps every marker
with its subject polygon's net and, as the reference's result set does, emits a
symmetric pair between two nets once per net. These cases are measured against
KLayout 0.30.9.

**The antenna rule** is the reference's, per net: the effective area of the gate
shapes on the net against the effective area of the metal shapes, where the
effective area of a layer is ``A * area_factor + P * perimeter_factor`` in square
microns — ``perimeter_only(L, t)`` is ``(0, t)``, ``area_and_perimeter(L, t)`` is ``(1, t)``,
a bare layer or ``area_only(L)`` is ``(1, 0)``. Areas and perimeters are of the net's
shapes MERGED, so overlapping raw shapes count once. A ``[diode, f]`` raises the
allowed ratio by ``f`` per square micron of diode on the net; a bare diode layer
skips any net it touches. A net whose gate area does not exceed one dbu² is skipped.
The answer is the merged metal of every violating net, a polygon layer carrying its
net ids — empty when nothing violates. Every quantity is an integer sum and the
verdict one exact comparison of wide integers; the factors are the exact rationals
the deck wrote (``0.54`` is ``27/50``), measured against KLayout 0.30.9.

The net partition, the property constraints,
:meth:`~davinci.Connectivity.antenna_check` and
:func:`davinci.evaluate_nets` all have flat and deep forms. On CPU and GPU runs alike the
nets are extracted in C++, and the net-aware
checks under ``props_eq`` / ``props_ne`` / ``props_copy`` are answered there too. The netter has more spellings
than this section uses -- ``connect_global``, ``soft_connect``,
``soft_connect_global``, ``connect_implicit``, ``connect_explicit``, ``top_level``,
``name_prefix`` and :meth:`~davinci.Connectivity.evaluate_nets`; see
:doc:`connectivity_and_antenna`.

.. seealso::

   KLayout DRC: ``Region#width``, ``Region#space``, ``Region#separation``,
   ``Region#enclosing``, ``EdgePairs#polygons`` and ``DRC#connect`` are the
   counterparts of the families explained here. :doc:`../commands/checks`
   gives the compact check table; :doc:`../commands/edge_pairs` covers the
   returned pairs; :doc:`connectivity_and_antenna` is the shorter netter
   tutorial.
