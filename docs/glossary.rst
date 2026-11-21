Glossary
========

.. glossary::
   :sorted:

   cut line
      How a polygon with a hole is stored: one closed outline that runs from
      the outer boundary in to the hole and back along the same two points,
      so the loop visits one vertex twice. Neither GDSII nor OASIS has a hole
      record; the repeated vertex is the only marker, and
      :attr:`davinci.PolygonArray.ring` reports it.

   raw layer
      A layer whose rows are read **individually** by every later command --
      each row alone in ``inside``, each counted, each sized on its own --
      the result of :meth:`davinci.Layer.raw`. The opposite of a clean layer
      under :term:`merged semantics`. A distance check on a raw layer is
      refused.

   generating command
      A command that computes coordinates its input did not have --
      ``sized``, ``extents``, ``holes``, ``corners``, ``extended``, the
      booleans, the merge. Output merging depends on the command:
      ``sized`` merges its polygons, while ``extents`` and ``middle`` retain
      per-object output rows without a union. See :doc:`guide/flattening`
      and :doc:`guide/hierarchical_merge`.

   selection
      A command that names a subset of the rows it was given and computes
      nothing -- every ``with_*`` filter, every relational selector, every
      row filter. Its answer is a :term:`reference layer` and it merges
      nothing.

   derivation
      A command that re-presents the receiver's own coordinates in another
      form or concatenates rows without merging -- ``to_edges``, ``join``.

   route
      Which implementation answers a command on a hierarchical layer: the
      **deep** form on the stored rows in their cells' frames, or the
      **flat** form on the flattened rows. Chosen per layer from the
      :term:`flatness ratio` against
      :attr:`davinci.Settings.flat_ratio_force_flattening`; a command with
      no deep form refuses by name. See :doc:`commands/deep_and_flat`.

   C++ route
      The engine's C++ implementation of the commands: they are answered by
      the :term:`geometry core`. See :doc:`internals/cpp_route`. Its answers
      are flat, in the top cell, except
      where a deep form keeps rows stored (the :term:`merge audit`, the
      :term:`cover route`, the :term:`lift`, the merge under a
      :term:`bending placement`, and the per-row commands that answer in
      each cell's frame, such as ``hulls``, ``smoothed`` and ``middle``).

   bending placement
      A placement rotated off the quarter turns or magnified. The C++ route
      merges a deep layer under one per cell, level by level
      (:doc:`internals/hierarchy`).

   geometry core
      ``davinci._kernel``, the engine's second compiled extension, built
      from the ``src/kernel/`` tree: booleans (Clipper2), sizing, selectors,
      edges, distance checks, nets and the C++ forms of the deep core.
      The first, ``davinci._core``, reads, holds the hierarchy and writes.

   merge audit
      The C++ route's proof, without flattening, that every stored row of a
      cut layer is in every placement one whole merged polygon; the rows it
      proves stay at stored size, the rest go to the :term:`flat part`. See
      :doc:`internals/hierarchy`.

   cover route
      The C++ route's booleans of an abutting deep layer at stored size: a
      row whose images all lie on one side of the other operand answers as
      stored, a cut shared by every image is taken in the cell, and only the
      rest is projected into the :term:`flat part`.

   flat part
      The rows of a hierarchical view on the C++ route that could not stay
      at stored size, projected to the top cell and merged; the view answers
      on its stored rows and its flat part side by side.

   halo map
      The pairs of stored rows whose images come within a distance of each
      other somewhere in the flat projection, found cell by cell without
      flattening, with the sibling-placement pairs in a lattice table. A
      resolve groups on it before a check, as the merge groups on the
      :term:`interaction map`.

   lift
      The deep ``&`` / ``-``: each subject row answered in its own cell's
      frame against its own subtree, and only the pieces an intruder from
      outside that subtree can reach copied up into the parent, once per
      placement. On the C++ route it runs in C++ first.

   cell-transform variant
      One distinct (cell, transform) combination in the design, the unit
      the engine keeps per-variant tables for -- bounding boxes, merged
      rings. A cell placed twice with the same orientation is one variant;
      rotated and unrotated placements are two.

   interaction group
      A connected component of the :term:`interaction map`: the set of
      stored polygons that would merge into one polygon somewhere in the
      flat projection. Every polygon is in exactly one group.

   netter
      KLayout's name for the connectivity object, :class:`davinci.Connectivity`:
      it takes ``connect`` declarations, extracts nets and answers
      :meth:`~davinci.Connectivity.nets` and
      :meth:`~davinci.Connectivity.antenna_check`.

   net
      A connected component of touching shapes across the layers a netter
      connects, numbered ``0..N-1`` per extraction. The same number means the
      same net on every layer of one extraction.

   property
      A computed per-row annotation -- a number or a string under a name --
      written by ``evaluate`` or ``evaluate_nets``, or a net id carried by a
      ``nets`` layer. Not a GDSII property record.

   marker
      One violation as the report holds it: an edge pair, a polygon or an
      edge, attributed to a cell, optionally with text values beside it.
      What :meth:`davinci.Layer.output` writes.

   declared report
      The :class:`davinci.Report` a run writes into: ``report`` imported with
      ``from davinci.report import report`` declares it against a layout,
      and every later ``output()`` goes to
      the report declared last. Declaring it is a statement, not an argument.

   window
      One rectangle of a density scan, measured for the ratio of material
      inside it to its own area; the windows that fall inside or outside the
      requested band are the answer of ``with_density`` /
      ``without_density``.

   array
      A NumPy array holding one column of a layer: one value per row, or one
      per vertex for the ragged coordinate stream. A read layer's columns and
      the C++ route's answers are NumPy arrays.

   array-like
      Anything NumPy turns into an array: a list of integers, a NumPy array.
      Row selections accept it.

   sequence
      An ordered Python collection such as a list or tuple.

   callable
      A Python function or any object that can be called.

   array reference
      A repeated cell placement represented by a lattice origin, row and
      column steps, and counts. Davinci does not expand it merely to answer a
      hierarchical query.

   column block
      A typed, column-oriented view such as :class:`davinci.PolygonArray` or
      :class:`davinci.EdgePairArray`. Columns share a row index.

   database unit
   DBU
      The integer grid unit stored by the layout. User-facing rule values
      are expressed in microns and converted once at the command boundary.

   deep
      Execution over geometry in its stored cells, with placement context
      carried through the operation instead of materializing every image.

   edge pair
      Two directed edge segments returned as one row by a distance or
      enclosure check. Edge-pair layers are reportable marker geometry.

   flat
      Geometry expressed in the top cell's coordinate frame after every
      placement has been applied.

   flatness ratio
      Stored row count divided by flat-projection count. The router uses it,
      together with command support, to choose an available execution route.

   interaction map
      The pairs of stored polygons that touch or overlap somewhere in the
      flat projection, including interactions created by hierarchy.

   layer
      A typed geometry collection. A layer may own columns or be a reference
      selecting rows from another layer.

   marker database
      A ``.lyrdb`` file containing named rule categories and their geometry,
      readable by KLayout.

   merged semantics
      The interpretation in which touching or overlapping polygons behave as
      their geometric union. On by default: a command reads a polygon
      receiver through its merged polygons; :meth:`davinci.Layer.raw`
      switches it off for one layer (a :term:`raw layer`). ``join`` and
      ``in_`` / ``not_in`` read rows as stored.

   owner
      A layer that stores geometry columns. Reference layers select owner
      rows without copying the underlying geometry.

   reference layer
      A layer containing row positions into an owner. Selecting a selection
      is collapsed so the reference stays one hop from its owner.

   row
      One polygon, edge, edge pair, or label across all columns of a typed
      layer.

   top cell
      The root cell selected for a layout run. A layout with multiple roots
      requires the caller to name one.
