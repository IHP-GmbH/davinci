.. _usage-2-opening-a-layout:

Opening a layout
================

:class:`davinci.Layout` opens a GDSII or OASIS file, settles the top cell and
retains hierarchy edges and computes hierarchy depth. The native CSR
``cell_graph`` is built on first access. The open does not materialize layer
geometry, although the GDS probe inspects coordinates for statistics. This
page covers what the open decides, what it refuses, the cell table, and the
placement tables that come with it as zero-copy columns.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")

The open
--------

.. doctest::

   >>> import davinci
   >>> layout = davinci.Layout("demo.gds")       # GDSII or OASIS
   >>> layout
   <davinci.Layout 'demo.gds' top='TOP' cells=2 edges=1>

The format is settled by the **first bytes**, not the file name. A corpus
really does contain GDS files named ``.oas``; both are read, and the
disagreement is logged. The same design as OASIS opens to the same answers:

.. doctest::

   >>> davinci.Layout("demo.oas").top_cell, davinci.Layout("demo.oas").cell_count
   ('TOP', 2)

What the open knows
^^^^^^^^^^^^^^^^^^^

.. doctest::

   >>> layout.top_cell        # the settled top, as a name
   'TOP'
   >>> layout.cell_count      # cells in the file
   2
   >>> layout.dbu             # database units per micron
   1000
   >>> layout.path
   'demo.gds'
   >>> layout.coord_width     # the run's integer width, "int32" or "int64"
   'int32'
   >>> layout.max_abs_coord   # the widest coordinate seen, in dbu
   23000
   >>> layout.totals()        # (polygons, edges) over every cell's LOCAL geometry
   (11, 68)
   >>> layout.layers          # the (layer, datatype) pairs the file holds
   [(8, 0), (19, 0), (30, 0), (31, 0)]
   >>> layout.label_layers    # and the text layers
   [(63, 0)]

.. note::

   ``dbu`` is an **integer** by design -- database units per micron, ``1000``
   for a 1 nm grid. A float dbu would put a float upstream of every coordinate
   in the run. Coordinates are integers in database units, and a rule value
   in microns is converted to them once, from its printed digits.

The coordinate width is one decision for the whole run: ``int32`` when every
coordinate fits, ``int64`` otherwise, and every layer's :attr:`~davinci.Layer.coord_dtype`
is that one width.

Multiple tops are a hard stop
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The top decides every downstream answer -- which placements exist, what
``count()`` means, where a marker is written -- so the engine refuses to pick
one for you. A file with several top cells raises until you name one:

.. code-block:: python

   layout = davinci.Layout("design.gds", top_cell="TOP")

The name must be a cell of the file:

.. doctest::

   >>> davinci.Layout("demo.gds", top_cell="NOPE")
   Traceback (most recent call last):
   ValueError: demo.gds: top_cell 'NOPE' is not a cell of this layout

.. _usage-the-placed-extent:

The extent
^^^^^^^^^^

:attr:`~davinci.Layout.extent` is the reference's ``extent``, as a
:class:`~davinci.Box`: the chosen top cell's box over every layer and text of
the file -- read or not, texts as their points, children through their
placements. It is taken by probing the boxes the open already holds, so asking
reads nothing and no read moves it. A density deck turns it into a one-row
layer to measure against:

.. doctest::

   >>> chip_layout = davinci.Layout("demo.gds")
   >>> str(chip_layout.extent)                     # nothing read: the top cell's box
   '(-1,-4;23,6)'
   >>> for lay, dt in chip_layout.layers:
   ...     _ = chip_layout.read_layer(lay, dt)
   >>> str(chip_layout.extent)                     # the reads do not move it
   '(-1,-4;23,6)'
   >>> chip = chip_layout.extent.to_polygon_set()
   >>> chip.size, str(chip.bbox)
   (1, '(-1,-4;23,6)')

The box is built the reference's way: a path is bounded by its outline with
square ends (round ones too), a placement off the quarter turn or magnified
carries each layer's box by its four rounded corners, and an array adds its
extreme sites -- so it is the same box the reference's ``extent`` gives.

Hierarchy depth is computed at open; the native CSR cell graph is built
when first accessed. It is held in C++ with NumPy accessors, rather than a
Python sparse matrix:

.. doctest::

   >>> layout.hier_depth                # depth per cell, from the chosen top
   array([1, 0], dtype=uint8)
   >>> layout.cell_graph.toarray()      # native CSR: rows = referenced cell, cols = parent
   array([[0, 1],
          [0, 0]], dtype=int64)

and ``layout.variant_matrix`` holds the exact transform of every
cell-transform variant.

.. _usage-cells:

Cells
-----

:attr:`~davinci._core.Layout.cells` is the cell table, a :class:`davinci.Cells`,
in cell-id order:

.. doctest::

   >>> layout.cells.size
   2
   >>> layout.cells.names
   ['CHILD', 'TOP']
   >>> layout.cells.name(1)
   'TOP'
   >>> layout.cells.local_polygons          # each cell's OWN polygon count
   array([3, 8], dtype=uint64)
   >>> layout.cells.local_vertices
   array([15, 53], dtype=uint64)

:meth:`~davinci.Cells.with_geometry` and :meth:`~davinci.Cells.with_labels`
count the cells that hold rows of a layer -- and they report what the engine
currently **holds**, not what the file contains, so they track reads:

.. doctest::

   >>> layout.cells.with_geometry(8, 0)     # nothing decoded yet
   0
   >>> metal1 = layout.read_layer(8, 0)
   >>> layout.cells.with_geometry(8, 0)     # both cells hold metal1 rows now
   2

.. _usage-the-placement-tables:

The placement tables
--------------------

Emitted at open, as zero-copy columns, exactly as the file states them. One
row per ``SREF``:

.. doctest::

   >>> inst = layout.instance_columns()
   >>> sorted(inst)
   ['instance_id', 'parent_cell_trans_id', 'ref_cell_trans_id', 'x', 'y']
   >>> inst["x"], inst["y"]
   (array([   0, 5000], dtype=int32), array([0, 0], dtype=int32))

One row per ``AREF``, with the lattice kept **symbolic**:

.. doctest::

   >>> aref = layout.array_instance_columns()
   >>> aref["columns"], aref["rows"]
   (array([2], dtype=uint32), array([2], dtype=uint32))
   >>> aref["col_step_x"], aref["row_step_y"]
   (array([2000], dtype=int32), array([2000], dtype=int32))

**An array reference is never expanded** into one row per element. A 200 x
200 array is one row carrying its lattice, and the geometry questions --
bounding boxes, interactions across the lattice, counts -- are answered by
arithmetic on that lattice instead. The demonstration layout's 2 x 2 array is
one row here and four placements everywhere it counts:

.. doctest::

   >>> metal1.multiplicity              # CHILD: 2 single placements + 4 in the array
   array([6, 1], dtype=int64)

The remaining two tables are the uniquified ``(cell, transform)`` variants
and the deduplicated parent-to-child edges between them:

.. doctest::

   >>> layout.cell_trans_columns()["cell"]
   array([1, 0], dtype=uint32)
   >>> layout.variant_edges()
   {'parent_cell_trans_id': array([0], dtype=uint32), 'ref_cell_trans_id': array([1], dtype=uint32)}

A **variant** is a cell together with one transform it is placed under
(rotation, mirror, magnification); the per-variant arrays of
:doc:`whole_layer_answers` are indexed by these ids.

.. seealso::

   :doc:`../commands/opening_layout` -- the command table, including
   :meth:`~davinci.Layout.global_transform` and the netter factories.
   :doc:`/api/layout` -- every attribute of the layout and the cell table.
   KLayout's ``source`` / ``layout`` / ``input(l, d)`` open a layout and hand
   out regions with merged semantics; here the open settles the hierarchy and
   :meth:`~davinci.Layout.read_layer` returns the stored rows
   (:doc:`reading_layer`). A file with several top cells is opened here only
   with ``top_cell`` named, as KLayout's ``source(path, cell)`` names it.
