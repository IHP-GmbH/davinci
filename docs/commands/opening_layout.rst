.. _syntax-1-opening-a-layout:

Opening a layout
================

:class:`davinci.Layout` opens a GDSII or OASIS file, settles its top cell and
hands out layers. This page is the command table for the layout object: what
it answers about the design (the top cell, the database unit, the layers the
file holds, the extent) and the two reads a deck makes --
:meth:`~davinci.Layout.read_layer` for geometry and
:meth:`~davinci.Layout.read_labels` for text.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")

The layout object
-----------------

.. code-block:: python

   import davinci

   layout = davinci.Layout("design.gds")            # or .oas -- the magic decides
   layout = davinci.Layout("design.gds", "TOP")     # name the top cell

The format is settled by the file's **first bytes**, not its name, so a GDS
file named ``.oas`` is read as GDS (and the disagreement is logged). GDS
placements (SREF origins, AREF origins and steps) whose placed coordinates
leave the 32-bit range are read: the placement store widens to 64 bits only
when a placement needs it.

.. doctest::

   >>> layout = davinci.Layout("demo.gds")
   >>> layout
   <davinci.Layout 'demo.gds' top='TOP' cells=2 edges=1>
   >>> layout.top_cell, layout.cell_count
   ('TOP', 2)
   >>> layout.layers
   [(8, 0), (19, 0), (30, 0), (31, 0)]
   >>> layout.label_layers
   [(63, 0)]

.. list-table::
   :header-rows: 1

   * - command
     - answers
   * - :class:`Layout(path, top_cell=None) <davinci.Layout>`
     - Open a layout and settle its hierarchy.
   * - :meth:`.read_layer(layer, datatype) <davinci.Layout.read_layer>`
     - Read one layer -- scoped, and under any global transform.
   * - :meth:`.read_labels(layer, texttype) <davinci.Layout.read_labels>`
     - Read one label layer; refuses under a global transform.
   * - :meth:`.global_transform(rotation, magnification, mirror, dx, dy) <davinci.Layout.global_transform>`
     - Set -- or, called bare, reset -- a transform every subsequent read applies.
   * - :attr:`.layers <davinci._core.Layout.layers>` ·
       :attr:`.label_layers <davinci._core.Layout.label_layers>`
     - The ``(layer, datatype)`` pairs the file actually holds, and the label
       ones. Both are **attributes**, no parentheses.
   * - :attr:`.extent <davinci.Layout.extent>`
     - The reference's ``extent`` -- **a property**, returning a
       :class:`~davinci.Box`: the chosen top cell's box over every layer and
       text of the file, read or not, built by probing the boxes the open
       already holds; no layer is read and no read moves it.
       ``layout.extent.to_polygon_set()`` turns it into a layer -- the chip
       rectangle a density deck divides by.
   * - :meth:`.netter() <davinci.Layout.netter>` /
       :meth:`.connectivity() <davinci.Layout.connectivity>`
     - A fresh netter. Both names work; ``netter`` is the reference's.
   * - :attr:`.dbu <davinci._core.Layout.dbu>`
     - Database units per micron. An **integer** -- see the note below.
   * - :attr:`.top_cell <davinci._core.Layout.top_cell>` ·
       :attr:`.cell_count <davinci._core.Layout.cell_count>`
     - The top cell's name, and how many cells the layout holds.
   * - :attr:`.cells <davinci._core.Layout.cells>`
     - The cell table -- names, per-cell counts, which cells hold a layer
       (:class:`~davinci.Cells`).
   * - :attr:`.path <davinci._core.Layout.path>` ·
       :attr:`.coord_width <davinci._core.Layout.coord_width>` ·
       :attr:`.max_abs_coord <davinci._core.Layout.max_abs_coord>`
     - What was opened, the run's integer width (``"int32"`` or ``"int64"``),
       and the widest coordinate seen.
   * - :meth:`.totals() <davinci._core.Layout.totals>`
     - ``(polygons, edges)`` over every cell's local geometry.
   * - :meth:`.instance_columns() <davinci._core.Layout.instance_columns>` ·
       :meth:`.array_instance_columns() <davinci._core.Layout.array_instance_columns>` ·
       :meth:`.cell_trans_columns() <davinci._core.Layout.cell_trans_columns>` ·
       :meth:`.variant_edges() <davinci._core.Layout.variant_edges>`
     - The placement tables, as zero-copy columns; see
       :ref:`usage-the-placement-tables`.

.. doctest::

   >>> layout.dbu
   1000
   >>> layout.coord_width
   'int32'
   >>> type(layout.extent).__name__
   'Box'
   >>> layout.extent.empty                   # the top cell's box, nothing read
   False
   >>> layout.cells.names
   ['CHILD', 'TOP']

.. note::

   :attr:`~davinci._core.Layout.dbu` is an integer by design. A float ``dbu``
   would put a float upstream of every coordinate in the run; with an integer
   one the reader hands out integer coordinates. A rule value is converted
   with it once, exactly (:doc:`how_to_read`).

Multiple top cells are a hard stop
----------------------------------

The top decides every downstream answer, so a file with more than one
top-level cell is refused until you name one:

.. code-block:: python

   layout = davinci.Layout("design.gds", top_cell="TOP")

A file with a single top needs no argument; naming it anyway is harmless:

.. doctest::

   >>> davinci.Layout("demo.oas", top_cell="TOP").top_cell
   'TOP'

Reading a layer, once
---------------------

.. doctest::

   >>> metal1 = layout.read_layer(8, 0)
   >>> metal1.size, metal1.lay_type
   (5, 'polygon')
   >>> labels = layout.read_labels(63, 0)
   >>> labels.size, labels.lay_type
   (3, 'text')

A read holds the rows exactly as the file stores them; it is not merged.
A command still reads its receiver merged (:doc:`how_to_read`), and
:meth:`~davinci.Layer.merged` gives the merged layer itself.

.. warning::

   **A layer may be read only once per** :class:`~davinci.Layout`. A second
   ``read_layer`` of the same layer/datatype raises rather than handing out a
   second handle onto the same arrays -- forgetting through either would
   invalidate both. Keep the handle you have (a deck centralises its layer
   definitions for exactly this reason), or call :meth:`~davinci.Layer.forget`
   on a reference you no longer need.

   .. doctest::

      >>> layout.read_layer(8, 0)
      Traceback (most recent call last):
      RuntimeError: layer 8/0 has already been read (5 polygons). ...

   A different :class:`~davinci.Layout` object is a different registry: the
   same file opened twice can read the same layer twice.

.. seealso::

   KLayout's DRC opens a design with ``source`` / ``layout`` and reads a layer
   with ``input(layer, datatype)``, which returns a **merged** region;
   ``polygons`` gives its stored shapes. This engine's
   :meth:`~davinci.Layout.read_layer` holds the stored rows, and its top
   cell is chosen once at open rather than per ``input``. KLayout's ``dbu`` is
   a float in microns; here it is an integer count per micron.

   :doc:`../guide/opening_layout` for the cell table, the placement tables and
   the derived structures; :doc:`../guide/reading_layer` for what a read hands
   back; :doc:`../api/layout` for every attribute of the layout object.
