.. _api-overview:

The public names
================

The tables below list the 74 names of ``davinci.__all__``, plus three
column-array classes reached as ``davinci.arrays.*``. Anything another
document mentions that is not on this page is either a method of one of these
classes or an implementation detail. The tables are grouped by family and
each entry links to its full description.

.. contents:: On this page
   :local:
   :depth: 1

Core objects
------------

The objects a deck holds: the opened design, its layers, the report, and the
process-wide settings.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - name
     - description
   * - :class:`davinci.Layout`
     - Opened layout wrapper: metadata, hierarchy, layer reads and netters.
   * - :class:`davinci.CoreLayout`
     - Compiled layout object wrapped by :class:`~davinci.Layout`.
   * - :class:`davinci.Layer`
     - Typed polygon, edge, edge-pair or label columns and their commands.
   * - :class:`davinci.Cells`
     - The opened design's cell table and per-cell counts.
   * - :class:`davinci.Report`
     - One KLayout-readable marker database built a layer at a time.
   * - ``from davinci.report import report``
     - Declare the current marker report. See :func:`davinci.report.report`.
   * - :class:`davinci.Settings`
     - Validated process-wide engine settings.
   * - :data:`davinci.settings`
     - The process-wide :class:`~davinci.Settings` instance.
   * - :func:`davinci.apply_settings`
     - Apply explicit spill-directory and finding-policy arguments to the compiled engine.
   * - :func:`davinci.run_setup`
     - The run-wide resource decision: device, thread pool, ceilings, cores.

Values a command returns
------------------------

What comes back when the answer is a number or a box rather than a layer.

.. autosummary::

   davinci.Box
   davinci.ScaledInteger

Column arrays
-------------

The typed column blocks behind a layer; see :doc:`../guide/column_blocks`.

.. autosummary::

   davinci.PolygonArray
   davinci.EdgeArray
   davinci.EdgePairArray
   davinci.TextArray
   davinci.arrays.BBoxArray
   davinci.arrays.InteractionArray
   davinci.arrays.LatticeInteractionArray

Corner modes of ``sized``
-------------------------

Passed as the mode argument of :meth:`davinci.Layer.sized`; the string
spellings work too. See :ref:`syntax-sized-corner-modes`.

.. autosummary::

   davinci.diamond_limit
   davinci.octagon_limit
   davinci.square_limit
   davinci.acute_limit
   davinci.no_limit

Angle families and connectives
------------------------------

Arguments of :meth:`davinci.Layer.with_angle` on an edge layer and of
:meth:`davinci.Layer.with_length` on an edge-pair layer.

.. autosummary::

   davinci.ortho
   davinci.diagonal
   davinci.diagonal_only
   davinci.absolute
   davinci.both

Check options
-------------

Every option of every distance check, in positional-marker form; each also
has a keyword spelling. See :ref:`syntax-the-options`.

.. autosummary::

   davinci.euclidian
   davinci.euclidean
   davinci.square
   davinci.projection
   davinci.angle_limit
   davinci.projection_limits
   davinci.projecting
   davinci.whole_edges
   davinci.shielded
   davinci.transparent
   davinci.without_touching_corners
   davinci.without_touching_edges
   davinci.negative
   davinci.foreign
   davinci.props_eq
   davinci.props_ne
   davinci.props_copy
   davinci.one_side_allowed
   davinci.two_sides_allowed
   davinci.two_connected_sides_allowed
   davinci.two_opposite_sides_allowed
   davinci.three_sides_allowed
   davinci.four_sides_allowed

Check expressions for ``drc``
-----------------------------

The operands of :meth:`davinci.Layer.drc`; see
:ref:`syntax-drc-the-expression-form-and-the-polarity-it-buys`.

.. autosummary::

   davinci.width
   davinci.space
   davinci.isolated
   davinci.separation
   davinci.sep
   davinci.overlap
   davinci.enclosing
   davinci.enclosed
   davinci.length

Labels
------

Matchers and output modes for :meth:`davinci.Layer.texts`; see
:doc:`../commands/labels`.

.. autosummary::

   davinci.text
   davinci.pattern
   davinci.as_boxes
   davinci.as_dots

Density
-------

The window options of :meth:`davinci.Layer.with_density`; see
:doc:`../commands/density`.

.. autosummary::

   davinci.tile_size
   davinci.tile_step
   davinci.tile_origin
   davinci.tile_count
   davinci.tile_boundary
   davinci.padding_zero
   davinci.padding_ignore

Connectivity and antenna
------------------------

The netter and the antenna operands; see :doc:`../commands/connectivity_antenna`.

.. autosummary::

   davinci.Connectivity
   davinci.area_only
   davinci.perimeter_only
   davinci.area_and_perimeter
   davinci.evaluate_nets
