.. _syntax-command-reference:

Command reference
=================

The commands the engine exposes, what each answers, and the options it takes
-- one entry per command, grouped by what the command does. This is the page to
open when you know roughly what you want (a spacing check, the shapes touching
another layer, the corners sharper than an angle) and need the exact spelling,
the arguments and the rule the answer follows. The :doc:`../guide/index`
explains the model behind these entries -- the column blocks, merged
semantics, the memory lifecycle -- and the :doc:`../api/index` holds the
engine's own docstring for every method named here. Read the guide first if
you are new; come back here to look something up.

Every entry names the method of :class:`davinci.Layer` (or of
:class:`davinci.Layout`, :class:`davinci.Connectivity`) it describes, so one
click reaches the exact signature. Every rule value on these pages is in
microns; the engine converts once, exactly, using the layout's own database
unit.

The families
------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - page
     - what it holds
   * - :doc:`how_to_read`
     - The reading rules every entry assumes: everything is a layer, four
       layer kinds, microns, half-open windows, merged semantics.
   * - :doc:`deep_and_flat`
     - How the engine decides between a layer's stored rows and a flattened
       copy, and what to do when a command refuses a deep layer.
   * - :doc:`opening_layout`
     - :class:`davinci.Layout`: opening a file, the top cell, reading layers
       and labels, the placement tables.
   * - :doc:`combining_layers`
     - The booleans, ``join``, ``merged`` and ``raw``.
   * - :doc:`sizing_transforms`
     - ``sized`` and its corner modes, the transforms, hulls, holes, extents.
   * - :doc:`row_filters`
     - Selecting rows by their own measurements: area, perimeter, bbox,
       ratios, shape class.
   * - :doc:`relational_selectors`
     - Selecting rows by their relation to another layer: interacting, inside,
       covering, the count windows, ``pull_*``, ``if_*``.
   * - :doc:`edges`
     - The edge commands: clipping, segments, extension, length and angle.
   * - :doc:`edge_pairs`
     - Reading what a check returns: polygons, first and second edges,
       distance and length windows.
   * - :doc:`corners_angles`
     - ``with_angle`` on edges and on polygons, and the ``corners`` markers.
   * - :doc:`checks`
     - The eight distance checks, ``ongrid``, every option, ``drc`` and the
       rectangle error filter.
   * - :doc:`labels`
     - Reading and matching text labels.
   * - :doc:`connectivity_antenna`
     - The netter: connections, nets, the antenna rule.
   * - :doc:`properties`
     - Computed row properties and the expression commands.
   * - :doc:`density`
     - The tiled density scan and what a density marker carries.
   * - :doc:`measurements`
     - The commands that return a number rather than a layer.
   * - :doc:`fill`
     - Placing a fill footprint on a lattice.
   * - :doc:`output`
     - Declaring the report and writing layers into it.
   * - :doc:`settings`
     - The process-wide settings a deck may set.
   * - :doc:`not_implemented`
     - The named gaps, and what is out of scope on purpose.
   * - :doc:`see_also`
     - Where the rest of the site continues.

.. toctree::
   :maxdepth: 1

   how_to_read
   deep_and_flat
   opening_layout
   combining_layers
   sizing_transforms
   row_filters
   relational_selectors
   edges
   edge_pairs
   corners_angles
   checks
   labels
   connectivity_antenna
   properties
   density
   measurements
   fill
   output
   settings
   not_implemented
   see_also

.. seealso::

   The command names follow KLayout's DRC language (its ``Region``, ``Edges``,
   ``EdgePairs`` and ``Texts`` classes), so a rule ported from a KLayout deck
   keeps its spelling. Where an entry differs from KLayout -- a read that is
   not merged, an integer database unit, a refused option -- the entry says so.
   :doc:`../api/overview` lists every name ``import davinci`` provides.
