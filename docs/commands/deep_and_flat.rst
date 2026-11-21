.. _syntax-deep-and-flat-where-a-command-runs:

Geometry placement
==================

A hierarchical design stores a cell's geometry once, however many times the
cell is placed. A command may answer on those stored rows or on the **flat
projection** -- what the design covers once the placements are applied.
The command spelling does not change. This page explains how the engine decides, per
layer, whether a command runs *deep* (on the stored rows, in the cells' own
frames) or *flat* (on a flattened copy), and what to do when a command
refuses a deep layer.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)

.. testcleanup:: *

   davinci.settings.flat_ratio_force_flattening = 0.9

The C++ route
-------------

The commands ``davinci.cpproute`` routes run in C++, in the geometry core of
the second extension ``davinci._kernel``. The list is
``davinci._cppops.ROUTED_COMMANDS``: 157 :class:`davinci.Layer` methods -- the
booleans and their operators, the builders, the row filters, the relational
selectors, the edge and edge-pair commands, the distance checks and
:meth:`~davinci.Layer.drc`, the measurements, density, fill and labels. The
public commands outside the routed list include :meth:`~davinci.Layer.output`
(the native report), :meth:`~davinci.Layer.evaluate` (the native property
program), the two interaction-map/group finding calls (compiled p5 kernels),
and the ``from_*`` constructors. The group merge is in the routed list.
On a GPU run the one-layer distance checks and large net extractions may use the C++ kernels'
OpenCL device lane (:doc:`../guide/hardware`).

A polygon read is answered in the cells, per stored row, only where hierarchy
can pay: the route admits a read with at least 250,000 placed rows and at
least three placed rows per stored row (the constants of
``davinci._cpphier_route``), keeps at stored size the rows it proves to be
whole merged polygons in every placement, and takes the rest flat. Any other
read is held by a C++ geometry handle built the first time a routed command
needs it -- the stored rows flattened and merged in C++ -- so the answer's
:attr:`~davinci.Layer.size` counts placed rows. Every layer of the small demo
fixture on these pages is answered that way. The markers written to a report
are the same either way, and :meth:`~davinci.Layer.count` is the placed count.

Instrumented region builds and cached host-view builds emit ``[FLAT]`` lines
on stderr naming the layer, command and reason, with size, time and memory;
``DAVINCI_FLAT_LOG=0`` silences them. Direct polygon ``flatten()`` calls and
property-row projections do not emit these events.
``davinci.cpproute.route_counts()`` says how many calls each routed command
answered, and a routed run prints that summary at exit.
:doc:`../internals/cpp_route` has the details.

The flatness ratio
------------------

A command body that decides deep or flat by itself reads one number it can
get without flattening anything: the layer's
:attr:`~davinci.Layer.flatness_ratio` -- the stored rows divided by the rows
the flat projection would hold. **You do not choose.** There is no deep
spelling of a command and no flat one.

.. list-table::
   :header-rows: 1

   * - ratio vs :attr:`~davinci.Settings.flat_ratio_force_flattening` (default ``0.9``)
     - form
   * - **above** the threshold
     - the layer is flattened and the flat form runs -- the flat form is then
       at most about ``1.11×`` the stored rows (``1 / 0.9``)
   * - **at or below** it
     - the **deep** form runs on the stored rows, in the cells' own frames

The fixture places one child cell six times, so its metal layer stores five
rows that project to ten, while its poly layer is drawn in the top cell only:

.. doctest::

   >>> metal1.flatness_ratio
   0.5
   >>> metal1.merge_route
   'deep'
   >>> poly.flatness_ratio
   1.0
   >>> poly.merge_route
   'flat'
   >>> davinci.settings.flat_ratio_force_flattening
   0.9

:data:`~davinci.negative` takes a polygon receiver only, whatever the ratio;
an edge receiver is a ``TypeError``.

.. _syntax-when-a-command-refuses:

When a command refuses
----------------------

The ratio query :meth:`~davinci.Layer.as_flat` refuses a deep receiver at or
below the threshold. Lowering the threshold can allow that query to
materialise its flat view; it does not add support to a native command
that refuses a receiver kind, argument or placement. Read the command's
exception for the unsupported form.

For a command that supports a flat receiver, **flatten the layer explicitly**:
:meth:`~davinci.Layer.flatten` hands you an owning flat copy, registered in
the layout at birth as every generated layer is, so it is a receiver like any
other and only that layer is flattened:

.. code-block:: python

   flat = metal1.flatten()      # the ten flat images, unmerged
   flat.hulls()                 # a flat layer has a flatness ratio of 1.0

Rotated, mirrored and magnified placements
------------------------------------------

The native merge supports bending placements. The interaction-map/group
calls support magnified and off-quarter-turn placements, and layouts
with several top cells (using the top chosen at open). A nonzero halo
across a magnified placement is still refused (:doc:`../changelog`).
The merge handles bending
placements (a rotation off the quarter turns, or a magnification) per cell in
C++, and applies a placement chain to each point with one rounding, as
KLayout does in deep mode. :meth:`~davinci.Layer.extents`,
:meth:`~davinci.Layer.extent_refs` and the box, square and rectilinear
predicates are measured in each cell's own frame on copies that lie apart
from one another. :meth:`~davinci.Layer.move` / :meth:`~davinci.Layer.moved`
take the requested layout-frame vector back into each copy's cell frame,
round it there and then place the moved shapes. Under bending placements
this can differ from moving the already placed copy by up to one dbu
(``python/davinci/_port_p1_cmds.py``, ``_deep_moved``).

.. seealso::

   KLayout's DRC has ``deep`` and ``flat`` as **modes the deck chooses** and
   runs every command in the chosen mode; this engine decides per layer: on
   the C++ route from the read's placed and stored row counts, in a body that
   reads it from the flatness ratio. It has no mode switch
   (:attr:`~davinci.Settings.mode` is the run's *semantics*, and ``"deep"`` is
   its only value).

   :doc:`../internals/cpp_route` for the C++ route;
   :ref:`usage-the-flatness-ratio-and-how-a-command-routes-on-it` for the
   reasoning behind the threshold; :doc:`../guide/flattening` for
   :meth:`~davinci.Layer.flatten` and counting without materialising;
   :doc:`not_implemented` for the gaps that are not about hierarchy.
