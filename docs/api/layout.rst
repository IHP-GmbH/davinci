.. _api-layout:

Layout and cells
================

:class:`davinci.Layout` opens a GDSII or OASIS file, settles its top cell and
hands out layers. It is a thin Python wrapper around the compiled reader,
:class:`davinci.CoreLayout`. The wrapper's ``layout.top_cell`` reflects the
top selected at open. ``layout.core.top_cell`` names the first top in the
file. The wrapper forwards other reader properties such as ``dbu``. See
:doc:`../guide/opening_layout` for the model and
:doc:`../commands/opening_layout` for the command table.

.. contents:: On this page
   :local:
   :depth: 1

Layout
------

:meth:`davinci.Layout.placed_points` gives an exact placed probe-point total
without reading or flattening shape geometry.

.. autoclass:: davinci.Layout
   :members:

CoreLayout
----------

The compiled reader. ``davinci.CoreLayout`` is the package-level name of the
extension class ``davinci._core.Layout``; everything below is reachable
through :class:`davinci.Layout`, which forwards the names it does not define
itself -- ``layout.dbu`` on a wrapper is this class's ``dbu``.

.. autoclass:: davinci.CoreLayout

.. autoclass:: davinci._core.Layout
   :members:
   :undoc-members:

Cells
-----

.. autoclass:: davinci.Cells
   :members:

Writing a layout
----------------

The OASIS writer, for handing polygon layers to another tool; see
:doc:`../guide/writing_layout`. It is imported from its own package --
``from davinci.writer import write_oasis`` -- and is not one of the names
``davinci`` exports.

.. autofunction:: davinci.writer.write_oasis
