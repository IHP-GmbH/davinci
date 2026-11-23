.. _api-arrays:

Column arrays
=============

A layer is its arrays, and these classes are how they are handed out: one
typed block per layer kind, columns sharing a row index, views straight onto
the engine's buffers. See :doc:`../guide/column_blocks` for what each column
means and :doc:`../guide/reading_layer` for the ragged vertex stream.

Typed blocks such as :class:`~davinci.arrays.BBoxArray` and
:class:`~davinci.arrays.InteractionArray` expose individual NumPy columns. A column
can share a read buffer or a generated native result. Check the accessor
before relying on a copy. :attr:`davinci.PolygonArray.ortho` and
:attr:`davinci.PolygonArray.ring` are derived on first access.

.. contents:: On this page
   :local:
   :depth: 1

Polygons
--------

.. autoclass:: davinci.PolygonArray
   :members:
   :undoc-members:

Edges
-----

.. autoclass:: davinci.EdgeArray
   :members:
   :undoc-members:

Edge pairs
----------

.. autoclass:: davinci.EdgePairArray
   :members:
   :undoc-members:

Labels
------

.. autoclass:: davinci.TextArray
   :members:
   :undoc-members:

Bounding boxes
--------------

One row per cell-transform variant; see :doc:`../guide/whole_layer_answers`.

.. autoclass:: davinci.arrays.BBoxArray
   :members:
   :undoc-members:

Interactions
------------

The interaction map and its lattice twin; see :doc:`../guide/checks`.

.. autoclass:: davinci.arrays.InteractionArray
   :members:
   :undoc-members:

.. autoclass:: davinci.arrays.LatticeInteractionArray
   :members:
   :undoc-members:
