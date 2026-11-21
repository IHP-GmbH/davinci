.. _api-arrays:

Column arrays
=============

A layer is its arrays, and these classes are how they are handed out: one
typed block per layer kind, columns sharing a row index, views straight onto
the engine's buffers. See :doc:`../guide/column_blocks` for what each column
means and :doc:`../guide/reading_layer` for the ragged vertex stream.

On a CPU run the columns are NumPy arrays -- views of the read for a read
layer, arrays of their own for an answer. :attr:`davinci.PolygonArray.ortho`
and :attr:`davinci.PolygonArray.ring` are derived the first time either is
read. These blocks, the bounding-box arrays and the interaction maps are NumPy
arrays too.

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
