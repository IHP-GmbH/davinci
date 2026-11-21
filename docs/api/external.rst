.. _api-external:

Types from other libraries
==========================

These names appear in signatures and docstrings throughout the reference. They
belong to other libraries; each entry says what the engine uses it for and
links to the library's own manual. The strict documentation build runs
without network access, which is why they are described here rather than
fetched from the libraries' inventories.

.. py:class:: numpy.ndarray

   A NumPy array. On a CPU run the columns a layer hands out (``x``, ``y``,
   ``sizes``, the edge and edge-pair columns) are NumPy arrays: a read
   layer's are views onto the engine's own buffer, nothing copied, and an
   answer's are arrays of its own. :attr:`davinci.Layer.net_ids`,
   :attr:`davinci.PolygonArray.ortho` and :attr:`davinci.PolygonArray.ring`,
   the bounding-box arrays, :attr:`davinci.Layer.multiplicity` and the
   interaction maps are NumPy arrays too.
   `NumPy reference <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html>`_.

.. py:class:: numpy.dtype

   A NumPy element type. :attr:`davinci.Layer.coord_dtype` is ``int32`` or
   ``int64`` -- one integer width for the whole run.
   `NumPy reference <https://numpy.org/doc/stable/reference/generated/numpy.dtype.html>`_.

.. py:class:: fractions.Fraction

   Python's exact rational. :attr:`davinci.ScaledInteger.microns` and the
   ratio of two areas are fractions, so a deck's ratio is never rounded
   before it is compared.
   `Python reference <https://docs.python.org/3/library/fractions.html>`_.
