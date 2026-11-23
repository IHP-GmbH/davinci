.. _api-external:

Types from other libraries
==========================

These names appear in signatures and docstrings throughout the reference. They
belong to other libraries; each entry says what the engine uses it for and
links to the library's own manual. The strict documentation build runs
without network access, which is why they are described here rather than
fetched from the libraries' inventories.

.. py:class:: numpy.ndarray

   Layer columns such as ``x``, ``y`` and ``sizes`` are NumPy arrays. A
   column can share storage with a read buffer or a generated native result.
   Typed blocks such as :class:`~davinci.arrays.BBoxArray` and
   :class:`~davinci.arrays.InteractionArray` expose their data as individual columns.
   See :doc:`arrays` for the accessors.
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
