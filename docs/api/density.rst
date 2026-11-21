.. _api-density:

Density options
===============

The window options of :meth:`davinci.Layer.with_density` and
:meth:`davinci.Layer.without_density`, in the reference's spelling --
``m1.with_density(0.2, 0.7, davinci.tile_size(100.0), davinci.padding_zero)``.
Each option is also accepted as a keyword. See :doc:`../commands/density`.

.. contents:: On this page
   :local:
   :depth: 1

Window geometry
---------------

.. autofunction:: davinci.tile_size
.. autofunction:: davinci.tile_step
.. autofunction:: davinci.tile_origin
.. autofunction:: davinci.tile_count
.. autofunction:: davinci.tile_boundary

Padding
-------

.. autodata:: davinci.padding_zero
   :no-value:
.. autodata:: davinci.padding_ignore
   :no-value:

The option classes
------------------

.. autoclass:: davinci.density.TileSize
   :members:
.. autoclass:: davinci.density.TileStep
   :members:
.. autoclass:: davinci.density.TileOrigin
   :members:
.. autoclass:: davinci.density.TileCount
   :members:
.. autoclass:: davinci.density.TileBoundary
   :members:
.. autoclass:: davinci.density.DensityPadding
   :members:
