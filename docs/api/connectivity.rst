.. _api-connectivity:

Connectivity and antenna
========================

A :class:`davinci.Connectivity` -- the reference's *netter* -- turns declared
layer connections into nets, hands each layer's rows their net id, and runs
the antenna rule per net. See :ref:`usage-connectivity` for the worked
example and :doc:`../commands/connectivity_antenna` for the command table.

On a CPU run the nets are extracted in C++, flat and deep, and the net-aware
distance checks (``props_eq`` / ``props_ne``) are answered there too; the
per-row net ids :meth:`davinci.Connectivity.nets` hands back
(:attr:`davinci.Layer.net_ids`) are a NumPy array.

.. contents:: On this page
   :local:
   :depth: 1

The netter
----------

.. autoclass:: davinci.Connectivity
   :members:

Antenna operands
----------------

How a layer's contribution to an antenna ratio is measured: its area, a
factor times its perimeter, or both.

.. autofunction:: davinci.area_only
.. autofunction:: davinci.perimeter_only
.. autofunction:: davinci.area_and_perimeter
.. autoclass:: davinci.connectivity.AreaAndPerimeter
   :members:

Per-net expressions
-------------------

.. autofunction:: davinci.evaluate_nets
