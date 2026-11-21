.. _api-results:

Boxes and exact values
======================

When a command answers with a number rather than a layer, the number is exact:
an integer in database units paired with its scale. Nothing here is a float.
See :doc:`../guide/whole_layer_answers`.

.. autoclass:: davinci.Box
   :members:

.. autoclass:: davinci.ScaledInteger
   :members:
