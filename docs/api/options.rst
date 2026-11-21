.. _api-options:

Check options and markers
=========================

The options of the distance checks are module-level markers passed
positionally -- ``m1.width(0.5, davinci.square, davinci.whole_edges)`` -- or
spelled as keywords. Each marker is an instance of a small class; the
instances are listed first, then the classes they belong to. See
:ref:`syntax-the-options` for what every option does to a check.

.. contents:: On this page
   :local:
   :depth: 1

Corner modes of ``sized``
-------------------------

Plain strings, so ``a.sized(0.2, davinci.square_limit)`` and
``a.sized(0.2, "square_limit")`` are the same call.

.. autodata:: davinci.diamond_limit
.. autodata:: davinci.octagon_limit
.. autodata:: davinci.square_limit
.. autodata:: davinci.acute_limit
.. autodata:: davinci.no_limit

Angle families and connectives
------------------------------

.. autodata:: davinci.ortho
.. autodata:: davinci.diagonal
.. autodata:: davinci.diagonal_only
.. autodata:: davinci.absolute
.. autodata:: davinci.both

Metrics
-------

.. autodata:: davinci.euclidian
   :no-value:
.. autodata:: davinci.euclidean
   :no-value:
.. autodata:: davinci.square
   :no-value:
.. autodata:: davinci.projection
   :no-value:

Angle and projection limits
---------------------------

.. autofunction:: davinci.angle_limit
.. autofunction:: davinci.projection_limits
.. autodata:: davinci.projecting
   :no-value:

Flags
-----

.. autodata:: davinci.whole_edges
   :no-value:
.. autodata:: davinci.shielded
   :no-value:
.. autodata:: davinci.transparent
   :no-value:
.. autodata:: davinci.without_touching_corners
   :no-value:
.. autodata:: davinci.without_touching_edges
   :no-value:
.. autodata:: davinci.negative
   :no-value:
.. autodata:: davinci.foreign
   :no-value:

Property constraints
--------------------

.. autodata:: davinci.props_eq
   :no-value:
.. autodata:: davinci.props_ne
   :no-value:
.. autodata:: davinci.props_copy
   :no-value:

The rectangle error filter
--------------------------

Several may be combined in one call; see :ref:`syntax-the-rectangle-error-filter`.

.. autodata:: davinci.one_side_allowed
   :no-value:
.. autodata:: davinci.two_sides_allowed
   :no-value:
.. autodata:: davinci.two_connected_sides_allowed
   :no-value:
.. autodata:: davinci.two_opposite_sides_allowed
   :no-value:
.. autodata:: davinci.three_sides_allowed
   :no-value:
.. autodata:: davinci.four_sides_allowed
   :no-value:

Label matchers and output modes
-------------------------------

.. autofunction:: davinci.text
.. autofunction:: davinci.pattern
.. autodata:: davinci.as_boxes
   :no-value:
.. autodata:: davinci.as_dots
   :no-value:

The marker classes
------------------

The classes the markers above are instances of. A deck never names them; they
are documented for the semantics they carry -- how a marker combines, compares
or refuses.

.. autoclass:: davinci.checks.Metric
   :members:
.. autoclass:: davinci.checks.AngleLimit
   :members:
.. autoclass:: davinci.checks.ProjectionLimits
   :members:
.. autoclass:: davinci.checks.Flag
   :members:
.. autoclass:: davinci.checks.RectFilter
   :members:
.. autoclass:: davinci.checks.PropertyConstraint
   :members:
.. autoclass:: davinci.selects.OutputMode
   :members:
