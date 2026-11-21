.. _api-expressions:

Check expressions
=================

The operands of :meth:`davinci.Layer.drc`, the reference's universal check
function: a check name compared against a value -- ``m1.drc(davinci.width <
0.5)`` -- or a two-layer check called with its other layer first --
``m1.drc(davinci.enclosing(via, davinci.projection) == 0.05)``. See
:ref:`syntax-drc-the-expression-form-and-the-polarity-it-buys` for what each
comparison returns.

.. contents:: On this page
   :local:
   :depth: 1

The expressions
---------------

.. autodata:: davinci.width
   :no-value:
.. autodata:: davinci.space
   :no-value:
.. autodata:: davinci.isolated
   :no-value:
.. autodata:: davinci.separation
   :no-value:
.. autodata:: davinci.sep
   :no-value:
.. autodata:: davinci.overlap
   :no-value:
.. autodata:: davinci.enclosing
   :no-value:
.. autodata:: davinci.enclosed
   :no-value:
.. autodata:: davinci.length
   :no-value:

The expression classes
----------------------

The module's own account of the form, including the table of what every
comparison operator builds:

.. automodule:: davinci.drcexpr

.. autoclass:: davinci.drcexpr.CheckExpr
   :members:
.. autoclass:: davinci.drcexpr.LengthExpr
   :members:
.. autoclass:: davinci.drcexpr.Bounds
   :members:

The property expression language
--------------------------------

:meth:`davinci.Layer.evaluate`, :meth:`davinci.Layer.selected_if` and
:func:`davinci.evaluate_nets` take their work as a string in the reference's
expression notation. The module below runs it; its docstring is the closed
list of what the language supports.

.. automodule:: davinci.expressions

.. autoexception:: davinci.expressions.ExpressionError
