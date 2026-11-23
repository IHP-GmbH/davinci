.. _api-report:

The report
==========

One ``.lyrdb`` marker database per run, declared against a layout and built a
layer at a time. ``report`` imported with ``from davinci.report import report``
declares it; :meth:`davinci.Layer.output`
writes into whichever report was declared last. See :doc:`../guide/report`
and :doc:`../commands/output`.

.. note::

   Import the factory as ``from davinci.report import report`` and call it as
   ``report(path, layout, description=None, threads=0)``. The attribute
   ``davinci.report`` is the compiled function until something imports the
   ``davinci.report`` submodule, after which it is the module. The compiled
   function takes only the core layout object, names its title ``title=``
   rather than ``description=``, and does not DECLARE the report: a report it
   opens is never the current one, so :meth:`davinci.Layer.output` cannot
   write into it and only :meth:`davinci.Report.add_output` can. The explicit
   import is unambiguous, accepts a :class:`davinci.Layout` as well, and
   declares the report every later output writes into.

   :meth:`davinci.Layer.output` and :meth:`davinci.Report.add_output` return
   the number of items written.

.. autofunction:: davinci._core.report

.. autoclass:: davinci.Report
   :members:
   :undoc-members:

The declared report
-------------------

.. automodule:: davinci.report

.. autofunction:: davinci.report.report

.. autofunction:: davinci.report.current
