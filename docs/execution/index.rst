.. _execution-model:

Execution model
===============

Deck calls run synchronously. A call can return a layer before its polygon
rows have been computed. Report output writes the items for each layer
as the deck reaches it, and saving assembles the final report.

.. contents:: On this page
   :local:
   :depth: 2

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   poly = layout.read_layer(30, 0)

Every command runs when it is called
------------------------------------

:class:`davinci.Layout` opens and probes the file, and
:meth:`~davinci.Layout.read_layer` decodes the requested layer. A command can
return a native handle or retain the operands of a union. A later command or
column access that needs polygon rows can trigger the remaining work.

.. doctest::

   >>> narrow = metal1.merged().width(0.23)
   >>> narrow.lay_type, narrow.size
   ('edge_pair', 1)
   >>> grown = metal1.sized(0.5)
   >>> grown.size, grown.is_ref
   (3, False)

A **selection** tests a predicate. Here the answer shares the selected
coordinates with its owner through row indices. Other commands build
geometry, such as the tiles returned by ``with_density`` and the corner
markers returned by polygon ``with_angle`` (:doc:`../guide/selecting_rows`).

.. doctest::

   >>> touching = metal1.interacting(poly)
   >>> touching.is_ref, touching.size
   (True, 2)

Scalars are plain values
^^^^^^^^^^^^^^^^^^^^^^^^

A whole-layer answer -- :meth:`~davinci.Layer.area`, :meth:`~davinci.Layer.count`,
:attr:`~davinci.Layer.size`, :attr:`~davinci.Layer.bbox`,
:meth:`~davinci.Layer.is_empty` -- is an ordinary Python value, so a deck
branches on it with ordinary Python:

.. doctest::

   >>> metal1.count(), metal1.hier_count()
   (10, 5)
   >>> if metal1.is_empty():
   ...     total = None
   ... else:
   ...     total = metal1.area()
   >>> total
   <davinci.ScaledInteger 29.1 um2 value=29100000 dbu=1000>
   >>> print(total)
   29.1

The values are exact (:doc:`../guide/whole_layer_answers`): an area is a
:class:`~davinci.ScaledInteger`, never a float.

Output is written as it is produced
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:meth:`davinci.Layer.output` formats the layer's markers **now**, appends them
to the report's side file and returns the item count; :meth:`davinci.Report.save`
stitches the header, the categories and the cell block together at the end
(:doc:`../guide/report`). Nothing about the run is held back until ``save()``
except that final assembly:

.. testcode::

   rep = report("example.lyrdb", layout, "execution demo")
   print(rep.saved, rep.item_count)
   print(narrow.output("M1.1", "min metal1 width 0.23 um"))
   print(rep.saved, rep.item_count)
   print(rep.save(), rep.saved)

.. testoutput::

   False 0
   1
   False 1
   1 True

When errors surface
^^^^^^^^^^^^^^^^^^^

An unsupported argument can raise immediately, as in the raw distance
check below. If a union retains its operands, an error building its rows
can surface later, at the operation that first needs those rows.

.. doctest::

   >>> metal1.raw().width(0.23)
   Traceback (most recent call last):
   NotImplementedError: width: the receiver is RAW, and a distance check under raw semantics ... is not implemented; call merged() first ...

Most commands answer a deep layer, in its cells or on its flat merged region
(:doc:`../internals/cpp_route`); a command form with no deep variant raises
the router's "no deep variant yet" refusal on a deep layer.

:meth:`~davinci.Layer.as_flat` and commands that consult the flatness ratio
use :attr:`davinci.Settings.flat_ratio_force_flattening`. Native hierarchy
drivers also consider the placed count, reuse, geometry and supported forms
(:doc:`../commands/deep_and_flat`). Each command reads
:attr:`davinci.Settings.device`. On a run that may use the device (``"auto"``, the
default, or ``"gpu"``) the rows stay in host memory, and the eligible distance checks and net joins may go to the
OpenCL device lane (:doc:`../guide/hardware`).

What is cached
^^^^^^^^^^^^^^

A layer can cache its merge (:meth:`~davinci.Layer.merged`), flat view
(:meth:`~davinci.Layer.as_flat`) and interaction map
(:meth:`~davinci.Layer.find_polygon_interactions`). The engine also keeps
native regions within a byte budget and can rebuild an evicted region on
demand (:doc:`../internals/cpp_route`). Derived columns and bounding boxes
are cached too. Calling ``metal1.sized(0.5)`` twice runs the sizing twice.

.. note::

   A generated owner's arrays are released when the Python object is
   dropped, or at once by :meth:`~davinci.Layer.forget`, which returns
   ``True`` for it; references into it keep the rows they name. A read, or
   the merged or flat view another layer keeps, stays usable and ``forget()``
   returns ``None`` (:doc:`../guide/memory_lifecycle`). Live Python references
   affect how long results are retained. Peak process memory also includes
   native caches and temporary allocations made by the kernels.

What this means for a deck
--------------------------

Commands execute without scheduling the commands that follow. Participating
projection, batch and cache planners read the memory budget described in
:doc:`../guide/settings`; :meth:`davinci.Settings.memory_headroom` is an
RSS-based query, not a run-wide allocation guard. Separate calls can share
a cached representation, but repeated geometry work is not deduplicated.
Two rules that both need ``metal1.merged()`` share
the merge only because it is cached on the layer; two rules that both size the
same layer by the same distance do the work twice. Ordering is the deck's:
a rule that flattens a large layer runs when the deck reaches it, whatever
else is live. The order can affect run time and peak memory.

- **Compute shared work once.** A result several rules need is kept in a name
  and reused, rather than asked for again.
- **Drop what a rule no longer needs.** A generated owner is released when the
  last reference to it goes (or by :meth:`~davinci.Layer.forget`), so a rule
  that keeps few intermediates alive keeps the peak low
  (:doc:`../guide/memory_lifecycle`).
- **Declare the report first, save it last.** ``output()`` writes into the
  report declared last; keep that declaration at the top of the run and the
  ``save()`` at the bottom.

.. seealso::

   :doc:`../guide/mental_model` for the three ideas behind the engine;
   :doc:`../guide/memory_lifecycle` for what is and is not released;
   :doc:`../tuning/index` for the thread and memory ceilings a run takes;
   :doc:`../commands/output` for the report commands. KLayout's DRC engine
   runs each command as it is reached -- the model above is the same shape.
