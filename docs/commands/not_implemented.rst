.. _syntax-18-what-is-not-implemented:

What is not implemented
=======================

The gaps in the reference's DRC command surface are deliberate and named here,
so nothing elsewhere on this site reads as a promise. What exists only in flat
form is listed separately in :doc:`deep_and_flat`, and :doc:`/guide/not_built`
collects both lists with the conveniences that are still missing.

.. list-table::
   :header-rows: 1

   * - gap
     - state
   * - **``switch``**
     - The N-case conditional selector. Deferred -- no analogue and no obvious
       composition. Not present.
   * - **``soft_connect``'s directional check**
     - Soft connections are declared and honoured
       (:meth:`~davinci.Connectivity.soft_connect`), but joined exactly like
       hard ones. The check that a soft connection must not join two nets in a
       particular direction is not implemented.
   * - **``as_dots`` on** :meth:`~davinci.Layer.texts`
     - Refused by name: a generated edge layer takes its polygon owner from its
       source, and a label layer has none (:doc:`labels`).
   * - **``{a,b}`` glob alternation**
     - Refused by name in ``texts`` patterns; ``*``, ``?`` and ``[...]`` work.
   * - **``fill_cell``**
     - No counterpart: Davinci writes markers, not cells.
       :meth:`~davinci.Layer.fill` places footprints (:doc:`fill`).

.. doctest::

   >>> hasattr(davinci.Layer, "switch")
   False

Two behaviours read like gaps and are not: :meth:`~davinci.Layer.count` and
:meth:`~davinci.Layer.hier_count` exist and are exact (:doc:`measurements`),
counting **raw objects** per the reference's own wording rather than merged
regions; and :meth:`~davinci.Layer.rounded_corners` takes its radii in microns,
with ``points`` a plain Python integer of at least 3.

**Ruled out of scope, not missing:** LVS device extraction and netlists, the
engine-configuration and tiling family, the ``Source`` object, the
iteration/collection statements, and the ``clean``/``strict``/``non_strict``
state model. The reference's ``enc`` / ``iso`` aliases are not provided --
write :meth:`~davinci.Layer.enclosing` / :meth:`~davinci.Layer.isolated`. The
``^`` operator works on the C++ route's layers only (a :class:`davinci.Layer`
does not define it); :meth:`~davinci.Layer.xor` works on every layer.

**The ``drc`` universal function is here for the check and length expressions**
(see :ref:`the checks <syntax-drc-the-expression-form-and-the-polarity-it-buys>`);
its shape and boolean expression nodes are not, and are refused by name. What
they express is written with the commands instead -- a deck is Python, so a
declarative expression tree is ordinary control flow here.

.. note::

   The transforms, ``hulls``, ``middle``, the polygon corner filter, the
   ``==`` expression form with a rectangle error filter and ``props_copy``
   answer on the demo's hierarchical layers too (``props_copy`` on the nets
   the engine extracts, which are flat). :doc:`deep_and_flat` says how a
   layer is answered deep or flat.

.. seealso::

   :doc:`deep_and_flat` -- what still needs a flatten; :doc:`/guide/not_built`
   -- the complete list with the missing conveniences; :doc:`checks` -- what
   ``drc`` does accept.
