.. _usage-18-not-built-yet:

Not built yet
=============

Stated plainly so nothing in this guide reads as a promise. The other pages
describe what 1.3.1 does; this one lists what it does not: not implemented at
all, deep receivers not checked, refused by name, and out of scope by
decision.

Not implemented at all
----------------------

The five named gaps of :doc:`../commands/not_implemented`:

- the ``switch`` selector -- the N-case conditional; no analogue and no
  obvious composition;
- the directional half of ``soft_connect`` -- soft connections are declared
  and honoured but joined exactly like hard ones;
- ``as_dots`` on :meth:`~davinci.Layer.texts`;
- ``{a,b}`` alternation in text globs (``*``, ``?`` and ``[...]`` work);
- ``fill_cell`` -- Davinci writes markers, not cells.

Two behaviours read like gaps and are not: :meth:`~davinci.Layer.count` and
:meth:`~davinci.Layer.hier_count` count **raw objects** on purpose, per the
reference's own wording, and :meth:`~davinci.Layer.rounded_corners` takes its
radii in microns, float inputs included, with a plain integer ``points >= 3``.

Deep receivers not checked
--------------------------

The transforms, shape builders, edge intersections and the polygon corner
filter answer a deep receiver: ``moved`` and ``transformed`` by a shift,
``snapped``, ``hulls``, ``middle``, ``smoothed`` and ``extent_refs`` keep it in
its cells, and ``rotated``, ``scaled``, ``transformed`` with a rotation or
magnification, ``rounded_corners``, ``intersections`` and the corner filter
answer on the flat projection (checked on the guide's ``demo.gds`` with 1.3.1;
:doc:`flattening`). The rest of the table below -- :data:`~davinci.negative`
over a deep edge receiver, the check options and the property rows -- was not
checked with a deep receiver for this page (on ``demo.gds`` the net layer is
already flat, and ``props_copy`` answers there).

A command that refuses a receiver the router sends deep raises a
``NotImplementedError`` naming the layer, its flatness ratio and the
threshold. Two ways past the refusal: lower
:attr:`davinci.Settings.flat_ratio_force_flattening` below the layer's ratio
before the command, so the command takes its flat route; or call
:meth:`~davinci.Layer.flatten`, whose answer registers at birth, and run the
command on that.

.. list-table::
   :header-rows: 1

   * - family
     - commands
   * - transforms
     - :meth:`~davinci.Layer.moved`, :meth:`~davinci.Layer.rotated`,
       :meth:`~davinci.Layer.scaled`, :meth:`~davinci.Layer.transformed`,
       :meth:`~davinci.Layer.snapped`
   * - shape builders
     - :meth:`~davinci.Layer.hulls`, :meth:`~davinci.Layer.middle`,
       :meth:`~davinci.Layer.smoothed`, :meth:`~davinci.Layer.rounded_corners`,
       :meth:`~davinci.Layer.extent_refs`
   * - edges
     - :meth:`~davinci.Layer.intersections`, and :data:`~davinci.negative`
       over a deep **edge** receiver
   * - filters
     - :meth:`~davinci.Layer.with_angle` / :meth:`~davinci.Layer.without_angle`
       on a **polygon** receiver (the corner filter)
   * - check options
     - :data:`~davinci.props_copy` (a deep receiver needs a net per
       placement); the ``==`` expression form with a rectangle error filter
       (the filter itself runs deep on ordinary checks)
   * - properties
     - :meth:`~davinci.Layer.join` and :meth:`~davinci.Layer.merged_props` over
       rows that carry properties

The full table, with what to use instead, is
:ref:`syntax-deep-and-flat-where-a-command-runs`.

Refused by name
---------------

The ``drc`` universal function is here for the check and length expressions;
its shape and boolean expression nodes are not, and are refused by name
(:doc:`../commands/not_implemented`). Everything they express is reachable
from the commands.

Out of scope, deliberately
--------------------------

LVS device extraction and netlists, the engine-configuration and tiling
family, the ``Source`` object, the iteration and collection statements, and
the ``clean`` / ``strict`` / ``non_strict`` state model.

Missing conveniences
--------------------

Reading a ``.lyrdb`` in Python -- the ``davinci-lyrdb2layout`` tool
(:doc:`../tools`) reads reports, the package does not -- and wheels on PyPI.
Install with ``install.sh`` (a release bundle carries prebuilt wheels; its
guide is ``docs/INSTALLING.md`` in the repository) or build from source:
:doc:`../getting_started/install`.

.. seealso::

   :doc:`../commands/not_implemented`
      The same list from the command reference's side.
   :doc:`../commands/deep_and_flat`
      Where a command runs, and the refusals that are structural rather than
      missing work.
