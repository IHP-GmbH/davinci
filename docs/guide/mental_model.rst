.. _usage-1-the-mental-model:

The mental model
================

Three ideas explain most of the API, and many of the differences a KLayout
user meets in this engine trace back to one of them: a layer is its arrays, a polygon is
stored once however often its cell is placed, and the flat projection is a
question you can ask rather than a state the design is in. This page states
the three and shows each on the demonstration layout.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

A layer *is* its arrays
-----------------------

There is no shape object and no per-polygon Python class. A polygon layer
holds one ragged vertex stream -- ``x``, ``y``, ``sizes`` -- and ``sizes`` is
what cuts it into rings. Those arrays are NumPy views straight onto the
engine's own buffers; nothing was copied:

.. doctest::

   >>> metal1.size                       # rows -- polygons, here
   5
   >>> metal1.sizes                      # vertices per polygon
   array([ 4, 12, 10,  4,  4], dtype=uint32)
   >>> type(metal1.x).__name__, metal1.x.base is not None
   ('ndarray', True)

Every command is a whole-column operation over arrays like these. It is
answered in C++ -- the geometry core in the second extension,
``davinci._kernel`` (:doc:`../internals/cpp_route`) -- on a CPU run and on a
GPU run alike. Eligible one-layer distance checks and net joins can use the
OpenCL device lane (:doc:`hardware`). That is why a well-written deck has no
``for polygon in layer`` loop.
:doc:`reading_layer` and :doc:`column_blocks` describe the arrays.

A polygon is stored once
------------------------

A polygon lives in its own cell's coordinates, however many times that cell is
placed. Nothing in the engine works per *placement* unless you ask it to:

.. doctest::

   >>> metal1.size                       # the rows the FILE stores
   5
   >>> metal1.count()                    # the rows the flat design would hold
   10
   >>> metal1.multiplicity               # how often each cell's rows appear
   array([6, 1], dtype=int64)

``CHILD`` holds one metal square and is placed six times; ``TOP`` holds four
shapes once. Five stored rows, ten flat ones. The store is per cell; where a
command *computes* depends on the command. The C++ route answers most
commands from the layer's merged region in the top cell's frame, built once
per layer, and keeps an answer at stored size where it can prove no
flattening is needed: per-polygon questions on via and contact layers,
booleans of abutting standard-cell layers, a deep ``&`` / ``-`` lifted into
the cells. :doc:`flattening` explains how a command decides where to
run.

The flat projection is a question, not a state
----------------------------------------------

You can ask what the design covers without ever materialising it, and when
you genuinely want it flat, :meth:`~davinci.Layer.flatten` gives you that as a
**separate** layer, leaving the original untouched:

.. doctest::

   >>> metal1.flatness_ratio             # stored rows / flat rows
   0.5
   >>> flat = metal1.flatten()
   >>> flat.size, metal1.size            # a new layer; the original is unchanged
   (10, 5)

.. note::

   Coordinates are integers in database units, and a rule value in microns
   is converted once from its printed digits. Areas and lengths come back as
   exact :class:`~davinci.ScaledInteger` values, while a bounding box is an
   exact :class:`~davinci.Box` (:doc:`whole_layer_answers`). The target is
   KLayout's answer: a difference from KLayout counts as a defect, and the
   ones known for this release are listed in the changelog's *Known issues*.

.. seealso::

   :doc:`layouts_and_layers` -- the two objects a deck holds and how layers
   compose. :doc:`../commands/how_to_read` -- the four kinds of layer, and the
   property-versus-call rule. In KLayout's terms, a davinci layer is a
   ``Region``, ``Edges``, ``EdgePairs`` or ``Texts`` collection whose rows are
   the stored shapes rather than the flat ones -- ``Region#count`` against
   ``Region#hier_count`` is the same distinction, spelled
   :meth:`~davinci.Layer.count` and :meth:`~davinci.Layer.hier_count` (which
   equals :attr:`~davinci.Layer.size`) here.
