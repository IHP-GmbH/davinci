.. _usage-10-the-hierarchical-merge:

The hierarchical merge
======================

The hierarchical merge answers how touching stored rows become merged rings
without flattening every placement. It resolves each interaction group in
the deepest cell that safely owns the whole group, exposes the result columns
for inspection, and lets a caller resolve only selected groups.

:meth:`~davinci.Layer.merge_interaction_groups` is an inspection view that
resolves the groups in their cells as described here. It is computed in C++
and answers NumPy arrays (with a ``numel()``).
:meth:`~davinci.Layer.merged` does not call it: ``merged()`` of a deep layer
answers in one of two ways. When the layout places a cell with a rotation off the quarter turns or
with a magnification (a *bending* placement), the layer is merged per cell in
C++: each cell's rows are merged in its own frame, the children's merged
pieces are placed into each parent with one rounding per level and merged
there where they meet (touching and overlapping copies included), and the
answer stays in the cells. Otherwise ``merged()`` answers the layer's merged
region, built in C++ from the flat projection.

.. testsetup:: *

   touching = davinci.Layout("merge.gds").read_layer(8, 0)

.. code-block:: python

   merged = layer.merge_interaction_groups()

   merged["x"], merged["y"], merged["sizes"]   # the merged rings, same ragged shape
   merged["cell_trans_id"]                     # the variant each ring was resolved at
   merged["group"]                             # which group produced it

The interaction fixture has three groups. The touching group (group 0)
resolves in the top cell (variant 0) into two rings, because its members'
images there form two separate unions; the lone square (group 1) resolves in
``CHILD`` (variant 1) and the lone box (group 2) in the top cell, so the merge
produces four rings in all. The order of the rings is not part of the answer:

.. doctest::

   >>> merged = touching.merge_interaction_groups()
   >>> merged["sizes"].numel()
   4
   >>> sorted(zip(merged["group"].tolist(), merged["cell_trans_id"].tolist()))
   [(0, 0), (0, 0), (1, 1), (2, 0)]

Resolve only part of the layer — the normal case, since a check that cares about ten
groups should not pay for the whole design:

.. code-block:: python

   merged = layer.merge_interaction_groups(select=[0, 2, 7])   # any integer sequence

Two things worth knowing:

- **A merge is a question, not a change.** The layer's own rings read back exactly as
  before, and the hierarchy is not forked or modified.
- **A group may produce more than one ring**, and that is correct rather than a
  failure: its members' other images sit apart in the resolving frame. So
  ``cell_trans_id`` is per *ring*, not per group.

Output rings are **clockwise**, matching the reader's convention, and holes are cut
in along the existing face trace rather than returned as separate rings.

.. seealso::

   KLayout's counterpart is ``Region#merged``. :doc:`interaction_groups`
   explains the input table; :doc:`flattening` contrasts this hierarchical
   answer with a flat projection; :meth:`davinci.Layer.merged` is the
   deck-facing merge, and it does not go through this method.
