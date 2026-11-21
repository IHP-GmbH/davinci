.. _usage-9-interaction-groups:

Interaction groups
==================

Interaction groups answer how the pairwise rows of :doc:`checks` become
independent merge jobs, and in which cell each job must resolve. Read this
page when you need to inspect or partially merge the hierarchy rather than
simply call :meth:`~davinci.Layer.merged`.

**Where the groups are used.** ``merged()`` of a read merges per cell in C++
when the layout has a bending placement (:doc:`hierarchical_merge`) and
otherwise answers a merged view built from the flat projection; neither
consults these groups. :meth:`~davinci.Layer.merge_interaction_groups`
resolves them in their cells (see :doc:`hierarchical_merge`).
:meth:`~davinci.Layer.find_interaction_groups` runs in C++ and its arrays are
NumPy arrays (with a ``numel()``).

.. testsetup:: *

   touching = davinci.Layout("merge.gds").read_layer(8, 0)

Turn "these two touch" into "these N are one merged polygon":

.. code-block:: python

   groups = layer.find_interaction_groups()

   groups["group_ptr"]   # CSR: group g owns members[group_ptr[g]:group_ptr[g+1]]
   groups["members"]     # a permutation of every polygon
   groups["group_of"]    # the group of each polygon
   groups["top_cell"]    # the cell each group resolves in
   groups["top_level"]   # that cell's hierarchy level
   groups["indptr"], groups["indices"]   # the adjacency, cast from the pairs

On the interaction fixture, three touching rows form one group and the two
isolated rows form singleton groups:

.. doctest::

   >>> groups = touching.find_interaction_groups()
   >>> groups["group_ptr"].tolist(), groups["members"].tolist()
   ([0, 3, 4, 5], [0, 1, 3, 2, 4])
   >>> groups["group_of"].tolist()
   [0, 0, 1, 0, 2]

**Every polygon is in exactly one group**, including the ones that touch nothing — a
ring that merges with nothing is a merged polygon of one. So ``members`` is a
permutation and you never have to ask whether an index is present.

``top_cell`` is the deepest cell that **dominates** every member — not merely an
ancestor of them. Resolving in cell ``c`` emits the result in ``c``'s frame and
replicates it wherever ``c`` is placed, so it covers exactly the images beneath ``c``; a
member also placed *outside* ``c`` would have those images covered by nothing.

.. seealso::

   KLayout's ``Region#merged`` performs the complete union without exposing
   this intermediate grouping. :doc:`checks` explains the pair table;
   :doc:`hierarchical_merge` resolves the groups in their cells;
   :doc:`../internals/hierarchy`
   explains dominance and resolution frames.
