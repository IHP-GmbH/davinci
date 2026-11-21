User guide
==========

The guide explains the model behind the command surface: what a layer is, why
a read is never merged, how a hierarchical design is stored once per cell and
where a command runs on it, what a check measures exactly, and
where memory goes. Read it
when a command's *meaning* matters; :doc:`../commands/index` is the reference
for signatures and options, and :doc:`../api/index` renders every docstring.

The examples on these pages are doctests over the
demonstration layout the documentation uses (``demo.gds``: a ``TOP`` cell
placing a ``CHILD`` cell six times); they run with ``sphinx-build -b
doctest`` started from a directory that holds the fixtures, on the default
CPU run (:doc:`settings`). Where a capability is not
built yet, the page says so rather than implying it -- :doc:`not_built`
collects those statements in one place.

The first five chapters are the model and are best read in order. The rest
stand alone.

.. toctree::
   :maxdepth: 1

   mental_model
   layouts_and_layers
   opening_layout
   reading_layer
   column_blocks
   whole_layer_answers
   building_geometry
   selecting_rows
   checks
   edges_and_edge_pairs
   connectivity_and_antenna
   interaction_groups
   hierarchical_merge
   flattening
   report
   writing_layout
   labels
   properties
   density
   settings
   hardware
   memory_lifecycle
   logging
   not_built
