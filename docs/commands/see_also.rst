.. _syntax-see-also:

Where to go next
================

The command reference states what each command answers; the other parts of
this site explain, build and verify. Pick by what you are trying to do.

**To understand the model** -- why a read is never merged, what a reference
layer is, how a command routes between deep and flat:

- :doc:`/guide/index` -- the guide, in the order a newcomer needs it, starting
  with :doc:`/guide/mental_model`.
- :doc:`deep_and_flat` -- where a command runs on a hierarchical design, and
  what to do when one refuses a deep layer.
- :doc:`/internals/cpp_route` -- the C++ route that answers the commands.
- :doc:`/execution/index` -- how a deck's commands execute: each one when it
  is called.

**To look up a signature** -- the exact arguments, defaults and the engine's
own notes on an option:

- :doc:`/api/index` -- the API reference generated from the docstrings;
  :doc:`/api/layer` lists all of :class:`~davinci.Layer` by family and
  :doc:`/api/overview` maps every name ``import davinci`` gives you.

**To run a deck well** -- threads, memory, the device:

- :doc:`settings` and :doc:`/guide/settings` -- the knobs and their defaults.
- :doc:`/tuning/index` -- the ceilings a deck runner passes and the machine
  budgets they come from.

**To check a result** -- against KLayout, or against the design it came from:

- :doc:`/tools` -- ``davinci-lyrdb2layout`` turns a report back into a
  layout, and the corpus fetchers.
- :doc:`output` -- what a report holds and how a marker carries text.

**To build the engine** -- from a clone to an importable package:

- :doc:`/getting_started/install` and :doc:`/building` -- the one-command
  build, the manual steps, and the clean-first rule.
- :doc:`/internals/index` -- the reader, the writer, the hierarchy model and
  the device path, for contributors.

.. seealso::

   :doc:`/glossary` -- the terms this site uses with one meaning;
   :doc:`/changelog` -- what changed.
