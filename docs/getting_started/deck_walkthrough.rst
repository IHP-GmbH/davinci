A deck walk-through
===================

A production deck is a few hundred rules over a few dozen layers, and it has
to stay reviewable against the technology's design manual. The decks written
for this engine separate four concerns -- opening the source, naming layers,
deriving reusable geometry, emitting rule markers -- and keep each in its own
place. This page builds a miniature deck in that shape on the demonstration
layout, so the pattern is visible before the rule count makes it hard to see.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   import os

The shape of a deck
-------------------

.. code-block:: text

   run_drc.py                 the runner: arguments, tables, worker processes, the report
   ihp_sg13g2.py              the technology entry point: opens the layout, builds layers
   rule_decks/
     layers_def.py            every (layer, datatype) the technology has, by name
     feol/…  beol/…           one module per rule table, each with run(...)
   sg13g2_tech_default.json   the rule VALUES, so a variant deck is a different file

A rule module exposes one ``run`` function that receives the layer table and
the logger, runs its rules and calls :meth:`~davinci.Layer.output` for each.
The runner decides which tables run (``--table=metal1``, repeatable), how many
run at once, and declares the report the outputs land in. How many run at
once is the runner's **auto setup**: it asks ``davinci.machine.plan_run``
for the run's plan before the layout is read, and the tables run in worker
processes forked after the layout is read and the shared layers are derived,
sharing the plan's threads and memory (:doc:`../tuning/index`). In the IHP
SG13G2 runner a small design -- at most ``--small_run_points`` placed points,
by default the deck's measured ``SMALL_RUN_PLACED_POINTS`` -- runs its tables
one after another in one process instead, with the same report. Nothing below
needs that machinery, but everything below is what a rule module does inside
it.

Open and name the inputs
------------------------

.. testcode::

   import davinci
   from davinci.report import report

   layout = davinci.Layout("demo.gds", top_cell="TOP")
   rep = report("walkthrough.lyrdb", layout, "walk-through deck")

   layers = {
       "metal1": layout.read_layer(8, 0),
       "via":    layout.read_layer(19, 0),
       "poly":   layout.read_layer(30, 0),
       "nwell":  layout.read_layer(31, 0),
   }
   print({name: layer.size for name, layer in layers.items()})

.. testoutput::

   {'metal1': 5, 'via': 2, 'poly': 3, 'nwell': 1}

``top_cell`` is optional when the file has one top and required when it has
several. The layer table is the one place in a deck that knows layer
**numbers**; rule modules receive names. Each pair can be read once per
layout -- :ref:`the single-read rule <usage-3-reading-a-layer>` -- which is
exactly why a deck centralises the reads and passes the handles around.

.. tip::

   Keep the rule *values* out of the rule modules too. The production decks
   read them from a technology JSON and accept an override file on the
   command line, so a foundry revision is a data change with a diff, not a
   code change.

Derive shared geometry once
---------------------------

.. testcode::

   metal1 = layers["metal1"].merged()
   via = layers["via"].merged()
   poly = layers["poly"]
   nwell = layers["nwell"]

   gate = poly & metal1                 # poly where it crosses metal
   field_poly = poly - metal1           # poly clear of metal
   metal_in_well = metal1.inside(nwell) # metal polygons inside the well

   print(gate.size, field_poly.size, metal_in_well.size)

.. testoutput::

   2 5 2

The example keeps one merged view of each input to reuse across derivations.
A distance check on an ordinary polygon read already uses merged semantics.
An explicitly raw receiver is refused. See
:ref:`usage-merged-the-one-command-that-merges-and-the-caller-calls-it`.
:meth:`~davinci.Layer.inside` can share coordinates through row indices or
materialize the selected rings when placements of a stored row disagree.

Write a rule module
-------------------

The unit of a deck is a function that takes what it needs and emits markers.
Keep the value beside the check and the category name beside the manual's
rule number:

.. testcode::

   def metal1_rules(metal1, via, nwell, poly):
       """The metal1 table: width, space, via enclosure, well spacing."""
       counts = {}
       counts["M1.1"] = metal1.width(0.23).output(
           "M1.1", "Minimum metal1 width: 0.23 um")
       counts["M1.2"] = metal1.space(0.23).output(
           "M1.2", "Minimum metal1 space: 0.23 um")
       counts["V1.1"] = metal1.enclosing(via, 0.1).output(
           "V1.1", "Minimum metal1 enclosure of via: 0.1 um")
       counts["NW.1"] = metal1.separation(nwell, 0.5).output(
           "NW.1", "Minimum metal1 to nwell edge: 0.5 um")
       counts["M1.9"] = (metal1 - poly).with_area(0.0, 0.05).output(
           "M1.9", "Metal1 sliver under 0.05 um2")
       return counts

   print(metal1_rules(metal1, via, nwell, poly))

.. testoutput::

   {'M1.1': 1, 'M1.2': 1, 'V1.1': 6, 'NW.1': 2, 'M1.9': 0}

``M1.9`` found nothing, and that is a result: the category is declared with
zero items, so the report says the rule ran clean rather than saying nothing.
A rule module in a production deck also logs each count -- the runner's
summary is built from them -- and preserves the manual's rule order, so a
regression difference is local and reviewable.

Save, and only then
-------------------

.. testcode::

   total = rep.save()
   print(total, rep.saved)

.. testoutput::

   10 True

The report is written after every selected table has registered its
categories. Its item count is the sum of the outputs, and the file is
complete -- header, categories, cells and markers -- only after
:meth:`~davinci.Report.save`.

.. testcleanup:: *

   os.remove("walkthrough.lyrdb")

To start a deck of your own, copy the template in ``examples/deck_template``
and follow :repo:`docs/NEW_DECK.md`.

Where the real decks are
------------------------

Two production decks are written in this shape: the IHP SG13G2 deck
(``davinci_IHP_PDK``) and the GlobalFoundries GF180MCU deck
(``davinci_gf180``). Each is a ``run_drc.py`` runner, a technology entry
point, a ``rule_decks/`` package of per-table modules, and a ``testing/``
harness that diffs the output against golden references taken from KLayout. Reading one rule
module of any of them after this page should hold no surprises.

.. seealso::

   :doc:`../commands/index` -- every command a rule module can call.
   :doc:`../guide/report` -- categories, subsets, and the text values a
   marker can carry. :doc:`../tuning/index` -- the thread and memory
   ceilings a runner passes down to its worker processes. KLayout's own deck
   structure is the same idea in Ruby: ``source``/``layout`` and
   ``input(l, d)`` for the layer table, ``report(...)`` once, and one
   ``.output(...)`` per rule.
