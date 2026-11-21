Your first rule run
===================

This tutorial writes the smallest useful deck: open a design, declare a marker
report, read two layers, run three rules, save. It runs as written against the
two-cell demonstration layout the documentation uses throughout (``demo.gds``:
a ``TOP`` cell placing a ``CHILD`` cell six times, metal on layer 8/0, vias on
19/0), and the counts it prints are the engine's: the examples are doctests,
run with ``sphinx-build -b doctest`` from a directory holding the fixture
layouts. To run them yourself, write the fixtures first and work from that
directory:

.. code-block:: bash

   pip install klayout==0.30.9                            # the fixtures' writer
   python docs/fixtures/make_doc_fixtures.py ~/dvdocs && cd ~/dvdocs

Swap the file name and the layer numbers for your own design and it is a real
run.

.. contents:: On this page
   :local:
   :depth: 1

The whole deck
--------------

.. testcode::

   import davinci
   from davinci.report import report

   layout = davinci.Layout("demo.gds")
   rep = report("first_run.lyrdb", layout, "first run")

   metal1 = layout.read_layer(8, 0).merged()
   via = layout.read_layer(19, 0).merged()

   metal1.width(0.23).output("M1.1", "Minimum metal1 width: 0.23 um")
   metal1.space(0.23).output("M1.2", "Minimum metal1 space: 0.23 um")
   metal1.enclosing(via, 0.1).output("V1.1", "Minimum metal1 enclosure of via: 0.1 um")

   rep.save()

Ten lines. Every rule value is in microns; every command returns a
:class:`davinci.Layer` that is a valid receiver for the next command, so there
is no result object to unwrap. The rest of this page takes the deck apart one
step at a time.

Step 1 -- open the layout
-------------------------

.. doctest::

   >>> import davinci
   >>> layout = davinci.Layout("demo.gds")
   >>> layout.top_cell, layout.cell_count
   ('TOP', 2)
   >>> layout.dbu
   1000

:class:`davinci.Layout` reads GDSII or OASIS -- the format is settled by the
file's first bytes, not its suffix -- and settles the top cell. ``dbu`` is the
number of database units per micron, and it is an **integer**: coordinates
are integers in database units, and a rule value in microns is converted to
them once, from its printed digits. A design with more
than one top cell refuses to open until you name one with
``davinci.Layout(path, top_cell="...")``, because the top decides every
downstream answer. :doc:`../guide/opening_layout` has the details.

Step 2 -- declare the report
----------------------------

.. testcode::

   from davinci.report import report

   rep = report("first_run.lyrdb", layout, "first run")

.. warning::

   Import the factory as ``from davinci.report import report``. The attribute
   ``davinci.report`` is the compiled function until something imports the
   ``davinci.report`` submodule, after which it is the module -- and the
   compiled function refuses the :class:`davinci.Layout` wrapper you hold.
   The explicit import is unambiguous and accepts either.

Declaring a report is a **statement**, not an argument you thread through
every check: a later :meth:`~davinci.Layer.output` writes into whichever
report was declared last, and raises if none was. The title is what KLayout
shows in the marker browser.

Step 3 -- read the layers, and merge them
-----------------------------------------

.. doctest::

   >>> metal1 = layout.read_layer(8, 0)
   >>> metal1.size                 # rows as the FILE stores them
   5
   >>> metal1 = metal1.merged()
   >>> via = layout.read_layer(19, 0).merged()

A read hands back the stored rows exactly -- overlapping shapes stay separate
rows, duplicates stay duplicates. Merging is your call, made once with
:meth:`~davinci.Layer.merged`, because a read that merged would take the
choice away and every command downstream assumes the caller made it. The
checks want merged input; that is why the deck merges right after reading.

.. note::

   **A layer may be read once per layout.** A second ``read_layer(8, 0)`` on
   the same :class:`~davinci.Layout` raises rather than handing out a second
   handle onto the same arrays. Read each layer once and keep the handle --
   which is how a production deck's layer-definition module works.

Step 4 -- run the checks
------------------------

.. doctest::

   >>> narrow = metal1.width(0.23)
   >>> narrow.lay_type, narrow.size
   ('edge_pair', 1)
   >>> metal1.space(0.23).size
   1
   >>> metal1.enclosing(via, 0.1).size
   6

Every check answers an **edge-pair layer**: one row per violation, holding the
two facing edges. :meth:`~davinci.Layer.width` found the one place the demo
metal narrows to 0.1 um; :meth:`~davinci.Layer.space` found the two bars 0.2
um apart; :meth:`~davinci.Layer.enclosing` found the via whose metal enclosure
is 0.05 um on one side.

That last count is the hierarchy at work. The file stores that via **once**,
in ``CHILD``, and ``CHILD`` is placed six times in ``TOP``, so the check finds
six violations where a reviewer expects six. The layer itself still holds the
stored rows; the flat design would hold more:

.. doctest::

   >>> via.size, via.count()       # stored rows, and rows the flat design would hold
   (2, 12)

The check is computed on the layer's merged region in the top cell's frame,
built once per layer; the run's log names each such flattening in a ``[FLAT]``
line (:doc:`../guide/flattening`).

Step 5 -- write the markers
---------------------------

.. testcode::

   print(metal1.width(0.23).output("M1.1", "Minimum metal1 width: 0.23 um"))
   print(metal1.space(0.23).output("M1.2", "Minimum metal1 space: 0.23 um"))
   print(metal1.enclosing(via, 0.1).output("V1.1", "Minimum metal1 enclosure of via: 0.1 um"))

.. testoutput::

   1
   1
   6

:meth:`~davinci.Layer.output` writes the layer into the declared report and
returns the item count. Its first argument is the rule's stable identifier --
the category name KLayout groups markers under -- and the second is the
description a reviewer reads. An empty result still declares its category,
with zero items, so a clean rule shows up as clean rather than vanishing.

Step 6 -- save
--------------

.. doctest::

   >>> rep.item_count, rep.layer_count, rep.saved
   (8, 3, False)
   >>> rep.save()
   8
   >>> rep.saved
   True

:meth:`~davinci.Report.save` writes the ``.lyrdb`` and returns the total item
count. ``item_count``, ``layer_count`` and ``saved`` are attributes, read
without parentheses.

Look at the result
------------------

Open ``first_run.lyrdb`` in KLayout over ``demo.gds`` (*Tools > Marker
Browser > File > Open*), or from the shell:

.. code-block:: bash

   klayout demo.gds -m first_run.lyrdb

Each ``output`` call is a category in the browser's tree; selecting one lists
its markers and zooms to each. The six ``V1.1`` markers sit on the six
placements of the one stored via; they are written in ``TOP``, each at its
placed position.

To compare the markers geometrically -- against KLayout's own answer, or
against the design -- compare the two reports through KLayout's report
database. ``davinci-lyrdb2layout`` (:doc:`../tools`) turns a report back into
a layout only when its categories are named ``layer_<layer>_<datatype>`` and
its markers are polygons: on this report, whose categories are rule names and
whose markers are edge pairs, it stops with ``report category does not name a
layer`` or ``report holds no markers``. Write the pairs as polygons first
(``metal1.width(0.23).polygons(...)``) into a report declared for that purpose
when the point is to see them as geometry.

Next
----

:doc:`deck_walkthrough` shows how a production deck arranges these six steps
so that hundreds of rules stay reviewable.

.. seealso::

   KLayout's DRC counterpart of this deck is ``input(8, 0)``, ``report(...)``
   and ``Region#width`` / ``Region#space`` / ``Region#enclosing`` with
   ``.output(...)``. Two deliberate differences: KLayout's ``input`` hands back
   a region with merged semantics already applied, while
   :meth:`~davinci.Layout.read_layer` is always the stored rows; and the
   report is declared once against a layout rather than opened per output.
   :doc:`../commands/checks` -- every check and option. :doc:`../guide/checks`
   -- what a check measures, exactly. :doc:`../guide/report` -- everything
   the report can write.
