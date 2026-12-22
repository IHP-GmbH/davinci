Davinci documentation
=====================

Davinci is a vectorized, hierarchy-aware design-rule checking engine for large
GDSII and OASIS layouts. A deck is ordinary Python; its command surface follows
KLayout's DRC language closely enough that a rule ports line by line; and its
marker database opens in KLayout. Under the surface, C++ reads the layout and
holds the hierarchy. The commands are answered in C++ as well -- the geometry
core in the second extension, ``davinci._kernel`` (the C++ route,
:doc:`internals/cpp_route`); on a GPU run that route sends the work a GPU
does faster to its OpenCL lane (:doc:`guide/hardware`). Geometry stays in integer coordinates from the
file to the marker; a float is used only where it was measured to be
necessary, and rounded once.

The mental model is deliberately small. A :class:`davinci.Layout` opens the
design. :meth:`~davinci.Layout.read_layer` hands back a :class:`davinci.Layer`
-- *a layer is its arrays*: one ragged vertex stream and a few per-row columns,
as NumPy views onto the engine's own buffers. Geometry commands such as
``sized`` return layers that compose; a check returns a layer of edge pairs.
Measurements such as ``area()`` and ``count()`` return values, split commands
return tuples of layers, and :meth:`~davinci.Layer.output` writes to a
:class:`davinci.Report`. A
polygon is stored once, in its own cell, however many times that cell is
placed; commands run on the stored rows wherever they can. Instrumented
region and cached host-view builds emit ``[FLAT]`` lines naming the layer,
command and reason; direct polygon and property projections are not counted
(``DAVINCI_FLAT_LOG``, :doc:`guide/settings`).

.. code-block:: python

   import davinci
   from davinci.report import report

   layout = davinci.Layout("example.gds")
   rep = report("drc.lyrdb", layout, "metal1 rules")

   metal1 = layout.read_layer(8, 0).merged()
   metal1.width(0.23).output("M1.1", "min metal1 width 0.23 um")
   metal1.space(0.23).output("M1.2", "min metal1 space 0.23 um")

   rep.save()

``example.gds`` is in the repository's ``examples/`` folder, beside
``quick_start.py``, the five-rule version of this deck; run either from that
folder.

Install
-------

Clone the repository and run ``install.sh``. It shows what it found on the
machine, asks how to install -- everything in a conda-forge environment, the
distribution's packages with ``sudo``, or those packages as commands you run --
and builds the engine for this machine's CPU. A rule deck (IHP SG13G2 or
GF180MCU) then installs into the same environment with pip, from its git tag
(``install_pdk.sh`` does the same from a deck checkout):

.. code-block:: bash

   git clone https://github.com/IHP-GmbH/davinci.git && cd davinci
   ./install.sh
   source ~/davinci/activate       # ~/davinci-env/activate if you cloned into ~/davinci
   python3 -m pip install "davinci-drc-ihp @ git+https://github.com/IHP-GmbH/davinci_IHP_PDK@v1.4.0"

The separate ``davinci_IHP_PDK`` repository is temporary: the deck will soon be part of
`IHP-Open-PDK <https://github.com/IHP-GmbH/IHP-Open-PDK>`_, next to the KLayout and Magic decks.

``docs/INSTALLING.md`` in the repository is the installer's guide (the three
ways, saved answers, the decks). For development,
:doc:`getting_started/install` builds an environment with the test tools, and
:doc:`building` is the full account, including the one rule that has cost the
most time -- clean the build tree before every rebuild.

Where to start
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - you are
     - read
   * - new to the engine
     - :doc:`getting_started/first_run` -- one complete rule run on a small
       layout, then :doc:`getting_started/deck_walkthrough` for how a
       production deck is organised.
   * - porting or writing a deck
     - :repo:`docs/NEW_DECK.md` -- a deck for a new PDK, step by step, from a
       template; :doc:`commands/index` -- one page per command family, its options,
       the KLayout counterpart named; :doc:`commands/deep_and_flat` for
       where a command runs on a hierarchical design.
   * - trying to understand an answer
     - :doc:`guide/index` -- the model behind the commands: the columns,
       merged semantics, selections, the interaction map, the merge, the
       report.
   * - sizing a run
     - :doc:`tuning/index` for threads, memory ceilings and headroom;
       :doc:`execution/index` for when work happens.
   * - looking up a signature
     - :doc:`api/index` -- the public names, generated from the engine's
       own docstrings.
   * - changing the engine
     - :doc:`internals/index`, :doc:`building` and :doc:`tools`.

.. note::

   The repository also carries Markdown guides beside this site
   (``docs/USAGE.md``, ``docs/SYNTAX.md``, ``docs/BUILDING.md``,
   ``docs/TOOLS.md``, ``docs/INSTALLING.md``) and :repo:`docs/NEW_DECK.md`, which
   exists only there. The others are the short form of the
   same material; this site is the fuller text, with runnable examples and the
   generated API reference, and where the two differ in detail the site is the
   one kept current. ``docs/RESULTS.md`` holds the measured results against
   KLayout.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting_started/index

.. toctree::
   :maxdepth: 2
   :caption: User guide

   guide/index
   commands/index
   execution/index
   tuning/index

.. toctree::
   :maxdepth: 2
   :caption: Reference and development

   api/index
   building
   tools
   internals/index
   glossary
   changelog

Partnership
-----------

Davinci was developed in a partnership between
`IHP <https://www.ihp-microelectronics.com>`__ and `Mabrains <https://mabrains.com>`__,
with funding from IHP. Its authors, the Davinci Authors, are listed in the
repository's ``AUTHORS.md``.

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
