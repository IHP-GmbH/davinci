.. _tools-tools:

Tools
=====

The installed report-conversion utility, ``davinci-lyrdb2layout``, and the
scripts that fetch and build the benchmark corpus -- what this repository
ships to run from a shell rather than import. (``install.sh`` installs Davinci
only, and ``install_pdk.sh <deck checkout>`` adds one deck: see
:doc:`getting_started/install`.) If you want to look at a report's markers *as geometry* -- in a layout
viewer, or differenced against the design they came from -- the program is
how; if you want to run the benchmarks, the corpus scripts are where the
layouts come from.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   import os
   import subprocess
   import sys

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   tool = os.path.join(os.path.dirname(sys.executable), "davinci-lyrdb2layout")

.. _tools-davinci-lyrdb2layout:

``davinci-lyrdb2layout``
------------------------

**Turns a marker database back into a layout, without holding either
whole.**

.. code-block:: text

   usage: davinci-lyrdb2layout --report <x.lyrdb> --layout <original> --out <res.gds|res.oas>
               [--format gds|oasis] [--layer-offset N] [--cell-prefix S]
               [--jobs N] [--quiet] [--allow-empty]

   SOURCE_DATE_EPOCH=<seconds since the epoch> in the environment pins the GDS
   library timestamp, for byte-reproducible output; OASIS carries none.

.. list-table::
   :header-rows: 1

   * - flag
     -
   * - ``--report``
     - the ``.lyrdb`` to read (required)
   * - ``--layout``
     - the design it was produced from -- supplies the cell tree the report's
       items are attributed to (required)
   * - ``--out``
     - destination (required); ``--format`` wins, otherwise the suffix decides
       (``.oas`` / ``.oasis`` is OASIS), and GDS is the default for a name that
       says nothing
   * - ``--format gds|oasis``
     - the output format, overriding the suffix (``gdsii`` and ``oas`` are
       accepted too)
   * - ``--layer-offset N``
     - added to every output layer number, so markers can be overlaid on the
       original without colliding; **default 10000**, so category
       ``layer_8_1`` lands on layer ``10008/1``; ``0`` writes the original
       numbers
   * - ``--cell-prefix S``
     - prefixed to every cell name, for the same reason; **default
       ``DVRES_``**
   * - ``--jobs N``
     - conversion threads; ``0`` (the default) uses the hardware concurrency
   * - ``--quiet``
     - print nothing on success (the ``IN``/``OUT`` summary lines are omitted)
   * - ``--allow-empty``
     - a report with no items is a success, not an error
   * - ``-h``, ``--help``
     - print the usage to stderr and exit with status 2 -- the usage path, not
       a success

The program exits ``0`` on success, ``2`` on a usage error (``--help``
included), and ``1`` on a conversion error, with one ``ERROR`` line on stderr
saying what went wrong; a malformed numeric option value is parsed before that
handler and can end differently. The engine's own ``[davinci]`` read log also
goes to stderr. A report that names a cell the original layout does not have
(the two are not the same design), or a category that names no layer, fails
before any output is written. A marker value that cannot be read as a polygon
is reported after the output is closed, so the partial file is there to
debug.

.. warning::

   **A category must be named ``layer_<layer>_<datatype>``.** The program
   maps each report category to an output layer by parsing its name, and a
   category named any other way -- a deck's ``M1.1`` -- is refused with
   ``report category does not name a layer``. Write the report you intend to
   convert with layer-named categories, as :meth:`davinci.Report.add_output`
   does by default when no category is given.

.. warning::

   **The converter accepts polygon geometry only.** Edge, edge-pair, box and
   path values are kept by the probe but fail polygon conversion: the run
   writes the file and then fails, naming how many values could not be read as
   a polygon. ``--allow-empty`` does not bypass that; it only permits a report
   with no geometry at all, and the category and cell checks still apply.
   Convert a check's pairs to polygons before writing the report --
   :meth:`~davinci.Layer.polygons` with a small enlargement.

A round trip
^^^^^^^^^^^^

Write a report with two layer-named categories on the demo layout, convert it,
and read the result back with the engine. The program is installed beside the
interpreter in the environment's ``bin/``:

.. testcode::

   import os
   import subprocess
   import sys

   from davinci.report import report

   rep = report("rules.lyrdb", layout, "metal1 rules")
   rep.add_output(metal1, "layer_8_0", "metal1 as read")
   narrow = metal1.merged().width(0.23).polygons(0.001)
   narrow.output("layer_8_1", "min width markers")
   rep.save()

   tool = os.path.join(os.path.dirname(sys.executable), "davinci-lyrdb2layout")
   subprocess.run([tool, "--report", "rules.lyrdb", "--layout", "demo.gds",
                   "--out", "markers.oas", "--quiet"], check=True)

   markers = davinci.Layout("markers.oas")
   print(markers.top_cell, markers.cell_count)
   print(markers.layers)
   print(markers.read_layer(10008, 1).count())

.. testoutput::

   DVRES_TOP 2
   [(10008, 0), (10008, 1)]
   1

The cell tree is the original's -- two cells, the ``CHILD`` placements and its
array intact -- with the default prefix on every name, and the two categories
land on layers ``10008/0`` and ``10008/1``. The one width marker of the demo
layout comes back as one polygon. Without ``--quiet`` the program prints what
it read and what it wrote:

.. code-block:: text

   IN  rules.lyrdb  items=6 markers=6 categories=2 skipped=0 streamed=0.0 MB
   OUT markers.oas  format=oasis polygons=6 instances=3 cells=2 fractured=0 runs=2 jobs=24 dbu=1000

``--layer-offset 0`` keeps the file's own layer numbers, and ``--help`` is the
usage path rather than a success:

.. doctest::

   >>> subprocess.run([tool, "--report", "rules.lyrdb", "--layout", "demo.gds",
   ...                 "--out", "plain.gds", "--layer-offset", "0", "--quiet"],
   ...                check=True).returncode
   0
   >>> davinci.Layout("plain.gds").layers
   [(8, 0), (8, 1)]
   >>> subprocess.run([tool, "--help"], capture_output=True).returncode
   2

Reproducible output
^^^^^^^^^^^^^^^^^^^

**The bytes do not depend on ``--jobs``.** They do, by default, depend on the
clock: a GDS library header (``BGNLIB``) carries a modification and an access
time to the second -- two six-field stamps, 24 payload bytes -- so two
conversions of the same report a second apart differ in those stamps and
nowhere else (the per-cell ``BGNSTR`` stamps are zero). Set ``SOURCE_DATE_EPOCH`` -- the
reproducible-builds convention, a decimal count of seconds since the Unix
epoch, taken as UTC -- and both stamps are cut from that instant instead, which
makes the file byte-reproducible:

.. testcode::

   pinned = dict(os.environ, SOURCE_DATE_EPOCH="0")
   for name in ("a.gds", "b.gds"):
       subprocess.run([tool, "--report", "rules.lyrdb", "--layout", "demo.gds",
                       "--out", name, "--quiet"], env=pinned, check=True)
   with open("a.gds", "rb") as first, open("b.gds", "rb") as second:
       print(first.read() == second.read())

.. testoutput::

   True

A value that is not a plain non-negative integer is ignored and the clock is
used; the writer never refuses a layout over metadata. OASIS output carries no
timestamp and is reproducible as it is.

**Text and float values are skipped, and counted.** A marker may carry values
beside its geometry -- the measurements a density window writes, an antenna
ratio -- as ``text: '...'`` or ``float: v``. They are not shapes: the probe
passes over them, the geometry converts as it would without them, and the
``IN`` line says how many were skipped (``skipped=N``).

Why it matters
^^^^^^^^^^^^^^

A ``.lyrdb`` is the engine's output, and one way to check that output
*geometrically* -- against KLayout, or against the design it came from -- is
to turn it back into a layout and difference the two (other tests compare
geometry, result arrays or report items directly). Where this program is used,
a fault in it reads as a fault in the engine. That is also why it has its own test group
(:ref:`tools-testing-it`).

The design choices behind it are the reader's: the report is **never mapped**.
It is streamed through a fixed window and what survives is a span per marker
-- about 20 bytes -- after which the write seeks back for the markers of one
cell at a time, so the file's pages are not held in the resident set the way
mapping the whole report would hold them. The placements come from
the **original layout**, not from the report: a ``.lyrdb`` ``<ref>`` is a
context rather than a census, so the original is probed for its cell tree and
that tree is reproduced -- same cells, same instances, arrays unexpanded --
with the report's markers as the geometry. Nothing is flattened.

.. note::

   **The format matters.** GDS caps a boundary at 8,190 points, so a marker
   past that is fractured into pieces that tile it -- the area survives, the
   polygon count does not (the ``OUT`` line reports ``fractured=N``). OASIS has
   no such cap and writes every ring whole, which is what a comparison against
   the original wants; the file is smaller too.

.. _tools-getting-it:

Getting it
^^^^^^^^^^

**Installing the package installs the tool.** ``pip install .`` from
``python/`` compiles it and puts it in the environment's ``bin/``, so it is on
``PATH`` with the venv active -- nothing else to run:

.. code-block:: bash

   davinci-lyrdb2layout --help

It is a separate compile, not part of either extension: ``src/tools/`` is not
in an extension's source list and no extension links it. ``setup.py``
hooks ``build_ext`` to compile it, and ships it as a ``data_files`` entry
destined for ``bin/``. It is **not** declared as a ``script``: distutils'
``build_scripts`` calls ``tokenize.open()`` on every entry to look for a
shebang, which reads the file as text and raises on an ELF header.

``DAVINCI_COVERAGE=1`` -- the local coverage build, not run in CI --
instruments the tool too, so a coverage build gets a gcov build of it rather
than an ``-O2`` one (:ref:`building-6-a-coverage-build`).

.. _tools-testing-it:

Testing it
^^^^^^^^^^

The tests in ``testing/tools/`` run the binary the install put in the
environment's ``bin/`` and **build nothing**: the program under test is the
program a user has, from the same ``pip install .`` as the extension beside
it. A missing binary fails the fixture with a message, never a skip.

.. code-block:: bash

   pytest testing/tools          # against the installed binary

Point the tests at a specific binary with ``DAVINCI_LYRDB2LAYOUT``.

.. _tools-building-it-without-installing:

Building it without installing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``python/_toolbuild.py`` holds the source list -- the tool's ``main`` in
``src/tools/`` and the readers and writers it needs from ``src/`` -- and
compiles it with whichever C++ compiler it finds (``$CXX``, then ``g++``, then
``c++``), ``-std=c++20 -fopenmp -O2``, one translation unit per job on every
CPU but one (``default_jobs()``, the same number the
extension builds with; see :ref:`building-every-cpu-but-one`). It is the one
list and every install executes it, so a recipe that rots fails the install.
By hand, into any directory:

.. code-block:: python

   import sys; sys.path.insert(0, "python")
   import _toolbuild
   _toolbuild.build("build-tools")

The binary is rebuilt only when a source or header is newer than it, so a
by-hand build into a kept directory pays for one edit with one compile.
``pip install`` puts its own copy under ``python/build/tools/``, which the
standing ``rm -rf build davinci/_core.cpp davinci/_kernel.cpp`` clears along
with everything else.
A root-level ``build-tools/`` is a hand-built artifact, ignored by git, and
nothing reads it.

.. _tools-corpus-tools:

Corpus tools
------------

These live in ``testing/performance/`` because that is what they feed. The
benchmark corpus stays outside the repository. The small committed example
layout (``examples/example.gds``) and the compressed regression fixtures under
``testing/`` are intentional exceptions. Nothing here runs as part of the tests
or the build; generated test outputs go to the test temporary directory.

.. _tools-download-dataset-py-start-here:

``download_dataset.py`` -- start here
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One entry point for every corpus. Resumable; each corpus is a stage.

.. code-block:: bash

   python3 testing/performance/download_dataset.py <root> --dry-run   # look first
   python3 testing/performance/download_dataset.py <root>             # then fetch
   python3 testing/performance/download_dataset.py <root> --corpus gf180mcu

.. list-table::
   :header-rows: 1

   * - flag
     -
   * - ``<root>``
     - the dataset root to create and populate (required)
   * - ``--corpus``
     - comma-separated: ``gf180mcu``, ``ihp130``, ``photonics``, ``arrays``, or ``all`` (the default)
   * - ``--jobs N``
     - concurrent derivation workers for ``gf180mcu`` (default 2); each holds a whole design in memory
   * - ``--drops``
     - which IHP tapeout drops to fetch; default all seven, ``TO_May2024`` through ``TO_Sep2025``
   * - ``--array SPEC``
     - ``name=<layout>:<layer>/<datatype>``, repeatable -- the array-reference derivations
   * - ``--dry-run``
     - print every source and its licence, fetch nothing

.. tip::

   **Run ``--dry-run`` first.** Several photonics sources carry no licence
   file -- all rights reserved by their authors -- and it prints the licence
   beside each one so that is your decision, taken with the facts, rather
   than one the script makes for you.

It delegates the two corpora that already had working fetchers rather
than reimplementing them: they were written against the real services
and know their quirks -- the mpw-18h1 manifest's uniform slot-001 bug,
the several places a tapeout drop may keep its final GDS.

.. _tools-build-dataset-py-the-gf180mcu-corpus:

``build_dataset.py`` -- the GF180MCU corpus
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   python3 testing/performance/build_dataset.py <root> [--jobs N] [--stages LIST]

Downloads the 40 MPW-0 and 4 MPW-18H1 caravel designs and derives three more
flavours from them: ``mpw0_flat`` (flattened), ``mpw0_fill`` (DRC-legal dummy
fill on all five metals) and ``mpw0_flat_fill`` (both).

.. list-table::
   :header-rows: 1

   * - flag
     -
   * - ``<root>``
     - the dataset root to create and populate
   * - ``--jobs N``
     - concurrent flatten/fill workers (default 2); each holds one design in memory
   * - ``--stages LIST``
     - comma list from ``download``, ``flat``, ``fill``, ``flat_fill`` (the
       default set) plus ``ihp_flat`` and ``photonics_flat``, which flatten
       provided trees and are not run by default
   * - ``--flatten-mem-gb G``
     - address-space cap per flatten worker, in GiB (default 20)
   * - ``--flatten-timeout S``
     - seconds per flatten worker before it is killed (default 3600)

The download stage checks the manifest SHA-1 only for each shuttle's
designated format (``sha_ext`` in ``testing/performance/build_dataset.py``):
MPW-0 OASIS and MPW-18H1 compressed GDS. That script's
``KNOWN_SHA1_MISMATCH`` set lists six MPW-0 designs whose mismatches are
recorded but accepted; other mismatches fail integrity checking. ``.gz``
files are also integrity-checked. The derived stages need the ``klayout`` pip
module; the download stage does not.

.. _tools-download-ihp-layouts-py-the-ihp-tapeout-drops:

``download_ihp_layouts.py`` -- the IHP tapeout drops
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   python3 testing/performance/download_ihp_layouts.py \
       --output-dir <dir> --repo TO_May2024        # one drop
   python3 testing/performance/download_ihp_layouts.py \
       --output-dir <dir> --all                    # all seven

Queries the tree API instead of cloning whole repositories, prefers a design's
``design_data/gds/`` then ``gds/`` then the files directly in ``design_data/``,
expands compressed layouts, and writes one ``TO_<date>_gds`` directory per
drop with a CSV recording the source of every file. ``--repo`` is repeatable
and defaults to ``TO_Sep2025``; ``--dry-run`` lists what would be fetched.
``basilisk``, the largest bench subject, is in ``TO_May2024``. Full detail:
`DOWNLOAD_IHP.md
<https://github.com/mabrains/davinci/blob/main/testing/performance/DOWNLOAD_IHP.md>`_.

.. _tools-gen-mixed-fill-py-the-dummy-fill-derivation:

``gen_mixed_fill.py`` -- the dummy-fill derivation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Called by ``build_dataset.py``'s ``fill`` stage; runnable on its own. Takes a
hierarchical layout and adds *legal* fill: per fill spec a dedicated
``FILL_L<layer>D<dt>`` cell holding one fill box is created and placed
directly under the top cell at every legal grid site, so the design gains a
large population of top-level fill instances beside the original hierarchy --
the case where a distance check spans a repeated cell and a context that
differs per instance. The ``fill`` stage uses it to place 1 µm boxes at 2 µm
pitch on metal1..5, honouring the GF180 DM rules -- 2 µm keep-out to circuit
metal, 6 µm to fuse and marker layers, nothing inside ``ndmy``.

.. list-table::
   :header-rows: 1

   * - flag
     -
   * - ``--in FILE``
     - the hierarchical OASIS or GDS input (required)
   * - ``--out FILE``
     - the output layout (required)
   * - ``--fill LAYER SRC_DT OUT_DT SPACE_UM``
     - a fill spec, repeatable: keep ``SPACE_UM`` clear of ``LAYER/SRC_DT`` and write the boxes to ``LAYER/OUT_DT``
   * - ``--avoid LAYER DT DIST_UM``
     - a global keep-out, repeatable: no fill within ``DIST_UM`` of ``LAYER/DT``
   * - ``--gap-um G``
     - minimum fill-to-fill gap; default twice each spec's ``SPACE_UM``
   * - ``--size-um S``
     - the fill box edge (default 1.0)
   * - ``--pitch-um P``
     - the fill grid pitch; default size plus gap
   * - ``--fill-layer``, ``--fill-datatype``, ``--min-space-um``
     - the single-layer legacy spelling of one ``--fill`` spec (defaults 34, 0, 0.23)

.. _tools-manifests:

``manifests/``
^^^^^^^^^^^^^^

Committed, and deliberately: they are the **definition** of the corpus, a few
hundred kilobytes for the many gigabytes of layouts they name.

.. list-table::
   :header-rows: 1

   * - file
     -
   * - ``manifest-gfmpw-0.csv``
     - MPW-0 slot, project, ID and SHA-1
   * - ``manifest-gfmpw-18h1.csv``
     - the same for MPW-18H1
   * - ``photonics.csv``
     - 4,290 files across 53 sources, each with its source URL and licence

.. _tools-what-is-not-here:

What is *not* here
------------------

The tree contains benchmark subjects and test harnesses (for example
``examples/photonics/`` and ``testing/performance/``), but the batch
orchestration used for the published measurements is not shipped here. It is
not needed to build, test or use the engine, and nothing in the repository
depends on it.

.. seealso::

   :doc:`commands/output` and :doc:`guide/report`
      Writing the ``.lyrdb`` the program converts; the report's categories,
      the ``notes=`` text values and :meth:`davinci.Report.add_output`.
   :doc:`building`
      How the program is compiled and installed with the package.
   :doc:`internals/writer`
      The ``.lyrdb`` writer and the layout writers, for contributors.
   KLayout
      The marker database is KLayout's own report format; its
      ``ReportDatabase`` reads what this program reads, and its layout
      viewer opens both the ``.lyrdb`` and the converted layout.
