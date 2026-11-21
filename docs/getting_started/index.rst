Getting started
===============

Three short tutorials take a new checkout from nothing to a working rule deck:
install the engine and prove the import, run one complete rule set on a small
layout and open the result in KLayout, then see how a production deck arranges
the same calls so a thousand rules stay reviewable. Every code example in the
tutorials runs as written against a two-cell demonstration layout; the counts
it prints are the counts the engine produces. The examples are doctests, run
with ``sphinx-build -b doctest`` from a directory holding the fixture layouts
(``demo.gds``, ``demo.oas``, ``flat.gds``, ``merge.gds``). The repository does
not ship them; ``docs/fixtures/make_doc_fixtures.py`` writes all four (it needs
the ``klayout`` wheel, ``pip install klayout==0.30.9``):

.. code-block:: bash

   python docs/fixtures/make_doc_fixtures.py ~/dvdocs    # then run the examples from ~/dvdocs

Read them in order if davinci is new to you. If you already know KLayout's DRC
language, :doc:`first_run` is enough to start writing rules -- the command
names are KLayout's, and :doc:`../commands/index` lists the commands with
what each answers.

.. toctree::
   :maxdepth: 1

   install
   first_run
   deck_walkthrough

.. seealso::

   :doc:`../guide/index` explains the model behind the commands -- what a
   layer is, why nothing is merged until you ask, how a hierarchical design is
   checked without flattening it. :doc:`../building` is the complete build
   reference, including the package alone, the GPU and a local coverage
   build.
