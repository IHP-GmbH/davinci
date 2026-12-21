# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""The user documentation's Python examples run as written, or at least parse.

WHAT IS COLLECTED. Every fenced ```python block of ``README.md`` and
``docs/USAGE.md``, and every ``.. code-block:: python`` of
``docs/getting_started/*.rst`` and ``docs/guide/*.rst``. A block is named by
its file and its number in that file, counted from the top (``("README.md",
2)`` is the README's second Python block).

HOW EACH IS CHECKED, by its entry in :data:`BLOCKS`:

* ``RUN`` -- a complete example. It runs in this process, on the session's
  device and route, from a folder holding the documentation's fixtures
  (``docs/fixtures/make_doc_fixtures.py`` writes ``demo.gds``, ``demo.oas``,
  ``flat.gds`` and ``merge.gds``; ``examples/example.gds`` is copied beside
  them). A block that continues earlier blocks of its page -- it uses a
  name they define, as a reader following the page does -- lists them in
  its entry's third field, and they run first in the same namespace. The
  settings, the current report and the machine-probe cache are put back
  after each block.
* ``INPUTS`` -- a ``docs/USAGE.md`` block that opens with ``# inputs:
  name, ...``, the page's way of saying what the reader brings. It runs as
  ``RUN`` does, with each named input bound first to an object of the same
  kind built from ``demo.gds`` (:data:`STAND_INS`: a layout, a polygon
  layer, an edge layer, a report, ...). It shows the calls exist and accept
  such inputs; it does not check the page's numbers, which come from the
  reader's own design.
* ``GPU`` -- a complete example that asks for the GPU. It carries the
  ``gpu`` marker, so a cpu run deselects it (never a skip) and a
  ``--device=gpu`` run runs it as ``RUN`` does.
* ``COMPILE`` -- a fragment that cannot run alone: it names a layer the
  text around it defined, a placeholder file, or a chip. It is compiled.

:func:`test_every_block_is_classified` fails on a block with no entry and on
an entry with no block, so a new example is classified before it lands, and
a block that moved is looked at again.

The pages' ``.. doctest::`` and ``.. testcode::`` examples print the
engine's answers; :func:`test_page_doctests` runs them with Sphinx's doctest
builder from the fixture folder, as ``docs/conf.py`` describes.
"""
import copy
import pathlib
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

import davinci
from davinci.settings import Settings


ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

#: The files whose Python blocks are collected, relative to the repository.
MARKDOWN = ("README.md", "docs/USAGE.md")
RST_DIRS = ("docs/getting_started", "docs/guide")

RUN = "run"
INPUTS = "inputs"
GPU = "gpu"
COMPILE = "compile"

#: What an ``# inputs:`` name of USAGE.md is bound to for an INPUTS block:
#: ``name -> (layers read, build)``. ``build(layout, layers, folder)`` makes
#: the object from the opened ``demo.gds`` and its layers read once each
#: (``{8: metal, 19: via, 30: poly, 31: nwell}``); only the layers a block's
#: inputs name are read, so a block may still read the others itself.
STAND_INS = {
    "davinci": ((), lambda lay, ly, folder: davinci),
    "layout": ((), lambda lay, ly, folder: lay),
    "layer": ((8,), lambda lay, ly, folder: ly[8]),
    "a": ((8,), lambda lay, ly, folder: ly[8]),
    "polys": ((8,), lambda lay, ly, folder: ly[8]),
    "p": ((8,), lambda lay, ly, folder: ly[8]),
    "part": ((8,), lambda lay, ly, folder: ly[8]),
    "metal": ((8,), lambda lay, ly, folder: ly[8]),
    "m1": ((8,), lambda lay, ly, folder: ly[8].merged()),
    "b": ((30,), lambda lay, ly, folder: ly[30]),
    "m2": ((30,), lambda lay, ly, folder: ly[30]),
    "gate": ((30,), lambda lay, ly, folder: ly[30]),
    "via": ((19,), lambda lay, ly, folder: ly[19].merged()),
    "contact": ((19,), lambda lay, ly, folder: ly[19].merged()),
    "blocked": ((31,), lambda lay, ly, folder: ly[31]),
    "whole": ((31,), lambda lay, ly, folder: ly[31]),
    "chip": ((31,), lambda lay, ly, folder: ly[31]),
    "edges": ((8,), lambda lay, ly, folder: ly[8].to_edges()),
    "f": ((30,), lambda lay, ly, folder: ly[30].to_edges()),
    "other_edges": ((30,), lambda lay, ly, folder: ly[30].to_edges()),
    "variant_id": ((), lambda lay, ly, folder: 0),
    "rows": ((), lambda lay, ly, folder: [0, 1]),
    "rep": ((), lambda lay, ly, folder: _stand_in_report(lay, folder)),
}

#: Every Python block: ``(file, n) -> (how, why[, continues[, inputs]])``.
#: ``why`` says what a block needs or why it is COMPILE only; ``continues``
#: lists earlier blocks of the page run first in the same namespace;
#: ``inputs`` adds stand-in names to an INPUTS block's own ``# inputs:``.
BLOCKS = {
    ("README.md", 1): (RUN, "the first deck, on example.gds"),
    ("README.md", 2): (RUN, "settings only"),
    ("docs/USAGE.md", 1): (RUN, "opens example.gds"),
    ("docs/USAGE.md", 2): (INPUTS, "layout attributes"),
    ("docs/USAGE.md", 3): (COMPILE, "design.gds with several top cells is a placeholder"),
    ("docs/USAGE.md", 4): (INPUTS, "derived structures"),
    ("docs/USAGE.md", 5): (COMPILE, "cell numbers of a larger layout"),
    ("docs/USAGE.md", 6): (INPUTS, "placement tables"),
    ("docs/USAGE.md", 7): (INPUTS, "read_layer"),
    ("docs/USAGE.md", 8): (INPUTS, "layer accessors"),
    ("docs/USAGE.md", 9): (INPUTS, "layer accessors"),
    ("docs/USAGE.md", 10): (INPUTS, "layer accessors"),
    ("docs/USAGE.md", 11): (INPUTS, "variants"),
    ("docs/USAGE.md", 12): (INPUTS, "bboxes"),
    ("docs/USAGE.md", 13): (INPUTS, "subsets"),
    ("docs/USAGE.md", 14): (INPUTS, "area and box"),
    ("docs/USAGE.md", 15): (INPUTS, "booleans and edges"),
    ("docs/USAGE.md", 16): (INPUTS, "sizing"),
    ("docs/USAGE.md", 17): (COMPILE, "needs a net-carrying layer of a real deck"),
    ("docs/USAGE.md", 18): (INPUTS, "a derivation with a report"),
    ("docs/USAGE.md", 19): (INPUTS, "relations"),
    ("docs/USAGE.md", 20): (INPUTS, "relations"),
    ("docs/USAGE.md", 21): (INPUTS, "filters"),
    ("docs/USAGE.md", 22): (INPUTS, "edge selections"),
    ("docs/USAGE.md", 23): (INPUTS, "edge filters"),
    ("docs/USAGE.md", 24): (INPUTS, "corner filters"),
    ("docs/USAGE.md", 25): (INPUTS, "edge parts"),
    ("docs/USAGE.md", 26): (INPUTS, "edge pairs"),
    ("docs/USAGE.md", 27): (INPUTS, "transforms"),
    ("docs/USAGE.md", 28): (INPUTS, "distance checks"),
    ("docs/USAGE.md", 29): (INPUTS, "enclosure checks"),
    ("docs/USAGE.md", 30): (INPUTS, "check options"),
    ("docs/USAGE.md", 31): (INPUTS, "drc expressions"),
    ("docs/USAGE.md", 32): (COMPILE, "a process stack's named layers: poly, metal2, nwell2, diode, ..."),
    ("docs/USAGE.md", 33): (INPUTS, "interactions"),
    ("docs/USAGE.md", 34): (INPUTS, "interaction groups"),
    ("docs/USAGE.md", 35): (COMPILE, "group numbers of a larger layout"),
    ("docs/USAGE.md", 36): (INPUTS, "flatten"),
    ("docs/USAGE.md", 37): (INPUTS, "multiplicity"),
    ("docs/USAGE.md", 38): (INPUTS, "flatness"),
    ("docs/USAGE.md", 39): (INPUTS, "joins"),
    ("docs/USAGE.md", 40): (COMPILE, "as_flat refuses on demo.gds's deep layer"),
    ("docs/USAGE.md", 41): (INPUTS, "report"),
    ("docs/USAGE.md", 42): (COMPILE, "row numbers of a larger layer"),
    ("docs/USAGE.md", 43): (INPUTS, "report of a derivation", (), ("rep",)),
    ("docs/USAGE.md", 44): (INPUTS, "report output"),
    ("docs/USAGE.md", 45): (COMPILE, "ragged arrays named in the text"),
    ("docs/USAGE.md", 46): (INPUTS, "report save"),
    ("docs/USAGE.md", 47): (INPUTS, "write_oasis"),
    ("docs/USAGE.md", 48): (INPUTS, "labels"),
    ("docs/USAGE.md", 49): (INPUTS, "labels"),
    ("docs/USAGE.md", 50): (INPUTS, "properties"),
    ("docs/USAGE.md", 51): (INPUTS, "antenna"),
    ("docs/USAGE.md", 52): (COMPILE, "/fast/scratch is a placeholder folder"),
    ("docs/USAGE.md", 53): (INPUTS, "settings only", (), ("davinci",)),
    ("docs/USAGE.md", 54): (COMPILE, "a sample run_setup() answer, not code"),
    ("docs/USAGE.md", 55): (INPUTS, "a read layer's forget()"),
    ("docs/USAGE.md", 56): (COMPILE, "row numbers of a larger layer"),
    ("docs/USAGE.md", 57): (RUN, "logging"),
    ("docs/guide/building_geometry.rst", 1): (COMPILE, "a syntax summary over named layers"),
    ("docs/guide/building_geometry.rst", 2): (COMPILE, "a deck fragment over its net layers"),
    ("docs/guide/checks.rst", 1): (RUN, "distance checks on demo.gds"),
    ("docs/guide/checks.rst", 2): (INPUTS, "enclosure", (), ("via", "m1", "contact")),
    ("docs/guide/checks.rst", 3): (COMPILE, "continues the text: m1 and both"),
    ("docs/guide/checks.rst", 4): (INPUTS, "interaction tables", (), ("layer",)),
    ("docs/guide/checks.rst", 5): (COMPILE, "a process stack's named layers"),
    ("docs/guide/flattening.rst", 1): (INPUTS, "merged", (), ("layer",)),
    ("docs/guide/flattening.rst", 2): (INPUTS, "raw edges", (), ("a",)),
    ("docs/guide/flattening.rst", 3): (COMPILE, "as_flat refuses on demo.gds's deep layer"),
    ("docs/guide/hardware.rst", 1): (GPU, "a GPU run on demo.gds"),
    ("docs/guide/hardware.rst", 2): (RUN, "the lane's report; CPU too"),
    ("docs/guide/hardware.rst", 3): (RUN, "log_summary on demo.gds"),
    ("docs/guide/hardware.rst", 4): (GPU, "the GPU device choice"),
    ("docs/guide/hardware.rst", 5): (RUN, "the machine probe"),
    ("docs/guide/hardware.rst", 6): (RUN, "the run plan"),
    ("docs/guide/hierarchical_merge.rst", 1): (INPUTS, "group merge", (), ("layer",)),
    ("docs/guide/hierarchical_merge.rst", 2): (COMPILE, "group numbers of a larger layout"),
    ("docs/guide/interaction_groups.rst", 1): (INPUTS, "groups", (), ("layer",)),
    ("docs/guide/logging.rst", 1): (RUN, "logging"),
    ("docs/guide/logging.rst", 2): (RUN, "log_summary on demo.gds"),
    ("docs/guide/opening_layout.rst", 1): (COMPILE, "design.gds with several top cells is a placeholder"),
    ("docs/guide/report.rst", 1): (COMPILE, "ragged arrays named in the text"),
    ("docs/guide/selecting_rows.rst", 1): (INPUTS, "relations", (), ("layout",)),
    ("docs/guide/selecting_rows.rst", 2): (RUN, "continues block 1", (1,)),
    ("docs/guide/selecting_rows.rst", 3): (RUN, "continues block 1", (1,)),
    ("docs/guide/selecting_rows.rst", 4): (RUN, "continues block 1", (1,)),
    ("docs/guide/selecting_rows.rst", 5): (RUN, "continues blocks 1 and 4", (1, 4)),
    ("docs/guide/selecting_rows.rst", 6): (RUN, "continues block 1", (1,)),
    ("docs/guide/selecting_rows.rst", 7): (RUN, "continues block 1", (1,)),
    ("docs/guide/selecting_rows.rst", 8): (RUN, "continues blocks 1 and 7", (1, 7)),
    ("docs/guide/settings.rst", 1): (COMPILE, "/fast/scratch is a placeholder folder"),
    ("docs/guide/settings.rst", 2): (RUN, "run_setup"),
}


def _markdown_blocks(text):
    """The ```python blocks of a Markdown text.

    Parameters
    ----------
    text : str
        The file's text.

    Returns
    -------
    list of tuple
        ``(line, code)``: the 1-based line of the opening fence and the
        block's code, dedented.
    """
    lines = text.splitlines()
    found = []
    opened = None
    for number, line in enumerate(lines, 1):
        if opened is None and re.fullmatch(r"\s*```python\s*", line):
            opened = number
        elif opened is not None and re.fullmatch(r"\s*```\s*", line):
            found.append((opened, textwrap.dedent("\n".join(lines[opened:number - 1]))))
            opened = None
    return found


def _rst_blocks(text):
    """The ``.. code-block:: python`` blocks of a reStructuredText text.

    Parameters
    ----------
    text : str
        The file's text.

    Returns
    -------
    list of tuple
        ``(line, code)``: the 1-based line of the directive and its body,
        dedented, without the directive's options.
    """
    lines = text.splitlines()
    found = []
    for number, line in enumerate(lines, 1):
        directive = re.fullmatch(r"(\s*)\.\. code-block:: python\s*", line)
        if directive is None:
            continue
        indent = len(directive.group(1))
        body = []
        for inner in lines[number:]:
            if inner.strip() and len(inner) - len(inner.lstrip()) <= indent:
                break
            body.append(inner)
        body = [b for b in body if not re.fullmatch(r"\s*:[\w-]+:.*", b)]
        found.append((number, textwrap.dedent("\n".join(body)).strip("\n")))
    return found


def collect_blocks():
    """Every Python block of the collected files.

    Returns
    -------
    dict
        ``(file, n) -> (line, code)``, ``file`` relative to the repository
        and ``n`` counted from 1 in each file.
    """
    files = [ROOT / name for name in MARKDOWN]
    for folder in RST_DIRS:
        files.extend(sorted((ROOT / folder).glob("*.rst")))
    blocks = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        found = _markdown_blocks(text) if path.suffix == ".md" else _rst_blocks(text)
        name = path.relative_to(ROOT).as_posix()
        for n, block in enumerate(found, 1):
            blocks[(name, n)] = block
    return blocks


FOUND = collect_blocks()


def _params(how):
    """The pytest parameters of the blocks classified ``how``.

    Parameters
    ----------
    how : str
        RUN, GPU or COMPILE.

    Returns
    -------
    list
        One ``pytest.param`` per block, named ``file:line``; GPU blocks
        carry the ``gpu`` marker.
    """
    marks = (pytest.mark.gpu,) if how == GPU else ()
    return [pytest.param(key, id=f"{key[0]}:{FOUND[key][0]}", marks=marks)
            for key, (kind, *_why) in sorted(BLOCKS.items())
            if kind == how and key in FOUND]


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory):
    """A folder holding the layouts the examples open.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Makes the folder.

    Returns
    -------
    pathlib.Path
        The folder: the four documentation fixtures and ``example.gds``.
    """
    folder = tmp_path_factory.mktemp("docs_examples")
    subprocess.run([sys.executable, str(DOCS / "fixtures" / "make_doc_fixtures.py"),
                    str(folder)], check=True, capture_output=True)
    shutil.copy(ROOT / "examples" / "example.gds", folder / "example.gds")
    return folder


@pytest.fixture
def example_run(fixture_dir, monkeypatch, tmp_path):
    """Run one block in the fixture folder and put the process back after.

    Parameters
    ----------
    fixture_dir : pathlib.Path
        The working folder.
    monkeypatch : pytest.MonkeyPatch
        Restores every setting, the current report, the folder and the
        machine-probe cache variable when the test ends.
    tmp_path : pathlib.Path
        The machine probe's cache for this block.

    Yields
    ------
    callable
        ``run(key)`` executes block ``key`` in a fresh namespace.
    """
    import importlib
    import logging

    # Every setting is saved (containers as copies: the findings policies live
    # in a list that a setter changes in place) and put back after the block,
    # containers in place -- and then pushed to the engine, which keeps its
    # own copy of some of them (settings._push). Without the push an example that sets, say,
    # on_degenerate_ring = "error" leaks into the tests that run after it in
    # the same worker.
    saved = {slot: copy.copy(getattr(davinci.settings, slot)) for slot in Settings.__slots__}
    # The documentation describes the C++ route, the engine's one route,
    # and every example runs on it; a form the route does not answer is
    # refused by the command's interface in the command's words, which is
    # what the text states.
    monkeypatch.setattr(importlib.import_module("davinci.report"), "_current_report", None)
    logger = logging.getLogger("davinci")
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setenv("DAVINCI_MACHINE_CACHE", str(tmp_path / "machine"))
    monkeypatch.chdir(fixture_dir)

    def run(key):
        """Execute one block, after the earlier blocks it continues.

        Parameters
        ----------
        key : tuple
            ``(file, n)``.
        """
        chain = [(key[0], n) for n in (*_field(key, 2), key[1])]
        names = sorted({name for link in chain for name in _inputs(link)})
        namespace = {"__name__": "__docs_example__", **_stand_ins(names, tmp_path)}
        for link in chain:
            line, code = FOUND[link]
            exec(compile(code, f"{link[0]}:{line}", "exec"), namespace)

    yield run
    for slot, value in saved.items():
        live = getattr(davinci.settings, slot)
        # A container is put back IN PLACE: other code may hold the live
        # object (the findings policies' list), so replacing it would leave
        # that holder with the block's values.
        if isinstance(live, list) and isinstance(value, list):
            live[:] = value
        elif isinstance(live, (dict, set)) and type(live) is type(value):
            live.clear()
            live.update(value)
        else:
            setattr(davinci.settings, slot, value)
    davinci.settings._push()


def _field(key, index):
    """An optional field of block ``key``'s BLOCKS entry.

    Parameters
    ----------
    key : tuple
        ``(file, n)``.
    index : int
        2: the earlier blocks of the same page it continues (block
        numbers, run first in the same namespace); 3: the input names it
        takes beyond its own ``# inputs:`` line.

    Returns
    -------
    tuple
        The field, empty when the entry has none.
    """
    entry = BLOCKS[key]
    return tuple(entry[index]) if len(entry) > index else ()


def _inputs(key):
    """The input names an INPUTS block takes.

    Parameters
    ----------
    key : tuple
        ``(file, n)``.

    Returns
    -------
    tuple of str
        The names of its ``# inputs:`` line (a parenthesised remark after
        a name dropped) and its entry's fourth field; empty for any other
        kind.
    """
    if BLOCKS[key][0] != INPUTS:
        return ()
    first = FOUND[key][1].lstrip().splitlines()[0]
    declared = re.match(r"#\s*inputs:\s*(.*)", first)
    names = []
    if declared:
        names = [word.strip() for word in
                 re.sub(r"\(.*?\)", "", declared.group(1)).split(",")]
    return tuple(n for n in names if n) + _field(key, 3)


def _stand_ins(names, folder):
    """Bind input names to objects built from ``demo.gds``.

    Parameters
    ----------
    names : list of str
        Names from :data:`STAND_INS`.
    folder : pathlib.Path
        Where a stand-in report is written.

    Returns
    -------
    dict
        ``name -> object``, plus ``davinci`` itself (the page imports it
        once, at its top); empty when ``names`` is.
    """
    if not names:
        return {}
    layout = davinci.Layout("demo.gds")
    numbers = sorted({n for name in names for n in STAND_INS[name][0]})
    layers = {n: layout.read_layer(n, 0) for n in numbers}
    bound = {name: STAND_INS[name][1](layout, layers, folder) for name in names}
    return {"davinci": davinci, **bound}


def _stand_in_report(layout, folder):
    """A report a stand-in ``rep`` writes into.

    Parameters
    ----------
    layout : davinci.Layout
        The layout it describes.
    folder : pathlib.Path
        Where it is written.

    Returns
    -------
    davinci.Report
        The declared report.
    """
    from davinci.report import report

    return report(str(folder / "stand_in.lyrdb"), layout, "stand-in")


def test_every_block_is_classified():
    """Each Python block has an entry in BLOCKS, and each entry a block."""
    unclassified = sorted(set(FOUND) - set(BLOCKS))
    stale = sorted(set(BLOCKS) - set(FOUND))
    assert not unclassified, (
        "classify these documentation blocks in BLOCKS (RUN / GPU / COMPILE): "
        + ", ".join(f"{k[0]}:{FOUND[k][0]} (#{k[1]})" for k in unclassified))
    assert not stale, f"BLOCKS entries with no block: {stale}"


@pytest.mark.parametrize("key", _params(COMPILE))
def test_fragment_compiles(key):
    """A fragment that cannot run alone is still valid Python.

    Parameters
    ----------
    key : tuple
        ``(file, n)``.
    """
    line, code = FOUND[key]
    compile(code, f"{key[0]}:{line}", "exec")


@pytest.mark.parametrize("key", _params(RUN))
def test_example_runs(key, example_run):
    """A complete example runs as written on the CPU.

    Parameters
    ----------
    key : tuple
        ``(file, n)``.
    example_run : callable
        Runs it.
    """
    example_run(key)


@pytest.mark.parametrize("key", _params(INPUTS))
def test_example_runs_on_stand_ins(key, example_run):
    """A USAGE block runs with its declared inputs built from demo.gds.

    Parameters
    ----------
    key : tuple
        ``(file, n)``.
    example_run : callable
        Runs it.
    """
    example_run(key)


def test_stand_ins_cover_the_inputs():
    """Every input an INPUTS block names has a stand-in."""
    missing = sorted({(key, name) for key in BLOCKS if key in FOUND
                      for name in _inputs(key) if name not in STAND_INS})
    assert not missing, f"no stand-in for: {missing}"


@pytest.mark.parametrize("key", _params(GPU))
def test_gpu_example_runs(key, example_run):
    """A GPU example runs as written (``--device=gpu`` runs only).

    Parameters
    ----------
    key : tuple
        ``(file, n)``.
    example_run : callable
        Runs it.
    """
    example_run(key)


#: The pages whose doctest and testcode examples :func:`test_page_doctests`
#: runs, relative to ``docs/``.
DOCTEST_PAGES = tuple(
    sorted(p.relative_to(DOCS).as_posix()
           for folder in RST_DIRS
           for p in (ROOT / folder).glob("*.rst")))


def test_page_doctests(fixture_dir, tmp_path):
    """The guide's and the tutorial's doctests print what the engine prints.

    Parameters
    ----------
    fixture_dir : pathlib.Path
        The folder the doctests open their layouts from.
    tmp_path : pathlib.Path
        Sphinx's output and doctree folders.
    """
    pages = [str(DOCS / page) for page in DOCTEST_PAGES]
    done = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", "doctest", "-q",
         "-d", str(tmp_path / "doctrees"), str(DOCS), str(tmp_path / "out"), *pages],
        cwd=fixture_dir, capture_output=True, text=True, check=False)
    summary = (tmp_path / "out" / "output.txt")
    text = summary.read_text(encoding="utf-8") if summary.is_file() else ""
    assert done.returncode == 0, text[-4000:] or done.stderr[-4000:]
    assert re.search(r"^\s*0 failures in tests", text, re.M), text[-4000:]
