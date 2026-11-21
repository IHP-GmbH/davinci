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
"""``in`` -- the flat command matrix: the identity select.

WHAT THIS FILE IS. The unit suite holds one file per implemented
flat command, each of them the COMMITTED ANSWER for that command --
klayout 0.30.9's, replayed in both containers over small generated
structures. ``with_area`` set the shape, ``covering``
followed it, and this is the third entry.

ONE SIGNATURE, WHICH IS THE WHOLE MATRIX. ``in`` owns a single row of
the command matrix -- ``a.in_(b)``, polygon to polygon, no connectivity
-- so unlike its two siblings there is no second arity to assert. The
variation that had to be covered is not in the SIGNATURE but in the
SPELLING of a ring: the same value written from a different start
vertex, with a redundant collinear midpoint, with a repeated vertex,
as a RECTANGLE record rather than a polygon, wound the other way. Those
are the axes the committed oracle carries.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION.
Twenty-one cases and their twenty-five answers are committed at
``davinci/testing/unit/data/in/klayout_0_30_9.json`` -- the geometry
that was put in front of klayout 0.30.9 and the row set that came back,
counted out of the stored report. That run is not repeatable within this
campaign and its log lives outside any repository, so the fixture is the
only durable form the measurement has. Replaying it turns each ruling
into a regression instead of a claim in a document: the canon is
ROTATED and not STORED (a rolled ring is the same value), there is NO
reduction stage upstream of the coarse key (a collinear midpoint makes
a DIFFERENT value), the bbox is a filter and never the key, output
multiplicity follows the SUBJECT alone, an empty operand answers empty
rather than raising, identity is decided by VALUE and not by object or
layer id, and the predicate is ring identity rather than a region
compare.

ONE DECLARED DIVERGENCE, AND IT IS PINNED HERE RATHER THAN IN THE
FIXTURE. On ``c4_repeated`` -- a box written with one repeated vertex --
klayout answers ``2`` and davinci answers ``4``, in BOTH containers and
in BOTH klayout versions. It is a READER difference and not a kernel
one: davinci's reader drops the repeat at load, so the kernel never sees
the spelling klayout compares on, and given the unreduced rings the
kernel returns klayout's answer exactly. The fixture cannot carry the
pair, because it was committed BEFORE the run that measured c4 -- so
unlike ``covering``, whose fixture holds both ``n`` and ``klayout_n``,
this file carries the two numbers as literals beside the log lines they
were read from. ``TestTheDeclaredDivergence`` pins the SET at exactly
ONE, so that a NEW divergence and the quiet disappearance of this one
both fail here, which "assert only where the engines agree" cannot
catch.

THE PERFORMANCE HALF RUNS THE COMMAND ON GEOMETRY WHOSE ANSWER IS KNOWN
EXACTLY -- and its budget is deliberately NOT written as if the check
were the bottleneck, because on the real sample it was not. The S8
sample run spent 1.840 s reading and 0.989 s checking, and that 0.989 s
sat against klayout's own 0.986 s for the same work: dead parity. The
call timed below is therefore bounded by a CHECK rate transferred from
that run, not by a wall, and a green result here says the kernel has not
regressed -- it does not say ``in`` is fast, because the command was
never what the wall was made of.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Every
subject is written into the run's temporary directory from vertex lists
by the unit suite's own record-level writers -- a second GDS or OASIS
writer, or a second copy of the sealed answers, would be a second thing
to be wrong. The perf subject is STREAMED in chunks, so generating it
never holds the whole body.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm
on tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the call it times is the FIRST one
against the big layer, as the calibration run's was.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_in.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import json
import os

import numpy as np
import pytest

from davinci.layer import Layer
from davinci.layout import Layout

# The committed oracle is the unit suite's own, beside these
# tests: two dirnames up is ``davinci/testing``.
# The unit suite's own helpers are this file's siblings, so
# pytest's own sys.path entry finds them.
UNIT = os.path.dirname(os.path.abspath(__file__))

import _gdsgen                                # noqa: E402
import _layoutgen                                # noqa: E402
import _oasisgen                                # noqa: E402
from _flatoracle import EdgeOracle                                # noqa: E402

ORACLE_DIR = os.path.join(UNIT, "data", "in")

# The committed guards name their species by name, because JSON has no
# way to carry a class.
EXCEPTIONS = {"TypeError": TypeError, "ValueError": ValueError,
              "OverflowError": OverflowError}

# ------------------------------------------------- the declared divergence
#
# c4_repeated: four tiles, each a 4000-dbu box on 30/0 with its twin on
# 30/1, differing only in whether the ring carries a REPEATED vertex.
# The four spelling pairings are the point:
#
#   T0  subject plain   argument repeat
#   T1  subject plain   argument plain
#   T2  subject repeat  argument plain
#   T3  subject repeat  argument repeat
#
# klayout compares the rings as written, so only the SAME-SPELLING tiles
# match and it keeps [T1, T3] -- n=2. davinci's reader drops the repeat
# at load, so all eight rings arrive as the plain box and every subject
# has an exact partner -- n=4. Transcribed from the case's own committed
# geometry in the unit's work directory; the answers cite their logs.
C4_DBU = 1000
C4_TOP = "TOP"
C4_SUBJECT = (30, 0)
C4_ARGUMENT = (30, 1)
C4_TILES = (0, 100_000, 200_000, 300_000)
C4_SIDE = 4000

# Which side of each tile carries the repeated vertex, in tile order.
C4_REPEAT_SUBJECT = (False, False, True, True)
C4_REPEAT_ARGUMENT = (True, False, False, True)

# THE TWO ANSWERS, each beside the line it was read from. davinci's is
# from the S7 local comparison, which ran the real generated files
# through the engine; klayout's is from the case reference deck, run
# once per version, whose whole-file diff changed exactly two lines.
C4_DAVINCI_N = 4               # s7_compare.py.log:831 (oas), :841 (gds)
C4_KLAYOUT_N = 2               # kl_cases_ref.drc.0.30.9.log:41-42, and
#                                kl_cases_ref.drc.0.30.11.log:41-42
C4_KLAYOUT_KEPT = [[100_000, 0, 104_000, 4000],
                   [300_000, 0, 304_000, 4000]]

# The whole declared set, so its SIZE is assertable. One entry.
DIVERGENCES = ("c4_repeated",)


def _load_oracle():
    """The committed klayout 0.30.9 answers, with their geometry.

    Returns
    -------
    dict
        ``{"klayout", "dbu", "log", "cases": [...], "guards": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the run
    behind it will not be repeated, so a missing fixture is a broken
    checkout and has to be loud.
    """
    with open(os.path.join(ORACLE_DIR, "klayout_0_30_9.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()
STEMS = [c["stem"] for c in ORACLE["cases"]]
CHECKS = [(c["stem"], i) for c in ORACLE["cases"]
          for i in range(len(c["checks"]))]
CHECK_IDS = [f"{stem}:{i}" for stem, i in CHECKS]
EMPTY_STEMS = [c["stem"] for c in ORACLE["cases"] if c["empty"]]


def _case(stem):
    """One committed case by stem.

    Parameters
    ----------
    stem : str
        The case id.

    Returns
    -------
    dict
        Its record.
    """
    return next(c for c in ORACLE["cases"] if c["stem"] == stem)


def _element(ring, fmt):
    """One committed shape, in the container's own record.

    Parameters
    ----------
    ring : dict
        A committed ring record.
    fmt : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    bytes
        The record. One axis of the oracle is the OASIS ``RECTANGLE``,
        which states a corner and a size and lets the READER invent the
        ring; GDS has no such spelling, so its twin is a boundary either
        way. Collapsing the two onto one writer would throw that axis
        away.
    """
    pts = [tuple(p) for p in ring["pts"]]
    lay, dat = ring["layer"], ring["datatype"]
    if fmt == "gds":
        return _gdsgen.boundary(lay, dat, pts)
    if ring["record"] == "rect":
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return _oasisgen.rectangle(lay, dat, min(xs), min(ys),
                                   max(xs) - min(xs), max(ys) - min(ys))
    return _oasisgen.polygon(lay, dat, pts, kind=4)


def _blob(rings, fmt, top, dbu):
    """A whole one-cell container from record bytes.

    Parameters
    ----------
    rings : list of bytes
        The shape records, already in the container's spelling.
    fmt : str
        ``"gds"`` or ``"oas"``.
    top : str
        Top cell name.
    dbu : int
        Database units per micron -- the case's own, because one
        committed case was measured at dbu 1.

    Returns
    -------
    bytes
        The file.
    """
    body = b"".join(rings)
    if fmt == "gds":
        return _gdsgen.library(_gdsgen.structure(top, body),
                               user_per_db=1.0 / dbu,
                               metres_per_db=1e-6 / dbu)
    head = (_oasisgen.cellname(top) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    return _oasisgen.assemble(head + body, unit=dbu)


def _write(case, root):
    """One committed case as a layout, in the container it was MEASURED
    in.

    Parameters
    ----------
    case : dict
        A committed case record.
    root : str
        The run's temporary directory.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    THE CONTAINER IS NOT COLLAPSED ONTO ONE WRITER. Two of the measured
    pairs are committed twice, once per container, precisely to ask
    whether the two decoders normalise a ring in the same place.
    """
    fmt = case["fmt"]
    blob = _blob([_element(r, fmt) for r in case["rings"]], fmt,
                 case["top"], case["dbu"])
    return _layoutgen.write(
        os.path.join(root, f"{case['stem']}.{fmt}"), blob)


def _layers(path, check):
    """The receiver and the argument one committed check names.

    Parameters
    ----------
    path : str
        The written layout.
    check : dict
        A committed check record.

    Returns
    -------
    tuple of davinci.layer.Layer
        Receiver and argument. For ``"self"`` they are the SAME object;
        for ``"copy"`` the argument is a FULL REFERENCE over every row of
        the receiver -- a different object naming the same stored rows.

    Notes
    -----
    A SECOND READ CANNOT SPELL THE COPY. Reading a live layer again
    RAISES, so the engine hands out only the first handle; and a second
    ``Layout`` would give two ARRAYS, which is a different question. The
    full reference is the spelling the measured contract names.
    """
    layout = Layout(path)
    subject = layout.read_layer(*check["subject"]).raw()
    if check["mode"] == "self":
        return subject, subject
    if check["mode"] == "copy":
        return subject, subject.select(np.arange(int(subject.size))).raw()
    return subject, layout.read_layer(*check["arg"]).raw()


def _bboxes(layer):
    """Every row's bbox, numerically sorted.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of list
        ``[x0, y0, x1, y1]`` per row, sorted -- row order was measured to
        be preserved but NOTHING fixes it, so a positional compare would
        assert something untrue.
    """
    out = []
    for i in range(int(layer.size)):        # loop: one row at a time is
        v = layer.vertices_of(i)            # the only per-row read the
        out.append([int(v[:, 0].min()),     # public surface offers, and
                    int(v[:, 1].min()),     # every caller here is
                    int(v[:, 0].max()),     # bounded to case scale or a
                    int(v[:, 1].max())])    # sample.
    return sorted(out)


def _box(x0, y0, x1, y1):
    """One box as a CW-outer ring.

    Parameters
    ----------
    x0, y0, x1, y1 : int
        Lower-left and upper-right corner.

    Returns
    -------
    list of tuple
        The ring, first point not repeated. CW-outer is the winding the
        whole relation algebra depends on.
    """
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _repeated(ring):
    """The same ring with its third vertex written twice.

    Parameters
    ----------
    ring : list of tuple
        A vertex list.

    Returns
    -------
    list of tuple
        One zero-length edge, and one more vertex than the original.
    """
    return ring[:3] + [ring[2]] + ring[3:]


def _c4_rings(repeat_flags, layer):
    """The four c4 tiles on one layer, in the spelling that was measured.

    Parameters
    ----------
    repeat_flags : tuple of bool
        Per tile, whether that side carries the repeated vertex.
    layer : tuple of int
        ``(layer, datatype)``.

    Returns
    -------
    list of tuple
        ``(layer, datatype, ring)`` per tile.
    """
    out = []
    for base, repeat in zip(C4_TILES, repeat_flags):   # loop: four tiles
        ring = _box(base, 0, base + C4_SIDE, C4_SIDE)
        out.append((layer[0], layer[1],
                    _repeated(ring) if repeat else ring))
    return out


def _c4_path(root, fmt):
    """The c4 divergence case written into the run's directory.

    Parameters
    ----------
    root : str
        The run's temporary directory.
    fmt : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    str
        The path written. Both containers, because the divergence was
        measured in both and a single container could not tell a reader
        difference from a container one.
    """
    rings = (_c4_rings(C4_REPEAT_SUBJECT, C4_SUBJECT)
             + _c4_rings(C4_REPEAT_ARGUMENT, C4_ARGUMENT))
    if fmt == "gds":
        records = [_gdsgen.boundary(*r) for r in rings]
    else:
        records = [_oasisgen.polygon(*r, kind=4) for r in rings]
    blob = _blob(records, fmt, C4_TOP, C4_DBU)
    return _layoutgen.write(os.path.join(root, f"c4_repeated.{fmt}"), blob)


def _made(rings):
    """A polygon layer built from vertex lists, owning its arrays.

    Parameters
    ----------
    rings : list of list of tuple
        One vertex list per row.

    Returns
    -------
    davinci.layer.Layer
        A ``polygon`` layer with NO layout behind it -- which is the only
        way to put an UNREDUCED ring in front of the kernel, since the
        reader would drop the repeat first.
    """
    pts = [p for ring in rings for p in ring]
    x = np.array([p[0] for p in pts], dtype=np.int32)
    y = np.array([p[1] for p in pts], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.uint32)
    return Layer.from_vertices(1, 0, x, y, sizes)


def _c4_unreduced(repeat_flags):
    """The c4 tiles as vertex lists, repeats intact.

    Parameters
    ----------
    repeat_flags : tuple of bool
        Per tile, whether that side carries the repeated vertex.

    Returns
    -------
    list of list of tuple
        One ring per tile.
    """
    return [r[2] for r in _c4_rings(repeat_flags, (1, 0))]


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        Case stem to the path of its written layout.
    """
    root = str(tmp_path_factory.mktemp("in_oracle"))
    return {c["stem"]: _write(c, root) for c in ORACLE["cases"]}


@pytest.fixture(scope="module")
def c4_paths(tmp_path_factory):
    """The declared divergence case, in both containers.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        ``"oas"`` and ``"gds"`` to their paths.
    """
    root = str(tmp_path_factory.mktemp("in_c4"))
    return {fmt: _c4_path(root, fmt) for fmt in ("oas", "gds")}


class TestTheStoredOracle:
    """The sealed klayout 0.30.9 answers, replayed at case scale.

    Each check is the geometry a one-time reference run measured and the
    row set that run produced, read out of the stored log. A disagreement
    here is a change in what ``in_`` MEANS, not a flaky number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 1000
        assert ORACLE["log"] == "in_probe.drc.0.30.9.log"

    def test_it_carries_every_case(self):
        assert len(STEMS) == 21
        assert len(set(STEMS)) == 21
        assert len(CHECKS) == 25

    def test_it_covers_all_nine_spelling_and_relation_groups(self):
        groups = {c["group"] for c in ORACLE["cases"]}
        assert groups == {"relation", "canon", "reduction", "multiplicity",
                          "identity", "empty", "holes", "magnitude", "dbu"}
        assert ORACLE["guards"]

    def test_every_check_cites_the_line_it_came_from(self):
        for case in ORACLE["cases"]:         # loop: 21 committed records
            assert all(k["source"].startswith(ORACLE["log"] + ":")
                       for k in case["checks"])

    def test_every_case_carries_its_own_geometry(self):
        assert all(c["rings"] for c in ORACLE["cases"])
        assert all(p for r in _case("base_relation")["rings"]
                   for p in r["pts"])

    def test_both_container_twins_of_the_measured_pairs_are_committed(self):
        pairs = {(c["case"], c["fmt"]) for c in ORACLE["cases"]}
        assert {("c1_rotation", "oas"), ("c1_rotation", "gds")} <= pairs
        assert {("c3_collinear", "oas"), ("c3_collinear", "gds")} <= pairs

    def test_all_three_operand_modes_are_represented(self):
        modes = {k["mode"] for c in ORACLE["cases"] for k in c["checks"]}
        assert modes == {"cross", "self", "copy"}

    @pytest.mark.parametrize("stem", STEMS)
    def test_the_replay_reads_the_rows_that_were_written(self, stem,
                                                         replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        assert int(layout.dbu) == case["dbu"]
        subject = case["checks"][0]["subject"]
        written = len([r for r in case["rings"]
                       if [r["layer"], r["datatype"]] == subject])
        assert int(layout.read_layer(*subject).size) == written

    @pytest.mark.parametrize("stem", EMPTY_STEMS)
    def test_the_layers_measured_empty_read_back_empty(self, stem,
                                                       replays):
        layout = Layout(replays[stem])
        for pair in _case(stem)["empty"]:    # loop: at most two per case
            assert int(layout.read_layer(*pair).size) == 0

    @pytest.mark.parametrize("stem,index", CHECKS, ids=CHECK_IDS)
    def test_it_selects_what_klayout_selected(self, stem, index, replays):
        check = _case(stem)["checks"][index]
        subject, arg = _layers(replays[stem], check)
        got = subject.in_(arg)
        assert int(got.size) == check["n"], check["note"]

    @pytest.mark.parametrize("stem,index", CHECKS, ids=CHECK_IDS)
    def test_it_selects_the_rows_klayout_selected(self, stem, index,
                                                  replays):
        check = _case(stem)["checks"][index]
        subject, arg = _layers(replays[stem], check)
        assert _bboxes(subject.in_(arg)) == sorted(
            list(box) for box in check["bboxes"])

    def test_the_rescaled_check_is_recorded_in_file_units(self):
        rescaled = [k for c in ORACLE["cases"] for k in c["checks"]
                    if k["scale"] != 1]
        assert len(rescaled) == 1
        assert rescaled[0]["scale"] == 1000
        assert max(b for box in rescaled[0]["bboxes"] for b in box) \
            == 704_000

    @pytest.mark.parametrize("stem,index", CHECKS, ids=CHECK_IDS)
    def test_every_answer_is_a_polygon_reference(self, stem, index,
                                                 replays):
        check = _case(stem)["checks"][index]
        subject, arg = _layers(replays[stem], check)
        got = subject.in_(arg)
        assert got.lay_type == "polygon_ref"
        assert len(got.index_ref) == got.size

    @pytest.mark.parametrize("guard", ORACLE["guards"],
                             ids=[g["what"] for g in ORACLE["guards"]])
    def test_the_guard_raises(self, guard, replays):
        subject = Layout(replays["base_relation"]).read_layer(30, 0)
        with pytest.raises(EXCEPTIONS[guard["raises"]],
                           match=guard["match"]):
            subject.in_(object())


class TestTheDeclaredDivergence:
    """``c4_repeated``: the one cell where the two engines disagree.

    THE FIXTURE CANNOT CARRY THIS PAIR. It was committed before the run
    that measured c4, so unlike ``covering`` -- whose fixture holds both
    ``n`` and ``klayout_n`` and whose replay asserts ``n`` uniformly --
    the two numbers here are literals beside their log lines. What that
    costs is that the SET has to be pinned by this class rather than by
    counting a fixture field, and what it must still buy is the same
    thing: a NEW divergence and the quiet disappearance of this one both
    have to fail.

    THE UNREDUCED RINGS CANNOT REACH ``in_``, and the reason is a
    measured refusal. The only way to put an unreduced ring in front of
    the command is a layer built from vertex lists, which owns arrays and
    has no layout; ``in_`` ends in ``select``, and ``select`` refuses to
    reference an owner that never registered (``layer.py:1209`` reaching
    ``_require_registered`` at ``:1233``). So the public command cannot be
    spelled on this geometry at all -- pinned below.
    """

    def test_the_declared_set_is_exactly_one(self):
        assert len(DIVERGENCES) == 1
        assert DIVERGENCES == ("c4_repeated",)
        assert C4_DAVINCI_N != C4_KLAYOUT_N

    def test_the_committed_fixture_declares_no_divergence_of_its_own(self):
        declared = [k for c in ORACLE["cases"] for k in c["checks"]
                    if "klayout_n" in k]
        assert declared == []

    def test_every_committed_check_is_an_agreeing_one(self):
        agreeing = [k for c in ORACLE["cases"] for k in c["checks"]
                    if k["asserted"]]
        assert len(agreeing) == 25
        assert len(agreeing) == len(CHECKS)

    def test_the_divergent_case_is_not_in_the_fixture(self):
        assert all(c["case"] != "c4_repeated" for c in ORACLE["cases"])

    @pytest.mark.parametrize("fmt", ["oas", "gds"])
    def test_the_reader_drops_the_repeated_vertex(self, fmt, c4_paths):
        layout = Layout(c4_paths[fmt])
        for pair in (C4_SUBJECT, C4_ARGUMENT):     # loop: two layers
            layer = layout.read_layer(*pair)
            assert int(layer.size) == 4
            assert all(int(layer.vertices_of(i).shape[0]) == 4
                       for i in range(4))

    @pytest.mark.parametrize("fmt", ["oas", "gds"])
    def test_davinci_selects_all_four_tiles(self, fmt, c4_paths):
        layout = Layout(c4_paths[fmt])
        subject = layout.read_layer(*C4_SUBJECT)
        got = subject.in_(layout.read_layer(*C4_ARGUMENT))
        assert int(got.size) == C4_DAVINCI_N
        assert len(_bboxes(got)) == 4

    @pytest.mark.parametrize("fmt", ["oas", "gds"])
    def test_klayout_kept_only_the_same_spelling_pair(self, fmt,
                                                      c4_paths):
        layout = Layout(c4_paths[fmt])
        subject = layout.read_layer(*C4_SUBJECT)
        got = _bboxes(subject.in_(layout.read_layer(*C4_ARGUMENT)))
        assert len(C4_KLAYOUT_KEPT) == C4_KLAYOUT_N
        assert all(box in got for box in C4_KLAYOUT_KEPT)
        assert len(got) - C4_KLAYOUT_N == 2

    def test_the_public_command_refuses_a_layer_with_no_layout(self):
        made = _made(_c4_unreduced(C4_REPEAT_SUBJECT))
        with pytest.raises(NotImplementedError) as err:
            made.in_(_made(_c4_unreduced(C4_REPEAT_ARGUMENT)))
        # WHERE it trips is the finding. The refusal is the REFERENCE
        # step's, not the command's: what cannot be built is the
        # polygon_ref, not the answer.
        assert "registry" in str(err.value)
        assert "_require_registered" in [f.name for f in err.traceback]
        assert "identity_rows" not in [f.name for f in err.traceback]

# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/in/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.


EDGE_CHECK = EdgeOracle('in', ('layer_3_0',))


class TestTheEdgeReceiver:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_in.py::test_the_edge_receiver_matches_the_reference`` --
    the same records, receivers and comparison, so a second replay here
    asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_CHECK.assert_matrix()
