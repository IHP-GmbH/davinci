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
"""``covering`` -- the flat command matrix: both signatures, against the answer.

WHAT THIS FILE IS. The unit suite holds one file per implemented
flat command, each of them the COMMITTED ANSWER for that command --
klayout 0.30.9's, replayed in both containers over small generated
structures. ``with_area`` set the shape; this is the second
entry and follows it.

TWO SIGNATURES, ONE COMMAND. ``covering(L)`` and ``covering(L, N)`` are
two rows of the command matrix implemented as ONE unit, so BOTH are
asserted here -- at case scale out of the committed oracle, and again at
scale where each arm of the count window selects a DIFFERENT known
population.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION.
Twelve cases and their answers are committed at
``davinci/testing/unit/data/covering/klayout_0_30_9.json`` -- the
geometry that was put in front of klayout 0.30.9 and the marker count
that came back, counted out of the stored reports. Those runs are not
repeatable within this campaign and their reports live outside any
repository, so the fixture is the only durable form the measurement has.
Replaying it turns each ruling into a regression instead of a claim in a
document: ``covering`` merges NEITHER operand NOR its output, the count
window is ``cnt >= N`` with arity 3 a CLOSED ``[min, max]``, counting is
over distinct intruder ROWS and then over byte-identical VALUES,
identity exclusion follows the stored ROW rather than the object or the
value, and the predicate is closure containment -- coincident edges
COUNT, touch-only does NOT.

TWO OF THE COMMITTED CHECKS ARE DECLARED DIVERGENCES AND ARE STILL
ASSERTED. On the two magnitude cases klayout returned ``0`` for the
whole file, matching NEITHER raw-row NOR merged semantics, while davinci
answers per stored row. The fixture carries BOTH numbers -- ``n`` is
davinci's and ``klayout_n`` is klayout's -- so the replay asserts ``n``
uniformly and a separate test pins the divergence SET at exactly two.
A new divergence and the quiet disappearance of a declared one both fail
here, which "assert only where the engines agree" cannot catch.

THE PERFORMANCE HALF RUNS BOTH SIGNATURES ON GEOMETRY WHOSE ANSWER IS
KNOWN EXACTLY. Each subject is a grid of nested squares, so every arm of
the count window is all-or-nothing over a population this file computes
rather than observes: there is no partial answer for a boundary mistake
to hide in. The budgets are the S8 real-sample measurements scaled to
these cases, with the margin written as a literal beside its source.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Every
subject is written into the run's temporary directory from vertex lists
by the unit suite's own record-level writers -- a second GDS or OASIS
writer, or a second copy of the sealed answers, would be a second thing
to be wrong. The two perf subjects are STREAMED in chunks, so generating
one never holds the whole body and does not dominate the memory figure.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm on
tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the calls it times are the FIRST
ones against each big layer, as the calibration runs' were.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_covering.py``,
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

from davinci.layout import Layout

# The committed oracle is the unit suite's own, beside these
# tests: two dirnames up is ``davinci/testing``.
# The unit suite's own helpers are this file's siblings, so
# pytest's own sys.path entry finds them.
UNIT = os.path.dirname(os.path.abspath(__file__))

import _gdsgen                                # noqa: E402
import _layoutgen                                # noqa: E402
import _oasisgen                                # noqa: E402

ORACLE_DIR = os.path.join(UNIT, "data", "covering")

# The committed guards name their species by name, because JSON has no
# way to carry a class.
EXCEPTIONS = {"TypeError": TypeError, "ValueError": ValueError,
              "OverflowError": OverflowError}


def _load_oracle():
    """The committed klayout 0.30.9 answers, with their geometry.

    Returns
    -------
    dict
        ``{"klayout", "dbu", "cases": [...], "guards": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the runs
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
# FILTERED AT COLLECTION, not skipped in the body. Not every case pins
# a raw read or an empty layer, and a parameter generated for one that
# does not can only skip -- which is indistinguishable from a pass in
# every summary it appears in. The count below is therefore what was
# actually checked.
RAW_STEMS = [c["stem"] for c in ORACLE["cases"] if c["raw"]]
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
    THE CONTAINER IS NOT COLLAPSED ONTO ONE WRITER. Two of the committed
    cases are the same donut pair written as OASIS and as GDS, and they
    exist precisely to ask whether the decoders normalise winding in the
    same place -- replaying both through one writer would throw the
    question away. The dbu is the case's own, because one case was
    measured at dbu 1.
    """
    rings = [(r["layer"], r["datatype"], [tuple(p) for p in r["pts"]])
             for r in case["rings"]]
    if case["fmt"] == "gds":
        body = b"".join(_gdsgen.boundary(*r) for r in rings)
        blob = _gdsgen.library(_gdsgen.structure(case["top"], body),
                               user_per_db=1.0 / case["dbu"],
                               metres_per_db=1e-6 / case["dbu"])
    else:
        body = b"".join(_oasisgen.polygon(*r, kind=4) for r in rings)
        head = (_oasisgen.cellname(case["top"]) + _oasisgen.cell(ref=0)
                + _oasisgen.record(_oasisgen.XYABSOLUTE))
        blob = _oasisgen.assemble(head + body, unit=case["dbu"])
    return _layoutgen.write(
        os.path.join(root, f"{case['stem']}.{case['fmt']}"), blob)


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
    ``Layout`` would give two ARRAYS, under which identical rows become
    ordinary partners and the answer changes. The full reference is the
    spelling the measured contract names.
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
        ``[x0, y0, x1, y1]`` per row, sorted -- NOTHING fixes the
        reader's row order and a positional compare would assert
        something untrue.
    """
    out = []
    for i in range(int(layer.size)):
        v = layer.vertices_of(i)
        out.append([int(v[:, 0].min()), int(v[:, 1].min()),
                    int(v[:, 0].max()), int(v[:, 1].max())])
    return sorted(out)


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
    root = str(tmp_path_factory.mktemp("cov_oracle"))
    return {c["stem"]: _write(c, root) for c in ORACLE["cases"]}


class TestTheStoredOracle:
    """The sealed klayout 0.30.9 answers, replayed at case scale.

    Each check is the geometry a one-time reference run measured and the
    answer that run produced. A disagreement here is a change in what
    ``covering`` MEANS, not a flaky number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 1000

    def test_it_carries_every_case(self):
        assert len(STEMS) == 12
        assert len(set(STEMS)) == 12

    def test_every_check_cites_the_line_it_came_from(self):
        for case in ORACLE["cases"]:
            assert all(k["source"] for k in case["checks"])

    def test_both_signatures_are_represented(self):
        arities = {len(k["counts"]) for c in ORACLE["cases"]
                   for k in c["checks"]}
        assert 0 in arities        # covering(L)
        assert arities & {1, 2}    # covering(L, N) and its closed window

    def test_all_three_operand_modes_are_represented(self):
        modes = {k["mode"] for c in ORACLE["cases"] for k in c["checks"]}
        assert modes == {"cross", "self", "copy"}

    @pytest.mark.parametrize("stem,index", CHECKS, ids=CHECK_IDS)
    def test_it_selects_what_was_measured(self, stem, index, replays):
        check = _case(stem)["checks"][index]
        subject, arg = _layers(replays[stem], check)
        got = subject.covering(arg, *check["counts"])
        assert got.size == check["n"], check["why"]

    @pytest.mark.parametrize("stem,index", CHECKS, ids=CHECK_IDS)
    def test_it_selects_the_rows_that_were_measured(self, stem, index,
                                                    replays):
        check = _case(stem)["checks"][index]
        subject, arg = _layers(replays[stem], check)
        got = subject.covering(arg, *check["counts"])
        assert _bboxes(got) == sorted(list(b) for b in check["bboxes"])

    @pytest.mark.parametrize("stem,index", CHECKS, ids=CHECK_IDS)
    def test_every_answer_is_a_polygon_reference(self, stem, index,
                                                 replays):
        check = _case(stem)["checks"][index]
        subject, arg = _layers(replays[stem], check)
        got = subject.covering(arg, *check["counts"])
        assert got.lay_type == "polygon_ref"
        assert len(got.index_ref) == got.size

    def test_the_declared_divergences_are_exactly_the_two_on_record(self):
        declared = [k for c in ORACLE["cases"] for k in c["checks"]
                    if "klayout_n" in k]
        assert len(declared) == 2
        assert all(not k["asserted"] for k in declared)
        assert all(k["klayout_n"] != k["n"] for k in declared)
        assert all(k["klayout_n"] == 0 for k in declared)

    def test_the_agreeing_checks_carry_no_second_answer(self):
        agreeing = [k for c in ORACLE["cases"] for k in c["checks"]
                    if k["asserted"]]
        assert len(agreeing) == 25
        assert all("klayout_n" not in k for k in agreeing)

    @pytest.mark.parametrize("stem", RAW_STEMS)
    def test_the_raw_read_is_what_was_measured(self, stem, replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        for raw in case["raw"]:
            layer = layout.read_layer(*raw["pair"])
            assert layer.size == raw["n"], raw["why"]

    def test_the_cases_pinning_a_raw_read_are_the_ones_on_record(self):
        """The collection filter is itself pinned.

        Filtering at collection is only honest while the filter cannot
        silently empty: if the fixture stopped carrying raw reads this
        would collect nothing and still be green.
        """
        assert len(RAW_STEMS) == 1
        assert len(EMPTY_STEMS) == 2

    @pytest.mark.parametrize("stem", EMPTY_STEMS)
    def test_the_layers_measured_empty_read_back_empty(self, stem,
                                                       replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        for pair in case["empty"]:
            assert layout.read_layer(*pair).size == 0

    @pytest.mark.parametrize("guard", ORACLE["guards"],
                             ids=[str(g["counts"])
                                  for g in ORACLE["guards"]])
    def test_the_guard_raises(self, guard, replays):
        layout = Layout(replays["cov_var1_relation"])
        subject = layout.read_layer(21, 0)
        arg = layout.read_layer(55, 0)
        with pytest.raises(EXCEPTIONS[guard["exc"]],
                           match=guard["match"]):
            subject.covering(arg, *guard["counts"])

    def test_the_default_is_the_counted_form_at_one(self, replays):
        layout = Layout(replays["cov_var1_relation"])
        subject = layout.read_layer(21, 0)
        arg = layout.read_layer(55, 0)
        plain = subject.covering(arg).index_ref.tolist()
        assert plain == subject.covering(arg, 1).index_ref.tolist()
