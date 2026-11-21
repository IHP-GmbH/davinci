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
"""``with_area`` -- the flat command matrix: the committed answer.

WHAT THIS FILE IS. The unit suite holds one file per implemented
flat command, each of them the COMMITTED ANSWER for that command --
klayout 0.30.9's, replayed in both containers over small generated
structures. This is the first, so it also sets the shape.

THE CORRECTNESS HALF REPLAYS THE ORACLE RATHER THAN A DERIVATION. Ten
one-time KLayout 0.30.9 measurements are committed at
``davinci/testing/unit/data/with_area/klayout_0_30_9.json`` -- the
geometry that was put in front of KLayout and the marker count that came
back, counted out of the stored reports. Those runs are not repeatable
within this campaign and their reports live outside any repository, so
the fixture is the only durable form the measurement has. Replaying it
turns each ruling into a regression instead of a claim in a document:
the window is HALF-OPEN, a row's area is the FLOORED HALF of the doubled
shoelace against a SINGLE threshold, ``0`` and ``nil`` are DIFFERENT
minimum bounds, an inverted window is empty and does NOT raise, and the
micron conversion rounds HALF AWAY FROM ZERO.

THE PERFORMANCE HALF RUNS THE COMMAND ON THE GEOMETRY CLASS IT WAS
MEASURED ON. The calibration subject was GF180 layer 33/0 of
``caravel_180056c6``: 14,186,833 rectangles of four vertices each, every
one of area 48,400 dbu**2 -- a SINGLE-VALUED layer. The case below is
the same thing at ``ROWS`` rows, so the per-row scaling is like for like
rather than an extrapolation across shapes, and the same all-or-nothing
selection the oracle confirmed at 14 M rows is asserted again here.

NOTHING IS READ FROM THE CORPUS AND NO LAYOUT IS COMMITTED. Both
subjects are written into the run's temporary directory from vertex
lists, by the unit suite's own record-level writer -- a second GDS
writer, or a second copy of the ten sealed answers, would be a second
thing to be wrong. The perf subject is STREAMED block by block, so
generating it never holds the whole body and does not dominate the
memory figure the perf test reports.

THE CLASSES RUN IN THE ORDER THEY ARE WRITTEN, and that order is
deliberate: the case-scale replay comes first so that the engine is warm on
tiny data before the perf class times a call, and the perf class comes
before the scale assertions so that the call it times is the FIRST one
against the big layer, as the calibration run's was.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_with_area.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import json
import os

import pytest

from _klgeom import row_areas as row_area
from davinci.layout import Layout

# The committed oracle is the unit suite's own, beside these
# tests: two dirnames up is ``testing``.
# The unit suite's own helpers are this file's siblings, so
# pytest's own sys.path entry finds them.
UNIT = os.path.dirname(os.path.abspath(__file__))

import _gdsgen                                # noqa: E402
import _layoutgen                                # noqa: E402

ORACLE_DIR = os.path.join(UNIT, "data", "with_area")


def _load_oracle():
    """The committed KLayout 0.30.9 answers.

    Returns
    -------
    dict
        ``{"klayout", "dbu", "cases": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the ten runs
    behind it will not be repeated, so a missing fixture is a broken
    checkout and has to be loud.
    """
    with open(os.path.join(ORACLE_DIR, "klayout_0_30_9.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load_oracle()
STEMS = [c["stem"] for c in ORACLE["cases"]]
# The cases with subject geometry. The empty one has no areas to read,
# so it is filtered out at COLLECTION rather than skipped in the body.
RING_STEMS = [c["stem"] for c in ORACLE["cases"] if c["rings"]]


def _areas(layer):
    """The areas a layer reports, as a sorted list of Python ints.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of int
        Sorted, because NOTHING fixes the reader's row order and a
        positional comparison would assert something untrue.
    """
    return sorted(int(v) for v in row_area(layer))


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt as a GDS in the run's directory.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        Case stem to the path of its written layout.

    Notes
    -----
    ALWAYS GDS, WHATEVER THE CASE WAS WRITTEN AS. Two of the committed
    cases were OASIS, and the pair that exists to ask whether the
    container matters -- the same donuts wound both ways, one file per
    format -- came back with the identical answer from the oracle. So
    the container is not what these replays test, and one writer keeps
    them comparable.
    """
    root = str(tmp_path_factory.mktemp("wa_oracle"))
    out = {}
    for case in ORACLE["cases"]:
        body = b"".join(
            _gdsgen.boundary(case["layer"], case["datatype"], ring["pts"])
            for ring in case["rings"])
        if case.get("decoy"):
            body += _gdsgen.boundary(case["decoy"]["layer"],
                                     case["decoy"]["datatype"],
                                     case["decoy"]["pts"])
        out[case["stem"]] = _layoutgen.write(
            os.path.join(root, case["stem"] + ".gds"),
            _gdsgen.library(_gdsgen.structure(case["top"], body)))
    return out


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


class TestTheStoredOracle:
    """Ten sealed KLayout 0.30.9 answers, replayed at case scale.

    Each case is the geometry a one-time reference run measured and the
    marker count that run produced. A disagreement here is a change in
    what ``with_area`` MEANS, not a flaky number.
    """

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"
        assert ORACLE["dbu"] == 1000

    def test_it_carries_all_ten_cases(self):
        assert len(STEMS) == 10
        assert len(set(STEMS)) == 10

    def test_every_case_carries_one_or_two_bounds(self):
        assert all(1 <= len(c["bounds"]) <= 2 for c in ORACLE["cases"])

    def test_both_arities_are_represented(self):
        arities = {len(c["bounds"]) for c in ORACLE["cases"]}
        assert arities == {1, 2}

    @pytest.mark.parametrize("stem", STEMS)
    def test_the_replay_is_written_at_the_measured_dbu(self, stem,
                                                       replays):
        assert int(Layout(replays[stem]).dbu) == ORACLE["dbu"]

    @pytest.mark.parametrize("stem", RING_STEMS)
    def test_the_replay_reads_the_areas_that_were_measured(self, stem,
                                                           replays):
        case = _case(stem)
        layout = Layout(replays[stem])
        assert _areas(layout.read_layer(case["layer"],
                                        case["datatype"])) == case["areas"]

    def test_exactly_one_case_carries_no_geometry(self):
        """The collection filter is itself pinned.

        The areas above are parametrised over the cases that HAVE
        geometry rather than skipping the one that does not -- a case
        generated only to skip is noise in every summary it reaches.
        This is what stops that filter from silently emptying.
        """
        assert len(RING_STEMS) == len(STEMS) - 1

    @pytest.mark.parametrize("stem", STEMS)
    def test_it_selects_what_klayout_selected(self, stem, replays):
        case = _case(stem)
        layer = Layout(replays[stem]).read_layer(case["layer"],
                                                 case["datatype"])
        got = layer.with_area(*case["bounds"])
        assert got.size == case["klayout_violations"]

    @pytest.mark.parametrize("stem", STEMS)
    def test_every_answer_is_a_polygon_reference(self, stem, replays):
        case = _case(stem)
        layer = Layout(replays[stem]).read_layer(case["layer"],
                                                 case["datatype"])
        got = layer.with_area(*case["bounds"])
        assert got.lay_type == "polygon_ref"
        assert len(got.index_ref) == got.size
