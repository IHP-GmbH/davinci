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
"""``drc`` -- the universal DRC expression form, against its committed oracle.

EVERY ANSWER IS KLAYOUT 0.30.9's, on both containers, over 31 rings that
isolate one question each. What this file is FOR is the polarity: the
whole point of the expression form is that ``a.width(0.5)`` reports
where the width is BELOW 0.5 while ``a.drc(width == 0.5)`` reports where
it is exactly 0.5, and getting the inversion wrong produces a complete,
plausible, wrong answer that no count would catch. So the six operators
are pinned against a stored reference and, separately, against what the
CONSTRUCTED geometry predicts -- three bars 0.4, exactly 0.5 and 0.6
wide, and each operator must take exactly the ones arithmetic says it
should.
"""

import pytest

import _cmddrc as cd

ORACLE = cd.load()

#: The three wires of block 0, by their width in dbu and their y span.
WIRES = {400: (0, 400), 500: (1000, 1500), 600: (2000, 2600)}


@pytest.fixture(scope="module", params=cd.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module."""
    root = tmp_path_factory.mktemp("g11" + request.param)
    return cd.receivers(ORACLE, cd.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", cd.answers(ORACLE),
                         ids=lambda r: f"VAR{r['var']}")
def test_matches_the_reference(case, record):
    got = cd.rows_of(cd.call(record, case), record["kind"])
    assert got == record["rows"], (
        f"VAR {record['var']} {record['reference']}: "
        f"{len(got)} rows against {record['count']}")


def test_the_fixture_names_its_reference_version():
    assert ORACLE["klayout"] == "0.30.9"
    assert ORACLE["command"] == "drc"


def test_every_variant_cites_its_reference_call():
    for record in cd.answers(ORACLE):                  # loop-ok: args
        assert record["reference"].startswith("a.drc(")
        assert record["davinci"].startswith("a.drc(")
        assert record["kind"] in ("pair", "edge")


def test_every_operator_is_represented():
    spelled = {r["op"] for r in cd.answers(ORACLE)}    # loop-ok: args
    assert spelled == {"<", "<=", ">", ">=", "==", "!="}


def test_the_two_kinds_follow_the_operator():
    """`==` and `!=` answer with EDGES; the other four with edge PAIRS.

    The reference builds those two as a DIFFERENCE and a UNION of edges
    rather than of pairs, which is what the ported GF180 decks already
    record beside their own fenced rules.

    THE LENGTH FILTER IS NOT A CHECK and is exempt: it is a per-EDGE
    predicate, so it answers with edges under every operator.
    """
    for record in cd.answers(ORACLE):                  # loop-ok: args
        if "length" in record["reference"]:
            assert record["kind"] == "edge", record["reference"]
            continue
        want = "edge" if record["op"] in ("==", "!=") else "pair"
        assert record["kind"] == want, record["reference"]


def test_every_operator_is_spelled_in_both_engines_calls():
    for record in cd.answers(ORACLE):                  # loop-ok: args
        assert f" {record['op']} " in record["reference"]
        assert f" {record['op']} " in record["davinci"]


# ------------------------------------------------ what the geometry predicts
#
# THE STORED ANSWER IS A SECOND OPINION; the standard is what the three
# bars say. A bar of width w has two long edges facing each other at w,
# so `width <op> 0.5` must take exactly the bars whose w satisfies the
# operator -- and the 0.5 bar is the TIE that separates every pair of
# operators from each other.

def _long_edges(rows):
    """The horizontal marker edges of block 0, by the y they sit on."""
    return {r[2] for r in rows if r[0] == "edge" and r[1] < cd.TILE
            and r[2] == r[4]}


def _pair_widths(rows):
    """Which of block 0's bars a pair answer reports, by width in dbu."""
    seen = set()
    for row in rows:                                   # loop-ok: args
        if row[0] != "pair" or row[1] >= cd.TILE:
            continue
        ys = {row[2], row[4], row[7], row[9]}
        for w, (lo, hi) in WIRES.items():              # loop-ok: args
            if ys == {lo, hi}:
                seen.add(w)
    return seen


def _answer(var):
    return next(r for r in cd.answers(ORACLE) if r["var"] == var)


@pytest.mark.parametrize("var,want", [(1, {400}), (2, {400, 500})])
def test_the_upper_bound_operators_take_the_bars_arithmetic_says(var, want):
    """`width < 0.5` is the 0.4 bar; `<= 0.5` is the 0.4 and the 0.5."""
    assert _pair_widths(_answer(var)["rows"]) == want


@pytest.mark.parametrize("var,taken", [(5, {400: False, 500: True,
                                            600: False}),
                                       (6, {400: True, 500: False,
                                            600: True})])
def test_equal_and_unequal_split_the_bars_at_the_tie(var, taken):
    """`== 0.5` is ONLY the 0.5 bar; `!= 0.5` is the other two.

    Both answer with EDGES, so the test is which of the six long edges
    of block 0 are reported: a bar of width w contributes the two
    horizontal edges at its own y bounds.
    """
    ys = _long_edges(_answer(var)["rows"])
    for width, want in taken.items():                  # loop-ok: args
        lo, hi = WIRES[width]
        assert ({lo, hi} <= ys) is want, (
            f"VAR {var}: the {width} dbu bar should "
            f"{'' if want else 'not '}be reported")


def test_the_negative_operators_report_what_the_check_never_touched():
    """`> 0.5` reports the 0.6 bar's long edges and not the 0.4 bar's.

    The negative output is the subject edges the check did not cover, so
    a bar NARROWER than the rule has its long edges cancelled and a bar
    wider than it does not. The 0.5 bar is the tie: out of `>`, in
    `>=`.
    """
    for var, want in ((3, False), (4, True)):          # loop-ok: args
        rows = _answer(var)["rows"]
        ys = {r[2] for r in rows if r[0] == "pair" and r[1] < cd.TILE
              and r[2] == r[4]}
        assert set(WIRES[600]) <= ys, f"VAR {var} lost the 0.6 bar"
        assert not set(WIRES[400]) & ys, f"VAR {var} kept the 0.4 bar"
        assert (set(WIRES[500]) <= ys) is want, (
            f"VAR {var}: the tie bar should "
            f"{'' if want else 'not '}be reported")


def test_length_is_strict_at_the_endpoint():
    """`drc(length > 2.0)` excludes an edge EXACTLY 2.0 um long.

    The deck's own note beside MDN.13a -- *"drc(length > 50um) is strict
    -- exclude exactly-50um edges"* -- and the reason the bound is an
    integer number of database units rather than a float nudged past the
    tie. Block 5 holds bars whose long edges are 1900, 2000 and 2100
    dbu.
    """
    def lengths(var):
        return {abs(r[3] - r[1]) for r in _answer(var)["rows"]
                if r[0] == "edge" and r[2] == r[4]      # loop-ok: args
                and 5 * cd.TILE <= r[1] < 6 * cd.TILE}

    assert lengths(23) == {2100}, "`> 2.0` must exclude the 2000 edge"
    assert lengths(24) == {2000, 2100}, "`>= 2.0` must include it"
    assert lengths(25) == {1900}, "`< 2.0` must exclude it"
    assert lengths(26) == {1900, 2000}, "`<= 2.0` must include it"
    assert lengths(27) == {2000}, "`== 2.0` is only the exact edge"
    assert lengths(28) == {1900, 2100}, "`!= 2.0` is everything else"


def test_two_markers_on_one_edge_stay_two_edges():
    """Block 7's two vias sit 10 dbu apart inside one metal.

    `enclosing(b) == 0.2` takes a marker off the metal's bottom edge for
    each, and a near part reaches ``sqrt(d**2 - dist**2)`` past its own
    via -- 20 dbu at ``d = 201`` over a distance of 200 -- so the two
    markers SHARE a stretch of that edge.

    THE REFERENCE KEEPS BOTH, overlapping. Its edge boolean does not
    normalise the minuend, so `140180..141020` and `140990..141830` come
    back as two edges and not as one run. That is not what "boolean"
    suggests, and this block exists because reasoning about it got the
    answer backwards until the corpus could say.
    """
    assert _overlaps(38), (
        "VAR 38 is what this block is for: the euclidean near part "
        "reaches 20 dbu past its own via and the two markers must "
        "OVERLAP, or the union and the difference cannot be told apart")
    assert not _overlaps(39), (
        "VAR 39 is the contrast: under the PROJECTION metric a near "
        "part does not reach past its intruder at all, so the same two "
        "vias give two markers that do not touch")


def _overlaps(var):
    """Whether one answer holds two overlapping edges on one line."""
    by_line = {}
    for row in _answer(var)["rows"]:                   # loop-ok: args
        if row[0] != "edge" or row[1] < 7 * cd.TILE or row[2] != row[4]:
            continue
        by_line.setdefault(row[2], []).append(tuple(sorted((row[1],
                                                            row[3]))))
    assert by_line, f"VAR {var} says nothing about the twin block"
    for spans in by_line.values():                     # loop-ok: args
        spans.sort()
        for (_lo, hi), (nxt, _end) in zip(spans, spans[1:]):
            if hi > nxt:
                return True
    return False
