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
"""``with_length`` -- the edges whose length falls in a window.

THE LENGTH IS AN INTEGER AND NO FLOAT FORMS IT: ``isqrt`` of the
squared length, plus one where the remainder passes the root -- the
reference's ``rounded_distance`` in integer arithmetic.

THE MERGE COMES FIRST, and that is measured rather than assumed: two
ABUTTING 5-micron edges are ONE 10-micron edge before the filter runs,
so ``with_length(5.0)`` selects neither of them and
``with_length(10.0)`` selects their join. The command reads its
receiver merged itself; ``raw()`` reads the rows as they stand
(``test_edge_merged_receiver`` holds the KLayout twins).

THE PAIR FORM IS THE SAME PREDICATE TWICE. On an edge-pair layer each
edge is put through the edge form's window and the pair is kept when
ONE passes, or when BOTH do under ``both`` -- the reference's
``one_must_match`` flag, read in its source (``dbEdgePairFilters.cc``,
``gsiDeclDbEdgePairs.cc``) and measured on 0.30.9 two ways: the corpus
fixture ``data/with_length/klayout_0_30_9.json`` (twenty producers x
fifteen filters over group 7's 37 rings, 300 categories, every one
EXACT on both containers) and the hand-built table beside it (1,034
pairs x 23 windows through ``RBA::EdgePairs#with_length`` /
``#with_length_both``).

THE LENGTH IS THE REFERENCE'S INTEGER, in both forms. ``Edge#length``
is ``rounded_distance`` of the root and every window tests that
integer; davinci forms the same integer with ``isqrt`` and tests it
(user ruling of 2026-09-04: the decks are ports whose thresholds were
authored against the rounded length). Until then davinci compared
squares exactly, which read a sloped edge whose exact and rounded
lengths straddle a bound the other way -- 665 of the pair table's
23,782 verdicts and 628 of the edge table's 42,711, none on an
integer-length edge, none in the corpus. Those are the answers the
ruling moved; both tables hold davinci to the reference on every row
and recount the moved rows from the stored lengths, and the divergence
the pair table once carried in ``_flatdivergence`` is RETIRED there,
not re-pinned.

THE EDGE TABLE beside the pair table, ``klayout_0_30_9_edge_table.json``
-- the 1,857 distinct live edges of the same pairs through
``RBA::Edges#with_length`` over the same 23 windows -- exists because
group 5's ring case, the edge form's other oracle, has no sloped edge
near its one bound and could not tell the two readings apart. That
fixture was regenerated under the ruling against 0.30.9 by binary path
and came back byte-identical.
"""

import numpy as np
import pytest

import _cmdedges as ce
import _cmdpairconv as pc
import davinci
import _cmdpairs as cp


ORACLE = ce.load('with_length')
PAIRS = pc.load('with_length')
TABLE = pc.load_pair_table('with_length')


@pytest.fixture(params=ce.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its five receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdedges.receivers`.
    """
    return ce.receivers(ORACLE, ce.opened(ORACLE, str(tmp_path),
                                          request.param))


@pytest.mark.parametrize("record", ce.answers(ORACLE),
                         ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    assert ce.edges_of(ce.call(record, case)) == record["edges"]


class TestTheWindow:
    """Where the two bounds bite."""

    def test_a_single_bound_is_exact(self, case):
        fe = case["fe"]
        assert fe.with_length(0.5).size == 2
        assert fe.with_length(0.5, 0.5).size == 0

    def test_the_window_is_half_open(self, case):
        fe = case["fe"]
        assert fe.with_length(0.499, 0.5).size == 2
        assert fe.with_length(0.5, 0.501).size == 2

    def test_an_open_bound_drops_its_term(self, case):
        fe = case["fe"]
        assert (fe.with_length(0.5, None).size
                + fe.with_length(None, 0.5).size == fe.size)

    def test_the_receiver_is_read_merged_and_raw_reads_its_rows(self, case):
        # THE REFERENCE'S READING, BOTH WAYS. An edge receiver is read
        # MERGED, so the edges of the raw polygons -- two abutting
        # 5-micron pieces among them -- answer as their merge does: the
        # pieces are one 10-micron edge and `with_length(5.0)` keeps
        # neither. Measured on KLayout 0.30.9: a raw region's `edges`
        # keep merged semantics (two abutting boxes' 8 edges,
        # `with_length(5)` 0), and only the edges' own `raw` mode reads
        # the rows as they stand (4) -- group 5's probe18 too:
        # `ee.raw.with_length(5.0)` is 4, `ee.with_length(5.0)` is 0.
        rows, merged = case["ee_raw"], case["ee"]
        assert rows.with_length(5.0).size == 0
        assert rows.raw().with_length(5.0).size == 4
        assert merged.with_length(5.0).size == 0
        assert rows.raw().with_length(10.0).size == 24
        assert merged.with_length(10.0).size == 24
        assert rows.with_length(10.0).size == rows.merged().with_length(10.0).size

    def test_a_raw_select_hands_back_the_rows_it_was_given(self, case):
        # A RAW RECEIVER MERGES NOTHING, and this is the shape of the
        # proof: the answer differs from its own merge, which it could
        # not do if the command had merged.
        raw = case["ee_raw"].raw()
        got = raw.with_length(5.0)
        assert got.size == 4
        assert got.merged().size == 2


class TestTheRefusals:
    """A guard raises rather than answering something else."""

    def test_a_polygon_receiver_is_refused(self, case):
        with pytest.raises(TypeError):
            case["r"].with_length(0.5)

    def test_a_negative_bound_raises(self, case):
        with pytest.raises(ValueError):
            case["fe"].with_length(-1.0, None)

    def test_both_is_an_edge_pair_option(self, case):
        with pytest.raises(TypeError):
            case["fe"].with_length(0.28, None, both=True)

    def test_three_bounds_raise(self, case):
        with pytest.raises(TypeError):
            case["fe"].with_length(0.1, 0.2, 0.3)


# ---------------------------------------------------------------- pairs

@pytest.fixture(scope="module", params=cp.CONTAINERS)
def pairs_case(request):
    """Group 7's case in one container, opened once per PROCESS, with its four receivers."""
    return pc.session_receivers(request.param)


@pytest.mark.parametrize("record",
                         [r for r in PAIRS["answers"] if r["conversion"] == "with_length"],
                         ids=lambda r: r["category"])
def test_matches_the_reference_on_pairs(pairs_case, record):
    pc.assert_record(record, pairs_case)


def _rows(layer):
    """The ultimate owner's rows a reference names, as a set."""
    return set(np.asarray(layer.index_ref).tolist())


class TestThePairForm:
    """One predicate, two edges, one connective."""

    def test_the_fixture_is_the_shared_corpus(self):
        assert PAIRS["digest"] == pc.load("polygons")["digest"]
        assert PAIRS["klayout"] == "0.30.9"
        assert PAIRS["binary"].endswith("/.local/opt/klayout/klayout")
        assert len(PAIRS["answers"]) == 300
        assert {r["conversion"] for r in PAIRS["answers"]} == {"with_length", "without_length"}

    def test_both_is_the_and_of_the_two_edge_verdicts(self, pairs_case):
        # THE CROSS-CHECK WITH THE EDGE FORM: the pairs whose first edge
        # passes, the pairs whose second edge passes, and the pair form's
        # two answers are their union and their intersection. An edge
        # from a pair carries the pair's row as its poly_id.
        import davinci

        # angle_limit(180) admits the corner pairs, whose two edges are
        # of different lengths -- 118 pairs with one edge >= 0.5 um and
        # 86 with both, on the reference's own count
        pairs = pairs_case["a"].width(0.5, davinci.angle_limit(180))
        # raw(): each pair's own edge, as the pair form reads it, not the
        # merge of every pair's edges
        first = pairs.first_edges().raw().with_length(0.5, None)
        second = pairs.second_edges().raw().with_length(0.5, None)
        of_first = set(np.asarray(first.edge_array.poly_id).tolist())
        of_second = set(np.asarray(second.edge_array.poly_id).tolist())
        assert _rows(pairs.with_length(0.5, None)) == of_first | of_second
        assert _rows(pairs.with_length(0.5, None, both=True)) == of_first & of_second
        assert len(of_first & of_second) == 86
        assert len(of_first | of_second) == 118

    def test_the_word_and_the_keyword_are_one_option(self, pairs_case):
        import davinci

        pairs = pairs_case["a"].width(0.5)
        want = _rows(pairs.with_length(0.28, None, both=True))
        assert _rows(pairs.with_length(0.28, None, "both")) == want
        assert _rows(pairs.with_length(0.28, None, davinci.both)) == want
        assert davinci.both == "both"

    def test_without_both_is_the_complement_of_with(self, pairs_case):
        # THE INVERSION IS PER EDGE, so the complements cross over:
        # NOT(one passes) is "both fail", NOT(both pass) is "one fails".
        import davinci

        cases = ((pairs_case["a"].width(0.5, davinci.angle_limit(180)), (0.5, None)),
                 (pairs_case["a"].width(0.5, davinci.whole_edges), (None, 2.0)))
        for pairs, window in cases:                         # loop-ok: fixed
            one = pairs.with_length(*window)
            both = pairs.with_length(*window, both=True)
            assert one.size + pairs.without_length(*window, both=True).size == pairs.size
            assert both.size + pairs.without_length(*window).size == pairs.size
            assert both.size < one.size

    def test_the_answer_is_a_reference_into_the_pairs(self, pairs_case):
        pairs = pairs_case["a"].width(0.5)
        got = pairs.with_length(0.28, None, both=True)
        assert got.is_ref and got.lay_type == "edge_pair_ref"
        assert got.size == len(got.index_ref)
        # a select of a select is one hop, and the conversions read it
        again = got.with_length(None, 2.0)
        assert again.lay_type == "edge_pair_ref"
        assert again.size <= got.size
        assert got.first_edges().size == got.size
        assert got.second_edges().size == got.size
        assert got.polygons(0.001).lay_type == "polygon"

    def test_the_deck_chain_runs(self, pairs_case):
        # THE ELEVEN GF180 END-OF-LINE RULES, spelled as V1.3c spells
        # them, over the corpus: the narrow lines whose facing edges are
        # both long enough, their two edges, and the short edges that
        # touch both -- the line ends.
        metal = pairs_case["a"]
        cond = metal.width(0.5).with_length(0.28, None, both=True)
        eol_allowed = metal.to_edges().merged().with_length(None, 0.5)
        edge1, edge2 = cond.first_edges(), cond.second_edges()
        eol = (eol_allowed.interacting(edge1).interacting(edge2) - edge1) - edge2
        assert eol.lay_type in ("edge", "edge_ref")
        assert 0 < eol.size < eol_allowed.size


def _host_layer(tmp_path):
    """A one-box layer at 1,000 dbu per micron, the tables' units: a source for built layers."""
    import _gdsgen as g

    path = tmp_path / "host.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (0, 5), (5, 5), (5, 0)]))))
    return davinci.Layout(str(path)).read_layer(1, 0)


def _length_command(layer, win, negate, both):
    """One table window asked of the command: dbu bounds as microns (exact at 1,000 dbu/um)."""
    lo = None if win["min"] is None else win["min"] / 1000
    hi = None if win["max"] is None else win["max"] / 1000
    args = (lo,) if win["exact"] else (lo, hi)
    command = layer.without_length if negate else layer.with_length
    return command(*args, both=True) if both else command(*args)


def _kept(answer, n):
    """Which of a built layer's ``n`` rows a reference answer keeps, row by row."""
    rows = set(np.asarray(answer.index_ref).tolist())
    return [i in rows for i in range(n)]                    # loop-ok: rows


def _bits(text):
    return [c == "1" for c in text]


def _window(record, win, rounded):
    """The four verdicts one engine's reading of the lengths gives.

    Parameters
    ----------
    record : dict
        One table row.
    win : dict
        One window.
    rounded : bool
        Read the reference's integer lengths rather than the exact
        squares.

    Returns
    -------
    list of bool
        one, both, not_one, not_both.
    """
    lo, hi, exact = win["min"], win["max"], win["exact"]
    if exact:
        hi = lo
    passed = []
    for edge, length in zip((record["first"], record["second"]),
                            record["lengths"]):             # loop-ok: fixed
        if rounded:
            value, low, high = length, lo, hi
        else:
            value = (edge[2] - edge[0]) ** 2 + (edge[3] - edge[1]) ** 2
            low = None if lo is None else lo * lo
            high = None if hi is None else hi * hi
        ok = low is None or value >= low
        if high is not None:
            ok = ok and (value <= high if exact else value < high)
        passed.append(ok)
    a, b = passed
    return [a or b, a and b, (not a) or (not b), (not a) and (not b)]


class TestTheKernel:
    """The reference's own API, 1,034 hand-built pairs, 23 windows."""

    def test_the_table_is_the_reference_rule_on_its_own_lengths(self):
        # THE SEMANTICS, ON THE STORED DATA: every verdict the reference
        # gave is the OR / AND of the two edges' window tests on ITS
        # integer lengths, with the inversion inside. No other reading
        # of `both` and `inverse` reproduces 23,782 verdicts.
        for rec in TABLE["pairs"]:                          # loop-ok: rows
            for win in TABLE["windows"]:                    # loop-ok: fixed
                assert _bits(rec["verdicts"][win["key"]]) == _window(rec, win, True), (
                    rec["name"], win["key"])

    @pytest.mark.parametrize("win", TABLE["windows"], ids=lambda w: w["key"])
    def test_every_hand_built_pair(self, win, tmp_path):
        # THE COMMAND on an edge-pair layer of the table's pairs (row i =
        # pair i): with_length / without_length, both or not, each verdict
        # the reference's
        from davinci.arrays import EdgePairArray
        from davinci.layer import Layer

        records = TABLE["pairs"]
        cols = [np.array([r[side][k] for r in records], dtype=np.int32)  # loop-ok: columns
                for side in ("first", "second") for k in range(4)]
        pairs = Layer.from_edge_pairs(_host_layer(tmp_path), EdgePairArray(*cols))
        mine = []
        for negate, both in ((False, False), (False, True),
                             (True, False), (True, True)):  # loop-ok: fixed
            mine.append(_kept(_length_command(pairs, win, negate, both), len(records)))
        mine = [list(row) for row in zip(*mine)]
        moved = 0
        for rec, got in zip(records, mine):                 # loop-ok: rows
            theirs = _bits(rec["verdicts"][win["key"]])
            # davinci IS the reference's reading, on every row
            assert got == theirs, (rec["name"], win["key"])
            if got != _window(rec, win, False):
                # ... and where the exact squares would have said
                # otherwise, a sloped edge's rounded length is why
                assert any(v * v != (e[2] - e[0]) ** 2 + (e[3] - e[1]) ** 2
                           for e, v in zip((rec["first"], rec["second"]), rec["lengths"]))
                moved += 1
        assert moved == sum(_window(r, win, True) != _window(r, win, False)
                            for r in records)

    def test_the_moved_count_is_pinned_and_the_divergence_is_retired(self):
        import _flatdivergence as fd

        # THE ANSWERS THE RULING MOVED, recounted from the stored
        # lengths: 665 (pair, window) rows, and not one of them a
        # divergence any more -- the registry's entry was retired with
        # the ruling, and a retired entry is not re-pinned
        count = sum(_window(r, w, True) != _window(r, w, False)
                    for r in TABLE["pairs"] for w in TABLE["windows"])
        assert count == TABLE["rounding_sensitive"] == 665
        assert "with_length" not in fd.by_command()
        assert "pair_table_sloped_rounding" in [e["case"] for e in fd.RETIRED]

    def test_a_point_edge_is_measured_at_zero(self):
        # THE EDGE FORM DROPS A DEGENERATE ROW, THE PAIR FORM DOES NOT:
        # the reference's pair filter keeps a pair with a point edge
        # under `with_length(0)`, and a pair of two points under its
        # `both` form -- measured, and held here on the named rows.
        by_name = {r["name"]: r for r in TABLE["pairs"]}
        assert by_name["point_edge_off"]["lengths"] == [0, 10]
        assert by_name["point_edge_off"]["verdicts"]["x0"] == "1010"
        assert by_name["point_point_same"]["lengths"] == [0, 0]
        assert by_name["point_point_same"]["verdicts"]["x0"] == "1100"

    def test_the_named_rows_read_as_documented(self):
        # lengths (10, 8): window [9, 11) keeps the pair by its first
        # edge alone, so `both` drops it; the inversion crosses over.
        row = next(r for r in TABLE["pairs"] if r["name"] == "perpendicular_apart")
        assert row["lengths"] == [10, 8]
        assert row["verdicts"]["w9_11"] == "1010"
        assert row["verdicts"]["x10"] == "1010"
        assert row["verdicts"]["w0_nil"] == "1100"


# ----------------------------------------------------------- the edges

def _edge_table():
    """The hand-built EDGE table, the reference's own API's answers."""
    import json
    import os

    path = os.path.join(pc.DATA, "with_length", "klayout_0_30_9_edge_table.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


EDGES = _edge_table()


def _edge_window(record, win, rounded):
    """One reading of one edge's length against one window.

    Parameters
    ----------
    record : dict
        One table row.
    win : dict
        One window.
    rounded : bool
        Read the reference's integer length rather than the exact
        squares.

    Returns
    -------
    bool
        Whether the edge is in the window.
    """
    lo, hi = win["min"], win["min"] if win["exact"] else win["max"]
    if rounded:
        value, low, high = record["length"], lo, hi
    else:
        e = record["edge"]
        value = (e[2] - e[0]) ** 2 + (e[3] - e[1]) ** 2
        low = None if lo is None else lo * lo
        high = None if hi is None else hi * hi
    ok = low is None or value >= low
    if high is not None:
        ok = ok and (value <= high if win["exact"] else value < high)
    return ok


class TestTheEdgeTable:
    """The reference's own API, 1,857 hand-built edges, 23 windows."""

    def test_the_fixture_is_pinned_by_binary_path(self):
        assert EDGES["klayout"] == "0.30.9"
        assert EDGES["binary"].endswith("/.local/opt/klayout/klayout")
        assert EDGES["version_line"] == "KLayout 0.30.9"
        assert EDGES["windows"] == TABLE["windows"]
        assert EDGES["verdict_order"] == ["with", "without"]
        assert len(EDGES["edges"]) == 1857

    def test_the_edges_are_the_pairs_live_edges(self):
        # POINTS ARE LEFT OUT: a raw RBA::Edges keeps a hand-inserted
        # point under with_length(0), where the reader that feeds the
        # edge form compresses it away -- a question about degenerate
        # rows, pinned on a ring in group 5, not about the window
        pair_edges = {tuple(r[k]) for r in TABLE["pairs"] for k in ("first", "second")}
        seen = set()
        for rec in EDGES["edges"]:                          # loop-ok: rows
            e = tuple(rec["edge"])
            assert e in pair_edges and e not in seen
            assert (e[0], e[1]) != (e[2], e[3])
            seen.add(e)
        live = {e for e in pair_edges if (e[0], e[1]) != (e[2], e[3])}
        assert seen == live

    def test_the_table_is_the_reference_rule_on_its_own_lengths(self):
        # `with` is the window on the rounded integer and `without` its
        # complement -- over live edges, which is all of them here
        for rec in EDGES["edges"]:                          # loop-ok: rows
            for win in EDGES["windows"]:                    # loop-ok: fixed
                want = _edge_window(rec, win, True)
                assert rec["verdicts"][win["key"]] == ("10" if want else "01"), (
                    rec["name"], win["key"])

    @pytest.mark.parametrize("win", EDGES["windows"], ids=lambda w: w["key"])
    def test_every_hand_built_edge(self, win, tmp_path):
        # THE COMMAND on the table's edges as their own rows (raw: a merge
        # would join collinear edges), each verdict the reference's
        from davinci.arrays import EdgeArray
        from davinci.layer import Layer

        records = EDGES["edges"]
        cols = [np.array([r["edge"][k] for r in records], dtype=np.int32)  # loop-ok: columns
                for k in range(4)]
        edges = Layer.from_edge_array(
            _host_layer(tmp_path), EdgeArray(np.arange(len(records), dtype=np.int64), *cols)).raw()
        mine = []
        for negate in (False, True):                         # loop-ok: fixed
            mine.append(_kept(_length_command(edges, win, negate, False), len(records)))
        mine = [list(row) for row in zip(*mine)]
        moved = 0
        for rec, got in zip(records, mine):                  # loop-ok: rows
            theirs = _bits(rec["verdicts"][win["key"]])
            # davinci IS the reference's reading, on every edge
            assert got == theirs, (rec["name"], win["key"])
            if got[0] != _edge_window(rec, win, False):
                e, v = rec["edge"], rec["length"]
                assert v * v != (e[2] - e[0]) ** 2 + (e[3] - e[1]) ** 2
                moved += 1
        assert moved == sum(_edge_window(r, win, True) != _edge_window(r, win, False)
                            for r in records)

    def test_the_moved_count_is_pinned(self):
        count = sum(_edge_window(r, w, True) != _edge_window(r, w, False)
                    for r in EDGES["edges"] for w in EDGES["windows"])
        assert count == EDGES["rounding_sensitive"] == 628

    def test_the_named_edges_read_as_the_reference_does(self):
        # (0, 0) -> (30, 30) is 42.43 dbu and reads 42, so it is not in
        # [50, 100); (0, 0) -> (40, 30) is exactly 50 and is. (0, 0) ->
        # (10, 10) is 14.14, reads 14, and the exact form x14 keeps it
        # where the squares never could.
        by_name = {r["name"]: r for r in EDGES["edges"]}
        assert by_name["sloped_45_anti/first"]["length"] == 42
        assert by_name["sloped_45_anti/first"]["verdicts"]["w50_100"] == "01"
        assert by_name["sloped_345_anti/first"]["length"] == 50
        assert by_name["sloped_345_anti/first"]["verdicts"]["w50_100"] == "10"
        assert by_name["crossing_x/first"]["length"] == 14
        assert by_name["crossing_x/first"]["verdicts"]["x14"] == "10"
