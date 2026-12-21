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
"""A stack grown by ``connect`` between extractions: the extension equals a fresh extraction.

On the C++ route a deep stack's nets are extracted flat
(:func:`davinci.cppnets.stack_nets`). When an extraction follows a
``connect`` that only added pairs (and layers) to the one before it, the
route joins the new pairs alone and merges the earlier nets through them
(:func:`davinci.cppnets.extend_stack_nets`) -- the IHP antenna deck's
thirteen stages, each one metal or via more. What is pinned: after every
stage the labels, the net count, the copy components, the torn rows and
the bounds are EXACTLY those of a new connectivity given the same
declarations at once, numbering included; the extension was taken (not
silently refused); and a declaration that rewrites labels (a global net)
is never extended.

``data/antenna_hier`` places one unit five times -- twice plainly, once
rotated, and as a 2x1 array -- with a strap in the top cell on one
placement's metal: the unit's stored rows take several nets (torn), which
is the case an extension must re-read.
"""

import numpy as np
import pytest

import _cmdantenna as ca
from davinci import cppnets
from davinci.settings import settings

FIXTURE = ca.load("antenna_hier")

# EVERY ROUTE: the module's `opened` layout is extracted on the session's
# own route before a test pins the C++ one, so each route session runs them.

#: The deck's own growth: each entry is one stage's new connects.
STAGES = [[("p", "g"), ("p", "c")], [("c", "m1")], [("d1", "c")]]


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The case in one container, its layers read once per module.

    Returns
    -------
    dict
        Short layer name to the read layer, plus ``layout``.
    """
    import _cmdconn as cc

    root = tmp_path_factory.mktemp("connext" + request.param)
    layout = ca.opened(FIXTURE, str(root), request.param)
    found = cc.layers(FIXTURE, layout)
    found["layout"] = layout
    return found


@pytest.fixture()
def cpp_deep():
    """Every layer of this case deep (its ratio is 0.43).

    Yields
    ------
    None
        The settings are restored on exit.
    """
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def nets_of(conn):
    """What an extraction answers, as plain arrays.

    Parameters
    ----------
    conn : davinci.connectivity.Connectivity
        Extracted on the C++ deep route.

    Returns
    -------
    tuple
        The net count, then per layer its labels, then the copy
        components, the torn rows, the row bounds and the copy bounds.
    """
    copies = conn._copies
    return (conn._n_nets, [np.asarray(lab) for lab in conn._labels],
            np.asarray(copies["comp"]), np.asarray(copies["torn"]),
            np.asarray(copies["bounds"]), list(copies["cbounds"]))


def assert_same(got, want):
    """Two :func:`nets_of` answers, value for value."""
    assert got[0] == want[0]
    assert len(got[1]) == len(want[1])
    for mine, theirs in zip(got[1], want[1]):
        np.testing.assert_array_equal(mine, theirs)
    for mine, theirs in zip(got[2:5], want[2:5]):
        np.testing.assert_array_equal(mine, theirs)
    assert got[5] == want[5]


def spied(monkeypatch):
    """Count the extension's calls and how many answered.

    Returns
    -------
    list
        One bool per call: whether it answered (not refused).
    """
    calls = []
    real = cppnets.extend_stack_nets

    def counted(*args):
        """The real extension, recorded."""
        got = real(*args)
        calls.append(got is not None)
        return got

    monkeypatch.setattr(cppnets, "extend_stack_nets", counted)
    return calls


def test_each_stage_extends_to_a_fresh_extraction(opened, cpp_deep, monkeypatch):
    layout = opened["layout"]
    calls = spied(monkeypatch)
    conn = layout.connectivity()
    declared = []
    for stage in STAGES:                                    # loop-ok: stages
        for a, b in stage:                                  # loop-ok: args
            conn.connect(opened[a], opened[b])
            declared.append((a, b))
        conn.extract()
        assert conn._cpp == "deep"
        fresh = layout.connectivity()
        for a, b in declared:                               # loop-ok: args
            fresh.connect(opened[a], opened[b])
        fresh.extract()
        assert_same(nets_of(conn), nets_of(fresh))
    # the first stage has nothing to extend; every later one extended
    assert calls == [True] * (len(STAGES) - 1)
    # and a row of this case is torn at the end, so the re-read was needed
    assert bool(np.asarray(conn._copies["torn"]).any())


def test_the_ratios_are_the_fresh_extractions(opened, cpp_deep):
    """``evaluate_nets`` over an extended extraction answers as over a fresh one."""
    layout, g = opened["layout"], opened["g"]
    conn = layout.connectivity()
    for stage in STAGES[:-1]:                               # loop-ok: stages
        for a, b in stage:                                  # loop-ok: args
            conn.connect(opened[a], opened[b])
        conn.extract()
    grown = conn.evaluate_nets(primary_layer=g, secondary_layers={"m": opened["m1"]},
                               expression="put('r', area(m) / area)")
    fresh = layout.connectivity()
    for stage in STAGES[:-1]:                               # loop-ok: stages
        for a, b in stage:                                  # loop-ok: args
            fresh.connect(opened[a], opened[b])
    fresh.extract()
    want = fresh.evaluate_nets(primary_layer=g, secondary_layers={"m": opened["m1"]},
                               expression="put('r', area(m) / area)")
    gx, gy, gs, _ = grown.row_vertices()
    wx, wy, ws, _ = want.row_vertices()
    for mine, theirs in ((gx, wx), (gy, wy), (gs, ws)):      # loop-ok: columns
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    np.testing.assert_array_equal(np.asarray(grown._props.column("r")),
                                  np.asarray(want._props.column("r")))


#: One ``evaluate_nets`` per stage, as the deck accumulates them: the
#: secondary is the stage's new layer; the last program reads perimeters.
PROGRAMS = [("c", "put('r0', area(s) / area)"),
            ("m1", "put('r1', area(s) / area)"),
            ("d1", "put('r2', area(s) / area); put('q', perimeter(s) + perimeter)")]


def accumulated(opened, monkeypatch):
    """The deck's chain over :data:`STAGES`, one answer per stage.

    Returns
    -------
    list of tuple
        Per stage: the answer's vertices, frames, nets and props columns,
        and the perimeter measurements the stage made (per-component
        totals, ``_port_p5_cmds.component_totals``, asked with a
        perimeter).
    list of tuple
        Per stage, the primary rings the extraction held (stream, net).
    """
    from davinci import _port_p5_cmds as P5

    totals = []
    real = P5.component_totals

    def counted(copies, k, n_comp, comp, perimeter=True):
        """The real per-component totals, counted when they measure a perimeter."""
        if perimeter:
            totals.append(1)
        return real(copies, k, n_comp, comp, perimeter=perimeter)

    monkeypatch.setattr(P5, "component_totals", counted)
    conn, acc, answers, held = opened["layout"].connectivity(), None, [], []
    for stage, (name, program) in zip(STAGES, PROGRAMS):    # loop-ok: stages
        for a, b in stage:                                  # loop-ok: args
            conn.connect(opened[a], opened[b])
        conn.extract()
        before = len(totals)
        acc = conn.evaluate_nets(primary_layer=opened["g"],
                                 secondary_layers={"s": opened[name]},
                                 expression=program, into=acc)
        x, y, s, _ = acc.row_vertices()
        props = {k: np.asarray(acc._props.column(k))         # loop-ok: columns
                 for k in ("r0", "r1", "r2", "q") if acc._props.column(k) is not None}
        answers.append((np.asarray(x), np.asarray(y), np.asarray(s),
                        np.asarray(acc._polygon_array.cell_trans_id),
                        np.asarray(getattr(acc, "_net", [])), props,
                        len(totals) - before))
        held.append(dict(conn._copies.get("primary_rings", {})))
    return answers, held


def test_the_held_primary_answers_as_a_fresh_merge(opened, cpp_deep, monkeypatch):
    """Rings merged once and carried across extensions equal a fresh merge per stage."""
    from davinci._port_p5_cmds import _set_held_primary

    got, held = accumulated(opened, monkeypatch)
    was = _set_held_primary(False)
    try:
        want, fresh_held = accumulated(opened, monkeypatch)
    finally:
        _set_held_primary(was)
    for mine, theirs in zip(got, want):                     # loop-ok: stages
        for a, b in zip(mine[:5], theirs[:5]):              # loop-ok: columns
            np.testing.assert_array_equal(a, b)
        assert mine[5].keys() == theirs[5].keys()
        for key in mine[5]:                                 # loop-ok: columns
            np.testing.assert_array_equal(mine[5][key], theirs[5][key])
    # merged once: every stage's held rings are the first stage's tensors,
    # under that stage's nets, and nothing is held with the switch off
    k = next(iter(held[0]))
    assert all(h[k]["stream"][0] is held[0][k]["stream"][0] for h in held)
    assert not any(fresh_held)
    # a perimeter is computed only by the program that reads one: the
    # primary's and the secondary's, at the last stage alone
    assert [a[6] for a in got] == [0, 0, 2]
    assert [a[6] for a in want] == [0, 0, 2]


def test_a_deferred_column_is_refused():
    from davinci.expressions import Context, Deferred, compile_expression

    made = []

    def make():
        """A column, counted."""
        made.append(1)
        return np.array([2.0, 4.0])

    ctx = Context(2, scalars={"area": np.array([1.0, 2.0]), "perimeter": Deferred(make)},
                  keyed={"area": {"m": Deferred(make)}, "perimeter": {}})
    with pytest.raises(TypeError, match=r"^an expression context holds values, not computations: "
                                        r"scalars\['perimeter'\]$"):
        compile_expression("put('a', area(m) / area)").run(ctx)
    assert made == [] and ctx.written == {}


def test_a_global_net_is_never_extended(opened, cpp_deep, monkeypatch):
    layout = opened["layout"]
    calls = spied(monkeypatch)
    conn = layout.connectivity()
    for a, b in STAGES[0]:                                  # loop-ok: args
        conn.connect(opened[a], opened[b])
    conn.connect_global(opened["d1"], "SUB")
    conn.extract()
    conn.connect(opened["c"], opened["m1"])
    conn.extract()
    assert calls == []


def _antenna_answer(hit):
    """An antenna answer's rings and values, as plain arrays."""
    x, y, sizes, _off = hit.row_vertices()
    out = [np.asarray(col) for col in (x, y, sizes)]
    props = hit._props
    if props is not None:
        out += [np.asarray(props.column(name))              # loop-ok: columns
                for name in sorted(props.names())]
    return out


def test_carried_antenna_totals_equal_a_fresh_merge(opened, cpp_deep, monkeypatch):
    """Per-net totals kept before an extension are carried into its nets,
    and the grown stack's antenna answers are a fresh connectivity's. The
    checked layer's totals, asked at its own stage, are dropped at an
    extension instead of carried."""
    import davinci

    layout = opened["layout"]
    calls = spied(monkeypatch)
    g, p = opened["g"], opened["p"]
    conn = layout.connectivity()
    for a, b in STAGES[0]:                                  # loop-ok: args
        conn.connect(opened[a], opened[b])
    conn.extract()
    # keep the gate's and the field poly's totals, perimeters included
    conn.antenna_check(davinci.area_and_perimeter(g, 0.25),
                       davinci.perimeter_only(p, 0.5), 0.5)
    gk, pk = (conn._index_of(lay, "test") for lay in (g, p))  # loop-ok: args
    declared = list(STAGES[0])
    for stage in STAGES[1:]:                                # loop-ok: stages
        for a, b in stage:                                  # loop-ok: args
            conn.connect(opened[a], opened[b])
            declared.append((a, b))
        conn.extract()
        copies = conn._copies
        # the checked layer's totals (asked at its own stage) are not
        # carried; the gate's are
        assert pk not in copies["kept_totals"]
        assert gk in copies["kept_totals"]
        grown = conn.antenna_check(davinci.area_and_perimeter(g, 0.25),
                                   davinci.perimeter_only(p, 0.5), 0.5)
        other = layout.connectivity()
        for a, b in declared:                               # loop-ok: args
            other.connect(opened[a], opened[b])
        other.extract()
        want = other.antenna_check(davinci.area_and_perimeter(g, 0.25),
                                   davinci.perimeter_only(p, 0.5), 0.5)
        for mine, theirs in zip(_antenna_answer(grown),     # loop-ok: columns
                                _antenna_answer(want)):
            np.testing.assert_array_equal(mine, theirs)
    # every later stage was an extension (the carry was exercised)
    assert calls == [True] * (len(STAGES) - 1)
