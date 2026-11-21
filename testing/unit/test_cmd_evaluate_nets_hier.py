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
"""IHP's cumulative antenna chain on a HIERARCHY: the ratios survive the merge.

The Ant.b/d/e/f rules are ``evaluate_nets`` per net into one accumulator
(a ratio, a diode flag), ``merged_props`` over it, and ``selected_if``
on the values. On a hierarchical layout the accumulator's rows sit in
their cells' frames, and on the flat route the merge reads the layer's
flattened view -- which used to be built without the property columns,
so ``merged_props`` returned bare rings, every value read as absent and
every rule selected nothing (0 markers on the IHP test chip
FMD_QNC_trident_esd_teststructures, where KLayout 0.30.9 reports 33).
And the accumulator lines its answers up by ROW POSITION, while the deep
primary used to list its rings in net order, which every new connect
renumbers: the right count of markers then landed on the wrong gates.

``data/antenna_hier`` places one unit (a 1 um^2 gate, poly, contact,
30 um^2 of metal1) five times -- twice plainly, once rotated by 180
degrees, and as a 2x1 array -- with, in the top cell, a 20 um^2 strap on
the first placement's metal and 4 um^2 of metal plus a 6 um^2 diode on
the second's. The answer below is KLayout 0.30.9's, measured in deep
AND in flat mode on this fixture (the two agree): per gate, by its
lower-left corner in dbu, the ratio of metal1 to gate area and the diode
flag; ``value('r') >= 25`` without a diode selects four gates, with one
a single gate.
"""

import contextlib

import pytest

import _cmdantenna as ca
from davinci.settings import settings

FIXTURE = ca.load("antenna_hier")

#: KLayout 0.30.9's rows of ``(r + d).merged_props``, deep and flat alike.
EXPECTED = {
    (0, 0): {"has_diode": "0", "r": "50"},
    (20000, 0): {"has_diode": "1", "r": "34"},
    (60000, 39000): {"has_diode": "0", "r": "30"},
    (80000, 0): {"has_diode": "0", "r": "30"},
    (100000, 0): {"has_diode": "0", "r": "30"},
}
#: The gates each selection keeps, as KLayout 0.30.9 answers it.
SELECTED = {
    "value('has_diode') == 0 && value('r') >= 25":
        {(0, 0), (60000, 39000), (80000, 0), (100000, 0)},
    "value('has_diode') == 1 && value('r') >= 25": {(20000, 0)},
}


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The case in one container, its layers read once per module.

    Returns
    -------
    dict
        Short layer name to the read layer, plus ``layout``.
    """
    import _cmdconn as cc

    root = tmp_path_factory.mktemp("evnhier" + request.param)
    layout = ca.opened(FIXTURE, str(root), request.param)
    found = cc.layers(FIXTURE, layout)
    found["layout"] = layout
    return found


@pytest.fixture(params=[0.0, 0.99], ids=["flat", "deep"])
def accumulated(request, opened):
    """The deck's accumulator, built under one flatten threshold.

    At 0.0 every layer is above the threshold, so the merge takes the
    flat route over the accumulator's flattened view -- the route that
    lost the properties; at 0.99 this case's layers (ratio 0.43) stay
    deep.

    Yields
    ------
    davinci.layer.Layer
        ``evaluate_nets`` for the ratio, then the diode flag ``into``
        the same layer, exactly as the IHP deck chains them.
    """
    import _cmdconn as cc

    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = request.param
    try:
        conn = cc.connected(FIXTURE, opened, opened["layout"])
        conn.extract()
        acc = conn.evaluate_nets(primary_layer=opened["g"],
                                 secondary_layers={"m": opened["m1"]},
                                 expression="put('r', area(m) / area)")
        acc = conn.evaluate_nets(
            primary_layer=opened["g"], secondary_layers={"d": opened["d1"]},
            expression="put('has_diode', area(d) > 0.16 ? 1 : 0)", into=acc)
        yield acc
    finally:
        settings.flat_ratio_force_flattening = was


def rows_by_corner(layer):
    """A result's rows keyed by their lower-left corner, with their values.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon result, flat or deep.

    Returns
    -------
    dict
        ``(x, y)`` in dbu to the row's properties, name to the
        reference's ``%.12g`` spelling.
    """
    flat = layer.as_flat()
    values = ca.values_of(flat)
    out = {}
    for row in range(int(flat.size)):                       # loop-ok: rows
        vertices = flat.vertices_of(row)
        corner = (int(vertices[:, 0].min()), int(vertices[:, 1].min()))
        out[corner] = dict(values[row])
    return out


def test_merged_props_keeps_every_ratio(accumulated):
    assert rows_by_corner(accumulated.merged_props()) == EXPECTED


@pytest.mark.parametrize("condition", sorted(SELECTED))
def test_selected_if_reads_the_ratios(accumulated, condition):
    chosen = accumulated.merged_props().selected_if(condition)
    assert set(rows_by_corner(chosen)) == SELECTED[condition]


@pytest.mark.parametrize("threshold", [0.0, 0.99], ids=["flat", "deep"])
def test_a_growing_stack_keeps_each_column_on_its_gate(opened, threshold):
    """The deck's own shape: a connect between two accumulated answers.

    The contact ratio is taken before metal1 and the diode are
    connected, the metal ratio and the diode flag after; every new
    connect renumbers the nets, and the rows must still be the same
    gates. KLayout 0.30.9, deep and flat alike: ``rc`` 0.36 on every
    gate beside the ``EXPECTED`` values.
    """
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = threshold
    try:
        g, m1, d1 = opened["g"], opened["m1"], opened["d1"]
        conn = opened["layout"].connectivity()
        conn.connect(opened["p"], g)
        conn.connect(opened["p"], opened["c"])
        conn.extract()
        acc = conn.evaluate_nets(primary_layer=g,
                                 secondary_layers={"x": opened["c"]},
                                 expression="put('rc', area(x) / area)")
        conn.connect(opened["c"], m1)
        conn.connect(d1, opened["c"])
        conn.extract()
        acc = conn.evaluate_nets(primary_layer=g, secondary_layers={"m": m1},
                                 expression="put('r', area(m) / area)",
                                 into=acc)
        acc = conn.evaluate_nets(
            primary_layer=g, secondary_layers={"d": d1},
            expression="put('has_diode', area(d) > 0.16 ? 1 : 0)", into=acc)
        got = rows_by_corner(acc.merged_props())
    finally:
        settings.flat_ratio_force_flattening = was
    assert got == {corner: dict(values, rc="0.36")
                   for corner, values in EXPECTED.items()}


@contextlib.contextmanager
def flatten_threshold(value):
    """Run a block under one ``flat_ratio_force_flattening``.

    Parameters
    ----------
    value : float
        0.0 sends every layer of this case to the flat route; 0.99
        keeps them deep (their ratio is 0.43).

    Yields
    ------
    None
        The previous threshold is restored on exit.
    """
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = value
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def deep_ratio(opened):
    """The metal1 ratio, built deep, and the connectivity it came from.

    Parameters
    ----------
    opened : dict
        The module fixture.

    Returns
    -------
    tuple
        ``(connectivity, answer)``; the answer carries ``r`` only.
    """
    import _cmdconn as cc

    with flatten_threshold(0.99):
        conn = cc.connected(FIXTURE, opened, opened["layout"])
        conn.extract()
        acc = conn.evaluate_nets(primary_layer=opened["g"],
                                 secondary_layers={"m": opened["m1"]},
                                 expression="put('r', area(m) / area)")
    return conn, acc


def with_diode(conn, opened, acc):
    """The diode flag accumulated onto ``acc``, built deep.

    Parameters
    ----------
    conn : davinci.connectivity.Connectivity
        The connectivity ``acc`` came from.
    opened : dict
        The module fixture.
    acc : davinci.layer.Layer
        An earlier answer over the gates.

    Returns
    -------
    davinci.layer.Layer
        The new answer, carrying ``acc``'s columns and ``has_diode``.
    """
    with flatten_threshold(0.99):
        return conn.evaluate_nets(
            primary_layer=opened["g"], secondary_layers={"d": opened["d1"]},
            expression="put('has_diode', area(d) > 0.16 ? 1 : 0)", into=acc)


class TestACachedViewDoesNotHideALaterColumn:
    """A view cached on an answer is rebuilt once its columns change.

    A hierarchical answer caches its flattened view (every flat-route
    command reads that instead of the rows) and its merged view, each
    with a copy of the property columns. A column written after either
    was built used to be missing from every later flat-route command:
    ``merged_props`` returned the old names, and a ``selected_if`` on the
    new one would have selected nothing. The answer is built deep and
    read on the flat route, as on a large hierarchical design.
    """

    def test_a_flat_view_between_two_accumulated_answers(self, opened):
        conn, acc = deep_ratio(opened)
        with flatten_threshold(0.0):
            acc.as_flat()
        acc = with_diode(conn, opened, acc)
        with flatten_threshold(0.0):
            got = rows_by_corner(acc.merged_props())
        assert got == EXPECTED

    def test_a_merge_between_two_accumulated_answers(self, opened):
        conn, acc = deep_ratio(opened)
        with flatten_threshold(0.0):
            early = rows_by_corner(acc.merged_props())
        acc = with_diode(conn, opened, acc)
        with flatten_threshold(0.0):
            got = rows_by_corner(acc.merged_props())
        assert early == {corner: {"r": values["r"]}
                         for corner, values in EXPECTED.items()}
        assert got == EXPECTED

    def test_a_flat_view_before_an_in_place_evaluate(self, opened):
        conn, acc = deep_ratio(opened)
        acc = with_diode(conn, opened, acc)
        with flatten_threshold(0.0):
            acc.as_flat()
            acc.evaluate("put('z', 7)", {}, True)
            got = rows_by_corner(acc.merged_props())
        assert got == {corner: dict(values, z="7")
                       for corner, values in EXPECTED.items()}

    def test_a_merge_before_an_in_place_evaluate(self, opened):
        conn, acc = deep_ratio(opened)
        acc = with_diode(conn, opened, acc)
        with flatten_threshold(0.0):
            acc.merged_props()
            acc.evaluate("put('z', 7)", {}, True)
            got = rows_by_corner(acc.merged_props())
            chosen = acc.merged_props().selected_if("value('z') == 7")
        assert got == {corner: dict(values, z="7")
                       for corner, values in EXPECTED.items()}
        assert set(rows_by_corner(chosen)) == set(EXPECTED)


@pytest.mark.parametrize("threshold, join", [(0.0, "rows"), (0.99, "images")],
                         ids=["flat", "deep"])
def test_into_is_read_and_a_new_answer_returned(opened, threshold, join):
    """What a caller of ``into=`` can rely on, on both joins.

    The contact ratio is taken before metal1 and the diode are connected,
    and the second call accumulates into the first. The C++ route extracts
    the nets flat, so even a deep primary is the five top-cell rings on
    both calls and the second joins row by row. Either way the earlier
    answer is left exactly as it was and the new one carries both columns.
    """
    g, c, m1, d1 = opened["g"], opened["c"], opened["m1"], opened["d1"]
    with flatten_threshold(threshold):
        conn = opened["layout"].connectivity()
        conn.connect(opened["p"], g)
        conn.connect(opened["p"], c)
        conn.extract()
        first = conn.evaluate_nets(primary_layer=g,
                                   secondary_layers={"x": c},
                                   expression="put('rc', area(x) / area)")
        size, props = first.size, first.props
        conn.connect(c, m1)
        conn.connect(d1, c)
        conn.extract()
        second = conn.evaluate_nets(primary_layer=g,
                                    secondary_layers={"m": m1},
                                    expression="put('r', area(m) / area)",
                                    into=first)
        got = rows_by_corner(second.merged_props())
    assert second is not first
    assert (first.size, first.props) == (size, props)
    assert got == {corner: {"r": values["r"], "rc": "0.36"}
                   for corner, values in EXPECTED.items()}


@pytest.mark.parametrize("threshold", [0.0, 0.99], ids=["flat", "deep"])
def test_the_accumulator_is_checked_without_building_its_layer(opened, threshold, monkeypatch):
    """``into=`` checks that the accumulator's rows are this call's rings, vertex for vertex (1.2.0's
    ``_same_rings``). On the C++ route the accumulator is a hollow answer: its rows are read from its region's
    ring stream, never by building the whole layer (W324: no materialise of it, no fallback read), and the
    chain still answers KLayout's values."""
    import _cmdconn as cc
    from davinci import connectivity as C
    from davinci.cpproute import CppLayer

    built = []
    real = CppLayer._cpp_materialise

    def counted(self):
        built.append(self)
        return real(self)

    with flatten_threshold(threshold):
        conn = cc.connected(FIXTURE, opened, opened["layout"])
        conn.extract()
        first = conn.evaluate_nets(primary_layer=opened["g"], secondary_layers={"m": opened["m1"]},
                                   expression="put('r', area(m) / area)")
        before = dict(C.MATERIALISED_ACCUMULATORS)
        monkeypatch.setattr(CppLayer, "_cpp_materialise", counted)
        second = conn.evaluate_nets(primary_layer=opened["g"], secondary_layers={"d": opened["d1"]},
                                    expression="put('has_diode', area(d) > 0.16 ? 1 : 0)", into=first)
        monkeypatch.setattr(CppLayer, "_cpp_materialise", real)
        got = rows_by_corner(second.merged_props())
    assert not any(layer is first for layer in built)
    assert C.MATERIALISED_ACCUMULATORS == before
    assert got == EXPECTED


def test_merged_props_reads_the_merges_own_groups(accumulated):
    """The merged answer's joined values and its net column come from the group table the merge hands back, as
    1.2.0 read its merge's group table for both: no contributor walk at all (W324); the values are KLayout's."""
    from davinci import _kernel

    _kernel.port_p2_contributor_walks(reset=True)
    _kernel.port_p2_merge_group_work(reset=True)
    merged = accumulated.merged_props()
    walks = _kernel.port_p2_contributor_walks(reset=True)
    handbacks = _kernel.port_p2_merge_group_work(reset=True)[0]
    if accumulated._net is not None:
        assert walks == 0
        assert handbacks == 1
        assert merged._net is not None and len(merged._net) == merged.size
    assert rows_by_corner(merged) == EXPECTED


def test_a_held_contributor_table_answers_what_two_walks_did():
    """``port_p2_merged_properties`` and ``port_p2_merge_members`` over one held table answer exactly what each
    answered walking its own, and a table of the other kind is refused."""
    import numpy as np

    from davinci import _kernel
    from davinci.props import Props

    boxes = [(0, 0, 10, 10), (5, 5, 20, 20), (40, 0, 50, 10), (50, 0, 60, 10), (100, 100, 110, 110)]
    x = np.array([v for b in boxes for v in (b[0], b[2], b[2], b[0])], dtype=np.int32)
    y = np.array([v for b in boxes for v in (b[1], b[1], b[3], b[3])], dtype=np.int32)
    sizes = np.full(len(boxes), 4, dtype=np.int64)
    source = _kernel.Region.from_rings(0, x, y, sizes, merge=False)
    merged = _kernel.port_p2_merge(source, 1)
    props = Props(len(boxes))
    props.put("w", np.array([1.0, 7.0, 2.0, 3.0, 5.0]))
    alone = (_kernel.port_p2_merged_properties(source, merged, props).as_dict(),
             _kernel.port_p2_merge_members(source, merged).tolist())
    _kernel.port_p2_contributor_walks(reset=True)
    held = _kernel.port_p2_contributors(source, merged)
    shared = (_kernel.port_p2_merged_properties(source, merged, props, False, held).as_dict(),
              _kernel.port_p2_merge_members(source, merged, held).tolist())
    assert _kernel.port_p2_contributor_walks(reset=True) == 1
    assert {k: list(v) for k, v in shared[0].items()} == {k: list(v) for k, v in alone[0].items()}
    assert shared[1] == alone[1]
    assert sorted(alone[0]["w"]) == [3.0, 5.0, 7.0]
    with pytest.raises(ValueError):
        _kernel.port_p2_merged_properties(source, merged, props, True, held)
