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
"""``evaluate_nets`` over an EMPTY layer: no nets, no rows, no error.

IHP's antenna deck derives its gate layer from poly and active; a layout
that draws metal but no transistor (the deck's own ``metal1.gds`` unit
case) has an empty gate layer, and every Ant rule is an ``evaluate_nets``
chain with that gate as the primary. The flat route used to raise
there: ``nets(gate)`` answers an empty layer with an empty net column,
and its ``merged()`` returned a new empty owner WITHOUT that column, so
the per-net context read ``net_ids`` as None.

The fixture is ``data/antenna_hier`` (five placed gates, poly, contact,
metal1 and a diode), with 40/0 -- a layer the file does not draw --
connected to metal1 and to the gate. The answers are KLayout 0.30.9's
``LayoutToNetlist.evaluate_nets`` on this file, deep and flat alike:

- the empty layer as the primary: 0 rows for the ratio and 0 for the
  diode flag;
- the empty layer as the only secondary of the ratio: all 5 gates, each
  with ``r`` 0 (the reference emits a gate whose net carries none of the
  secondary, with its ratio zero).
"""

import contextlib

import pytest

import _cmdantenna as ca
import _cmdconn as cc
from davinci.settings import settings

FIXTURE = ca.load("antenna_hier")

#: The layer the fixture never draws.
EMPTY = (40, 0)

RATIO = "put('r', area(m) / area)"
DIODE = "put('has_diode', area(d) > 0.16 ? 1 : 0)"
SELECT = "value('has_diode') == 0 && value('r') >= 25"


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The fixture in one container, its layers and the empty one read.

    Returns
    -------
    dict
        Short layer name to the read layer, ``e`` for 40/0, plus
        ``layout``.
    """
    root = tmp_path_factory.mktemp("evnempty" + request.param)
    layout = ca.opened(FIXTURE, str(root), request.param)
    found = cc.layers(FIXTURE, layout)
    found["e"] = layout.read_layer(*EMPTY)
    found["layout"] = layout
    return found


@contextlib.contextmanager
def extracted(opened, threshold):
    """The fixture's connects plus the empty layer on metal1 and the gate.

    Parameters
    ----------
    opened : dict
        From the ``opened`` fixture.
    threshold : float
        ``settings.flat_ratio_force_flattening`` for the block: at 0.0
        every layer takes the flat route; at 0.99 this case's layers
        (ratio 0.43) stay deep.

    Yields
    ------
    tuple
        ``(connectivity, layers)``, extracted.
    """
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = threshold
    try:
        conn = cc.connected(FIXTURE, opened, opened["layout"])
        conn.connect(opened["e"], opened["m1"])
        conn.connect(opened["e"], opened["g"])
        conn.extract()
        yield conn, opened
    finally:
        settings.flat_ratio_force_flattening = was


@pytest.fixture(params=[0.0, 0.99], ids=["flat", "deep"])
def connected(request, opened):
    """:func:`extracted` on the flat and on the deep route.

    Yields
    ------
    tuple
        ``(connectivity, layers)``, extracted.
    """
    with extracted(opened, request.param) as got:
        yield got


def chain(conn, primary, metal, diode):
    """The deck's Ant chain: ratio, diode flag ``into`` it, merged, selected.

    Returns
    -------
    tuple
        The accumulator, its ``merged_props`` and the selection.
    """
    acc = conn.evaluate_nets(primary_layer=primary,
                             secondary_layers={"m": metal}, expression=RATIO)
    acc = conn.evaluate_nets(primary_layer=primary,
                             secondary_layers={"d": diode}, expression=DIODE,
                             into=acc)
    joined = acc.merged_props()
    return acc, joined, joined.selected_if(SELECT)


def test_an_empty_primary_has_no_rows(connected):
    conn, found = connected
    acc, joined, hit = chain(conn, found["e"], found["m1"], found["d1"])
    assert (int(acc.size), int(joined.size), int(hit.size)) == (0, 0, 0)


def test_an_empty_primary_alone_has_no_rows(connected):
    conn, found = connected
    acc, joined, hit = chain(conn, found["e"], found["e"], found["e"])
    assert (int(acc.size), int(joined.size), int(hit.size)) == (0, 0, 0)


def test_an_empty_secondary_gives_every_gate_a_zero_ratio(connected):
    conn, found = connected
    got = conn.evaluate_nets(primary_layer=found["g"],
                             secondary_layers={"m": found["e"]},
                             expression=RATIO)
    flat = got.as_flat()
    values = [dict(v) for v in ca.values_of(flat)]
    assert len(values) == 5
    assert all(v.get("r") == "0" for v in values)


def test_an_empty_secondary_selects_nothing(connected):
    conn, found = connected
    _, joined, hit = chain(conn, found["g"], found["e"], found["d1"])
    assert int(joined.size) == 5
    assert int(hit.size) == 0


def test_the_flat_merge_of_empty_nets_keeps_its_net_column(opened):
    # The flat route's per-net context reads this column; the deep route
    # builds its rings from the extraction's copies instead.
    with extracted(opened, 0.0) as (conn, found):
        rings = conn.nets(found["e"]).merged()
    assert int(rings.size) == 0
    assert rings.net_ids is not None
    assert len(rings.net_ids) == 0      # numpy on a CPU run's host nets, else a tensor
