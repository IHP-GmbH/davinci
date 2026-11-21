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
"""``props_eq`` / ``props_ne`` distance checks on the C++ route, against KLayout 0.30.9.

THE SCENE. Layers A 1/0 (checked), C 2/0 (contact), S 3/0 (strap), B 4/0
(the second checked layer) and E 6/0 (connected, never drawn); A-C, C-S,
B-C and E-A conduct. Blocks along x (dbu = 1 nm):

    0       bridge: two wires 400 apart strapped into one net, a third not
    10000   one cell (a wire and its contact) placed four times 400 apart,
            the first two strapped in the top cell: its one stored row
            takes three nets
    20000   an array of that cell, five placements strapped into one net
    30000   a 300-wide notch inside one polygon
    40000   two nets exactly 500 apart, and 499 apart
    50000   P and Q of two nets 1000 apart, a longer wire R between them:
            R a third net (50000), R strapped to Q (55000), P and Q one
            net and R another (60000), all one net (65000)
    70000   a ring with an island of another net 400 inside its hole;
            80000 the island strapped to the ring
    90000   A and B of two nets 400 apart; 95000 strapped
    100000  a cell holding two wires strapped inside it, placed twice 400
            apart: one net per placement
    110000  two boxes touching at a corner (one net, two polygons)
    120000  a long wire and a stub of its own net 300 away

Every check of ``CHECKS`` runs over ``Connectivity.nets`` answers, read
deep (``flat_ratio_force_flattening`` just under 1), in two forms: the
hierarchy above, and the same shapes flattened into the top cell.

THE STORED ANSWERS (``data/netdist/klayout_0_30_9.json``) are KLayout
0.30.9's. For the flattened form its deep and flat modes agree. For the
hierarchical form they are KLayout's FLAT-mode
answers: deep mode gives the two placements of one cell net ONE net
property (block 100000 reported under ``props_eq`` between the placements,
not ``props_ne``; a cell net joined through a subcell reported apart) and
repeats some markers, while this engine's nets are the flat netter's
(``Connectivity._deep_cpp``). The checks KLayout deep answers
differently are listed in the fixture's ``deep_differs``.

WHAT IS PINNED: the route answers every check as KLayout does, marker for
marker; it TAKES the net-aware calls (counted) and falls back,
counted and with the same answer, for what it does not take; under
``props_ne`` a shield of the partner's own net hides nothing (block 55000
at 1200); the per-polygon net probe and its refusals.

Two smaller scenes. THE NAME JOINS (``names_gds``, KLayout 0.30.9's answers
in ``data/netdist/names_klayout_0_30_9.json``): a pair of wires joined
only through ``connect_global`` followed by ``connect_implicit``, so its
net is right only when the two joins' relabellings compose. FORGETTING
(``forget_gds``): a layer generated from A, connected, asked for its
``nets`` and then forgotten answers its checks -- and the antenna -- as
if it had been kept.
"""

import collections
import json
import os

import numpy as np
import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the C++ checks have no device path.
pytestmark = pytest.mark.host

_DATA = os.path.join(os.path.dirname(__file__), "data", "netdist",
                     "klayout_0_30_9.json")

#: The checks: (name, receiver, command, other, value in um, constraint).
CHECKS = (
    ("sp_eq_05", "a", "space", None, 0.5, "props_eq"),
    ("sp_ne_05", "a", "space", None, 0.5, "props_ne"),
    ("sp_eq_12", "a", "space", None, 1.2, "props_eq"),
    ("sp_ne_12", "a", "space", None, 1.2, "props_ne"),
    ("iso_eq_05", "a", "isolated", None, 0.5, "props_eq"),
    ("iso_ne_05", "a", "isolated", None, 0.5, "props_ne"),
    ("sep_ne_05", "a", "separation", "b", 0.5, "props_ne"),
    ("sep_eq_05", "a", "separation", "b", 0.5, "props_eq"),
    ("sep_ne_12", "a", "separation", "b", 1.2, "props_ne"),
    ("sepba_ne_05", "b", "separation", "a", 0.5, "props_ne"),
    ("e_sp_eq", "e", "space", None, 0.5, "props_eq"),
    ("e_sep_ne", "a", "separation", "e", 0.5, "props_ne"),
)

_A, _C, _S, _B, _L = 1, 2, 3, 4, 10

_NAMES = os.path.join(os.path.dirname(__file__), "data", "netdist",
                      "names_klayout_0_30_9.json")

#: The name-join scene's checks, over A's ``nets`` answer.
NAME_CHECKS = (
    ("sp_eq_05", "a", "space", None, 0.5, "props_eq"),
    ("sp_ne_05", "a", "space", None, 0.5, "props_ne"),
    ("sp_eq_12", "a", "space", None, 1.2, "props_eq"),
    ("sp_ne_12", "a", "space", None, 1.2, "props_ne"),
)


def _box(x1, y1, x2, y2):
    """A closed box ring.

    Returns
    -------
    list of tuple
        Four vertices.
    """
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _shapes():
    """The scene, as cells of ``(layer, ring)`` and placements.

    Returns
    -------
    dict
        ``{"cells": {name: [(layer, ring), ...]}, "top": [(layer, ring),
        ...], "places": [(cell, x, y, columns, pitch), ...]}``.
    """
    wire = [(_A, _box(0, 0, 200, 3000)), (_C, _box(50, 2600, 150, 2900))]
    pair = [(_A, _box(600, 0, 800, 3000)), (_C, _box(650, 2600, 750, 2900)),
            (_S, _box(0, 2550, 800, 2950))]
    top, places = [], [("PAIR", "WIRE_C", 0, 0, 1, 0)]
    # bridge
    top += [(_A, _box(0, 0, 200, 3000)), (_A, _box(600, 0, 800, 3000)),
            (_A, _box(1200, 0, 1400, 3000)), (_C, _box(50, 2600, 150, 2900)),
            (_C, _box(650, 2600, 750, 2900)), (_S, _box(0, 2550, 800, 2950))]
    # one stored row, three nets; an array strapped into one net
    places += [("TOP", "WIRE_C", 10000 + 600 * k, 0, 1, 0) for k in range(4)]  # loop-ok: fixture
    top.append((_S, _box(10000, 2550, 10800, 2950)))
    places.append(("TOP", "WIRE_C", 20000, 0, 5, 600))
    top.append((_S, _box(20000, 2550, 22600, 2950)))
    # a notch inside one polygon
    top.append((_A, [(30000, 0), (31000, 0), (31000, 3000), (30650, 3000),
                     (30650, 1000), (30350, 1000), (30350, 3000), (30000, 3000)]))
    # exactly at the value and one dbu under
    top += [(_A, _box(40000, 0, 40200, 3000)), (_A, _box(40700, 0, 40900, 3000)),
            (_A, _box(41399, 0, 41600, 3000))]
    # shields
    for x0, joined in ((50000, ()), (55000, ("r", "q")), (60000, ("p", "q")),  # loop-ok: fixture
                       (65000, ("p", "r", "q"))):
        top += [(_A, _box(x0, 0, x0 + 200, 3000)), (_A, _box(x0 + 1200, 0, x0 + 1400, 3000)),
                (_A, _box(x0 + 650, -1000, x0 + 750, 4000))]
        spans = {"p": (x0 + 50, x0 + 150), "r": (x0 + 670, x0 + 730),
                 "q": (x0 + 1250, x0 + 1350)}
        for name in joined:                          # loop-ok: fixture
            lo, hi = spans[name]
            top.append((_C, _box(lo, 2600, hi, 2900)))
        if joined:
            lo = min(spans[n][0] for n in joined) - 50  # loop-ok: fixture
            hi = max(spans[n][1] for n in joined) + 50  # loop-ok: fixture
            top.append((_S, _box(lo, 2550, hi, 2950)))
    # holes with an island
    for x0, strapped in ((70000, False), (80000, True)):  # loop-ok: fixture
        top.append((_A, [(x0, 0), (x0 + 3000, 0), (x0 + 3000, 3000), (x0, 3000),
                         (x0, 500), (x0 + 500, 500), (x0 + 500, 2500),
                         (x0 + 2500, 2500), (x0 + 2500, 500), (x0, 500)]))
        top.append((_A, _box(x0 + 900, 900, x0 + 2100, 2100)))
        if strapped:
            top += [(_C, _box(x0 + 1000, 1000, x0 + 1100, 1100)),
                    (_C, _box(x0 + 100, 100, x0 + 200, 200)),
                    (_S, _box(x0 + 50, 50, x0 + 1150, 1150))]
    # two layers
    for x0, strapped in ((90000, False), (95000, True)):  # loop-ok: fixture
        top += [(_A, _box(x0, 0, x0 + 200, 3000)), (_B, _box(x0 + 600, 0, x0 + 800, 3000))]
        if strapped:
            top += [(_C, _box(x0 + 50, 2600, x0 + 150, 2900)),
                    (_C, _box(x0 + 650, 2600, x0 + 750, 2900)),
                    (_S, _box(x0, 2550, x0 + 800, 2950))]
    places += [("TOP", "PAIR", 100000, 0, 1, 0), ("TOP", "PAIR", 101200, 0, 1, 0)]
    # a corner touch; a stub of the wire's own net
    top += [(_A, _box(110000, 0, 111000, 1000)), (_A, _box(111000, 1000, 112000, 2000)),
            (_A, _box(120000, 0, 120200, 5000)), (_A, _box(120500, 1000, 121500, 1400)),
            (_C, _box(120050, 1100, 120150, 1300)), (_C, _box(121300, 1100, 121400, 1300)),
            (_S, _box(120000, 1050, 121450, 1350))]
    return {"cells": {"WIRE_C": wire, "PAIR": pair}, "top": top, "places": places}


def _flat_shapes(scene):
    """Every placed shape of the scene in the top cell's frame.

    Returns
    -------
    list of tuple
        ``(layer, ring)``.
    """
    def placed(cell, dx, dy):
        out = [(lay, [(x + dx, y + dy) for x, y in ring])  # loop-ok: fixture
               for lay, ring in scene["cells"].get(cell, [])]
        for parent, child, x, y, cols, pitch in scene["places"]:  # loop-ok: fixture
            if parent == cell:
                for k in range(cols):                # loop-ok: fixture
                    out += placed(child, dx + x + k * pitch, dy + y)
        return out

    return list(scene["top"]) + placed("TOP", 0, 0)


def scene_gds(form):
    """The scene as GDS bytes.

    Parameters
    ----------
    form : {"hier", "flat"}
        The cells and placements, or every shape in the top cell.

    Returns
    -------
    bytes
        The library (1 nm dbu).
    """
    import _gdsgen as g

    scene = _shapes()

    def body(items):
        return b"".join(g.boundary(lay, 0, ring) for lay, ring in items)  # loop-ok: fixture

    if form == "flat":
        return g.library(g.structure("TOP", body(_flat_shapes(scene))))
    cells = b""
    for name in ("WIRE_C", "PAIR"):                  # loop-ok: children first
        refs = b"".join(g.sref(c, x, y) for p, c, x, y, n, _ in scene["places"]  # loop-ok: fixture
                        if p == name)
        cells += g.structure(name, body(scene["cells"][name]) + refs)
    refs = b""
    for p, c, x, y, n, pitch in scene["places"]:     # loop-ok: fixture
        if p == "TOP":
            refs += g.aref(c, x, y, n, 1, pitch, 1) if n > 1 else g.sref(c, x, y)
    return g.library(cells + g.structure("TOP", body(scene["top"]) + refs))


def names_gds(form):
    """The name-join scene as GDS bytes.

    One wire cell (A, 200 x 3000) placed at x = 0 (P), 600 (Q), 1200 (Z),
    5000 (R), 8000 (U) and 8600 (V). P and R each carry a contact C up to
    a B pad above the wire; Q and R are labelled ``VDD`` on 10/0. With A-C,
    B-C, A-labels, ``connect_global(B, "G")`` and ``connect_implicit("VDD")``:
    the global join makes P and R one net, the implicit join then adds Q --
    P and Q (400 apart) are one net only through both. Z, U and V stay nets
    of their own.

    No other wire carries a label: KLayout 0.30.9 gives two nets that carry
    one label string one net property whether or not anything joins them
    (measured on this scene: U and V both labelled ``GND`` were reported
    under ``props_eq``, with and without ``connect_implicit``), which this
    engine does not reproduce.

    Parameters
    ----------
    form : {"hier", "flat"}
        The wire cell placed six times, or every shape in the top cell.

    Returns
    -------
    bytes
        The library (1 nm dbu).
    """
    import _gdsgen as g

    wire = _box(0, 0, 200, 3000)
    places = (0, 600, 1200, 5000, 8000, 8600)
    pads = []
    for x0 in (0, 5000):                             # loop-ok: fixture
        pads += [(_C, _box(x0 + 50, 2900, x0 + 150, 3200)),
                 (_B, _box(x0, 3100, x0 + 200, 3400))]
    texts = b"".join(g.text(_L, 0, x + 100, 1500, name)  # loop-ok: fixture
                     for x, name in ((600, "VDD"), (5000, "VDD")))
    top = b"".join(g.boundary(lay, 0, ring) for lay, ring in pads) + texts  # loop-ok: fixture
    if form == "flat":
        wires = b"".join(g.boundary(_A, 0, [(x + dx, y) for x, y in wire])  # loop-ok: fixture
                         for dx in places)
        return g.library(g.structure("TOP", wires + top))
    refs = b"".join(g.sref("WIRE", dx, 0) for dx in places)  # loop-ok: fixture
    return g.library(g.structure("WIRE", g.boundary(_A, 0, wire))
                     + g.structure("TOP", top + refs))


#: ``forget_gds``'s placements: (cell, x). K0 twice, strapped into one net;
#: K1 once -- and, torn, a second time, unstrapped: its one stored row then
#: takes two nets.
_FORGET_PLACES = {False: (("K0", 0), ("K0", 600), ("K1", 1200)),
                  True: (("K0", 0), ("K0", 600), ("K1", 1200), ("K1", 1800))}


def forget_gds(form, torn):
    """Wires 400 apart in two cells, as GDS bytes.

    Cells K0 and K1 each hold one A wire (200 x 3000) and its contact C;
    a strap S in the top cell joins the two K0 placements. Read deep, a
    layer generated from A is EXPANDED by the extraction (a stored row has
    several copies), so its copies are expanded again when read -- and,
    ``torn``, its K1 row is in two nets.

    Parameters
    ----------
    form : {"hier", "flat"}
        The cells placed (``_FORGET_PLACES``), or every shape in the top cell.
    torn : bool
        Place K1 a second time, unstrapped.

    Returns
    -------
    bytes
        The library (1 nm dbu).
    """
    import _gdsgen as g

    wire = [(_A, _box(0, 0, 200, 3000)), (_C, _box(50, 2600, 150, 2900))]

    def body(dx):
        return b"".join(g.boundary(lay, 0, [(x + dx, y) for x, y in ring])  # loop-ok: fixture
                        for lay, ring in wire)

    strap = g.boundary(_S, 0, _box(0, 2550, 800, 2950))
    places = _FORGET_PLACES[torn]
    if form == "flat":
        return g.library(g.structure(
            "TOP", strap + b"".join(body(dx) for _c, dx in places)))  # loop-ok: fixture
    refs = b"".join(g.sref(cell, dx, 0) for cell, dx in places)  # loop-ok: fixture
    return g.library(g.structure("K0", body(0)) + g.structure("K1", body(0))
                     + g.structure("TOP", strap + refs))


def _normalised(pairs):
    """Markers as a multiset of unordered pairs of undirected edges.

    Returns
    -------
    collections.Counter
        One entry per marker.
    """
    def edge(e):
        return tuple(sorted(((e[0], e[1]), (e[2], e[3]))))

    return collections.Counter(tuple(sorted((edge(a), edge(b))))  # loop-ok: markers
                               for a, b in pairs)


def _pairs(layer):
    """An edge-pair layer's markers as ``[[a edge], [b edge]]`` lists.

    Returns
    -------
    list
        One entry per marker.
    """
    arr = layer.edge_pair_array
    cols = [np.asarray(getattr(arr, c)).tolist()     # loop-ok: eight columns
            for c in ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")]
    return [[[cols[0][i], cols[1][i], cols[2][i], cols[3][i]],  # loop-ok: markers
             [cols[4][i], cols[5][i], cols[6][i], cols[7][i]]]
            for i in range(int(layer.size))]


@pytest.fixture(autouse=True)
def _a_cpu_deep_run():
    """Every test on a CPU run with every hierarchical layer read deep.

    Yields
    ------
    None
        Nothing; the session's device and threshold are restored.
    """
    before = (settings.device, settings.flat_ratio_force_flattening)
    settings.device = "cpu"
    settings.flat_ratio_force_flattening = 0.999999
    yield
    (settings.device, settings.flat_ratio_force_flattening) = before


@pytest.fixture(scope="module")
def stored():
    """KLayout 0.30.9's stored answers.

    Returns
    -------
    dict
        The fixture.
    """
    with open(_DATA, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module", params=("hier", "flat"))
def written(request, tmp_path_factory):
    """One form of the scene, written once per module.

    Returns
    -------
    tuple
        ``(form, path)``.
    """
    path = tmp_path_factory.mktemp("netdist") / f"{request.param}.gds"
    path.write_bytes(scene_gds(request.param))
    return request.param, str(path)


def _nets(path):
    """The scene's layers connected, and the nets answers by short name.

    Returns
    -------
    dict
        ``a``, ``b``, ``e`` -- the ``nets`` answers -- and ``connectivity``.
    """
    layout = davinci.Layout(path)
    a, c, s, b, e = (layout.read_layer(n, 0) for n in (_A, _C, _S, _B, 6))  # loop-ok: five
    conn = layout.connectivity()
    for one, two in ((a, c), (c, s), (b, c), (e, a)):  # loop-ok: four
        conn.connect(one, two)
    return {"a": conn.nets(a), "b": conn.nets(b), "e": conn.nets(e),
            "connectivity": conn, "layout": layout}


def _run(found, check):
    """One check of ``CHECKS`` over the nets answers.

    Returns
    -------
    davinci.layer.Layer
        The edge-pair answer.
    """
    _name, receiver, command, other, value, constraint = check
    lead = (found[other],) if other else ()
    return getattr(found[receiver], command)(
        *lead, value, prop_constraint=getattr(davinci, constraint))


@pytest.mark.parametrize("route", ("cpp",))
@pytest.mark.parametrize("check", CHECKS, ids=[c[0] for c in CHECKS])
def test_every_check_is_the_reference_on_both_routes(written, stored, route, check):
    form, path = written
    found = _nets(path)
    before = cpproute.route_counts()
    got = _normalised(_pairs(_run(found, check)))
    want = _normalised(stored["answers"][form][check[0]])
    assert got == want, (form, route, check[0], got - want, want - got)
    after = cpproute.route_counts()
    took = after["cpp"].get(check[2], 0) - before["cpp"].get(check[2], 0)
    fell = (after["fallback"].get(check[2], 0)
            - before["fallback"].get(check[2], 0))
    # every answer was asked after the extraction ran (A's first), the
    # empty layer's included, so every one is the route's
    assert (took, fell) == (1, 0), (check[0], took, fell)


def test_a_shield_of_the_partners_net_hides_nothing(written):
    """Block 55000 at 1200: R (Q's net) stands between P and Q.

    P sees every net but its own, so R hides the pair there; Q's view
    lacks R. The pair is reported -- as at 60000 with ``props_eq``, and
    unlike 50000, where R is a third net in both views.
    """
    _form, path = written
    found = _nets(path)
    got = _normalised(_pairs(found["a"].space(1.2, prop_constraint=davinci.props_ne)))
    keys = {tuple(sorted((m[0][0][0], m[1][0][0]))) for m in got}  # loop-ok: markers
    assert (55200, 56200) in keys
    assert (50200, 51200) not in keys


def test_intra_polygon_matching_is_refused_at_interface(written):
    """Intra-polygon net matching refuses before either geometry body runs."""
    _form, path = written
    found = _nets(path)
    before = cpproute.route_counts()["fallback"]
    with pytest.raises(TypeError, match="intra-polygon"):
        found["a"].notch(0.5, prop_constraint=davinci.props_eq)
    assert cpproute.route_counts()["fallback"] == before


def test_native_and_refused_forms_have_the_bodys_answer(request, written):
    """Broadened native forms also equal the preserved flat body's markers.

    The body's outcomes (where it refused a form the route answers, the
    body's markers on the route's extraction rings and labels) are frozen
    in ``data/frozen/test_cpproute_netdist.json``.
    """
    from _frozen import Frozen

    _form, path = written
    found = _nets(path)

    def outcome(make, layers):
        try:
            return "rows", sorted(_normalised(_pairs(make(layers))).items())
        except (TypeError, NotImplementedError) as error:
            return "refused", type(error).__name__

    got = []
    for make in (lambda f: f["a"].merged().space(0.5, prop_constraint=davinci.props_eq),  # loop-ok: three
                 lambda f: f["a"].space(0.5, davinci.props_copy),
                 lambda f: f["a"].notch(0.5, prop_constraint=davinci.props_eq)):
        before = cpproute.route_counts()
        got.append(outcome(make, found))
        after = cpproute.route_counts()
        if got[-1][0] == "rows":
            # an answer was the route's or a counted fallback; a refusal at
            # the interface moves no count
            assert any(sum(after[side].values()) > sum(before[side].values())  # loop-ok: two
                       for side in ("cpp", "fallback"))
    got, want = Frozen(__file__).expect(request, got)
    assert got == want


def test_the_extraction_keeps_no_expanded_copy_and_expands_the_same_again(written):
    """``CopyStreams``: an expanded layer's copies are dropped after the
    extraction, and expanding them again gives the same rings in the same
    order -- the order the per-copy nets were computed in."""
    from davinci import cppnets

    form, path = written
    found = _nets(path)
    conn = found["connectivity"]
    if form == "flat":
        # one cell: the flat extraction, which holds the rows themselves
        assert conn._copies is None and conn._cpp == "flat"  # noqa: SLF001
        return
    streams = conn._copies["streams"]                # noqa: SLF001
    expanded = [k for k in range(len(streams))       # loop-ok: layers
                if streams._inputs[k] is not None]   # noqa: SLF001
    # A (registered first) has a torn stored row: its `nets` answer IS its
    # copies, read and kept; the contacts and straps placed in cells were
    # read by nobody
    unread = [k for k in expanded if k != 0]
    assert unread and 0 in conn._torn                # noqa: SLF001
    # the settled top cell's identity variant (what hier.builders.top_variant
    # reads, and the native interface writes for flat-generated rows)
    plan = conn._layers[0]._flatten_plan()           # noqa: SLF001
    top = int(plan["ident"][int(plan["top"])])
    for k in expanded:                               # loop-ok: layers
        unheld = streams._held[k] is None            # noqa: SLF001
        assert unheld == (k in unread)
        again = streams.reader(k)()
        first = cppnets._layer_copies(conn._layers[k], top, 1)[0]  # noqa: SLF001
        for one, two in zip(again, first):           # loop-ok: three columns
            assert np.array_equal(np.asarray(one), np.asarray(two))
        assert (streams._held[k] is None) == unheld  # noqa: SLF001


def _taken(before, command):
    """How many calls of ``command`` the route took and fell back on since.

    Returns
    -------
    tuple of int
        ``(taken, fallen back)``.
    """
    after = cpproute.route_counts()
    return tuple(after[side].get(command, 0) - before[side].get(command, 0)  # loop-ok: two
                 for side in ("cpp", "fallback"))


@pytest.mark.parametrize("route", ("cpp",))
@pytest.mark.parametrize("form", ("hier", "flat"))
def test_a_pair_joined_through_a_global_then_an_implicit_join_is_one_net(
        tmp_path, route, form):
    """``names_gds``: P and Q are one net only through both name joins, so
    an answer that misses either relabelling (or composes them in the
    wrong order) reports P-Q under ``props_ne`` instead of ``props_eq``."""
    with open(_NAMES, encoding="utf-8") as fh:
        stored = json.load(fh)
    path = tmp_path / f"{form}.gds"
    path.write_bytes(names_gds(form))
    layout = davinci.Layout(str(path))
    a, c, b = (layout.read_layer(n, 0) for n in (_A, _C, _B))  # loop-ok: three
    conn = layout.connectivity()
    for one, two in ((a, c), (b, c), (a, layout.read_labels(_L, 0))):  # loop-ok: three
        conn.connect(one, two)
    conn.connect_global(b, "G")
    conn.connect_implicit("VDD")
    found = {"a": conn.nets(a)}
    if form == "hier":
        # the copies' nets come through the two joins' composed relabelling
        assert conn._cpp == "deep" and conn._net_remap is not None  # noqa: SLF001
    for check in NAME_CHECKS:                        # loop-ok: four
        before = cpproute.route_counts()
        got = _normalised(_pairs(_run(found, check)))
        want = _normalised(stored["answers"][form][check[0]])
        assert got == want, (form, route, check[0], got - want, want - got)
        assert _taken(before, check[2]) == (1, 0), check[0]


def _forget_asked(path, forget):
    """``forget_gds``'s generated wires: their nets, checked and antenna'd.

    ``gen = a.sized(0)`` -- a generated layer that keeps A's cells, where a
    boolean of these placements answers flat rows -- is connected to the
    contacts (and they to the strap) and asked for its ``nets``; with
    ``forget`` it is forgotten right after, before anything reads the
    answer.

    Returns
    -------
    dict
        ``spaces``: the ``props_ne`` and ``props_eq`` spaces at 0.5
        (normalised); ``taken``: the route's ``(taken, fallen back)`` over
        both; ``antenna``: the violating metal as sorted rings (gate
        ``gen``, metal C, ratio 0.01); ``extraction``: ``(deep, gen torn,
        gen's copies expanded and not held)``.
    """
    layout = davinci.Layout(path)
    a, c, s = (layout.read_layer(n, 0) for n in (_A, _C, _S))  # loop-ok: three
    gen = a.sized(0)
    conn = layout.connectivity()
    conn.connect(gen, c)
    conn.connect(c, s)
    answer = conn.nets(gen)
    streams = (conn._copies or {}).get("streams")    # noqa: SLF001
    unheld = (hasattr(streams, "_inputs") and streams._inputs[0] is not None  # noqa: SLF001
              and streams._held[0] is None)          # noqa: SLF001
    got = {"extraction": (conn._deep, 0 in conn._torn, unheld)}  # noqa: SLF001
    if forget:
        assert gen.forget() is True
    before = cpproute.route_counts()
    got["spaces"] = [_normalised(_pairs(answer.space(0.5, prop_constraint=p)))  # loop-ok: two
                     for p in (davinci.props_ne, davinci.props_eq)]
    got["taken"] = _taken(before, "space")
    hit = conn.antenna_check(gen, c, 0.01)
    x, y, sizes, _off = hit.row_vertices()
    x, y, at, rings = np.asarray(x).tolist(), np.asarray(y).tolist(), 0, []
    for n in np.asarray(sizes).tolist():            # loop-ok: rows
        rings.append(tuple(zip(x[at:at + n], y[at:at + n])))
        at += n
    got["antenna"] = sorted(rings)
    return got


@pytest.mark.parametrize("route", ("cpp",))
@pytest.mark.parametrize("form, ratio, torn", (
    ("hier", 0.999999, False), ("hier", 0.999999, True),
    ("hier", 0.0, False), ("flat", 0.999999, False)),
    ids=("deep", "deep-torn", "flat-extraction", "one-cell"))
def test_a_layer_forgotten_after_its_nets_answer_leaves_the_answer_whole(
        tmp_path, route, form, ratio, torn):
    """``forget()`` after ``nets()``: the answer's checks and the antenna --
    which takes the forgotten layer as its gate -- answer what they answer
    when the layer is kept, on the route itself (no fallback). Read deep,
    the generated wires are expanded (and their copies expanded again from
    what the extraction took, never from the forgotten layer), torn or not;
    extracted flat, the rows are a flattened view, or -- one cell -- the
    forgotten layer's own rows, read through the connectivity's spare."""
    path = tmp_path / f"{form}.gds"
    path.write_bytes(forget_gds(form, torn))
    settings.flat_ratio_force_flattening = ratio
    kept = _forget_asked(str(path), False)
    forgot = _forget_asked(str(path), True)
    assert forgot == kept
    if form == "hier" and ratio > 0:
        assert kept["extraction"][0]
    if form == "hier" and ratio > 0:
        # the C++ extraction's copies: torn as placed, and the untorn layer's
        # dropped after the join, so read again after the forget
        assert kept["extraction"][1:] == (torn, not torn)
    # K0 + K0 strapped (one net) 400 from K1 (another), K1 400 from K1 torn
    assert [sum(n.values()) for n in kept["spaces"]] == [1 + torn, 1]  # loop-ok: two
    assert kept["antenna"]
    assert forgot["taken"] == (2, 0)


def test_answers_of_two_extractions_use_their_stored_net_ids(written):
    """Compare stored integer net columns consistently across extractions."""
    _form, path = written
    layout = davinci.Layout(path)
    a, c, s, b = (layout.read_layer(n, 0) for n in (_A, _C, _S, _B))  # loop-ok: four
    answers = []
    for _ in range(2):                               # loop-ok: two
        conn = layout.connectivity()
        for one, two in ((a, c), (c, s), (b, c)):   # loop-ok: three
            conn.connect(one, two)
        answers.append((conn.nets(a), conn.nets(b)))
    for mine, theirs, want in ((0, 0, (1, 0)), (0, 1, (1, 0))):  # loop-ok: two
        before = cpproute.route_counts()
        try:
            answers[mine][0].separation(answers[theirs][1], 0.5,
                                        prop_constraint=davinci.props_ne)
        except (TypeError, ValueError, NotImplementedError):
            # the body's own refusal, reached through the fallback
            pass
        assert _taken(before, "separation") == want, (mine, theirs)


def test_a_refused_merge_is_refused_once():
    """A record whose rings cannot be read answers None, and keeps it:
    later checks fall back without reading the rings again."""
    from davinci import cppnets

    reads = []

    def rings():
        reads.append(1)
        raise RuntimeError("the rings are gone")

    record = cppnets.NetRegion(rings, object())
    assert record.merged(_A << 16) is None
    assert record.merged(_A << 16) is None
    assert len(reads) == 1


def test_a_merged_polygon_takes_the_label_of_the_rings_it_was_merged_from():
    from davinci import _kernel

    rings = [_box(0, 0, 100, 100), _box(100, 0, 200, 100),   # touching: one polygon
             _box(400, 0, 500, 100),                          # apart
             _box(120, 20, 180, 80)]                          # inside the first pair
    x = np.array([p[0] for r in rings for p in r[::-1]], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for r in rings for p in r[::-1]], dtype=np.int64)  # loop-ok: fixture
    sizes = np.array([4] * len(rings), dtype=np.int64)
    labels = np.array([7, 7, 9, 7], dtype=np.int64)
    region = _kernel.Region.from_rings(1 << 16, x, y, sizes, merge=True)
    got = region.labels_from_rings(x, y, sizes, labels)
    rx, _ry, rs = region.rings()
    lefts, at = [], 0
    for n in rs.tolist():                            # loop-ok: two polygons
        lefts.append(int(rx[at:at + n].min()))
        at += n
    assert sorted(zip(lefts, got.tolist())) == [(0, 7), (400, 9)]
    with pytest.raises(ValueError):
        region.labels_from_rings(x, y, sizes, labels[:3])
    with pytest.raises(ValueError):
        region.labels_from_rings(x, y, sizes + 1, labels)


def test_the_kernels_refuse_a_net_constraint_on_a_polygons_own_edges():
    from davinci import _kernel

    ring = _box(0, 0, 100, 100)
    x = np.array([p[0] for p in ring[::-1]], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for p in ring[::-1]], dtype=np.int64)  # loop-ok: fixture
    region = _kernel.Region.from_rings(1 << 16, x, y, np.array([4]), merge=True)
    args = ("material", "material", "intra", 50, False, False, "euclidian",
            90.0, "touching", 0, -1, True, False, False)
    with pytest.raises(ValueError):
        region.distance_pairs(None, *args, net_match="same",
                              subject_nets=np.array([0]))
