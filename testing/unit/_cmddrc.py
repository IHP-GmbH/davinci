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
"""The replay machinery of the `drc` EXPRESSION form's committed oracle.

ONE CORPUS, THIRTY-EIGHT VARIANTS. Every operator answers over the same
34 rings -- eight blocks, one question of the comparison each, twenty
microns apart -- so ``data/drc/klayout_0_30_9.json`` is one projection
of one manifest. The fixture records the manifest's digest.

THE ANSWER IS TWO KINDS, and which one depends on the OPERATOR. ``<``,
``<=``, ``>`` and ``>=`` answer with edge PAIRS; ``==`` and ``!=``
answer with EDGES, because the reference builds those two as a
DIFFERENCE and a UNION of edges rather than of pairs. That is not a
detail of this suite: it is what the ported GF180 decks record beside
their own fenced rules -- *"enclosing(..., filtering_option='==')
returns an EdgeSet"*.

A SYMMETRIC PAIR IS COMPARED UNORDERED, which is the reference's own
definition of one: ``EdgePair::operator==`` reads a symmetric pair
through ``lesser``/``greater``, so the two spellings are one pair there.
``Region#width`` writes it canonically and the compound operation behind
``drc`` writes it in the box scanner's own order, so comparing the raw
order would record an implementation detail as an answer. Everything
else -- both endpoints of every edge, and their DIRECTION -- is compared
exactly.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring list through the suite's own encoders, and both
containers are replayed.
"""

import json
import os

import davinci

import _cmdedges as _edges

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
FILENAME = "klayout_0_30_9.json"

#: The corpus's block pitch in dbu: block ``i`` spans ``[i*TILE, ...)``.
TILE = 20000
BLOCK = {"wires": 0, "space": 1, "enclosure": 2, "overlap": 3,
         "separation": 4, "length": 5, "corner": 6, "twin": 7}


def load():
    """The committed `drc` fixture.

    Returns
    -------
    dict
        The projection of the manifest, with its 35 answers.
    """
    with open(os.path.join(DATA, "drc", FILENAME), encoding="utf-8") as fh:
        return json.load(fh)


def opened(fixture, root, container="gds"):
    """The case, written in one container and opened.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    root : str
        The run's temporary directory.
    container : str, optional
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    return _edges.opened(fixture, root, container)


def receivers(fixture, layout):
    """The fixture's two MERGED polygon layers, by their deck names.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        ``{"a": ..., "b": ...}``.

    Notes
    -----
    BOTH INPUTS MERGED, OUT LOUD. The reference merges a region before a
    check; davinci's caller merges (user ruling 2026-09-03), so the
    reference deck says ``.merged`` and so does this.
    """
    a_layer, b_layer = fixture["a_layer"], fixture["b_layer"]
    return {"a": layout.read_layer(*a_layer).merged(),
            "b": layout.read_layer(*b_layer).merged()}


def answers(fixture):
    """Every stored answer, in variant order.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.

    Returns
    -------
    list of dict
        One record per variant.
    """
    return list(fixture["answers"])


# The names the stored davinci expression is evaluated against. They are
# the reference's own globals, which is what makes the stored string
# readable beside the reference call it was measured from.
def _names(layers):
    """The evaluation namespace one stored expression needs."""
    return {"a": layers["a"], "b": layers["b"],
            "W": davinci.width, "S": davinci.space, "I": davinci.isolated,
            "E": davinci.enclosing, "N": davinci.enclosed,
            "O": davinci.overlap, "P": davinci.separation,
            "LEN": davinci.length,
            "euclidian": davinci.euclidian, "projection": davinci.projection,
            "angle_limit": davinci.angle_limit,
            "whole_edges": davinci.whole_edges,
            "transparent": davinci.transparent}


def call(record, layers):
    """Run one stored variant.

    Parameters
    ----------
    record : dict
        One answer record.
    layers : dict
        From :func:`receivers`.

    Returns
    -------
    Layer
        Whatever the expression answers.

    Notes
    -----
    THE STORED CALL IS THE DAVINCI EXPRESSION ITSELF, evaluated against
    the reference's own global names. A table of method names and
    argument lists cannot spell ``a.drc(W(projection) != 0.5)`` without
    inventing a second grammar for it, and the point of the fixture is
    that the two engines' calls sit side by side and read the same.
    """
    return eval(record["davinci"], {"__builtins__": {}}, _names(layers))


def rows_of(layer, kind):
    """One answer as the sorted row list the fixture stores.

    Parameters
    ----------
    layer : Layer
        What the expression answered.
    kind : str
        ``"pair"`` or ``"edge"`` -- what the OPERATOR makes the answer.

    Returns
    -------
    list
        Sorted rows, each ``["edge", x1, y1, x2, y2]`` or
        ``["pair", ax1, ay1, ax2, ay2, sep, bx1, by1, bx2, by2]``.

    Raises
    ------
    AssertionError
        When the layer is not of the kind the operator promises.
    """
    got = layer.lay_type.removesuffix("_ref")
    want = "edge_pair" if kind == "pair" else "edge"
    assert got == want, f"{kind} operator answered a {got!r} layer"
    if kind == "edge":
        arr = layer.edge_array
        out = [["edge", int(arr.x1[i]), int(arr.y1[i]),
                int(arr.x2[i]), int(arr.y2[i])]
               for i in range(int(arr.size))]          # loop-ok: args
        return sorted(out, key=json.dumps)
    arr = layer.edge_pair_array
    out = []
    for i in range(int(arr.size)):                     # loop-ok: args
        first = [int(arr.a_x1[i]), int(arr.a_y1[i]),
                 int(arr.a_x2[i]), int(arr.a_y2[i])]
        second = [int(arr.b_x1[i]), int(arr.b_y1[i]),
                  int(arr.b_x2[i]), int(arr.b_y2[i])]
        if bool(arr.symmetric[i]):
            first, second = sorted((first, second))
            out.append(["pair"] + first + ["|"] + second)
        else:
            out.append(["pair"] + first + ["/"] + second)
    return sorted(out, key=json.dumps)
