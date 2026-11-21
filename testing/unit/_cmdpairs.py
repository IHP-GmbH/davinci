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
"""The replay machinery the nine EDGE-PAIR suites share.

ONE CORPUS, NINE COMMANDS. Every distance check answers over the same
37 rings -- twelve blocks, one predicate of the kernel each, twenty
microns apart -- so ``data/<command>/klayout_0_30_9.json`` is one
projection of one manifest and the geometry in all nine is identical by
construction. Each fixture records the manifest's digest.

THE ANSWER IS THE EDGE-PAIR MULTISET. A marker is two edges with their
direction and a symmetry flag, and the reference's own identity is
exactly that: ``(first)|(second)`` for a symmetric pair, in lesser /
greater order, ``(first)/(second)`` otherwise. Every assertion compares
the sorted list of nine-column rows ``[ax1, ay1, ax2, ay2, sep, bx1,
by1, bx2, by2]`` in dbu. The single-layer EDGE-receiver categories are
the one exception: the reference writes those in its box scanner's own
order, an implementation detail, so the fixture stores them with the
two edges sorted and they are replayed the same way (``unordered``).

BOTH INPUTS ARE MERGED, OUT LOUD. The reference merges a region before
a check and takes the edges of the merged polygons; davinci's caller
merges (user ruling 2026-09-03), so ``a`` and ``b`` here are
``merged()`` and ``ae`` / ``be`` are ``to_edges().merged()`` -- the
merged edge form, whose winding cancels a keyhole's cut line the way
the reference's reader never had it.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring lists through the suite's own encoders, and
both containers are replayed.
"""

import json
import os

import _cmdedges as _edges

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
FILENAME = "klayout_0_30_9.json"

#: The corpus's block pitch in dbu: block ``i`` spans ``[i * TILE, (i + 1) * TILE)``.
TILE = 20000
BLOCK = {"wires": 0, "notch": 1, "corner": 2, "enclosure": 3, "overlap": 4,
         "separation": 5, "shield": 6, "proj": 7, "metric": 8, "sloped": 9,
         "ongrid": 10}


def load(command):
    """One command's committed fixture.

    Parameters
    ----------
    command : str
        The command's directory name under ``data``.

    Returns
    -------
    dict
        The projection of the shared manifest for that command.
    """
    with open(os.path.join(DATA, command, FILENAME), encoding="utf-8") as fh:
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


class _Receivers(dict):
    """The four receivers, each merge paid on first use.

    Notes
    -----
    ``a`` and ``b`` are the merged polygon layers, ``ae`` and ``be``
    their merged edges. The raw reads happen at construction; a merged
    name is computed the first time it is asked for and kept, because
    nine files build this per test and few tests use all four.
    """

    def __missing__(self, key):
        if key in ("a", "b"):
            got = dict.__getitem__(self, key + "_raw").merged()
        elif key in ("ae", "be"):
            got = self[key[0]].to_edges().merged()
        else:
            raise KeyError(key)
        self[key] = got
        return got


def receivers(fixture, layout):
    """The fixture's layers by their short names.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        ``a`` and ``b`` the two merged polygon layers, ``ae`` and ``be``
        their merged edges, ``a_raw`` and ``b_raw`` the reads.
    """
    return _Receivers({
        "a_raw": layout.read_layer(*fixture["a_layer"]),
        "b_raw": layout.read_layer(*fixture["b_layer"])})


def markers():
    """The option objects a fixture names, by their deck spelling."""
    import davinci

    return {
        "euclidian": davinci.euclidian, "euclidean": davinci.euclidean,
        "square": davinci.square, "projection": davinci.projection,
        "transparent": davinci.transparent, "shielded": davinci.shielded,
        "whole_edges": davinci.whole_edges,
        "without_touching_corners": davinci.without_touching_corners,
        "without_touching_edges": davinci.without_touching_edges,
        "angle_limit(135)": davinci.angle_limit(135),
        "angle_limit(180)": davinci.angle_limit(180),
        "projection_limits(None, 0.6)": davinci.projection_limits(None, 0.6),
        "projection_limits(0.2, 0.6)": davinci.projection_limits(0.2, 0.6),
        "projection_limits(0.3, None)": davinci.projection_limits(0.3, None),
        "projecting >= 0.3": davinci.projecting >= 0.3,
    }


def call(record, layers):
    """Replay one fixture record against the engine.

    Parameters
    ----------
    record : dict
        One entry of the fixture's ``answers``.
    layers : dict
        From :func:`receivers`.

    Returns
    -------
    davinci.layer.Layer
        The edge-pair layer.

    Notes
    -----
    A string argument names a layer (``a`` / ``b``, taken as edges when
    the receiver is edges) or a marker by its deck spelling, so the
    replay exercises the spelling a deck writes. The ``enclosed`` rows
    are written on the INNER layer: their receiver column names the
    layer the check is about, and the call goes ``b.enclosed(a, ...)``.
    """
    words = markers()
    edges = record["receiver"].endswith("e")
    positional = []
    for item in record["args"]:                          # loop-ok: args
        if isinstance(item, str) and item in ("a", "b"):
            positional.append(layers[item + ("e" if edges else "")])
        elif isinstance(item, str):
            positional.append(words[item])
        else:
            positional.append(item)
    named = {}
    for key, item in record["kwargs"].items():           # loop-ok: args
        if item is None:
            continue
        named[key] = words[item] if isinstance(item, str) else item
    receiver = layers[record["receiver"]]
    args = record["args"]
    if (record["method"] == "enclosed" and record["receiver"] in ("a", "ae")
            and args and args[0] == "a"):
        receiver = layers["b" + ("e" if edges else "")]
    return getattr(receiver, record["method"])(*positional, **named)


def _lesser(edge):
    """The reference's edge order: p1 then p2, each point y then x."""
    return (edge[1], edge[0], edge[3], edge[2])


def pairs_of(layer, unordered=False):
    """One result layer as the sorted nine-column rows a fixture stores.

    Parameters
    ----------
    layer : davinci.layer.Layer
        An edge-pair layer.
    unordered : bool, optional
        Sort the two edges of every pair first.

    Returns
    -------
    list of list
        ``[ax1, ay1, ax2, ay2, sep, bx1, by1, bx2, by2]`` per row.
    """
    array = layer.edge_pair_array
    rows = []
    for i in range(layer.size):                          # loop-ok: rows
        first = [int(array.a_x1[i]), int(array.a_y1[i]),
                 int(array.a_x2[i]), int(array.a_y2[i])]
        second = [int(array.b_x1[i]), int(array.b_y1[i]),
                  int(array.b_x2[i]), int(array.b_y2[i])]
        sep = "|" if bool(array.symmetric[i]) else "/"
        if sep == "|":
            # the reference writes a symmetric pair lesser first: edges
            # ordered by p1 then p2, points by y then x (rdb.cc)
            first, second = sorted((first, second), key=_lesser)
        if unordered:
            first, second = sorted((first, second))
        rows.append(first + [sep] + second)
    return sorted(rows, key=json.dumps)


def answers(fixture):
    """The fixture's records, in fixture order."""
    return fixture["answers"]


def in_block(rows, name):
    """The rows whose first edge starts inside one corpus block.

    Parameters
    ----------
    rows : list of list
        From :func:`pairs_of`.
    name : str
        A key of :data:`BLOCK`.

    Returns
    -------
    list of list
        The rows of that block.
    """
    x0 = BLOCK[name] * TILE
    return [r for r in rows if x0 <= r[0] < x0 + TILE]


def block_count(layer, name):
    """How many of a result's pairs start in one corpus block."""
    return len(in_block(pairs_of(layer), name))
