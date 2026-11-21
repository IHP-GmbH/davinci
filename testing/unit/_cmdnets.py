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
"""The small stack the connectivity suites are built on.

ONE LAYOUT, KNOWN BY CONSTRUCTION. Three layers whose shapes were placed
so that every way two shapes can be one net -- a shared edge, a shared
corner, a shared area, a strap on another layer, a chain through three
layers -- appears once, and every way they can fail to be one net -- a
gap, a layer nobody connected -- appears once. The partition is
therefore written down here, before either engine runs, and the suites
assert against it rather than against a stored answer.

    W = 1/0  w0 | w1  two wires 0.4 um apart, strapped by T
             w2 | w3  a wire and a box touching it at ONE corner
             w4 | w5  two overlapping boxes
             w6 | w7  two boxes sharing an edge
             w8       a box reached from T only through V
             w9       a box 0.3 um from w8, touching nothing
    T = 2/0  strap    over w0 and w1
             t1       a box touching nothing on W, reached through V
    V = 3/0  v0       a bar overlapping w8 and t1

    connect(W, T); connect(W, V); connect(V, T)   ->   six nets:
        {w0, w1, strap}  {w2, w3}  {w4, w5}  {w6, w7}  {w8, v0, t1}  {w9}
"""

import os

W, T, V = (1, 0), (2, 0), (3, 0)


def box(x0, y0, x1, y1):
    """A four-vertex axis-parallel ring.

    Parameters
    ----------
    x0, y0, x1, y1 : int
        The corners in dbu.

    Returns
    -------
    list of tuple
        The ring.
    """
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


#: Every ring, in the row order each layer will be read in.
RINGS = {
    W: [box(0, 0, 2000, 400),            # w0
        box(0, 800, 2000, 1200),         # w1
        box(0, 1600, 2000, 2000),        # w2
        box(2000, 2000, 3000, 3000),     # w3: corner at (2000, 2000)
        box(5000, 0, 6000, 1000),        # w4
        box(5500, 500, 6500, 1500),      # w5: overlaps w4
        box(8000, 0, 9000, 1000),        # w6
        box(9000, 0, 10000, 1000),       # w7: shares an edge with w6
        box(12000, 0, 13000, 1000),      # w8
        box(13300, 0, 14300, 1000)],     # w9: 0.3 um from w8
    T: [box(500, 0, 900, 1200),          # strap over w0 and w1
        box(12000, 2000, 13000, 3000)],  # t1
    V: [box(12500, 500, 12600, 2500)],   # v0 over w8 and t1
}

#: The partition, by row: which W rows, T rows and V rows are one net.
NETS = [
    ({0, 1}, {0}, set()),
    ({2, 3}, set(), set()),
    ({4, 5}, set(), set()),
    ({6, 7}, set(), set()),
    ({8}, {1}, {0}),
    ({9}, set(), set()),
]


def blob():
    """The stack as GDSII bytes at 1 nm.

    Returns
    -------
    bytes
        The file.
    """
    import _gdsgen

    body = b"".join(_gdsgen.boundary(layer[0], layer[1], ring)
                    for layer, rings in RINGS.items()    # loop-ok: fixed
                    for ring in rings)                   # loop-ok: fixed
    return _gdsgen.library(_gdsgen.structure("TOP", body),
                           user_per_db=1e-3, metres_per_db=1e-9)


def opened(root):
    """The stack, written and opened.

    Parameters
    ----------
    root : str
        A writable temporary directory.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    import _layoutgen
    import davinci

    path = _layoutgen.write(os.path.join(root, "stack.gds"), blob())
    return davinci.Layout(path)


def layers(layout):
    """The three read layers.

    Parameters
    ----------
    layout : davinci.Layout
        From :func:`opened`.

    Returns
    -------
    tuple
        ``(w, t, v)``.
    """
    return (layout.read_layer(*W), layout.read_layer(*T),
            layout.read_layer(*V))


def connected(layout):
    """The stack's connectivity, declared as the docstring says.

    Parameters
    ----------
    layout : davinci.Layout
        From :func:`opened`.

    Returns
    -------
    tuple
        ``(connectivity, w, t, v)``.
    """
    w, t, v = layers(layout)
    c = layout.connectivity()
    c.connect(w, t)
    c.connect(w, v)
    c.connect(v, t)
    return c, w, t, v


def partition(w_ids, t_ids, v_ids):
    """The nets a labelling describes, in the fixture's own vocabulary.

    Parameters
    ----------
    w_ids, t_ids, v_ids : sequence of int
        Net id per row of each layer.

    Returns
    -------
    set of tuple
        One ``(frozenset W rows, frozenset T rows, frozenset V rows)``
        per net, so two labellings compare as partitions, whatever
        numbers they chose.
    """
    nets = {}
    for rows, ids in ((0, w_ids), (1, t_ids), (2, v_ids)):    # loop-ok: fixed
        for row, net in enumerate(ids):                     # loop-ok: fixed
            nets.setdefault(int(net), ([], [], []))[rows].append(row)
    return {tuple(frozenset(part) for part in parts)
            for parts in nets.values()}                     # loop-ok: fixed


EXPECTED = {tuple(frozenset(part) for part in net) for net in NETS}  # loop-ok: fixed
