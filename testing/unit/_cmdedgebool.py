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
"""The receivers of the EDGE-BOOLEAN oracle -- ``and`` and ``not``.

ONE CASE, TWO COMMANDS.
``data/and/klayout_0_30_9_edge_booleans.json`` and
``data/not/klayout_0_30_9_edge_booleans.json`` are two projections of
one 37-ring manifest (group 6's), and both sit BESIDE the polygon
fixture of the same name that group 4 measured: the same operator asked
of edges is a different question with a different answer, and both
oracles are kept.

ITS OWN FILE NAME, and that is a merge decision worth reading. Group 14
gave the SAME two commands an edge receiver with a POLYGON argument --
the clip -- and stored its answers under
``data/<cmd>/klayout_0_30_9_edges.json``, the name :mod:`_cmdedges`
computes for every edge command it owns. Two manifests of different
shape cannot share one path, and the shared name belongs to the shared
module, so this one is spelled out here instead.

WHAT THE RECEIVERS ARE. The operands of every fenced deck site are
``x.edges`` of a polygon layer, so that is what the fixture names --
never a hand-built edge layer:

    ae, be, ce   the RAW boundary edges of A, B and C, one ring at a
                 time, wall and all, which is what ``to_edges`` gives
    am, bm       the boundary of the MERGED region of A and B, which is
                 the reference's ``input(l, d).edges`` on a clean layer
    df2a_left    ``(a - c).to_edges()``, the DF.2a deck shape's receiver
    df2a_right   ``(c & a).to_edges()``, its argument

Everything but ``load``/``opened``/``edges_of``/``call`` is borrowed
from :mod:`_cmdedges` unchanged: the encoders, the container loop and
the sorted direction-included edge list are the same machinery group 5
built, and a second copy would only drift.
"""

import json
import os

from _cmdedges import CONTAINERS, DATA, answers, call, edges_of, opened  # noqa: F401

__all__ = ["CONTAINERS", "FILENAME", "answers", "call", "edges_of",
           "load", "opened", "receivers"]

FILENAME = "klayout_0_30_9_edge_booleans.json"


def load(command):
    """One command's committed edge-BOOLEAN fixture.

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


class _Receivers(dict):
    """The fixture's layers, each derived form built ON FIRST USE.

    Notes
    -----
    LAZY FOR THE SAME REASON AS ``_cmdedges._Receivers``: the region
    merges and the two polygon booleans behind the derived names are
    not free, and no single test reads all of them.
    """

    # THE RAW EDGES, as the stored answers were measured: every wall a
    # ring writes is in the receiver, twice for two abutting rings,
    # and the boolean's winding is what cancels it -- `raw.edges` on
    # the reference. `to_edges()` of the merged-semantics receiver has
    # no wall to begin with, and `am`/`bm` spell that form.
    _OF = {
        "ae": lambda d: d["a"].raw().to_edges(),
        "be": lambda d: d["b"].raw().to_edges(),
        "ce": lambda d: d["c"].raw().to_edges(),
        "am": lambda d: d["a"].merged().to_edges(),
        "bm": lambda d: d["b"].merged().to_edges(),
        "df2a_left": lambda d: (d["a"] - d["c"]).to_edges(),
        "df2a_right": lambda d: (d["c"] & d["a"]).to_edges(),
    }

    def __missing__(self, key):
        """Build one derived layer the first time it is read."""
        if key not in self._OF:
            raise KeyError(key)
        got = self._OF[key](self)
        self[key] = got
        return got


def receivers(fixture, layout):
    """The three polygon layers, and every derived edge layer lazily.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        ``a``, ``b``, ``c`` read once; ``ae``, ``be``, ``ce``, ``am``,
        ``bm``, ``df2a_left``, ``df2a_right`` on first use.
    """
    return _Receivers({
        "a": layout.read_layer(*fixture["a_layer"]),
        "b": layout.read_layer(*fixture["b_layer"]),
        "c": layout.read_layer(*fixture["c_layer"])})
