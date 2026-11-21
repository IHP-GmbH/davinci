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
"""The replay machinery the fourteen EDGE-receiver suites share.

ONE CORPUS, FOURTEEN COMMANDS. Every relation and every per-edge filter
answers over the SAME 49 rings, so ``data/<command>/
klayout_0_30_9_edges.json`` is one projection of one manifest and the
geometry in all fourteen is identical by construction. Each fixture
records the manifest's digest, so a projection that drifted from its
source is visible rather than quietly disagreeing with its siblings.

A SECOND FIXTURE FILE, NEVER A REPLACEMENT. Ten of these commands
already have a ``klayout_0_30_9.json`` measured on a POLYGON receiver by
group 1. The same command asked of edges is a different question with a
different answer, and both oracles are kept.

THE ANSWER IS THE EDGE SET, not a count. An edge has no area, so
counting would let a wrong answer through: two engines that disagree
about WHICH edges survive can still agree about how many. Every
assertion here compares the sorted list of ``(x1, y1, x2, y2)`` in dbu,
DIRECTION INCLUDED -- the reference's own identity is
direction-sensitive, so normalising the endpoints would hide a real
class of difference.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring lists, through the suite's own encoders -- the
same writers the reference answers were measured against -- and both
containers are replayed, which is what proves the two decoders agree
rather than assuming it.
"""

import json
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
FILENAME = "klayout_0_30_9_edges.json"


def load(command):
    """One command's committed edge fixture.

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


def _blob(fixture, container):
    """The case as one container's bytes.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    container : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    bytes
        The file.
    """
    dbu = fixture["dbu_per_um"]
    rings = fixture["rings"]
    if container == "gds":
        import _gdsgen

        body = b"".join(_gdsgen.boundary(r["layer"], r["datatype"],
                                         [tuple(p) for p in r["points"]])
                        for r in rings)
        return _gdsgen.library(_gdsgen.structure(fixture["top"], body),
                               user_per_db=1.0 / dbu,
                               metres_per_db=1e-6 / dbu)
    import _oasisgen

    body = b"".join(_oasisgen.polygon(r["layer"], r["datatype"],
                                      [tuple(p) for p in r["points"]],
                                      kind=4)
                    for r in rings)
    head = (_oasisgen.cellname(fixture["top"]) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    return _oasisgen.assemble(head + body, unit=dbu)


def opened(fixture, root, container="gds"):
    """The case, written and opened.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    root : str
        The run's temporary directory.
    container : str, optional
        Which container to write.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    import _layoutgen
    import davinci

    path = _layoutgen.write(os.path.join(root, f"case.{container}"),
                            _blob(fixture, container))
    return davinci.Layout(path)


class _Receivers(dict):
    """The fixture's layers, with each merge paid ON FIRST USE.

    Notes
    -----
    LAZY BECAUSE THE MERGES ARE NOT FREE. Eighteen test files build this
    per test, and merging four edge layers up front put 130 seconds on
    the unit suite -- past the battery's 300 s cap on the ``units``
    gate. Almost no test uses all four. So the RAW reads happen at
    construction, which is cheap, and a merged name is computed the
    first time it is asked for and then kept.

    IT IS A ``dict``, so every ``case["se"]`` in those files is
    unchanged and no test knows this is here.
    """

    #: edge name -> (the polygon read it is taken from, raw?).
    _OF = {"se": ("s", False), "ee": ("e", False),
           "ie": ("i", False), "fe": ("f", False),
           "se_raw": ("s", True), "ee_raw": ("e", True),
           "ie_raw": ("i", True), "fe_raw": ("f", True)}

    def __missing__(self, key):
        """Build one edge receiver the first time its name is read."""
        if key not in self._OF:
            raise KeyError(key)
        polygons, raw = self._OF[key]
        base = dict.__getitem__(self, polygons)
        got = (base.raw() if raw else base).to_edges()
        self[key] = got
        return got


def receivers(fixture, layout):
    """The five layers the fixtures name, by their short names.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        ``se`` the relation subject's edges, ``r`` the polygon
        argument AS DRAWN and ``rp`` the same read as every command
        reads it, ``ee`` the edge argument and identity subject, ``ie``
        the identity argument, ``fe`` the filter subject -- every edge
        receiver MERGED. ``se_raw``, ``ee_raw``, ``ie_raw`` and
        ``fe_raw`` are the same four UNMERGED -- the edges of the RAW
        polygons, ``input(..).raw.edges`` as ``probe18`` spells it, since
        ``to_edges()`` on a merged-semantics receiver reads the merged
        polygons as the reference's ``edges`` does -- and what the raw
        half of the ruling is asserted against. Merges are LAZY -- see
        :class:`_Receivers`.

    Notes
    -----
    EVERY EDGE RECEIVER IS MERGED HERE, OUT LOUD, and that is what puts
    the two engines on one footing rather than a convention apart. The
    reference applies merged semantics to an edge receiver before every
    relation and offers NO raw spelling for them -- measured, ``probe18``
    in group 5's directory: ``se.outside(rr)`` and
    ``se.raw.outside(rr)`` are the same 46 rows. The stored oracle is
    therefore the MERGED answer.

    Davinci reads a polygon receiver through its merged polygons, so
    ``to_edges()`` IS the reference's ``edges``: the merged polygons'
    boundaries, an interior seam of two abutting rows no edge. The
    edge merge of the raw edges is not the same thing -- it cancels
    coincident walls but keeps every crossing -- which is why the
    merged names are built from the polygons and not from the raw
    edges.

    THE FILTERS ARE THE ONE PLACE THE REFERENCE HAS BOTH, and the raw
    half is locked separately: ``ee.with_length(5.0)`` is 0 under merged
    semantics and ``ee.raw.with_length(5.0)`` is 4, so
    ``test_cmd_with_length`` asserts davinci's raw receiver answers 4
    and its ``merged()`` one answers 0.
    """
    # ONE READ PER LAYER, and every edge name is taken from that read
    # lazily -- `to_edges()` of the merged-semantics receiver for the
    # merged name, of its `raw()` view for the raw one: a layer may be
    # read once, because two handles onto one array would let a
    # `forget()` through either invalidate both.
    # THE ARGUMENT AS DRAWN: the probe's `rr` is the raw polygon
    # layer, and a count is over its rows one by one -- which is what
    # the stored answers hold (measured: four edges against two abutting
    # argument boxes under a count of two, not two).
    plain = layout.read_layer(*fixture["r_layer"])
    return _Receivers({
        "r": plain.raw(),
        "rp": plain,
        "s": layout.read_layer(*fixture["s_layer"]),
        "e": layout.read_layer(*fixture["e_layer"]),
        "i": layout.read_layer(*fixture["i_layer"]),
        "f": layout.read_layer(*fixture["f_layer"])})


def edges_of(layer):
    """One result layer as the sorted edge list a fixture stores.

    Parameters
    ----------
    layer : davinci.layer.Layer
        An edge layer or edge reference.

    Returns
    -------
    list of list
        ``[x1, y1, x2, y2]`` per row in dbu, sorted.
    """
    array = layer.edge_array
    return sorted([int(array.x1[i]), int(array.y1[i]),
                   int(array.x2[i]), int(array.y2[i])]
                  for i in range(layer.size))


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
        The command's answer.

    Notes
    -----
    ``"absolute"`` IS PASSED THROUGH AS THE STRING the fixture stores,
    which is also the module constant -- so the replay exercises the
    spelling a deck writes rather than a test-only shortcut.
    """
    receiver = layers[record["receiver"]]
    args = list(record["args"])
    if record["argument"] is not None:
        args.insert(0, layers[record["argument"]])
    return getattr(receiver, record["method"])(*args)


def answers(fixture, command=None):
    """The fixture's records, optionally for one method only.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    command : str, optional
        Keep only the records whose ``method`` is this.

    Returns
    -------
    list of dict
        The matching records, in fixture order.
    """
    rows = fixture["answers"]
    if command is None:
        return rows
    return [r for r in rows if r["method"] == command]
