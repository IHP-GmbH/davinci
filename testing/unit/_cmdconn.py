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
"""The replay machinery the connectivity suites share.

ONE CASE, FOUR FIXTURES. ``data/{nets,props_eq,antenna_check,
perimeter_only}/klayout_0_30_9.json`` are projections of one 75-ring
manifest, each with
the categories its command owns and KLayout 0.30.9's answer to them,
measured once on both containers and cross-checked on 0.30.11.

WHAT IS COMPARED, per kind of answer:

* a NET PARTITION -- per layer, the set of nets, each as its row
  count, doubled area and box. The reference registers a flat layer's
  shapes as they are but BREAKS one kind of polygon into pieces for its
  hierarchical processing (a half-Manhattan outline past 16 vertices
  and an area ratio past 3), so the row count of that one net is the
  declared divergence and everything else is exact.
* EDGE PAIRS -- the multiset, both edges with direction and the pair's
  symmetry, in the reference's own lesser/greater order.
* POLYGONS -- the multiset of rings with COLLINEAR VERTICES REMOVED on
  both sides and the start and winding normalised: the reference's
  merge drops a seam vertex where two boxes overlapped and davinci's
  keeps it, which is the same geometry spelled two ways.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring lists, and both containers are replayed.
"""

import json
import os

import _cmdedges as _edges

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
FILENAME = "klayout_0_30_9.json"
TILE = 20000


def load(command):
    """One command's committed fixture.

    Parameters
    ----------
    command : str
        ``nets``, ``props_eq``, ``antenna_check`` or ``perimeter_only``.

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


def layers(fixture, layout):
    """Every layer of the case, read once, by the manifest's short name.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        Lower-case short name (``w``, ``t``, ``m1``, ...) to the read
        layer.
    """
    return {name.lower(): layout.read_layer(*where)
            for name, where in fixture["layers"].items()}   # loop-ok: fixed


#: How many of the antenna fixture's declarations precede its first stage.
STAGE_ONE = 8


def connected(fixture, found, layout, upto=None):
    """A connectivity with the fixture's declarations, in deck order.

    Parameters
    ----------
    fixture : dict
        From :func:`load`; ``fixture["connects"]`` is the list.
    found : dict
        From :func:`layers`.
    layout : davinci.Layout
        The opened case.
    upto : int, optional
        Declare only the first ``upto`` pairs -- the antenna deck grows
        its stack between checks.

    Returns
    -------
    davinci.connectivity.Connectivity
        Declared, not yet extracted.
    """
    c = layout.connectivity()
    pairs = fixture["connects"] if upto is None else fixture["connects"][:upto]
    for a, b in pairs:                                     # loop-ok: args
        c.connect(found[a], found[b])
    return c


def receivers(fixture, layout):
    """The case's layers plus its connectivity, ready for the replay.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        The layers by short name, ``connectivity`` with the fixture's
        declarations -- the FIRST STAGE of them for an antenna fixture,
        whose ``grown`` holds the whole stack -- and, for the props
        fixture, ``wn`` and ``tn``: the MERGED net layers of W and T,
        because the checks run over merged rows and the caller merges
        out loud.
    """
    found = layers(fixture, layout)
    if fixture["command"] == "props_eq":
        c = found["connectivity"] = connected(fixture, found, layout)
        found["wn"] = c.nets(found["w"]).merged()
        found["tn"] = c.nets(found["t"]).merged()
    elif fixture["command"] == "nets":
        found["connectivity"] = connected(fixture, found, layout)
    else:
        found["connectivity"] = connected(fixture, found, layout, STAGE_ONE)
        found["grown"] = connected(fixture, found, layout)
    return found


def markers():
    """The option objects a fixture names, by their deck spelling."""
    import davinci

    return {"props_eq": davinci.props_eq, "props_ne": davinci.props_ne,
            "props_copy": davinci.props_copy,
            "transparent": davinci.transparent}


def call(record, found):
    """Replay one props record against the engine.

    Parameters
    ----------
    record : dict
        One entry of the props fixture's ``answers``.
    found : dict
        From :func:`receivers`.

    Returns
    -------
    davinci.layer.Layer
        The edge-pair layer.
    """
    words = markers()
    positional = [found[a] if isinstance(a, str) and a in found
                  else words[a] if isinstance(a, str) else a
                  for a in record["args"]]                  # loop-ok: args
    named = {k: (words[v] if isinstance(v, str) else v)
             for k, v in record["kwargs"].items()}          # loop-ok: args
    receiver = found[record["receiver"]]
    return getattr(receiver, record["method"])(*positional, **named)


def spec(item, found):
    """An antenna operand from its fixture spelling.

    Parameters
    ----------
    item : str or list
        A layer name, ``[constructor, layer, thickness]``, or the oracle-only
        ``["factors", layer, area_factor, perimeter_factor]`` form.
    found : dict
        From :func:`receivers`.

    Returns
    -------
    object
        A layer or an ``AreaAndPerimeter``.
    """
    import davinci
    from davinci.connectivity import AreaAndPerimeter

    if isinstance(item, str):
        return found[item]
    kind, layer, *factors = item
    if kind == "factors":
        return AreaAndPerimeter(found[layer], *factors)
    thickness, = factors
    return getattr(davinci, kind)(found[layer], thickness)


def diodes(record, found):
    """The diode arguments of one antenna record.

    Parameters
    ----------
    record : dict
        The fixture record.
    found : dict
        From :func:`receivers`.

    Returns
    -------
    list
        Bare layers and ``[layer, factor]`` pairs, as the deck passes them.
    """
    return [found[d] if isinstance(d, str) else [found[d[0]], d[1]]
            for d in record["diodes"]]                     # loop-ok: args


def antenna(record, found, connectivity):
    """Replay one antenna record.

    Parameters
    ----------
    record : dict
        The fixture record.
    found : dict
        From :func:`receivers`.
    connectivity : davinci.connectivity.Connectivity
        Declared to the record's stage.

    Returns
    -------
    davinci.layer.Layer
        The violating nets' merged metal.
    """
    return connectivity.antenna_check(spec(record["gate"], found),
                                      spec(record["metal"], found),
                                      record["ratio"], *diodes(record, found))


def _lesser(edge):
    """The reference's edge order: p1 then p2, each point y then x."""
    return (edge[1], edge[0], edge[3], edge[2])


def pairs_of(layer):
    """One edge-pair layer as the sorted nine-column rows a fixture stores.

    Parameters
    ----------
    layer : davinci.layer.Layer
        An edge-pair layer.

    Returns
    -------
    list of list
        ``[ax1, ay1, ax2, ay2, sep, bx1, by1, bx2, by2]`` per row.
    """
    array = layer.edge_pair_array
    rows = []
    for i in range(layer.size):                            # loop-ok: rows
        first = [int(array.a_x1[i]), int(array.a_y1[i]),
                 int(array.a_x2[i]), int(array.a_y2[i])]
        second = [int(array.b_x1[i]), int(array.b_y1[i]),
                  int(array.b_x2[i]), int(array.b_y2[i])]
        sep = "|" if bool(array.symmetric[i]) else "/"
        if sep == "|":
            first, second = sorted((first, second), key=_lesser)
        rows.append(first + [sep] + second)
    return sorted(rows, key=json.dumps)


def compress(points):
    """A ring with its collinear vertices removed.

    Parameters
    ----------
    points : list of tuple
        The ring.

    Returns
    -------
    list of tuple
        Every vertex where the outline turns.
    """
    kept = []
    n = len(points)
    for i in range(n):                                     # loop-ok: rows
        a, b, c = points[i - 1], points[i], points[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]):
            kept.append(tuple(b))
    return kept


def canonical(points):
    """A ring as one spelling: compressed, least vertex first, either winding.

    Parameters
    ----------
    points : list
        The ring, as tuples or two-element lists.

    Returns
    -------
    list of list
        The canonical spelling.
    """
    pts = compress([tuple(p) for p in points])
    best = None
    for seq in (pts, pts[::-1]):                           # loop-ok: fixed
        k = min(range(len(seq)), key=lambda i: seq[i])
        turned = seq[k:] + seq[:k]
        best = turned if best is None or turned < best else best
    return [list(p) for p in best]


def polygons_of(layer):
    """One polygon layer as the sorted canonical rings a fixture stores.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    list of list
        Sorted canonical rings.
    """
    return sorted((canonical(layer.vertices_of(i).tolist())
                   for i in range(layer.size)), key=json.dumps)   # loop-ok: rows


def stored_polygons(record):
    """A fixture record's polygons in the same canonical spelling."""
    return sorted((canonical(p) for p in record["polygons"]), key=json.dumps)


def net_records(layer):
    """A net layer's partition as the records the nets fixture stores.

    Parameters
    ----------
    layer : davinci.layer.Layer
        From ``connectivity.nets``.

    Returns
    -------
    list of dict
        One ``{rows, area2, bbox}`` per net, sorted.
    """
    import _klgeom

    a2 = _klgeom.row_area2(layer)
    ids = layer.net_ids
    out = {}
    for row in range(layer.size):                          # loop-ok: rows
        pts = layer.vertices_of(row)
        rec = out.setdefault(int(ids[row]), {"rows": 0, "area2": 0,
                                             "bbox": None})
        rec["rows"] += 1
        rec["area2"] += int(a2[row])
        box = [int(pts[:, 0].min()), int(pts[:, 1].min()),
               int(pts[:, 0].max()), int(pts[:, 1].max())]
        rec["bbox"] = box if rec["bbox"] is None else [
            min(rec["bbox"][0], box[0]), min(rec["bbox"][1], box[1]),
            max(rec["bbox"][2], box[2]), max(rec["bbox"][3], box[3])]
    return sorted(out.values(), key=json.dumps)


def stored_nets(fixture, name):
    """The fixture's partition of one layer, without the raw rings."""
    return sorted(({"rows": n["rows"], "area2": n["area2"], "bbox": n["bbox"]}
                   for n in fixture["nets"][name]), key=json.dumps)


def block_of(rows, name):
    """The rows whose first coordinate sits in one x tile."""
    x0 = {"bridge": 0, "shield": 1, "leak": 2, "notch": 3, "sep": 4,
          "sized": 5}[name] * TILE
    return [r for r in rows if x0 <= r[0] < x0 + TILE]
