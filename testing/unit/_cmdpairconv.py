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
"""The replay machinery the three EDGE-PAIR CONVERSION suites share.

ONE CORPUS, THREE COMMANDS, AND EVERY ANSWER IS A CHECK'S ANSWER
CONVERTED. ``polygons``, ``first_edges`` and ``second_edges`` take an
edge-pair layer, so every record here names a PRODUCER -- one of group
7's checks over the same 37 rings, spelled exactly as ``_cmdpairs``
replays it -- and a CONVERSION applied to what it produced. The three
``data/<command>/klayout_0_30_9.json`` are projections of group 7's
manifest and carry its digest.

THREE KINDS OF ANSWER, because the reference holds three things:

* a RAW ``polygons`` record is the reference's region, ONE polygon per
  surviving pair, in the reference's own hull order. It is compared
  against the KERNEL's rings as exact sequences -- start point and
  direction included -- because the kernel reproduces that order.
* a MERGED ``polygons`` record is ``.polygons(e).merged``, the command's
  own answer under the engine's invariant. Three exact integers --
  count, area, bbox -- and, where no hole exists, the rings with every
  straight-through vertex removed: davinci's union keeps the vertex
  where one ring's corner meets another's edge and the reference's
  merge does not, and that is not a difference in what is covered.
  Eight categories are held to davinci's own measured numbers instead,
  each adjudicated in ``_flatdivergence`` (a vertex-touching pair of
  pieces the reference joins into one, an irrational intersection
  rounded a unit apart, a self-intersecting quad's second lobe).
* a ``first_edges`` / ``second_edges`` record is an edge multiset with
  direction, and a ``split`` that says what the two engines can agree
  on: ``receiver`` (a two-layer check: exact), ``reported`` (a symmetric
  check: the reference's own first, its box scanner's, kept as
  ``klayout`` -- davinci answers exactly that for a pair of one
  polygon's edges, the reference's single-polygon scanner order
  (decision 349); ``expected`` is the lesser edge of each reported pair,
  davinci's answer before 1.4.0) and ``scanner`` (a single-layer
  EDGE-receiver check: scanner order on both engines, only the union is
  comparable).

A FOURTH FIXTURE PINS THE KERNEL ALONE. ``data/polygons/
klayout_0_30_9_pairs.json`` is 1,034 HAND-BUILT pairs -- every
degenerate shape the brief names and three seeded random batches --
put through the reference's own scripting API (``RBA::EdgePairs#
polygons`` at six enlargements, ``first_edges``, ``second_edges``).

THE PAIR-FILTER SUITE RIDES THE SAME MACHINERY. ``with_length`` and
``without_length`` on an edge-pair layer are a fourth kind of record --
a producer, a filter with its ``conv_kwargs`` (``both``), and the
reference's PAIRS, compared as ``_cmdpairs.pairs_of`` stores them --
held in ``data/with_length/klayout_0_30_9.json``, with the same 1,034
hand-built pairs put through ``RBA::EdgePairs#with_length`` /
``#with_length_both`` beside it in ``klayout_0_30_9_pairs.json``.
"""

import json
import os

import _cmdbuilders as cb
import _cmdedges as ce
import _cmdpairs as cp

DATA = cp.DATA

#: The producers whose symmetric pairs are pairs of ONE polygon's edges -- the reference's single-polygon checks
#: (run_single_polygon_check), whose first edge davinci answers exactly (checks/pipeline.cpp, one_polygon_order).
#: A space or isolated pair of two polygons keeps the polygon met first, first; the reference's own choice there
#: follows its local processor's visiting order (the owner, 15 Dec: "for space, it should randomly pick one and
#: give the other"), so only the union is compared for those.
ONE_POLYGON = ("width", "notch")
CONTAINERS = cp.CONTAINERS
FILENAME = cp.FILENAME
PAIR_TABLE = os.path.join(DATA, "polygons", "klayout_0_30_9_pairs.json")


def load(command):
    """One conversion command's committed fixture.

    Parameters
    ----------
    command : str
        ``polygons``, ``first_edges`` or ``second_edges``.

    Returns
    -------
    dict
        The projection of group 7's manifest for that command.
    """
    with open(os.path.join(DATA, command, FILENAME), encoding="utf-8") as fh:
        return json.load(fh)


def load_pair_table(command="polygons"):
    """A hand-built pair table, the reference's own API's answers.

    Parameters
    ----------
    command : str, optional
        Whose table: ``polygons`` (the default) carries ``e_values`` and
        each pair's ``polygons`` per enlargement with its first and
        second edge; ``with_length`` carries ``windows`` and each pair's
        four verdicts per window with the reference's rounded lengths.

    Returns
    -------
    dict
        The table.
    """
    path = os.path.join(DATA, command, "klayout_0_30_9_pairs.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def opened(fixture, root, container="gds"):
    """The case, written in one container and opened.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    return cp.opened(fixture, root, container)


def receivers(fixture, layout):
    """The four receivers, merged lazily, as group 7 has them.

    Returns
    -------
    dict
        ``a``, ``b``, ``ae``, ``be``.
    """
    return cp.receivers(fixture, layout)


# ONE CASE PER CONTAINER PER PROCESS, and one run of each producer and
# each conversion. Six modules replay the same twenty checks over the
# same 37 rings, and a check costs a second or two here where a
# conversion's kernel costs milliseconds -- measured: the per-module
# receivers put twelve minutes on the suite. The three fixtures share
# the manifest digest, so any of them rebuilds the case for all.
_SESSION = {}


def session_receivers(container):
    """The receivers for one container, built once per process.

    Parameters
    ----------
    container : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    dict
        From :func:`receivers`, with the producer and conversion
        caches attached. The layout lives as long as the process.
    """
    import tempfile

    if container not in _SESSION:
        fixture = load("polygons")
        root = tempfile.mkdtemp(prefix="g12" + container,
                                dir=os.environ.get("DAVINCI_TEST_TMP"))
        _SESSION[container] = receivers(fixture, opened(fixture, root, container))
    return _SESSION[container]


def produce(record, layers):
    """The edge-pair layer a record's producer makes, computed once per producer.

    Parameters
    ----------
    record : dict
        One entry of a fixture's ``answers``.
    layers : dict
        From :func:`receivers`.

    Returns
    -------
    davinci.layer.Layer
        The check's answer, an owning edge-pair layer.

    Notes
    -----
    CACHED ON THE RECEIVERS. Twenty producers serve a hundred and
    sixty records per container, and a distance check over the corpus
    is the expensive half of every replay; the conversions are cheap.
    The cache lives in the receivers dict so it dies with the module's
    fixture and never outlives the layout it views.
    """
    cache = layers.setdefault("_pairs", {})
    key = record["producer"]
    if key not in cache:
        cache[key] = cp.call({"receiver": record["receiver"], "method": record["method"],
                              "args": record["args"], "kwargs": record["kwargs"]}, layers)
    return cache[key]


def call(record, layers):
    """Replay one record: the producer, then the conversion, each once.

    Returns
    -------
    davinci.layer.Layer
        A polygon layer or an edge layer.

    Notes
    -----
    CACHED BESIDE THE PRODUCERS, for the same reason: the merged
    ``polygons`` answer pays the union, and the per-record and the
    holder-level replays ask for the same sixty of them.
    """
    cache = layers.setdefault("_converted", {})
    kwargs = record.get("conv_kwargs", {})
    key = (record["producer"], record["conversion"], tuple(record["conv_args"]),
           tuple(sorted(kwargs.items())))
    if key not in cache:
        cache[key] = getattr(produce(record, layers),
                             record["conversion"])(*record["conv_args"], **kwargs)
    return cache[key]


def _rings(x, y, sizes):
    """A ragged vertex stream as a sorted list of rings, exact sequences."""
    out, off = [], 0
    for n in sizes:                                     # loop-ok: rows
        out.append([[x[i], y[i]] for i in range(off, off + n)])
        off += n
    return sorted(out, key=json.dumps)


def kernel_rings(pairs, e_um):
    """The kernel's per-pair rings, exactly as the reference orders them.

    Parameters
    ----------
    pairs : davinci.layer.Layer
        An edge-pair layer or reference.
    e_um : int or float
        The enlargement in microns.

    Returns
    -------
    list of list
        Sorted rings, one per surviving pair.

    Notes
    -----
    THE COMMAND'S OWN KERNEL. ``polygons`` hands its pairs to
    ``_kernel.pair_polygons`` with the enlargement converted by the
    interface's ``signed_distance`` and merges what comes back; this
    asks the same compiled kernel, before the merge, so the raw
    per-pair rings are compared with the reference's raw region.
    """
    from davinci import _kernel
    from davinci._port_p8_cmds import signed_distance

    arr = pairs.edge_pair_array
    dist = signed_distance(e_um, pairs.layout.dbu)
    x, y, sizes, _keep = _kernel.pair_polygons(
        (arr.a_x1, arr.a_y1, arr.a_x2, arr.a_y2),
        (arr.b_x1, arr.b_y1, arr.b_x2, arr.b_y2), dist)
    return _rings(x.tolist(), y.tolist(), sizes.tolist())


def rings_of(layer):
    """One polygon layer's rings as stored, sorted.

    Returns
    -------
    list of list
        ``[[x, y], ...]`` per ring, in stored order.
    """
    x, y, sizes, _offsets = layer.row_vertices()
    return _rings(x.tolist(), y.tolist(), sizes.tolist())


def _canonical(points):
    pts = [tuple(p) for p in points]
    a2 = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    if a2 > 0:
        pts = pts[::-1]
    k = min(range(len(pts)), key=lambda i: (pts[i][1], pts[i][0]))
    return [list(p) for p in pts[k:] + pts[:k]]


def simplified(points):
    """A ring with every straight-through vertex removed, canonical.

    Parameters
    ----------
    points : list
        ``[[x, y], ...]``.

    Returns
    -------
    list
        Rotated to its lowest ``(y, x)`` vertex and wound negative,
        with no vertex lying on the line between its neighbours.
    """
    pts = [tuple(p) for p in points]
    changed = True
    while changed and len(pts) > 2:                     # loop-ok: fixpoint
        changed, out = False, []
        for i, b in enumerate(pts):                      # loop-ok: rows
            a, c = pts[i - 1], pts[(i + 1) % len(pts)]
            if (b[0] - a[0]) * (c[1] - b[1]) == (b[1] - a[1]) * (c[0] - b[0]) and b != a:
                changed = True
                continue
            out.append(b)
        pts = out
    return _canonical(pts)


def simplified_rings(layer):
    """One polygon layer's rings, simplified and sorted.

    Returns
    -------
    list of list
        From :func:`simplified`.
    """
    return sorted((simplified(r) for r in rings_of(layer)), key=json.dumps)


def edges_of(layer):
    """One edge layer as the sorted edge list a fixture stores.

    Returns
    -------
    list of list
        ``[x1, y1, x2, y2]`` per row in dbu, sorted, direction included.
    """
    return [list(e) for e in ce.edges_of(layer)]


def assert_record(record, layers, adjudicated=None):
    """One fixture record against the engine.

    Parameters
    ----------
    record : dict
        One entry of a fixture's ``answers``.
    layers : dict
        From :func:`receivers`.
    adjudicated : dict, optional
        Merged ``polygons`` categories held to davinci's own measured
        ``count`` / ``area_dbu2`` (and ``bbox`` where it differs),
        each with an entry in ``_flatdivergence``. Not a waiver: the
        numbers may not drift.

    Returns
    -------
    None
        The assertions are the result.
    """
    category = record["category"]
    pairs = produce(record, layers)
    conv = record["conversion"]
    if conv in ("with_length", "without_length"):
        # A LENGTH FILTER ANSWERS PAIRS: a reference into the producer's
        # rows, compared as the nine-column multiset the pair suites
        # store, unordered for the scanner-order producers as they are.
        got = cp.pairs_of(call(record, layers), record["unordered"])
        assert got == record["pairs"], (
            f"{category}: {len(got)} pairs against {record['count']}")
        return
    if conv == "polygons" and not record["merged"]:
        e = record["conv_args"][0] if record["conv_args"] else 0
        got = kernel_rings(pairs, e)
        assert got == sorted(record["polygons"], key=json.dumps), (
            f"{category}: {len(got)} raw rings against {record['count']}")
        return
    layer = call(record, layers)
    if conv == "polygons":
        got = cb.answer(layer)
        held = (adjudicated or {}).get(category)
        if held is None:
            want = {"count": record["count"], "area_dbu2": record["area_dbu2"],
                    "bbox": record["bbox"]}
            assert got == want, f"{category}: {got} against {want}"
            if "simplified" in record:
                assert simplified_rings(layer) == record["simplified"], (
                    f"{category}: the merged rings differ beyond a "
                    f"straight-through vertex")
            return
        assert got["count"] == held["count"], f"{category} count (adjudicated)"
        assert got["area_dbu2"] == held["area_dbu2"], f"{category} area (adjudicated)"
        assert got["bbox"] == held.get("bbox", record["bbox"]), f"{category} bbox"
        return
    got = edges_of(layer)
    assert len(got) == record["count"], f"{category}: {len(got)} edges"
    if record["split"] == "receiver":
        assert got == record["expected"], f"{category}: the {conv} differ"
    elif record["split"] == "reported" and record["producer"] in ONE_POLYGON:
        assert got == record["klayout"], f"{category}: the {conv} differ from the reference's own"
    other = "second_edges" if conv == "first_edges" else "first_edges"
    twin = call(dict(record, conversion=other, conv_args=[]), layers)
    both = sorted(got + edges_of(twin), key=json.dumps)
    assert both == sorted(record["union"], key=json.dumps), (
        f"{category}: first and second together are not the pairs' edges")
