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
"""The replay machinery the command-set suites share.

ONE CORPUS, FIVE COMMANDS. ``merged``, ``merged_props``, ``evaluate``,
``selected_if`` and ``evaluate_nets`` read the SAME twenty-nine rings,
so ``data/<command>/klayout_0_30_9.json`` is one projection of one
manifest and the geometry in all five is identical by construction.
Each fixture records the manifest's digest, so a projection that
drifted from its source is visible rather than quietly disagreeing
with its siblings.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring lists, through the suite's own encoders -- the
same writers the reference answers were measured against.

GEOMETRY IS THREE INTEGERS; A PROPERTY IS A FLOAT AND CANNOT BE.
Row count, area in dbu^2 and the four bbox corners are exact on both
sides. A property value is not: the reference computes it in MICRONS,
so the 2x2 um box reads its area back as 3.9999999999999716 from the
GDS and as 4.0 from the OASIS holding the same rings -- a relative
7.1e-15 that is the GDS header's double-encoded dbu, not a
disagreement about geometry. Davinci computes in dbu and divides once,
so it answers 4.0 for both containers. :data:`PROP_RTOL` is the
tolerance that fact justifies, and it is three orders of magnitude
tighter than the gap it has to absorb.
"""

import json
import math
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
# The measured container gap is 7.1e-15 relative; this leaves three
# decades of headroom and still fails a real arithmetic difference.
PROP_RTOL = 1e-12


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
    path = os.path.join(DATA, command, "klayout_0_30_9.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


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


def layers(fixture, layout):
    """The six source layers the suites read, RAW.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        ``a`` and ``b`` (the overlap corpus and its second operand),
        ``p`` (the property band), and ``g``, ``m``, ``d`` (the net
        stack), every one of them the stored rows.

    Notes
    -----
    RAW, AND THE DECK SAID SO TOO. The reference deck spells the
    overlap operands ``input(55, 0).raw`` precisely because a clean
    ``input`` merges before the command sees it -- and an overlap count
    measured on an already-merged layer counts an answer rather than
    the file.
    """
    return {k: layout.read_layer(*fixture[f"{k}_layer"])
            for k in ("a", "b", "p", "g", "m", "d")}   # loop-ok: fixed


def fresh(layer):
    """A private copy of a layer's rows, for an IN-PLACE command.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The source rows.

    Returns
    -------
    davinci.layer.Layer
        A reference naming every one of them, carrying its own
        property columns.

    Notes
    -----
    WHY A SUITE NEEDS THIS. ``evaluate`` writes onto its receiver, and
    the reference's out-of-place spelling -- ``evaluated`` -- is not on
    the command list this campaign implements. So a test that wants two
    differently-annotated copies of one layer asks for two references
    over it, which is free: no geometry is copied and each carries its
    own properties.

    IT IS ALSO THE ONLY WAY TO READ ONE LAYER TWICE. ``read_layer``
    refuses a second handle onto arrays it has already handed out.
    """
    return layer.select(list(range(layer.size)))


def answer(layer):
    """One result layer as the three integers a fixture stores.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon or edge result.

    Returns
    -------
    dict
        ``count``, ``area_dbu2`` and ``bbox``.
    """
    box = layer.bbox
    corners = None if box.empty else list(box.coords_dbu)
    area = 0 if layer.lay_type.startswith("edge") else int(layer.area().value)
    return {"count": layer.size, "area_dbu2": area, "bbox": corners}


def agrees(layer, record, edges=False):
    """Whether a result matches the stored reference answer.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The result.
    record : dict
        The fixture's record for that variant.
    edges : bool, optional
        True for an edge result, which carries only a row count.

    Returns
    -------
    tuple
        ``(got, want)`` -- two dicts, compared field by field by the
        caller so a failure names which field moved.
    """
    got = answer(layer)
    if edges:
        return {"count": got["count"]}, {"count": record["count"]}
    return got, {"count": record["count"],
                 "area_dbu2": record["area_dbu2"],
                 "bbox": record["bbox"]}


def rows(layer):
    """A property-carrying result as the fixture's row list.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon result.

    Returns
    -------
    list of dict
        One ``{"bbox": [...], "props": {...}}`` per row, sorted the
        way the reference deck sorted its own -- by the JSON text -- so
        two engines that agree about a set agree about this list.
    """
    import numpy as np

    x, y, sizes, offsets = layer.row_vertices()
    starts = np.asarray(offsets[:-1])
    xs, ys = np.asarray(x), np.asarray(y)
    if xs.size:
        lo_x = np.minimum.reduceat(xs, starts)
        hi_x = np.maximum.reduceat(xs, starts)
        lo_y = np.minimum.reduceat(ys, starts)
        hi_y = np.maximum.reduceat(ys, starts)
    else:
        lo_x = hi_x = lo_y = hi_y = np.zeros(0, dtype=np.int64)
    table = layer.props
    out = [{"bbox": [int(lo_x[i]), int(lo_y[i]),
                     int(hi_x[i]), int(hi_y[i])],
            "props": {k: v[i] for k, v in table.items()
                      if v[i] is not None}}       # loop-ok: layers
           for i in range(int(sizes.size))]       # loop-ok: args
    return sorted(out, key=lambda r: json.dumps(r, sort_keys=True))


def props_match(got, want):
    """Whether two row lists agree, geometry exactly and values to tolerance.

    Parameters
    ----------
    got : list of dict
        From :func:`rows`.
    want : list of dict
        The fixture's ``rows``.

    Returns
    -------
    list of str
        One line per disagreement, empty when they match.
    """
    if len(got) != len(want):
        return [f"row count {len(got)} != {len(want)}"]
    bad = []
    for i, (a, b) in enumerate(zip(got, want)):       # loop-ok: args
        if a["bbox"] != b["bbox"]:
            bad.append(f"row {i}: bbox {a['bbox']} != {b['bbox']}")
            continue
        if sorted(a["props"]) != sorted(b["props"]):
            bad.append(f"row {i}: keys {sorted(a['props'])} != "
                       f"{sorted(b['props'])}")
            continue
        bad += [f"row {i}: {k} = {a['props'][k]!r} != {b['props'][k]!r}"
                for k in sorted(b["props"])           # loop-ok: layers
                if not _same(a["props"][k], b["props"][k])]
    return bad


def _same(got, want):
    """One property value against the reference's, to :data:`PROP_RTOL`.

    Parameters
    ----------
    got, want : float or str
        The two values.

    Returns
    -------
    bool
        True when they agree.
    """
    if isinstance(want, str) or isinstance(got, str):
        return got == want
    return math.isclose(got, want, rel_tol=PROP_RTOL, abs_tol=1e-15)
