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
"""The replay machinery the ten builder suites share.

ONE CORPUS, TEN COMMANDS. ``join``, ``and``, ``not``, ``or``, ``sized``,
``extents``, ``holes``, ``corners``, ``extended`` and ``extended_in``
build geometry from the SAME nineteen rings, so
``data/<command>/klayout_0_30_9.json`` is one projection of one
manifest and the geometry in all ten is identical by construction. Each
fixture records the manifest's digest, so a projection that drifted
from its source is visible rather than quietly disagreeing with its
siblings.

NO LAYOUT IS COMMITTED. The case is rebuilt in the run's temporary
directory from its ring lists, a few hundred bytes at a time, through
the suite's own encoders -- the same writers the reference answers were
measured against.

THE ANSWER IS THREE INTEGERS, not a report. Row count, area in dbu^2
and the four bbox corners: enough to catch a wrong shape, a dropped
row or a shifted coordinate, and all of it exact -- no float is stored
and none is compared.

THE CONTAINER IS PART OF THE CASE. ``case.oas`` and ``case.gds`` hold
the same rings and every answer here is invariant under the container,
so replaying both is what proves the two decoders agree rather than
assuming it.
"""

import json
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")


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


def receivers(fixture, layout):
    """The three source layers every suite reads.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    tuple
        ``(a, b, edges)`` -- the two polygon operands and the
        keyhole-free layer the edge receivers are derived from, all
        RAW, exactly as the file wrote them.

    Notes
    -----
    RAW, AND THE ORACLE TESTS SAY ``merged()`` THEMSELVES. The
    reference deck spells the operands ``input(55, 0)`` and
    ``input(56, 0)``, and a KLayout ``input`` hands back a region with
    MERGED SEMANTICS already applied; davinci's ``read_layer`` is
    always the stored rows, by ruling. So a comparison against the
    stored oracle has to merge, and it does that AT THE CALL, where it
    is visible -- not here, where it would also silently renumber the
    rows every property test indexes with ``select([0])``.
    """
    a = layout.read_layer(*fixture["a_layer"])
    b = layout.read_layer(*fixture["b_layer"])
    return a, b, layout.read_layer(*fixture["e_layer"]).to_edges()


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

    Notes
    -----
    THE ROWS AS PRODUCED. A stored answer is the reference's output
    layer as it was written -- one polygon per row the command made,
    overlaps and all, which is how KLayout writes a generated layer
    -- so the count is the row count and the area is the rows' own
    sum, each row alone, taken from the rows themselves rather than
    through ``area()``, which reads the merged polygons.
    """
    box = layer.bbox
    corners = None if box.empty else list(box.coords_dbu)
    if layer.lay_type.startswith("edge"):
        area = 0
    elif getattr(layer, "_clean", False):
        # ALREADY MERGED ROWS -- a merge's, a boolean's, `polygons`' -- carry
        # their holes as the union wrote them, and their area is their own
        area = int(layer.area().value)
    else:
        area = _rows_area(layer)
    return {"count": layer.size, "area_dbu2": area, "bbox": corners}


def _rows_area(layer):
    """The rows' own area sum in dbu^2, every row counted alone.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference.

    Returns
    -------
    int
        The floored-half shoelace sum over the rows, each row measured
        by KLayout (:func:`_klgeom.rows_area`).
    """
    import _klgeom

    return _klgeom.rows_area(layer)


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
