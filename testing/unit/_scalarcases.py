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
"""The replay machinery the three whole-layer reduction suites share.

ONE CORPUS, THREE COMMANDS. ``area``, ``bbox`` and ``is_empty`` reduce
the SAME five layouts and the SAME four receiver shapes to different
answers, so ``data/<command>/klayout_0_30_9.json`` is one projection of
one manifest and the geometry in all three is identical by
construction. Each fixture records the manifest's digest, so a
projection that drifted from its source is visible rather than quietly
disagreeing with its siblings.

NO LAYOUT IS COMMITTED AND NO DATASET LAYOUT IS READ. A layout is
rebuilt in the run's temporary directory from its ring lists, a few
hundred bytes at a time, through the suite's own encoders at OASIS
point-list kind 4 -- the same writers the reference corpus was
generated with.

THE CONTAINER IS PART OF THE CASE. ``case.oas`` and ``case.gds`` hold
the same eight rings, and every one of these answers is invariant under
the container, so replaying both is what proves the two decoders agree
rather than assuming it.

THE IN-MEMORY ROWS ARE NOT HERE. A zero-vertex row, a point row and a
coordinate at the signed limit cannot survive a layout encoder, so each
suite builds those itself through :func:`registered` and states its own
expectation -- the fixture answers for what a file can carry.
"""

import json
import os

import numpy as np

from davinci.arrays import EdgeArray
from davinci.layer import Layer
from davinci.store import LayerStore

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load(command):
    """One command's committed fixture.

    Parameters
    ----------
    command : str
        ``area``, ``bbox`` or ``is_empty``.

    Returns
    -------
    dict
        The projection of the shared manifest for that command.
    """
    path = os.path.join(DATA, command, "klayout_0_30_9.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _rings(record):
    """One layout's rings, source first then guard.

    Parameters
    ----------
    record : dict
        A fixture layout record.

    Returns
    -------
    list
        Ring dicts in written order.
    """
    return record["source_rings"] + record["guard_rings"]


def _oasis(record, dbu):
    """One layout as an OASIS blob.

    Parameters
    ----------
    record : dict
        A fixture layout record.
    dbu : int
        Database units per micron.

    Returns
    -------
    bytes
        The file, point lists at kind 4.
    """
    import _oasisgen

    body = b"".join(_oasisgen.polygon(ring["layer"], ring["datatype"],
                                      [tuple(p) for p in ring["points"]],
                                      kind=4)
                    for ring in _rings(record))
    head = (_oasisgen.cellname(record["top"]) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    return _oasisgen.assemble(head + body, unit=dbu)


def _gds(record, dbu):
    """One layout as a GDSII library.

    Parameters
    ----------
    record : dict
        A fixture layout record.
    dbu : int
        Database units per micron.

    Returns
    -------
    bytes
        The file, at the fixture's database unit.
    """
    import _gdsgen

    body = b"".join(_gdsgen.boundary(ring["layer"], ring["datatype"],
                                     [tuple(p) for p in ring["points"]])
                    for ring in _rings(record))
    return _gdsgen.library(_gdsgen.structure(record["top"], body),
                           user_per_db=1.0 / dbu,
                           metres_per_db=1e-6 / dbu)


def written(record, dbu, root):
    """One layout, written into the run's directory.

    Parameters
    ----------
    record : dict
        A fixture layout record.
    dbu : int
        Database units per micron.
    root : str
        The run's temporary directory.

    Returns
    -------
    str
        The path written.
    """
    import _layoutgen

    gds = record["format"] == "gds"
    blob = _gds(record, dbu) if gds else _oasis(record, dbu)
    return _layoutgen.write(os.path.join(root, record["file"]), blob)


def source(oracle, record, root):
    """One layout's SOURCE layer, opened and read.

    Parameters
    ----------
    oracle : dict
        From :func:`load`.
    record : dict
        One of its layout records.
    root : str
        The run's temporary directory.

    Returns
    -------
    davinci.layer.Layer
        The owning polygon layer, empty when the layout has no source
        rings -- which is a state the reductions have answers for, not
        a reason to skip.
    """
    import davinci

    layer, datatype = oracle["source_layer"]
    layout = davinci.Layout(written(record, oracle["dbu_per_um"], root))
    return layout.read_layer(layer, datatype)


class _Registry:
    """The registry surface a generated flat layer needs."""

    def __init__(self, dbu):
        """Start one empty per-layout store at a database unit.

        Parameters
        ----------
        dbu : int
            Database units per micron.
        """
        self.store = LayerStore()
        self.dbu = dbu

    # THE FLATNESS SURFACE TOO, since 2026-09-02. Every command routes
    # through `Layer.as_flat`, which asks `design_is_flat` -- and that
    # reads `cell_count` and `variant_edges` off whatever object the
    # layer holds as its layout. A stand-in that answered neither made
    # every routed command raise AttributeError. One cell and no
    # instance reference IS what a generated layer's registry is.
    cell_count = 1

    @staticmethod
    def variant_edges():
        """No instance reference, which is what makes this flat.

        Returns
        -------
        dict
            The two edge columns, empty.
        """
        empty = np.empty(0, dtype=np.uint32)
        return {"ref_cell_trans_id": empty,
                "parent_cell_trans_id": empty}


def registered(rings, dtype=np.int32, dbu=1000):
    """An in-memory owning polygon layer over literal rings.

    Parameters
    ----------
    rings : sequence of sequence
        Vertex lists, first point NOT repeated. An EMPTY list is a
        present row with no vertices, which no encoder can write.
    dtype : numpy dtype, optional
        The run's coordinate width.
    dbu : int, optional
        Database units per micron.

    Returns
    -------
    davinci.layer.Layer
        A registered owning polygon layer, so it can be referenced.
    """
    points = [point for ring in rings for point in ring]
    x = np.asarray([p[0] for p in points], dtype=dtype)
    y = np.asarray([p[1] for p in points], dtype=dtype)
    sizes = np.asarray([len(ring) for ring in rings], dtype=np.int64)
    layout = _Registry(dbu)
    layer = Layer.from_vertices(55, 0, x, y, sizes, layout=layout)
    layer._register(layout.store, is_original=True)
    return layer


def edge_owner(rows, dtype=np.int64, dbu=1000):
    """An in-memory owning EDGE layer over literal directed edges.

    Parameters
    ----------
    rows : sequence of tuple
        ``(x1, y1, x2, y2)`` per edge.
    dtype : numpy dtype, optional
        The run's coordinate width.
    dbu : int, optional
        Database units per micron.

    Returns
    -------
    davinci.layer.Layer
        A registered owning edge layer.
    """
    columns = [np.asarray([row[i] for row in rows], dtype=dtype)
               for i in range(4)]
    array = EdgeArray(np.arange(len(rows), dtype=np.int64), *columns)
    layout = _Registry(dbu)
    layer = Layer("edge", 55, 0, edge_array=array, layout=layout)
    layer._register(layout.store, is_original=True)
    return layer


def receivers(owner, oracle):
    """Every polygon receiver shape the fixture names, built in order.

    Parameters
    ----------
    owner : davinci.layer.Layer
        The owning polygon layer of ``case.oas``.
    oracle : dict
        From :func:`load`.

    Returns
    -------
    list of tuple
        ``(fact, layer)`` pairs. ``select_of_select`` is built from the
        PREVIOUS entry, which is what makes it a select of a select
        rather than another select of the owner.
    """
    out = []
    for fact in oracle["polygon_receivers"]:             # loop-ok: fixed
        if fact["name"] == "owner_or_full_select":
            layer = owner
        elif fact["name"] == "select_of_select":
            layer = out[-1][1].select(fact["select_positions"])
        else:
            layer = owner.select(fact["ultimate_rows"])
        out.append((fact, layer))
    return out


def case_record(oracle, name="case.oas"):
    """One named layout record from a fixture.

    Parameters
    ----------
    oracle : dict
        From :func:`load`.
    name : str, optional
        The layout's file name.

    Returns
    -------
    dict
        The matching layout record.
    """
    return next(record for record in oracle["layouts"]
                if record["file"] == name)
