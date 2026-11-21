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
"""The antenna coverage cases' replay: two fixtures beside the shared one.

``data/antenna_stack`` is FLAT: eleven blocks in x tiles 20 um apart,
one question each, over a three-stage stack (poly, contact and metal1
with two diode layers; via1 and metal2; via2 and metal3). Two scaled
diodes on one net, a net with the second diode only, three gates on
one net, a gate-less net and a metal-less gate, three nets judged
alone, the cumulative stack, two nets bridged by metal2 at stage two,
metal with a hole, the exact tie, a diode on a gate-less net, and a
diode reached only through the upper stack.

``data/antenna_hier`` is HIERARCHICAL: a unit cell (gate, poly,
contact, 30 um^2 of metal1) placed five times -- twice plainly, once
rotated, and as a 2x1 array -- with a top-level strap onto one
placement and a top-level diode onto another.

BOTH ANSWERS ARE THE REFERENCE'S, baked with klayout 0.30.9 and
cross-checked on 0.30.11 and on both containers. They are
compared THROUGH THE REFERENCE'S OWN GEOMETRY: every polygon of both
sides goes into a ``klayout.db`` region, merged, and the XOR must be
empty with equal counts -- which reads a keyhole ring and a hull with
a hole as the same shape, where a ring-by-ring spelling would not.
"""

import json
import os

import _cmdconn as cc
import _cmdedges as _edges

CONTAINERS = cc.CONTAINERS
TILE = cc.TILE


def load(name):
    """One coverage fixture.

    Parameters
    ----------
    name : str
        ``antenna_stack`` or ``antenna_hier``.

    Returns
    -------
    dict
        The committed fixture.
    """
    with open(os.path.join(cc.DATA, name, cc.FILENAME), encoding="utf-8") as fh:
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
    if "rings" in fixture:
        return _edges.opened(fixture, root, container)
    return _opened_hier(fixture, root, container)


def _opened_hier(fixture, root, container):
    """The hierarchical case, built with the reference's own writer.

    Parameters
    ----------
    fixture : dict
        With ``cells`` and ``instances``.
    root : str
        The run's temporary directory.
    container : str
        ``"gds"`` or ``"oas"``; the OASIS twin is the reference's
        conversion of the GDS, as the layout fixtures are.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    import _layoutgen
    import davinci
    from klayout import db

    os.makedirs(root, exist_ok=True)
    gds = os.path.join(root, "case.gds")
    lay = db.Layout()
    lay.dbu = 1.0 / fixture["dbu_per_um"]
    cells = {name: lay.create_cell(name) for name in fixture["cells"]}
    for name, rings in fixture["cells"].items():
        for ring in rings:
            index = lay.layer(ring["layer"], ring["datatype"])
            cells[name].shapes(index).insert(
                db.Polygon([db.Point(*p) for p in ring["points"]]))
    for inst in fixture["instances"]:
        trans = db.Trans(inst["rot"] // 90, inst["mirror"],
                         db.Vector(inst["x"], inst["y"]))
        child = cells[inst["cell"]].cell_index()
        if "columns" in inst:
            placed = db.CellInstArray(child, trans,
                                      db.Vector(inst["dx"], inst["dy"]),
                                      db.Vector(0, 0), inst["columns"],
                                      inst["rows"])
        else:
            placed = db.CellInstArray(child, trans)
        cells[fixture["top"]].insert(placed)
    lay.write(gds)
    if container == "gds":
        return davinci.Layout(gds)
    return davinci.Layout(_layoutgen.to_oasis(gds, os.path.join(root, "case.oas")))


def stacks(fixture, found, layout):
    """One connectivity per stage, declared to that stage.

    Parameters
    ----------
    fixture : dict
        From :func:`load`; ``stages`` holds the prefix lengths.
    found : dict
        From :func:`_cmdconn.layers`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        Stage number (from 1) to its connectivity, not yet extracted.
    """
    return {stage: cc.connected(fixture, found, layout, upto)
            for stage, upto in enumerate(fixture["stages"], 1)}


def receivers(fixture, layout):
    """The case's layers, its layout, and one connectivity per stage.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    layout : davinci.Layout
        The opened case.

    Returns
    -------
    dict
        The layers by short name, ``layout``, and ``stacks``.
    """
    found = cc.layers(fixture, layout)
    found["layout"] = layout
    return restacked(fixture, found)


def restacked(fixture, found):
    """The same layers with fresh, undeclared-then-declared stacks.

    Parameters
    ----------
    fixture : dict
        From :func:`load`.
    found : dict
        From :func:`receivers`; the layers are read once and reused,
        a second read of one layer is refused by the engine.

    Returns
    -------
    dict
        A copy of ``found`` whose ``stacks`` are new connectivities --
        each resolves its route against the settings of the moment.
    """
    out = dict(found)
    out["stacks"] = stacks(fixture, found, found["layout"])
    return out


def replay(record, found):
    """Run one stored answer's check on its stage.

    Parameters
    ----------
    record : dict
        One entry of the fixture's ``answers``.
    found : dict
        From :func:`receivers`.

    Returns
    -------
    davinci.layer.Layer
        The violating nets' merged metal.
    """
    return cc.antenna(record, found, found["stacks"][record["stage"]])


def region_of(layer):
    """A davinci polygon layer as a merged reference region.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or reference, flat or deep.

    Returns
    -------
    klayout.db.Region
        Its flat rows, merged -- a keyhole ring becomes a hole.
    """
    from klayout import db

    flat = layer.as_flat()
    region = db.Region()
    for i in range(flat.size):                              # loop-ok: rows
        pts = [db.Point(int(x), int(y)) for x, y in flat.vertices_of(i).tolist()]
        region.insert(db.Polygon(pts, True))
    return region.merged()


def stored_region(record):
    """A fixture record's polygons as a merged reference region.

    Parameters
    ----------
    record : dict
        With ``polygons`` as ring lists, hull first then holes.

    Returns
    -------
    klayout.db.Region
        Merged.
    """
    from klayout import db

    region = db.Region()
    for rings in record["polygons"]:
        polygon = db.Polygon([db.Point(*p) for p in rings[0]])
        for hole in rings[1:]:
            polygon.insert_hole([db.Point(*p) for p in hole])
        region.insert(polygon)
    return region.merged()


def agree(layer, record):
    """Whether a result is the stored answer.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The check's result.
    record : dict
        The stored answer.

    Returns
    -------
    bool
        The same row count, the same number of merged polygons, and no
        area on one side that the other lacks.
    """
    mine, theirs = region_of(layer), stored_region(record)
    return (layer.as_flat().size == record["count"]
            and mine.count() == theirs.count()
            and (mine ^ theirs).is_empty())


def blocks(layer):
    """Which x tiles a result's polygons start in.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    list of int
        Sorted, unique tile numbers.
    """
    flat = layer.as_flat()
    return sorted({int(flat.vertices_of(i)[:, 0].min()) // TILE
                   for i in range(flat.size)})               # loop-ok: rows


def spelled(values):
    """One item's values as the reference spells them, order-free.

    Parameters
    ----------
    values : dict
        Name to float or str -- a fixture record's ``values`` entry, or
        one row of a result's properties.

    Returns
    -------
    tuple
        Sorted ``(name, spelling)`` pairs: a number as ``%.12g``, the
        report's own form, a string as itself.
    """
    return tuple(sorted(
        (name, "%.12g" % value if isinstance(value, float) else value)
        for name, value in values.items()))


def values_of(layer):
    """A result's per-row properties, each row as :func:`spelled`.

    Parameters
    ----------
    layer : davinci.layer.Layer
        An ``antenna_check`` result.

    Returns
    -------
    list of tuple
        One entry per row, in row order; an absent value (NaN, None)
        is left out of its row, as the writer leaves it out.
    """
    props = layer._props                                   # noqa: SLF001
    if props is None or not props:
        return [()] * int(layer.size)
    columns = props.as_dict()
    out = []
    for row in range(int(layer.size)):                     # loop-ok: rows
        present = {}
        for name, column in columns.items():               # loop-ok: fixed
            value = column[row]
            if value is None or (isinstance(value, float) and value != value):
                continue
            present[name] = value
        out.append(spelled(present))
    return out
