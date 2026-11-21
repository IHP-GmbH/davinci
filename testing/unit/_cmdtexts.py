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
"""The replay machinery of the `texts` label selector's committed oracle.

ONE CORPUS, THIRTEEN SPELLINGS. Ten labels and three polygons, and every
spelling answers over the same case, so ``data/texts/klayout_0_30_9.json``
is one projection of one manifest. The fixture records its digest.

THE ANSWER IS A POLYGON MULTISET, each ring rotated to start at its own
lexicographically smallest vertex. The WINDING is kept -- the store has
a convention about it and a generated layer that disagreed with a read
one would be a real defect -- while which vertex a writer emitted first
is not an answer.

THE LABELS ARE WRITTEN, NOT COMMITTED. The case is rebuilt in the run's
temporary directory from the manifest through the suite's own encoders,
and both containers are replayed, which is what proves the two label
decoders agree rather than assuming it.
"""

import json
import os

import _gdsgen
import _layoutgen
import _oasisgen

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CONTAINERS = ("gds", "oas")
FILENAME = "klayout_0_30_9.json"


def load():
    """The committed `texts` fixture.

    Returns
    -------
    dict
        The projection of the manifest, with its 13 answers.
    """
    with open(os.path.join(DATA, "texts", FILENAME), encoding="utf-8") as fh:
        return json.load(fh)


def _box(spec):
    """A four-vertex ring from ``(x0, y0, x1, y1)``."""
    x0, y0, x1, y1 = spec
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _blob(fixture, container):
    """The case's bytes in one container."""
    dbu = fixture["dbu_per_um"]
    a_layer, t_layer = fixture["a_layer"], fixture["text_layer"]
    if container == "gds":
        body = b"".join(_gdsgen.boundary(a_layer[0], a_layer[1], _box(s))
                        for s in fixture["shapes"])       # loop-ok: args
        body += b"".join(_gdsgen.text(t_layer[0], t_layer[1], x, y, s)
                         for x, y, s in fixture["labels"])  # loop-ok: args
        return _gdsgen.library(_gdsgen.structure(fixture["top"], body),
                               user_per_db=1.0 / dbu,
                               metres_per_db=1e-6 / dbu)
    body = b"".join(_oasisgen.polygon(a_layer[0], a_layer[1], _box(s), kind=4)
                    for s in fixture["shapes"])           # loop-ok: args
    body += b"".join(_oasisgen.text_record(t_layer[0], t_layer[1], x, y,
                                           string=s)
                     for x, y, s in fixture["labels"])    # loop-ok: args
    head = (_oasisgen.cellname(fixture["top"]) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    return _oasisgen.assemble(head + body, unit=dbu)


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
    import davinci

    path = _layoutgen.write(os.path.join(root, f"texts.{container}"),
                            _blob(fixture, container))
    return davinci.Layout(path)


def receivers(fixture, layout):
    """The fixture's two layers, by their deck names.

    Returns
    -------
    dict
        ``{"t": the labels, "a": the merged polygons}``.
    """
    return {"t": layout.read_labels(*fixture["text_layer"]),
            "a": layout.read_layer(*fixture["a_layer"]).merged()}


def answers(fixture):
    """Every stored answer, in variant order.

    Returns
    -------
    list of dict
        One record per spelling.
    """
    return list(fixture["answers"])


def call(record, layers):
    """Run one stored spelling.

    Parameters
    ----------
    record : dict
        One answer record.
    layers : dict
        From :func:`receivers`.

    Returns
    -------
    Layer
        The polygon layer the spelling answers.

    Notes
    -----
    THE STORED CALL IS THE DAVINCI EXPRESSION ITSELF, evaluated against
    the reference's own names, so the two engines' calls sit side by
    side in the fixture and read the same.
    """
    import davinci

    names = {"t": layers["t"], "a": layers["a"],
             "as_boxes": davinci.as_boxes, "as_dots": davinci.as_dots,
             "text": davinci.text, "pattern": davinci.pattern}
    return eval(record["davinci"], {"__builtins__": {}}, names)


def rings_of(layer):
    """One answer as the sorted, rotation-normalised ring list.

    Parameters
    ----------
    layer : Layer
        A polygon layer.

    Returns
    -------
    list
        Sorted rings, each a list of ``[x, y]`` in dbu starting at its
        own smallest vertex.
    """
    out = []
    for i in range(layer.size):                          # loop-ok: args
        pts = [[int(p[0]), int(p[1])] for p in layer.vertices_of(i)]
        k = min(range(len(pts)), key=lambda j: pts[j])
        out.append(pts[k:] + pts[:k])
    return sorted(out, key=json.dumps)
