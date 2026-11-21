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
"""``texts(..., as_boxes)`` over labels in PLACED cells, against KLayout 0.30.9.

THE DEFECT THIS PINS. A label row sits in its cell's own frame, and the
boxes were built straight from the rows -- so a label in a cell placed
away from the origin was never where its cell put it, and a cell placed
three times gave one box. On a client's LNA, 6 npn labels in two cells
placed three times each, ``npn_mk.interacting(npn_text)`` found 0 of
KLayout's 6, and CntB.h1 reported 102 false markers.

THE CASE. One cell ``LBL`` -- a 1 um box on 1/0 with the label
``npn13G2`` at its centre and ``other`` near a corner, on 63/0 -- placed
at the origin, translated, turned a quarter, mirrored and as a 2x3
lattice, and twice more inside a cell ``MID`` that is itself placed
turned and mirrored; one label sits in the top cell. ``MAG`` adds a
magnified placement, kept apart because a deep check refuses one.

THE ORACLE (``data/texts_placed/klayout_0_30_9.json``) is KLayout
0.30.9's FLAT answer: the boxes as polygons, each ring started at
its smallest vertex, and the polygons ``interacting`` selects. The
layouts are rebuilt here from this module's own builders and their
digests checked against the ones the oracle was made from.
"""

import hashlib
import json
import os

import davinci
import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "texts_placed", "klayout_0_30_9.json")


def _box(x0, y0, x1, y1):
    """A four-vertex ring."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _cells(mag):
    """The library's structures, children first."""
    lbl = (g.boundary(1, 0, _box(0, 0, 1000, 1000))
           + g.text(63, 0, 500, 500, "npn13G2")
           + g.text(63, 0, 200, 800, "other"))
    mid = g.sref("LBL", 1000, 1000, angle=180.0) + g.sref("LBL", 3000, 0)
    top = (g.boundary(1, 0, _box(-5500, -5500, -4500, -4500))
           + g.text(63, 0, -5000, -5000, "npn13G2")
           + g.sref("LBL", 0, 0) + g.sref("LBL", 10000, 0)
           + g.sref("LBL", 20000, 0, angle=90.0)
           + g.sref("LBL", 30000, 5000, reflect=True)
           + g.aref("LBL", 0, 20000, 2, 3, 3000, 4000)
           + g.sref("MID", 50000, 0)
           + g.sref("MID", 60000, 0, reflect=True, angle=90.0))
    if mag:
        top += g.sref("LBL", 40000, 0, mag=2.0)
    return (g.structure("LBL", lbl) + g.structure("MID", mid)
            + g.structure("TOP", top))


def layouts():
    """Every layout of the oracle, by name.

    Returns
    -------
    dict
        ``name -> GDS bytes``.
    """
    return {"quarter": g.library(_cells(False)),
            "mag": g.library(_cells(True))}


#: name -> (layout, the davinci call over ``t`` and ``a``).
CALLS = {
    "boxes": ("quarter", lambda t, a: t.texts("npn13G2", davinci.as_boxes)),
    "boxes_not": ("quarter",
                  lambda t, a: t.texts_not("npn13G2", davinci.as_boxes)),
    "interacting": ("quarter", lambda t, a: a.interacting(
        t.texts("npn13G2", davinci.as_boxes))),
    "not_interacting": ("quarter", lambda t, a: a.not_interacting(
        t.texts("npn13G2", davinci.as_boxes))),
    "mag_boxes": ("mag", lambda t, a: t.texts("npn13G2", davinci.as_boxes)),
}


def rings_of(layer):
    """One answer, FLATTENED, as the sorted ring list, each ring from its
    least vertex. ``interacting`` over the hierarchical receiver answers
    a reference to cell rows, and the oracle is the flat answer; a
    reference becomes an owner through ``merged`` first, which leaves
    these disjoint boxes as they are."""
    flat = (layer.merged() if layer.is_ref else layer).flatten()
    x = np.asarray(flat.x).tolist()
    y = np.asarray(flat.y).tolist()
    out, start = [], 0
    for n in np.asarray(flat.sizes).tolist():  # loop-ok: args
        pts = [[int(x[start + i]), int(y[start + i])] for i in range(n)]
        start += n
        k = min(range(len(pts)), key=lambda j: pts[j])
        out.append(pts[k:] + pts[:k])
    return sorted(out, key=json.dumps)


def _load():
    """The committed oracle."""
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load()


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """Each layout written and opened once."""
    root = tmp_path_factory.mktemp("texts_placed")
    out = {}
    for name, blob in layouts().items():                 # loop-ok: args
        path = _layoutgen.write(os.path.join(str(root), name + ".gds"), blob)
        lay = davinci.Layout(path)
        out[name] = {"t": lay.read_labels(63, 0),
                     "a": lay.read_layer(1, 0).merged(), "layout": lay}
    return out


def test_the_layouts_are_the_ones_the_oracle_was_made_from():
    for name, blob in layouts().items():                 # loop-ok: args
        assert hashlib.sha256(blob).hexdigest() == ORACLE["digest"][name]
    assert ORACLE["klayout"] == "0.30.9"


@pytest.mark.parametrize("name", sorted(CALLS))
def test_matches_klayout(opened, name):
    where, call = CALLS[name]
    case = opened[where]
    got = rings_of(call(case["t"], case["a"]))
    want = ORACLE["answers"][name]
    assert got == want, f"{name}: {len(got)} rings against {len(want)}"


def test_every_placement_has_its_own_box():
    """LBL is placed 14 times (four singles, a 2x3 lattice, and twice in
    MID, itself placed twice) and the top holds one more label: 15."""
    assert len(ORACLE["answers"]["boxes"]) == 15
    assert len(ORACLE["answers"]["boxes_not"]) == 14
    assert len(ORACLE["answers"]["interacting"]) == 15
    assert len(ORACLE["answers"]["mag_boxes"]) == 16


def test_the_connectivity_names_every_placed_box(opened):
    """The text registration keeps one string per BOX, so a label placed
    six times stamps its name onto six markers, not one."""
    case = opened["quarter"]
    conn = case["layout"].connectivity()
    conn.connect(case["a"], case["t"])
    k = conn._index[id(case["t"])]                      # noqa: SLF001
    strings = conn._texts[k]                            # noqa: SLF001
    assert len(strings) == conn._layers[k].size == 29   # noqa: SLF001
    assert strings.count("npn13G2") == 15
