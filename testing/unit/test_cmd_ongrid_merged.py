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
"""``ongrid`` reads the MERGED shapes' vertices, against KLayout 0.30.9.

THE DEFECT THIS PINS. Two boxes that abut at an off-grid x merge into
one on-grid box; KLayout 0.30.9 reports nothing, and davinci reported
the two seam vertices -- the engine's union keeps the joint where two
rings met along a line, and ``ongrid`` read it as a vertex (48 false
markers on one photonics design). The same holds for a collinear vertex
drawn into a single polygon, and for a corner another shape swallows.

THE CASES, one per region of 1/0 (and the spike on 1/1, kept apart):
a seam, a collinear vertex, a swallowed corner, a real off-grid corner,
a crossing that MAKES off-grid vertices, a frame of four boxes whose
merge has an off-grid hole, two boxes kissing at an off-grid corner;
on 1/1 a zero-width spike off the grid. ``flat`` holds them in one cell;
``hier`` puts the seam's two boxes in two cells and places the whole set
as a 2x2 lattice, so the DEEP route answers it.

THE ORACLE (``data/ongrid_merged/klayout_0_30_9.json``) is KLayout
0.30.9's marker points, flat mode, merged and raw, as a sorted multiset.
The spike under ``raw`` is stored there and NOT compared: davinci's
reader drops a drawn spike's tip and doubled base as it reads, before
any command runs, so ``raw`` sees one vertex of it where KLayout keeps
three. That is the reader's normalisation, not ``ongrid``'s.
"""

import hashlib
import json
import os

import davinci
import pytest

import _gdsgen as g
import _layoutgen

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "ongrid_merged", "klayout_0_30_9.json")
GRID_UM = 0.005


def _box(x0, y0, x1, y1):
    """A four-vertex ring."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _shapes():
    """Every case but the seam, in one cell body."""
    body = g.boundary(1, 0, [(0, 1000), (1003, 1000), (2000, 1000),
                             (2000, 1500), (0, 1500)])
    body += g.boundary(1, 0, _box(0, 2000, 1003, 2500))
    body += g.boundary(1, 0, _box(0, 2000, 2000, 2600))
    body += g.boundary(1, 0, _box(3000, 0, 4003, 500))
    body += g.boundary(1, 0, _box(5000, 0, 6000, 1000))
    body += g.boundary(1, 0, _box(5500, 503, 6500, 1500))
    for spec in ((7000, 0, 9000, 501), (7000, 1499, 9000, 2000),
                 (7000, 501, 7501, 1499), (8499, 501, 9000, 1499)):
        body += g.boundary(1, 0, _box(*spec))          # loop-ok: args
    body += g.boundary(1, 0, _box(12000, 0, 12503, 500))
    body += g.boundary(1, 0, _box(12503, 500, 13000, 1000))
    body += g.boundary(1, 1, [(10000, 0), (11000, 0), (11000, 500),
                              (10503, 500), (10503, 800), (10503, 500),
                              (10000, 500)])
    return body


def layouts():
    """Every layout of the oracle, by name.

    Returns
    -------
    dict
        ``name -> GDS bytes``.
    """
    seam = (g.boundary(1, 0, _box(0, 0, 1003, 500))
            + g.boundary(1, 0, _box(1003, 0, 2000, 500)))
    flat = g.library(g.structure("TOP", seam + _shapes()))
    hier = g.library(
        g.structure("L", g.boundary(1, 0, _box(0, 0, 1003, 500)))
        + g.structure("R", g.boundary(1, 0, _box(1003, 0, 2000, 500)))
        + g.structure("CASES", g.sref("L", 0, 0) + g.sref("R", 0, 0)
                      + _shapes())
        + g.structure("TOP", g.aref("CASES", 0, 0, 2, 2, 100000, 100000)))
    return {"flat": flat, "hier": hier}


#: name -> (layout, datatype, raw?) -- every stored answer but the raw
#: spike (see the module docstring).
CALLS = {f"{lay}_{dt}_{mode}": (lay, dt, mode == "raw")
         for lay in ("flat", "hier") for dt in (0, 1)
         for mode in ("merged", "raw") if (dt, mode) != (1, "raw")}


def points_of(pairs):
    """An ongrid answer as the sorted multiset of its marker points."""
    a = pairs.edge_pair_array
    return sorted([int(x), int(y)] for x, y in zip(a.a_x1.tolist(),
                                                   a.a_y1.tolist()))


def _load():
    """The committed oracle."""
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load()


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """Each layout written and opened once, and each layer read once."""
    root = tmp_path_factory.mktemp("ongrid_merged")
    out = {}
    for name, blob in layouts().items():                 # loop-ok: args
        path = _layoutgen.write(os.path.join(str(root), name + ".gds"), blob)
        lay = davinci.Layout(path)
        out[name] = {dt: lay.read_layer(1, dt) for dt in (0, 1)}
    return out


def test_the_layouts_are_the_ones_the_oracle_was_made_from():
    for name, blob in layouts().items():                 # loop-ok: args
        assert hashlib.sha256(blob).hexdigest() == ORACLE["digest"][name]
    assert ORACLE["klayout"] == "0.30.9"


@pytest.mark.parametrize("name", sorted(CALLS))
def test_matches_klayout(opened, name):
    lay, dt, raw = CALLS[name]
    layer = opened[lay][dt]
    got = points_of((layer.raw() if raw else layer).ongrid(GRID_UM))
    assert got == ORACLE["answers"][name]


def test_the_seam_is_not_a_vertex():
    """The two seam points (1003, 0) and (1003, 500) are on no marker of
    the merged answer -- the defect's own repro."""
    got = ORACLE["answers"]["flat_0_merged"]
    assert [1003, 0] not in got and [1003, 500] not in got


def test_the_hierarchical_case_takes_the_deep_route(opened):
    from davinci import flatness

    assert flatness.prefers_deep(opened["hier"][0])
