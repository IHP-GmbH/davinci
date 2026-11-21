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
"""A CPU run's nets on the C++ route are numpy.

The C++ extraction (``cppnets.stack_nets``, ``flat_labels``) answers its
labels, its copies record and its name joins in numpy on a CPU run. Held
here, deep and flat: every label column is a numpy array, and a global join
makes one net of every image. (The property-constrained checks over these
answers are held to KLayout on a CPU run by ``test_cpproute_netdist.py``.)
"""

import numpy as np
import pytest

import _gdsgen as G

import davinci
from davinci.settings import settings

pytestmark = pytest.mark.host


def _write(tmp_path, name, cells):
    path = str(tmp_path / name)
    with open(path, "wb") as fh:
        fh.write(G.library(cells))
    return path


@pytest.fixture()
def deep(tmp_path):
    """Four images of a well cell, two strapped together (a torn row)."""
    well = G.boundary(5, 0, [(0, 0), (2000, 0), (2000, 2000), (0, 2000)])
    strap = G.boundary(6, 0, [(500, 500), (6500, 500), (6500, 1500), (500, 1500)])
    cells = (G.structure("W", well)
             + G.structure("TOP", G.sref("W", 0, 0) + G.sref("W", 3000, 0)
                           + G.sref("W", 0, 10000) + G.sref("W", 3000, 10000)
                           + strap))
    return _write(tmp_path, "deep.gds", cells)


@pytest.fixture()
def flat(tmp_path):
    """Wells in the top cell, two of them strapped."""
    shapes = b"".join(G.boundary(5, 0, [(x, y), (x + 2000, y), (x + 2000, y + 2000), (x, y + 2000)])
                      for x, y in ((0, 0), (3000, 0), (0, 10000), (3000, 10000)))  # loop-ok: test
    strap = G.boundary(6, 0, [(500, 500), (6500, 500), (6500, 1500), (500, 1500)])
    return _write(tmp_path, "flat.gds", G.structure("TOP", shapes + strap))


def _by_corner(nets):
    """Each flat image's lower-left corner and the net of that image, canonical."""
    # a reference answer names rows of the top cell already (flatten takes owners)
    flat = nets if nets.is_ref else nets.flatten()
    x, y, sizes, _off = flat.row_vertices()
    x, y, sizes = (np.asarray(c) for c in (x, y, sizes))  # loop-ok: three
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    corners = [(int(x[s:s + n].min()), int(y[s:s + n].min()))  # loop-ok: test
               for s, n in zip(starts, sizes)]
    ids = np.asarray(nets.net_ids).tolist()
    first, out = {}, {}
    for corner, net in sorted(zip(corners, ids)):     # loop-ok: test
        out[corner] = first.setdefault(net, corner)
    return out


def _run(path, join=False):
    before = settings.device
    try:
        settings.device = "cpu"
        layout = davinci.Layout(path)
        wells, strap = layout.read_layer(5, 0), layout.read_layer(6, 0)
        conn = layout.connectivity()
        conn.connect(wells, strap)
        if join:
            conn.connect_global(wells, "VDD")
        nw, ns = conn.nets(wells), conn.nets(strap)
        return {"wells": _by_corner(nw), "strap": _by_corner(ns), "labels": list(conn._labels)}
    finally:
        settings.device = before


@pytest.mark.parametrize("join", [False, True], ids=["plain", "global"])
@pytest.mark.parametrize("which", ["deep", "flat"])
def test_the_host_nets_are_numpy_and_a_global_join_is_one_net(request, which, join):
    path = request.getfixturevalue(which)
    cpp = _run(path, join)
    assert all(isinstance(lab, np.ndarray) for lab in cpp["labels"])  # loop-ok: layers
    if join:
        assert len(set(cpp["wells"].values())) == 1


def test_an_empty_layer_answers_numpy_on_a_cpu_run(deep):
    before = settings.device
    try:
        settings.device = "cpu"
        layout = davinci.Layout(deep)
        wells, empty = layout.read_layer(5, 0), layout.read_layer(7, 0)
        conn = layout.connectivity()
        conn.connect(wells, empty)
        out = conn.nets(empty)
    finally:
        settings.device = before
    assert int(out.size) == 0
    assert isinstance(out._net, np.ndarray)
