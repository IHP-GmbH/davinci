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
"""A deep merged view's rows under a bending placement, compiled.

The rows of ``merged()`` for a receiver placed off the quarter turn or
magnified are merged cluster by cluster, level by level (the answer KLayout
deep gives): each cell's rows merged in its own frame, and placed images
that touch or overlap merged in the frame of the cell that holds them.
"""

import pytest

from davinci.settings import settings
from hiercorpus.compare import snapshot
from test_wave_c_cell_frames import _assert_same_geometry, _deep_merged, _nested_layout, _region, _write


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """One thread; the settings restored afterwards."""
    monkeypatch.setattr(settings, "threads", 1)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("label", ["turned_ring", "three_levels", "turned_lattice", "lattice_in_turned_cell"])
def test_bending_merged_rows_do_not_reach_the_preserved_body(tmp_path, wide, label):
    """Reading the merged rows of a turned or mirrored-turned receiver.

    The rows equal KLayout's deep ``merged()``, flattened.
    """
    path, layer = _nested_layout(tmp_path, label, wide)
    got = _region(snapshot(layer.merged(), properties=False))
    _assert_same_geometry(got, _deep_merged(path))


@pytest.mark.parametrize("kind", ["oblique", "magnified"])
def test_bending_merged_rows_of_mixed_plans(tmp_path, kind):
    """Turned, mirrored and magnified images of one cell, nested: compiled, and KLayout's deep answer."""
    path, layer = _write(tmp_path, kind)
    got = _region(snapshot(layer.merged(), properties=False))
    _assert_same_geometry(got, _deep_merged(path))


def test_touching_bent_images_are_the_references_merge(tmp_path):
    """Two turned images of one cell overlapping: KLayout's deep merge, flattened."""
    path, layer = _write(tmp_path, "touching")
    got = _region(snapshot(layer.merged(), properties=False))
    _assert_same_geometry(got, _deep_merged(path))
