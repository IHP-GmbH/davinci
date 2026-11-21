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
"""General hierarchy maps compared exactly with release 1.3.0."""

import pytest
import davinci
from _interactions130 import recorded_interactions  # noqa: F401

import klayout.db as kdb

KINDS = ('rotation30', 'magnification2', 'mirror_rotation', 'two_tops',
         'three_tops', 'rotated_array', 'nested_magnification', 'empty', 'foreign_array')


def fixture(path, kind):
    db = kdb.Layout()
    db.dbu = .001
    index = db.layer(1, 0)
    leaf = db.create_cell('LEAF')
    if kind != 'empty':
        leaf.shapes(index).insert(kdb.Box(0, 0, 100, 100))
        leaf.shapes(index).insert(kdb.Box(90, 20, 150, 80))
    top = db.create_cell('TOP')
    angle = 30 if kind in ('rotation30', 'mirror_rotation', 'rotated_array', 'foreign_array') else 0
    mag = 2 if kind == 'magnification2' else 1
    transform = kdb.ICplxTrans(mag, angle, kind == 'mirror_rotation', 20, 10)
    if kind == 'foreign_array':
        foreign = db.create_cell('FOREIGN')
        foreign.shapes(db.layer(9, 0)).insert(kdb.Box(0, 0, 10, 10))
        top.insert(kdb.CellInstArray(foreign.cell_index(), kdb.ICplxTrans(2, 0, False, 0, 0),
                                     kdb.Vector(10, 0), kdb.Vector(0, 10), 2, 2))
    if kind == 'nested_magnification':
        mid = db.create_cell('MID')
        up = db.create_cell('UP')
        mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(7, -3)))
        up.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(2, 90, True, 9, 11)))
        top.insert(kdb.CellInstArray(up.cell_index(), kdb.Trans(31, 17)))
    elif kind in ('rotated_array', 'foreign_array'):
        top.insert(kdb.CellInstArray(leaf.cell_index(), transform,
                                     kdb.Vector(80, 0), kdb.Vector(0, 100), 3, 2))
    else:
        top.insert(kdb.CellInstArray(leaf.cell_index(), transform))
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(mag, angle, False, 110, 10)))
    if kind != 'empty':
        top.shapes(index).insert(kdb.Box(-10, -20, 70, 60))
    if kind in ('two_tops', 'three_tops'):
        other = db.create_cell('OTHER')
        other.shapes(index).insert(kdb.Box(0, 0, 80, 80))
        if kind == 'three_tops':
            third = db.create_cell('THIRD')
            third.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(1000, 0)))
    db.write(str(path))
    return str(path)


@pytest.mark.parametrize("kind", KINDS)
def test_general_interaction_forms(tmp_path, kind):
    """Pairs, realisation frames, groups and merged rings share one oracle."""
    layer = davinci.Layout(fixture(tmp_path / "general.gds", kind),
                           top_cell="TOP").read_layer(1)
    layer.find_polygon_interactions()
    layer.find_interaction_groups()
    result = layer.merge_interaction_groups()
    assert len(result["sizes"]) == len(result["cell_trans_id"])


def test_general_map_and_merge_need_no_tensor_import(tmp_path):
    """Run the general path in a fresh process that rejects tensor imports."""
    import os
    import subprocess
    import sys

    path = fixture(tmp_path / "native.gds", "nested_magnification")
    script = """
import builtins
import sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'scipy'):
        raise AssertionError('unexpected dependency: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import davinci
from davinci.settings import settings
settings.threads = 2
layer = davinci.Layout(sys.argv[1]).read_layer(1)
assert layer.find_polygon_interactions().size == 2
assert len(layer.find_interaction_groups()['group_ptr']) == 2
assert len(layer.merge_interaction_groups()['sizes']) > 0
"""
    subprocess.run([sys.executable, "-c", script, path], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="2", OMP_THREAD_LIMIT="2"))


@pytest.mark.parametrize("kind", ("rotation30", "mirror_rotation", "rotated_array", "foreign_array"))
@pytest.mark.parametrize("halo", (1, 17))
def test_general_unit_halo_matches_release(tmp_path, kind, halo):
    """Unit-magnification halo queries keep the old candidate and frame tables."""
    import numpy as np
    from _interactions130 import expect_value
    from test_port_p5_round4 import _map, _pairs, _lattice

    layer = davinci.Layout(fixture(tmp_path / "halo.gds", kind)).read_layer(1)
    expect_value(f"halo#{kind}#{halo}", _map(layer, halo))
    ia, lat = layer._two_layer_halo_map(halo, np.arange(layer.size) % 2)
    expect_value(f"side#{kind}#{halo}", (_pairs(ia), _lattice(lat)))
