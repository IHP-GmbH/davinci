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
"""Edge parts of a merged outline: its endpoints need no keying, and the pieces are the full path's.

``to_edges`` of a polygon layer makes the edges of its MERGED region, and
marks the answer so (its provenance). The parts clip then does not key the
subject's endpoints as cuts -- when every subject edge is axis-parallel too,
checked as the clip runs: a merge on the integer grid without a sloped edge
leaves no vertex strictly inside another edge. Any other subject takes the
full path. The pieces must be identical either way, touching corners,
T-touches and holes on the outline included; the 13th clip count says which
path ran.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.settings import settings

KEY = 1 << 16


def _stream(rings):
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int32)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int32)
    return x, y, np.array([len(ring) for ring in rings], dtype=np.int64)


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _both_paths(subject_rings, cutting_rings, operation):
    """The prepared clip's pieces with and without the outline path, and whether the outline path ran."""
    subject = _kernel.Region.from_rings(KEY, *_stream(subject_rings), merge=True).to_edges()
    stream = _stream(cutting_rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    got = {}
    ran = None
    for outline in (False, True):
        _kernel.port_p2_clip_stats(reset=True)
        prepared = _kernel.port_p2_clip_prepare(subject, stream, operation, material, outline)
        got[outline] = sorted(map(tuple, np.asarray(prepared.run(material).rows()).tolist()))
        if outline:
            ran = _kernel.port_p2_clip_stats()[12]
    return got[False], got[True], ran


#: Touching configurations of the subject's polygons.
TOUCHING = {
    "kissing corners": [_box(0, 0, 50, 50), _box(50, 50, 100, 100)],
    "corner on a side": [_box(0, 0, 50, 50), _box(50, 20, 100, 70)],
    "T from above": [_box(0, 0, 150, 50), _box(50, 50, 100, 100), _box(100, 50, 120, 150)],
    "hole touching the outline": [[(0, 0), (0, 150), (150, 150), (150, 0)], _box(50, 0, 100, 50)],
    "corner into a notch": [[(0, 0), (0, 100), (50, 100), (50, 50), (100, 50), (100, 0)], _box(50, 50, 100, 100)],
}
CUTTERS = [_box(20, -10, 80, 60), _box(40, 30, 130, 90), _box(60, 60, 70, 160)]


@pytest.mark.parametrize("operation", ["inside_part", "outside_part"])
@pytest.mark.parametrize("scene", sorted(TOUCHING))
def test_touching_outlines_cut_as_the_full_path(scene, operation):
    full, fast, ran = _both_paths(TOUCHING[scene], CUTTERS, operation)
    assert fast == full
    assert ran == 1


@pytest.mark.parametrize("seed", range(60))
def test_random_merged_outlines_cut_as_the_full_path(seed):
    """Random boxes on a coarse grid -- many touch at corners and along sides -- merged; cutting boxes likewise."""
    rng = np.random.RandomState(seed)

    def boxes(count):
        out = []
        for _ in range(count):
            x0, y0 = (int(v) * 10 for v in rng.randint(0, 10, 2))
            w, h = (int(v) * 10 for v in rng.randint(1, 5, 2))
            out.append(_box(x0, y0, x0 + w, y0 + h))
        return out

    subject, cutting = boxes(int(rng.randint(2, 14))), boxes(int(rng.randint(2, 8)))
    for operation in ("inside_part", "outside_part"):
        full, fast, ran = _both_paths(subject, cutting, operation)
        assert fast == full, operation
        assert ran == 1


def test_a_sloped_subject_takes_the_full_path():
    """A merged outline with a sloped edge: its endpoints are keyed after all (no outline path), same pieces."""
    subject = [_box(0, 0, 50, 50), [(50, 25), (100, 0), (100, 50)]]
    full, fast, ran = _both_paths(subject, CUTTERS, "inside_part")
    assert fast == full
    assert ran == 0


@pytest.fixture
def _deep_cpp(monkeypatch):
    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(settings, "device", "cpu")


def test_to_edges_marks_its_answer_and_the_parts_clip_reads_the_mark(tmp_path, _deep_cpp):
    """Through the commands: ``to_edges`` of a polygon layer is marked, and its parts take the outline path."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    subject, cutting = layout.layer(2, 0), layout.layer(1, 0)
    for box in ((0, 0, 500, 500), (500, 200, 1000, 700), (200, 500, 400, 900)):
        top.shapes(subject).insert(kdb.Box(*box))
    for box in ((100, -100, 700, 600), (300, 300, 1200, 800)):
        top.shapes(cutting).insert(kdb.Box(*box))
    path = str(tmp_path / "outline.gds")
    layout.write(path)
    ours = davinci.Layout(path)
    edges = ours.read_layer(2, 0).to_edges()
    assert object.__getattribute__(edges, "_outline") is True
    _kernel.port_p2_clip_stats(reset=True)
    out = edges.inside_part(ours.read_layer(1, 0))
    assert out.size > 0
    assert _kernel.port_p2_clip_stats()[12] == 1
