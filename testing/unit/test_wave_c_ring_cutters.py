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
"""Edge parts with the argument's rows as a ring stream: the same pieces, only the inner segments indexed.

``inside_part`` / ``outside_part`` keep the argument's raw boundaries as
cuts. Given the rows as a ring stream (``port_p2_clip_rows``) no ring set is
built over them: their vertices become cut points with the subject's
endpoints, and only their segments off the merged outline -- the only
crossings the merge does not already make -- are indexed. The pieces must
be exactly those of the ring-set clip (``port_p2_clip`` with the rows as a
region), whose answers the klayout.db cases hold; the counters show what was
indexed, against the raw edges.
"""

import numpy as np
import pytest

from davinci import _kernel

KEY = 1 << 16


def _stream(rings):
    x = np.array([p[0] for ring in rings for p in ring], dtype=np.int32)
    y = np.array([p[1] for ring in rings for p in ring], dtype=np.int32)
    return x, y, np.array([len(ring) for ring in rings], dtype=np.int64)


def _both(rings, rows, operation):
    """The pieces of the ring-stream clip and of the ring-set clip, as sorted rows."""
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    raw = _kernel.Region.from_rings(KEY, *stream, merge=False)
    edges = _kernel.Edges.from_rows(KEY, np.asarray(rows, dtype=np.int64).reshape(-1, 4))
    got = _kernel.port_p2_clip_rows(edges, stream, operation, material)
    want = _kernel.port_p2_clip(edges, raw, operation, material)
    return sorted(map(tuple, np.asarray(got.rows()).tolist())), sorted(map(tuple, np.asarray(want.rows()).tolist()))


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _outline_rows(rings):
    """Each ring's edges as subject rows."""
    return [(*ring[i], *ring[(i + 1) % len(ring)]) for ring in rings for i in range(len(ring))]


#: Hand-made scenes: overlapping boxes (seams inside), abutting boxes (a shared inner edge),
#: raw vertices along the outline (three boxes stacked on a fourth), and overlapping triangles.
SCENES = {
    "overlap": [_box(0, 0, 100, 100), _box(50, 50, 150, 150)],
    "abut": [_box(0, 0, 100, 100), _box(100, 0, 200, 100), _box(40, 100, 160, 200)],
    "stack": [_box(0, 0, 300, 100), _box(0, 100, 100, 200), _box(100, 100, 200, 200), _box(200, 100, 300, 200)],
    "sloped": [[(0, 0), (200, 0), (100, 170)], [(50, 30), (250, 30), (150, 200)], _box(80, 60, 120, 260)],
}

#: Subject rows crossing and running along every kind of line in those scenes.
PROBES = [
    (-10, 50, 300, 50), (-10, 100, 300, 100), (50, -10, 50, 300), (100, -10, 100, 300),
    (-20, -20, 280, 280), (-20, 240, 260, 0), (0, 100, 300, 100), (0, 0, 300, 150), (10, 0, 30, 270),
    (100, 0, 100, 200), (0, 200, 300, 200), (75, 25, 175, 125),
]


@pytest.mark.parametrize("own_outlines", [False, True])
@pytest.mark.parametrize("operation", ["inside_part", "outside_part"])
@pytest.mark.parametrize("scene", sorted(SCENES))
def test_the_stream_clip_cuts_as_the_ring_set_clip(scene, operation, own_outlines):
    """Probes alone, and probes with the scene's own outlines: identical pieces either way.

    Probes alone matter: the outlines' endpoints are the raw vertices, which
    would cut as subject endpoints and hide a raw vertex the stream clip lost
    (the overlap scene's inner corner (100, 100) ends both its segments).
    """
    rings = SCENES[scene]
    got, want = _both(rings, PROBES + (_outline_rows(rings) if own_outlines else []), operation)
    assert got == want


def _random_rings(rng, count):
    """Boxes, diagonal strips and triangles on a small grid."""
    rings = []
    for _ in range(count):
        x0, y0 = (int(v) for v in rng.randint(0, 40, 2) * 5)
        w, h = (int(v) for v in rng.randint(1, 12, 2) * 5)
        shape = rng.randint(3)
        if shape == 0:
            rings.append(_box(x0, y0, x0 + w, y0 + h))
        elif shape == 1:
            rings.append([(x0, y0), (x0 + w, y0 + w), (x0 + w, y0 + w + h), (x0, y0 + h)])
        else:
            rings.append([(x0, y0), (x0 + w, y0), (x0 + int(rng.randint(0, w + 1)), y0 + h)])
    return rings


@pytest.mark.parametrize("seed", range(40))
def test_random_scenes_cut_alike(seed):
    """Random cutting rings; subject rows at random and the outlines of ANOTHER random set of rings."""
    rng = np.random.RandomState(seed)
    rings = _random_rings(rng, int(rng.randint(2, 9)))
    rows = [tuple(int(v) for v in rng.randint(-5, 260, 4)) for _ in range(30)]
    rows += [(a, b, c, b) for a, b, c in (tuple(int(v) for v in rng.randint(0, 250, 3)) for _ in range(10))]
    rows += [(a, b, a, c) for a, b, c in (tuple(int(v) for v in rng.randint(0, 250, 3)) for _ in range(10))]
    rows += _outline_rows(_random_rings(rng, 6))
    for operation in ("inside_part", "outside_part"):
        got, want = _both(rings, rows, operation)
        assert got == want, operation


def _box_with_side_points(rng, x0, y0, x1, y1):
    """A box whose sides carry extra vertices along them (180-degree corners), on the 5-grid."""
    ring = []
    for (ax, ay), (bx, by) in (((x0, y0), (x0, y1)), ((x0, y1), (x1, y1)), ((x1, y1), (x1, y0)), ((x1, y0), (x0, y0))):
        ring.append((ax, ay))
        steps = max(abs(bx - ax), abs(by - ay)) // 5
        for k in sorted(set(int(v) for v in rng.randint(1, steps, int(rng.randint(0, 3))))) if steps > 1 else ():
            ring.append((ax + (bx - ax) * k // steps, ay + (by - ay) * k // steps))
    return ring


@pytest.mark.parametrize("seed", range(40))
def test_raw_vertices_along_lines_cut_alike(seed):
    """Boxes with extra vertices on their sides, overlapping, abutting and stacked on the 5-grid, cut by subject
    rows along the same grid lines: the raw vertices the merge drops -- junctions along the outline, extra
    vertices inside the material -- must cut a subject edge they lie strictly inside, as the ring-set clip cuts
    at every vertex of every ring."""
    rng = np.random.RandomState(1000 + seed)
    rings = []
    for _ in range(int(rng.randint(2, 7))):
        x0, y0 = (int(v) * 5 for v in rng.randint(0, 20, 2))
        w, h = (int(v) * 5 for v in rng.randint(2, 12, 2))
        rings.append(_box_with_side_points(rng, x0, y0, x0 + w, y0 + h))
    lines = [int(v) * 5 for v in rng.randint(0, 30, 12)]
    rows = [(-5, c, 160, c) for c in lines[:6]] + [(c, -5, c, 160) for c in lines[6:]]
    rows += [(a, b, c, b) for a, b, c in (tuple(int(v) * 5 for v in rng.randint(0, 32, 3)) for _ in range(10))]
    rows += [(a, b, a, c) for a, b, c in (tuple(int(v) * 5 for v in rng.randint(0, 32, 3)) for _ in range(10))]
    for operation in ("inside_part", "outside_part"):
        got, want = _both(rings, rows, operation)
        assert got == want, operation


def test_a_dropped_raw_vertex_is_kept_as_a_point():
    """A box with an extra vertex (50, 100) on its top side: the merge drops it, no segment ends there, so it is
    the one kept point (the 10th count); a subject along y = 100 is cut there, as the ring-set clip cuts it."""
    rings = [[(0, 0), (0, 100), (50, 100), (100, 100), (100, 0)]]
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    edges = _kernel.Edges.from_rows(KEY, np.asarray([(-10, 100, 250, 100)], dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    pieces = _kernel.port_p2_clip_rows(edges, stream, "outside_part", material)
    assert _kernel.port_p2_clip_stats()[9] == 1
    ends = {p for row in np.asarray(pieces.rows()).tolist() for p in ((row[0], row[1]), (row[2], row[3]))}
    assert (50, 100) in ends
    got, want = _both(rings, [(-10, 100, 250, 100)], "outside_part")
    assert got == want


@pytest.mark.parametrize("seed", range(20))
def test_a_whole_stream_reads_the_outline_untested_and_cuts_alike(seed):
    """A stream that is all of the material's rows (``whole``): its box covers the merge, so the outline is read
    without the stream-box tests; the pieces are those of the same clip with the tests, and the ring-set clip's."""
    rng = np.random.RandomState(500 + seed)
    rings = _random_rings(rng, int(rng.randint(2, 9)))
    rows = [tuple(int(v) for v in rng.randint(-5, 260, 4)) for _ in range(30)] + _outline_rows(_random_rings(rng, 4))
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    edges = _kernel.Edges.from_rows(KEY, np.asarray(rows, dtype=np.int64))
    for operation in ("inside_part", "outside_part"):
        got = {}
        for whole in (False, True):
            prepared = _kernel.port_p2_clip_prepare(edges, stream, operation, material, False, whole)
            got[whole] = sorted(map(tuple, np.asarray(prepared.run(material).rows()).tolist()))
        assert got[True] == got[False], operation
        assert got[True] == _both(rings, rows, operation)[1], operation


@pytest.mark.parametrize("operation", ["inside_part", "outside_part"])
def test_a_prepared_clip_keeps_nothing_of_the_stream(operation):
    """Prepared, the stream dropped, then run: the one-call clip's pieces; the preparation holds no stream array."""
    import sys

    rings = SCENES["stack"]
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    edges = _kernel.Edges.from_rows(KEY, np.asarray(PROBES, dtype=np.int64))
    want = sorted(map(tuple, np.asarray(_kernel.port_p2_clip_rows(edges, stream, operation, material).rows()).tolist()))
    before = [sys.getrefcount(column) for column in stream]
    prepared = _kernel.port_p2_clip_prepare(edges, stream, operation, material)
    assert [sys.getrefcount(column) for column in stream] == before
    del stream
    got = sorted(map(tuple, np.asarray(prepared.run(material).rows()).tolist()))
    assert got == want
    with pytest.raises(RuntimeError):
        prepared.run(material)


def test_the_stream_clip_copies_no_subject_row():
    """The subject edges copied whole into memory (the 8th count): none while the clip is prepared -- it reads
    the edge set a block at a time, beside the stream -- and none when it runs, each thread reading its own
    blocks; the clip against a region alone copies every edge once."""
    stream = _stream(SCENES["stack"])
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    raw = _kernel.Region.from_rings(KEY, *stream, merge=False)
    edges = _kernel.Edges.from_rows(KEY, np.asarray(PROBES, dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    prepared = _kernel.port_p2_clip_prepare(edges, stream, "inside_part", material)
    assert _kernel.port_p2_clip_stats()[7] == 0
    del stream
    prepared.run(material)
    assert _kernel.port_p2_clip_stats()[7] == 0
    _kernel.port_p2_clip(edges, raw, "inside_part", material)
    assert _kernel.port_p2_clip_stats()[7] == len(PROBES)


def test_the_subject_read_in_blocks_cuts_as_the_rows_held():
    """More subject edges than one block of the preparation's reading (2^20): the probes come last, in the
    second block, and are cut exactly as the ring-set clip cuts them with every row held in memory."""
    rings = SCENES["overlap"]
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    raw = _kernel.Region.from_rings(KEY, *stream, merge=False)
    far = np.arange(1 << 20, dtype=np.int64)
    filler = np.stack((10_000 + 4 * far, np.full_like(far, -5_000), 10_000 + 4 * far + 2, np.full_like(far, -5_000)),
                      axis=1)
    rows = np.concatenate((filler, np.asarray(PROBES + _outline_rows(rings), dtype=np.int64)))
    edges = _kernel.Edges.from_rows(KEY, rows)
    for operation in ("inside_part", "outside_part"):
        got = _kernel.port_p2_clip_rows(edges, stream, operation, material)
        want = _kernel.port_p2_clip(edges, raw, operation, material)
        assert np.array_equal(np.asarray(got.rows()), np.asarray(want.rows())), operation


def test_lines_taken_in_bands_find_every_segment():
    """40 k pairs of overlapping boxes, apart: a 320 k-vertex stream, so a band holds 80 k intervals (half the
    stream's bytes); each line kind has 160 k raw and 160 k outline intervals -- 4 bands each, 8 in all (the
    9th count). Each pair has 4 portions inside the other box -- 4 n segments off the outline, whichever
    band their line fell in -- and a probe through the first pair is cut at both seams. The material is
    the pairs' merge, given as their unions (an octagon each) rather than merged here."""
    n = 40_000
    ox = (300 * np.arange(n)).astype(np.int32)
    a = np.stack((ox, ox, ox + 100, ox + 100), axis=1)
    ay = np.tile(np.array([0, 100, 100, 0], dtype=np.int32), (n, 1))
    stream = (np.concatenate((a, a + 50), axis=1).reshape(-1), np.concatenate((ay, ay + 50), axis=1).reshape(-1),
              np.full(2 * n, 4, dtype=np.int64))
    ux = (ox[:, None] + np.array([0, 0, 50, 50, 150, 150, 100, 100], dtype=np.int32)).reshape(-1)
    uy = np.tile(np.array([0, 100, 100, 150, 150, 50, 50, 0], dtype=np.int32), n)
    material = _kernel.Region.from_rings(KEY, ux, uy, np.full(n, 8, dtype=np.int64), merge=False)
    edges = _kernel.Edges.from_rows(KEY, np.asarray([(75, -10, 75, 200)], dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    pieces = _kernel.port_p2_clip_rows(edges, stream, "inside_part", material)
    stats = _kernel.port_p2_clip_stats()
    assert (stats[3], stats[5], stats[8]) == (8 * n, 4 * n, 8)
    want = [(75, 0, 75, 50), (75, 50, 75, 100), (75, 100, 75, 150)]
    assert sorted(map(tuple, np.asarray(pieces.rows()).tolist())) == want


def test_a_stream_in_two_far_corners_reads_only_its_own_lines_of_the_outline():
    """A near projection's shape: the stream is two boxes in far corners of a material of 40 k more boxes
    between them (on other lines), so the stream's box spans the material. Only the outline edges on a line
    that holds a raw interval are gathered (the 15th count: the corners' own 8), so each line kind takes one
    band (the 9th count: 2) where the whole outline would take two; the pieces are the ring-set clip's."""
    corners = [_box(0, 0, 100, 100), _box(20000, 20000, 20100, 20100)]
    grid = [_box(1003 + 30 * i, 1007 + 30 * j, 1013 + 30 * i, 1017 + 30 * j) for i in range(200) for j in range(200)]
    material_rings = corners + grid
    material = _kernel.Region.from_rings(KEY, *_stream(material_rings), merge=False)
    stream = _stream(corners)
    probes = [(-10, 50, 200, 50), (20050, 19990, 20050, 20200)]
    edges = _kernel.Edges.from_rows(KEY, np.asarray(probes, dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    got = _kernel.port_p2_clip_rows(edges, stream, "inside_part", material)
    stats = _kernel.port_p2_clip_stats()
    assert (stats[8], stats[14]) == (2, 8)
    raw = _kernel.Region.from_rings(KEY, *stream, merge=False)
    want = _kernel.port_p2_clip(edges, raw, "inside_part", material)
    assert sorted(map(tuple, np.asarray(got.rows()).tolist())) == sorted(map(tuple, np.asarray(want.rows()).tolist()))


def test_a_small_stream_takes_each_line_kind_in_one_band():
    """Two overlapping boxes: far below the band floor (2^16 intervals), one band per line kind read (2)."""
    _kernel.port_p2_clip_stats(reset=True)
    stream = _stream(SCENES["overlap"])
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    edges = _kernel.Edges.from_rows(KEY, np.asarray([(-10, 50, 300, 50)], dtype=np.int64))
    _kernel.port_p2_clip_rows(edges, stream, "inside_part", material)
    assert _kernel.port_p2_clip_stats()[8] == 2


def _indexed(rings, probe=(-10, 50, 300, 50)):
    """(raw edges, segments indexed, segments considered) of one stream clip."""
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    edges = _kernel.Edges.from_rows(KEY, np.asarray([probe], dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    _kernel.port_p2_clip_rows(edges, stream, "inside_part", material)
    return tuple(_kernel.port_p2_clip_stats()[3:6])


def test_only_the_segments_off_the_outline_and_near_the_subject_are_indexed():
    """Two overlapping boxes: 8 raw edges, 4 portions inside the other box; the probe at y = 50 can meet 3.

    The fourth, A's top inside B (y = 100), lies outside every subject box and is left out.
    """
    assert _indexed(SCENES["overlap"]) == (8, 3, 4)


@pytest.mark.parametrize("n", [10, 100])
def test_apart_rings_index_nothing(n):
    """Boxes apart from each other lie wholly on their merge's outline: nothing is indexed, at any count."""
    rings = [_box(20 * k, 0, 20 * k + 10, 10) for k in range(n)]
    assert _indexed(rings) == (4 * n, 0, 0)


def test_the_segments_cuts_are_found_before_the_clip():
    """A probe at x = 75 through the overlap crosses B's bottom seam and A's top seam: 2 cuts, found up front.

    The segments' cuts are found in the preparation and kept with the point cuts;
    the pieces split at (75, 50) and (75, 100).
    """
    stream = _stream(SCENES["overlap"])
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    edges = _kernel.Edges.from_rows(KEY, np.asarray([(75, -10, 75, 200)], dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    pieces = _kernel.port_p2_clip_rows(edges, stream, "inside_part", material)
    assert _kernel.port_p2_clip_stats()[6] == 2
    ends = sorted({p for row in np.asarray(pieces.rows()).tolist() for p in ((row[0], row[1]), (row[2], row[3]))})
    assert (75, 50) in ends and (75, 100) in ends


def test_a_raw_vertex_far_from_the_subject_is_tested_and_not_kept():
    """The box's extra vertex (50, 100) with a subject far below it: found (the 14th count), but it lies in no
    cell a subject edge's box covers, so it is not kept (the 10th count); the pieces are the ring-set clip's."""
    rings = [[(0, 0), (0, 100), (50, 100), (100, 100), (100, 0)]]
    stream = _stream(rings)
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    probe = (-10, 5000, 250, 5000)
    edges = _kernel.Edges.from_rows(KEY, np.asarray([probe], dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    _kernel.port_p2_clip_rows(edges, stream, "outside_part", material)
    stats = _kernel.port_p2_clip_stats()
    assert (stats[13], stats[9]) == (1, 0)
    got, want = _both(rings, [probe], "outside_part")
    assert got == want


def test_the_crossing_pass_queries_only_edges_near_a_segment():
    """Two overlapping boxes (segments off the outline only around the seams) and three probes: one through the
    seams, two far away. Every probe is tested (the 11th count); only the one whose box covers a cell a
    segment's box covers is looked up (the 12th), and it is still cut at both seams."""
    stream = _stream(SCENES["overlap"])
    material = _kernel.Region.from_rings(KEY, *stream, merge=True)
    probes = [(75, -10, 75, 200), (5000, 5000, 6000, 5000), (-3000, -3000, -2000, -3000)]
    edges = _kernel.Edges.from_rows(KEY, np.asarray(probes, dtype=np.int64))
    _kernel.port_p2_clip_stats(reset=True)
    pieces = _kernel.port_p2_clip_rows(edges, stream, "inside_part", material)
    stats = _kernel.port_p2_clip_stats()
    assert stats[10] == 3 and stats[11] == 1
    assert stats[6] == 2
    ends = sorted({p for row in np.asarray(pieces.rows()).tolist() for p in ((row[0], row[1]), (row[2], row[3]))})
    assert (75, 50) in ends and (75, 100) in ends


@pytest.mark.parametrize("n", [10, 100])
def test_seams_away_from_the_subject_are_not_indexed(n):
    """n pairs of overlapping boxes, each with 4 inner portions; a probe crossing only the first pair keeps 4 or fewer."""
    rings = [b for k in range(n) for b in (_box(300 * k, 0, 300 * k + 100, 100), _box(300 * k + 50, 50, 300 * k + 150, 150))]
    raw, kept, considered = _indexed(rings, probe=(75, -10, 75, 200))
    assert (raw, considered) == (8 * n, 4 * n)
    assert 1 <= kept <= 4
