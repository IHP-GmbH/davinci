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
"""Ring columns merged per net by ONE merge, whatever the net count.

1.2.0 merged the whole stream once, keyed by net. The compiled per-net merge
packs the nets apart along x and merges them in one engine call: N and 10 N
nets make the same call, nets lying on top of each other keep their own
boundaries, and each net is klayout.db's merge of its own rings.
"""

import klayout.db as kdb
import numpy as np

from davinci import _kernel


def _columns(rings, nets):
    """Ring columns (x, y, sizes) and labels from [(x0, y0, x1, y1)] boxes."""
    x, y, sizes = [], [], []
    for x0, y0, x1, y1 in rings:  # loop-ok: fixture
        x += [x0, x0, x1, x1]
        y += [y0, y1, y1, y0]
        sizes.append(4)
    return (np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64),
            np.asarray(sizes, dtype=np.int64), np.asarray(nets, dtype=np.int64))


def _per_net(region, labels):
    """The answer's polygons as one klayout region per net label."""
    x, y, sizes = region.rings()
    out, at = {}, 0
    for size, net in zip(sizes.tolist(), labels.tolist()):  # loop-ok: answer polygons
        ring = [kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + size)]
        out.setdefault(net, kdb.Region()).insert(kdb.Polygon(ring))
        at += size
    return out


def test_net_count_does_not_grow_the_merge_calls():
    """N and 10 N nets: one merge call each (W324, counted), each net its rings' union."""
    calls = []
    for n in (50, 500):  # loop-ok: two sizes
        boxes = [b for i in range(n) for b in ((3000 * i, 0, 3000 * i + 1500, 1000),
                                               (3000 * i + 1000, 0, 3000 * i + 2000, 1000))]
        before = _kernel.port_p4_net_merge_calls()
        region, labels = _kernel.port_p4_merge_net_rings(1, *_columns(boxes, [i // 2 for i in range(2 * n)]))
        calls.append(_kernel.port_p4_net_merge_calls() - before)
        assert sorted(labels.tolist()) == list(range(n))
        for net in _per_net(region, labels).values():  # loop-ok: answer nets
            assert net.merged().count() == 1 and net.area() == 2000 * 1000
    assert calls[0] == calls[1] == 1, calls


def test_nets_on_top_of_each_other_keep_their_boundaries():
    """Two nets drawn over the same ground: two polygons, each klayout's merge of its own rings."""
    first = [(0, 0, 1500, 1000), (1000, 0, 2000, 1000)]
    second = [(500, 500, 2500, 1500), (0, 200, 600, 800)]
    region, labels = _kernel.port_p4_merge_net_rings(1, *_columns(first + second, [7, 7, 3, 3]))
    got = _per_net(region, labels)
    assert sorted(got) == [3, 7]
    for net, boxes in ((7, first), (3, second)):  # loop-ok: two nets
        want = kdb.Region([kdb.Box(*b) for b in boxes]).merged()
        assert (got[net] ^ want).is_empty()


def _leaf_layout(tmp_path, n):
    """test_port_p4_distance's edge scene with n boxes in LEAF: arrayed under MID, NEST, eight turned and
    mirrored NEST copies in TOP (copies under which to_edges keeps cell frames); layer 1/0 merged."""
    import _gdsgen as g
    import _layoutgen
    import davinci

    boxes = b"".join(g.boundary(1, 0, [(3000 * i, 0), (3000 * i, 400), (3000 * i + 2000, 400), (3000 * i + 2000, 0)])
                     for i in range(n))
    leaf = g.structure("LEAF", boxes)
    mid = g.structure("MID", g.aref("LEAF", 0, 0, 2, 2, 3000 * n + 400, 1800))
    nest = g.structure("NEST", g.sref("MID", 0, 0))
    placements = b"".join(g.sref("NEST", i * (12000 + 6000 * n), 0, reflect=mirror, angle=angle)
                          for i, (angle, mirror) in enumerate((a, m) for a in (0, 90, 180, 270) for m in (False, True)))
    path = _layoutgen.write(str(tmp_path / f"leaf{n}.gds"), g.library(leaf + mid + nest + g.structure("TOP", placements)))
    return davinci.Layout(path).read_layer(1, 0)


def test_deep_edge_projection_walks_each_cell_once(tmp_path, monkeypatch):
    """N and 10 N edges of one cell: the same placement-walk frames (W324, counted), 10x the answer."""
    import davinci
    from davinci import flatness

    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.99)   # keep the hierarchy
    frames, answers = [], []
    for n in (20, 200):  # loop-ok: two sizes
        edges = _leaf_layout(tmp_path, n).merged().to_edges()   # the deep merge keeps cell frames
        assert flatness._deep_edge_owner(edges)
        before = _kernel.port_p4_projection_frames()
        got = edges.width(0.5)
        frames.append(_kernel.port_p4_projection_frames() - before)
        answers.append(got.size)
    assert frames[0] == frames[1] > 0, frames
    assert answers[1] == 10 * answers[0] > 0, answers
