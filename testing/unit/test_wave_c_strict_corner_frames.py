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
"""Deep ``corners`` tidies every frame's markers in ONE call, not one call per frame.

``port_p1_corner_frames`` builds the corner markers frame by frame (``corner_marks_per_frame``) and then tidies them.
Tidied frame by frame, each call started a team of every thread for a few rings: on GF180 caravel_18100002's PL.6
(79,960 resolved rows) 2.4 s and ~16 CPU-s per ``corners`` around a 0.3 s kernel, where release 1.2.0 tidied the
whole answer once. The counter (``port_p1_corner_frame_tidies``) holds it to one tidy per call at any frame count,
and the markers are each frame's own, attributed to its identity.
"""

import numpy as np
import pytest

from davinci import _kernel

pytestmark = pytest.mark.host


def _squares(frames):
    """One 100 x 100 square per frame, in that frame's own coordinates."""
    x, y = [], []
    for _ in range(frames):  # loop-ok: fixture
        x += [0, 100, 100, 0]
        y += [0, 0, 100, 100]
    return np.array(x, dtype=np.int64), np.array(y, dtype=np.int64), np.full(frames, 4, dtype=np.int64)


@pytest.mark.parametrize("frames", [1, 5, 50])
def test_every_frame_is_tidied_in_one_call(frames):
    x, y, sizes = _squares(frames)
    identities = np.arange(frames, dtype=np.int64) * 7 + 3
    before = _kernel.port_p1_corner_frame_tidies()
    angles = [-90.0, 90.0]
    mx, my, ms, owner = _kernel.port_p1_corner_frames(1, (x, y, sizes), np.arange(frames), identities, angles)
    assert _kernel.port_p1_corner_frame_tidies() - before == 1
    assert len(ms) == 4 * frames                          # a marker on each corner of each square
    assert sorted(np.asarray(owner).tolist()) == sorted(np.repeat(identities, 4).tolist())
    xs, ys = np.asarray(mx), np.asarray(my)
    for k, at in enumerate(np.concatenate(([0], np.cumsum(ms)[:-1]))):  # loop-ok: the markers
        box = (xs[at:at + ms[k]].min(), ys[at:at + ms[k]].min(), xs[at:at + ms[k]].max(), ys[at:at + ms[k]].max())
        assert box[2] - box[0] == 2 and box[3] - box[1] == 2        # 2 dbu around a corner
        assert {(box[0] + 1) % 100, (box[1] + 1) % 100} == {0}       # centred on (0|100, 0|100)


def _shape(rng):
    """A rectangle or an L, placed in a 140 x 140 field so shapes overlap within and across frames."""
    x0, y0 = (int(v) for v in rng.integers(0, 60, 2))
    w, h = (int(v) for v in rng.integers(20, 80, 2))
    if rng.random() < 0.5:
        return [x0, x0 + w, x0 + w, x0], [y0, y0, y0 + h, y0 + h]
    a, b = int(rng.integers(5, w)), int(rng.integers(5, h))
    return [x0, x0 + w, x0 + w, x0 + a, x0 + a, x0], [y0, y0, y0 + b, y0 + b, y0 + h, y0 + h]


@pytest.mark.parametrize("seed", range(8))
def test_one_tidy_answers_what_frame_by_frame_tidies_answer(seed):
    """The joined tidy equals the per-frame form, marker for marker and owner for owner.

    The per-frame form is the kernel called on one frame's rows at a time (one tidy each), the old behaviour.
    Every frame's shapes sit in one shared field, so markers of different frames overlap and only the owner
    column keeps them apart; frame ids are sparse and the rows arrive unordered.
    """
    rng = np.random.default_rng(seed)
    frame_ids = np.sort(rng.choice(40, size=int(rng.integers(2, 12)), replace=False))
    identities = rng.permutation(1000)[:40].astype(np.int64)
    shapes, frames = [], []
    for f in frame_ids:  # loop-ok: fixture
        for _ in range(int(rng.integers(1, 6))):  # loop-ok: fixture
            shapes.append(_shape(rng))
            frames.append(int(f))
    order = rng.permutation(len(shapes))
    shapes, frames = [shapes[k] for k in order], np.array(frames, dtype=np.int64)[order]

    def columns(rows):
        return (np.array([v for k in rows for v in shapes[k][0]], dtype=np.int64),
                np.array([v for k in rows for v in shapes[k][1]], dtype=np.int64),
                np.array([len(shapes[k][0]) for k in rows], dtype=np.int64))

    angles = [-90.0, 90.0]
    before = _kernel.port_p1_corner_frame_tidies()
    joined = [np.asarray(c) for c in
              _kernel.port_p1_corner_frames(1, columns(range(len(shapes))), frames, identities, angles)]
    assert _kernel.port_p1_corner_frame_tidies() - before == 1

    alone = [[], [], [], []]
    for f in frame_ids:  # loop-ok: the per-frame form, one call per frame
        rows = np.flatnonzero(frames == f)
        part = _kernel.port_p1_corner_frames(1, columns(rows), frames[rows], identities, angles)
        for k in range(4):  # loop-ok: four columns
            alone[k].append(np.asarray(part[k]))
    alone = [np.concatenate(c) for c in alone]

    assert len(joined[2]) > 0 and len(set(joined[3].tolist())) == len(frame_ids)
    for k, name in enumerate(("x", "y", "sizes", "owner")):  # loop-ok: four columns
        np.testing.assert_array_equal(joined[k], alone[k], err_msg=name)
