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
"""The C++ route writes no file: its intermediates stay in memory.

A STREAMED POLYGON OUTPUT WAS A FILE, ``tmp_layer_<pid>_<n>.bin`` under
``DAVINCI_TMPDIR`` or ``/tmp``, opened by name (it followed a planted link,
truncated what it found, took the default permissions) and readable by
anyone while it existed; the tiled boolean's healer wrote one fragment file
per thread beside a directory it left behind. Both are in-memory caches now
(``src/kernel/io/memory_cache.hpp``). Here the temp root is an EMPTY
directory the run CAN write to, listed after every command and again after
the run: it must stay empty.
"""

import json
import os
import subprocess
import sys

import pytest

import _gdsgen as g
import _layoutgen

# THE ROUTE IS THE HOST: the C++ commands have no device path, so a device
# trace judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host


def _box(layer, x0, y0, x1, y1):
    """A rectangle BOUNDARY on ``layer``/0."""
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _plates_file(path):
    """2,116 plates, every third with a hole cut by layer 2, and a frame.

    Returns
    -------
    str
        The GDS written: past the geometry core's 2,048-item threshold, so
        the tiled boolean (and its healer) runs -- just past it, as the
        threshold is the only reason for the count (it was 3,000). The
        frame encloses every plate.
    """
    body = b"".join(
        _box(1, 1500 * i, 1500 * j, 1500 * i + 1000, 1500 * j + 1000)
        + (_box(2, 1500 * i + 300, 1500 * j + 300, 1500 * i + 700,
                1500 * j + 700) if (i + j) % 3 == 0 else b"")
        for i in range(46) for j in range(46))
    body += _box(3, -500, -500, 69500, 69500)
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


#: The child: every routed command family on the plates, results held
#: alive, the temp root listed after each; then the engine's own tiled
#: boolean and merge (the healer); then the listing after everything is
#: released. Prints one JSON line.
_CHILD = r'''
import gc, json, os, subprocess, sys, tempfile
import numpy as np
import davinci
from davinci import _kernel
from davinci.settings import settings

root, gds, watch, stop = sys.argv[1:5]
# PYTHON'S OWN PROBE FIRST: the first gettempdir() of a process creates and
# unlinks one randomly named file (O_EXCL | O_NOFOLLOW, 0600) to see that the
# directory is writable. That is the interpreter, not the run, so it happens
# before the watcher starts.
tempfile.gettempdir()
watcher = subprocess.Popen([sys.executable, "-c", watch, root, stop],
                           stdout=subprocess.PIPE, text=True)
settings.device = "cpu"
layout = davinci.Layout(gds)
a, b, frame = (layout.read_layer(n, 0) for n in (1, 2, 3))
seen = {}
held = []
steps = [
    ("not", lambda: a - b), ("and", lambda: a & frame), ("or", lambda: a | b),
    ("xor", lambda: a ^ b), ("join", lambda: a.join(b)),
    ("holes", lambda: (a - b).holes()),
    ("with_holes", lambda: (a - b).with_holes(1)),
    ("without_holes", lambda: (a - b).without_holes(1)),
    ("corners", lambda: (a - b).with_angle(80, 100)),
    ("ongrid", lambda: (a - b).ongrid(0.003)),
    ("area_ratio", lambda: (a - b).with_area_ratio(1, 2)),
    ("aspect", lambda: (a - b).with_bbox_aspect_ratio(1, 2)),
    ("select", lambda: (a - b).select(np.arange(10))),
    ("edges", lambda: (a - b).to_edges().with_angle(0, True)),
    ("interacting", lambda: (a - b).interacting(b)),
    ("not_interacting", lambda: (a - b).not_interacting(frame.to_edges())),
]
for name, step in steps:
    held.append(step())
    held[-1].size
    listed = sorted(os.listdir(root))
    if listed:
        seen[name] = listed
x = np.array([0, 0, 10, 10] * 3000, np.int64) + np.repeat(np.arange(3000) * 20, 4)
y = np.array([0, 10, 10, 0] * 3000, np.int64)
s = np.full(3000, 4, np.int64)
r = _kernel.Region.from_rings(1 << 16, x, y, s, False)
held.append(r.boolean_tiled(_kernel.Region.from_rings(2 << 16, x + 5, y, s, False), "xor"))
held.append(r.merged_tiled())
listed = sorted(os.listdir(root))
if listed:
    seen["engine"] = listed
del held, a, b, frame, layout, r
gc.collect()
open(stop, "w").close()
watched = json.loads(watcher.communicate(timeout=60)[0])
opened = getattr(_kernel, "memory_caches_open", lambda: -1)()
print(json.dumps({"seen": seen, "watched": watched,
                  "after": sorted(os.listdir(root)), "caches_open": opened}))
'''


#: A WATCHER in a process of its own (the child starts it), listing the
#: temp root as fast as it can until the stop file appears, then printing
#: every name it saw. A file that lives only inside one command (the
#: healer's buffers did) is invisible to a listing between commands, and
#: the run's own thread cannot list while a C++ call holds the interpreter.
_WATCH = r'''
import json, os, sys, time
root, stop = sys.argv[1], sys.argv[2]
seen = set()
while not os.path.exists(stop):
    seen.update(os.listdir(root))
    time.sleep(0.0002)
seen.update(os.listdir(root))
print(json.dumps(sorted(seen)))
'''


class TestNothingReachesTheTempRoot:
    """A routed run leaves the temp root as it found it: empty."""

    def test_the_temp_root_stays_empty(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        stop = tmp_path / "stop"
        gds = _plates_file(str(tmp_path / "plates.gds"))
        env = dict(os.environ, DAVINCI_TMPDIR=str(root), TMPDIR=str(root))
        run = subprocess.run([sys.executable, "-c", _CHILD, str(root), gds,
                              _WATCH, str(stop)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr[-800:]
        got = json.loads(run.stdout.splitlines()[-1])
        assert got["watched"] == [], \
            f"files in the temp root during the run: {got['watched']}"
        assert got["seen"] == {}, f"files in the temp root: {got['seen']}"
        assert got["after"] == []
        assert got["caches_open"] == 0   # every cache went with its set
