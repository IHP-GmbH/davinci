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
"""A cut or cyclic GDS is refused when it is opened.

What these used to do:

- A file cut inside a record -- a header, or the payload a header
  announces -- made the open loop FOREVER: a failed buffer refill left the
  previous buffer's end in place, so the next read replayed the file from
  byte 0 and the walk re-read UNITS, the first structure, ... without end.
  A record length past the end of the file did the same.
- A file cut between two structures (no ENDLIB) opened with the cells that
  happened to arrive, so a check over it silently checked less.
- A cell placing itself, directly or through others, opened and read; only
  a flatten refused it, and only if a read happened to flatten.

KLayout 0.30.9 refuses each of these files too ("Unexpected end-of-file",
a failed topological sort).

Each case opens in a child interpreter with a timeout, so a hang is a
failing test and not a stuck worker.
"""

import json
import subprocess
import sys

import pytest

import _gdsgen as gds

pytestmark = pytest.mark.host

_CHILD = r"""
import json, sys, time
import davinci
start = time.monotonic()
try:
    lay = davinci.Layout(sys.argv[1])
    for key in lay.core.layers:
        lay.read_layer(*key)
except BaseException as exc:
    print(json.dumps({"raised": type(exc).__name__, "message": str(exc),
                      "seconds": time.monotonic() - start}))
    sys.exit(3)
print(json.dumps({"opened": int(lay.core.cell_count), "seconds": time.monotonic() - start}))
"""


def _open_in_child(tmp_path, name, data, timeout=120):
    """Write `data` as `name`, open it in a fresh interpreter, return
    ``(returncode, report)`` (the child's JSON line)."""
    path = tmp_path / name
    path.write_bytes(data)
    run = subprocess.run([sys.executable, "-c", _CHILD, str(path)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=timeout, check=False)
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith("{")]
    assert lines, f"the child died without a report (rc {run.returncode}):\n{run.stderr[-2000:]}"
    return run.returncode, json.loads(lines[-1])


def _assert_refused(result, pattern, within=10.0):
    """Refused with a RuntimeError naming `pattern`, and promptly."""
    returncode, report = result
    assert returncode == 3, f"the file was accepted: {report}"
    assert report["raised"] == "RuntimeError", report
    assert pattern in report["message"], report
    assert report["seconds"] < within, report


def _box(x0, y0, x1, y1):
    return gds.boundary(1, 0, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def _two_cells():
    """LEAF (one box) placed once by TOP (one box): the uncut file."""
    return gds.library(gds.structure("LEAF", _box(0, 0, 10, 10))
                       + gds.structure("TOP", _box(50, 50, 60, 60) + gds.sref("LEAF", 0, 0)))


def _offset_of_second_strname(data):
    """Byte offset of the second structure's STRNAME header."""
    header = gds.rec(gds.STRNAME, b"TOP")[:4]
    return data.index(header)


class TestCutFiles:
    """Every cut is refused at once, at the offset it happened."""

    def test_the_uncut_file_reads(self, tmp_path):
        returncode, report = _open_in_child(tmp_path, "whole.gds", _two_cells())
        assert returncode == 0, report
        assert report["opened"] == 2

    @pytest.mark.parametrize("extra", [1, 2, 3, 4, 5, 6, 7])
    def test_a_cut_inside_a_record(self, tmp_path, extra):
        # Inside the STRNAME header (1-3 bytes of it), right after it (4),
        # and inside its payload (5-7): each used to loop forever.
        data = _two_cells()
        cut = data[:_offset_of_second_strname(data) + extra]
        _assert_refused(_open_in_child(tmp_path, f"cut{extra}.gds", cut), "truncated GDS")

    def test_a_record_length_past_the_end(self, tmp_path):
        data = bytearray(_two_cells())
        at = _offset_of_second_strname(bytes(data))
        data[at:at + 2] = b"\xff\xff"
        _assert_refused(_open_in_child(tmp_path, "long.gds", bytes(data)), "truncated GDS")

    def test_a_cut_between_two_structures(self, tmp_path):
        # Whole records up to the second BGNSTR, then nothing: no ENDLIB.
        data = _two_cells()
        cut = data[:_offset_of_second_strname(data) - len(gds.rec(gds.BGNSTR, gds.i2(*gds.STAMP)))]
        _assert_refused(_open_in_child(tmp_path, "between.gds", cut), "without ENDLIB")

    def test_a_library_with_no_endlib(self, tmp_path):
        data = gds.library(gds.structure("TOP", _box(0, 0, 10, 10)), end_library=False)
        _assert_refused(_open_in_child(tmp_path, "noend.gds", data), "without ENDLIB")

    def test_padding_after_endlib_still_reads(self, tmp_path):
        # Tape-block padding: zeros after ENDLIB are not records.
        data = _two_cells() + b"\x00" * 1500
        returncode, report = _open_in_child(tmp_path, "padded.gds", data)
        assert returncode == 0, report
        assert report["opened"] == 2


class TestStructurallyImpossible:
    """Records that parse into a design that cannot exist."""

    def test_a_cell_that_places_itself(self, tmp_path):
        data = gds.library(gds.structure("A", _box(0, 0, 10, 10) + gds.sref("A", 5, 5))
                           + gds.structure("TOP", gds.sref("A", 0, 0)))
        _assert_refused(_open_in_child(tmp_path, "self.gds", data), "cyclic cell hierarchy")

    def test_two_cells_that_place_each_other(self, tmp_path):
        data = gds.library(gds.structure("A", _box(0, 0, 10, 10) + gds.sref("B", 5, 5))
                           + gds.structure("B", gds.sref("A", 7, 7))
                           + gds.structure("TOP", gds.sref("A", 0, 0)))
        _assert_refused(_open_in_child(tmp_path, "pair.gds", data), "cyclic cell hierarchy")

    def test_a_shared_child_is_not_a_cycle(self, tmp_path):
        # A diamond -- TOP places L and R, both place LEAF -- is a DAG.
        data = gds.library(gds.structure("LEAF", _box(0, 0, 10, 10))
                           + gds.structure("L", gds.sref("LEAF", 0, 0))
                           + gds.structure("R", gds.sref("LEAF", 100, 0))
                           + gds.structure("TOP", gds.sref("L", 0, 0) + gds.sref("R", 0, 100)))
        returncode, report = _open_in_child(tmp_path, "diamond.gds", data)
        assert returncode == 0, report
        assert report["opened"] == 4
