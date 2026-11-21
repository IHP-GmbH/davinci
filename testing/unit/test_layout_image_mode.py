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
"""The layout image: how an open holds the file's bytes, and how it is chosen.

The answer of an open must not depend on the image mode; the choice of mode
follows the run's budget (a compressed file is always mapped, a plain file
only when its mapping fits what the run can still hold).
"""

import gzip

import numpy as np
import pytest

from davinci import _core


def _two_cell_gds(path):
    """A small hierarchical GDS: a cell with two layers placed three times.

    Returns
    -------
    str
        ``path``, written.
    """
    import _gdsgen

    child = _gdsgen.structure("CHILD", _gdsgen.boundary(
        1, 0, [(0, 0), (10, 0), (10, 10), (0, 10)]) + _gdsgen.boundary(
        2, 0, [(0, 0), (4, 0), (4, 4)]))
    top = _gdsgen.structure("TOP", _gdsgen.sref("CHILD", 0, 0)
                            + _gdsgen.sref("CHILD", 100, 0)
                            + _gdsgen.sref("CHILD", 0, 100))
    with open(path, "wb") as fh:
        fh.write(_gdsgen.library(child + top))
    return path


def _counts(path, mode):
    """Everything the probe reports for `path` opened in image `mode`."""
    was = _core.image_mode()
    _core.set_image_mode(mode)
    try:
        counts = _core.Layout(str(path)).probe_counts()
    finally:
        _core.set_image_mode(was)
    return counts


@pytest.mark.parametrize("compressed", [False, True])
def test_every_image_mode_gives_the_same_counts(tmp_path, compressed):
    path = _two_cell_gds(str(tmp_path / "two.gds"))
    if compressed:
        gz = tmp_path / "two.gds.gz"
        gz.write_bytes(gzip.compress(open(path, "rb").read()))
        path = str(gz)
    reference = _counts(path, "stream")
    assert int(reference["polygons"].sum()) == 2
    for mode in ("map", "copy"):
        got = _counts(path, mode)
        assert sorted(got) == sorted(reference)
        for name in reference:
            assert np.array_equal(got[name], reference[name]), (mode, name)


def test_a_compressed_file_is_always_mapped(tmp_path):
    path = _two_cell_gds(str(tmp_path / "two.gds"))
    gz = tmp_path / "two.gds.gz"
    gz.write_bytes(gzip.compress(open(path, "rb").read()))
    assert _core.choose_image_mode(str(gz), 0) == "map"


def test_a_plain_file_is_mapped_only_when_it_fits(tmp_path):
    path = _two_cell_gds(str(tmp_path / "two.gds"))
    size = (tmp_path / "two.gds").stat().st_size
    assert _core.choose_image_mode(path, size) == "map"
    assert _core.choose_image_mode(path, size - 1) == "stream"
    with pytest.raises(ValueError):
        _core.choose_image_mode(path, -1)


def test_an_oasis_file_without_end_opens_alike_in_every_mode(tmp_path):
    """START, one inline CELL and padding, but no END record: the open must
    answer the same whatever holds the bytes -- the last cell's span ends
    where the record walk stopped, never at a count of bytes a source pulled
    (which differs between a stream and an image)."""
    path = tmp_path / "noend.oas"
    path.write_bytes(b"%SEMI-OASIS\r\n" + b"\x01\x031.0\x00\x01\x00" + bytes(12)
                     + b"\x0e\x01C" + bytes(32))
    outcomes = []
    for mode in ("stream", "map", "copy"):
        was = _core.image_mode()
        _core.set_image_mode(mode)
        try:
            _core.Layout(str(path))
            outcomes.append("opened")
        except RuntimeError as exc:
            outcomes.append(str(exc))
        finally:
            _core.set_image_mode(was)
    assert outcomes[0] == outcomes[1] == outcomes[2], outcomes


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        _core.set_image_mode("mapped")
