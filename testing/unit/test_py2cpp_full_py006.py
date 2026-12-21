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
"""Compare live resident-page reads and their public headroom result to procfs."""

import os

import pytest

from davinci import _kernel
from davinci.settings import Settings, settings


def resident_model(path):
    try:
        with path.open() as stream:
            pages = int(stream.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return None


@pytest.mark.parametrize("record", [
    None, b"", b"  \t\r\n", b"17", b"bad 0", b"unused 1", b"0 0 0 0",
    b"x -2\t2 -3", b"8 2_147_483_647", b"8 2147483648 333",
    b"8 1099511627777", b"8 9223372036854775809", b"8 -9223372036854775809",
    b"8 99oops", b"8 1__0", b"8\n+00023\t7",
    "零\u2003٢٣\n".encode(), b"0 34 \xff",
])
def test_resident_pages_and_missing_records(tmp_path, monkeypatch, record):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    monkeypatch.setattr(settings, "max_memory_gb", 3.125)
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)
    if record is not None:
        path.write_bytes(record)
    expected = resident_model(path)
    assert Settings._rss_bytes() == expected
    room = None if expected is None else max(0, int(settings.max_memory_gb * (1 << 30)) - expected)
    assert settings.memory_headroom() == room


def test_each_read_observes_the_current_record(tmp_path, monkeypatch):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)
    for row in (b"100 4", b"100 9", b"100 --9", b"100 0"):
        path.write_bytes(row)
        result = Settings._rss_bytes()
        assert result == resident_model(path)
        assert result is None or type(result) is int
