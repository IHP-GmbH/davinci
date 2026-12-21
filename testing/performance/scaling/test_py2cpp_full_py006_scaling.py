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
"""The timing guards of ``testing/unit/test_py2cpp_full_py006.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from davinci import _kernel
from davinci.settings import Settings, settings

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py006 as unit  # noqa: E402

resident_model = unit.resident_model


def test_resident_read_scaling(tmp_path, monkeypatch):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)

    def prepare(count):
        path.write_bytes(b"unused" + b" " * count + b"13\n")
        assert Settings._rss_bytes() == resident_model(path)
        return Settings._rss_bytes

    assert_scaling(prepare, 16384)


def test_wide_resident_and_headroom_scaling(tmp_path, monkeypatch):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    monkeypatch.setattr(settings, "max_memory_gb", 1)
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)

    def prepare(digits):
        path.write_bytes(b"unused -" + b"9" * digits)
        assert settings.memory_headroom() == (1 << 30) - resident_model(path)
        return settings.memory_headroom

    # Admit both wide decimal fields under the same conversion policy.
    previous = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(0)
        assert_scaling(prepare, 51_200)
    finally:
        sys.set_int_max_str_digits(previous)
