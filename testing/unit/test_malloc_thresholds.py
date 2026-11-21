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
"""The heap thresholds the engine fixes at import, and their environment overrides.

``DAVINCI_MALLOC_TRIM_THRESHOLD`` / ``DAVINCI_MALLOC_MMAP_THRESHOLD``: unset or empty for the default (4 MiB /
32 MiB), ``0`` to leave that threshold to the C library, otherwise a byte count; anything else gives the default.
"""

import os

import pytest

from davinci import _core

pytestmark = pytest.mark.host


@pytest.mark.parametrize("value, want", [
    (None, 4 << 20),
    ("", 4 << 20),
    ("  ", 4 << 20),
    ("0", 0),
    ("1048576", 1 << 20),
    (" 65536 ", 65536),
    ("-5", 4 << 20),
    ("four", 4 << 20),
    (str(2 ** 31), 4 << 20),
])
def test_an_environment_value_reads_as_documented(value, want):
    assert _core.malloc_threshold(value, 4 << 20) == want


def test_the_defaults():
    assert _core.DEFAULT_MALLOC_TRIM_THRESHOLD == 4 << 20
    assert _core.DEFAULT_MALLOC_MMAP_THRESHOLD == 32 << 20


def test_import_applied_what_the_environment_names():
    want = (_core.malloc_threshold(os.environ.get("DAVINCI_MALLOC_TRIM_THRESHOLD"), 4 << 20),
            _core.malloc_threshold(os.environ.get("DAVINCI_MALLOC_MMAP_THRESHOLD"), 32 << 20))
    assert _core.MALLOC_THRESHOLDS == want
    # applying them again is harmless and answers the same
    assert _core._apply_malloc_thresholds() == want
