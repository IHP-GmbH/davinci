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
"""``import davinci`` imports neither torch nor scipy; the engine needs no torch.

Each check runs in a FRESH interpreter and reports what it found on
stdout. Pinned: the import and a layout open (all the deck's top-cell
probe does) leave torch and scipy unimported and put nothing named torch
in ``sys.modules``; with torch BLOCKED (``sys.modules["torch"] = None``)
the import and the open still work.
"""

import subprocess
import sys

import klayout.db as kdb
import pytest

# A host property of the interpreter, not of a device.
pytestmark = pytest.mark.host

_STATE = (
    "import sys\n"
    "t = sys.modules.get('torch', 'absent')\n"
    "print('torch', 'absent' if t == 'absent' else 'blocked' if t is None else 'imported')\n"
    "print('scipy', 'scipy' in sys.modules)\n")

#: Put before ``import davinci`` to make torch unimportable.
_BLOCK = "import sys\nsys.modules['torch'] = None\n"


def _fresh(code, *args):
    """Run ``code`` in a new interpreter and return its stdout lines.

    Parameters
    ----------
    code : str
        The program.
    *args : str
        Its arguments.

    Returns
    -------
    list of str
        Stdout, one entry per line.
    """
    done = subprocess.run([sys.executable, "-c", code, *args],
                          capture_output=True, text=True, timeout=300,
                          check=True)
    return done.stdout.splitlines()


def _box_gds(tmp_path):
    """A one-cell layout with one box on 1/0.

    Returns
    -------
    str
        The GDS path.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000))
    path = str(tmp_path / "box.gds")
    layout.write(path)
    return path


def test_import_imports_neither_torch_nor_scipy():
    """The package imports with nothing named torch in ``sys.modules``."""
    assert _fresh("import davinci\n" + _STATE) == ["torch absent",
                                                   "scipy False"]


def test_opening_a_layout_stays_torch_free(tmp_path):
    """Open and top cell -- the deck's probe -- need no torch."""
    code = ("import sys, davinci\n"
            "print(davinci.Layout(sys.argv[1]).top_cell)\n" + _STATE)
    assert _fresh(code, _box_gds(tmp_path)) == ["TOP", "torch absent",
                                                "scipy False"]


def test_with_torch_blocked_the_import_and_the_open_work(tmp_path):
    """No torch at all: ``import davinci`` and a layout open still answer."""
    code = (_BLOCK + "import davinci\n"
            "print(davinci.Layout(sys.argv[1]).top_cell)\n" + _STATE)
    assert _fresh(code, _box_gds(tmp_path)) == ["TOP", "torch blocked",
                                                "scipy False"]
