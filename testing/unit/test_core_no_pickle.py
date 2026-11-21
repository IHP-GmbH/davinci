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
"""The core's buffer owners refuse to pickle instead of copying raw memory.

The generated pickle of an extension type copies its C fields as values. For
the column owners that was wrong: a ``_ColumnSpan`` holds a ``char*`` into
engine memory, and its pickle read it as a C string (the process crashed); an
``_OwnedBox32`` holds four ``std::vector`` in a C array, and its unpickle
copied bytes over them. Each now raises ``TypeError``, and an array viewed
from one still pickles by value as numpy pickles any array.

Each case runs in its own interpreter, so a regression that crashes is a
failed test rather than a lost worker.
"""

import subprocess
import sys
import textwrap

import pytest

_TYPES = ("_ColumnSpan", "_Owned32", "_Owned64", "_OwnedBox32", "_OwnedBox64")

_SCRIPT = textwrap.dedent("""
    import pickle
    import sys
    from davinci import _core

    obj = getattr(_core, sys.argv[1])()
    try:
        pickle.dumps(obj)
    except TypeError:
        print("REFUSED")
    else:
        print("PICKLED")
""")


@pytest.mark.parametrize("name", _TYPES)
def test_a_buffer_owner_does_not_pickle(name):
    done = subprocess.run([sys.executable, "-c", _SCRIPT, name],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-400:]
    assert done.stdout.strip() == "REFUSED"


def test_an_array_viewed_from_one_still_pickles_by_value():
    import pickle

    import numpy as np

    from davinci import _core

    box = _core._OwnedBox32()
    cols = box.arrays()
    assert all(isinstance(c, np.ndarray) for c in cols)  # loop-ok: four
    back = pickle.loads(pickle.dumps(cols))
    assert [c.tolist() for c in back] == [c.tolist() for c in cols]  # loop-ok: four
