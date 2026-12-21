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
"""What a test does ON PURPOSE that Python or NumPy now warn about.

Two things the suite must keep doing, each with exactly its own warning
silenced, here only, so a run's warnings summary lists real news:

* :func:`set_header` edits an array's header IN PLACE -- the ``shape`` or
  ``dtype`` of the very object the engine holds -- to show the engine reads
  the header as it is now, as the code it replaced did. NumPy 2.5 deprecates
  assigning ``.shape`` and ``.dtype`` and offers no other in-place form
  (``reshape`` and ``view`` return a new object, which the engine never
  sees), so the edit is made through the deprecated setter.
* :func:`forking` wraps a ``fork`` of the test process. The engine keeps
  threads (its pools, the device lane), so Python 3.12 and later warn that a
  fork of a multi-threaded process may deadlock in the child; these tests
  fork on purpose, to check what a forked child sees (the engine's fork
  handlers), as the deck runners' table workers do.
"""

import warnings
from contextlib import contextmanager

_HEADER = r"Setting the (shape|dtype) on a NumPy array has been deprecated"
_FORK = r"This process \(pid=\d+\) is multi-threaded, use of fork\(\) may lead to deadlocks"


def set_header(array, *, dtype=None, shape=None):
    """Change ``array``'s dtype and then its shape in place.

    Parameters
    ----------
    array : numpy.ndarray
        The array to edit (the same object, not a view of it).
    dtype : numpy.dtype or type, optional
        The new dtype; None leaves it.
    shape : tuple of int, optional
        The new shape; None leaves it.

    Returns
    -------
    numpy.ndarray
        ``array`` itself.

    Raises
    ------
    ValueError, TypeError
        What NumPy raises for an edit the buffer cannot take.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_HEADER, category=DeprecationWarning)
        if dtype is not None:
            array.dtype = dtype
        if shape is not None:
            array.shape = shape
    return array


@contextmanager
def forking():
    """A block that forks the test process (``os.fork`` or a fork-context Process).

    Yields
    ------
    None
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_FORK, category=DeprecationWarning)
        yield
