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
"""Array factories and column readers for the tests, on the host.

WHY THIS STILL EXISTS. These were tensor factories that built on the
run's device, for release 1.2.0's tensor kernels, which followed their operands. The
engine has one compute route now, the C++ route, and every column a
layer hands out is a numpy array in host memory, so the factories are
numpy's own: the same six names and call shapes (a ``device`` keyword
is accepted and ignored, a shape may be given as separate integers),
so a test that still builds its inputs through them keeps importing.
Unlike those tensor factories, a float array without a ``dtype`` is ``float64``.

Beside them, three readers for a test whose truth used to differ by
where the run put its answers: :func:`answers_on_device` (always False
now), :func:`column` and :func:`same_storage`.
"""

import numpy as np


def _shape(args):
    """Fold a shape given as separate integers into one tuple.

    Parameters
    ----------
    args : tuple
        The positional arguments of a shape factory.

    Returns
    -------
    tuple
        ``args`` with a leading run of two or more integers packed into
        one shape tuple, as numpy wants it.
    """
    count = 0
    for value in args:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            count += 1
        else:
            break
    if count < 2:
        return args
    return (tuple(int(v) for v in args[:count]), *args[count:])


def _on_host(factory, shaped):
    """Wrap one numpy factory so it takes the tensor factories' call shape.

    Parameters
    ----------
    factory : callable
        ``numpy.array``, ``numpy.zeros`` and the like.
    shaped : bool
        Whether the leading positional arguments are a shape that may be
        given as separate integers.

    Returns
    -------
    callable
        The factory, with ``device`` dropped and the shape folded.
    """
    def build(*args, **kwargs):
        """Call the factory on the host.

        Parameters
        ----------
        *args, **kwargs
            The factory's own, plus an ignored ``device``.

        Returns
        -------
        numpy.ndarray
            What the factory built.
        """
        kwargs.pop("device", None)
        if shaped:
            args = _shape(args)
        return factory(*args, **kwargs)
    build.__name__ = factory.__name__
    return build


def answers_on_device():
    """Whether this run's commands put their answers in device memory.

    Returns
    -------
    bool
        Always False: the C++ route computes on the host, on a CPU run
        and on a GPU run alike.
    """
    return False


def column(values):
    """A column as an array, without a copy.

    Parameters
    ----------
    values : array_like
        A layer's column.

    Returns
    -------
    numpy.ndarray
        The same memory as an array; a host array is returned as it is.
    """
    return np.asarray(values)


def same_storage(first, second):
    """Whether two columns are views of one buffer.

    Parameters
    ----------
    first, second : array_like
        Two columns.

    Returns
    -------
    bool
        True when their memory overlaps (``numpy.shares_memory``).
    """
    return bool(np.shares_memory(column(first), column(second)))


tensor = _on_host(np.array, False)
zeros = _on_host(np.zeros, True)
ones = _on_host(np.ones, True)
empty = _on_host(np.empty, True)
arange = _on_host(np.arange, False)
full = _on_host(np.full, False)
