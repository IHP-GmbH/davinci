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
"""Settings marshalling for the shared compiled command context."""

from davinci import _kernel
from davinci.settings import settings


def sync():
    """Pass user settings to the native context without resolving policy.

    Returns
    -------
    None
        The calling thread's context is current.
    """
    _kernel.configure_run_context(
        settings.threads or 0, settings.max_threads or 0, settings.device,
        True,
        -1.0 if settings.max_memory_gb is None else settings.max_memory_gb)


def resolve_threads():
    """Read the compiled team size.

    Returns
    -------
    int
        Effective threads.
    """
    sync()
    return _kernel.run_context_threads()


def device_word():
    """Read the effective device from the compiled run context.

    Returns
    -------
    str
        Host or accelerator device spelling.
    """
    sync()
    return _kernel.run_context_device()


def coord_width(dtype, where):
    """Validate a public coordinate dtype through the compiled context.

    Returns
    -------
    numpy.dtype
        Signed run coordinate width.
    """
    import numpy as np

    try:
        bits = _kernel.run_context_width(str(dtype))
    except ValueError as exc:
        raise TypeError(f"{where} is {dtype!r}, which is not the run's int32 or int64 coordinate width") from exc
    return np.dtype(f"int{bits}")


def memory_ceiling():
    """Read the compiled run's explicit memory ceiling.

    Returns
    -------
    float or None
        Allowed GiB, when explicitly configured.
    """
    sync()
    return _kernel.run_context_memory()
