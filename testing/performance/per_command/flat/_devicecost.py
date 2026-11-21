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
"""Cost measurement that knows which device the run is on.

THE SPLIT, AND WHY IT IS NOT TWO COPIES OF THE BENCHMARKS. A benchmark
here is a subject generator plus a call plus two bounds. Only the
BOUNDS are device-specific, so the tree is run twice rather than
written twice:

    pytest testing/performance --performance --perf-group=per_command/flat
    pytest testing/performance --performance --perf-group=per_command/flat \
        --device=gpu

Everything else -- the geometry, the calls, the row counts, the
committed answers -- is shared, and a benchmark added tomorrow is a gpu
benchmark tomorrow.

WHAT A GPU RUN IS. Every command runs on the C++ route; a gpu run
(``settings.device = "gpu"``) is that route plus the OpenCL lane some
distance checks take. Its commands return with their answer on the
host, so there is no queue to wait for before a clock is read, and the
memory that counts is the host's: :func:`peak_gb` is ``ru_maxrss`` on
either device. One thing still differs on the device.

THE WALL BUDGETS ARE CPU CALIBRATIONS AND ARE NOT TRANSFERABLE. Every
``per_row_ns`` in this directory was measured on the host. Asserting
them against the device would be asserting a number nobody measured --
in either direction: a generous cpu budget passes a slow device run,
and a tight one fails a correct one. So on the device the bound is
RECORDED, loudly, and not asserted; :func:`budget` prints the measured
value beside the cpu number it is not being held to. A first sweep is
what produces the figures a gpu budget would be written from.

NOTHING ABOUT THE CPU GATE CHANGES. On the host :func:`budget` returns
its argument unchanged and :func:`peak_gb` is the same ``ru_maxrss`` it
always was, so the calibrated bounds are asserted exactly as before.
"""

import resource

from davinci._runcontext import device_word


def on_gpu():
    """Whether this run computes on the device.

    Returns
    -------
    bool
        True when ``settings.device`` resolves to the gpu.
    """
    return device_word() != "cpu"


def peak_gb():
    """The peak this run has reached.

    Returns
    -------
    float
        GiB: the host's ``ru_maxrss``, on either device.

    Notes
    -----
    A HIGH-WATER MARK, so only a DIFFERENCE between two readings says
    anything, and only as an upper bound.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def sync():
    """Mark the point where a clock is read; nothing is pending there.

    Notes
    -----
    A COMMAND RETURNS WITH ITS ANSWER, on the host and on a gpu run
    alike (the OpenCL lane reads its result back before the command
    returns), so there is nothing to wait for. Every timing site still
    calls this, so a device that ever queues work has one place to wait.
    """


def budget(limit, measured, what):
    """The bound to hold this measurement to, on this device.

    Parameters
    ----------
    limit : float
        The calibrated cpu budget.
    measured : float
        What this run measured, for the record.
    what : str
        Named in the recorded line.

    Returns
    -------
    float
        ``limit`` on the host; infinity on the device, after printing
        the measurement.

    Notes
    -----
    RECORDING IS NOT WAIVING. The cpu gate is untouched. On the device
    there is no calibration to hold anything to, and inventing one is
    worse than saying so: the printed lines ARE the first calibration
    run, and the day they are turned into gpu budgets this function is
    where they go.
    """
    if not on_gpu():
        return limit
    print(f"[perf-gpu] {what}: measured {measured:.4f}, cpu budget "
          f"{limit:.4f} -- recorded, not asserted (no device calibration)")
    return float("inf")
