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
"""Shared calibration for the EDGE-PAIR CONVERSIONS: a seeded, parameterised subject.

The sixth holder, beside the five before it and a fork of none. The
oracle half -- ``assert_matrix``, ``receivers``, ``assert_answers``
over ``data/<command>/klayout_0_30_9.json`` -- is the unit suite's
``_flatoracle.PairConversionOracle``, subclassed here, not copied; the
unit suite runs it on every change. This tree adds the cost.

WHAT IT BOUNDS. A GENERATED subject, not the corpus tiled: ``write_case``
places ``cells`` narrow wires on a grid, three in four Manhattan and
one in four at 45 degrees, every width drawn below the 0.5 um rule
from a SEEDED generator, and every wire carries two vertices off the
5 nm grid. Two producers feed the conversions: ``width(0.5)`` reports
one pair per wire -- the two long sides, a plain quadrangle, sloped
for the quarter that exercises the irrational enlargement -- and
``ongrid(0.005)`` two POINT pairs per wire, the double-degenerate
shape that becomes a box under enlargement and nothing at all without
it. Nothing interacts across cells, so both pair counts are arithmetic
in ``cells`` and a wrong answer fails loudly.

THE CHECK IS SETUP, NOT THE TIMED SPAN. The conversion is what is
under the budget; the check that produces the pairs runs first,
outside the timer, as the reference's would. The width check costs
tens of milliseconds PER PAIR in this engine today (group 7's exact
endpoints), which is why the subject is 1,000 wires and not 20,000:
the setup would otherwise outweigh the gate by three orders.
"""

import os
import random
import resource
import sys
import time

# Four dirnames up from this file is ``davinci/testing``: the helpers it
# borrows are the unit suite's own, and both live inside the repo.
TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")
if not os.path.isdir(UNIT):
    raise RuntimeError("unit-suite helpers not found at " + UNIT)
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen                                                # noqa: E402
from _flatoracle import PairConversionOracle                  # noqa: E402

# THE PERF SUBJECT: `CELLS` wires on a square grid of pitch `PITCH` dbu,
# each drawn from `SEED`, every one narrower than the 500 dbu rule and
# two of its vertices off the 5 nm grid.
CELLS = 1_000
SEED = 20260904
PITCH = 8000
LAYER = (1, 0)
TOP = "PERF"
DBU = 1000
GRID_UM = 0.005
# Pairs per wire: one under width(0.5) -- the two long sides -- and two
# under ongrid(0.005) -- the two off-grid vertices.
WIDTH_PAIRS_PER_CELL = 1
ONGRID_PAIRS_PER_CELL = 2

# The wall budget is a measurement on THIS subject times a margin, plus
# an absolute floor so a fast command is not gated on scheduler noise.
# Wide on purpose: this bound exists to catch a REGRESSION, and the
# optimization phase re-derives it from a settled number.
TIME_MARGIN = 3.0
TIME_FLOOR_S = 2.0
SOURCE = ("calibrated 2026-09-04 on THIS subject: 20,000 seeded wires, one "
          "process, the check outside the timer")


def peak_gb():
    """This process's peak resident set so far, in GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def wire(rng, x0, y0):
    """One narrow wire at ``(x0, y0)``, Manhattan or at 45 degrees.

    Parameters
    ----------
    rng : random.Random
        The seeded generator.
    x0, y0 : int
        The cell's origin in dbu.

    Returns
    -------
    list of tuple
        Four vertices, clockwise.
    """
    # width and length on the 5 nm grid, so that the only off-grid
    # vertices are the two the jitter below puts there
    width = rng.randint(40, 90) * 5
    length = rng.randint(200, 800) * 5
    # the two FAR vertices sit off the 5 nm grid by the same one to four
    # units, so the end edge stays square to the long sides and the
    # width check reports exactly the one pair between them
    j = rng.randint(1, 4)
    if rng.randint(0, 3):
        if rng.randint(0, 1):
            return [(x0, y0), (x0, y0 + width), (x0 + length + j, y0 + width),
                    (x0 + length + j, y0)]
        return [(x0, y0), (x0, y0 + length + j), (x0 + width, y0 + length + j),
                (x0 + width, y0)]
    # a 45-degree bar: the same width across the diagonal, its half-width
    # rounded to the grid so only the far vertices are off it
    half = ((width * 7071 + 5000) // 10000) // 5 * 5
    return [(x0, y0), (x0 - half, y0 + half),
            (x0 + length - half + j, y0 + length + half + j),
            (x0 + length + j, y0 + length + j)]


def write_case(path, cells=CELLS, seed=SEED):
    """Write the subject, streamed row by row.

    Parameters
    ----------
    path : str
        Destination GDS.
    cells : int, optional
        How many wires.
    seed : int, optional
        The generator's seed; the same seed writes the same file.

    Returns
    -------
    str
        The path written.
    """
    rng = random.Random(seed)
    side = int(cells ** 0.5) + 1
    head = (_gdsgen.library(b"", end_library=False, user_per_db=1.0 / DBU,
                            metres_per_db=1e-6 / DBU)
            + _gdsgen.structure(TOP, b"")[:-4])
    tail = _gdsgen.rec(_gdsgen.ENDSTR) + _gdsgen.rec(_gdsgen.ENDLIB)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(head)
        made = 0
        for row in range(side):                             # loop-ok: slab
            out = []
            for col in range(side):                         # loop-ok: slab
                if made >= cells:
                    break
                out.append(_gdsgen.boundary(
                    LAYER[0], LAYER[1], wire(rng, col * PITCH + 1000,
                                             row * PITCH + 1000)))
                made += 1
            handle.write(b"".join(out))
        handle.write(tail)
    return path


class ConversionCheck(PairConversionOracle):
    """One conversion's committed oracle and its calibrated bound.

    The oracle half is the unit suite's ``PairConversionOracle`` and is
    inherited, not copied.
    """

    __slots__ = ("per_pair_us", "memory_budget_gb")

    def __init__(self, command, categories, per_pair_us, memory_budget_gb,
                 adjudicated=None):
        """Bind one command's fixture and its two budgets.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        categories : tuple of str
            The variant categories this command owns.
        per_pair_us : float
            What the calibration measured, per PAIR converted.
        memory_budget_gb : float
            How much the command may add to the process peak.
        adjudicated : dict, optional
            As for the oracle.
        """
        super().__init__(command, categories, adjudicated)
        self.per_pair_us = float(per_pair_us)
        self.memory_budget_gb = float(memory_budget_gb)

    def budget_s(self, pairs):
        """The wall budget for ``pairs`` pairs.

        Returns
        -------
        float
            Seconds.
        """
        return self.per_pair_us * pairs * 1e-6 * TIME_MARGIN + TIME_FLOOR_S

    def assert_cost(self, call, label, pairs):
        """Time one conversion against its calibrated budget.

        The peak is read before and after, so the memory assertion is a
        GROWTH and not a level -- the gate is cumulative and an earlier
        command's peak would otherwise be charged to this one.
        """
        before = peak_gb()
        started = time.perf_counter()
        got = call()
        elapsed = time.perf_counter() - started
        grew = max(0.0, peak_gb() - before)
        budget = self.budget_s(pairs)
        assert elapsed <= budget, (
            f"{label} over {pairs} pairs took {elapsed:.4f} s against a "
            f"budget of {budget:.4f} s ({self.per_pair_us} us/pair x "
            f"{TIME_MARGIN} + {TIME_FLOOR_S} s); source={SOURCE}")
        assert grew <= self.memory_budget_gb, (
            f"{label} over {pairs} pairs grew the process peak by "
            f"{grew:.4f} GiB against a budget of "
            f"{self.memory_budget_gb:.4f} GiB; source={SOURCE}")
        return got
