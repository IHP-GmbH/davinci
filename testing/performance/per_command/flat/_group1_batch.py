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
"""The group-1 commands' calibrated wall/RSS guard.

THE ANSWER HALF LIVES IN THE UNIT SUITE. ``_flatoracle.SelectOracle``
loads the committed KLayout 0.30.9 fixture and replays it; this class
SUBCLASSES it and adds only the cost. Split 2026-09-04 on a user
directive, so a correctness check is no longer hostage to a performance
gate. Each importing module supplies its command, variant rows, and
literal S8 measurement. The helper never reads the campaign work
directory or a dataset.
"""

import os
import sys
import time

import _devicecost


# Four dirnames up from this file is ``davinci/testing``: the helpers it
# borrows are the unit suite's own, and both now live inside the repo.
TESTING = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
UNIT = os.path.join(TESTING, "unit")
if not os.path.isdir(UNIT):
    raise RuntimeError("unit-suite helpers not found at " + UNIT)
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _cmdselects as cs                                      # noqa: E402
from _flatoracle import SelectOracle                           # noqa: E402


def _peak_gb():
    """Return this process's peak resident set in GiB.

    Returns
    -------
    float
        Linux ``ru_maxrss`` converted from KiB to GiB.
    """
    return _devicecost.peak_gb()


class CommandCheck(SelectOracle):
    """One command's committed oracle and scaled S8 guard.

    The oracle half -- ``replay``, ``ids``, ``assert_matrix`` and
    ``assert_answer`` -- is the unit suite's
    ``_flatoracle.SelectOracle`` and is inherited, not copied.
    """

    __slots__ = ("source", "source_rows", "source_seconds",
                 "source_peak_gb", "time_budget_s", "memory_budget_gb")

    def __init__(self, command, variants, source, source_rows,
                 source_seconds, source_peak_gb, time_budget_s=2.0,
                 memory_budget_gb=0.5):
        """Load one command's immutable fixture and calibration.

        Parameters
        ----------
        command : str
            Public ``Layer`` method name.
        variants : tuple of int
            MATRIX rows owned by the command.
        source : str
            Human-readable citation of the S8 measurement.
        source_rows : int
            Rows processed by that measurement.
        source_seconds, source_peak_gb : float
            Measured Davinci wall and process peak.
        time_budget_s, memory_budget_gb : float, optional
            Small-case bounds, including their noise floors.
        """
        super().__init__(command, variants)
        self.source = source
        self.source_rows = int(source_rows)
        self.source_seconds = float(source_seconds)
        self.source_peak_gb = float(source_peak_gb)
        self.time_budget_s = float(time_budget_s)
        self.memory_budget_gb = float(memory_budget_gb)

    def _perf_pairs(self):
        """Choose the largest stored call for every owned variant.

        Returns
        -------
        list of tuple
            One ``(case, answer)`` per variant, in MATRIX order.
        """
        def rows(pair):
            case, _ = pair
            return cs.live(case) + cs.live(case, "arg")

        chosen = {}
        for pair in self.answers:
            var = int(pair[1]["var"])
            if var not in chosen or rows(pair) > rows(chosen[var]):
                chosen[var] = pair
        return [chosen[var] for var in self.variants]

    def _call(self, pair, paths):
        """Run one command without timing fixture construction.

        Parameters
        ----------
        pair : tuple
            ``(case, answer)`` selected for the performance check.
        paths : dict
            Generated fixture layouts.

        Returns
        -------
        tuple
            Result layer and live input-row count.
        """
        case, answer = pair
        subject, argument = cs.operands(paths, case)
        call = getattr(subject, self.command)
        if self.command in cs.RELATIONS:
            got = call(argument, *answer["args"])
        else:
            got = call(*answer["args"])
        return got, cs.live(case) + cs.live(case, "arg")

    def _assert_performance_pair(self, pair, paths):
        """Bound one variant call using the command's S8 measurement.

        Parameters
        ----------
        pair : tuple
            Largest committed call for one owned variant.
        paths : dict
            Generated fixture layouts.

        Returns
        -------
        None
            Correctness, wall, RSS, and >=2x scaling are asserted.
        """
        before = _peak_gb()
        started = time.perf_counter()
        got, rows = self._call(pair, paths)
        _devicecost.sync()
        elapsed = time.perf_counter() - started
        grew = max(0.0, _peak_gb() - before)
        scaled_s = self.source_seconds * rows / self.source_rows
        scaled_gb = self.source_peak_gb * rows / self.source_rows
        assert self.time_budget_s >= max(0.25, 2.0 * scaled_s)
        assert self.memory_budget_gb >= max(0.25, 2.0 * scaled_gb)
        assert cs.boxes(got) == pair[1]["bboxes"]
        assert len(got.index_ref) == int(got.size)
        assert elapsed <= _devicecost.budget(self.time_budget_s, elapsed, f"{self.command} VAR {pair[1]['var']} wall s"), (
            f"{self.command} VAR {pair[1]['var']}: {elapsed:.3f}s > "
            f"{self.time_budget_s:.3f}s; source={self.source}")
        assert grew <= _devicecost.budget(self.memory_budget_gb, grew, f"{self.command} VAR {pair[1]['var']} peak GiB"), (
            f"{self.command} VAR {pair[1]['var']}: {grew:.3f}GiB > "
            f"{self.memory_budget_gb:.3f}GiB; source={self.source}")

    def assert_performance(self, paths):
        """Apply a scaled wall/RSS guard to every owned variant.

        Parameters
        ----------
        paths : dict
            Generated fixture layouts.

        Returns
        -------
        None
            One representative call per MATRIX row is bounded.
        """
        for pair in self._perf_pairs():
            self._assert_performance_pair(pair, paths)
