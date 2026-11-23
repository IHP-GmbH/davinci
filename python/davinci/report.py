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
"""The run's declared report.

``report(path, layout)`` names where results are written, and every
later output writes into whichever report was declared last.
It is a STATEMENT rather than an argument threaded through every check,
which is the shape KLayout's decks already expect.

Lives at the top of the package because it is neither compute nor
hierarchy: it belongs to the run, not to a kernel. It used to sit in
``drc/__init__``, alongside a lazy submodule loader for a package that
no longer exists.

THE NATIVE FACTORY IS REACHED THROUGH ``davinci._core``, NEVER THROUGH
``davinci``. The package exports a ``report`` cyfunction, and THIS
MODULE is also called ``davinci.report`` -- so importing it rebinds
``davinci.report`` from the function to this module, and a
``_davinci.report(...)`` here resolves to the module and raises
``TypeError: 'module' object is not callable``. It always did; nothing
called it. Going straight to ``_core`` cannot be shadowed.
"""

_current_report = None


def report(path, layout, description=None, threads=0):
    """Declare the run's report against a layout.

    Parameters
    ----------
    path : str
        Where the report is written.
    layout : Layout
        The layout it describes. A wrapper or the core object; both
        work.
    description : str, optional
        Report title.
    threads : int, optional
        Hard cap for the adaptive LYRDB formatter. Zero uses the CPUs
        available to this process, bounded by the OpenMP runtime cap.

    Returns
    -------
    Report
        The declared report, also stored as the current one.

    Notes
    -----
    Wraps the native parallel hierarchical writer. A later output
    writes into whichever report was declared last, which is why
    declaring one is a statement rather than an argument threaded
    through every check.

    Imported from ``davinci._core`` rather than ``davinci`` -- see the
    module docstring; the package attribute of this name is this
    module.
    """
    global _current_report
    from davinci._core import Report

    core = getattr(layout, "core", layout)
    declared = Report(path, core, title=description, threads=threads)
    _current_report = declared
    return declared


def current():
    """The report this run is writing to.

    Returns
    -------
    Report or None
        The last report declared by :func:`davinci.report.report`, or None.
    """
    return _current_report
