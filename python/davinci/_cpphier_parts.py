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
"""The flat part of a hierarchical view, built when a command first reads it.

A view over an audited deep read (``davinci._cpphier.hier_view``) answers on
its clean rows in their cells and on the rest -- the rows that go flat --
through a flat merged region. Projecting and merging those rows is the cost of
the view, and some answers never read it: a boolean whose partner is empty
hands the view back as it is, and a select answered in the cells reads the
read's own rows. On caravel_180014fb's ``comp - ymtp_mk`` (the marker layer
empty) the projection was 0.37 s that nothing then read. So the view holds a
:class:`PendingPart` and builds it on its first read.

ONE MERGE PER READ. Every command makes a new view of its read
(``davinci._cpphier.hier_view``), and each view had its own pending part, so
the same rows were projected and merged once per command that read them: on
GF180 caravel_180014fb's comp table the part of comp (1,525 crossing rows,
413,574 points placed) was built eleven times, 0.48-1.00 s each, where 1.2.0
held one merged region of the read for the table. The merged REGION is now
kept on the read's audit (which lives exactly as long as the read) and every
view wraps it in a part of its own -- a view that forgets its part leaves
the others' alone, and nothing is set on the read, so no route decision
sees it. Kept regions are released past a share of the process's memory
box (:data:`PART_SHARE`), least recently used first; a released one is
merged again by its next reader.
"""

from __future__ import annotations

from davinci import _kernel

__all__ = ["PendingPart", "part_counts"]

#: Merged parts kept on their reads' audits beside the one used last hold at
#: most this fraction of the process's memory box (:func:`_part_budget`).
#: 1/64: a deck runs up to twelve table workers, each keeping its own reads'
#: parts, so together they keep at most 12/64 -- under a fifth -- of the box
#: in parts; at the GF180 deck's 10 GB box that is 160 MiB a worker, and the
#: largest part its comp table keeps (comp's crossing rows) is 6.6 MB.
PART_SHARE = 64
# The native book of the kept parts: id(audit) -> (weakref to the audit, the kept region's bytes),
# least recently used first.
_PARTS = _kernel._KeptParts()
# Parts merged and parts taken already merged from their read's audit, since load (tests).
_COUNTS = {"merged": 0, "reused": 0}


def part_counts():
    """How many flat parts were merged, and how many were taken already merged from their read's audit.

    Returns
    -------
    dict
        ``{"merged": int, "reused": int}`` since the module loaded. For tests.
    """
    return dict(_COUNTS)


def _kept_region(audit):
    """The merged region kept on ``audit``, marked used last.

    Parameters
    ----------
    audit : object or None
        A read's merge audit.

    Returns
    -------
    davinci._kernel.Region or None
        The region, or None when there is none (none built yet, released, or
        no audit).
    """
    return _PARTS.kept_region(audit)


def _part_budget():
    """Bytes of kept parts allowed in this process: its memory box over PART_SHARE.

    Returns
    -------
    int
        ``placement._memory_box_bytes() // PART_SHARE``: the tightest of the
        machine's memory, the cgroup's limit and ``settings.max_memory_gb``,
        read when a part is kept, so the run's own ceiling decides.
    """
    return _kernel._cache_memory_share(PART_SHARE)


def _keep_region(audit, region):
    """Keep ``region`` on ``audit``; release the least recently used others past :func:`_part_budget`.

    Parameters
    ----------
    audit : object or None
        A read's merge audit (nothing is kept without one).
    region : davinci._kernel.Region
        Its rows that go flat, projected and merged.

    Notes
    -----
    The release is one removal from the oldest end and the audit's own ``part_region`` setter, which
    may touch, keep or drop other parts. The next victim and whether more than one part is kept are
    read after it; the byte total is summed once and each removed size is subtracted from that
    running total (a part a setter evicts in the meantime is still counted in it).
    """
    _PARTS.keep_region(audit, region, _part_budget)


#: The rows of a read that go flat, projected and merged on first read (``_kernel.PendingPart``):
#: built once and shared by every layer that holds it, until then 8 B per row that goes flat.
PendingPart = _kernel.PendingPart


def _projected_region(like, base, rows, why=None, log=True):
    """Stored rows of a deep read, projected flat and merged.

    Parameters
    ----------
    like : Layer
        The layer whose key the region takes.
    base : Layer
        The product read.
    rows : numpy.ndarray
        int64 positions into it.
    why : str, optional
        Explicit reason for projecting this subset.
    log : bool, optional
        False when the caller logs the complete assembled view.

    Returns
    -------
    davinci._kernel.Region
        The merged flat region of those rows' every occurrence.
    """
    return _kernel._cache_projected_region(like, base, rows, why, log)


def _projected_rings(base, rows):
    """Stored rows of a deep read, every occurrence placed flat, unmerged.

    Parameters
    ----------
    base : Layer
        The product read.
    rows : numpy.ndarray
        int64 positions into it.

    Returns
    -------
    tuple of numpy.ndarray
        ``(sizes, x, y)``: one clockwise ring per occurrence, the read's
        own vertices moved by their placements (the read's width; holes
        stay the keyholes the read stored, landing where the file put
        them). 2 x the width per vertex, plus 8 B a ring.
    """
    return _kernel._cache_projected_rings(base, rows)


def _view_region(view):
    """Build and log a hierarchical subset's whole flat fallback.

    Parameters
    ----------
    view : HierCppLayer
        The kept rows and optional crossing part being read flat.

    Returns
    -------
    Region
        The whole read's shared region, or this subset's new region.
    """
    return _kernel._cache_view_region(view)
