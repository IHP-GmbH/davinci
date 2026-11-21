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

import collections
import weakref

__all__ = ["PendingPart", "part_counts"]

#: Merged parts kept on their reads' audits beside the one used last hold at
#: most this fraction of the process's memory box (:func:`_part_budget`).
#: 1/64: a deck runs up to twelve table workers, each keeping its own reads'
#: parts, so together they keep at most 12/64 -- under a fifth -- of the box
#: in parts; at the GF180 deck's 10 GB box that is 160 MiB a worker, and the
#: largest part its comp table keeps (comp's crossing rows) is 6.6 MB.
PART_SHARE = 64
# id(audit) -> (weakref to the audit, the kept region's bytes), least recently used first.
_KEPT = collections.OrderedDict()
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
    if audit is None:
        return None
    region = getattr(audit, "part_region", None)
    if region is not None and id(audit) in _KEPT:
        _KEPT.move_to_end(id(audit))
    return region


def _part_budget():
    """Bytes of kept parts allowed in this process: its memory box over PART_SHARE.

    Returns
    -------
    int
        ``placement._memory_box_bytes() // PART_SHARE``: the tightest of the
        machine's memory, the cgroup's limit and ``settings.max_memory_gb``,
        read when a part is kept, so the run's own ceiling decides.
    """
    from davinci.placement import _memory_box_bytes

    return _memory_box_bytes() // PART_SHARE


def _keep_region(audit, region):
    """Keep ``region`` on ``audit``; release the least recently used others past :func:`_part_budget`.

    Parameters
    ----------
    audit : object or None
        A read's merge audit (nothing is kept without one).
    region : davinci._kernel.Region
        Its rows that go flat, projected and merged.
    """
    if audit is None:
        return
    from davinci._cppheld import region_bytes

    key = id(audit)

    def forget(ref, key=key):
        """Drop the record of an audit that is gone (only while it is still this one's).

        Parameters
        ----------
        ref : weakref.ref
            The dead reference.
        key : int
            The audit's id.
        """
        if _KEPT.get(key, (None,))[0] is ref:
            del _KEPT[key]

    audit.part_region = region
    _KEPT[key] = (weakref.ref(audit, forget), int(region_bytes(region)))
    _KEPT.move_to_end(key)
    total = sum(size for _, size in _KEPT.values())
    budget = _part_budget()
    while total > budget and len(_KEPT) > 1:
        _, (ref, size) = _KEPT.popitem(last=False)
        total -= size
        held = ref()
        if held is not None:
            held.part_region = None


class PendingPart:
    """The rows of a read that go flat, projected and merged on first read.

    Notes
    -----
    Built once and shared by every layer that holds it (a view and the
    answers that keep its part as it is). Until then it costs its row list:
    8 B per row that goes flat.
    """

    __slots__ = ("_like", "_base", "_rows", "_built", "_audit")

    def __init__(self, like, base, rows, audit=None):
        """A part not built yet.

        Parameters
        ----------
        like : Layer
            The layer whose key the part takes.
        base : Layer
            The product read.
        rows : numpy.ndarray
            int64 positions of its rows that go flat.
        audit : object, optional
            The read's merge audit, on which the merged region is kept for
            every later view of the read (ONE MERGE PER READ above); None
            keeps it on this part only.
        """
        self._like, self._base, self._rows, self._built = like, base, rows, None
        self._audit = audit

    def build(self):
        """The part: every occurrence of the rows placed flat and merged.

        Returns
        -------
        CppLayer
            The flat part, recorded as that projection of the read (so a
            join streams the read's own rows for it); the same object on
            every call.
        """
        if self._built is None:
            from davinci._cpphier import _note_projection
            from davinci.cpproute import CppLayer

            region = _kept_region(self._audit)
            if region is None:
                region = _projected_region(self._like, self._base, self._rows, why="crossing rows")
                _COUNTS["merged"] += 1
                _keep_region(self._audit, region)
            else:
                _COUNTS["reused"] += 1
            self._built = _note_projection(CppLayer.born("polygon", self._like, region),
                                           self._base, self._rows)
            self._like = self._base = self._rows = self._audit = None
        return self._built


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
    from davinci import _kernel, _flatlog
    from davinci.cpproute import _key, _sync_threads

    _sync_threads()
    if rows.size == 0:
        return _kernel.Region.empty(_key(like))
    ticket = _flatlog.start(like, why, stored_rows=int(rows.size), force_reason=why is not None) if log else None
    flat_sizes, x, y = _projected_rings(base, rows)
    region = _kernel.Region.from_spans(_key(like), x, y, flat_sizes, clockwise=True)
    _flatlog.finish(ticket, region)
    return region


def _projected_rings(base, rows):
    """Stored rows of a deep read, every occurrence placed flat, unmerged.

    Parameters
    ----------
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
    tuple of numpy.ndarray
        ``(sizes, x, y)``: one clockwise ring per occurrence, the read's
        own vertices moved by their placements (the read's width; holes
        stay the keyholes the read stored, landing where the file put
        them). 2 x the width per vertex, plus 8 B a ring.
    """
    from davinci import _kernel
    from davinci.cpproute import _host
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    get = object.__getattribute__
    owner = _host(get(base, "_polygon_array").cell_trans_id)
    table = {"x": _host(get(base, "_x")), "y": _host(get(base, "_y")),
             "starts": _host(get(base, "_offsets"))[:-1], "sizes": _host(get(base, "_sizes")),
             "cell": owner, "owner": owner}
    got = _kernel.p7_gather(table, rows)
    threads = int(settings.threads) if settings.threads is not None else 0
    return layout_tree(base._layout).project(got["x"], got["y"], got["starts"], got["sizes"],
                                             got["owner"], threads=threads, budget=_memory_box_bytes())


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
    from davinci import _flatlog
    from davinci.cpproute import region_of

    if view._hrows is None and view._hwhole is not None:
        return region_of(view._hwhole)
    rows = view._hier_rows()
    ticket = _flatlog.start(view, stored_rows=int(rows.size))
    region = _projected_region(view, view._hbase, rows, log=False)
    if view._hpart is not None:
        part = region_of(view._hpart)
        if not part.is_empty():
            region = part if region.is_empty() else region.join_apart(part)
    _flatlog.finish(ticket, region)
    return region
