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
"""Memory the C++ route holds for a read's life, released past a byte budget.

WHY. A deck keeps its reads for the whole run, and what the route builds for
a read lived as long as the read. On basilisk (deep, 8.4 M placements) the
IHP offgrid table climbed by every structure kept that way and never came
back.

THE PLACEMENT INDEX of a merge audit (``davinci._cpphier``) holds every
placement record of the layout -- about 110 B a record, 1.2 GB on that chip
-- and the audit lives as long as its read: kept per audited layer, the
offgrid table climbed 1.2 GB at every via, pin and resistor layer (21.4 GB
peak). At most :data:`INDEX_BUDGET` bytes of indexes stay built beside the
one used last; a released index is built again by its next query, in the
audit's own index time. A per-row filter (``ongrid``, the area and aspect
windows, ``with_angle``) never queries it.

THE MERGED REGION of a read the route adopted is built by its first routed
command that needs it. On that chip the offgrid table asks each drawn layer
one rule, yet the regions of Activ, GatPoly, Cont, Metal1 and pSD stayed:
+1.1, +2.5, +0.9, +1.5 and +1.8 GB that no later rule read. Every read region
built is recorded here, newest last; a routed command that reads a held one
marks it newest again. When a region is built, the least recently used
others are released until they hold at most :data:`READ_REGION_BUDGET`
bytes; the newest always stays. A released read builds its region again on
its next routed command, from the same stored rows through the same merge.

A FORGOTTEN READ'S REGION GOES AT ONCE, whatever the budget. ``forget()``
keeps an adopted read usable, but a deck forgets a read when its table is
done with it, and the budget kept up to 2 GiB of such regions beside the
next large read's merge: on basilisk's density table the Activ and GatPoly
reads' regions were held through Metal1's read merge, the table's peak. A
forgotten read is released as soon as nothing else holds its region -- at
its ``forget()``, or, when an answer still holds it then (a parted union
holds its operands), at the next ``forget()`` of any layer or before the
next read region is built. The release is the budget's own, so a read used
again after its ``forget()`` builds its region again, alike, and is a live
read from then on. Never released:

- a region something else holds too -- an answer that IS the read's region
  (a boolean with an empty operand hands its operand back), a hierarchical
  view, a command still running: dropping the read's reference would free
  nothing, and the rebuild would hold a second copy;
- a read whose merged rows something NAMES: a ``merged()`` view, or a live
  reference (a selection) into the owner its selections read (``_mview``,
  whose registry id each reference claims). A rebuilt region is a new
  object, so a reference taken before and one taken after would name two
  owners of the same rows, and a relation that excludes a row as its own
  partner would no longer recognise it. Once every such reference is gone
  the owner goes with the region (and hands its claim back to the store),
  and so does the store's builder of the owner's rows, which holds the
  region until the owner's id is first resolved -- never, for a selection
  that only counts and filters rows (``_owner_chain_references``).

A READ'S REGION BUILT FOR AN ARGUMENT READER (an audited read that answers
its own commands from its stored rows, ``davinci._cppmeets.
unkept_read_region``) is not the read's: the read stays without one. It is
LENT here, under the same budget and in the same recency order, so the next
reader of that read takes the same region instead of merging it again. On
greyhound_09 the gatpoly table's Gat.a1 and Gat.a2 each merged Activ (2.0 M
polygons, 17.3 M vertices, about 0.4 GB) for their ``inside_part``. A lent
region is released like a held one -- least recently used first, past the
budget -- and every lent region at once by :func:`release_lent_regions`
(a deck's table runner, at the end of a table); the read's own commands
adopt it as their region (:func:`take_lent_region`) instead of building a
second one.

Memory held here: one entry an index or a read region (a weak reference,
and an int for a region), a lent region itself, and an int per forgotten
read still held.
"""
from __future__ import annotations

import collections
import sys
import weakref

__all__ = ["HIER_MERGE_MEMO_BUDGET", "INDEX_BUDGET", "READ_REGION_BUDGET", "held_bytes", "index_used",
           "lend_region", "lent_region", "read_forgotten", "region_built",
           "region_bytes", "region_read", "release_forgotten",
           "release_lent_regions", "set_index_release_enabled",
           "set_region_lending_enabled", "set_region_release_enabled",
           "take_lent_region"]

#: Bytes of audit placement indexes kept built at once, beyond the one used
#: last (which always stays).
INDEX_BUDGET = 1 << 30

#: Release indexes past :data:`INDEX_BUDGET` (False: every audit keeps its
#: index for its read's life -- the A/B switch).
_RELEASE_INDEXES = [True]

#: id(audit) -> a weak reference to it, for every audit whose index is
#: built: the least recently used first.
_BUILT_INDEXES = collections.OrderedDict()

#: Bytes of read regions kept beside the newest one, which always stays.
#: Above the largest single read of a large digital chip (basilisk's Metal1:
#: 97.7 M vertices, about 1.6 GB), so a command between two such reads does
#: not release the one it read just before.
READ_REGION_BUDGET = 2 << 30

#: Bytes the hierarchical read merge's search memos may hold while a merge
#: is built (the constellations searched and the descents under a window;
#: past it they stop growing and the search repeats work). A quarter of
#: :data:`INDEX_BUDGET`: they live only during the build, beside the index.
HIER_MERGE_MEMO_BUDGET = INDEX_BUDGET // 4

#: Release read regions past :data:`READ_REGION_BUDGET` (False: every read
#: keeps its region for its life -- the A/B switch).
_RELEASE_REGIONS = [True]

#: Lend a read's region built for an argument reader to the next one (False:
#: each reader builds its own and drops it -- the A/B switch).
_LEND_REGIONS = [True]

#: id(read) -> (a weak reference to the read, its region's bytes, the lent
#: region or None), least recently used first. None: the region is the
#: read's own ``_handle``.
_HELD_REGIONS = collections.OrderedDict()

#: The keys of :data:`_HELD_REGIONS` whose read was forgotten and whose
#: region something else still held then: released at the first chance
#: (:func:`release_forgotten`).
_FORGOTTEN = set()

#: Release a forgotten read's region at once (False: it waits for the
#: budget like any other -- the A/B switch).
_RELEASE_FORGOTTEN = [True]


class _SlotHolder:
    """One slot, held by nothing else: the baseline of :func:`_slot_references`."""

    __slots__ = ("value",)

    def __init__(self):
        """Hold a fresh object no one else refers to.

        Returns
        -------
        None
            Nothing; ``value`` is the object.
        """
        self.value = object()


def _slot_references(owner, name):
    """How many references the interpreter counts to a slot's value.

    Parameters
    ----------
    owner : object
        The object holding the slot.
    name : str
        The slot.

    Returns
    -------
    int
        ``sys.getrefcount`` of the value, read through a local name. The
        count a value held by its slot alone gives depends on the
        interpreter (3.14 borrows some references it used to count), so it
        is measured once, through this same function, on a
        :class:`_SlotHolder`.
    """
    value = object.__getattribute__(owner, name)
    return sys.getrefcount(value)


#: The count :func:`_slot_references` gives a value its slot alone holds.
_SOLE_REFERENCES = _slot_references(_SlotHolder(), "value")


def set_index_release_enabled(flag):
    """Switch the release of audit indexes past the budget on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        False: every audit keeps its placement index for its read's life,
        as before :data:`INDEX_BUDGET`; the answers are the same either way.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _RELEASE_INDEXES[0]
    _RELEASE_INDEXES[0] = bool(flag)
    return was


def index_used(audit):
    """Mark an audit's index as used last, and release the others past the budget.

    Parameters
    ----------
    audit : davinci._cpphier._Audit
        An audit whose index is (or is about to be) built.

    Returns
    -------
    None
        Nothing; the least recently used indexes are released until the
        others hold at most :data:`INDEX_BUDGET` bytes. ``audit``'s own
        stays, so a query never waits on its own rebuild twice.

    Notes
    -----
    O(audits with a built index): one byte count each. An index a query on
    another thread still reads is not freed (the audit says so) and keeps
    its place.
    """
    key = id(audit)
    _BUILT_INDEXES.pop(key, None)
    if not _RELEASE_INDEXES[0]:
        _BUILT_INDEXES[key] = weakref.ref(audit)
        return
    held = 0
    for other_key, ref in reversed(list(_BUILT_INDEXES.items())):  # loop-ok: audits, newest first
        other = ref()
        if other is None or not other._impl.index_held:
            del _BUILT_INDEXES[other_key]
            continue
        size = other._impl.index_bytes()
        if held + size > INDEX_BUDGET and other._impl.release_index():
            del _BUILT_INDEXES[other_key]
            continue
        held += size
    _BUILT_INDEXES[key] = weakref.ref(audit)


def set_region_release_enabled(flag):
    """Switch the release of read regions past the budget on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        False: every read keeps its merged region for its life, as before
        :data:`READ_REGION_BUDGET`; the answers are the same either way.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _RELEASE_REGIONS[0]
    _RELEASE_REGIONS[0] = bool(flag)
    return was


def region_bytes(region):
    """The memory a merged region holds, estimated from its counts.

    Parameters
    ----------
    region : davinci._kernel.Region
        A region.

    Returns
    -------
    int
        16 B a vertex (two int64 coordinates) and 64 B a polygon (its path's
        header, its heap block and the per-path index columns). O(polygons).
    """
    return 16 * int(region.vertex_count()) + 64 * int(region.count())


def held_bytes():
    """The bytes of the read regions recorded as held.

    Returns
    -------
    int
        The sum over the live entries, the newest included.
    """
    return sum(entry[1] for entry in _HELD_REGIONS.values() if entry[0]() is not None)  # loop-ok: reads


def region_read(layer):
    """Mark a read's held region as used last.

    Parameters
    ----------
    layer : CppLayer
        Any route layer whose region a command just read; only a recorded
        read moves. O(1).
    """
    entry = _HELD_REGIONS.get(id(layer))
    if entry is not None and entry[0]() is layer:
        _HELD_REGIONS.move_to_end(id(layer))
        _FORGOTTEN.discard(id(layer))  # read again: a live read


def read_forgotten(layer):
    """Release a forgotten read's region now, or as soon as nothing else holds it.

    Parameters
    ----------
    layer : CppLayer
        An adopted layout read whose ``forget()`` was just called; one with
        no recorded region is left as it is. O(forgotten reads held).

    Notes
    -----
    The read stays usable (``forget()`` keeps an adopted read): a command
    that reads it again builds the region again, as after a budget release.
    """
    key = id(layer)
    entry = _HELD_REGIONS.get(key)
    if entry is not None and entry[0]() is layer and _RELEASE_FORGOTTEN[0]:
        _FORGOTTEN.add(key)
    release_forgotten()


def release_forgotten():
    """Release every forgotten read's region that nothing else holds any more.

    Returns
    -------
    None
        Nothing; each region :func:`_release_region` accepts goes, with its
        entry. One it refuses (held or named elsewhere) is asked again at the
        next call. O(forgotten reads held), nothing when there are none.
    """
    if not _FORGOTTEN or not _RELEASE_REGIONS[0]:
        return
    for key in list(_FORGOTTEN):  # loop-ok: forgotten reads
        entry = _HELD_REGIONS.get(key)
        layer = None if entry is None else entry[0]()
        if layer is None:
            _FORGOTTEN.discard(key)
            if entry is not None:
                del _HELD_REGIONS[key]
            continue
        if _release_region(layer):
            _FORGOTTEN.discard(key)
            del _HELD_REGIONS[key]


def region_built(layer):
    """Record a read's region just built, and release the others past the budget.

    Parameters
    ----------
    layer : CppLayer
        An adopted layout read whose ``_handle`` is the merged region just
        built from its stored rows (or adopted from a lent one).

    Notes
    -----
    O(recorded reads): one size each, taken once at the build. The release
    goes least recently used first, skipping what :func:`_release_region`
    refuses; the region just built is never released.
    """
    key = id(layer)
    _HELD_REGIONS.pop(key, None)
    _FORGOTTEN.discard(key)  # built again: a live read
    _release_past_budget()
    _HELD_REGIONS[key] = (weakref.ref(layer), region_bytes(object.__getattribute__(layer, "_handle")), None)


def _release_past_budget():
    """Release recorded regions, least recently used first, until the rest fit the budget.

    Returns
    -------
    None
        Nothing; walking newest first, a region that would take the total
        past :data:`READ_REGION_BUDGET` is released -- a lent one by
        dropping it, a read's own through :func:`_release_region`, which
        may refuse (it then counts). Entries of dead reads go. Run BEFORE
        the newest is recorded, which so always stays. O(recorded reads).
    """
    if not _RELEASE_REGIONS[0]:
        return
    held = 0
    for other_key, (ref, other_size, lent) in reversed(list(_HELD_REGIONS.items())):  # loop-ok: reads, newest first
        other = ref()
        if other is None:
            del _HELD_REGIONS[other_key]
            continue
        if held + other_size > READ_REGION_BUDGET and (lent is not None or _release_region(other)):
            del _HELD_REGIONS[other_key]
            continue
        held += other_size


def set_region_lending_enabled(flag):
    """Switch the lending of a read's region to its next argument reader on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        False: every argument reader builds the read's region and drops
        it, and the regions lent so far are released now; the answers are
        the same either way.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _LEND_REGIONS[0]
    _LEND_REGIONS[0] = bool(flag)
    if not flag:
        release_lent_regions()
    return was


def _forget_dead(key):
    """A weak-reference callback that drops a dead read's lent region.

    Parameters
    ----------
    key : int
        The read's id, its key in :data:`_HELD_REGIONS`.

    Returns
    -------
    callable
        ``callback(ref)``: drops the entry when it is still this reference's
        (an id is reused once its object is gone, so a newer read's entry
        under the same key stays).
    """
    def callback(ref):
        """Drop the entry under ``key`` when ``ref`` is still its reference.

        Parameters
        ----------
        ref : weakref.ref
            The dead read's reference.

        Returns
        -------
        None
            Nothing. O(1).
        """
        entry = _HELD_REGIONS.get(key)
        if entry is not None and entry[0] is ref:
            del _HELD_REGIONS[key]

    return callback


def lend_region(layer, region):
    """Record a read's region built for an argument reader, for the next one.

    Parameters
    ----------
    layer : CppLayer
        The audited read, which holds no region of its own.
    region : davinci._kernel.Region
        Its merged region, just built for a reader.

    Returns
    -------
    None
        Nothing; the region is recorded as the newest, after the others
        are released past the budget. With lending off, nothing is kept.
        O(recorded reads).
    """
    if not _LEND_REGIONS[0]:
        return
    key = id(layer)
    _HELD_REGIONS.pop(key, None)
    _FORGOTTEN.discard(key)  # read again: a live read
    _release_past_budget()
    _HELD_REGIONS[key] = (weakref.ref(layer, _forget_dead(key)), region_bytes(region), region)


def lent_region(layer, touch=True):
    """The region lent for a read, or None.

    Parameters
    ----------
    layer : CppLayer
        Any route layer.
    touch : bool
        Mark it used last (a reader takes it); False only looks.

    Returns
    -------
    davinci._kernel.Region or None
        The same region object an earlier reader of ``layer`` was handed,
        while it is lent. O(1).
    """
    entry = _HELD_REGIONS.get(id(layer))
    if entry is None or entry[2] is None or entry[0]() is not layer:
        return None
    if touch:
        _HELD_REGIONS.move_to_end(id(layer))
    return entry[2]


def take_lent_region(layer):
    """Hand a read the region lent for it, to hold as its own, or None.

    Parameters
    ----------
    layer : CppLayer
        A read about to build its own region.

    Returns
    -------
    davinci._kernel.Region or None
        The lent region, no longer recorded as lent: the caller stores it
        as the read's ``_handle`` and records it with :func:`region_built`,
        so the read holds the one region its readers had (never a second
        merge of the same rows). O(1).
    """
    region = lent_region(layer, touch=False)
    if region is not None:
        del _HELD_REGIONS[id(layer)]
    return region


def release_lent_regions():
    """Release every lent region (the end of a deck table).

    Returns
    -------
    int
        The bytes released (by the regions' own estimate,
        :func:`region_bytes`); a region an answer still holds stays with
        that answer. O(recorded reads).
    """
    released = 0
    for key, (_ref, size, lent) in list(_HELD_REGIONS.items()):  # loop-ok: reads
        if lent is not None:
            del _HELD_REGIONS[key]
            released += size
    return released


def _release_region(layer):
    """Drop a read's merged region, when nothing but the read holds it.

    Parameters
    ----------
    layer : CppLayer
        A recorded read.

    Returns
    -------
    bool
        True when the region was dropped (or is gone already); False when
        something else holds it or names its rows (see the module notes).
    """
    get = object.__getattribute__
    if not get(layer, "_valid"):
        return True
    if get(layer, "_handle") is None:
        return True
    if get(layer, "_mhandle") is not None or not _owner_unnamed(layer):
        return False
    chain = _owner_chain_references(layer, get(layer, "_handle"))
    if chain is None:
        return False  # someone holds an owner itself
    if _slot_references(layer, "_handle") > _SOLE_REFERENCES + chain:
        return False
    # the owner goes first: its finaliser hands its claim back to the store,
    # and with the id's last claim the store drops the builder
    object.__setattr__(layer, "_mview", None)
    object.__setattr__(layer, "_handle", None)
    object.__setattr__(layer, "_rings", None)
    return True


def _owner_unnamed(layer):
    """Whether a read keeps no merged-view owner, or one no reference names.

    Parameters
    ----------
    layer : CppLayer
        A recorded read.

    Returns
    -------
    bool
        True with no ``_mview``, or with a route owner -- one a selection
        was born over, or a ``merged()`` view -- whose registry id no layer
        but the owner itself claims, and whose own owner (a view keeps the
        one its selections name) is unnamed too: every reference into
        those rows is gone, so a rebuilt region's owner names nothing older.
        Whether anything holds the owner OBJECT is the caller's refcount.
    """
    from davinci.cpproute import CppLayer, _set_slot

    owner = _set_slot(layer, "_mview")
    if owner is None:
        return True
    if not isinstance(owner, CppLayer):
        return False
    lay_id = _set_slot(owner, "_lay_id")
    if lay_id is not None and owner._layout.store.claims(lay_id) > 1:
        return False
    return owner is layer or _owner_unnamed(owner)


def _owner_chain_references(layer, region):
    """The references to a read's region that go with its merged-view owners.

    Parameters
    ----------
    layer : CppLayer
        A recorded read whose owners :func:`_owner_unnamed` accepts.
    region : davinci._kernel.Region
        Its merged region.

    Returns
    -------
    int or None
        How many references to ``region`` the owner chain holds -- each
        owner's handle that is the region, and the store's builder of an
        owner whose reserved id was never built -- or None when an owner is
        held by anything but the link before it (its ``_mview`` slot).

    Notes
    -----
    A BUILDER WAITS FOR ITS ID'S FIRST RESOLVE (``cpproute.reserve_owner``)
    and holds the owner's rows handle until then, or until the id's last
    claim goes. A selection that only counts and filters rows never resolves
    it: on OpenTestChip's offgrid table every read's ``area_ratio`` chain
    left such a builder, and the region was refused as held elsewhere. The
    owner claims its own id, and nothing else claims it (checked before), so
    the builder goes when the owner does. O(owners in the chain), at most
    two: a ``merged()`` view and the owner its selections name.

    Each owner's holders are counted BEFORE a local name here refers to it:
    a local is one more reference, which the count would read as a holder.
    """
    from davinci.cpproute import _set_slot

    count = 0
    link = layer
    while _set_slot(link, "_mview") is not None and _set_slot(link, "_mview") is not link \
            and _set_slot(link, "_mview") is not layer:
        if _slot_references(link, "_mview") > _SOLE_REFERENCES:
            return None
        link = _set_slot(link, "_mview")
        count += int(_set_slot(link, "_handle") is region) + int(_set_slot(link, "_mhandle") is region)
        lay_id = _set_slot(link, "_lay_id")
        if lay_id is not None and _set_slot(link, "_handle") is region \
                and object.__getattribute__(link, "_layout").store.is_reserved(lay_id):
            count += 1
    return count
