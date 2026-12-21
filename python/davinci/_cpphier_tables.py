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
"""The hierarchy tables the C++ route's deep engine reads.

WHAT IS HERE. The columns the compiled hierarchical indexes take
(``davinci._kernel.HierTwoLayer``, ``HierMergeAudit``, ``HierMerge``, the
deep resolve and the cover route): per variant its cell and orientation
code (:func:`variant_codes`), the placement columns of a layout whose
placements the indexes take (:func:`placement_columns`), the one shared
placement table of a layout (:func:`placement_table`), a layer's rows in
their cells (:func:`driver_rows`), and the hierarchy's acceptance
(:func:`level_check`). Every column is a contiguous int64 numpy array, as
the C++ passes read them, so a pass views it rather than copying.

Nothing here computes geometry: it reads the layout's tables, through the
compiled column helpers (``p7_*``).
"""
from __future__ import annotations

import weakref

import numpy as np

from davinci.layer import Layer

__all__ = ["driver_rows", "layer_kind", "level_check", "placement_columns",
           "placement_table", "variant_codes"]

#: layout -> (the placement tables' sizes, :func:`placement_columns`'s answer),
#: weakly: one answer per layout while its placement tables keep their sizes.
_HIERARCHIES = weakref.WeakKeyDictionary()

#: id(layout) -> a weak reference to the layout's placement table: every
#: index of the layout shares one table (the indexes hold it; this does not).
_PLACEMENT_TABLES = {}


def layer_kind(layer):
    """How the indexes read a layer: deep rows, flat rows, or not at all.

    Parameters
    ----------
    layer : object
        A command operand.

    Returns
    -------
    str or None
        ``"deep"`` for a registered, owning polygon layer whose rows sit
        in their cells' frames -- a read, or rows a deep command
        generated (a flat DESIGN's reads too: its top holds everything);
        ``"flat"`` for one whose rows a command generated flat, which the
        indexes read as rows of the top cell; None for anything with
        properties, nets, raw state, or that is not such a layer.
    """
    from davinci import flatness

    if type(layer) is not Layer or layer._lay_type != "polygon":
        return None
    if layer._layout is None or layer._lay_id is None \
            or layer._ref_base_id is not None or layer._index_ref is not None:
        return None
    if layer._props is not None or layer._net is not None or layer._raw:
        return None
    return "flat" if flatness._generated(layer) else "deep"


def variant_codes(core):
    """Per variant: its cell, its orientation code, and whether it is plain.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.

    Returns
    -------
    tuple of numpy.ndarray
        ``(cell, code, ortho, identity)``: code = rotation + 4 * mirror;
        ``ortho`` = unmagnified and a multiple of 90 degrees;
        ``identity`` = code 0 and unmagnified.
    """
    from davinci import _kernel

    columns = _kernel.p7_variants(core.cell_trans_columns(), int(core.cell_count))
    return columns["cell"], columns["code"], columns["ortho"], columns["identity"]


def placement_columns(core, codes, *, owned=False):
    """The placement columns the indexes take, or None when they cannot.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    codes : tuple of numpy.ndarray
        :func:`variant_codes` of the layout.

    Returns
    -------
    dict or None
        The indexes' ``hier`` argument; None when a placement is magnified
        or non-orthogonal, or sits in a variant frame, or the layout names
        no top. The same dict for every call on one layout while its
        placement tables keep their sizes (:data:`_HIERARCHIES`): callers
        read it, never change it.

    Notes
    -----
    40 B a placement record, held once for the layout's life.
    """
    from davinci import _kernel
    from davinci._core import Layout as CoreLayout

    tops = getattr(core, "chosen_top_cells", None)
    if not tops:
        return None
    native = type(core) is CoreLayout
    inst = core._design_column_tokens("instances") if native else core.instance_columns()
    arr = core._design_column_tokens("arrays") if native else core.array_instance_columns()
    sizes = (len(inst["x"]), len(arr["x"]), tuple(tops))
    try:
        cached = _HIERARCHIES.get(core)
    except TypeError:  # a stand-in layout that takes no weak reference
        return _build_placement_columns(core, codes, tops, inst, arr)
    if cached is None or cached[0] != sizes:
        columns = _build_placement_columns(core, codes, tops, inst, arr, owned=native)
        cached = (sizes, _kernel.frame_index_handle(columns) if native and columns is not None else columns)
        _HIERARCHIES[core] = cached
    columns = cached[1]
    return columns.fields(owned) if native and columns is not None else columns


def _host_word(column):
    """Admit a hierarchy field from an external table.

    Returns
    -------
    numpy.ndarray
        The contiguous int64 field.
    """
    return np.ascontiguousarray(column, dtype=np.int64)


def _build_placement_columns(core, codes, tops, inst, arr, *, owned=False):
    """:func:`placement_columns`'s answer, built.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    codes : tuple of numpy.ndarray
        :func:`variant_codes` of the layout.
    tops : sequence of int
        The layout's chosen top cells.
    inst, arr : dict
        Its SREF and AREF tables (``instance_columns``,
        ``array_instance_columns``).

    Returns
    -------
    dict or None
        As :func:`placement_columns`.
    """
    from davinci import _kernel

    cell, code, ortho, ident = codes
    word = _kernel.frame_index_word if owned else _host_word
    out = {"cell_count": int(core.cell_count), "tops": word(list(tops))}
    for prefix, table in (("s", inst), ("a", arr)):  # loop-ok: two placement tables
        ref = word(table["ref_cell_trans_id"])
        parent = word(table["parent_cell_trans_id"])
        if not (_kernel.hier_all_through(ortho, ref, 1) and _kernel.hier_all_through(ident, parent, 1)):
            return None
        out[prefix + "_parent"] = _kernel.p7_take(cell, parent, _native=owned)
        out[prefix + "_child"] = _kernel.p7_take(cell, ref, _native=owned)
        out[prefix + "_code"] = _kernel.p7_take(code, ref, _native=owned)
        out[prefix + "_x"] = word(table["x"])
        out[prefix + "_y"] = word(table["y"])
    for key, name in (("a_cols", "columns"), ("a_rows", "rows"),
                      ("a_cx", "col_step_x"), ("a_cy", "col_step_y"),
                      ("a_rx", "row_step_x"), ("a_ry", "row_step_y")):  # loop-ok: fixed columns
        out[key] = word(arr[name])
    return out


def placement_table(core, placements):
    """The layout's shared placement table, built on first use.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    placements : dict
        Its placement columns (:func:`placement_columns`).

    Returns
    -------
    davinci._kernel.PlacementTable
        The table every index of the layout takes (72 B a placement, held
        once while any index holds it).

    Notes
    -----
    Keyed by the layout's identity: a table alive is held by an index, which
    a read of the layout owns, so the layout -- and its id -- are alive too.
    The index still checks the table's counts against the placements.
    """
    from davinci import _kernel

    key = id(core)
    ref = _PLACEMENT_TABLES.get(key)
    table = None if ref is None else ref()
    if table is None:
        table = _kernel.PlacementTable(placements)

        def forget(dead, key=key):
            """Drop the entry of a table that is gone.

            Parameters
            ----------
            dead : weakref.ref
                The dead reference; the entry goes only when it is still this one.
            key : int
                The layout's id.
            """
            if _PLACEMENT_TABLES.get(key) is dead:
                del _PLACEMENT_TABLES[key]

        _PLACEMENT_TABLES[key] = weakref.ref(table, forget)
    return table


def driver_rows(layer, kind, codes, top):
    """A layer's rows as the indexes take them, or None.

    Parameters
    ----------
    layer : Layer
        A polygon layer :func:`layer_kind` takes.
    kind : str
        ``"deep"`` or ``"flat"``.
    codes : tuple of numpy.ndarray
        :func:`variant_codes` of the layout.
    top : int
        The top cell, which owns flat rows.

    Returns
    -------
    dict or None
        ``x``, ``y`` (the run width), ``sizes`` and ``cell`` per row;
        None when a deep row sits in a variant frame.
    """
    from davinci import _kernel

    cell, _code, _ortho, ident = codes
    sizes = np.ascontiguousarray(layer.sizes, dtype=np.int64)
    if kind == "flat":
        owner = _kernel.p7_constant(sizes.shape[0], top)
    else:
        variant = np.ascontiguousarray(layer.polygon_array.cell_trans_id, dtype=np.int64)
        if not _kernel.hier_all_through(ident, variant, 1):
            return None
        owner = _kernel.p7_take(cell, variant)
    return {"x": np.asarray(layer.x), "y": np.asarray(layer.y), "sizes": sizes, "cell": owner}


def level_check(core):
    """Refuse a hierarchy the engine does not take, before an index is built.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.

    Raises
    ------
    RuntimeError
        A hierarchy 300 levels deep or deeper, a cycle, or no settled top.

    Notes
    -----
    ONE ACCEPTANCE FOR EVERY COMMAND. The indexes' own guard is a stack
    bound (1024 levels, ``index.hpp kMaxDepth``), deeper than the flatten
    plan's 300-level limit. Without this a layout between the two would
    answer the deep commands and raise on every other one, so whether it is
    accepted would depend on which rules ran. The compiled check
    (``p7_level_check``) asks the flatten plan's question first: one
    fixpoint over the placement edges, one sweep a level of real depth.
    """
    from davinci import _kernel

    chosen = getattr(core, "chosen_top_cells", None)
    if hasattr(core, "_design_column_tokens"):
        _kernel.p7_level_check({"cell": core._variant_cells(_native=True)}, int(core.cell_count),
                               core._design_column_tokens("edges"), 0 if not chosen else len(chosen))
    else:
        _kernel.p7_level_check(core.cell_trans_columns(), int(core.cell_count),
                               core.variant_edges(), 0 if not chosen else len(chosen))
