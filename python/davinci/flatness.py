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
"""HOW FLAT A LAYER ALREADY IS, and what a command does about it.

    flatness_ratio  =  the rows a layer STORES
                       ------------------------------------
                       the rows its FLAT PROJECTION would hold

A design with no reuse stores what it draws, so its ratio is 1.0. A cell
of a thousand shapes placed a thousand times stores a thousand and
projects a million, so its ratio is 0.001. **The ratio is how close the
stored form already is to the flat one, which is exactly how expensive
flattening it would be** -- and neither operand needs a flatten to know.

THE ROUTER IS ONE COMPARISON on it. Strictly above
``settings.flat_ratio_force_flattening`` (default 0.9) the layer is
FLATTENED and the flat command runs on the flattened rows; at or below
it, a command that DECLARED a deep variant (``route(layer, deep=True)``)
runs it on the stored rows, and one that has none REFUSES. The deep
surface is growing command by command -- the scalar reductions, the
merge, the invariant row filters -- and each adopts the flag as its
deep form lands, so nothing ever silently takes a route that does not
exist for it. It replaces a gate that asked ``design_is_flat`` and so
refused a design that was 99% flat exactly as hard as one that was 0.1%
flat.

THE FAST PASSES ARE THE POINT, and which ones matter was measured rather
than guessed (a profile of the merge plan, 2026-09-02, layer 35/0, min
of seven):

* a layer whose layout is FLAT answers 1.0 from ``design_is_flat``'s two
  integer comparisons. On ``mpw0_flat/caravel_180014fb.oas`` the general
  path costs **126 ms** for an answer that is 1.0 by definition, and
  92 ms of that is a shoelace over 1.47 M rings computing an AREA
  the ratio never asks for;
* a layer that OWNS rows a command produced is flat by construction --
  it has no cells to be placed in;
* everything else builds the plan, which costs ~1 ms at 1,610 cells and
  depth 9, of which the levelization fixpoint is 0.3 ms. The plan was
  never the expensive half, and it is cached on the layer now anyway.

WHAT A REFERENCE ANSWERS. A reference names rows of an array its base
owns, so its rows sit in exactly the frames its base's rows do: the
variant behind reference row ``i`` is the variant behind base row
``index_ref[i]``. That is the whole rule, and it is why a reference
needs no separate machinery.
"""

from __future__ import annotations

import numpy as np

__all__ = ["as_flat", "can_flatten", "prefers_deep", "projection_totals",
           "ratio", "route"]

#: The kinds a two-edge check produces. A pair carries no variant -- its
#: two edges may come from different polygons and it can outlive both --
#: so its rows are the flat projection by construction, whoever holds
#: them: the count is the size, the ratio is 1.0, and no plan is built.
_EDGE_PAIR = ("edge_pair", "edge_pair_ref")


def _generated(layer) -> bool:
    """Whether this layer's rows are already the flat projection.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer to classify.

    Returns
    -------
    bool
        True when the rows own no place in a hierarchy.

    Notes
    -----
    THE REGISTRY FLAG, not the variant column. A generated polygon layer
    carries a full ``PolygonArray`` exactly like a read one, with its
    variant column zeroed; reading that zero as "the top cell" would be
    wrong on any layout whose cell 0 is not the top. A generated layer
    registers AT BIRTH with ``is_original=False``, and that is the only
    signal that means what it says.

    A REFERENCE ASKS ITS BASE, because a reference into generated rows
    is generated too.

    DEEP-GENERATED ROWS ARE GENERATED AND NOT FLAT. A deep command's
    output owns rows the command computed -- registered non-original
    like any other -- that still sit in their cells' own frames. The
    ``deep_rows`` flag on the record is what says so; without it the
    zeroed variant column of an ordinary generated layer and a real
    attribution to cell zero read identically.
    """
    if layer._layout is None:
        return True
    if layer._index_ref is not None:
        base = layer._refbase()
        return base is None or not (base.is_original or base.deep_rows)
    if layer._lay_id is None:
        # Owns arrays it never registered: a hand-built layer over a
        # real layout. Its variant column is the honest answer.
        return False
    got = layer._layout.store.base(layer._lay_id)
    return not (got.is_original or got.deep_rows)


def _holder(layer):
    """Whoever owns the rows this layer names, and whether it is stored.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.

    Returns
    -------
    object
        The ``Layer`` itself, or the ``StoredLayer`` behind a reference.
    bool
        True when the holder is a store record.
    """
    base = layer._refbase()
    return (layer, False) if base is None else (base, True)


def _variant_column(holder, kind, is_stored):
    """The per-row variant column of an owner's arrays.

    Parameters
    ----------
    holder : davinci.layer.Layer or davinci.store.StoredLayer
        Whoever owns the rows.
    kind : str
        The receiver kind, ``_ref`` already stripped.
    is_stored : bool
        True when ``holder`` is a store record rather than a Layer.

    Returns
    -------
    array or None
        ``cell_trans_id`` per row of the holder's own array, or None
        when the rows carry no variant and are therefore already flat.

    Raises
    ------
    TypeError
        For a text reference, which cannot exist: a text layer never
        registers, so nothing can point at one.
    """
    if kind == "polygon":
        arr = holder.polygon_array if is_stored else holder._polygon_array
        return None if arr is None else arr.cell_trans_id
    if kind == "edge":
        own = _edge_own_variants(holder, is_stored)
        if own is not None:
            # A DEEP edge owner: rows a deep edge command computed,
            # each carrying its own frame's variant. Per-EDGE already,
            # so the caller must NOT map it through polygons.
            return own
        arr = holder.edge_array if is_stored else holder._edge_array
        if arr is not None:
            # A flat OWNING edge layer is generated -- its rows are
            # already the projection.
            return None
        # An implicit edge stream over stored polygons: the edge rows
        # belong to polygons, and the caller maps them.
        return _variant_column(holder, "polygon", is_stored)
    if kind == "edge_pair":
        # A pair has no variant to carry: a two-edge check is the only
        # thing that makes one, over rows that were already flat.
        return None
    if is_stored:
        raise TypeError(
            f"a {kind!r} layer never registers, so nothing references one")
    return holder._text_array.cell_trans_id


def _edge_own_variants(holder, is_stored):
    """A deep edge owner's per-row variant column, or None.

    Parameters
    ----------
    holder : davinci.layer.Layer or davinci.store.StoredLayer
        Whoever owns the rows.
    is_stored : bool
        True when ``holder`` is a store record.

    Returns
    -------
    array or None
        ``cell_trans_id`` per EDGE row -- set only by the deep edge
        commands, whose output rows still sit in cell frames -- or
        None for every other edge owner.
    """
    return (holder.edge_variants if is_stored
            else holder._edge_variants)


def _variant_per_row(layer):
    """The cell-transform variant behind every row of `layer`, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A layer whose layout carries hierarchy.

    Returns
    -------
    numpy.ndarray or None
        int64 variant id per row, or None when the rows carry none and
        are therefore already flat.

    Notes
    -----
    The stored column per row, gathered at a reference's rows. For the
    implicit edge stream the column is per POLYGON: row ``j`` of the stream
    ends at vertex ``j``, so the vertex offsets ARE the edge offsets and a
    right-sided search of them names each edge row's polygon
    (``_kernel.p7_edge_variants``). A deep edge owner's column is per EDGE
    already and takes the plain gather. Memory: 8 B per row while it runs.
    """
    kind = layer._lay_type.removesuffix("_ref")
    holder, is_stored = _holder(layer)
    column = _variant_column(holder, kind, is_stored)
    if column is None:
        return None
    from davinci import _kernel

    rows = layer._index_ref
    variant = np.asarray(column).astype(np.int64, copy=False)
    rows = None if rows is None else np.asarray(rows).astype(np.int64, copy=False)
    if kind == "edge" and _edge_own_variants(holder, is_stored) is None:
        offsets = np.asarray(holder.offsets if is_stored else holder._offsets,
                             dtype=np.int64)
        return _kernel.p7_edge_variants(variant, offsets, rows, count=int(layer.size))
    return variant if rows is None else _kernel.p7_take(variant, rows)


def host_variant_per_row(layer):
    """:func:`_variant_per_row` of a polygon receiver, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer whose layout carries hierarchy.

    Returns
    -------
    numpy.ndarray or None
        int64 variant id per row; None for a receiver that is not a
        polygon layer or whose rows carry no variant (already flat).
    """
    kind = layer._lay_type.removesuffix("_ref")
    if kind != "polygon":
        return None
    holder, is_stored = _holder(layer)
    column = _variant_column(holder, kind, is_stored)
    if column is None:
        return None
    from davinci import _kernel

    return _kernel.p7_take(column, layer._index_ref)


def _cell_per_row(layer):
    """Plan, and the CELL behind every row of `layer`.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A layer whose layout carries hierarchy.

    Returns
    -------
    dict
        The flatten plan.
    numpy.ndarray
        int64 cell id per row.

    Raises
    ------
    TypeError
        If the rows carry no cell attribution while the layout does
        carry hierarchy. GUESSING IS WORSE THAN REFUSING there: the
        rows could be anywhere in the tree and ``size`` would be a
        plausible wrong answer.

    Notes
    -----
    THROUGH ``cell_of``. A row carries a VARIANT and multiplicity is per
    CELL, so the two are different index spaces of different lengths --
    indexing one by the other returns a neighbouring cell's count on any
    layout whose variants outnumber its cells, and raises outright once
    a variant id runs past the cell count.
    """
    from davinci import _kernel

    variant = _attributed_variants(layer)
    plan = layer._flatten_plan()
    return plan, _kernel.p7_take(plan["cell_of"], variant)


def _attributed_variants(layer):
    """:func:`_variant_per_row`, refusing rows that carry no variant.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A layer whose layout carries hierarchy.

    Returns
    -------
    numpy.ndarray
        int64 variant id per row.

    Raises
    ------
    TypeError
        If the rows carry no cell attribution (:func:`_cell_per_row`).
    """
    variant = _variant_per_row(layer)
    if variant is None:
        raise TypeError(
            f"layer {layer._layer}/{layer._datatype} has no per-row cell "
            f"attribution, so its rows cannot be projected -- a flattened "
            f"layer is already flat and its multiplicity is one everywhere, "
            f"but this one views a layout that carries hierarchy")
    return variant


def _route_hollow(layer) -> bool:
    """Whether this is a route answer holding only its handle, asked without building it.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any layer.

    Returns
    -------
    bool
        True for a hollow C++ layer (``_cpp_hollow``): its geometry is
        the geometry kernel's, in the top frame -- its own flat projection,
        no deep edge owner, a flatness ratio of 1.0. Every gate below
        answers it from this alone; that is the answer each would give
        once the rows exist (``_cpp_materialise`` registers them as a
        generated layer with no variants).

    Notes
    -----
    WHY. A hollow layer leaves every Layer slot but its identity unset,
    and the first read of one (``_lay_id``, ``_index_ref``,
    ``_flat_ratio``) writes all of its rows out on the host and keeps
    them. ``_deep_edge_owner`` did that for every edge distance check
    over a C++ answer (``distance_edges``): on the GF180 caravel deck
    V2.3c / V2.4b / NP.4a each built their edge answers' columns, up to
    +215 MiB per rule, only to be told False and to read the handle the
    answer had all along. O(1); builds nothing.
    """
    hollow = getattr(type(layer), "_cpp_hollow", None)
    return hollow is not None and bool(hollow(layer))


def _is_flat_already(layer) -> bool:
    """Whether this layer's rows ARE its flat projection.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.

    Returns
    -------
    bool
        True when no projection is needed and no plan may be built.

    Notes
    -----
    THE THREE FAST PASSES, in the order they cost anything: a layer that
    owns its arrays outright, a layer holding rows a command generated,
    and a layout ``design_is_flat`` settles in two integer comparisons.
    """
    from davinci.layout import design_is_flat

    if _route_hollow(layer):
        return True
    return (layer._layout is None or layer._lay_type in _EDGE_PAIR
            or _generated(layer) or design_is_flat(layer._layout))


def _flat_size(layer) -> int:
    """Rows the flat projection would hold. The count alone.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.

    Returns
    -------
    int
        Rows the flat projection would hold.

    Notes
    -----
    NEVER THE AREA. That is the difference between an answer the router
    can afford on every call and a 126 ms one.

    EACH ROW'S CELL'S FLAT MULTIPLICITY, SUMMED in C++
    (``_kernel.p7_row_count``): on an opened core layout the cells and the
    counts are read from the variant table and the placement tree
    (:func:`davinci.placement.host_cell_counts`), with no plan built;
    otherwise from the layer's flatten plan. Memory: 8 B per row while it
    runs.
    """
    if _is_flat_already(layer):
        return int(layer.size)
    from davinci import _kernel
    from davinci.placement import can_flatten_natively, host_cell_counts

    variant = _attributed_variants(layer)
    if can_flatten_natively(layer._layout):
        cell_of, mult = host_cell_counts(layer._layout, variant)
        return int(_kernel.p7_row_count(mult, _kernel.p7_take(cell_of, variant)))
    from davinci.flatweight import flat_multiplicity

    plan, cell = _cell_per_row(layer)
    return int(_kernel.p7_row_count(flat_multiplicity(plan), cell))


def projection_totals(layer):
    """Rows the flat projection would hold, and their doubled area.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any receiver kind.

    Returns
    -------
    int
        Rows the flat projection would hold.
    int or None
        Their total doubled area in dbu^2 for a polygon receiver; None
        for a kind that has no area to report.

    Notes
    -----
    NONE, NOT ZERO, for an edge, an edge-pair or a text layer. Zero is
    an area, and reporting one for a kind that has none is the sort of
    plausible wrong number a caller never checks.

    AN EDGE PAIR IS FLAT BY CONSTRUCTION. A two-edge check runs on rows
    that are already the flat projection and its pairs carry no
    variant, so the flat count is the stored count, with no plan and
    no walk -- the same branch a generated edge layer takes.

    THE POLYGON ARM IS ``Layer.multiplicity_totals``'s own C++ reduction
    (``_port_p8_cmds.native_totals``): the doubled area of every stored
    row, weighted by its cell's flat area weight (multiplicity times the
    square of each placement's magnification) and rounded once.
    """
    kind = layer._lay_type
    if kind.startswith("polygon"):
        from davinci._port_p8_cmds import native_totals

        return native_totals(layer)
    return _flat_size(layer), None


def ratio(layer) -> float:
    """How close this layer's stored form already is to its flat one.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any receiver kind.

    Returns
    -------
    float
        Stored rows over projected rows, in ``(0.0, 1.0]``. An EMPTY
        layer answers 1.0 -- nothing to project is already projected,
        and so is an edge-pair layer, whose rows a check produced flat.

    Notes
    -----
    THE COUNT ONLY, never the area. That is the difference between an
    answer the router can afford on every call and a 126 ms one.

    CACHED ON THE LAYER, because the router asks for it once per command
    and the answer cannot change: a layer's rows and its layout's
    placements are both fixed for its lifetime. A hollow route answer
    (:func:`_route_hollow`) is its own flat projection: 1.0, unbuilt.
    """
    if _route_hollow(layer):
        return 1.0
    if layer._flat_ratio is not None:
        return layer._flat_ratio
    stored = int(layer.size)
    flat = _flat_size(layer) if stored else 0
    got = stored / flat if flat else 1.0
    layer._flat_ratio = got
    return got


def route(layer, deep=False) -> str:
    """Which route a command over this layer takes.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    deep : bool, optional
        Whether the CALLER has a deep variant to run. A command that
        has one passes True and receives ``"deep"`` below the
        threshold; one that does not keeps the refusal, so nothing
        silently takes a route that does not exist for it.

    Returns
    -------
    str
        ``"flat"`` above the threshold -- the layer flattens and the
        flat command runs on the flattened rows; ``"deep"`` at or
        below it, for a caller that declared a deep variant.

    Raises
    ------
    NotImplementedError
        When the layer is too deep to flatten under the threshold and
        the caller has no deep variant.

    Notes
    -----
    THE DISPATCH ALONE, separated from the work, so that "the flat route
    was taken" can be asserted without running a command. A test that
    had to time one to make that statement would be measuring something
    else.

    FOR A DEEP-CAPABLE COMMAND THE THRESHOLD PICKS THE CHEAPER FORM,
    it no longer grants permission: above it the flat projection is
    within about 1.11x of the stored rows and the tested flat kernels
    are the fastest way to the answer; below it the flat projection is
    exactly what the deep route exists to avoid materialising.

    THE REFUSAL NAMES THE NUMBER IT REFUSED ON. The gate this replaces
    said only "this design carries hierarchy", which is true of a design
    that is 99% flat and of one that is 0.1% flat, and told the caller
    nothing about which they had.
    """
    from davinci.settings import settings

    got = ratio(layer)
    limit = settings.flat_ratio_force_flattening
    if got > limit:
        return "flat"
    if deep:
        return "deep"
    raise NotImplementedError(
        f"layer {layer._layer}/{layer._datatype} has a flatness ratio of "
        f"{got:.6g}, at or below settings.flat_ratio_force_flattening "
        f"({limit:.6g}): {layer.size:,} stored rows project to "
        f"{_flat_size(layer):,}. That is a DEEP layer and this command "
        f"has no deep variant yet -- flatten the design, or lower the "
        f"threshold below this ratio if flattening this one is what you "
        f"want")


def prefers_deep(layer) -> bool:
    """Whether a command WITH a deep variant should take it for `layer`.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver, or one operand of a pair.

    Returns
    -------
    bool
        True when the rows are not already the flat projection AND
        either the threshold routes them deep or the layer is a
        REFERENCE -- which :func:`as_flat` could never flatten
        (flattening renumbers the rows a reference names), so above the
        threshold it used to refuse by name while the deep route
        answers it exactly.

    Notes
    -----
    THE THRESHOLD PICKS THE CHEAPER FORM AND NEVER GRANTS PERMISSION
    (:func:`route`), so a deep variant is correct at every ratio; what
    this adds is the one receiver the flat form cannot serve at all.
    A layer that views no layout, one whose rows are generated flat,
    an edge-pair layer and a flat design all answer False and keep the
    flat path exactly as it was.

    A DEEP NET COLUMN is the other receiver the flat form cannot serve:
    a deep extraction's id names a net within the cell it was resolved
    in (``_net_frame``), so the images of one row under two placements
    of that cell share an id and are two nets. The flat projection
    knows each image's source row, not which placement it came
    through, so it could not carry the ids; it dropped them, and a
    property-constrained check over ``nets(x).merged()`` of a torn
    layer -- whose copies sit above the threshold -- then refused.
    """
    if layer._layout is None or _is_flat_already(layer):
        return False
    if _deep_edge_owner(layer):
        return True
    if layer._net is not None and layer._net_frame is not None:
        return True
    if route(layer, deep=True) == "deep":
        return True
    return layer._index_ref is not None


def _deep_edge_owner(layer) -> bool:
    """Whether this edge layer's rows sit in cell frames of their own.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any layer.

    Returns
    -------
    bool
        True for an edge owner registered with a variant column (a
        deep edge command's answer, resolved or row-local) and for a
        reference over one. Such rows have NO flat projection the
        flat route can build -- ``flatten`` reads polygons -- so every
        command over them is deep or refuses by name. False, unbuilt,
        for a hollow route answer (:func:`_route_hollow`).
    """
    if _route_hollow(layer) or layer._lay_type.removesuffix("_ref") != "edge":
        return False
    base_id = layer._ref_base_id if layer._index_ref is not None \
        else layer._lay_id
    if base_id is None:
        return getattr(layer, "_edge_variants", None) is not None
    rec = layer._layout.store.base(base_id)
    return getattr(rec, "edge_variants", None) is not None


def can_flatten(layer) -> bool:
    """Whether a flat route can represent this layer without reading rows.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A settled layer or a handle carrying static ownership facts.

    Returns
    -------
    bool
        False for deep edge owners and references whose row numbering a
        flatten would replace; true otherwise.
    """
    if _is_flat_already(layer):
        return True
    return not (_deep_edge_owner(layer) or layer._index_ref is not None)


def as_flat(layer):
    """This layer as the flat rows a command runs on.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.

    Returns
    -------
    davinci.layer.Layer
        ``layer`` itself when its rows already ARE the flat projection,
        or a flattened copy when they are not.

    Raises
    ------
    NotImplementedError
        When :func:`route` refuses the layer, or when a REFERENCE
        clears the threshold: a reference names row POSITIONS in an
        array the flatten would replace, so flattening one would
        silently renumber every row it holds.

    Notes
    -----
    THE ROUTE IS DECIDED FIRST, before a vertex is touched. Above the
    threshold a flatten is authorised precisely BECAUSE the ratio bounds
    it: at 0.9 the flat form is at most about 1.11x the stored rows.

    A RATIO OF 1.0 IS NOT ENOUGH TO SKIP THE FLATTEN, and getting that
    wrong would have returned geometry in the wrong frame. The ratio
    counts ROWS; a cell placed exactly once contributes a ratio of 1.0
    while its rows still sit in the child's own frame, and a placement
    that translates or rotates puts every one of those coordinates
    somewhere the caller did not ask about. So the layer is returned
    unchanged only when its rows ARE the flat projection -- a flat
    layout, or rows a command generated -- and everything else that
    clears the threshold is flattened, however little the flatten adds.

    THE FLATTENED VIEW IS CACHED, for the reason group 4 measured on
    the merge: a deck that runs twenty commands on one layer would
    otherwise flatten it twenty times, which is the same disease under
    a different name. One flatten per layer, held until the layer is
    invalidated.

    AND IT REGISTERS, in the source layout's store as a generated
    layer. A select over it has to build a REFERENCE, and a reference
    resolves through the store -- an unregistered flat copy would make
    every routed select raise instead of answering.
    """
    route(layer)
    if _is_flat_already(layer):
        return layer
    if _deep_edge_owner(layer):
        raise NotImplementedError(
            f"layer {layer._layer}/{layer._datatype} is a deep EDGE "
            f"owner: its rows sit in their cells' own frames and an edge "
            f"stream has no flat projection to build -- this command has "
            f"no deep variant yet for it; flatten the design")
    if layer._index_ref is not None:
        raise NotImplementedError(
            f"layer {layer._layer}/{layer._datatype} is a "
            f"{layer._lay_type!r} and clears the flatten threshold, but a "
            f"REFERENCE cannot be flattened: it names row positions in an "
            f"array the flatten would replace, and every one of those "
            f"positions would mean a different row afterwards. Flatten the "
            f"layer it references, then select from that")
    if layer._flat_view is None:
        from davinci import _flatlog
        from davinci.settings import settings

        why = f"ratio {ratio(layer):.6g} > {settings.flat_ratio_force_flattening:.6g}"
        ticket = _flatlog.start(layer, why, force_reason=True)
        layer._flat_view = _flat_view_with_props(layer)
        _flatlog.finish_host(ticket, layer._flat_view)
        # KEPT, so `forget()` leaves it to this layer: selections of it
        # name its registry id, and a rebuild would issue another.
        layer._flat_view._kept_as_view = True
    return layer._flat_view


def _flat_view_with_props(layer):
    """The flattened owner of ``layer``, its property columns carried along.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon owner whose rows are NOT yet the flat projection.

    Returns
    -------
    davinci.layer.Layer
        A registered generated owner over the flat rings; when ``layer``
        carries properties, each flat row holds the values of the stored
        row it is an image of.

    Notes
    -----
    THE PROPERTIES ARE PER ROW, SO THEY FOLLOW THE ROW. Every command on
    the flat route reads this view instead of the receiver, and a merge
    joins the properties of the rows it is handed -- so a view without
    them turned ``evaluate_nets(...).merged_props()`` into bare rings on
    any hierarchical layout above the flatten threshold, and every
    ``selected_if`` over the ratios then selected nothing (the IHP
    antenna rules Ant.b/d/e/f: 0 markers where KLayout 0.30.9 reports 33
    on FMD_QNC_trident_esd_teststructures). A stored row placed N times
    gives N flat rows with the same values, which is what a per-row value
    means. The source map is one int64 per flat row, asked for only when
    there is something to carry.
    """
    carry = layer._props is not None and bool(layer._props)
    flat, source = flatten_rows(layer, with_source=carry)
    view = type(layer).from_rings(layer, flat.x, flat.y, flat.sizes)
    if carry:
        view._props = layer._props.select(np.asarray(source))
    return view


def _all_in_top(layer) -> bool:
    """Whether every row is attributed to the top cell's identity variant.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer on a layout.

    Returns
    -------
    bool
        True when the rows are deep but ALREADY the flat projection: the
        top cell has one image, the identity, so each row is placed once
        exactly as it stands -- the subtractive booleans' answer is such
        a layer. Its projection is the rows themselves, in the store's
        winding already.
    """
    column = _variant_per_row(layer)
    if column is None or not int(column.shape[0]):
        return False
    from davinci import _kernel

    return _kernel.p7_all_equal(column, _top_identity_variant(layer))


def _top_identity_variant(layer) -> int:
    """The identity variant of the settled top cell, or -1.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer on a layout.

    Returns
    -------
    int
        What ``plan["ident"][plan["top"]]`` answers.

    Notes
    -----
    FROM THE TREE, NOT THE PLAN, on a core layout: the plan's placement
    columns are a copy of the whole placement table, and a flatten needs
    one variant id -- building the plan for it was most of the plan's cost
    on the flatten path.
    """
    from davinci import _kernel
    from davinci.placement import can_flatten_natively, layout_tree

    core = layer._layout
    if not can_flatten_natively(core):
        plan = layer._flatten_plan()
        return int(plan["ident"][int(plan["top"])])
    top = layout_tree(core).top
    return int(_kernel.p7_variants(core.cell_trans_columns(), int(core.cell_count))["ident"][top])


def _flattens_natively(layer) -> bool:
    """Whether the core's walk can flatten this layer.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    bool
        True when the layer views a core layout and its rows carry their
        variant -- everything the walk reads.
    """
    from davinci.placement import can_flatten_natively

    pa = layer._polygon_array
    return (can_flatten_natively(layer._layout) and pa is not None
            and getattr(pa, "cell_trans_id", None) is not None)


def _flat_as_stored(layer, with_source):
    """A layer whose rows are already flat, copied as a flat owner.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer that is empty, generated or all in its top cell.
    with_source : bool
        Also return each row's own position.

    Returns
    -------
    tuple
        ``(Layer, source rows or None)``, as :func:`flatten_rows` returns:
        the rows' own host columns, uncopied.
    """
    from davinci import _kernel
    from davinci.layer import Layer

    gx, gy, gsizes, _off = layer._host_row_vertices()
    made = Layer.from_vertices(layer._layer, layer._datatype,
                               gx, gy, gsizes, layout=None, copy=False)
    return made, (_kernel.facade_sequence(int(made.size), increment=True) if with_source else None)


def flatten_rows(layer, with_source=False):
    """:meth:`davinci.layer.Layer.flatten`, and which row each flat row came from.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.
    with_source : bool, optional
        Also return the int64 source row per flat row.

    Returns
    -------
    Layer
        The flat layer :meth:`davinci.layer.Layer.flatten` returns.
    numpy.ndarray or None
        The source row of every flat row -- what a consumer carrying
        per-row values through the projection needs (the report's deep
        source) -- or None when not asked.

    Raises
    ------
    TypeError
        For a receiver that is not a polygon layer.
    NotImplementedError
        For rows that are not already flat, on a layout the placement
        tree does not walk or with no variant column: the tree's walk is
        the only projection this engine has.

    Notes
    -----
    THE BODY OF ``Layer.flatten``, here since 2026-09-17 for the same
    reason the plan and the weighting left ``layer.py`` before it: the
    file's line cap. It is the public projection, and this module is
    where the engine decides how flat a layer already is.
    """

    layer._check()
    if layer._lay_type != "polygon":
        raise TypeError(
            f"flatten() needs a polygon layer, this one is "
            f"{layer._lay_type!r}")
    from davinci.layer import Layer

    # A GENERATED LAYER'S ROWS ARE THE FLAT ANSWER, and its zeroed
    # variant column is a placeholder, not attribution -- reading
    # it as real placed every ring through whatever cell 0's
    # placements happened to be, one copy per image, reversed under
    # a mirror (found projecting an xor result on a rotated
    # design, e5 sweep, 2026-09-08). The routers always knew this
    # (`flatness._generated`); the public projection now agrees.
    #
    # AN EMPTY LAYER IS ITS OWN PROJECTION, answered before any walk: an
    # empty materialised copy (the merge of a selection that kept
    # nothing) owns no rows and so no column to read.
    if layer._layout is not None and (int(layer.size) == 0
                                      or _generated(layer)
                                      or _all_in_top(layer)):
        return _flat_as_stored(layer, with_source)
    if not _flattens_natively(layer):
        raise NotImplementedError(
            f"flatten: layer {layer._layer}/{layer._datatype} -- projecting "
            f"rows of a layout that is not an opened core layout, or rows "
            f"with no variant column, has no answer in this engine")
    # THE CORE'S WALK: the same rings in the same order, written once into
    # the numpy columns returned, already clockwise -- the store's winding,
    # so a mirrored image runs the way a ring read from a file does
    # (davinci.placement).
    from davinci.placement import native_flatten

    got = native_flatten(layer, with_source=with_source)
    # layout=None: this layer OWNS its columns, it views no engine
    # memory, so it outlives the layer it came from and is forgotten
    # on its own.
    flat = Layer.from_vertices(layer._layer, layer._datatype,
                               got[1], got[2], got[0], layout=None)
    return flat, (got[3] if with_source else None)


def host_flatten_labels(layer, rows):
    """:func:`flatten_labels`, or None where the placement tree does not walk.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A ``"text"`` layer or a ``"text_ref"`` over one.
    rows : numpy.ndarray
        int64 row positions into ``layer.text_array``.

    Returns
    -------
    tuple or None
        ``(px, py, src)`` numpy -- the placed points at the label columns'
        width and the position into ``rows`` behind each -- or None when the
        layout is not a core layout the placement tree walks.

    Notes
    -----
    THE PLACEMENT TREE'S OWN WALK (``PlacementTree.expand``) over
    one-vertex rings: a label is placed exactly as the polygon drawn beside
    it, through every placement image of its cell, in the walk's order
    (held in ``test_texts_host.py``). Memory: the placed points.
    """
    from davinci import _kernel
    from davinci.layout import design_is_flat
    from davinci.placement import _host_column, can_flatten_natively, layout_tree
    arr = layer.text_array
    idx = np.asarray(rows, dtype=np.int64)
    px = _kernel.facade_numpy_take(arr.x, idx)
    py = _kernel.facade_numpy_take(arr.y, idx)
    n = int(idx.shape[0])
    source = _kernel.facade_sequence(n, increment=True)
    if layer._layout is None or design_is_flat(layer._layout) or not n:
        return px, py, source
    if not can_flatten_natively(layer._layout):
        return None
    owner = _kernel.facade_numpy_take(_host_column(arr.cell_trans_id), idx, "uint32")
    sizes = _kernel.facade_sequence(n, value=1)
    _sizes, qx, qy, src = layout_tree(layer._layout).expand(
        np.ascontiguousarray(px), np.ascontiguousarray(py), source,
        sizes, np.ascontiguousarray(owner), with_source=True, host=True)
    return qx, qy, src


def flatten_labels(layer, rows):
    """Label points in the top frame, one per placement image of their cell.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A ``"text"`` layer or a ``"text_ref"`` over one.
    rows : numpy.ndarray
        int64 row positions into ``layer.text_array``.

    Returns
    -------
    px, py : numpy.ndarray
        The placed points, at the label columns' width.
    src : numpy.ndarray
        int64 position into ``rows`` of every point.

    Raises
    ------
    NotImplementedError
        For labels of a hierarchical layout the placement tree does not
        walk (not an opened core layout): no other placement exists.

    Notes
    -----
    A LABEL ROW SITS IN ITS CELL'S OWN FRAME, as a polygon row does: the
    reader stores it once, against the cell's identity variant. The
    ``texts(as_boxes)`` markers were built straight from those rows, so a
    label in a cell placed away from the origin was never where its cell
    put it, and a cell placed three times gave one marker, not three. On a
    client's LNA (6 npn labels in two cells placed three times each)
    ``npn_mk.interacting(npn_text)`` found none of the six, and CntB.h1
    reported 102 false markers.

    A label is placed by the machinery that places polygons: the placement
    tree's walk (:func:`host_flatten_labels`) stamps every label as a
    one-vertex ring through each placement image of its cell. Rotation,
    mirror, magnification and lattices therefore move a label exactly as
    they move the polygon drawn beside it. A label in a cell the top never
    reaches gets no stamp, so no copy.
    """
    got = host_flatten_labels(layer, rows)
    if got is None:
        raise NotImplementedError(
            f"texts: placing the labels of layer {layer._layer}/"
            f"{layer._datatype} in a hierarchical layout that is not an "
            f"opened core layout has no answer in this engine")
    return got
