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
"""Net extraction on the C++ route: flat copies, one C++ union-find.

WHAT IT ANSWERS. What a deep extraction answers -- a net id per stored
row, or per copy for a layer whose stored rows take different nets in
different placements, plus the copies the antenna and ``evaluate_nets``
read -- computed FLAT: every registered layer is expanded to its
flat copies (one ring per placed image of each stored row), and
``davinci._kernel.net_components`` labels every copy with its net in one
pass over the declared pairs. Every net is therefore resolved in the top
cell, which is the flat netter's reading of net identity by construction:
two images of a shape that nothing joins are two nets, two that a strap
joins are one.

WHY FLAT. On the IHP designs measured, every touch group of the deep
walk resolved at the top anyway (an ESD test chip: 900,350 resolved
copies, the flat count), so the walk did a flat join's work plus the
walk's. The flat join here prepares each layer once (a box tree, an edge
index per large ring) and runs one parallel C++ join per declared pair.

WHAT IT HOLDS (per flat copy): 8 bytes of net label -- and the copy's
ring only while the extraction runs: after it a layer whose rows are
already flat keeps them as its stream (a view), and an expanded layer is
expanded again when its copies are read (:class:`CopyStreams`); 8 bytes
per stored row (its net, or 0); one
bool per stored row (torn); 8 bytes per net (its frame, the top cell).
The frame column is a broadcast view of one value (0 bytes per copy).
Transient: the C++ preparation, about 54 bytes per ring of every layer
prepared at once. A layer is prepared just before its first join and
released after its last, with the cross joins in stack order, so a chain
stack holds about two layers' preparation; a stack whose declarations
reach far back holds more. Measured on the IHP deck's stack: an ESD test
chip's 900,350 copies 19.6 MB at the peak (48.9 MB when every layer was
prepared at once, self joins first), a 29.9 M-copy test chip 0.32 GB
(1.67 GB). A host join unites each touch as it finds it and holds no pair
list; a device join holds the pairs it leaves to the host (8 bytes each).
Plus the source row per expanded copy (8 bytes).

VALIDATION. Command extraction uses :func:`stack_nets` with ``strict=True``:
placement, coordinate, allocation and attribution errors propagate. Optional
shortcut callers can still ask for None on a declined stack before trying a
different native form.
"""

from __future__ import annotations

import weakref

import numpy as np
from davinci._port_p5_cmds import column as _column, columns as _columns

__all__ = ["CopyStreams", "NetRegion", "extend_stack_nets", "flat_labels",
           "net_region", "register_answer", "stack_nets"]


def _host(column):
    """A column as a host numpy array, without a copy where it can.

    Parameters
    ----------
    column : array-like
        Any one-dimensional column (a NumPy array or a compiled column).

    Returns
    -------
    numpy.ndarray
        The same values.
    """
    return np.asarray(column)


def _net_components(streams, links, threads):
    """``_kernel.net_components`` over host columns, on the device lane where asked.

    Parameters
    ----------
    streams : list of tuple
        ``(x, y, sizes)`` per layer, NumPy columns.
    links : list of tuple
        The declared connections, self-pairs included.
    threads : int
        The OpenMP team.

    Returns
    -------
    tuple
        ``(dense labels, stats)`` as ``_kernel.net_components`` answers
        them. On a GPU run with a large enough stack its joins run on the
        device lane (``davinci._cppgpu.nets_request``); the labels are the
        same either way.
    """
    from davinci import _cppgpu, _kernel

    host = [tuple(_host(c) for c in s) for s in streams]  # loop-ok: layers
    rings = sum(int(s[2].shape[0]) for s in host)    # loop-ok: layers
    budget, min_rings = _cppgpu.nets_request(rings)
    dense, stats = _kernel.net_components(host, links, threads,
                                          lane_min_rings=min_rings,
                                          lane_budget=budget)
    _cppgpu.note_nets(stats)
    return dense, stats


def _check_device_threshold():
    """Raise for a malformed ``DAVINCI_GPU_NETS_MIN_RINGS`` on a GPU run.

    Raises
    ------
    ValueError
        From :func:`davinci._cppgpu.nets_min_rings`, for a value that is
        neither a non-negative count nor ``none``. A CPU run reads nothing.
    """
    from davinci import _cppgpu
    from davinci.settings import settings

    if settings.device == "gpu":
        _cppgpu.nets_min_rings()


def _cover_rows(layer, top_variant):
    """A cover layer's stored rows and variants for the extraction, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A registered layer.
    top_variant : int
        The top cell's identity variant.

    Returns
    -------
    tuple or None
        :meth:`davinci._cpphier_cover.HierCoverLayer.net_stored_rows` for a
        cover that still holds its rows; None for any other layer. A cover
        is answered PER COPY (:func:`_rows_and_forks`): its stored rows are
        not the rows its product readers see (those read its merge).
    """
    if not _is_cover(layer):
        return None
    return layer.net_stored_rows(top_variant)


def _is_cover(layer):
    """Whether a registered layer is a cover that still holds its rows.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A registered layer.

    Returns
    -------
    bool
        True for a :class:`davinci._cpphier_cover.HierCoverLayer` not
        forgotten (asked without reading any of its geometry).
    """
    from davinci._cpphier_cover import HierCoverLayer

    return isinstance(layer, HierCoverLayer) and layer._ctable is not None  # noqa: SLF001


def _covers_of(layers):
    """The registration indices of the covers among the registered layers.

    Parameters
    ----------
    layers : list of davinci.layer.Layer
        The registered layers.

    Returns
    -------
    set of int
        The layers answered per copy (:func:`_rows_and_forks`).
    """
    return {k for k, layer in enumerate(layers) if _is_cover(layer)}  # loop-ok: layers


def _layer_copies(layer, top_variant, threads):
    """One registered layer's flat copies, and the stored row of each.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A registered polygon layer (owner, reference or generated).
    top_variant : int
        The top cell's identity variant: a row attributed to it is placed
        exactly once, as itself.
    threads : int
        The run's thread setting, for the expansion.

    Returns
    -------
    tuple
        ``(x, y, sizes)`` -- the copies' ring stream as NumPy columns (int64
        sizes) -- and the int64 stored row of each copy as a numpy array,
        or None when every row is its own single copy (the stream is then
        the layer's rows, uncopied).
    int
        The layer's stored rows.
    tuple or None
        What the expansion read -- ``(x, y, starts, sizes, variants)`` of
        the stored rows, views where the layer's columns allow -- so the
        same copies can be expanded again (:class:`CopyStreams`); None when
        the stream is the layer's rows.

    Raises
    ------
    NotImplementedError
        For a layer the deep stack cannot place (no layout, no per-row
        attribution), or a stream whose sizes do not tile it.
    OverflowError, MemoryError, ValueError
        As the placement tree's expansion refuses.
    """
    from davinci.placement import _memory_box_bytes, layout_tree

    stored = _cover_rows(layer, top_variant)
    if stored is not None:
        # a cover's stored rows, placed here: its merge is never built
        fs, fx, fy, src = layout_tree(layer._layout).expand(  # noqa: SLF001
            *stored, with_source=True, threads=threads, budget=_memory_box_bytes(),
            host=True)
        return (fx, fy, _int64(fs)), _host(src), int(stored[3].shape[0]), stored
    x, y, sizes, ctid = _attributed(layer)
    rows = int(sizes.shape[0])
    sizes = _int64(sizes)
    hx, hy, hs = _host(x), _host(y), _host(sizes)
    from davinci import _kernel

    starts = _kernel.port_p5_ring_starts(hs)
    if int(starts[-1]) != hx.shape[0]:
        raise NotImplementedError("nets: a ring stream with unused vertices")
    hct = _host(ctid)
    if rows == 0 or _kernel.port_p5_all_equal(hct, top_variant):
        return (x, y, sizes), None, rows, None
    starts = starts[:-1]
    tree = layout_tree(layer._layout)                # noqa: SLF001
    inputs = (hx, hy, starts, hs, hct.astype(np.uint32))
    fs, fx, fy, src = tree.expand(*inputs, with_source=True, threads=threads,
                                  budget=_memory_box_bytes(), host=True)
    return (fx, fy, _int64(fs)), _host(src), rows, inputs


def _int64(sizes):
    """A sizes column as int64.

    Parameters
    ----------
    sizes : numpy.ndarray
        Vertices per ring.

    Returns
    -------
    numpy.ndarray
        The same values, int64 (no copy when they already are).
    """
    return np.asarray(sizes).astype(np.int64, copy=False)


def _attribution_error(layer):
    """The reference's metadata-only refusal for an unplaceable operand.

    Returns
    -------
    NotImplementedError
        The same validation error, without calling the retained row reader.
    """
    if layer is None or layer._layout is None:
        return NotImplementedError(
            "nets: this operand owns its rows outside any layout, so "
            "they name no cell the deep answer could place them in -- "
            "combine layers of one layout, or flatten the design")
    return NotImplementedError(
        f"nets: layer {layer.layer}/{layer.datatype} carries no "
        "per-row cell attribution while its layout carries "
        "hierarchy, so its rows cannot be placed -- flatten the design")


def _attributed(layer):
    """A layer's rows with the variant of each.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A registered polygon layer.

    Returns
    -------
    tuple
        ``(x, y, sizes, ctid)``, NumPy columns
        (:func:`davinci._port_p5_cmds.attributed_rows`).

    Raises
    ------
    NotImplementedError
        When the rows name no layout or carry no per-row cell attribution
        (:func:`_attribution_error`).
    """
    from davinci._port_p5_cmds import attributed_rows

    got = attributed_rows(layer)
    if got is None:
        raise _attribution_error(layer)
    return got


def flat_labels(streams, pairs, threads):
    """Dense net labels over flat ring streams, one column per layer.

    Parameters
    ----------
    streams : list of tuple
        ``(x, y, sizes)`` NumPy columns per registered layer.
    pairs : set of tuple
        The declared connections; every layer's self-pair is added.
    threads : int
        The OpenMP team.

    Returns
    -------
    list of numpy.ndarray
        int64 net per ring of each layer.
    int
        The net count.

    Raises
    ------
    OverflowError
        For 2**32 rings or more.
    """
    links = sorted(set(pairs) | {(k, k) for k in range(len(streams))})  # loop-ok: layers
    dense, stats = _net_components(streams, links, threads)
    n_nets = int(stats["nets"])
    out, at = [], 0
    for _x, _y, sizes in streams:                    # loop-ok: layers
        n = int(sizes.shape[0])
        out.append(dense[at:at + n])
        at += n
    return out, n_nets


def _rows_and_forks(dense, sources, counts, cbounds, per_copy=()):
    """Per layer: a net per stored row, or per copy where a row is torn.

    Parameters
    ----------
    dense : numpy.ndarray
        int64 net per copy, all layers' copies in registration order.
    sources : list
        Per layer: int64 stored row per copy, or None when the copies are
        the rows themselves.
    counts : list of int
        Stored rows per layer.
    cbounds : list of int
        First copy of each layer, the total last.
    per_copy : collection of int, optional
        Layers answered per copy whatever their rows' nets: every row is
        marked torn (a cover, whose stored rows are not its product rows).

    Returns
    -------
    list of numpy.ndarray
        Per layer: int64 net per stored row (0 for a row with no copy),
        or -- for a layer with a torn row -- int64 net per copy.
    numpy.ndarray
        Bool per stored row of the stack: its copies are in more than one
        net.

    Notes
    -----
    No sort: each row takes the net of one of its copies (a scatter), and
    a row is torn when some copy disagrees with it. O(copies).
    """
    from davinci import _kernel

    labels, torn = [], []
    for k, src in enumerate(sources):                # loop-ok: layers
        mine = dense[cbounds[k]:cbounds[k + 1]]
        if src is None:
            labels.append(mine)
            torn.append(_kernel.facade_sequence(counts[k], "bool"))
            continue
        row_net, split = _kernel.port_p5_rows_and_forks(
            mine, src, counts[k], k in per_copy)
        torn.append(split)
        labels.append(row_net if _kernel.port_p5_all_equal(split, 0) else mine)
    return labels, _kernel.port_p5_concat(torn, boolean=True)


class CopyStreams:
    """Each registered layer's flat copies, expanded again when read.

    Notes
    -----
    WHY NOT KEEP THEM. The extraction needs every layer's copies at once;
    after it, what is read again is a few layers' -- a ``nets`` answer's,
    a torn layer's fork, an antenna or ``evaluate_nets`` operand -- while
    the copies of the whole stack stayed held until the connectivity was
    cleared. Here a layer whose stream IS its stored rows keeps that
    stream (a view, no copy); an expanded layer keeps only what its
    expansion read (its stored rows' vertices, views where its columns
    allow, plus 20 bytes per stored row: the ring starts, sizes and
    variants) and is expanded again, identically --
    the same walk over the same rows, in the same order -- when read.

    ``[k]`` keeps what it expanded (for a reader that reads a layer more
    than once per extraction -- a torn layer's fork); :meth:`reader`
    answers a callable that expands without keeping, for a reader that
    takes the copies once.

    THE LAYER ITSELF IS NOT READ AGAIN, so forgetting it after the
    extraction changes nothing here. An expansion reads only what was
    taken at the extraction -- the stored rows' columns and the layout
    whose placement tree places them. Those columns own their memory (a
    generated layer's are host arrays this object references; a read's
    view the layout's buffers, which live as long as the layout held
    here), while ``forget`` drops only the handle's references and the
    store's record. So a ``nets`` answer, a torn layer's fork, an
    antenna or ``evaluate_nets`` operand reads the same copies before
    and after its layer is forgotten, at no cost beyond what was already
    held.
    """

    __slots__ = ("_layouts", "_held", "_inputs", "_threads")

    def __init__(self, layers, streams, inputs, threads):
        """Keep the streams that are the layers' own rows, and the inputs.

        Parameters
        ----------
        layers : list of davinci.layer.Layer
            The registered layers; only their layouts are kept.
        streams : list of tuple
            ``(x, y, sizes)`` per layer, as the extraction read them.
        inputs : list
            Per layer, what its expansion read, or None when its stream is
            its stored rows (:func:`_layer_copies`).
        threads : int
            The run's thread setting, for the expansions.
        """
        self._layouts = [layer._layout for layer in layers]  # noqa: SLF001  # loop-ok: layers
        self._held = [_columns(s) if i is None else None       # loop-ok: layers
                      for s, i in zip(streams, inputs)]
        self._inputs = [None if i is None else _columns(i) for i in inputs]  # loop-ok: layers
        self._threads = int(threads)

    def __len__(self):
        """The number of registered layers.

        Returns
        -------
        int
            One stream per layer.
        """
        return len(self._held)

    def __getitem__(self, k):
        """Layer ``k``'s copies, expanded at most once more and kept.

        Parameters
        ----------
        k : int
            The layer's registration index.

        Returns
        -------
        tuple
            ``(x, y, sizes)`` NumPy columns, int64 sizes.
        """
        if self._held[k] is None:
            self._held[k] = _columns(self.reader(k)())
        return self._held[k]

    def reader(self, k):
        """A callable answering layer ``k``'s copies, never keeping them.

        Parameters
        ----------
        k : int
            The layer's registration index.

        Returns
        -------
        callable
            ``() -> (x, y, sizes)``. It holds only what layer ``k``'s
            expansion reads, so it answers after the layer was forgotten
            too.
        """
        held, read = self._held[k], self._inputs[k]
        if held is not None or read is None:
            stream = held

            def kept():
                """The stream the extraction kept.

                Returns
                -------
                tuple
                    ``(x, y, sizes)``.
                """
                return stream

            return kept
        layout, threads = self._layouts[k], self._threads

        def expanded():
            """The layer's copies, expanded again from its stored rows.

            Returns
            -------
            tuple
                ``(x, y, sizes)`` NumPy columns, int64 sizes.
            """
            from davinci.placement import _memory_box_bytes, layout_tree

            fs, fx, fy = layout_tree(layout).expand(
                *read, threads=threads, budget=_memory_box_bytes(), host=True)
            return fx, fy, _int64(fs)

        return expanded

    def stream_once(self, k):
        """Layer ``k``'s copies: the kept ones if any, else expanded, not kept.

        Parameters
        ----------
        k : int
            The layer's registration index.

        Returns
        -------
        tuple
            ``(x, y, sizes)`` NumPy columns, int64 sizes.
        """
        if self._held[k] is not None:
            return self._held[k]
        return self.reader(k)()

    def extended(self, layers, streams, inputs):
        """A new set over a longer stack: these layers' entries, then the new ones.

        Parameters
        ----------
        layers : list of davinci.layer.Layer
            The whole stack; the first ``len(self)`` are this set's layers.
        streams, inputs : list
            For the layers past ``len(self)`` only, as :meth:`__init__`
            takes them.

        Returns
        -------
        CopyStreams
            The earlier layers keep their stored-row streams (views) and
            their expansions' inputs; copies this set expanded and kept are
            NOT carried over. The new layers' copies are KEPT, expanded or
            not: the extension expanded them for its join, and the next
            reader of the stack's newest layer -- the IHP antenna deck's
            ``evaluate_nets`` over it, then the next extension's join to the
            layer above -- would expand them again and keep them as long.
        """
        out = CopyStreams.__new__(CopyStreams)
        n = len(self._held)
        out._layouts = self._layouts + [layer._layout for layer in layers[n:]]  # noqa: SLF001  # loop-ok: layers
        out._held = [h if i is None else None             # loop-ok: layers
                     for h, i in zip(self._held, self._inputs)]
        out._held += [_columns(s) for s in streams]  # loop-ok: layers
        out._inputs = self._inputs + [None if i is None else _columns(i) for i in inputs]  # loop-ok: layers
        out._threads = self._threads
        return out


def _torn_sources(sources, torn, counts):
    """The stored row of each copy, kept for the torn layers only.

    Parameters
    ----------
    sources : list
        Per layer: int64 stored row per copy, or None.
    torn : numpy.ndarray
        Bool per stored row of the stack (:func:`_rows_and_forks`).
    counts : list of int
        Stored rows per layer.

    Returns
    -------
    dict
        Layer index to its copies' rows, for each layer with a torn row:
        a later extension (:func:`extend_stack_nets`) reads them to tell
        whether a row is still torn once nets have merged. 8 bytes per
        copy of a torn layer; nothing for the others.
    """
    from davinci import _kernel

    out, at = {}, 0
    for k, (src, n) in enumerate(zip(sources, counts)):  # loop-ok: layers
        if src is not None and not _kernel.port_p5_all_equal(torn[at:at + n], 0):
            out[k] = src
        at += n
    return out


def _first_ring_order(n_old, roots, new_roots, n_cc):
    """Renumber merged components in the order of their smallest global ring.

    Parameters
    ----------
    n_old : int
        The earlier extraction's net count; its nets are numbered by their
        smallest global ring, and every earlier copy precedes every new one.
    roots : numpy.ndarray
        The merged component of each earlier net (length ``n_old``).
    new_roots : numpy.ndarray
        The merged component of each copy of the new layers, in global
        order.
    n_cc : int
        The merged component count.

    Returns
    -------
    numpy.ndarray
        int64 new net id per merged component, dense from 0.

    Notes
    -----
    A component holding an earlier net starts at that net's smallest ring,
    so the lowest such net id orders it; one made of new copies alone
    starts at its first new copy, after every earlier ring. One integer key
    per component says both: O(nets + new copies).
    """
    from davinci import _kernel

    return _kernel.port_p5_first_ring_order(roots, new_roots, n_cc)


def extend_stack_nets(previous, layers, pairs):
    """Nets over a stack that extends an earlier extraction's, from its nets.

    Parameters
    ----------
    previous : tuple
        ``(layers, pairs, labels, n_nets, copies)`` of an earlier
        :func:`stack_nets` answer over a prefix of ``layers`` whose pairs
        are a subset of ``pairs`` (self-pairs included in both), on the
        same layer objects.
    layers : list of davinci.layer.Layer
        The registered layers now.
    pairs : set of tuple
        The declared connections now, a self-pair per layer.

    Returns
    -------
    tuple or None
        Exactly what :func:`stack_nets` answers for ``(layers, pairs)``;
        None when this shortcut does not apply (an earlier answer without
        its torn layers' sources, or a layer the expansion or the join
        refuses) -- the caller then extracts in full.

    Notes
    -----
    WHY. A stack built one connection at a time -- the IHP deck's antenna
    stages add one metal or via and one pair per stage, thirteen times --
    re-expanded every layer and re-joined every pair at every stage. Here
    only the NEW pairs are joined, over the layers they name (the new
    layer and the one below it), and the earlier nets are taken as they
    were: a net is a connected component of the touch relation, and the
    relation now is the earlier one plus the new pairs' touches, so the
    components now are the earlier nets merged through the new touches.

    EXACT, numbering included: the earlier nets were numbered by their
    smallest global ring, the earlier copies keep their global positions
    (new layers come last), and :func:`_first_ring_order` numbers the
    merged components the same way.

    COST. The new pairs' join (their layers' preparation, as in
    :func:`stack_nets`), one int64 per earlier copy for the new labels,
    and a graph of one edge per copy of each earlier layer a new pair
    names (16 bytes per edge, while it runs). The earlier nets are read,
    not kept: after this call the earlier answer can be dropped.

    CARRIED OVER: the ``evaluate_nets`` primary rings the earlier answer
    held (:func:`_renamed_rings`, one int64 per ring renamed) and the new
    layers' expanded copies (:meth:`CopyStreams.extended`), so a stage of
    a growing stack merges and expands only its new layer.
    """
    from davinci._port_p5_cmds import threads as resolve_threads

    old_layers, old_pairs, old_labels, n_old, old_copies = previous
    n_prev = len(old_layers)
    if old_copies.get("torn_sources") is None:
        return None
    threads = int(resolve_threads())
    plan = old_copies["plan"]
    added = sorted(set(pairs) - set(old_pairs))
    try:
        new = _expand_layers(layers[n_prev:], int(plan["ident"][int(plan["top"])]), threads)
        sub, sub_at = _join_new_pairs(old_copies["streams"], new[0], n_prev,
                                      added, threads)
    except (NotImplementedError, OverflowError, MemoryError, ValueError):
        return None
    dense, net_of_old, n_nets = _merged_nets(
        _host(old_copies["comp"]), old_copies["cbounds"], n_old, sub, sub_at,
        new[0], n_prev)
    cbounds = _copy_bounds(list(old_copies["cbounds"]), new[0])
    labels, torn, sources = _relabelled(old_labels, old_copies, net_of_old,
                                        dense, cbounds, new, _covers_of(layers))
    old_bounds = _host(old_copies["bounds"])
    counts = [int(b) - int(a) for a, b in zip(old_bounds[:-1], old_bounds[1:])] + new[2]  # loop-ok: layers
    held = old_copies["streams"].extended(layers, new[0], new[3])
    copies = _copies_record(plan, held, cbounds, dense, counts, torn, n_nets,
                            sources)
    copies["primary_rings"] = _renamed_rings(
        old_copies.get("primary_rings", {}), net_of_old)
    # the antenna totals of the earlier layers, summed into the new nets
    # (only the layers asked as a gate or a diode; the earlier dict is
    # emptied as it is read)
    copies["carried_layers"] = set(old_copies.get("carried_layers", ()))
    copies["kept_totals"] = _carried_totals(
        old_copies.get("kept_totals", {}), net_of_old, n_nets,
        copies["carried_layers"])
    return labels, n_nets, copies


def _carried_totals(kept, net_of_old, n_nets, carry):
    """The earlier extraction's kept antenna totals, summed into the new nets.

    Parameters
    ----------
    kept : dict
        Layer index to ``(area, perimeter, has_perimeter)``: int64 columns
        per EARLIER net (the perimeter None when it was not measured).
        Emptied as it is read, so one layer's two sets at most are alive.
    net_of_old : numpy.ndarray
        int64 new net of each earlier net.
    n_nets : int
        The new net count.
    carry : set of int
        The layers to carry; the others are dropped.

    Returns
    -------
    dict
        The carried layers, each column summed into its new net by the
        compiled ``port_p5_carry_totals`` (O(earlier nets) per column).

    Notes
    -----
    EXACT. An extension only merges nets, and two copies of one layer that
    touch are already one earlier net (every layer conducts within itself),
    so a merged net's totals are the sums of its earlier nets' totals --
    what a fresh merge would give.
    """
    from davinci import _kernel
    from davinci._port_p5_cmds import column, host

    rename = None
    out = {}
    for k in list(kept):  # loop-ok: layers
        area, total_perimeter, has_perimeter = kept.pop(k)
        if k not in carry:
            continue
        if rename is None:
            rename = host(net_of_old)
        out[k] = (column(_kernel.port_p5_carry_totals(area, rename, n_nets)),
                  None if total_perimeter is None else
                  column(_kernel.port_p5_carry_totals(total_perimeter, rename, n_nets)),
                  has_perimeter)
    return out


def _renamed_rings(primary_rings, net_of_old):
    """The earlier extraction's held primary rings, under the new nets.

    Parameters
    ----------
    primary_rings : dict
        Layer index to what ``Connectivity._native_primary`` held for it
        (``stream``, ``ctid``, ``net``, ``area``).
    net_of_old : numpy.ndarray
        int64 new net of each earlier net.

    Returns
    -------
    dict
        The same entries, sharing every column but ``net``, which is
        renamed. The rings stay valid: an extension only merges nets, and
        a layer's merged rings do not depend on how its touching rings are
        grouped. O(rings).
    """
    from davinci import _kernel

    out = {}
    for k, held in primary_rings.items():            # loop-ok: layers
        out[k] = dict(held, net=_column(_kernel.port_p5_gather(net_of_old, held["net"])))
    return out


def _join_new_pairs(old_streams, new_streams, n_prev, added, threads):
    """The C++ join of only the pairs an extension adds.

    Parameters
    ----------
    old_streams : CopyStreams
        The earlier extraction's copies (layers ``< n_prev``).
    new_streams : list of tuple
        The new layers' copies, in order.
    n_prev : int
        The earlier stack's layer count.
    added : list of tuple
        The new pairs, in registration indices.
    threads : int
        The OpenMP team.

    Returns
    -------
    numpy.ndarray
        int64 component per copy of the layers the new pairs name, those
        layers' copies concatenated in index order (no self-pair of an
        earlier layer is joined again: its touches are in its nets).
    dict
        Each named layer's first position in that array.
    """
    involved = sorted({k for pair in added for k in pair})  # loop-ok: pairs
    if not involved:
        return np.zeros(0, dtype=np.int64), {}
    joined = [old_streams.stream_once(k) if k < n_prev   # loop-ok: layers
              else new_streams[k - n_prev] for k in involved]
    local = {k: i for i, k in enumerate(involved)}   # loop-ok: layers
    links = [(local[a], local[b]) for a, b in added]  # loop-ok: pairs
    sub, _stats = _net_components(joined, links, threads)
    sub_at, at = {}, 0
    for k, stream in zip(involved, joined):          # loop-ok: layers
        sub_at[k] = at
        at += int(stream[2].shape[0])
    return sub, sub_at


def _merged_nets(old_dense, old_cb, n_old, sub, sub_at, new_streams, n_prev):
    """The earlier nets merged through the new join's components.

    Parameters
    ----------
    old_dense : numpy.ndarray
        int64 earlier net per earlier copy.
    old_cb : list of int
        The earlier copy bounds.
    n_old : int
        The earlier net count.
    sub, sub_at : numpy.ndarray, dict
        As :func:`_join_new_pairs` answers them.
    new_streams : list of tuple
        The new layers' copies.
    n_prev : int
        The earlier stack's layer count.

    Returns
    -------
    numpy.ndarray
        int64 net per copy of the whole stack, numbered as a fresh
        extraction numbers them.
    numpy.ndarray
        int64 new net of each earlier net.
    int
        The net count.

    Notes
    -----
    THE GRAPH: earlier nets 0..n_old-1, the join's components after them,
    one edge per earlier copy the join saw (its net to its component).
    Every component then holds an earlier net or a new copy, so each is a
    net. Work and memory O(edges + nets); 16 bytes per edge while built.
    """
    from davinci import _kernel

    keys = sorted(sub_at)
    return _kernel.port_p5_extend_components(
        old_dense, old_cb, n_old, sub, keys,
        [sub_at[k] for k in keys],  # loop-ok: layers
        [len(stream[2]) for stream in new_streams])  # loop-ok: layers


def _relabelled(old_labels, old_copies, net_of_old, dense, cbounds, new,
                covers=()):
    """Every layer's labels and torn rows after an extension.

    Parameters
    ----------
    old_labels : list of numpy.ndarray
        The earlier labels per layer (per row, or per copy where torn).
    old_copies : dict
        The earlier ``copies`` (``bounds``, ``cbounds``,
        ``torn_sources``).
    net_of_old : numpy.ndarray
        int64 new net of each earlier net.
    dense : numpy.ndarray
        int64 new net per copy of the whole stack.
    cbounds : list of int
        The new copy bounds.
    new : tuple of list
        ``(streams, sources, counts, inputs)`` of the new layers.
    covers : collection of int, optional
        The registration indices of the covers in the whole stack
        (:func:`_covers_of`).

    Returns
    -------
    tuple
        Labels per layer (as :func:`_rows_and_forks`), bool torn per row of
        the stack, and the torn layers' sources (:func:`_torn_sources`).

    Notes
    -----
    A ROW STAYS WHOLE WHEN NETS MERGE, so an earlier untorn layer's labels
    are only renamed; a torn layer's copies are read again, since its rows
    may have become whole (their nets merged into one). A COVER is answered
    per copy here too, earlier or new, exactly as :func:`stack_nets` answers
    it: its stored rows are not the rows its product readers see, so none
    of them is ever whole.
    """
    old_cb, old_sources = old_copies["cbounds"], old_copies["torn_sources"]
    from davinci import _kernel

    old_bounds = _host(old_copies["bounds"])
    old_counts = [int(b) - int(a) for a, b in zip(old_bounds[:-1], old_bounds[1:])]  # loop-ok: layers
    labels, torn, sources = [], [], {}
    for k, lab in enumerate(old_labels):             # loop-ok: layers
        if k not in old_sources:
            labels.append(_kernel.port_p5_gather(net_of_old, _host(lab)))
            torn.append(_kernel.facade_sequence(old_counts[k], "bool"))
            continue
        got, split = _rows_and_forks(
            dense[old_cb[k]:old_cb[k + 1]], [old_sources[k]],
            [old_counts[k]], [0, old_cb[k + 1] - old_cb[k]],
            (0,) if k in covers else ())
        labels += got
        torn.append(split)
        if not _kernel.port_p5_all_equal(split, 0):
            sources[k] = old_sources[k]
    n_prev = len(old_labels)
    new_labels, new_torn = _rows_and_forks(
        dense[cbounds[n_prev]:], new[1], new[2],
        [c - cbounds[n_prev] for c in cbounds[n_prev:]],  # loop-ok: layers
        {k - n_prev for k in covers if k >= n_prev})      # loop-ok: layers
    sources.update({n_prev + j: s for j, s in            # loop-ok: layers
                    _torn_sources(new[1], new_torn, new[2]).items()})
    return labels + new_labels, _kernel.port_p5_concat(torn + [new_torn], boolean=True), sources


def _stack_plan(layers):
    """The layout's flatten plan, built from the core and its placement tree.

    Parameters
    ----------
    layers : list of davinci.layer.Layer
        The registered layers, on one layout.

    Returns
    -------
    dict
        ``placement.host_plan`` of the first layer's layout.

    Notes
    -----
    The plan is a fact about the layout, so no layer is asked for it: asked
    of a route answer, it would read an unset slot and so build the layer's
    columns -- a cover registered first would merge all its images for it,
    which is what the deep stack exists to avoid.
    """
    from davinci.placement import host_plan

    return host_plan(layers[0]._layout)               # noqa: SLF001


def stack_nets(layers, pairs, *, strict=False):
    """Nets over the registered layers, flat, in C++ -- in the deep form.

    Parameters
    ----------
    layers : list of davinci.layer.Layer
        The registered layers, in registration order, on one layout.
    pairs : set of tuple
        The declared connections, a self-pair per layer.
    strict : bool
        Propagate native validation, coordinate and allocation errors. The
        command route uses this form; optional shortcut callers may decline.

    Returns
    -------
    tuple or None
        ``(labels, n_nets, copies)`` in the deep extraction's form, with
        every net resolved in the top cell; ``copies`` carries the copies
        per layer (``streams``, ``cbounds``), the copy labels (``comp``),
        the stored-row bounds and torn flags, the plan and the net frames
        (:func:`_copies_record`). None when the stack cannot be taken (see
        the module notes) and ``strict`` is off.
    """
    from davinci._port_p5_cmds import threads as resolve_threads

    if not layers or any(layer._layout is None for layer in layers):  # noqa: SLF001
        if strict:
            raise _attribution_error(next((layer for layer in layers if layer._layout is None), None))
        return None
    threads = int(resolve_threads())
    plan = _stack_plan(layers)
    # A MALFORMED DEVICE THRESHOLD IS THE USER'S ERROR, raised here: inside
    # the block below its ValueError would read as "the stack cannot be
    # taken" and hide it (a CPU run never reads the setting)
    _check_device_threshold()
    try:
        streams, sources, counts, inputs = _expand_layers(
            layers, int(plan["ident"][int(plan["top"])]), threads)
        links = sorted(set(pairs) | {(k, k) for k in range(len(layers))})  # loop-ok: layers
        dense, stats = _net_components(streams, links, threads)
    except (NotImplementedError, OverflowError, MemoryError, ValueError):
        if strict:
            raise
        return None
    n_nets = int(stats["nets"])
    cbounds = _copy_bounds([0], streams)
    labels, torn = _rows_and_forks(dense, sources, counts, cbounds, _covers_of(layers))
    # THE EXPANDED COPIES ARE NOT KEPT: each is expanded again when read
    held = CopyStreams(layers, streams, inputs, threads)
    copies = _copies_record(plan, held, cbounds, dense, counts, torn, n_nets,
                            _torn_sources(sources, torn, counts))
    return labels, n_nets, copies


def _expand_layers(layers, top_ct, threads):
    """Every layer's flat copies, as :func:`_layer_copies` answers them.

    Parameters
    ----------
    layers : list of davinci.layer.Layer
        The layers to expand, in order.
    top_ct : int
        The top cell's identity variant.
    threads : int
        The run's thread setting.

    Returns
    -------
    tuple of list
        ``(streams, sources, counts, inputs)``, one entry per layer.

    Raises
    ------
    NotImplementedError, OverflowError, MemoryError, ValueError
        As :func:`_layer_copies` refuses.
    """
    streams, sources, counts, inputs = [], [], [], []
    for layer in layers:                             # loop-ok: layers
        stream, src, rows, read = _layer_copies(layer, top_ct, threads)
        streams.append(stream)
        sources.append(src)
        counts.append(rows)
        inputs.append(read)
    return streams, sources, counts, inputs


def _copy_bounds(start, streams):
    """The first copy of each layer, the total last.

    Parameters
    ----------
    start : list of int
        The bounds so far (``[0]`` for a new stack); extended, not copied.
    streams : list of tuple
        ``(x, y, sizes)`` of the layers that follow.

    Returns
    -------
    list of int
        ``start`` with one bound more per stream.
    """
    for _x, _y, sizes in streams:                    # loop-ok: layers
        start.append(start[-1] + int(sizes.shape[0]))
    return start


def _copies_record(plan, streams, cbounds, dense, counts, torn, n_nets,
                   torn_sources):
    """The ``copies`` dict of a C++ extraction, in the deep form.

    Parameters
    ----------
    plan : dict
        The layout's flatten plan.
    streams : CopyStreams
        The layers' copies.
    cbounds : list of int
        First copy of each layer, the total last.
    dense : numpy.ndarray
        int64 net per copy.
    counts : list of int
        Stored rows per layer.
    torn : numpy.ndarray
        Bool per stored row of the stack.
    n_nets : int
        The net count.
    torn_sources : dict
        As :func:`_torn_sources` answers it.

    Returns
    -------
    dict
        What :func:`stack_nets` documents; every net resolved in the top
        cell (the frame columns are broadcast views of one value).
    """
    top = int(plan["top"])
    from davinci import _kernel

    from davinci._port_p5_cmds import retain_record

    bounds = _kernel.port_p5_ring_starts(counts)
    # the frame column is one value broadcast
    record = {
        "torn_sources": torn_sources, "streams": streams, "cbounds": cbounds,
        "comp": dense, "frame": np.broadcast_to(np.int64(top), (cbounds[-1],)),
        "bounds": bounds, "plan": plan, "torn": torn,
        "net_frame": _kernel.facade_sequence(n_nets, value=top),
    }
    return retain_record(record)


#: The ``nets`` answers this route extracted, each (weakly) to its
#: :class:`NetRegion`. A layer not here -- a select or a derivation of an
#: answer -- has no merged nets on the route, and its property-constrained
#: checks fall back.
_ANSWERS = weakref.WeakKeyDictionary()


class NetRegion:
    """One ``nets`` answer as the route's distance checks read it.

    Notes
    -----
    WHAT IS HELD. Until the first check: a callable answering the answer's
    flat rings and the net of each (views of what the extraction holds,
    plus one int64 per ring when the nets need a remap). During it: the
    rings once as int64 (16 bytes per vertex), read by the merge and by
    the net probe alike. After it: the
    merged region and the net of each merged polygon (8 bytes per
    polygon); the callable is dropped. A merge whose nets cannot be read
    is refused ONCE: the refusal is kept in their place, so every later
    check of the answer falls back at once instead of expanding and
    merging again to be refused again.

    ONE NET PER MERGED POLYGON. The extraction joins a layer's rings that
    share any point, and a merge joins only rings that share points, so
    every ring of a merged polygon carries one net;
    ``Region.labels_from_rings`` reads it from a ring that holds one of
    the polygon's vertices.
    """

    __slots__ = ("_rings", "_merged", "origin")

    def __init__(self, rings, origin):
        """Hold the callable that answers the rings and their nets.

        Parameters
        ----------
        rings : callable
            ``rings() -> (x, y, sizes, nets)``: the answer's flat ring
            stream (product convention, int64-compatible) and an int64 net
            per ring.
        origin : object
            The extraction's token: two answers' net ids name the same
            nets only when their tokens are one object.
        """
        self._rings = rings
        self._merged = None
        self.origin = origin

    def merged(self, key):
        """The merged region and the net of each of its polygons, built once.

        Parameters
        ----------
        key : int
            The region's layer key (``layer << 16 | datatype``).

        Returns
        -------
        tuple or None
            ``(region, nets)`` -- a merged ``davinci._kernel.Region`` and
            an int64 numpy array, one net per polygon row (hull order); None
            when the merge or its nets were refused (``ValueError``,
            ``ArithmeticError``, ``OverflowError`` from
            ``Region.labels_from_rings``; ``RuntimeError``, ``MemoryError``
            reading or expanding the rings), now or at an earlier check.
        """
        if self._merged is None:
            from davinci import _kernel

            try:
                x, y, sizes, nets = (_host(c) for c in self._rings())
                # ONE int64 STREAM FOR BOTH CALLS: each would otherwise
                # widen an int32 stream again (16 B per vertex each)
                x, y, sizes = _kernel.check_stream(x, y, sizes)
                region = _kernel.Region.from_rings(key, x, y, sizes,
                                                   merge=True)
                polygon_nets = region.labels_from_rings(x, y, sizes, nets)
            except (ValueError, ArithmeticError, OverflowError, RuntimeError,
                    MemoryError):
                polygon_nets = region = None
            # A REFUSAL IS KEPT as an answer: False, never retried
            self._merged = False if region is None else (region, _column(polygon_nets))
            self._rings = None
        return (self._merged[0], _host(self._merged[1])) if self._merged else None


def register_answer(answer, rings, origin):
    """Record a ``nets`` answer's flat rings for the route's checks.

    Parameters
    ----------
    answer : davinci.layer.Layer
        The answer ``Connectivity.nets`` returns.
    rings : callable
        As :class:`NetRegion` takes it.
    origin : object
        The extraction's token (:class:`NetRegion`).

    Returns
    -------
    None
        The record lives as long as the answer object does.
    """
    _ANSWERS[answer] = NetRegion(rings, origin)


def net_region(layer):
    """The route's record of a ``nets`` answer, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The answer itself, or the route's adoption of it.

    Returns
    -------
    NetRegion or None
        None for any layer the route did not extract as a ``nets`` answer.
    """
    from davinci.cpproute import CppLayer
    from davinci.layer import Layer

    if not isinstance(layer, Layer):
        return None
    found = _ANSWERS.get(layer)
    if found is None and isinstance(layer, CppLayer):
        source = object.__getattribute__(layer, "_source")
        if source is not None:
            found = _ANSWERS.get(source)
    return found
