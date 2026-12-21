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
"""Bind the net stack's native column casts and row answers."""


cdef object _netstack_native_form(arr):
    """A bool or integer array as one native-order dimension: the array itself when it is one.

    Another shape or a foreign byte order is copied once into that form (the
    same values); the caller reshapes the answer.
    """
    if arr.ndim == 1 and arr.dtype.isnative:
        return arr
    return np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("=")).reshape(-1)


def port_netstack_int64(values, *, bint typed=True, name="column"):
    """An integer column as an int64 ndarray: the input itself when it already is.

    Parameters
    ----------
    values : array-like
        A NumPy array, a compiled column or anything ``numpy.asarray`` takes.
    typed : bool, optional
        How a list, tuple or Python number is converted. True (the default)
        is ``numpy.asarray(values, dtype=numpy.int64)``, which refuses a
        value past int64 (``[2**63]`` raises NumPy's OverflowError); False
        is ``numpy.asarray(values)`` cast as an array is. An array or a
        compiled column converts the same either way.
    name : str, optional
        The column's name in the refusal of a value past int64.

    Returns
    -------
    numpy.ndarray
        The values as int64. An int64 array of native byte order comes back
        uncopied (any layout); a bool or integer column is converted in one
        native pass (another shape or a foreign byte order is first copied
        into a native column, and the answer keeps the input's shape); a
        float column takes the NumPy cast, which truncates. The answer's
        dtype is the C ``long long`` int64.

    Raises
    ------
    OverflowError
        ``"<name> holds a value outside int64"``: an unsigned 64 bit value
        past int64, flagged by the native pass, which never wraps it.
    """
    cdef list keep = []
    cdef P8Column column
    cdef shared_ptr[P8Buffer] answer
    if typed and type(values) in (list, tuple, int, float, bool):
        return np.asarray(values, dtype=np.int64)
    arr = np.asarray(values)
    if arr.dtype == np.int64:
        return arr
    if arr.dtype.kind not in "biu":
        return arr.astype(np.int64, copy=False)
    shape = arr.shape
    column = _p8_column(_netstack_native_form(arr), keep)
    try:
        with nogil:
            answer = netstack_widen_int64(column)
    except OverflowError:
        raise OverflowError(f"{name} holds a value outside int64") from None
    out = _p8_view(answer, False)
    return out if len(shape) == 1 else out.reshape(shape)


def port_netstack_uint32(values, *, name="column"):
    """An integer column as a NEW uint32 ndarray, each value checked to fit.

    Parameters
    ----------
    values : array-like
        A NumPy array or anything ``numpy.asarray`` takes.
    name : str, optional
        The column's name in the refusal of a value outside uint32.

    Returns
    -------
    numpy.ndarray
        The values as uint32, always a copy: a bool or integer column in one
        native pass (another shape or a foreign byte order is first copied
        into a native column, and the answer keeps the input's shape); a
        float column by the NumPy cast.

    Raises
    ------
    OverflowError
        ``"<name> holds a value outside uint32"``: a negative value or one
        past 2**32 - 1, flagged by the native pass, which never wraps it.
    """
    cdef list keep = []
    cdef P8Column column
    cdef shared_ptr[P8Buffer] answer
    arr = np.asarray(values)
    if arr.dtype.kind not in "biu":
        return arr.astype(np.uint32)
    shape = arr.shape
    column = _p8_column(_netstack_native_form(arr), keep)
    try:
        with nogil:
            answer = netstack_narrow_uint32(column)
    except OverflowError:
        raise OverflowError(f"{name} holds a value outside uint32") from None
    out = _p8_view(answer, False)
    return out if len(shape) == 1 else out.reshape(shape)


cdef bint _netstack_plain_rows(dense, sources, counts, cbounds, per_copy):
    """Whether the inputs are the ordinary shapes the one-call answer admits."""
    if (type(dense) is not np.ndarray or dense.ndim != 1 or dense.dtype not in (np.int64, np.int32)
            or type(sources) not in (list, tuple) or type(counts) not in (list, tuple)
            or type(cbounds) not in (list, tuple) or type(per_copy) not in (set, frozenset, list, tuple)):
        return False
    n = len(sources)
    if len(counts) < n or len(cbounds) < n + 1:
        return False
    for k in range(n):
        src = sources[k]
        if src is not None and (type(src) is not np.ndarray or src.ndim != 1
                                or src.dtype not in (np.int64, np.int32)):
            return False
    for value in counts[:n]:
        if type(value) is not int or not 0 <= value <= INT64_MAX:
            return False
    for value in cbounds[:n + 1]:
        if type(value) is not int:
            return False
    return True


def port_netstack_rows_and_forks(dense, sources, counts, cbounds, per_copy):
    """Per layer a net per stored row, or per copy where a row is torn; one native call.

    Parameters
    ----------
    dense : numpy.ndarray
        int64 net per copy, every layer's copies in registration order.
    sources : list
        Per layer: the stored row of each copy (int32 or int64), or None
        when its copies are its rows.
    counts : list of int
        Stored rows per layer.
    cbounds : list of int
        First copy of each layer, the total last.
    per_copy : collection of int
        Layers answered per copy whatever their rows' nets.

    Returns
    -------
    tuple or None
        ``(labels, torn)`` as the layer-by-layer ``port_p5_stack_rows`` and
        ``port_p5_concat`` answer: per layer the copies' label slice of
        ``dense`` (no source, or a torn row) or the int64 net per stored
        row; and the bool flag per stored row of the stack. None when an
        input is not an ordinary list, ndarray or int, which the caller
        answers layer by layer (its errors then arise in order).

    Raises
    ------
    ValueError, IndexError
        As ``port_p5_stack_rows`` refuses: the first layer to refuse wins.
    """
    cdef list hold = [], mines = []
    cdef vector[P5View] labels, srcs
    cdef vector[uint8_t] has_source, force
    cdef vector[int64_t] stored_rows
    cdef NetStackRows answer
    cdef Py_ssize_t k, n
    if not _netstack_plain_rows(dense, sources, counts, cbounds, per_copy):
        return None
    n = len(sources)
    for k in range(n):
        mine = dense[cbounds[k]:cbounds[k + 1]]
        mines.append(mine)
        labels.push_back(_p5_column(mine, hold))
        src = sources[k]
        has_source.push_back(src is not None)
        if src is None:
            srcs.push_back(P5View())
        else:
            srcs.push_back(_p5_column(src, hold))
        stored_rows.push_back(counts[k])
        force.push_back(k in per_copy)
    with nogil:
        answer = netstack_rows_all(labels, srcs, has_source, stored_rows, force)
    out = []
    for k in range(n):
        out.append(mines[k] if answer.use_labels[k] else _p5_take(answer.stored[k]))
    return out, _p5_take_flags(answer.torn)


def port_netstack_first_ring_order(roots, new_roots, int64_t groups):
    """Number merged components by the position of their first ring.

    Parameters
    ----------
    roots : array-like
        The merged component of each earlier net, in net order.
    new_roots : array-like
        The merged component of each new copy, in global order.
    groups : int
        The merged component count.

    Returns
    -------
    numpy.ndarray
        int64 rank per component, dense from 0: the components in the order
        of their first position in ``roots`` then ``new_roots``, those named
        by neither last in index order. What ``port_p5_first_ring_order``
        answers (and refuses, in the same order), by one scan instead of a sort.
    """
    cdef list hold = []
    cdef P5View rv = _p5_column(roots, hold), nv = _p5_column(new_roots, hold)
    cdef vector[int64_t] out
    with nogil:
        out = netstack_first_ring_rank(rv, nv, groups)
    return _p5_take(out)


def port_netstack_carry_totals(kept, net_of_old, int64_t nets, carry):
    """Sum the carried layers' per-net totals into the new nets, all in one call.

    Parameters
    ----------
    kept : mapping
        Layer index to ``(area, perimeter, has_perimeter)``: int64 columns per
        earlier net, the perimeter None when it was not measured. Not changed.
    net_of_old : array-like
        int64 new net of each earlier net.
    nets : int
        The new net count.
    carry : collection of int
        The layers to carry; the others are skipped (and never read).

    Returns
    -------
    dict
        For each carried layer in ``kept``'s order, ``(area, perimeter,
        has_perimeter)`` with every column summed into its new net and kept as
        a compiled column (the perimeter stays None where it was).

    Raises
    ------
    ValueError, OverflowError
        As ``port_p5_carry_totals`` refuses, column by column: the first
        refusal in layer order, area before perimeter, wins; a column that
        cannot be admitted is raised after the refusals of the columns before it.
    """
    cdef list hold = [], layers = []
    cdef vector[P5View] columns
    cdef vector[vector[int64_t]] sums
    cdef P5View remap, value
    cdef bint admitted = False
    cdef Py_ssize_t at
    failure = None
    try:
        for k, (area, perimeter, has_perimeter) in kept.items():  # loop-ok: layers
            if k not in carry:
                continue
            if not admitted:
                rename = np.asarray(net_of_old) if isinstance(net_of_old, PortP5Column) else net_of_old
            value = _p5_column(area, hold)
            if not admitted:
                remap = _p5_column(rename, hold)
                admitted = True
            columns.push_back(value)
            if perimeter is not None:
                value = _p5_column(perimeter, hold)
                columns.push_back(value)
            layers.append((k, perimeter is not None, has_perimeter))
    except Exception as error:
        failure = error
    if columns.size():
        with nogil:
            sums = netstack_carry_totals_all(columns, remap, nets)
    if failure is not None:
        raise failure
    out = {}
    at = 0
    for k, has_column, has_perimeter in layers:  # loop-ok: layers
        area = PortP5Column(_p5_take(sums[at]))
        at += 1
        perimeter = None
        if has_column:
            perimeter = PortP5Column(_p5_take(sums[at]))
            at += 1
        out[k] = (area, perimeter, has_perimeter)
    return out


def port_netstack_gather_rings(primary_rings, net_of_old):
    """Rename the nets of every held primary-ring entry through one column.

    Parameters
    ----------
    primary_rings : mapping
        Layer index to a mapping holding ``"net"``, the net of each ring.
    net_of_old : array-like
        int64 new net of each earlier net.

    Returns
    -------
    dict
        The same layers, each entry a copy of its mapping with ``"net"`` gathered
        through ``net_of_old`` and kept as a compiled column; every other value
        is shared. ``net_of_old`` is not read when there is no layer.

    Raises
    ------
    ValueError
        As ``port_p5_gather`` refuses, layer by layer: the first layer to
        refuse wins; one whose ``"net"`` cannot be read or admitted is raised
        after the refusals of the layers before it.
    """
    cdef list hold = [], layers = []
    cdef vector[P5View] indices
    cdef vector[vector[int64_t]] gathered
    cdef P5View values, index
    cdef bint admitted = False
    cdef Py_ssize_t at
    failure = None
    try:
        for k, held in primary_rings.items():  # loop-ok: layers
            nets = held["net"]
            if not admitted:
                values = _p5_column(net_of_old, hold)
                admitted = True
            index = _p5_column(nets, hold)
            indices.push_back(index)
            layers.append((k, held))
    except Exception as error:
        failure = error
    if indices.size():
        with nogil:
            gathered = netstack_gather_all(values, indices)
    if failure is not None:
        raise failure
    out = {}
    at = 0
    for k, held in layers:  # loop-ok: layers
        out[k] = dict(held, net=PortP5Column(_p5_take(gathered[at])))
        at += 1
    return out


cdef bint _netstack_held(value, bint none_ok):
    """Whether a layer's column is one the admission reads without running caller code."""
    return (type(value) is np.ndarray or type(value) is PortP5Column
            or (none_ok and value is None))


cdef bint _netstack_ordered(bounds, Py_ssize_t first, Py_ssize_t last, Py_ssize_t size) except *:
    """Whether bounds[first:last + 1] are ints, not decreasing, inside [0, size]."""
    cdef Py_ssize_t at
    previous = 0
    for at in range(first, last + 1):
        value = bounds[at]
        if type(value) is not int or value < previous or value > size:
            return False
        previous = value
    return True


cdef bint _netstack_plain_relabel(old_labels, old_sources, old_counts, old_cb, dense,
                                  new_sources, new_counts, cbounds, covers) except *:
    """Whether the inputs are the ordinary shapes the one-call relabelling admits."""
    cdef Py_ssize_t old_n, new_n, k
    if (type(dense) is not np.ndarray or dense.ndim != 1 or dense.dtype not in (np.int64, np.int32)
            or type(old_labels) not in (list, tuple) or type(old_sources) is not dict
            or type(old_counts) not in (list, tuple) or type(old_cb) not in (list, tuple)
            or type(new_sources) not in (list, tuple) or type(new_counts) not in (list, tuple)
            or type(cbounds) not in (list, tuple) or type(covers) not in (set, frozenset, list, tuple)):
        return False
    old_n, new_n = len(old_labels), len(new_sources)
    if (len(old_counts) < old_n or len(old_cb) < old_n + 1 or len(new_counts) < new_n
            or len(cbounds) < old_n + new_n + 1):
        return False
    for value in old_labels:
        if not _netstack_held(value, False):
            return False
    for value in old_sources.values():
        if not _netstack_held(value, True):
            return False
    for value in new_sources:
        if not _netstack_held(value, True):
            return False
    for value in covers:
        if type(value) is not int:
            return False
    for value in old_counts[:old_n]:
        if type(value) is not int or not 0 <= value <= INT64_MAX:
            return False
    for value in new_counts[:new_n]:
        if type(value) is not int or not 0 <= value <= INT64_MAX:
            return False
    for k in range(old_n):
        if k in old_sources and not _netstack_ordered(old_cb, k, k + 1, dense.shape[0]):
            return False
    return _netstack_ordered(cbounds, old_n, old_n + new_n, dense.shape[0])


def port_netstack_relabel(old_labels, old_sources, old_counts, old_cb, net_of_old, dense,
                          new_sources, new_counts, cbounds, covers):
    """Every layer's labels, torn rows and torn sources after an extension, one native call.

    Parameters
    ----------
    old_labels : list
        The earlier labels per layer: per stored row, or per copy where the layer is torn.
    old_sources : dict
        Layer index to its copies' stored rows, for the earlier torn layers.
    old_counts : list of int
        The earlier stored rows per layer.
    old_cb : list of int
        The earlier copy bounds.
    net_of_old : array-like
        int64 new net of each earlier net.
    dense : numpy.ndarray
        int64 new net per copy of the whole stack.
    new_sources, new_counts : list
        Per new layer: the stored row of each copy (or None) and its stored rows.
    cbounds : list of int
        The new copy bounds, the earlier layers' first.
    covers : collection of int
        The registration indices of the covers; their layers are answered per copy.

    Returns
    -------
    tuple or None
        ``(labels, torn, sources)``: a list of labels per layer (an earlier layer
        whose rows stayed whole renamed through ``net_of_old``; the others as
        ``rows_and_forks`` answers them: their copy-label slice of ``dense`` where
        a row is torn or there is no source, else the net per stored row), the
        bool flag per stored row of the stack, and the layers' sources that have a
        torn row. None when an input is not an ordinary list, dict, ndarray, native
        column or int: the caller then answers layer by layer, so a column that runs
        caller code when it is read is read after the layers before it were answered.

    Raises
    ------
    ValueError, IndexError
        As ``port_p5_gather`` and ``port_p5_stack_rows`` refuse: the first layer to
        refuse wins; a column that cannot be admitted is raised after the refusals
        of the layers before it.
    """
    cdef list hold = [], mines = []
    cdef vector[P5View] labels, srcs
    cdef vector[uint8_t] renamed, has_source, force
    cdef vector[int64_t] stored_rows
    cdef P5View values, label, source
    cdef NetRelabelled answer
    cdef bint admitted = False, whole
    cdef Py_ssize_t k, n_old, n_new, j
    if not _netstack_plain_relabel(old_labels, old_sources, old_counts, old_cb, dense,
                                   new_sources, new_counts, cbounds, covers):
        return None
    n_old, n_new = len(old_labels), len(new_sources)
    failure = None
    try:
        for k in range(n_old + n_new):  # loop-ok: layers
            src = None
            mine = None
            whole = k < n_old and k not in old_sources
            if whole:
                held = old_labels[k]
                if type(held) is PortP5Column:
                    held = np.asarray(held)
                if not admitted:
                    values = _p5_column(net_of_old, hold)
                    admitted = True
                label = _p5_column(held, hold)
                count = old_counts[k]
            else:
                if k < n_old:
                    src = old_sources[k]
                    mine = dense[old_cb[k]:old_cb[k + 1]]
                    count = old_counts[k]
                else:
                    j = k - n_old
                    src = new_sources[j]
                    mine = dense[cbounds[k]:cbounds[k + 1]]
                    count = new_counts[j]
                label = _p5_column(mine, hold)
            source = P5View() if src is None else _p5_column(src, hold)
            labels.push_back(label)
            srcs.push_back(source)
            renamed.push_back(whole)
            has_source.push_back(src is not None)
            stored_rows.push_back(count)
            force.push_back(k in covers)
            mines.append(mine)
    except Exception as error:
        failure = error
    if labels.size():
        with nogil:
            answer = netstack_relabel_all(values, labels, srcs, renamed, has_source,
                                          stored_rows, force)
    if failure is not None:
        raise failure
    out, kept = [], {}
    for k in range(n_old + n_new):  # loop-ok: layers
        out.append(mines[k] if answer.use_labels[k] else _p5_take(answer.columns[k]))
        if answer.torn_layer[k]:
            kept[k] = old_sources[k] if k < n_old else new_sources[k - n_old]
    return out, _p5_take_flags(answer.torn), kept


def port_netstack_summary(sizes, multiplicity=None, threshold=None):
    """What the net extraction knows of a layer before its stream is read.

    Parameters
    ----------
    sizes : array-like
        Integer vertex count per stored row.
    multiplicity : array-like, optional
        Copies of each stored row in the flat projection; None when every
        row is its own single copy.
    threshold : int, optional
        Vertices past which a ring is edge-indexed; the kernel's
        :data:`NET_INDEXED_RING_VERTICES` by default.

    Returns
    -------
    tuple of int
        ``(rings, vertices, banded_edges)`` of the layer's flat copies: the
        ring count, the vertex count and the vertices of the rings past the
        threshold (for the device admission's estimate). Exact: a copy has
        its stored row's vertices.

    Raises
    ------
    ValueError
        ``"summary: <m> multiplicities for <n> rows"`` when the two
        columns differ in length.
    """
    cdef list hold = []
    cdef P5View counts = _p5_column(sizes, hold), copies
    cdef bint weighted = multiplicity is not None
    cdef int64_t limit = <int64_t>c_net_indexed_ring_vertices if threshold is None else threshold
    cdef int64_t rings = 0, vertices = 0, banded = 0, s, m
    cdef size_t i, n = counts.size()
    if weighted:
        copies = _p5_column(multiplicity, hold)
        if copies.size() != n:
            raise ValueError(f"summary: {copies.size()} multiplicities for {n} rows")
    with nogil:
        for i in range(n):
            s = counts[i]
            m = copies[i] if weighted else 1
            rings += m
            vertices += m * s
            if s > limit:
                banded += m * s
    return rings, vertices, banded
