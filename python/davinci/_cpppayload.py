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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""Native stored-row selection and joins carrying numeric measurements."""

from davinci import _kernel
from davinci._cppops import _kind


def select_rows(layer, rows):
    """Select stored polygon rows with their measurements, or refuse safely.

    Parameters
    ----------
    layer : CppLayer
        Stored or route-born polygons, optionally raw or carrying numeric properties.
    rows : array-like
        The caller's row positions.

    Returns
    -------
    Layer
        A clean-semantic reference with the receiver's clean state.
    """
    from davinci._hostforms import host_check_rings
    from davinci.cpproute import _host

    if _kind(layer) != "polygon" or layer._net is not None or callable(rows):
        raise NotImplementedError("stored selection requires polygons without nets")
    props = _kernel.NumericProps.from_props(layer._props, layer.size)
    within = _host(host_check_rings(rows, layer.size, "select"))
    if not layer._cpp_hollow():
        out = _stored_reference(layer, within)
        out._props = None if layer._props is None else props.select(within)
        return out
    region = layer._cpp_rows_region()
    if region.count() != layer.size:
        raise NotImplementedError("native import must preserve stored row numbering")
    merged = None if layer._clean else False
    out = layer._cpp_reference("select", region, within, region.select(within), merged=merged)
    out._clean = layer._clean
    out._props = None if layer._props is None else props.select(within)
    return out


def _stored_reference(layer, within):
    """Keep the stored owner's identity and initialize every reference slot.

    Parameters
    ----------
    layer, within : object
        The receiver and checked row positions.

    Returns
    -------
    Layer
        A reference resolving through its stored owner, with no geometry copy.
    """
    from davinci._command_bodies.layer import _select_rows
    from davinci.cpproute import count_route
    from davinci.layer import Layer

    base, _within, index = _select_rows(layer, within)
    ref = Layer("polygon_ref", layer._layer, layer._datatype, layout=layer._layout)
    ref._ref_base_id, ref._index_ref, ref._clean = base, index, layer._clean
    # Stored rows resolve through their owner on every read. A copied native
    # region would survive its release and could bypass its merged semantics.
    # Keep only the composed index: 8 bytes per selected row, no geometry.
    count_route("select")
    return ref


def join_rows(layer, other):
    """Join stored polygons or edge pairs without losing payloads.

    Parameters
    ----------
    layer, other : Layer
        Matching polygon or edge-pair operands.

    Returns
    -------
    Layer
        Native geometry and numeric properties in left-then-right order.
    """
    from davinci.cpproute import CppLayer, count_route
    from davinci.layer import Layer
    from davinci import flatness

    if layer._net is not None or other._net is not None:
        raise NotImplementedError("joining net-bearing rows requires net-frame composition")
    if _kind(layer) == "edge_pair" and (layer._props is not None or other._props is not None):
        raise NotImplementedError("edge-pair property semantics remain with the body")
    if _kind(layer) == "polygon" and any(
            not operand._cpp_hollow() and operand.size and not (
                flatness._is_flat_already(operand) or flatness._all_in_top(operand))
            for operand in (layer, CppLayer.adopt(other))):  # loop-ok: two operands
        raise NotImplementedError("stored join must retain deep row frames")
    mine = _kernel.NumericProps.from_props(layer._props, layer.size)
    theirs = _kernel.NumericProps.from_props(other._props, other.size)
    if _kind(layer) == "edge_pair":
        pairs = _kernel.PairRows.from_array(layer.edge_pair_array).join(other.edge_pair_array)
        out = Layer("edge_pair", layer._layer, layer._datatype,
                    edge_pair_array=pairs, layout=layer._layout)
        out._register(layer._layout.store, is_original=False)
        count_route("join")
    else:
        right = CppLayer.adopt(other)
        left_rows, right_rows = layer._cpp_rows_region(), right._cpp_rows_region()
        if left_rows.count() != layer.size or right_rows.count() != other.size:
            raise NotImplementedError("native import must preserve stored row numbering")
        region = left_rows.boolean(right_rows, "join")
        out = layer._cpp_answer("join", region, merged=False)
    if layer._props is not None or other._props is not None:
        out._props = mine.concat(theirs)
    out._raw = layer._raw
    return out
