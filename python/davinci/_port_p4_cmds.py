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
"""Native distance expression and edge-pair filtering interfaces."""

from davinci import _kernel

COMMANDS = ("drc", "with_distance", "without_distance")
KEYWORD_COMMANDS = ("drc",)


def _window(bounds, dbu):
    """Parse the public exact or half-open distance window.

    Parameters
    ----------
    bounds, dbu : tuple, int
        Micron bounds and database units per micron.

    Returns
    -------
    tuple
        Integer lower and upper bounds, -1 for an open upper bound.
    """
    import math

    from davinci.checks import length_threshold

    if len(bounds) not in (1, 2):
        raise TypeError("a per-row filter takes one bound or two (min, max)")
    exact = len(bounds) == 1
    if exact and bounds[0] is not None and math.isinf(float(bounds[0])):
        raise ValueError("the exact form takes a value, not an open bound")
    lo, hi = (bounds[0], bounds[0]) if exact else bounds
    for value in (lo, hi):  # loop-ok: two arguments
        if value is not None and not math.isinf(float(value)) and float(value) < 0:
            raise ValueError("a distance filter takes no negative bound")
    lo = 0 if lo is None or math.isinf(float(lo)) else length_threshold(lo, dbu)
    hi = -1 if hi is None or math.isinf(float(hi)) else length_threshold(hi, dbu)
    return lo, lo + 1 if exact else hi


def special_check(layer, where, other, args, kwargs):
    """Handle comparison keywords and the foreign operand before dispatch.

    Parameters
    ----------
    layer, where, other, args, kwargs
        Public check arguments.

    Returns
    -------
    Layer or None
        Special result, or None for ordinary checks.
    """
    from davinci.checks import Flag

    if "filtering_option" in kwargs:
        return filtered_check(layer, where, other, args, kwargs)
    if isinstance(other, Flag) and other.name == "foreign":
        if where not in ("separation", "sep"):
            raise TypeError(
                f"{where} against davinci.foreign is not "
                f"implemented: only separation's scanner has the "
                f"foreign scheme (it is the isolated scanner); the "
                f"{where} relation has no per-shape self-exclusion "
                f"path yet, and running it against the merged layer "
                f"would count each shape against itself")
        return layer._cpp_distance("isolated", None, args, kwargs)
    _validate_check(layer, where, other, args, kwargs)
    return None


def _validate_check(layer, where, other, args, kwargs):
    """Refuse malformed calls at the interface before any geometry runs.

    Parameters
    ----------
    layer, where, other, args, kwargs
        Public distance arguments.

    Returns
    -------
    None
        Validated, otherwise raises the public refusal.
    """
    from davinci.checks import (_COMMANDS, _parse_options, _refuse,
                                _refuse_raw, _require_nets, length_threshold)
    from davinci.layer import Layer

    name = "separation" if where == "sep" else where
    value, opts = _parse_options(name, args, kwargs)
    kind = layer.lay_type.removesuffix("_ref")
    if kind not in ("polygon", "edge"):
        raise TypeError(f"{where} takes a polygon or edge layer, got {layer.lay_type!r}")
    _refuse_raw(layer, name, "receiver")
    _refuse(name, opts, kind == "edge", _COMMANDS[name][3])
    if other is not None:
        if not isinstance(other, Layer):
            raise TypeError(f"{where} needs a Layer as the other layer, got {type(other).__name__}")
        _refuse_raw(other, name, "other layer")
        if other.lay_type.removesuffix("_ref") != kind:
            raise TypeError(f"{where} needs the same type on both sides: "
                            f"the receiver holds {kind} rows and the other "
                            f"layer holds {other.lay_type.removesuffix('_ref')} rows")
    d = length_threshold(value, layer._dbu())
    if d < 0:
        raise ValueError(f"{where} takes a non-negative distance, got {value}")
    if d > (1 << 30):
        raise OverflowError(f"{where}: distance is past the proven 2**30 dbu bound")
    if opts.props is not None:
        _require_nets(where, opts.props, layer, other)


def filtered_check(layer, where, other, args, kwargs):
    """Translate a filtering keyword to the same bounded check as drc.

    Parameters
    ----------
    layer, where, other, args, kwargs
        The check receiver, name, partner and public arguments.

    Returns
    -------
    Layer
        Native markers or edges.
    """
    from fractions import Fraction

    from davinci.checks import _parse_options
    from davinci.drcexpr import CheckExpr, bounds_of

    name = "separation" if where == "sep" else where
    options = dict(kwargs)
    option = options.pop("filtering_option")
    value, parsed = _parse_options(name, args, options)
    if parsed.negative:
        raise TypeError(f"{where}: `negative` and filtering_option="
                        f"{option!r} both decide the polarity; give one of them")
    bounds = bounds_of(name, option, value)
    markers = tuple(a for a in args if not isinstance(a, (int, float, Fraction)))
    return _check_expression(layer, CheckExpr(name, other, markers, options, bounds))


def _check_expression(layer, expression):
    """Run a bounded check using native whole-column kernels.

    Parameters
    ----------
    layer, expression : Layer, CheckExpr
        Receiver and configured comparison.

    Returns
    -------
    Layer
        Pair markers for one bound, edges for two bounds.
    """
    from fractions import Fraction

    from davinci.checks import _parse_options

    _parse_options(expression.check, expression.args, expression.kwargs, need_value=False)
    bounds = expression.bounds
    below, start = bounds.limits_dbu(layer._dbu())
    if max(v for v in (below, start) if v is not None) > (1 << 30):
        raise OverflowError("drc: distance is past the proven 2**30 dbu bound")
    name = expression.check
    other = expression.other
    if below is None or start is None:
        options = dict(expression.kwargs)
        options["negative"] = below is None
        value = Fraction(start if below is None else below, layer._dbu())
        return layer._cpp_distance(name, other, (value,) + expression.args, options)
    return _two_bound_expression(layer, expression, below, start)


def net_record(layer):
    """Bind extraction records, flat labels or globally unambiguous deep labels.

    Parameters
    ----------
    layer : Layer or None
        Net-carrying operand.

    Returns
    -------
    NetRegion or None
        A native merge/label reader; reused local frames need their retained record.
    """
    from davinci import flatness
    from davinci.cppnets import NetRegion, net_region

    record = net_region(layer)
    if record is not None or layer is None:
        return record
    if layer._net is None:
        return None
    if not (flatness._is_flat_already(layer) or flatness._all_in_top(layer)):
        return _top_net_record(layer)

    def rings():
        """Supply handles to aligned raw rings and their net column.

        Returns
        -------
        tuple
            Coordinates, row sizes and net labels.
        """
        x, y, sizes, _offsets = layer._host_row_vertices()
        return x, y, sizes, layer._net

    return NetRegion(rings, None)


def _top_net_record(layer):
    """Project labels whose resolution cells have one placed occurrence.

    Parameters
    ----------
    layer : Layer
        A derived carrier whose original extraction record is absent.

    Returns
    -------
    NetRegion or None
        Native rings with labels gathered through the projection's source ids;
        None when a net's resolution cell is reused or the tree cannot place it.
    """
    from davinci.cppnets import NetRegion
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan

    if layer._net_frame is None or not can_flatten_natively(layer._layout):
        return None
    plan = host_plan(layer._layout)
    if not _kernel.port_p4_singleton_nets(layer._net, layer._net_frame, plan["_flat_multiplicity"]):
        return None
    columns = _kernel.port_p4_net_columns(layer)
    if columns is None:
        return None

    def rings():
        """Pass retained row columns and native source ids through one projection.

        Returns
        -------
        tuple
            Projected rings with their unchanged top-resolved net labels.
        """
        return _kernel.port_p4_project_net_rings(plan["_tree"], columns, layer._net, _memory_box_bytes())

    return NetRegion(rings, None)


def _expression_operands(layer, expression, plan):
    """Bind merged regions and optional net columns for two bounds.

    Parameters
    ----------
    layer, expression, plan
        Receiver, expression metadata and native options.

    Returns
    -------
    tuple or None
        Regions and aligned net columns, or an unsupported net carrier.
    """
    from davinci.cpproute import _key

    other = expression.other
    if plan.net_match == "any" and not plan.copy_props:
        return layer._cpp_region(), None if other is None else layer.adopt(other)._cpp_region(), None, None
    mine, theirs = net_records(layer, other, plan.copy_props)
    if mine is None or (other is not None and theirs is None):
        return None
    a = mine.merged(_key(layer), owned=True)
    b = (None, None) if other is None else theirs.merged(_key(other), owned=True)
    return None if a is None or b is None else (a[0], b[0], a[1], b[1])


def net_records(layer, other=None, copy_props=False):
    """Bind paired records with a shared interpretation of local labels.

    Parameters
    ----------
    layer, other : Layer
        Net-carrying operands; the second may be absent.
    copy_props : bool
        Keep original labels; reused local identities cannot be copied here.

    Returns
    -------
    tuple
        Native ring readers, or None for an unsupported operand.
    """
    from davinci.cppnets import net_region

    mine = net_record(layer)
    theirs = None if other is None else net_record(other)
    if (mine is not None and (other is None or theirs is not None)
            and (copy_props or not _unshared_deep_nets(layer, other))):
        return mine, theirs
    if copy_props or net_region(layer) is not None:
        return None, None
    if other is not None:
        if other._layout is not layer._layout or net_region(other) is not None:
            return None, None
    scope = None
    if layer._net_frame is None or (other is not None and other._net_frame is not layer._net_frame):
        scope = _shared_local_scope(layer, other)
        if scope is None:
            return None, None
    if scope is None:
        return _paired_local_records(layer, other)
    return _local_net_record(layer, scope), None if other is None else _local_net_record(other, scope)


def _paired_local_records(layer, other):
    """Prove reused ancestor labels have one shared row owner before projection.

    Parameters
    ----------
    layer, other : Layer
        Derived operands sharing one resolution table.

    Returns
    -------
    tuple
        Native readers, or two absent readers when the proof declines.
    """
    from davinci.placement import can_flatten_natively, host_plan

    if layer._net is None or not can_flatten_natively(layer._layout):
        return None, None
    columns = _kernel.port_p4_net_columns(layer, owned=True, owners_only=True)
    partner = None if other is None else _kernel.port_p4_net_columns(other, owned=True, owners_only=True)
    if columns is None or (other is not None and (partner is None or other._net is None)):
        return None, None
    frames = _kernel.port_p4_row_net_frames(
        host_plan(layer._layout), columns, layer._net, layer._net_frame,
        partner, None if other is None else other._net, owned=True)
    if frames is None:
        return None, None
    return _local_net_record(layer, frames=frames), None if other is None else _local_net_record(other, frames=frames)


def _unshared_deep_nets(layer, other):
    """Keep independent frame tables separate before accepting singleton labels.

    Parameters
    ----------
    layer, other : Layer
        Net carriers; the second may be absent.

    Returns
    -------
    bool
        Derived deep operands whose tables do not establish one namespace.
    """
    from davinci import flatness
    from davinci.cppnets import net_region

    if other is None or other._net_frame is layer._net_frame:
        return False
    if net_region(layer) is not None or net_region(other) is not None:
        return False
    return any(not (flatness._is_flat_already(operand) or flatness._all_in_top(operand))
               for operand in (layer, other))  # loop-ok: two operands


def _shared_local_scope(layer, other):
    """Prove both operands agree on a row owner for each unframed label.

    Parameters
    ----------
    layer, other : Layer
        Net carriers; the second may be absent.

    Returns
    -------
    tuple or None
        Shared owner scope and label stride, or an unsupported scope.
    """
    from davinci.placement import can_flatten_natively, host_plan

    if layer._net is None or not can_flatten_natively(layer._layout):
        return None
    columns = _kernel.port_p4_net_columns(layer, owned=True, owners_only=True)
    partner = None if other is None else _kernel.port_p4_net_columns(other, owned=True, owners_only=True)
    if columns is None or (other is not None and (partner is None or other._net is None)):
        return None
    return _kernel.port_p4_local_scope(
        host_plan(layer._layout), columns, layer._net, partner, None if other is None else other._net)


def _local_net_record(layer, scope=None, frames=None):
    """Project row-local labels, including proved single lifts to ancestor frames.

    Parameters
    ----------
    layer : Layer
        A derived carrier without its native extraction record.
    scope : tuple or None
        Proven shared label-owner scope and stride for absent frame tables.
    frames : array or None
        Execution frames established by the paired native owner/path proof.

    Returns
    -------
    NetRegion or None
        Cached native merge; unsupported frame relationships decline.
    """
    import numpy as np

    from davinci.cpproute import _key, _width
    from davinci.cppnets import NetRegion
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan

    if layer._net is None or not can_flatten_natively(layer._layout):
        return None
    plan = host_plan(layer._layout)
    columns = _kernel.port_p4_net_columns(layer, owned=True)
    if columns is None:
        return None

    # The shared reader's cache holds our already-scoped native merge.
    record = NetRegion(None, None)
    try:
        projected = _kernel.port_p4_local_net_rings(
            plan, columns, layer._net,
            (layer._net_frame if frames is None else frames) if scope is None else None, _memory_box_bytes(),
            narrow=_width(layer._layout) == np.int32,
            scope_cell=-1 if scope is None else scope[0], label_stride=0 if scope is None else scope[1], owned=True)
        record._merged = _kernel.port_p4_merge_net_rings(_key(layer), *projected, owned=True)
    except (ValueError, ArithmeticError, OverflowError, RuntimeError, MemoryError):
        record._merged = False
    return record


def _two_bound_expression(layer, expression, below, start):
    """Compute equality/window subtraction or the inequality union natively.

    Parameters
    ----------
    layer, expression, below, start
        Receiver, comparison and integer distances.

    Returns
    -------
    Layer
        Edges from native attributed marker intervals.
    """
    from fractions import Fraction

    from davinci._cppchecks import plan_distance_check
    from davinci.checks import _parse_options
    from davinci.cpproute import count_route

    name = expression.check
    args = (Fraction(below, layer._dbu()),) + expression.args
    _value, opts = _parse_options(name, args, expression.kwargs)
    _validate_check(layer, name, expression.other, args, expression.kwargs)
    if expression.bounds.mode_or and opts.props is not None:
        raise ValueError(f"{name}: a negative answer names no pair to constrain")
    plan = plan_distance_check(layer, name, args, expression.kwargs, nets=opts.props is not None)
    if layer.lay_type.removesuffix("_ref") == "edge" and plan is not None:
        return _edge_bound_expression(layer, expression, plan, below, start)
    operands = None if plan is None else _expression_operands(layer, expression, plan)
    if operands is None:
        return layer._cpp_fallback("drc", expression)
    mine, theirs, mine_nets, their_nets = operands
    both = name in ("width", "notch", "space", "isolated")
    rows = _kernel.port_p4_expression(
        mine, theirs, plan, below, start,
        expression.bounds.mode_or, both, mine_nets, their_nets, owned=True)
    count_route(name)
    return _comparison_edges(layer, rows)


def _comparison_edges(layer, rows):
    """The comparison's edges as their own flat edge owner, in the receiver's coordinate width.

    Returns
    -------
    Layer
        Generated edges attributed to the top cell.

    Notes
    -----
    THE EDGES ARE IN THE TOP CELL'S FRAME, so the report attributes them to the
    top cell, as every flat-generated edge and pair is. Borrowing the receiver's
    report owner (its row zero) put every edge of a hierarchical receiver under
    the cell of that row while keeping the top frame's coordinates: a reader
    that flattens the report placed each edge once per placement of that cell
    (GF180 EF.02, ``plfuse.drc(width != 0.18.um)``: 774 markers against the
    reference's 434). The receiver's coordinate width is kept.
    """
    from davinci.layer import Layer

    out = Layer.from_edge_array(layer, rows.edge_array(layer.coord_dtype, True))
    out._edge_owner_id = out.lay_id
    return out


def _edge_bound_expression(layer, expression, plan, below, start):
    """Hand edge handles to the compiled interval expression evaluator.

    Parameters
    ----------
    layer, expression, plan, below, start
        Validated receiver, comparison, options and integer bounds.

    Returns
    -------
    Layer
        Directed subject edges selected by the comparison.
    """
    from davinci.cpproute import _edge_layer, count_route

    mine = distance_edges(layer)
    theirs = None if expression.other is None else distance_edges(expression.other)
    # A one-layer check (width, space, ...) relates two edges of the SAME set:
    # its pairs are symmetric, so the marker reader takes both edges -- the
    # polygon form's rule (_two_bound_expression) and the reference's
    # EdgePairToFirstEdgesProcessor on a symmetric pair. Reading the first edge
    # only made the answer depend on which edge the scanner met first, i.e. on
    # the input order.
    rows = _kernel.port_p4_edge_expression(
        mine, theirs, plan, below, start,
        expression.bounds.mode_or, expression.check in ("width", "notch", "space", "isolated"), owned=True)
    count_route(expression.check)
    return _edge_layer(layer, rows)


def distance_edges(layer):
    """Bind flat handles or project attributed deep edge rows in compiled calls.

    Parameters
    ----------
    layer : Layer
        An edge owner or reference, including stored point edges.

    Returns
    -------
    Edges
        Directed edges in the top frame, with points retained.
    """
    from davinci import flatness
    from davinci.cpproute import _key, edges_of
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan

    if not flatness._deep_edge_owner(layer):
        return edges_of(layer)
    if not can_flatten_natively(layer._layout):
        raise NotImplementedError("edge distance needs a native placement tree")
    base = layer._refbase()
    variants = layer._edge_variants if base is None else base.edge_variants
    try:
        rows = _kernel.port_p4_project_edges(
            host_plan(layer._layout), layer.edge_array, variants,
            layer._index_ref, _memory_box_bytes(), owned=True)
    except (ValueError, RuntimeError, OverflowError) as exc:
        raise NotImplementedError(str(exc)) from exc
    return rows.edges(_key(layer))


class Mixin:
    """Additional distance commands on the compiled route."""

    __slots__ = ()

    def drc(self, expression):
        """Run a comparison over a polygon receiver.

        Parameters
        ----------
        expression : CheckExpr or LengthExpr
            Configured distance or length expression.

        Returns
        -------
        Layer
            Native markers or selected edges.
        """
        from davinci.drcexpr import CheckExpr, LengthExpr
        from davinci.cpproute import count_route

        self._require_kind("polygon")
        if not isinstance(expression, (CheckExpr, LengthExpr)):
            raise TypeError(
                f"drc takes a davinci check expression -- "
                f"`davinci.width < 0.5`, "
                f"`davinci.enclosing(b, davinci.projection) == 0.2`, "
                f"`davinci.length > 50` -- not "
                f"{type(expression).__name__}")
        if expression.bounds is None:
            check = "length" if isinstance(expression, LengthExpr) else expression.check
            if isinstance(expression, LengthExpr):
                raise TypeError("drc: `length` needs a comparison, as in "
                                "`drc(davinci.length > 50)`")
            raise TypeError(f"drc: {check} needs a comparison, "
                            f"as in `drc(davinci.{check} < 0.5)`")
        if isinstance(expression, LengthExpr):
            result = self._length_expression(expression.bounds)
        else:
            result = _check_expression(self, expression)
        count_route("drc")
        return result

    def _pair_distance_filter(self, bounds, negate):
        """Filter pair rows and their symmetry flags in one native call.

        Parameters
        ----------
        bounds, negate : tuple, bool
            Distance window and complement flag.

        Returns
        -------
        Layer
            Selected pairs, with their original symmetry.
        """
        from davinci.arrays import EdgePairArray
        from davinci.cpproute import count_route
        from davinci.layer import Layer
        from davinci.props import Props

        self._require_kind("edge_pair")
        lo, hi = _window(bounds, self._dbu())
        props = self._props
        array, nets, selected = _kernel.port_p4_distance_filter(
            self.edge_pair_array, lo, hi, negate, self._net,
            _kernel.port_p4_filter_properties(props), owned=True)
        result = Layer.from_edge_pairs(self, EdgePairArray._from_native(array))
        result._net, result._net_frame = nets, self._net_frame
        if isinstance(selected, Props):
            result._props = selected
        elif props is not None:
            result._props = Props(result.size)
            for name, column in selected.items():  # loop-ok: property columns
                result._props.put(name, column)
        count_route("without_distance" if negate else "with_distance")
        return result

    def with_distance(self, *bounds):
        """Keep pairs inside an exact or half-open distance window.

        Returns
        -------
        Layer
            Selected pairs.
        """
        return self._pair_distance_filter(bounds, False)

    def without_distance(self, *bounds):
        """Keep pairs outside an exact or half-open distance window.

        Returns
        -------
        Layer
            Selected pairs.
        """
        return self._pair_distance_filter(bounds, True)
