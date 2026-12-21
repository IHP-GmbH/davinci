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
"""Native selections, polygon filters and scalar measurements."""
from fractions import Fraction
import math

from davinci import _kernel


def window(bounds, dbu=1, power=0):
    """Parse a scalar rule window using exact decimal conversion.

    Parameters
    ----------
    bounds : tuple
        One exact value or two half-open bounds.
    dbu, power : int
        Database units per micron and dimensional exponent.

    Returns
    -------
    tuple
        Exact native bounds and upper inclusivity.
    """
    if len(bounds) not in (1, 2):
        raise TypeError(f"a per-row filter takes one bound (the exact form) or two (min, max) -- got {len(bounds)}")
    exact = len(bounds) == 1
    if exact and isinstance(bounds[0], float) and math.isinf(bounds[0]):
        raise ValueError("the exact form of a per-row filter takes a value, not an open bound -- write the two-bound form for that")
    pair = (bounds[0], bounds[0]) if exact else bounds
    values = []
    for value in pair:  # loop-ok: two rule parameters
        if value is None or isinstance(value, float) and math.isinf(value):
            values.append(None)
        else:
            f = Fraction(str(value)) * dbu ** power
            if power:
                sign = -1 if f < 0 else 1
                f = sign * ((2 * abs(f.numerator) + f.denominator) // (2 * f.denominator))
            values.append(str(f))
    return values[0], values[1], exact


def kind(layer):
    """Read the public geometry kind without resolving rows.

    Returns
    -------
    str
        Polygon, edge, edge_pair or text.
    """
    return layer._lay_type.removesuffix("_ref")


def _stored_column(array, name):
    """Admit the live storage of a read or its caller-supplied replacement.

    Returns
    -------
    object
        A pinned native input or the value supplied by a foreign accessor.
    """
    from davinci.arrays import PolygonArray, TextArray
    from davinci.store import StoredLayer

    if type(array) in (PolygonArray, TextArray, StoredLayer) and isinstance(
            getattr(type(array), name, None), _kernel.ReadColumnSlot):
        return getattr(array, "_buffer_" + name)
    return getattr(array, name)


def _flat_area_columns(layer):
    """Read the four native ring columns of a flat owner at its original width.

    Returns
    -------
    tuple
        Pinned read columns or the receiver's host row projection.
    """
    from davinci.cpproute import CppLayer
    from davinci.layer import Layer

    if (type(layer) is CppLayer and CppLayer._host_row_vertices is Layer._host_row_vertices
            and layer._lay_type == "polygon" and layer._ref_base_id is None
            and getattr(layer._layout, "coord_width", None) == "int32"
            and all(type(getattr(CppLayer, name)) is _kernel.ReadColumnSlot
                    for name in ("_x", "_y", "_sizes", "_offsets"))):
        layer._require_kind("polygon")
        columns = (layer._buffer_x, layer._buffer_y, layer._buffer_sizes, layer._buffer_offsets)
        if all(type(column) is _kernel._PinnedColumn for column in columns):
            return columns
    return layer._host_row_vertices()


def expression_shape(node):
    """Validate a scalar shape measurement path.

    Returns
    -------
    str
        The native measurement name.
    """
    from davinci.expressions import ExpressionError
    words = []
    while node[0] == "attr":
        words.append(node[2])
        node = node[1]
    word = ".".join(reversed(words))
    if node != ("name", "shape") or word not in ("area", "perimeter", "holes", "bbox.width", "bbox.height"):
        raise ExpressionError("unknown shape measurement")
    return word


def text_args(args, where):
    """Validate text patterns and output modes as scalar interface parameters.

    Parameters
    ----------
    args, where : object
        Caller parameters and command name.

    Returns
    -------
    tuple
        Pattern, glob flag and output mode.
    """
    from davinci.selects import Pattern, OutputMode
    want, glob, mode = None, True, None
    for item in args:  # loop-ok: command parameters
        if isinstance(item, str):
            if want is not None:
                raise TypeError(f"{where} takes one pattern")
            want = item
            continue
        if isinstance(item, Pattern):
            if want is not None:
                raise TypeError(f"{where} takes one pattern")
            want, glob = item.value, item.as_glob
            continue
        if isinstance(item, OutputMode):
            if mode is not None:
                raise TypeError(f"{where} takes one output mode")
            mode = item.name
            continue
        raise TypeError(f"{where}: unexpected argument {item!r}")
    if mode == "as_dots":
        raise NotImplementedError(f"{where}(as_dots) is not implemented: no deck site, and a generated edge layer carries the polygon owner of its source, which a label layer has not got")
    return want, glob, mode


def direction(degrees, limit, exact=False, where="with_angle"):
    """Translate one scalar angular bound into an exact integer direction.

    Parameters
    ----------
    degrees, limit, exact, where : object
        Angular parameter, native precision limit and exact-match flag.

    Returns
    -------
    tuple
        Cosine and sine direction components.
    """
    exacts = {-90: (0, -1), -45: (1, -1), 0: (1, 0), 45: (1, 1), 90: (0, 1)}
    if degrees in exacts:
        return exacts[degrees]
    if exact:
        raise NotImplementedError(f"{where}({degrees}) needs an angle with a rational tangent -- one of {sorted(float(v) for v in exacts)}. An exact match against any other angle has no integer test, and a float one misclassifies at coordinate magnitude")
    if not -90 <= degrees <= 90:
        raise ValueError("an angle must lie within [-90, 90]")
    tangent = math.tan(math.radians(degrees))
    if abs(tangent) <= 1:
        f = Fraction(tangent).limit_denominator(limit)
        return f.denominator, f.numerator
    f = Fraction(1 / tangent).limit_denominator(limit)
    return abs(f.numerator), f.denominator if f.numerator >= 0 else -f.denominator


def count_bounds(counts, name):
    """Validate counted selector parameters without executing geometry.

    Parameters
    ----------
    counts, name : object
        Optional integer counts and command name.

    Returns
    -------
    tuple
        Inclusive lower and upper native bounds.
    """
    if len(counts) > 2:
        raise TypeError(f"{name} takes one layer and at most two counts -- got {len(counts)} counts")
    for value in counts:  # loop-ok: count parameters
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name}: a count is a plain integer -- got {value!r}")
        if value < 1:
            raise ValueError(f"{name}: count must be a positive, non-zero number")
    return (counts[0] if counts else 1), (counts[1] if len(counts) == 2 else (1 << 63) - 1)


def _p3_no_copy_shares_area(source, other, argument):
    """Whether it is PROVED that no placed receiver copy shares area with an argument copy.

    Parameters
    ----------
    source : Layer
        The clean deep receiver (its rows are merged polygons, so each has
        area).
    other, argument : Layer
        The argument as the caller was given it, and its route layer.

    Returns
    -------
    bool
        True when the deep ``and`` of the two, answered in the cells by the
        compiled lift (``_cppresolve.lifted`` -> ``hier/lift_clip.cpp``),
        is empty; False when it is not, or when the lift does not take the
        pair (the caller then resolves, as before).

    Notes
    -----
    1.2.0's early exit (7e98fa4d ``python/davinci/hier/selects.py``
    ``deep_inside_select`` 631-636 and ``_copies_may_be_inside`` 498-560):
    a receiver copy with area inside the argument shares area with one of
    the argument's copies, so when none shares area no copy is inside, and
    the resolve of the combined operand at the exact contact map is not
    needed. 1.2.0 asked the question with the box searches of the deep
    ``and`` (``hier.lift.rows_share_area``); here the deep ``and`` itself
    answers it -- the same descent and context searches in C++, then the
    exact boolean on their candidates, nothing merged, resolved or
    projected flat. On caravel_1800c979's PL.6 (85 k corner boxes, about
    4 M images, against comp) the resolve ran past 500 s for an empty
    answer.
    """
    from davinci._cppfilters import product_of
    from davinci._cppresolve import REFUSED, lifted

    partner = product_of(other)
    for candidate in (partner, argument):  # loop-ok: the argument's two forms
        if candidate is None:
            continue
        try:
            met = lifted("and", source, candidate)
        except (NotImplementedError, ValueError, OverflowError):
            met = None
        if met is not None and met is not REFUSED:
            return met.size == 0
    return False


def _p3_combined_operand(source, argument, plan):
    """Both layers' rows as one hand-built polygon owner, subject rows first.

    Parameters
    ----------
    source, argument : Layer
        Polygon owners on one layout.
    plan : dict
        The layout's host plan.

    Returns
    -------
    Layer or None
        The concatenated rows with their attributed variants (the 1.2.0
        ``hier.distance._combined_operand``, built from native columns); None
        when a side has no row attribution.
    """
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer
    from davinci._native_builders import host_attributed_rows

    mine, theirs = host_attributed_rows(source, plan), host_attributed_rows(argument, plan)
    if mine is None or theirs is None:
        return None
    join = _kernel.port_p2_join_column
    counts = join(mine[2], theirs[2], owned=True)
    owners = _kernel._p2_registry_ids(join(mine[3], theirs[3], owned=True))
    return Layer.from_vertices(
        source.layer, source.datatype, join(mine[0], theirs[0], owned=True), join(mine[1], theirs[1], owned=True), counts,
        polygon_array=PolygonArray(owners, _kernel._p2_registry_ids(counts)),
        layout=source._layout)


def _whole_layer_interacting(region, theirs, lo, hi, negate):
    """Select merged receiver rows by their interaction count in ONE compiled whole-layer call.

    The merged form of ``interacting`` / ``not_interacting`` (neither side raw)
    is answered by the geometry core's own whole-layer selection,
    ``Region.interacting`` -- the call the C++ route made for this form before
    the port -- and the kept polygons are found among the receiver's rows,
    ascending, in C++ (``Region.selection_rows``).

    Parameters
    ----------
    region, theirs : Region
        The merged receiver and the merged argument.
    lo, hi : int
        The count window, both inclusive.
    negate : bool
        The ``not_interacting`` form.

    Returns
    -------
    numpy.ndarray or None
        The kept receiver rows, ascending; None when the argument reaches past
        32-bit coordinates (the core's edges are 32-bit) or a kept polygon is
        not one of the receiver's, so the row-identity relation answers.

    Notes
    -----
    The device lane answers first where it takes the pair
    (``Region.interacting_device``: both regions merged, holes included where
    the lane takes them, the lane offered as for a net extraction of their
    rings); the polygons are the same either way.
    """
    from davinci._cppops import fits_int32
    from davinci import _cppgpu
    if not fits_int32(theirs) or not fits_int32(region):
        return None
    budget, minimum = (0, 0) if type(theirs) is not type(region) else \
        _cppgpu.relations_request(region.count() + theirs.count())
    if minimum:
        kept = region.interacting_device(theirs, lo, hi, negate, budget, minimum)
        if kept is not None:
            return region.selection_rows(kept)
    return region.selection_rows(region.interacting(theirs, lo, hi, negate))


def _rows_sharing_area(region, theirs, negate):
    """The rows of the merged receiver sharing AREA with ``theirs`` (or, negated, none), or None.

    Parameters
    ----------
    region, theirs : Region
        The merged receiver and the merged argument.
    negate : bool
        False: the rows sharing area (``not_outside`` / ``overlapping``);
        True: those sharing none (``outside``).

    Returns
    -------
    numpy.ndarray or None
        ``Region.rows_sharing_area``'s rows, ascending; None where that test
        decides nothing (the caller then runs the row relation).

    Notes
    -----
    The device lane answers first where it takes the pair
    (``Region.rows_sharing_area_device``, offered as an ``interacting``
    selection is, :func:`davinci._cppgpu.relations_request`): its polygon
    pairs sharing a point are the candidates, and the area test decides
    each candidate receiver on the host; the rows are the same either way.
    A run on the CPU alone gets ``(0, 0)`` and never asks the lane.
    """
    from davinci import _cppgpu
    budget, minimum = (0, 0) if type(theirs) is not type(region) else \
        _cppgpu.relations_request(region.count() + theirs.count())
    if minimum:
        rows = region.rows_sharing_area_device(theirs, negate, budget, minimum)
        if rows is not None:
            return rows
    return region.rows_sharing_area(theirs, negate)


def _relation_lane(mode, region, theirs):
    """The device lane's options for one row relation, as keywords of ``port_p3_relation``.

    Parameters
    ----------
    mode : str
        The relation.
    region, theirs : Region
        The receiver and the argument.

    Returns
    -------
    dict
        For ``inside`` (whose first step is the area test of the receiver
        against the argument, ``port::p3::relation_with_lane``): the lane's
        options as an ``interacting`` selection gets them
        (:func:`davinci._cppgpu.relations_request`) when they are non-zero;
        empty otherwise -- every other relation, a run on the CPU alone, a
        pair below the join's minimum -- so the relation asks no lane.
    """
    from davinci import _cppgpu
    if mode != "inside" or type(theirs) is not type(region):
        return {}
    budget, minimum = _cppgpu.relations_request(region.count() + theirs.count())
    return {"lane_budget": budget, "lane_min_rings": minimum} if minimum else {}


def _edges_meeting(mine, argument, negate):
    """An edge receiver's plain ``interacting`` / ``not_interacting`` through 1.2.0's own kernel, or None.

    Parameters
    ----------
    mine : Edges
        The receiver's merged edges.
    argument : Layer
        The argument, an edge or polygon layer.
    negate : bool
        The ``not_interacting`` form.

    Returns
    -------
    Edges or None
        The kept edges in the receiver's order: ``Edges.meeting`` against the
        argument's edges as they are, or ``Edges.meeting_region`` against its
        merged region (``bridge::edges_meeting`` / ``edges_meeting_region``,
        the compiled whole-layer calls of 1.2.0's
        ``_cppfilters._cpp_edge_meet_rows``, python/davinci/_cppfilters.py:
        1860-1890 at 7e98fa4d). None where 1.2.0 declined too (a region past
        int32, an argument past one box grid): the counted relation answers.

    Notes
    -----
    The counted relation kernel answers the same edges but walks every
    receiver edge against a count window; on GF180 caravel_1800c979 (PP.4b,
    server) ``poly2.to_edges().interacting(...)`` took 6.1 s in it against
    2.7 s in 1.2.0's kernel; on its CO.6b (contact edges) 122 s and the
    contact table's peak (6,760 MiB) against 54 s (5,712 MiB) in 1.2.0. A
    polygon argument is an operand, so its region is read lent
    (``_p3_region(lend=True)``), not kept on the read.
    """
    from davinci._cppops import fits_int32

    try:
        if kind(argument) == "edge":
            return mine.meeting(argument._p3_edges_read(merge=False)[1], not negate)
        if kind(argument) == "polygon":
            region = argument._p3_region(lend=True)   # an operand: lent, not kept on the read
            if fits_int32(region):
                return mine.meeting_region(region, not negate)
    except RuntimeError:
        return None
    return None


def corner_bound(value):
    """Translate one scalar corner bound with the preserved cosine tolerance.

    Returns
    -------
    tuple
        Half-circle, constant predicate or exact integer direction.
    """
    clamped = max(0.0, min(360.0, value))
    upper = clamped > 180.0
    level = math.cos(math.radians(clamped)) + (-1e-10 if upper else 1e-10)
    if level >= 1.0:
        return upper, int(upper), 0, 0
    if level <= -1.0:
        return upper, int(not upper), 0, 0
    effective = math.degrees(math.acos(level))
    if upper:
        effective = 360.0 - effective
    radians = math.radians(effective)
    return upper, -1, round((1 << 40)*math.cos(radians)), round((1 << 40)*math.sin(radians))


def _cell_frame_edge_rows(layer):
    """A deep edge owner's stored rows as a native handle, when a length measure may read them.

    Parameters
    ----------
    layer : Layer
        An edge receiver (owner or reference).

    Returns
    -------
    davinci._kernel.Edges or None
        The receiver's own rows in their cells' frames, in its row order, when
        it is a deep edge OWNER (not a reference; its variants in its own
        slot) whose rows are known merged (the cell-frame ``to_edges`` answer
        is) on an unmagnified plan; None otherwise, and the placed edges
        answer. Only slots are read before that: asking the store would build
        an owner that is only reserved. Memory: 16 B per edge for the handle.
    """
    from davinci.cpproute import _key, _set_slot
    from davinci.layer import edges_known_merged
    from davinci.placement import host_plan

    if _set_slot(layer, "_edge_variants") is None:
        return None
    if kind(layer) != "edge" or layer._layout is None or layer.is_ref:
        return None
    if not edges_known_merged(layer) or not _kernel.port_p1_unmagnified(host_plan(layer._layout)["ct_mag"]):
        return None
    ea = layer.edge_array
    rows = _kernel._p2_array_edge_table(ea, owned=True)
    return _kernel.Edges.from_rows(_key(layer), rows)


class Mixin:
    """Whole-column native implementations of the selection family."""

    __slots__ = ()

    def _p3_region(self, merged=True, lend=False):
        """Get polygons with the command's merged or raw semantics.

        Parameters
        ----------
        merged : bool
            Merge unless the receiver is explicitly raw.
        lend : bool
            The layer is another command's ARGUMENT: an audited deep read
            then lends a region for the call (``region_of``) instead of
            keeping one. A RECEIVER (the default) reads its own region,
            built once and kept on the layer (``_cpp_region``), as 1.2.0's
            receiver commands did through ``_cpp_polygons`` -- so the
            commands a deck runs next on the same layer (``to_edges``,
            ``with_angle``, ``ongrid``) reuse it instead of merging the
            layer again after the lent copy was released.

        Returns
        -------
        Region
            The native handle.
        """
        self._require_kind("polygon")
        if merged and not self._raw:
            if not lend:
                return self._cpp_region()
            from davinci.cpproute import region_of
            return region_of(self)
        if self._raw and not self._cpp_hollow():
            from davinci import flatness
            if not flatness._is_flat_already(self):
                return self._p3_raw_region()
        return self._cpp_rows_region()

    def _p3_raw_region(self):
        """Keep one native placed-row owner for a deep raw layer's selections.

        Returns
        -------
        Region
            The unmerged placed rows with stable identity across commands.
        """
        from davinci.cpproute import CppLayer
        source = self._source if self._source is not None else self
        owner = source._mview
        if not isinstance(owner, CppLayer) or not owner._raw:
            region = self._cpp_rows_region()
            owner = CppLayer.born("polygon", self, region)
            owner._raw = True
            object.__setattr__(source, "_mview", owner)
        object.__setattr__(self, "_mview", owner)
        return owner._cpp_rows_handle()

    def _p3_pick(self, name, region, rows, merged=None):
        """Wrap a native row index and preserve aligned properties.

        Parameters
        ----------
        name, region, rows, merged : object
            Command name, source handle and passing positions.

        Returns
        -------
        Layer
            A reference owning only its index and native handle.
        """
        if self._raw and not self._cpp_hollow() and region.count() == self.size:
            from davinci import flatness
            if flatness._is_flat_already(self):
                from davinci.cpproute import count_route
                count_route(name)
                return self.select(rows)
        picked = region if len(rows) == region.count() else region.select(rows)
        out = self._cpp_reference(name, region, rows, picked,
                                  merged=False if self._raw else merged)
        out._raw = False
        props, nets = self._p3_payloads(region)
        if props is not None:
            out._props = _kernel.NumericProps.from_props(props, region.count(), numeric_only=False).select(rows)
        if nets is not None:
            out._net = _kernel.port_p3_gather(nets, rows, _owned=True)
            out._net_frame = self._net_frame
        return out

    def _p3_payloads(self, region):
        """Align stored properties and net ids with placed and merged polygon rows.

        Returns
        -------
        tuple
            Native property columns and net ids in the region's row order.
        """
        from davinci import flatness
        from davinci.cpproute import _key
        from davinci.placement import layout_tree, _stored_rings
        props, nets = self._props, self._net
        if props is None and nets is None:
            return None, None
        if not self._cpp_hollow() and not flatness._is_flat_already(self):
            sizes, x, y, source = layout_tree(self._layout).expand(*_stored_rings(self), with_source=True, host=True, threads=1)
            raw = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
            if props is not None:
                props = _kernel.NumericProps.from_props(props, self.size, numeric_only=False).select(source)
            if nets is not None:
                nets = _kernel.port_p3_gather(nets, source, _owned=True)
        else:
            raw = self._cpp_rows_region()
        if not self._raw:
            return _kernel.port_p3_payload_map(raw, region, props, nets, _owned=True)
        return props, nets

    def _p3_filter(self, name, measure, bounds, negate=False, power=0, inclusive=None, hier=True):
        """Pass a complete polygon column and scalar window to C++.

        Parameters
        ----------
        name, measure, bounds, negate, power, inclusive, hier : object
            Command, native measure and scalar rule configuration.

        Returns
        -------
        Layer
            Whole polygons satisfying the rule.
        """
        self._require_kind("polygon")
        answer = self._p3_cell_frame_filter(name, measure, bounds, negate, power, inclusive)
        if answer is not None:
            return answer
        from davinci._cppfilters import hier_filter
        from davinci._cpphier import HierCppLayer
        if hier and measure in ("area_ratio", "aspect"):
            args = (name, bounds, negate, "area" if measure == "area_ratio" else "aspect")
            answer = self._cpp_ratio(*args) if isinstance(self, HierCppLayer) else hier_filter(self, "_cpp_ratio", args)
        elif hier and measure == "holes":
            args = (name, bounds, negate)
            answer = self._cpp_holes(*args) if isinstance(self, HierCppLayer) else hier_filter(self, "_cpp_holes", args)
        elif hier and measure in ("square", "area", "min", "max", "width", "height"):
            answer = hier_filter(self, "_p3_stored_filter", (name, measure, bounds, negate, power))
        else:
            answer = None
        if answer is not None:
            return answer
        if measure == "holes" and self._raw:
            measure = "zero"
        if measure in ("holes", "zero"):
            if len(bounds) not in (1, 2):
                window(bounds)
            bounds = tuple(v if v is None or isinstance(v, float) and math.isinf(v) else int(v)
                           for v in bounds)  # loop-ok: scalar count bounds
        lo, hi, exact = window(bounds, self._dbu() if power else 1, power)
        if self._raw and not self._cpp_hollow():
            from davinci import flatness
            if flatness.prefers_deep(self):
                from davinci.placement import layout_tree, _stored_rings
                frames = layout_tree(self._layout).frames_of_variants(_stored_rings(self)[4])
                if frames & ~3:
                    return self._p3_raw_filter(name, measure, lo, hi, exact if inclusive is None else inclusive, negate)
        region = self._p3_region()
        rows = _kernel.port_p3_filter(region, measure, lo, hi,
                                      exact if inclusive is None else inclusive, negate, _owned=True)
        return self._p3_pick(name, region, rows)

    def _p3_cell_frame_filter(self, name, measure, bounds, negate, power, inclusive):
        """Decide box / square / rectilinear on the shapes as their cells hold them.

        Returns
        -------
        Layer or None
            The selected shapes, each in its cell's frame with its row's
            variant, when the receiver's layout bends a placement and
            ``cell_frame_rows`` certifies it (under a placement off the
            quarter turn a placed box is not a box, and the deep reference
            decides on the stored shape); None otherwise. The shapes are the
            rows as the merge holds them (``port_p1_rings`` op 10: straight
            joints dropped), since a joint straight in the cell's frame is
            no longer straight once turned.
        """
        if measure not in ("box", "square", "rectilinear") or self._raw:
            return None
        from davinci._port_p1_cmds import _answer, _width, cell_frame_rows
        variants = cell_frame_rows(self)
        if variants is None:
            return None
        lo, hi, exact = window(bounds, 1, power)
        rows = _kernel.port_p3_filter(self._p3_stored_region(), measure, lo, hi,
                                      exact if inclusive is None else inclusive, negate, _owned=True)
        source = getattr(self, "_source", None) or self
        width = _width(source)
        picked = _kernel.port_p1_gather(source._host_row_vertices()[:3], rows, width=width)
        shapes = _kernel.port_p1_rings(picked, 10, width=width)
        return _answer(source, name, shapes, clean=True,
                       variants=_kernel.facade_column(variants, rows=rows))

    def _p3_raw_filter(self, name, measure, lo, hi, inclusive, negate):
        """Keep stored raw row identity while native occurrence classes decide.

        Returns
        -------
        Layer
            Stored references or attributed generated rows.
        """
        from davinci.cpproute import count_route
        from davinci._native_builders import top_variant
        from davinci._port_p7_cmds import frame_columns as frame_row_columns
        from davinci.placement import layout_tree, host_plan
        from davinci.layer import Layer
        from davinci.arrays.polygon import PolygonArray
        count_route(name)
        if measure in ("box", "square", "rectilinear"):
            raise NotImplementedError(f"layer {self.layer}/{self.datatype} is deep and a placement in its layout changes what 'shape' measures per image (a rotation off the invariance class, or a magnification) -- this predicate or row attribution is unsupported, so flatten the design for this filter")
        if measure not in ("box", "square", "rectilinear", "zero"):
            got = layout_tree(self._layout).frame_filter(
                *frame_row_columns(self), measure,
                (None if lo is None else Fraction(lo), None if hi is None else Fraction(hi), inclusive, negate),
                top_variant(host_plan(self._layout)))
            if got is None:
                word = {"min": "bbox_min", "max": "bbox_max", "width": "bbox_width", "height": "bbox_height"}.get(measure, measure)
                raise NotImplementedError(f"layer {self.layer}/{self.datatype} is deep and a placement in its layout changes what {word!r} measures per image (a rotation off the invariance class, or a magnification) -- this predicate or row attribution is unsupported, so flatten the design for this filter")
            if not got["generated"]:
                return self.select(got["positions"])
            # The uint32 owner and count columns, cast natively (no copy when already uint32).
            owners, counts = _kernel.generate_owner_columns(got["sizes"], got["owners"])
            out = Layer.from_vertices(self.layer, self.datatype, got["x"], got["y"], got["sizes"],
                                      polygon_array=PolygonArray(owners, counts), layout=self._layout)
            out._deep_rows, out._in_cells = True, True
            out._register(self._layout.store, is_original=False)
            return out
        region = self._p3_stored_region()
        return self.select(_kernel.port_p3_filter(region, measure, lo, hi, inclusive, negate, _owned=True))

    def _p3_stored_filter(self, name, measure, bounds, negate=False, power=0):
        """Filter audited stored columns without exporting measures to Python.

        Returns
        -------
        Layer
            A stored subset, or native placed rows when image verdicts disagree.
        """
        from davinci import _cpphier
        lo, hi, exact = window(bounds, self._hbase._dbu() if power else 1, power)
        selected = _kernel.port_p3_audited_filter(
            self._haudit.impl, self._haudit.cells, self._hier_rows(), measure, lo, hi, exact, negate, _owned=True)
        if len(selected) and selected[0] == -1:
            _cpphier._refuse(self, "a row measures two ways")
            return self._p3_filter(name, measure, bounds, negate, power, hier=False)
        _cpphier._ANSWERED[name] += 1
        arguments = () if measure == "square" else bounds
        return self._hier_subset(selected, self._hier_part(name, *arguments))

    def _p3_relation(self, name, other, mode, counts=(), negate=False):
        """Relate complete polygon columns in C++ with raw row identity.

        Parameters
        ----------
        name, other, mode, counts, negate : object
            Command, argument, relation and optional count window.

        Returns
        -------
        Layer
            Whole selected receiver polygons.
        """
        from davinci.cpproute import CppLayer
        from davinci.layer import Layer
        if not isinstance(other, Layer):
            self._require_kind("edge" if kind(self) == "edge" and mode in ("interacting", "inside", "outside") else "polygon")
            word = "layer" if kind(self) == "edge" and mode in ("interacting", "inside", "outside") else "polygon layer"
            raise TypeError(f"{name} takes a {word}, got {type(other).__name__}")
        if counts and mode not in ("interacting", "covering"):
            raise TypeError(f"{name} takes no count")
        if kind(self) == "edge" or kind(other) == "edge":
            return self._p3_edge_relation(name, other, mode, counts, negate)
        if kind(other) != "polygon":
            raise TypeError(f"{name}: polygon argument required")
        lo, hi = count_bounds(counts, name)
        if mode == "inside" and not self._raw and not other._raw:
            from davinci._cppfilters import deep_clean_owner
            source = deep_clean_owner(self)
            if source is not None and source._props is None and source._net is None:
                return self._p3_deep_inside(name, source, other, negate)
        if not self._raw and not other._raw and not counts and mode in ("interacting", "outside", "overlapping"):
            from davinci._cppmeets import hier_meet
            inverse = negate if mode in ("interacting", "overlapping") else not negate
            answer = hier_meet(self, name, other, inverse, mode == "interacting")
            if answer is not None:
                return answer
        whole_layer = mode == "interacting" and not self._raw and not other._raw
        region = self._p3_region()
        theirs = CppLayer.adopt(other)._p3_region(lend=True)
        if mode == "inside":
            theirs = theirs.merged()
        if mode in ("outside", "overlapping") and not self._raw and not other._raw:
            rows = _rows_sharing_area(region, theirs, (not negate) if mode == "outside" else negate)
            if rows is not None:
                return self._p3_pick(name, region, rows)
        if whole_layer:
            rows = _whole_layer_interacting(region, theirs, lo, hi, negate)
            if rows is not None:
                return self._p3_pick(name, region, rows)
        ids_a, ids_b = self._p3_relation_ids(other, region, theirs) if mode in ("covering", "interacting") else (None, None)
        rows = _kernel.port_p3_relation(region, theirs, mode, lo, hi, negate, ids_a, ids_b, other._raw, _owned=True, **_relation_lane(mode, region, theirs))
        return self._p3_pick(name, region, rows)

    def _p3_deep_inside_framed(self, source, other, negate):
        """Deep ``inside`` per resolution frame in one compiled call, or None.

        Parameters
        ----------
        source : Layer
            The clean deep receiver (stored or deep-generated owner).
        other : Layer
            The argument, on the same layout, without properties or nets.
        negate : bool
            ``not_inside``.

        Returns
        -------
        Layer or None
            The receiver's stored rows when every row's copies agree, else
            the passing copies as a deep-generated owner in their frames;
            None when the resolve does not take the pair (the caller then
            projects the images).

        Notes
        -----
        The release-1.2.0 algorithm (``hier.selects.deep_inside_select``):
        both layers' rows as one combined operand, resolved at the exact
        contact map (``_cppresolve.resolved``); then
        ``_kernel.port_p3_deep_inside`` merges the argument's copies per
        frame, joins them to the subject copies by frame and box and runs
        the exact containment predicate on those pairs. Memory: the combined
        columns, the resolved copies, the per-frame merge, 12 B per
        candidate pair.
        """
        from davinci.cpproute import CppLayer
        from davinci.placement import can_flatten_natively, host_plan
        from davinci._cppresolve import resolved
        from davinci._native_builders import host_deep_generated
        from davinci._runcontext import device_word

        argument = CppLayer.adopt(other)
        layout = self._layout
        if (device_word() != "cpu" or layout is None or argument._layout is not layout
                or not can_flatten_natively(layout) or argument._props is not None
                or getattr(argument, "_net", None) is not None or kind(argument) != "polygon"):
            return None
        plan = host_plan(layout)
        if _p3_no_copy_shares_area(source, other, argument):
            # nothing of the receiver meets the argument's area: no copy is inside
            empty = _kernel.port_p3_constant(0, 0, _owned=True)
            return source.select(_kernel.port_p3_complement(source.size, empty, _owned=True) if negate else empty)
        combined = _p3_combined_operand(source, argument, plan)
        got = None if combined is None else resolved(combined, 0)
        if got is None:
            return None
        x, y, sizes, frame, pid = got
        try:
            copies, passing = _kernel.port_p3_deep_inside(x, y, sizes, frame, pid, source.size, negate, _owned=True)
        except RuntimeError:
            return None
        origins = _kernel.port_p3_gather(pid, copies, _owned=True)
        agreed = _kernel.port_p3_agreed(source.size, origins, passing, _owned=True)
        if not len(agreed) or agreed[0] != -1:
            return source.select(agreed)
        rows = _kernel.port_p3_gather(copies, passing, _owned=True)
        # The gather keeps x / y at their width (the resolve's: the run's) and counts int64; a
        # wider coordinate column would be narrowed to the run width natively, checked.
        stream = _kernel.frame_run_width(_kernel.facade_gather_rings(x, y, sizes, rows)[:3], self.coord_dtype)
        out = host_deep_generated(source, plan, stream, _kernel.p7_take(frame, rows))
        out._raw = source._raw
        return out

    def _p3_deep_inside(self, name, source, other, negate):
        """Reduce native image verdicts while retaining agreeing stored rows.

        Returns
        -------
        Layer
            Stored selection, or the passing copies in their frames (per
            resolution frame, :meth:`_p3_deep_inside_framed`), or the passing
            images in the top frame when the resolve does not take the pair.
        """
        from davinci.cpproute import _key, CppLayer, count_route
        framed = self._p3_deep_inside_framed(source, other, negate)
        if framed is not None:
            count_route(name)
            return framed
        from davinci.placement import layout_tree, _stored_rings, host_plan
        from davinci._native_builders import top_variant
        from davinci.arrays.polygon import PolygonArray
        from davinci.layer import Layer
        sizes, x, y, origins = layout_tree(self._layout).expand(*_stored_rings(source), with_source=True, host=True, threads=1)
        region = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
        theirs = CppLayer.adopt(other)._p3_region(lend=True).merged()
        rows = _kernel.port_p3_relation(region, theirs, "inside", negate=negate, _owned=True)
        agreed = _kernel.port_p3_agreed(source.size, origins, rows, _owned=True)
        count_route(name)
        if not len(agreed) or agreed[0] != -1:
            return source.select(agreed)
        # The passing images' rings at the run width (narrowed natively, checked), counts int64.
        x, y, sizes = _kernel.frame_run_width(region.select(rows), self.coord_dtype, _from_region=True)
        owners = _kernel._p3_variant_constant(len(sizes), top_variant(host_plan(self._layout)))
        owners, counts = _kernel.generate_owner_columns(sizes, owners)
        out = Layer.from_vertices(self.layer, self.datatype, x, y, sizes,
                                  polygon_array=PolygonArray(owners, counts), layout=self._layout)
        out._deep_rows, out._in_cells, out._clean = True, True, True
        out._register(self._layout.store, is_original=False)
        return out

    def area(self, *bounds):
        """Measure area or select an area window in C++.

        Returns
        -------
        ScaledInteger or Layer
            Exact total or selected polygons.
        """
        from davinci.results import ScaledInteger
        from davinci.cpproute import count_route
        if bounds:
            out = self.with_area(*bounds)
            count_route("area")
            return out
        if kind(self) != "polygon":
            raise TypeError(f"area reduces a polygon layer; layer {self.layer}/{self.datatype} is a {self._lay_type!r} layer")
        value = self._p3_cell_frame_total("area")
        if value is None:
            value = self._p3_area_total()
        count_route("area")
        return ScaledInteger(value, 2, self._dbu())

    def perimeter(self, *bounds):
        """Measure the once-rounded perimeter of each polygon in C++.

        Returns
        -------
        ScaledInteger or Layer
            Exact total or selected polygons.
        """
        if bounds:
            return self.with_perimeter(*bounds)
        from davinci.results import ScaledInteger
        from davinci.cpproute import count_route
        if kind(self) != "polygon":
            raise TypeError(f"perimeter reduces a polygon layer; layer {self.layer}/{self.datatype} is a {self._lay_type!r} layer")
        value = self._p3_cell_frame_total("perimeter")
        if value is None:
            value = _kernel.port_p3_total(self._p3_region(), "perimeter")
        count_route("perimeter")
        return ScaledInteger(value, 1, self._dbu())

    def _p3_cell_frame_total(self, measure):
        """Area or perimeter of the shapes as their cells hold them, once per image.

        Returns
        -------
        int or None
            The exact total when the layout turns a placement off the
            quarter turn without magnifying, and ``cell_frame_rows``
            certifies the receiver: the deep reference measures each cell's
            shapes in that cell's frame (a turned box keeps its area there,
            its rounded image does not). None otherwise.
        """
        if self._raw:
            return None
        from davinci._port_p1_cmds import cell_frame_rows
        from davinci.placement import host_plan
        variants = cell_frame_rows(self)
        if variants is None:
            return None
        plan = host_plan(self._layout)
        if not _kernel.port_p1_unmagnified(plan["ct_mag"]):
            return None
        return _kernel.port_p3_cell_frame_total(self._p3_stored_region(), variants, plan["cell_of"],
                                                plan["_flat_multiplicity"], measure)

    def is_empty(self):
        """Test native polygon row count without computing a measurement.

        Returns
        -------
        bool
            True when there are no rows.
        """
        self._check()
        if kind(self) != "polygon":
            raise TypeError("is_empty reduces a polygon layer")
        from davinci.cpproute import count_route
        count_route("is_empty")
        return self._p3_count() == 0

    def strange_polygon_check(self):
        """Use the source-row winding kernel before any merging.

        Returns
        -------
        Layer
            Source polygon winding markers.
        """
        from davinci import flatness
        from davinci.cpproute import _polygon_layer, count_route
        from davinci.layer import Layer
        self._require_kind("polygon")
        deep = self._layout is not None and not flatness._is_flat_already(self)
        x, y, sizes, _offsets = self._host_row_vertices()
        owners = None
        if deep:
            from davinci.placement import _stored_rings
            owners = _stored_rings(self)[4]
        ox, oy, counts, variants = _kernel.strange_polygon_check(x, y, sizes, owners)
        count_route("strange_polygon_check")
        if not deep and self._layout is not None:
            return _polygon_layer(self, ox, oy, counts, clean=False)
        columns = None
        if deep:
            from davinci.arrays.polygon import PolygonArray
            # The uint32 variant and count columns, cast natively.
            columns = PolygonArray(*_kernel.generate_owner_columns(counts, variants))
        # The markers' int64 coordinates at the layer's width (narrowed natively, checked).
        ox, oy, counts = _kernel.frame_run_width((ox, oy, counts), self.coord_dtype)
        out = Layer.from_vertices(self.layer, self.datatype, ox, oy, counts,
                                  polygon_array=columns, layout=self._layout)
        if deep:
            out._deep_rows, out._in_cells = True, True
            out._register(self._layout.store, is_original=False)
        return out

    def with_area(self, *bounds):
        """Select polygons using the native area measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_area", "area", bounds, False, 2)

    def without_area(self, *bounds):
        """Select polygons using the native area measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_area", "area", bounds, True, 2)

    def with_perimeter(self, *bounds):
        """Select polygons using the native perimeter measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_perimeter", "perimeter", bounds, False, 1)

    def without_perimeter(self, *bounds):
        """Select polygons using the native perimeter measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_perimeter", "perimeter", bounds, True, 1)

    def with_bbox_min(self, *bounds):
        """Select polygons using the native bbox_min measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_bbox_min", "min", bounds, False, 1)

    def without_bbox_min(self, *bounds):
        """Select polygons using the native bbox_min measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_bbox_min", "min", bounds, True, 1)

    def with_bbox_max(self, *bounds):
        """Select polygons using the native bbox_max measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_bbox_max", "max", bounds, False, 1)

    def without_bbox_max(self, *bounds):
        """Select polygons using the native bbox_max measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_bbox_max", "max", bounds, True, 1)

    def with_bbox_width(self, *bounds):
        """Select polygons using the native bbox_width measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_bbox_width", "width", bounds, False, 1)

    def without_bbox_width(self, *bounds):
        """Select polygons using the native bbox_width measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_bbox_width", "width", bounds, True, 1)

    def with_bbox_height(self, *bounds):
        """Select polygons using the native bbox_height measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_bbox_height", "height", bounds, False, 1)

    def without_bbox_height(self, *bounds):
        """Select polygons using the native bbox_height measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_bbox_height", "height", bounds, True, 1)

    def with_area_ratio(self, *bounds):
        """Select polygons using the native area_ratio measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_area_ratio", "area_ratio", bounds, False, 0, inclusive=True)

    def without_area_ratio(self, *bounds):
        """Select polygons using the native area_ratio measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_area_ratio", "area_ratio", bounds, True, 0, inclusive=True)

    def with_bbox_aspect_ratio(self, *bounds):
        """Select polygons using the native bbox_aspect_ratio measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_bbox_aspect_ratio", "aspect", bounds, False, 0, inclusive=True)

    def without_bbox_aspect_ratio(self, *bounds):
        """Select polygons using the native bbox_aspect_ratio measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_bbox_aspect_ratio", "aspect", bounds, True, 0, inclusive=True)

    def with_relative_height(self, *bounds):
        """Select polygons using the native relative_height measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("with_relative_height", "relative_height", bounds, False, 0, inclusive=True)

    def without_relative_height(self, *bounds):
        """Select polygons using the native relative_height measurement.

        Returns
        -------
        Layer
            The passing whole rows.
        """
        return self._p3_filter("without_relative_height", "relative_height", bounds, True, 0, inclusive=True)

    def rectangles(self):
        """Select rows using the native box predicate.

        Returns
        -------
        Layer
            Whole passing polygons.
        """
        return self._p3_filter("rectangles", "box", (1,), False)

    def non_rectangles(self):
        """Select rows using the native box predicate.

        Returns
        -------
        Layer
            Whole passing polygons.
        """
        return self._p3_filter("non_rectangles", "box", (1,), True)

    def squares(self):
        """Select rows using the native square predicate.

        Returns
        -------
        Layer
            Whole passing polygons.
        """
        return self._p3_filter("squares", "square", (1,), False)

    def non_squares(self):
        """Select rows using the native square predicate.

        Returns
        -------
        Layer
            Whole passing polygons.
        """
        return self._p3_filter("non_squares", "square", (1,), True)

    def rectilinear(self):
        """Select rows using the native rectilinear predicate.

        Returns
        -------
        Layer
            Whole passing polygons.
        """
        return self._p3_filter("rectilinear", "rectilinear", (1,), False)

    def non_rectilinear(self):
        """Select rows using the native rectilinear predicate.

        Returns
        -------
        Layer
            Whole passing polygons.
        """
        return self._p3_filter("non_rectilinear", "rectilinear", (1,), True)

    def area_ratio(self, *bounds):
        """Apply the public ratio alias.

        Returns
        -------
        Layer
            The passing polygons.
        """
        return self._p3_filter("area_ratio", "area_ratio", bounds, False, 0, inclusive=True)

    def bbox_aspect_ratio(self, *bounds):
        """Apply the public ratio alias.

        Returns
        -------
        Layer
            The passing polygons.
        """
        return self._p3_filter("bbox_aspect_ratio", "aspect", bounds, False, 0, inclusive=True)

    def interacting(self, other, *counts):
        """Apply the native interacting relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("interacting", other, "interacting", counts, False)

    def select_interacting(self, other, *counts):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("interacting", other, "interacting", counts, False)

    def not_interacting(self, other, *counts):
        """Apply the native not_interacting relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_interacting", other, "interacting", counts, True)

    def select_not_interacting(self, other, *counts):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_interacting", other, "interacting", counts, True)

    def overlapping(self, other):
        """Apply the native overlapping relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("overlapping", other, "overlapping", (), False)

    def select_overlapping(self, other):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("overlapping", other, "overlapping", (), False)

    def not_overlapping(self, other):
        """Apply the native not_overlapping relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_overlapping", other, "overlapping", (), True)

    def select_not_overlapping(self, other):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_overlapping", other, "overlapping", (), True)

    def covering(self, other, *counts):
        """Apply the native covering relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("covering", other, "covering", counts, False)

    def select_covering(self, other, *counts):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("covering", other, "covering", counts, False)

    def not_covering(self, other, *counts):
        """Apply the native not_covering relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_covering", other, "covering", counts, True)

    def select_not_covering(self, other, *counts):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_covering", other, "covering", counts, True)

    def outside(self, other):
        """Apply the native outside relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("outside", other, "outside", (), False)

    def select_outside(self, other):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("outside", other, "outside", (), False)

    def not_outside(self, other):
        """Apply the native not_outside relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_outside", other, "outside", (), True)

    def select_not_outside(self, other):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_outside", other, "outside", (), True)

    def inside(self, other):
        """Apply the native inside relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("inside", other, "inside", (), False)

    def select_inside(self, other):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("select_inside", other, "inside", (), False)

    def not_inside(self, other):
        """Apply the native not_inside relation.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("not_inside", other, "inside", (), True)

    def select_not_inside(self, other):
        """Apply the public selection alias.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        return self._p3_relation("select_not_inside", other, "inside", (), True)

    def select(self, rows):
        """Construct a native row reference with one hop to its owner.

        Parameters
        ----------
        rows : array-like
            Ascending, distinct integer positions.

        Returns
        -------
        Layer
            Selected stored rows, retaining their payloads.
        """
        from davinci.cpproute import count_route
        from davinci._port_p8_cmds import select_rows
        if callable(rows):
            raise NotImplementedError("select takes row positions, not a callback")
        hollow = self._cpp_hollow()
        out = select_rows(self, rows)
        if not hollow:
            count_route("select")
        return out

    def hier_count(self):
        """Read the stored native row count.

        Returns
        -------
        int
            Rows with each stored cell counted once.
        """
        from davinci.cpproute import count_route
        self._check()
        count_route("hier_count")
        return int(self.size)

    def count(self):
        """Count projected raw rows through the native placement carrier.

        Returns
        -------
        int
            Number of raw placed rows.
        """
        from davinci.cpproute import count_route
        try:
            value = self._p3_count()
        except OverflowError as exc:
            raise OverflowError("placement multiplicity exceeds int64") from exc
        count_route("count")
        return int(value)

    def _p3_count(self):
        """Count native metadata without copying polygon or placement geometry.

        Returns
        -------
        int
            Projected raw row count.
        """
        from davinci import flatness
        from davinci.placement import host_plan
        if kind(self) != "polygon":
            return self._p3_other_count()
        if self._cpp_hollow():
            return self._cpp_rows_handle().count()
        if flatness._is_flat_already(self):
            return self.size
        plan = host_plan(self._layout)
        return _kernel.port_p3_weighted_count(self._p3_owners(), plan["cell_of"], plan["_flat_multiplicity"])

    def _p3_owners(self):
        """Require cell attribution before a native deep reduction.

        Returns
        -------
        ndarray
            Stored row variants.
        """
        from davinci.placement import _stored_rings

        base = self._refbase()
        column = self._polygon_array if base is None else base.polygon_array
        if column is None:
            raise TypeError(f"layer {self.layer}/{self.datatype} has no per-row cell attribution, so its rows cannot be projected -- a flattened layer is already flat and its multiplicity is one everywhere, but this one views a layout that carries hierarchy")
        source = self if base is None else base
        if not all(isinstance(getattr(source, slot, None), _kernel._PinnedColumn)
                   for slot in ("_buffer_x", "_buffer_y", "_buffer_offsets", "_buffer_sizes")):
            return _stored_rings(self)[4]
        owners = _stored_column(column, "cell_trans_id")
        return owners if base is None else _kernel.port_p3_gather(owners, self._reference_index(), _owned=True)

    def _p3_other_count(self):
        """Reduce nonpolygon row multiplicities in compiled code.

        Returns
        -------
        int
            The exact projected row count.
        """
        from davinci import flatness
        from davinci.placement import host_plan
        self._check()
        if flatness._is_flat_already(self):
            return self.size
        base = self._refbase()
        if kind(self) == "text":
            owners = _stored_column(self._text_array if base is None else base.text_array, "cell_trans_id")
            if base is not None:
                owners = _kernel.port_p3_gather(owners, self._reference_index(), _owned=True)
        else:
            owners = self._edge_variants if base is None else base.edge_variants
            if owners is not None and base is not None:
                owners = _kernel.port_p3_gather(owners, self._reference_index(), _owned=True)
            if owners is None:
                polygons = self._polygon_array if base is None else base.polygon_array
                if polygons is None:
                    return self.size
                offsets = self._offsets if base is None else base.offsets
                owners = _kernel.port_p3_indexed_owners(offsets, _stored_column(polygons, "cell_trans_id"),
                                                        None if base is None else self._reference_index(), _owned=True)
        plan = host_plan(self._layout)
        return _kernel.port_p3_weighted_count(owners, plan["cell_of"], plan["_flat_multiplicity"])

    def multiplicity_totals(self):
        """Reduce projected raw rows and doubled area entirely in C++.

        Returns
        -------
        tuple
            Flat row count and doubled area, or None for nonpolygons.
        """
        from davinci.cpproute import count_route
        if kind(self) != "polygon":
            return self.count(), None
        from davinci import flatness
        from davinci.placement import host_plan
        count_route("multiplicity_totals")
        if not self._cpp_hollow() and not flatness._is_flat_already(self):
            owner = self._p3_owners()
            plan = host_plan(self._layout)
            if _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
                return _kernel.port_p3_weighted_totals(self._p3_stored_region(), owner, plan)
            region, _props, _original = self._p3_image_operand()
            return _kernel.port_p3_image_totals(region)
        region = self._p3_stored_region()
        return int(region.count()), _kernel.port_p3_total(region, "area2")

    def _p3_if(self, conditions, mode):
        """Combine condition identities in C++, attributing other results by contact.

        Parameters
        ----------
        conditions, mode : object
            Result layers and all/any/none configuration.

        Returns
        -------
        Layer
            Whole matching receiver rows.
        """
        from davinci.cpproute import reserve_owner
        from davinci import flatness
        from davinci.layer import Layer
        if kind(self) != "polygon":
            return self._p3_nonpolygon_if(conditions, mode)
        region = self._p3_region()
        stored, source = None, None
        raw_owner = self._raw and not self._cpp_hollow()
        if raw_owner and not flatness._is_flat_already(self):
            from davinci.placement import layout_tree, _stored_rings
            source = layout_tree(self._layout).expand(*_stored_rings(self), with_source=True, host=True, threads=1)[3]
            stored = self._ref_base_id if self.is_ref else reserve_owner(self)
            if self.is_ref:
                source = _kernel.port_p3_gather(self._reference_index(), source, _owned=True)
            raw_owner = False
        owner = self if raw_owner else self._cpp_view_owner(region)
        base = owner._ref_base_id if owner.is_ref else reserve_owner(owner)
        mine = owner._reference_index() if owner.is_ref else range(region.count())
        sets = []
        for cond in conditions:  # loop-ok: condition arguments
            if not isinstance(cond, Layer):
                raise TypeError(f"{('if_all', 'if_any', 'if_none')[mode]} takes selections from this layer or result layers to attribute by contact, got {type(cond).__name__}")
            if cond.is_ref:
                if source is not None and cond._ref_base_id == stored:
                    sets.append(_kernel.port_p3_combine(source, [cond._reference_index()], 1, _owned=True))
                    continue
                if cond._ref_base_id != base:
                    own = self._ref_base_id if self.is_ref else self._require_registered()
                    if owner is not self and cond._ref_base_id == own:
                        raise TypeError("a selection of this layer's rows as drawn is not a condition on its merged polygons")
                    raise TypeError("condition rows are receiver-relative and name a different owner")
                sets.append(cond._reference_index())
            else:
                selected = self._p3_attributed(cond)
                sets.append(selected._reference_index())
        rows = _kernel.port_p3_combine(mine, sets, mode, _owned=True)
        return self._p3_pick(("if_all", "if_any", "if_none")[mode], region, rows)

    def _p3_nonpolygon_if(self, conditions, mode):
        """Apply native row identity algebra to edge, pair and text receivers.

        Returns
        -------
        Layer
            Selected rows sharing their original owner and placement metadata.
        """
        from davinci.cpproute import count_route, reserve_owner
        from davinci.layer import Layer
        base = self._ref_base_id if self.is_ref else reserve_owner(self)
        mine = self._reference_index() if self.is_ref else range(self.size)
        sets = []
        for cond in conditions:  # loop-ok: condition arguments
            if not isinstance(cond, Layer):
                raise TypeError(f"{('if_all', 'if_any', 'if_none')[mode]} takes selections from this layer or result layers to attribute by contact, got {type(cond).__name__}")
            if cond.is_ref:
                if cond._ref_base_id != base:
                    raise TypeError("condition rows are receiver-relative and name a different owner")
                sets.append(cond._reference_index())
            else:
                sets.append(self._p3_attributed(cond)._reference_index())
        rows = _kernel.port_p3_combine(mine, sets, mode, _owned=True)
        out = self.select(rows)
        count_route(("if_all", "if_any", "if_none")[mode])
        return out

    def if_all(self, *conditions):
        """Keep rows satisfying every condition.

        Returns
        -------
        Layer
            Selected rows.
        """
        return self._p3_if(conditions, 0)

    def if_any(self, *conditions):
        """Keep rows satisfying any condition.

        Returns
        -------
        Layer
            Selected rows.
        """
        return self._p3_if(conditions, 1)

    def if_none(self, *conditions):
        """Keep rows satisfying no condition.

        Returns
        -------
        Layer
            Selected rows.
        """
        return self._p3_if(conditions, 2)

    def _p3_texts(self, args, negate):
        """Parse text parameters and hand matching and boxing to native code.

        Parameters
        ----------
        args, negate : object
            Text pattern/output parameters and complement flag.

        Returns
        -------
        Layer
            A text reference or placed polygon boxes.
        """
        from davinci.selects import TEXT_BOX_DBU
        from davinci.cpproute import count_route
        from davinci.layer import Layer
        self._require_kind("text")
        want, glob, mode = text_args(args, "texts_not" if negate else "texts")
        count_route("texts_not" if negate else "texts")
        base = self._refbase()
        arr = self._text_array if base is None else base.text_array
        native = isinstance(self, Layer)
        rows = _kernel._p3_matching_array(arr, want, glob, negate, _owned=native)
        if base is not None:
            index = self._reference_index() if native else self.index_ref
            rows = _kernel.port_p3_combine(index, [rows], 1, _owned=native)
        if mode is None:
            return self.select(rows)
        return self._p3_label_boxes(rows, TEXT_BOX_DBU)

    def texts(self, *args):
        """Select matching labels in compiled code.

        Returns
        -------
        Layer
            Selected text rows or placed boxes.
        """
        return self._p3_texts(args, False)

    def texts_not(self, *args):
        """Select nonmatching labels in compiled code.

        Returns
        -------
        Layer
            Selected text rows or placed boxes.
        """
        return self._p3_texts(args, True)

    def selected_if(self, expression, variables=None):
        """Evaluate native rows, using integer images for bent placements.

        Parameters
        ----------
        expression, variables : object
            Predicate source and scalar bindings.

        Returns
        -------
        Layer
            Rows whose last expression is true and were not skipped.
        """
        from davinci.expressions import compile_expression, ExpressionError
        self._require_kind("polygon")
        if variables is not None and not isinstance(variables, dict):
            raise TypeError(f"selected_if takes variables as a dict, got {type(variables).__name__}")
        program = _kernel.port_expr_lower(compile_expression(expression).tree, variables)
        region, props, original = self._p3_predicate_operand()
        try:
            rows = _kernel.port_p3_expression(region, program, None, props, self._dbu(), _owned=True)
        except (ValueError, IndexError) as exc:
            if str(exc).startswith("unknown expression name: "):
                name = str(exc).removeprefix("unknown expression name: ")
                raise ExpressionError(f"{name!r} is not a variable, a property or anything this expression language provides") from exc
            raise ExpressionError(str(exc)) from exc
        if original is None:
            return self.select(rows)
        answer = self._cpp_reference("selected_if", region, rows, region.select(rows), merged=False)
        answer._props = None if props is None else props.select(rows)
        if self._net is not None:
            answer._net = _kernel.port_p3_gather(_kernel.port_p3_gather(self._net, original, _owned=True), rows, _owned=True)
            answer._net_frame = self._net_frame
        return answer

    def _p3_predicate_operand(self):
        """Keep regular stored predicates and measure bent images natively.

        Returns
        -------
        tuple
            Predicate geometry, aligned properties and optional image identities.
        """
        from davinci import flatness
        from davinci.placement import host_plan

        if self._cpp_hollow() or flatness._is_flat_already(self):
            return self._p3_stored_region(), self._props, None
        plan = host_plan(self._layout)
        if _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
            return self._p3_stored_region(), self._props, None
        return self._p3_image_operand()

    def _p3_image_operand(self):
        """Project attributed rows natively before an image-dependent reduction.

        Returns
        -------
        tuple
            Unmerged image geometry, aligned properties and source identities.
        """
        from davinci import flatness
        from davinci.cpproute import _key

        if self._cpp_hollow() or flatness._is_flat_already(self):
            return self._p3_stored_region(), self._props, None
        sizes, x, y, original = _kernel._p2_predicate_images(self)
        source = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
        props = self._props
        if props is not None:
            store = _kernel.NumericProps.from_props(props, self.size, numeric_only=False)
            props = _kernel._p2_select_props(store, original)
        return source, props, original

    def select_if(self, expression, variables=None):
        """Apply the public predicate selection alias.

        Returns
        -------
        Layer
            Whole selected rows.
        """
        return self.selected_if(expression, variables)

    def _p3_stored_region(self):
        """View stored polygons without expanding placements or merging rows.

        Returns
        -------
        Region
            One native polygon per stored row.
        """
        from davinci.cpproute import _key
        if self._cpp_hollow():
            return self._cpp_rows_handle()
        return _kernel.Region.from_rings(_key(self), *self._host_row_vertices()[:3], merge=False)

    def _p3_label_boxes(self, rows, grow):
        """Place label points natively, then build fixed-size top-frame boxes.

        Parameters
        ----------
        rows, grow : object
            Matching label positions and enlargement in dbu.

        Returns
        -------
        Layer
            Native boxed label geometry.
        """
        from davinci.cpproute import _key, count_route, CppLayer
        from davinci._core import _p3_project_labels
        from davinci.placement import layout_tree
        from davinci.layout import design_is_flat
        base = self._refbase()
        arr = self._text_array if base is None else base.text_array
        if base is not None:
            rows = _kernel.port_p3_gather(self._reference_index(), rows, _owned=True)
        columns = tuple(_stored_column(arr, name) for name in ("x", "y", "cell_trans_id"))
        points = _kernel.port_p3_points(*columns, rows, _owned=True)
        x, y = points[:2]
        if self._layout is not None and not design_is_flat(self._layout):
            x, y = _p3_project_labels(layout_tree(self._layout), points)
        stream = _kernel.port_p3_boxes(x, y, grow, _owned=True)
        # The ring reader admits external uint64 coordinates through its array interface.
        stream = tuple(c.export() if isinstance(c, _kernel._P3Column) and c.dtype.name == "uint64" else c
                       for c in stream)  # loop-ok: three ring columns
        handle = _kernel.Region.from_rings(_key(self), *stream, merge=False)
        count_route("texts_boxes")
        return CppLayer.born("polygon", self, handle, merged=False)

    def _p3_length(self, bounds, both, negate):
        """Translate length options once and filter native edges or pairs.

        Parameters
        ----------
        bounds, both, negate : object
            Scalar window, pair conjunction and exclusion flag.

        Returns
        -------
        Layer
            The passing edge or pair references.
        """
        from davinci._cpphier import HierCppEdges
        if not both and isinstance(self, HierCppEdges) and self._esrc is not None:
            return self._cpp_length("without_length" if negate else "with_length", bounds, negate)
        if bounds and bounds[-1] == "both":
            bounds, both = bounds[:-1], True
        pairs = kind(self) == "edge_pair"
        if not pairs:
            self._require_kind("edge")
        if both and not pairs:
            name = "without_length" if negate else "with_length"
            raise TypeError(f"{name}(both=True) is an edge PAIR option; an edge layer has one edge per row and nothing to require of the other")
        lo, hi, exact = window(bounds, self._dbu(), 1)
        for value in (lo, hi):  # loop-ok: rule parameters
            if value is not None and int(value) < 0:
                raise ValueError(f"with_length takes lengths in microns, not {value}")
        name = "without_length" if negate else "with_length"
        if pairs:
            rows = _kernel.port_p3_pair_length(self.edge_pair_array, lo, hi, exact, negate, both, _owned=True)
            return self.select(rows)
        stored = _cell_frame_edge_rows(self)
        if stored is not None:
            # Lengths taken in the cells' frames, as the deep reference takes
            # them: an unmagnified placement does not change an edge's length,
            # while rounding its placed endpoints does. The answer names the
            # stored rows, so it keeps their variants.
            rows = stored.length_rows(None if lo is None else int(lo), None if hi is None else int(hi),
                                      exact, negate, points_live=True)
            if rows is None:
                raise OverflowError("length: coordinate leaves the +-2**29 window")
            from davinci.cpproute import count_route

            answer = self.select(rows)
            count_route(name)
            return answer
        receiver, edges = self._p3_edges_read()
        rows = edges.length_rows(None if lo is None else int(lo), None if hi is None else int(hi),
                                 exact, negate, points_live=not self._raw)
        if rows is None:
            raise OverflowError("length: coordinate leaves the +-2**29 window")
        return receiver._cpp_reference(name, edges, rows, edges.select(rows))

    def with_length(self, *bounds, both=False):
        """Keep native edge or pair rows within a length window.

        Returns
        -------
        Layer
            Selected edge or pair references.
        """
        return self._p3_length(bounds, both, False)

    def without_length(self, *bounds, both=False):
        """Keep native edge sides outside a length window.

        Returns
        -------
        Layer
            Selected edge or pair references.
        """
        return self._p3_length(bounds, both, True)

    def _p3_internal_angle(self, bounds, negate):
        """Apply integer dot/cross predicates to complete pair columns.

        Parameters
        ----------
        bounds, negate : object
            Exact angular value or half-open window and exclusion flag.

        Returns
        -------
        Layer
            Passing whole edge pairs.
        """
        self._require_kind("edge_pair")
        if len(bounds) not in (1, 2):
            name = "without_internal_angle" if negate else "with_internal_angle"
            raise TypeError(f"{name} takes one exact angle or a (min, max) window -- got {len(bounds)} arguments")
        for value in bounds:  # loop-ok: rule parameters
            if not isinstance(value, (int, float)):
                name = "without_internal_angle" if negate else "with_internal_angle"
                raise TypeError(f"{name} takes numbers in degrees; the reference's two-bound form has no open end, so None is refused too -- got {value!r}")
        array = _kernel.PairRows.from_array(self.edge_pair_array)
        limit = _kernel.port_p3_pair_angle_limit(array)
        lo, hi = bounds[0], bounds[-1]
        exact = len(bounds) == 1
        lower_none, upper_none = (lo < -90 or lo > 90) if exact else lo > 90, hi <= 0
        lower_all, upper_all = not exact and lo <= 0, not exact and hi > 90
        name = "without_internal_angle" if negate else "with_internal_angle"
        lower = (1, 0) if lower_all or lower_none else direction(lo, limit, exact, name)
        upper = (1, 0) if exact or upper_all or upper_none else direction(hi, limit, where=name)
        rows = _kernel.port_p3_pair_angle(array, lower, upper, exact, negate,
                                          lower_all, upper_all, lower_none, upper_none, _owned=True)
        return self.select(rows)

    def with_internal_angle(self, *bounds):
        """Select pairs by their native internal angle.

        Returns
        -------
        Layer
            Selected pair references.
        """
        return self._p3_internal_angle(bounds, False)

    def without_internal_angle(self, *bounds):
        """Select the complement of a native internal-angle predicate.

        Returns
        -------
        Layer
            Selected pair references.
        """
        return self._p3_internal_angle(bounds, True)

    def select_edges(self, rows):
        """Map implicit edge positions to the ultimate polygon owner in C++.

        Parameters
        ----------
        rows : array-like
            Ascending implicit-edge positions.

        Returns
        -------
        Layer
            An edge reference retaining polygon attribution.
        """
        from davinci.layer import Layer
        from davinci.cpproute import count_route
        if kind(self) != "polygon":
            self._require_kind("polygon")
        if self._cpp_hollow():
            self._cpp_materialise()
        base = self._refbase()
        if base is None:
            first, sizes = self._offsets, self._sizes
            base_id = self._require_registered()
        else:
            first = _kernel.port_p3_gather(_stored_column(base, "offsets"), self._index_ref, _owned=True)
            sizes = _kernel.port_p3_gather(_stored_column(base, "sizes"), self._index_ref, _owned=True)
            base_id = self._ref_base_id
        index = _kernel.port_p3_implicit(first, sizes, rows, _owned=True)
        out = Layer("edge_ref", self._layer, self._datatype, layout=self._layout)
        out._ref_base_id, out._index_ref = base_id, index
        out._edge_owner_id = self._edge_owner_id
        count_route("select_edges")
        return out

    def with_holes(self, *bounds):
        """Filter native polygons by their hole count.

        Returns
        -------
        Layer
            Selected polygons.
        """
        return self._p3_filter("with_holes", "holes", bounds or (1, None))

    def without_holes(self, *bounds):
        """Select native polygons outside a hole-count window.

        Returns
        -------
        Layer
            Selected polygons.
        """
        return self._p3_filter("without_holes", "holes", bounds or (1, None), True)

    def _p3_edges_read(self, merge=True):
        """Read edge semantics and register a separate owner when a merge changes rows.

        Parameters
        ----------
        merge : bool
            Whether this command consumes merged edges.

        Returns
        -------
        tuple
            Reference receiver and native edge handle.
        """
        from davinci.cpproute import CppLayer
        if merge and not self._raw:
            receiver = self._cpp_read_merged()
            return receiver, receiver._cpp_edges()
        edges = self._cpp_edges()
        if merge and not self._raw:
            merged = edges.merged()
            if merged is not None:
                return CppLayer.born("edge", self, merged), merged
        return self, edges

    def _p3_edge_relation(self, name, other, mode, counts, negate):
        """Use shared native counted and mixed edge/polygon relation kernels.

        Parameters
        ----------
        name, other, mode, counts, negate : object
            Command configuration and geometry handles.

        Returns
        -------
        Layer
            Whole selected receiver rows.
        """
        from davinci.cpproute import CppLayer
        from davinci._cppmeets import settled_copy, owned_edges
        copy = settled_copy(self) if kind(self) == "edge" else None
        if copy is not None:
            picked = copy._p3_edge_relation(name, other, mode, counts, negate)
            return owned_edges(self, picked._cpp_edges())
        if mode not in ("interacting", "inside", "outside"):
            self._require_kind("polygon")
            other._require_kind("polygon")
        lo, hi = count_bounds(counts, name)
        argument = CppLayer.adopt(other)
        if kind(self) == "polygon":
            if mode != "interacting":
                other._require_kind("polygon")
            theirs = argument._p3_edges_read(merge=bool(counts))[1]
            region = self._p3_region()
            rows = _kernel.port_p3_region_edge_relation(region, theirs, lo, hi, negate, _owned=True)
            return self._p3_pick(name, region, rows)
        receiver, mine = self._p3_edges_read()
        if mode == "interacting" and not counts and not self._raw and not argument._raw:
            # (1.2.0 took this kernel for neither side raw only)
            picked = _edges_meeting(mine, argument, negate)
            if picked is not None:
                return receiver._cpp_selection(name, mine, picked)
        if kind(other) == "edge":
            theirs = argument._p3_edges_read(merge=mode != "interacting" or bool(counts))[1]
        elif kind(other) == "polygon":
            theirs = argument._p3_region(lend=True)
        else:
            raise TypeError("edge relation requires edges or polygons")
        picked = _kernel.port_p3_edge_relation(mine, theirs, mode, lo, hi, negate)
        return receiver._cpp_selection(name, mine, picked)

    def _p3_attributed(self, condition):
        """Attribute native edge-pair results by both sides, including point edges.

        Returns
        -------
        Layer
            Receiver rows touched by a result.
        """
        from davinci.cpproute import CppLayer, _key
        if kind(condition) == "edge_pair":
            edges = _kernel.port_p3_pair_edges(condition.edge_pair_array, _key(condition))
            condition = CppLayer.born("edge", condition, edges)
            condition._raw = True
        return self.interacting(condition)

    def _p3_angle(self, args, negate):
        """Translate scalar angle syntax and select native directions or corners.

        Parameters
        ----------
        args, negate : object
            Angle values/options and exclusion flag.

        Returns
        -------
        Layer
            Edge references or corner edge pairs.
        """
        from davinci._cppfilters import hier_filter
        from davinci._cpphier import HierCppEdges, HierCppLayer
        name = "without_angle" if negate else "with_angle"
        if isinstance(self, HierCppLayer):
            return self._cpp_angle(name, args, negate)
        if isinstance(self, HierCppEdges) and self._esrc is not None:
            return self._cpp_angle(name, args, negate)
        answer = hier_filter(self, "_cpp_angle", (name, args, negate))
        if answer is not None:
            return answer
        if kind(self) == "polygon":
            return self._p3_corners(args, negate)
        if kind(self) != "edge":
            raise TypeError("angle filters require polygons or edges")
        try:
            edges = self._cpp_edges()
        except NotImplementedError as exc:
            if isinstance(exc.__cause__, OverflowError):
                raise OverflowError(str(exc)) from exc
            raise
        name = "without_angle" if negate else "with_angle"
        rows = self._p3_angle_rows(edges, args, negate)
        return self._cpp_reference(name, edges, rows, edges.select(rows))

    def _p3_angle_rows(self, edges, args, negate):
        """Parse numeric angle parameters without row arithmetic.

        Returns
        -------
        ndarray
            Native passing positions.
        """
        values = list(args)
        if not 1 <= len(values) <= 3:
            name = "without_angle" if negate else "with_angle"
            raise TypeError(f"{name} takes one angle, two, or either of those and 'absolute' -- got {len(args)} arguments")
        marker = values.pop() if len(values) == 3 else None
        if marker is not None and not isinstance(marker, bool) and marker != "absolute":
            raise TypeError("angle's third argument is 'absolute' or a bool")
        second = values[1] if len(values) == 2 else None
        if marker is not None:
            absolute = bool(marker)
        elif isinstance(second, bool) or second == "absolute":
            absolute, values = bool(second), values[:1]
        else:
            absolute = False
        if len(values) == 2 and values[1] is None:
            values.pop()
        if isinstance(values[0], str):
            if len(values) != 1:
                raise TypeError("an angle family takes no second bound")
            family = {"ortho": 1, "diagonal": 2, "diagonal_only": 3}
            if values[0] not in family:
                name = "without_angle" if negate else "with_angle"
                raise ValueError(f"{name} takes an angle in degrees or one of ('ortho', 'diagonal', 'diagonal_only'), got {values[0]!r}")
            return _kernel.port_p3_edge_angle(edges, (1, 0), (1, 0), negate=negate, family=family[values[0]], _owned=True)
        if len(values) == 2 and values[0] is None:
            values[0] = -90
        spelling = values[0]
        values = [float(v) for v in values]  # loop-ok: two scalar bounds
        if any(not -90 <= v <= 90 for v in values):  # loop-ok: scalar parameters
            raise ValueError("edge angles lie within [-90, 90]")
        limit = _kernel.port_p3_edge_angle_limit(edges)
        exact = len(values) == 1
        name = "without_angle" if negate else "with_angle"
        lower = direction(spelling, limit, exact, name)
        upper = lower if exact else direction(values[1], limit, where=name)
        return _kernel.port_p3_edge_angle(edges, lower, upper, exact, negate, absolute, _owned=True)

    def _p3_corners(self, args, negate):
        """Dispatch a complete polygon column to the existing native corner kernel.

        A merged receiver is answered by the region's own corner walk over its
        stored merged rings (``operations/corner_operation.cpp``, one compiled
        call for the whole layer, the layer's merged region reused as it is);
        an explicitly raw receiver keeps the per-row raw walk.

        Returns
        -------
        Layer
            Edge-pair corner markers.
        """
        from davinci.cpproute import count_route, pair_layer
        name = "without_angle" if negate else "with_angle"
        if len(args) not in (1, 2):
            raise TypeError(f"{name} on polygons takes one angle or two, got {len(args)} arguments")
        if isinstance(args[0], (bool, str)):
            raise TypeError(f"{name}({args[0]!r}) is an EDGE option; a polygon receiver measures a CORNER angle over the whole circle and the reference refuses the word on a polygon layer too")
        lo = float(args[0])
        if len(args) == 2 and isinstance(args[1], (bool, str)):
            raise TypeError(f"{name}({args[1]!r}) is an EDGE option; a polygon receiver measures a CORNER angle over the whole circle and the reference refuses the word on a polygon layer too")
        hi = float(args[1]) if len(args) == 2 else lo + .0001
        if self._raw:
            incoming, outgoing = _kernel.port_p3_corners(self._p3_corner_region(), corner_bound(lo), corner_bound(hi), negate, True, _owned=True)
        else:
            incoming, outgoing = _kernel.port_p3_merged_corners(self._p3_region(), lo, hi, negate, _owned=True)
        count_route("without_angle" if negate else "with_angle")
        return pair_layer(self, incoming, outgoing)

    def _p3_corner_region(self):
        """Read an explicitly raw receiver's unmerged source rings for the raw corner walk.

        Returns
        -------
        Region
            Native stored or placed rows before their merged view is built.
        """
        from davinci import flatness
        from davinci.cpproute import _key
        from davinci._cpphier import _projection_of
        from davinci.placement import layout_tree, _stored_rings
        projection = _projection_of(self)
        if projection is not None:
            base, rows = projection
            sizes, x, y = layout_tree(self._layout).expand(*_stored_rings(base.select(rows)), host=True, threads=1)
            return _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
        if self._cpp_hollow() or flatness._is_flat_already(self):
            return self._p3_stored_region()
        sizes, x, y = layout_tree(self._layout).expand(*_stored_rings(self), host=True, threads=1)
        return _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)

    def with_angle(self, *args):
        """Select native edge directions or polygon corners.

        Returns
        -------
        Layer
            Passing edges or corner markers.
        """
        return self._p3_angle(args, False)

    def without_angle(self, *args):
        """Select the native complement of an angle predicate.

        Returns
        -------
        Layer
            Passing edges or corner markers.
        """
        return self._p3_angle(args, True)

    def _p3_area_total(self):
        """Apply raw scalar guards and use the native merged view where representable.

        Returns
        -------
        int
            Exact area in square database units.
        """
        from davinci import flatness
        if not self._cpp_hollow() and flatness._is_flat_already(self):
            value, wide = _kernel.port_p3_raw_area(*_flat_area_columns(self), guard_total=self._raw)
            if self._raw or wide:
                return value
        region = self._p3_region()
        exact = region.exact_area()
        return _kernel.port_p3_total(region, "area") if exact is None else exact

    def _p3_relation_ids(self, other, region, theirs):
        """Pass row identities only where both native columns retain their numbering.

        Returns
        -------
        tuple
            Native identity parameters or two None values for unrelated owners.
        """
        from davinci.cpproute import CppLayer, _set_slot
        if not self._raw or not other._raw:
            return None, None
        if self._layout is not other._layout:
            return None, None
        if self is other or self._source is other:
            return range(region.count()), range(theirs.count())
        a = _set_slot(self, "_ref_base_id") if self.is_ref else _set_slot(self, "_lay_id")
        b = _set_slot(other, "_ref_base_id") if other.is_ref else _set_slot(other, "_lay_id")
        if a is None or a != b:
            return None, None
        base = self._refbase() if self.is_ref else self
        return self._p3_placed_ids(base.size), CppLayer.adopt(other)._p3_placed_ids(base.size)

    def _p3_placed_ids(self, stride):
        """Identify each raw row image by its stored row and placement ordinal.

        Returns
        -------
        ndarray or range
            Stable identities shared by stored subsets of the same owner.
        """
        from davinci import flatness
        if self._cpp_hollow() or flatness._is_flat_already(self):
            return self._reference_index() if self.is_ref else range(self.size)
        from davinci.placement import layout_tree, _stored_rings
        source = layout_tree(self._layout).expand(*_stored_rings(self), with_source=True, host=True, threads=1)[3]
        if self.is_ref:
            source = _kernel.port_p3_gather(self._reference_index(), source, _owned=True)
        return _kernel.port_p3_occurrence_ids(source, stride, _owned=True)

    def ongrid(self, *grid):
        """Test polygon vertices against scalar grids in the native kernel.

        Parameters
        ----------
        grid : tuple
            One grid or independent x and y grids in microns.

        Returns
        -------
        Layer
            Point edge-pair markers at off-grid vertices.
        """
        from davinci.cpproute import count_route, pair_layer
        from davinci._cppfilters import hier_filter
        answer = hier_filter(self, "ongrid", grid)
        if answer is not None:
            return answer
        if len(grid) not in (1, 2):
            raise TypeError("ongrid takes one grid or (gx, gy)")
        self._require_kind("polygon")
        grid = tuple(Fraction(str(v)) for v in grid)  # loop-ok: scalar grid parameters
        gx = int(window((grid[0],), self._dbu(), 1)[0])
        gy = gx if len(grid) == 1 else int(window((grid[1],), self._dbu(), 1)[0])
        if gx < 0 or gy < 0:
            raise ValueError("ongrid requires a positive grid value")
        points = _kernel.port_p3_grid(self._p3_region(), gx, gy, self._raw, _owned=True)
        count_route("ongrid")
        return pair_layer(self, points, points)


COMMANDS = ('area', 'perimeter', 'is_empty', 'strange_polygon_check', 'with_area', 'without_area', 'with_perimeter', 'without_perimeter', 'with_bbox_min', 'without_bbox_min', 'with_bbox_max', 'without_bbox_max', 'with_bbox_width', 'without_bbox_width', 'with_bbox_height', 'without_bbox_height', 'with_area_ratio', 'without_area_ratio', 'with_bbox_aspect_ratio', 'without_bbox_aspect_ratio', 'with_relative_height', 'without_relative_height', 'rectangles', 'non_rectangles', 'squares', 'non_squares', 'rectilinear', 'non_rectilinear', 'area_ratio', 'bbox_aspect_ratio', 'interacting', 'select_interacting', 'not_interacting', 'select_not_interacting', 'overlapping', 'select_overlapping', 'not_overlapping', 'select_not_overlapping', 'covering', 'select_covering', 'not_covering', 'select_not_covering', 'outside', 'select_outside', 'not_outside', 'select_not_outside', 'inside', 'select_inside', 'not_inside', 'select_not_inside', 'select', 'count', 'hier_count', 'multiplicity_totals', 'if_all', 'if_any', 'if_none', 'texts', 'texts_not', 'selected_if', 'select_if', 'select_edges', 'with_holes', 'without_holes', 'with_length', 'without_length', 'with_internal_angle', 'without_internal_angle', 'with_angle', 'without_angle', 'ongrid')
KEYWORD_COMMANDS = COMMANDS
