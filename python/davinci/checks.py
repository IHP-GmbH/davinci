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
"""Public distance argument types, validation and reference-route interfaces."""

from __future__ import annotations

from fractions import Fraction

__all__ = ["DistanceChecksMixin", "Metric", "AngleLimit",
           "ProjectionLimits", "Flag", "PropertyConstraint", "RectFilter",
           "euclidian", "euclidean", "square", "projection",
           "angle_limit", "projection_limits", "projecting",
           "whole_edges", "shielded", "transparent",
           "without_touching_corners", "without_touching_edges",
           "negative", "props_eq", "props_ne", "props_copy",
           "one_side_allowed", "two_sides_allowed",
           "two_connected_sides_allowed", "two_opposite_sides_allowed",
           "three_sides_allowed", "four_sides_allowed"]


RECT_MODES = ("one_side_allowed", "two_sides_allowed",
              "two_connected_sides_allowed", "two_opposite_sides_allowed",
              "three_sides_allowed", "four_sides_allowed")


def length_threshold(um, dbu):
    """Convert a dimension to database units, rounding halves away from zero.

    Parameters
    ----------
    um, dbu : number, int
        Dimension and database units per micron.

    Returns
    -------
    int
        Rounded database units.
    """
    from fractions import Fraction

    exact = Fraction(str(um)) * dbu
    sign = -1 if exact < 0 else 1
    num, den = abs(exact.numerator), exact.denominator
    return sign * ((2 * num + den) // (2 * den))


class Metric:
    """A metric marker: ``euclidian``, ``square`` or ``projection``."""

    __slots__ = ("name",)

    def __init__(self, name):
        """Name the metric.

        Parameters
        ----------
        name : str
            One of ``euclidian``, ``square``, ``projection``.
        """
        self.name = name

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.<name>``.
        """
        return f"davinci.{self.name}"


class AngleLimit:
    """``angle_limit(degrees)``: no check for pairs at or beyond this angle."""

    __slots__ = ("degrees",)

    def __init__(self, degrees):
        """Bind the limit.

        Parameters
        ----------
        degrees : float
            The angle in degrees.
        """
        self.degrees = float(degrees)

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.angle_limit(<degrees>)``.
        """
        return f"davinci.angle_limit({self.degrees:g})"


class ProjectionLimits:
    """``projection_limits(min, max)``, or ``projecting >= value`` and kin.

    The reference's own arithmetic: a ``>=`` bound is the minimum, a
    ``>`` bound is that plus one unit, a ``<`` bound is the maximum
    (exclusive) and a ``<=`` bound is that plus one unit.
    """

    __slots__ = ("ge", "gt", "lt", "le")

    def __init__(self, ge=None, gt=None, lt=None, le=None):
        """Bind the bounds, in microns.

        Parameters
        ----------
        ge, gt, lt, le : float, optional
            The bound each comparison spells; ``None`` where absent.
        """
        self.ge, self.gt, self.lt, self.le = ge, gt, lt, le

    def __ge__(self, value):
        """``projecting >= value``.

        Returns
        -------
        ProjectionLimits
            The minimum bound.
        """
        return ProjectionLimits(ge=value)

    def __gt__(self, value):
        """``projecting > value``.

        Returns
        -------
        ProjectionLimits
            The minimum bound, exclusive.
        """
        return ProjectionLimits(gt=value)

    def __lt__(self, value):
        """``projecting < value``.

        Returns
        -------
        ProjectionLimits
            The maximum bound, exclusive.
        """
        return ProjectionLimits(lt=value)

    def __le__(self, value):
        """``projecting <= value``.

        Returns
        -------
        ProjectionLimits
            The maximum bound, inclusive.
        """
        return ProjectionLimits(le=value)

    def __eq__(self, other):
        """Whether two spellings name the same bounds.

        Returns
        -------
        bool
            Field by field.
        """
        return (isinstance(other, ProjectionLimits)
                and (self.ge, self.gt, self.lt, self.le)
                == (other.ge, other.gt, other.lt, other.le))

    __hash__ = None

    def limits_dbu(self, dbu):
        """``(min, max)`` in dbu, ``None`` where open.

        Parameters
        ----------
        dbu : int
            Database units per micron.

        Returns
        -------
        tuple
            ``(lo, hi)``: ``lo`` inclusive (0 where open), ``hi``
            exclusive (``None`` where open).

        Raises
        ------
        ValueError
            When no bound was given at all.
        """
        if (self.ge, self.gt, self.lt, self.le) == (None,) * 4:
            raise ValueError("projection_limits needs at least one bound")
        lo = 0
        if self.ge is not None:
            lo = length_threshold(self.ge, dbu)
        if self.gt is not None:
            lo = length_threshold(self.gt, dbu) + 1
        hi = None
        if self.le is not None:
            hi = length_threshold(self.le, dbu) + 1
        if self.lt is not None:
            hi = length_threshold(self.lt, dbu)
        return lo, hi

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            Every bound, named.
        """
        return (f"davinci.projection_limits(ge={self.ge}, gt={self.gt}, "
                f"lt={self.lt}, le={self.le})")


class Flag:
    """A bare option marker: ``whole_edges``, ``transparent``, ..."""

    __slots__ = ("name", "value")

    def __init__(self, name, value=True):
        """Name the option and its setting.

        Parameters
        ----------
        name : str
            The option.
        value : bool, optional
            On or off.
        """
        self.name, self.value = name, value

    def __call__(self, value=True):
        """The same option with an explicit setting.

        Returns
        -------
        Flag
            ``Flag(name, bool(value))``.
        """
        return Flag(self.name, bool(value))

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.<name>``.
        """
        return f"davinci.{self.name}"


class RectFilter:
    """A rectangle error filter mode: ``one_side_allowed`` and kin.

    Several may be given at once and they add up, as the reference's
    enum values do: the deck's ``one_side_allowed,
    two_opposite_sides_allowed`` waives a box whose whole-side markers
    sit on one side alone or on two opposite sides.
    """

    __slots__ = ("name",)

    def __init__(self, name):
        """Name the mode.

        Parameters
        ----------
        name : str
            One of :data:`davinci._hostforms.RECT_MODES`.
        """
        self.name = name

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.<name>``.
        """
        return f"davinci.{self.name}"


class PropertyConstraint:
    """``props_eq``, ``props_ne`` or ``props_copy``, and their sums.

    The reference spells the combined form ``props_eq + props_copy``:
    the constraint applies AND the markers keep their subject's net.
    """

    __slots__ = ("name", "copy")

    def __init__(self, name, copy=False):
        """Name the constraint.

        Parameters
        ----------
        name : str
            ``props_eq``, ``props_ne`` or ``props_copy``.
        copy : bool, optional
            Whether the markers carry the subject polygon's net.
        """
        self.name = name
        self.copy = bool(copy) or name == "props_copy"

    @property
    def mode(self):
        """The constraint the kernel applies, or None for ``props_copy``.

        Returns
        -------
        str or None
            ``"eq"``, ``"ne"`` or None.
        """
        return {"props_eq": "eq", "props_ne": "ne"}.get(self.name)

    def __add__(self, other):
        """``props_eq + props_copy``, as the reference spells it.

        Returns
        -------
        PropertyConstraint
            The constraint of the constrained side, copying.

        Raises
        ------
        TypeError
            Two constraints, or anything that is not one.
        """
        if not isinstance(other, PropertyConstraint):
            return NotImplemented
        modes = {self.mode, other.mode} - {None}
        if len(modes) > 1:
            raise TypeError("props_eq and props_ne cannot be combined")
        name = self.name if self.mode is not None else other.name
        return PropertyConstraint(name, copy=self.copy or other.copy)

    def __eq__(self, other):
        """Whether two spellings name the same constraint.

        Returns
        -------
        bool
            By mode and copy flag.
        """
        return (isinstance(other, PropertyConstraint)
                and (self.mode, self.copy) == (other.mode, other.copy))

    __hash__ = None

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.<name>``, plus ``+ davinci.props_copy`` when both.
        """
        if self.copy and self.mode is not None:
            return f"davinci.{self.name} + davinci.props_copy"
        return f"davinci.{self.name}"


euclidian = Metric("euclidian")
euclidean = euclidian
square = Metric("square")
projection = Metric("projection")
whole_edges = Flag("whole_edges")
shielded = Flag("shielded", True)
transparent = Flag("shielded", False)
without_touching_corners = Flag("without_touching_corners")
without_touching_edges = Flag("without_touching_edges")
negative = Flag("negative")
#: The reference's ``foreign`` operand: every other primary polygon
#: except the current one. Accepted as the OTHER layer of
#: ``separation``/``sep``, where the isolated scanner already runs the
#: same foreign scheme; every other two-layer check refuses it by
#: name, because their scanners have no foreign path yet.
foreign = Flag("foreign")
props_eq = PropertyConstraint("props_eq")
props_ne = PropertyConstraint("props_ne")
props_copy = PropertyConstraint("props_copy")
projecting = ProjectionLimits()
one_side_allowed = RectFilter("one_side_allowed")
two_sides_allowed = RectFilter("two_sides_allowed")
two_connected_sides_allowed = RectFilter("two_connected_sides_allowed")
two_opposite_sides_allowed = RectFilter("two_opposite_sides_allowed")
three_sides_allowed = RectFilter("three_sides_allowed")
four_sides_allowed = RectFilter("four_sides_allowed")

# The modes by name, for the keyword spelling's strings.
_RECT_BY_NAME = {m.name: m for m in (
    one_side_allowed, two_sides_allowed, two_connected_sides_allowed,
    two_opposite_sides_allowed, three_sides_allowed, four_sides_allowed)}


def angle_limit(degrees):
    """The reference's ``angle_limit(a)`` marker.

    Parameters
    ----------
    degrees : float
        The limit in degrees.

    Returns
    -------
    AngleLimit
        The marker.
    """
    return AngleLimit(degrees)


def projection_limits(*bounds):
    """The reference's ``projection_limits(min, max)`` / ``(min .. max)``.

    Parameters
    ----------
    *bounds : float or None or tuple
        Two values with ``None`` for an open bound, or one ``(min, max)``
        pair -- Python's spelling of the Ruby range.

    Returns
    -------
    ProjectionLimits
        The option a distance check takes: projections of at least ``min``
        and below ``max`` (microns).

    Raises
    ------
    TypeError
        For anything but two bounds.
    """
    if len(bounds) == 1 and isinstance(bounds[0], (tuple, list)):
        bounds = tuple(bounds[0])
    if len(bounds) != 2:
        raise TypeError("projection_limits takes (min, max), either open "
                        "as None")
    lo, hi = bounds
    return ProjectionLimits(ge=lo, lt=hi)


# The metric words a deck may pass as strings.
_METRIC_WORDS = {"euclidian": "euclidian", "euclidean": "euclidian",
                 "square": "square", "projection": "projection"}

# The ports the deck grammar accepts by keyword, and the marker each is.
_KEYWORDS = ("metric", "metrics", "angle_limit", "projection_limits",
             "whole_edges", "shielded", "transparent", "prop_constraint",
             "zero_distance", "without_touching_corners",
             "without_touching_edges", "negative", "rect_filter")

# Polygon checks sharing the exact whole-side rectangle configuration test.
_RECT_COMMANDS = ("width", "space", "separation", "overlap", "enclosing", "enclosed")

# THE PORTED DECKS' SPELLING OF THE EXPRESSION FORM. Upstream writes
# `plfuse.drc(width != 0.18.um)`; the ported decks write
# `plfuse.width(0.18, filtering_option="!=")`. They are ONE call: the
# keyword builds the same comparison object `davinci.width(...) != 0.18`
# builds, and both go through `davinci.drcexpr.evaluate`.
FILTERING = ("<", "<=", ">", ">=", "==", "!=")


class _Options:
    """The parsed options of one check call."""

    __slots__ = ("metric", "angle", "proj", "whole_edges", "shielded",
                 "zd_mode", "props", "negative", "rect")

    def __init__(self):
        """Every option at the reference's default.

        Notes
        -----
        Euclidean metric, a 90-degree angle limit, no projection
        window, near parts, shielding undecided (the receiver decides),
        the ``touching`` zero-distance mode, no property constraint,
        positive output, no rectangle error filter.
        """
        self.metric = "euclidian"
        self.angle = 90.0
        self.proj = None
        self.whole_edges = False
        self.shielded = None
        self.zd_mode = "touching"
        self.props = None
        self.negative = False
        self.rect = frozenset()


# A flag that sets the zero-distance mode: on and off values.
_FLAG_MODES = {"without_touching_corners": ("overlapping", "touching"),
               "without_touching_edges": ("never", "touching")}


def _apply_flag(opts, flag):
    """Set the option a bare marker names.

    Parameters
    ----------
    opts : _Options
        The options being built.
    flag : Flag
        The marker.

    Returns
    -------
    None
        ``opts`` is updated in place.
    """
    if flag.name == "whole_edges":
        opts.whole_edges = flag.value
    if flag.name == "shielded":
        opts.shielded = flag.value
    if flag.name == "negative":
        opts.negative = flag.value
    if flag.name in _FLAG_MODES:
        on, off = _FLAG_MODES[flag.name]
        opts.zd_mode = on if flag.value else off


def _take_marker(opts, item, where):
    """Apply one positional argument to the options.

    Parameters
    ----------
    opts : _Options
        The options being built.
    item : object
        A marker, a metric word, or the rule value.
    where : str
        The command's name, for the refusals.

    Returns
    -------
    float or None
        The rule value when ``item`` is one, else ``None``.

    Raises
    ------
    TypeError
        On a bare bool, or anything that is not an option.
    """
    if isinstance(item, Metric):
        opts.metric = item.name
        return None
    if isinstance(item, str) and item in _METRIC_WORDS:
        opts.metric = _METRIC_WORDS[item]
        return None
    if isinstance(item, AngleLimit):
        opts.angle = item.degrees
        return None
    if isinstance(item, ProjectionLimits):
        opts.proj = item
        return None
    if isinstance(item, Flag):
        _apply_flag(opts, item)
        return None
    if isinstance(item, PropertyConstraint):
        opts.props = item
        return None
    if isinstance(item, RectFilter):
        opts.rect = opts.rect | {item.name}
        return None
    if isinstance(item, bool):
        raise TypeError(f"{where}: a bare bool is not an option here; "
                        f"spell it as a keyword or as a marker")
    if isinstance(item, (int, float, Fraction)):
        return item
    raise TypeError(f"{where}: unexpected argument {item!r}")


def _keyword_marker(key, item):
    """The marker a keyword spelling names.

    Parameters
    ----------
    key : str
        One of :data:`_KEYWORDS` other than ``zero_distance``.
    item : object
        The keyword's value.

    Returns
    -------
    object
        A marker :func:`_take_marker` accepts.
    """
    if key in ("metric", "metrics"):
        return item if isinstance(item, (Metric, str)) else Metric(str(item))
    if key == "angle_limit":
        return item if isinstance(item, AngleLimit) else AngleLimit(item)
    if key == "projection_limits":
        return (item if isinstance(item, ProjectionLimits)
                else projection_limits(item))
    if key == "prop_constraint":
        return item
    if key == "transparent":
        return Flag("shielded", not bool(item))
    return Flag(key, bool(item))


def _rect_markers(item):
    """The markers a ``rect_filter=`` keyword names.

    Parameters
    ----------
    item : str, RectFilter or sequence of them
        One mode, or several -- the deck's
        ``("one_side_allowed", "two_opposite_sides_allowed")``.

    Returns
    -------
    list of RectFilter
        The markers, in the order given.

    Raises
    ------
    TypeError
        A name that is not a mode.
    """
    items = item if isinstance(item, (tuple, list, set, frozenset)) else (item,)
    out = []
    for one in items:                                # loop-ok: args
        if isinstance(one, RectFilter):
            out.append(one)
        elif isinstance(one, str) and one in _RECT_BY_NAME:
            out.append(_RECT_BY_NAME[one])
        else:
            raise TypeError(f"rect_filter: {one!r} is not a rectangle error "
                            f"filter mode; the modes are "
                            f"{', '.join(RECT_MODES)}")
    return out


def _parse_options(where, args, kwargs, need_value=True):
    """The value and the options of one check call, in the deck grammar.

    Parameters
    ----------
    where : str
        The command's name, for the refusals.
    args : tuple
        Positional arguments after the layers: the value and markers.
    kwargs : dict
        Keyword spellings of the same markers.
    need_value : bool, optional
        Whether a value must be among the arguments. The EXPRESSION
        form carries the value in its comparison -- ``drc(width < 0.5)``
        -- so the marker list there is options only.

    Returns
    -------
    value : float or None
        The rule value in microns, or None when none was needed.
    options : _Options
        Everything else.

    Raises
    ------
    TypeError
        A missing or repeated value, or an unknown keyword.
    """
    opts = _Options()
    value = None
    for item in args:                                # loop-ok: args
        got = _take_marker(opts, item, where)
        if got is not None and value is not None:
            raise TypeError(f"{where}: the value was given twice")
        value = got if got is not None else value
    for key, item in kwargs.items():                 # loop-ok: args
        if key not in _KEYWORDS:
            raise TypeError(f"{where}() got an unexpected keyword {key!r}")
        if key == "zero_distance":
            opts.zd_mode = str(item)
        elif key == "rect_filter":
            for mode in _rect_markers(item):         # loop-ok: args
                _take_marker(opts, mode, where)
        else:
            _take_marker(opts, _keyword_marker(key, item), where)
    if value is None and need_value:
        raise TypeError(f"{where}: a check value must be specified")
    if value is not None and not need_value:
        raise TypeError(f"{where}: the expression form takes its value "
                        f"from the comparison, not from the argument list")
    return value, opts


# Which relation, scope and symmetry each command is, and whether an
# edge receiver may run it (dbAsIfFlatRegion.cc:1179-1235, _drc_layer.rb).
_COMMANDS = {
    "width": ("width", False, True, True),
    "space": ("space", False, True, True),
    "notch": ("space", False, True, False),
    "isolated": ("space", True, True, False),
    "separation": ("space", True, False, True),
    "overlap": ("width", True, False, True),
    "enclosing": ("overlap", True, False, True),
    "enclosed": ("inside", True, False, True),
}


def _refuse(where, opts, is_edges, on_edges):
    """Raise for the options and receivers the reference refuses too.

    Parameters
    ----------
    where : str
        The command.
    opts : _Options
        The parsed options.
    is_edges : bool
        Whether the receiver holds edges.
    on_edges : bool
        Whether the command exists on an edge receiver at all.

    Returns
    -------
    None
        Or a raise.

    Raises
    ------
    TypeError
        An edge receiver where the reference has none, shielding on
        one, a property constraint on one, a same-net / different-net
        constraint on ``width``, or the rectangle error filter on an
        edge receiver or a single-layer check.
    ValueError
        Negative output together with a property constraint.
    """
    if is_edges and not on_edges:
        raise TypeError(f"{where} requires a polygon layer; the reference "
                        f"has no edge form of it")
    if opts.props is not None and is_edges:
        raise TypeError(f"{where}: a property constraint needs polygon "
                        f"receivers; an edge layer carries no nets")
    if opts.props is not None and opts.props.mode \
            and where in ("width", "notch"):
        raise TypeError(f"{where}: {opts.props.name} cannot be used with "
                        f"an intra-polygon check -- only props_copy can")
    # NEITHER BRANCH IMPLEMENTED THE COMBINATION, and it is not a gap
    # that reasoning can close: the negative answer is the subject
    # edges the check did NOT report, so there is no pair to constrain
    # by net and no marker to stamp with one. Refused here rather than
    # run with one of the two silently ignored.
    if opts.negative and opts.props is not None:
        raise ValueError(f"{where}: `negative` and {opts.props.name} "
                         f"cannot be combined -- a negative answer names "
                         f"no pair to constrain and no marker to stamp")
    if is_edges and opts.shielded is not None:
        raise TypeError(f"{where}: shielding can only be used for "
                        f"polygon layers")
    # THE RECTANGLE ERROR FILTER IS A POLYGON QUESTION -- a box has
    # sides, an edge collection has none. Width and space use the same
    # first-edge side matching as the two-layer checks.
    if opts.rect and is_edges:
        raise TypeError(f"{where}: the rectangle error filter needs a "
                        f"polygon receiver; an edge layer has no sides")
    if opts.rect and where not in _RECT_COMMANDS:
        raise TypeError(f"{where}: the rectangle error filter is not "
                        f"available on {where}; the isolated form was "
                        f"measured malformed -- it runs on "
                        f"{', '.join(_RECT_COMMANDS)}")
    # NEGATIVE OUTPUT IS POLYGON-ONLY, and the reference says so in the
    # same breath as shielding: `_drc_layer.rb:4398` raises "Negative
    # output can only be used for polygon layers" on the edge branch,
    # because the negative answer is the parts of the SUBJECT REGION's
    # edges the check did not report and an edge collection has no
    # region to take them from.
    if is_edges and opts.negative:
        raise TypeError(f"{where}: negative output can only be used for "
                        f"polygon layers")


def _refuse_raw(layer, where, role):
    """Refuse a RAW layer in a distance check, naming the gap.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver or the other layer.
    where : str
        The command's name.
    role : str
        ``"receiver"`` or ``"other layer"``, for the message.

    Raises
    ------
    NotImplementedError
        When ``layer`` was made by ``raw()``.

    Notes
    -----
    THE REFERENCE MEASURES A RAW REGION POLYGON BY POLYGON -- each
    against itself for ``width`` and against every other for ``space``,
    cut lines and the inner edges of overlapping polygons included --
    and this engine's checks measure the merged region's edges. That
    is a different answer on overlapping rows, not the same one more
    slowly, so it is refused rather than approximated. No shipped PDK
    deck checks a raw layer; every upstream use of ``raw`` is
    a per-polygon select or an outward size.
    """
    probe = getattr(layer, "is_raw", None)
    if probe is not None and probe():
        raise NotImplementedError(
            f"{where}: the {role} is RAW, and a distance check under raw "
            f"semantics -- each polygon measured alone, inner edges "
            f"included -- is not implemented; call merged() first for the "
            f"merged-semantics check, which is what every deck rule asks")


def _require_nets(where, props, me, other):
    """Refuse a property constraint on a receiver that carries no nets.

    Parameters
    ----------
    where : str
        The command.
    props : PropertyConstraint
        The constraint.
    me, other : Layer
        The receivers, ``other`` possibly None.

    Returns
    -------
    None
        Or a raise.

    Raises
    ------
    TypeError
        When a receiver has no net column. The reference would run the
        check with every shape at property 0 -- ``props_eq`` checks
        everything and ``props_ne`` nothing, silently (measured); a
        deck that lost its nets to a boolean deserves to hear it.
    """
    from davinci._kernel import _connectivity_has_nets

    bare = me if not _connectivity_has_nets(me) else other
    if bare is not None and not _connectivity_has_nets(bare):
        raise TypeError(
            f"{where}: {props!r} needs net-carrying receivers, and "
            f"layer {bare.layer}/{bare.datatype} carries no net "
            f"column -- take it from connectivity.nets(layer); a "
            f"boolean or a sizing drops the column, as the reference "
            f"erases properties there")


_REFERENCE = None


def _reference():
    """Load the preserved oracle only for a reference-route call.

    Returns
    -------
    module
        Original geometry bodies sharing the public argument types.
    """
    global _REFERENCE
    if _REFERENCE is None:
        from davinci._command_bodies import checks as bodies

        for name, value in tuple(globals().items()):  # loop-ok: interface symbols
            if name in vars(bodies) and not name.startswith("__") and name != "DistanceChecksMixin":
                setattr(bodies, name, value)
        _REFERENCE = bodies
    return _REFERENCE


class DistanceChecksMixin:
    """Public checks commands over preserved bodies."""

    __slots__ = ()

    def _check_receiver(self, where, other=None):
        """Delegate reference execution through the preserved interface.

        Returns
        -------
        object
            The reference route's prepared state or result.
        """
        return _reference().DistanceChecksMixin._check_receiver(self, where, other)

    def _check_other_kind(self, where, other):
        """Delegate reference execution through the preserved interface.

        Returns
        -------
        object
            The reference route's prepared state or result.
        """
        return _reference().DistanceChecksMixin._check_other_kind(self, where, other)

    def _check_other(self, where, other, is_edges):
        """Delegate reference execution through the preserved interface.

        Returns
        -------
        object
            The reference route's prepared state or result.
        """
        return _reference().DistanceChecksMixin._check_other(self, where, other, is_edges)

    def _prepare(self, where, other, args, kwargs, need_value=True):
        """Delegate reference execution through the preserved interface.

        Returns
        -------
        object
            The reference route's prepared state or result.
        """
        return _reference().DistanceChecksMixin._prepare(self, where, other, args, kwargs, need_value)

    def _distance_check(self, where, other, args, kwargs):
        """Delegate reference execution through the preserved interface.

        Returns
        -------
        object
            The reference route's prepared state or result.
        """
        return _reference().DistanceChecksMixin._distance_check(self, where, other, args, kwargs)

    def width(self, *args, **kwargs):
        """Find facing edges where the width is below the minimum.

        Parameters
        ----------
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.width(self, *args, **kwargs)

    def space(self, *args, **kwargs):
        """Find facing outside edges closer than the minimum spacing.

        Parameters
        ----------
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.
            For example, pass ``square, whole_edges`` after the distance or use
            ``metric=square, whole_edges=True``.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.space(self, *args, **kwargs)

    def notch(self, *args, **kwargs):
        """Find spacing violations within a single polygon.

        Parameters
        ----------
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.notch(self, *args, **kwargs)

    def isolated(self, *args, **kwargs):
        """Find spacing violations between different polygons.

        Parameters
        ----------
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.isolated(self, *args, **kwargs)

    def separation(self, other, *args, **kwargs):
        """Find spacing violations between this layer and the other layer.

        Parameters
        ----------
        other : Layer
            Partner layer for the check.
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.separation(self, other, *args, **kwargs)

    def sep(self, other, *args, **kwargs):
        """Check separation from the other layer, as for separation().

        Parameters
        ----------
        other : Layer
            Partner layer for the check.
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.sep(self, other, *args, **kwargs)

    def overlap(self, other, *args, **kwargs):
        """Find where this layer overlaps the other by less than the minimum.

        Parameters
        ----------
        other : Layer
            Partner layer for the check.
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.overlap(self, other, *args, **kwargs)

    def enclosing(self, other, *args, **kwargs):
        """Find where this layer encloses the other by less than the minimum.

        Parameters
        ----------
        other : Layer
            Partner layer for the check.
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.enclosing(self, other, *args, **kwargs)

    def enclosed(self, other, *args, **kwargs):
        """Find where the other layer encloses this one by less than the minimum.

        Parameters
        ----------
        other : Layer
            Partner layer for the check.
        *args
            Minimum distance in microns, followed by optional markers.
            The default metric is Euclidean.
        **kwargs
            Options by keyword. See :ref:`syntax-the-options` for metrics,
            edge, angle, projection and property options for each receiver.

        Returns
        -------
        Layer
            The violating edge pairs by default. Equality and inequality
            with ``filtering_option`` return an edge layer.
        """
        return _reference().DistanceChecksMixin.enclosed(self, other, *args, **kwargs)

    def strange_polygon_check(self):
        """Run the native raw-polygon winding check.

        Returns
        -------
        Layer
            Polygon markers in their source cells.
        """
        from davinci._strange import check

        return check(self)

    def ongrid(self, *grid):
        """Find polygon vertices off the grid.

        Parameters
        ----------
        *grid
            One pitch for both axes or separate x and y pitches in microns.
            A zero pitch disables the check on that axis.

        Returns
        -------
        Layer
            An edge-pair layer with one point marker per off-grid vertex.
        """
        return _reference().DistanceChecksMixin.ongrid(self, *grid)


def __getattr__(name):
    """Forward private implementation helpers.

    Parameters
    ----------
    name : str
        Module attribute name.

    Returns
    -------
    object
        Attribute from the preserved body module.
    """
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_reference(), name)
