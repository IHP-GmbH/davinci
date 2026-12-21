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
"""THE DISTANCE CHECKS, as one mixin beside the layer they belong to.

Nine commands, eight of them one machine. ``width``, ``space``,
``isolated``, ``separation`` (and its alias ``sep``), ``overlap``,
``enclosing`` and ``enclosed`` are one C++ edge-pair check
(``src/kernel/checks/distance_checks.cpp``) under a different relation, scope and operand pairing; ``ongrid`` is a
per-vertex predicate over the merged rows. Every one of them returns a
registered owning EDGE-PAIR layer through ``Layer.from_edge_pairs``.

THE ARGUMENT GRAMMAR IS THE REFERENCE'S AND THE PORTED DECKS' AT ONCE.
The reference spells options as bare marker identifiers after the
value -- ``space(0.5, euclidian, angle_limit(135))`` -- and the ported
decks spell them as keywords with the American spelling --
``space(0.5, metric=davinci.euclidean, transparent=True)``. Both are
one code path: a marker object is recognised by its class whether it
arrived positionally or by keyword, exactly as ``sized`` takes a corner
mode and ``with_angle`` takes ``absolute``.

WHAT IS MERGED. Nothing here merges its receiver -- the caller does,
deliberately, by calling ``merged()`` -- and the reference's own checks
run over merged inputs, so a deck that wants the reference's answer
merges first on both engines. The exception is ``ongrid``, whose
predicate is STRUCTURAL over the split-ring form: a keyhole's cut line
is two vertices the shape does not have plus one visited twice, and a
per-vertex command cannot read it any more than ``corners`` can.

THE PROPERTY CONSTRAINTS READ THE NET COLUMN. ``props_eq`` and
``props_ne`` restrict a check to pairs of the same, or of different,
nets -- the reference's ``SamePropertiesConstraintDrop`` and
``DifferentPropertiesConstraintDrop`` -- and need a receiver that
carries ``net_ids`` (``connectivity.nets(layer)``); one that does not is
REFUSED rather than checked with every shape at one silent property,
which is what the reference does. ``props_copy`` constrains nothing and
stamps every marker with its subject polygon's net; ``props_eq +
props_copy`` does both. The test itself sits inside the C++ check's
pair scan (the route's net match, ``_cppchecks._net_match``), not on
the answer.

THE RECTANGLE ERROR FILTER APPLIES TO POLYGON DISTANCE CHECKS.
``one_side_allowed`` and kin waive a box subject's whole-side markers
when the sides they sit on form an allowed configuration -- the IHP
endcap rules' "at a corner at least one side must be an endcap" -- and
the C++ rectangle filter (``src/kernel/checks/rect_filter.hpp``)
carries the measured semantics. The
ported decks spell it ``rect_filter=("one_side_allowed",
"two_opposite_sides_allowed")``; the reference's bare markers are
accepted too. Width and space use the same directed-first-edge side test.

WHAT IS REFUSED, and why, is on each method: a same-net or
different-net constraint on ``width`` (an intra-polygon check, as the
reference refuses it), on an edge receiver, or combined with negative
output; the opposite error filter; the rectangle error filter on
``notch`` or ``isolated``; shielding on an edge receiver; and the two
region-only checks on an edge receiver.
"""

from __future__ import annotations

from davinci._command_bodies import unanswered

from davinci._hostforms import RECT_MODES, length_threshold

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
    if isinstance(item, (int, float)):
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

    bare = me if not _connectivity_has_nets(me, public=True) else other
    if bare is not None and not _connectivity_has_nets(bare, public=True):
        raise TypeError(
            f"{where}: {props!r} needs net-carrying receivers, and "
            f"layer {bare.layer}/{bare.datatype} carries no net "
            f"column -- take it from connectivity.nets(layer); a "
            f"boolean or a sizing drops the column, as the reference "
            f"erases properties there")


class DistanceChecksMixin:
    """The nine distance commands, mixed into ``Layer``."""

    __slots__ = ()

    def _check_receiver(self, where, other=None):
        """This layer routed, and whether it holds edges.

        Parameters
        ----------
        where : str
            The command.
        other : Layer or None, optional
            The second layer of a two-layer check, which can send the
            pair deep on its own.

        Returns
        -------
        tuple
            ``(layer, is_edges, deep)``: the receiver itself, whether it
            holds edges, and False -- the interface checks the call, it
            routes nothing.

        Raises
        ------
        TypeError
            On a receiver of any other kind.
        """
        base = self.lay_type.removesuffix("_ref")
        _refuse_raw(self, where, "receiver")
        if base in ("edge", "polygon"):
            return self, base == "edge", False
        raise TypeError(f"{where} takes a polygon or edge layer, got "
                        f"{self.lay_type!r}")

    def _check_other_kind(self, where, other):
        """The other edge layer of a DEEP edge check, kept as it is.

        Returns
        -------
        Layer or None
            ``other`` itself -- the walk wants its rows where they are.

        Raises
        ------
        TypeError
            When it is not an edge layer.
        NotImplementedError
            When it views another layout, or none.
        """
        from davinci.layer import Layer

        if other is None:
            return None
        if not isinstance(other, Layer):
            raise TypeError(f"{where} needs a Layer as the other layer, "
                            f"got {type(other).__name__}")
        _refuse_raw(other, where, "other layer")
        o_base = other.lay_type.removesuffix("_ref")
        if o_base != "edge":
            raise TypeError(f"{where} needs the same type on both sides: "
                            f"the receiver holds edge rows and the other "
                            f"layer holds {o_base} rows")
        if other._layout is None or other._layout is not self._layout:  # noqa: SLF001
            raise NotImplementedError(
                f"{where}: the deep edge check walks ONE layout's "
                f"placements, and the other layer views a different one "
                f"-- flatten the design")
        return other

    def _check_other(self, where, other, is_edges):
        """The other layer of a two-layer check, routed flat.

        Returns
        -------
        Layer or None
            The routed other layer.

        Raises
        ------
        TypeError
            When it is not a layer, or not of the receiver's kind.
        """
        from davinci.layer import Layer

        if other is None:
            return None
        if not isinstance(other, Layer):
            raise TypeError(f"{where} needs a Layer as the other layer, "
                            f"got {type(other).__name__}")
        kind = "edge" if is_edges else "polygon"
        o_base = other.lay_type.removesuffix("_ref")
        _refuse_raw(other, where, "other layer")
        if o_base != kind:
            raise TypeError(f"{where} needs the same type on both sides: "
                            f"the receiver holds {kind} rows and the other "
                            f"layer holds {o_base} rows")
        return other._routed_edges(where) if is_edges else other.as_flat()

    def _prepare(self, where, other, args, kwargs, need_value=True):
        """Everything one check call settles BEFORE its distance.

        Parameters
        ----------
        where : str
            The command's name.
        other : Layer or None
            The second layer of a two-layer check.
        args, kwargs : tuple, dict
            The value and the option markers.
        need_value : bool, optional
            False for the expression form, whose value is in its
            comparison and not in its argument list.

        Returns
        -------
        Prepared
            The receiver, the other layer, the parsed options and the
            rule value -- everything a run needs except the distance.

        Notes
        -----
        SPLIT OUT SO THE EXPRESSION FORM PAYS THE SETUP ONCE. A
        ``drc(width == v)`` runs the same check at TWO distances over
        the same operands (:mod:`davinci.drcexpr`), and routing the
        receiver, refusing the impossible options and parsing the
        markers twice would be two chances to disagree with itself.
        """
        relation, different_polygons, symmetric, on_edges = _COMMANDS[where]
        value, opts = _parse_options(where, args, kwargs, need_value)
        me, is_edges, deep = self._check_receiver(where, other)
        _refuse(where, opts, is_edges, on_edges)
        raise unanswered(where)

    def _distance_check(self, where, other, args, kwargs):
        """One command, over the receiver and an optional other layer.

        Returns
        -------
        Layer
            The registered edge-pair layer, or -- when a
            ``filtering_option`` was given -- whatever the expression
            form that keyword spells returns.
        """

        kwargs = dict(kwargs)
        kwargs.pop("filtering_option", None)
        raise unanswered(where)

    # ------------------------------------------------------ single layer

    def width(self, *args, **kwargs):
        """The width check: edges of ONE polygon facing each other closer than the value.

        Parameters
        ----------
        *args
            The value in microns, then any markers: a metric
            (``euclidian`` -- the default -- ``square`` or
            ``projection``), ``angle_limit(N)``, ``projection_limits(min,
            max)`` or ``projecting >= N``, ``whole_edges``,
            ``transparent`` / ``shielded``, ``without_touching_corners``,
            ``without_touching_edges``.
        **kwargs
            The same options by keyword, as the ported decks spell them:
            ``metric=``, ``angle_limit=``, ``projection_limits=``,
            ``whole_edges=``, ``transparent=``, ``shielded=``.

        Returns
        -------
        Layer
            A registered owning ``edge_pair`` layer, every pair
            SYMMETRIC.

        Notes
        -----
        THE RECEIVER IS NOT MERGED; the caller merges. The reference
        merges its input first, so a deck that wants the reference's
        answer calls ``merged()`` before this on both engines. A polygon
        receiver runs with shielding unless ``transparent`` is given;
        an edge receiver pairs every edge with every other and cannot
        be shielded, which the reference refuses too.
        """
        return self._distance_check("width", None, args, kwargs)

    def space(self, *args, **kwargs):
        """The space check: outside sides facing each other, intra AND inter polygon.

        See :meth:`width` for the options.

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, every pair symmetric.
        """
        return self._distance_check("space", None, args, kwargs)

    def notch(self, *args, **kwargs):
        """The space check WITHIN one polygon only. Polygon layers only.

        Parameters
        ----------
        *args, **kwargs
            The value and the options, as for :meth:`width` -- except
            the rectangle error filter, which the reference refuses
            here exactly as it does on ``width``, and the same-net /
            different-net constraints, refused for the same
            intra-polygon reason.

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, every pair symmetric.

        Notes
        -----
        THE THIRD OF THE SPACE TRIO, and the reference's own split:
        ``space`` looks at every facing pair, ``isolated`` only across
        polygons, ``notch`` only within one -- its
        ``run_single_polygon_check(SpaceRelation)``, which is
        ``width``'s scanner with ``space``'s relation
        (dbAsIfFlatRegion.cc:1203). So a slot cut into a plate is
        notch's to report and isolated's to ignore, and two plates
        facing each other the other way round.
        """
        return self._distance_check("notch", None, args, kwargs)

    def isolated(self, *args, **kwargs):
        """The space check between DIFFERENT polygons only. Polygon layers only.

        See :meth:`width` for the options.

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, every pair symmetric.
        """
        return self._distance_check("isolated", None, args, kwargs)

    # --------------------------------------------------------- two layers

    def separation(self, other, *args, **kwargs):
        """The space check between this layer and another.

        Parameters
        ----------
        other : Layer
            The other layer, of the receiver's own kind.
        *args, **kwargs
            The value and the options, as for :meth:`width`.

        Returns
        -------
        Layer
            An ``edge_pair`` layer; the FIRST edge of every pair is the
            receiver's.
        """
        return self._distance_check("separation", other, args, kwargs)

    def sep(self, other, *args, **kwargs):
        """An alias of :meth:`separation`, as the reference has it.

        Parameters
        ----------
        other : Layer
            The other layer, of the receiver's own kind.
        *args, **kwargs
            The value and the options, as for :meth:`width`.

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, the first edge this layer's.
        """
        return self._distance_check("separation", other, args, kwargs)

    def overlap(self, other, *args, **kwargs):
        """The two-layer width check: this layer must overlap the other by the value.

        Parameters
        ----------
        other : Layer
            The layer this one must overlap.
        *args, **kwargs
            The value and the options, as for :meth:`width`.

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, the first edge this layer's.
        """
        return self._distance_check("overlap", other, args, kwargs)

    def enclosing(self, other, *args, **kwargs):
        """This layer must enclose the other by the value.

        Parameters
        ----------
        other : Layer
            The layer this one must enclose.
        *args, **kwargs
            The value and the options, as for :meth:`width`, plus the
            rectangle error filter (below).

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, the first edge this layer's.

        Notes
        -----
        Takes the rectangle error filter -- ``one_side_allowed`` and
        kin, or ``rect_filter=(...)`` -- like every two-layer check.
        """
        return self._distance_check("enclosing", other, args, kwargs)

    def enclosed(self, other, *args, **kwargs):
        """This layer must be enclosed by the other by the value.

        Parameters
        ----------
        other : Layer
            The layer that must enclose this one.
        *args, **kwargs
            The value and the options, as for :meth:`width`, plus the
            rectangle error filter (below).

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer, the first edge this layer's.

        Notes
        -----
        THE ENDCAP RULES' HOME. IHP's ``V4.c1`` / ``M5.c1`` -- "at a
        corner at least one side must be an endcap" -- is
        ``via.enclosed(metal, 0.05, projection, whole_edges,
        one_side_allowed, two_opposite_sides_allowed)``: a box via
        under the endcap value on one side alone, or on two opposite
        sides, is waived; on two adjacent sides it is reported. The C++
        rectangle filter (``src/kernel/checks/rect_filter.hpp``)
        carries the measured semantics.
        """
        return self._distance_check("enclosed", other, args, kwargs)

    def strange_polygon_check(self):
        """Return the area parts of raw polygons that have invalid winding.

        Returns
        -------
        Layer
            A polygon marker layer. Each input row is checked independently,
            regardless of raw/merged semantics: overlapping different rows
            never cause a marker. No input merge is performed.

        Notes
        -----
        Let w be a polygon's integer winding away from its edges. If both
        positive and negative winding regions exist, report its entire
        nonzero-winding support (both lobes of a figure eight). Otherwise
        orient its nonzero winding positively and report exactly w > 1.
        Crossings are rounded to the nearest database grid point by the
        native sweep. Zero-area parts yield no polygon marker.

        A keyhole's coincident antiparallel cut edges cancel. Spikes and
        same-winding lobes touching at a single vertex are legal and give
        nothing; opposite-winding lobes are non-orientable and are reported,
        even if they only meet at a vertex.

        In hierarchy, each cell's own polygons are checked once and markers
        retain cell context. Magnified and rotated placements retain the
        source-cell verdict; rounding during projection can change topology.
        To check that rounded projection instead, flatten the input first.
        All compute preferences use the same C++ winding sweeps.
        """

        raise unanswered("strange_polygon_check")

    # -------------------------------------------------------------- ongrid

    def ongrid(self, *grid):
        """One single-point marker per vertex off the grid.

        Parameters
        ----------
        *grid : float
            One grid for both axes, or ``(gx, gy)``, in microns. A grid
            of zero switches that axis off.

        Returns
        -------
        Layer
            An ``edge_pair`` layer of degenerate pairs -- each edge is
            the offending point -- not symmetric.

        Raises
        ------
        TypeError
            On an edge receiver, or a wrong arity.
        ValueError
            On a negative grid.

        Notes
        -----
        OVER THE SPLIT-RING FORM, structurally, as ``corners`` is: a
        keyhole's cut line is two vertices the shape does not have plus
        one visited twice, and the reference's own reader never sees
        them. Every ring is a hull or a hole with each vertex once.

        AND ONLY OVER THE MERGED SHAPE'S CORNERS: a vertex whose two
        edges run on one line is not a corner, and the rule is
        ``with_angle``'s -- a zero turn is dropped. The union keeps the
        joint where two rings met along a line, so two boxes abutting
        at an off-grid x, one on-grid box once merged, reported the
        seam's two ends. Under ``raw`` nothing is merged and every drawn
        vertex is read, a collinear one too.

        THE GRID IS TESTED BEFORE THE TURN. The answer is usually empty,
        so the turn is computed only for the vertices already off the
        grid: one bool per vertex
        plus O(1) per off-grid vertex, instead of a whole-layer corner
        pass of ~90 B per vertex.
        """

        raise unanswered("ongrid")
