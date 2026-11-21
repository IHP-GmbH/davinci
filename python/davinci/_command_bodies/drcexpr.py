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
"""THE UNIVERSAL DRC EXPRESSION FORM: ``layer.drc(<check> <op> <value>)``.

    poly2.drc(davinci.enclosing(comp, davinci.projection) == 0.2)
    plfuse.drc(davinci.width != 0.18)
    edges.drc(davinci.length > 50)

NOT A PARSER. Every reference expression the three decks hold is ONE
comparison over ONE check, and the comparison machinery is already an
object in this package: ``ProjectionLimits`` in :mod:`davinci.checks`
collects ``ge``/``gt``/``lt``/``le`` off Python's own comparison methods
and hands back a pair of integer bounds. :class:`Bounds` here is its
sibling -- the same four fields, one more (``mode_or``, which ``!=``
needs), and the same job.

THE POLARITY IS THE WHOLE POINT. ``a.width(0.5)`` reports where the
width is LESS than 0.5; ``a.drc(width == 0.5)`` reports where it is
EXACTLY 0.5, and ``!= 0.5`` reports both sides at once. Getting the
inversion wrong produces a complete, plausible, wrong answer, so every
operator here is the reference's own arithmetic, read at source
(``DRCOpNodeWithCompare`` and ``DRCOpNodeCheck::do_create_node``,
``_drc_complex_ops.rb:146-230, 1952-2006``):

======  =========================================  ==================
op      what the reference builds                  davinci returns
======  =========================================  ==================
``<``   ``check(v)``                               edge PAIRS
``<=``  ``check(v + 1)``                           edge PAIRS
``>``   ``check(v + 1, negative)``                 edge PAIRS
``>=``  ``check(v, negative)``                     edge PAIRS
``==``  ``edges(check(v+1)) - edges(check(v))``    EDGES
``!=``  ``edges(check(v)) + first(neg(v+1))``      EDGES
======  =========================================  ==================

so ``==`` and ``!=`` change the KIND of the answer -- which the ported
decks already record beside their fenced rules: *"enclosing(...,
filtering_option='==') returns an EdgeSet"*.

THE VALUE IS CONVERTED ONCE, EXACTLY, and every ``+ 1`` is a database
unit and not an epsilon: ``length_threshold`` reads the printed decimal
as a fraction, so ``drc(length > 50)`` excludes an edge exactly 50 um
long by taking 50 001 dbu as its floor rather than by comparing floats
at 50.000001.

TWO SPELLINGS, ONE CALL. The reference writes the expression; the
ported decks write ``plfuse.width(0.18, filtering_option="!=")``.
:func:`bounds_of` turns the keyword into the same :class:`Bounds` the
operator builds, and both reach :func:`evaluate`.
"""

from __future__ import annotations

from davinci._command_bodies import unanswered

from davinci._hostforms import length_threshold


__all__ = ["Bounds", "CheckExpr", "LengthExpr", "DrcExprMixin",
           "FILTERING", "bounds_of", "width", "space",
           "isolated", "separation", "sep", "overlap", "enclosing",
           "enclosed", "length"]

#: The six comparisons a ``filtering_option`` keyword may spell.
FILTERING = ("<", "<=", ">", ">=", "==", "!=")

#: The checks the reference reads through ``new_edges`` rather than
#: ``new_edge_pair_to_first_edges``, because both marker edges are the
#: subject's. Its own test is ``check == :width || check == :notch``
#: (_drc_complex_ops.rb:1987): a same-polygon check.
_SAME_POLYGON = ("width", "notch")


class Bounds:
    """The bounds one comparison over a check or a filter collects.

    Attributes
    ----------
    lt, le, gt, ge : float or None
        The bound each operator spells, in microns.
    mode_or : bool
        True for ``!=``, where the two bounds are a UNION and not a
        window -- the reference's own flag of the same name.

    Notes
    -----
    THE SIBLING OF ``ProjectionLimits``, deliberately: that class
    already collects ``>=``/``>``/``<``/``<=`` off Python's comparison
    methods and converts them to integer bounds in one place, and this
    is the same shape with ``==``, ``!=`` and the union flag added.
    """

    __slots__ = ("lt", "le", "gt", "ge", "mode_or")

    def __init__(self, lt=None, le=None, gt=None, ge=None, mode_or=False):
        """Bind the bounds.

        Parameters
        ----------
        lt, le, gt, ge : float, optional
            The bound each comparison spells; None where absent.
        mode_or : bool, optional
            Whether the two bounds are a union.
        """
        self.lt, self.le, self.gt, self.ge = lt, le, gt, ge
        self.mode_or = bool(mode_or)

    def limits_dbu(self, dbu):
        """``(below, start)`` in dbu: the reference's two check distances.

        Parameters
        ----------
        dbu : int
            Database units per micron.

        Returns
        -------
        below : int or None
            Report where the measured value is strictly BELOW this, or
            None where the comparison has no upper bound.
        start : int or None
            Report where it is AT OR ABOVE this, or None where the
            comparison has no lower bound.

        Raises
        ------
        ValueError
            When no bound was given, or one is negative.

        Notes
        -----
        THE REFERENCE'S OWN ARITHMETIC, ``DRCOpNodeCheck::
        do_create_node``: an upper bound is ``value`` when exclusive and
        ``value + 1`` when inclusive, and a lower bound is ``value``
        when inclusive and ``value + 1`` when exclusive. The ``+ 1`` is
        one database unit; a measured distance is an integer number of
        them, so ``< v + 1`` IS ``<= v`` exactly, and nothing here
        compares floats.
        """
        below = start = None
        if self.le is not None:
            below = length_threshold(self.le, dbu) + 1
        elif self.lt is not None:
            below = length_threshold(self.lt, dbu)
        if self.ge is not None:
            start = length_threshold(self.ge, dbu)
        elif self.gt is not None:
            start = length_threshold(self.gt, dbu) + 1
        if below is None and start is None:
            raise ValueError("a drc expression needs a comparison against "
                             "a value")
        if (below is not None and below < 0) or (start is not None
                                                 and start < 0):
            raise ValueError("a drc expression compares against a "
                             "non-negative value")
        return below, start

    def __repr__(self):
        """The bounds, named.

        Returns
        -------
        str
            Every field.
        """
        return (f"Bounds(lt={self.lt}, le={self.le}, gt={self.gt}, "
                f"ge={self.ge}, mode_or={self.mode_or})")


def bounds_of(where, option, value):
    """The bounds a ``filtering_option`` keyword spells.

    Parameters
    ----------
    where : str
        The command's name, for the message.
    option : str
        One of :data:`FILTERING`.
    value : float
        The rule value in microns.

    Returns
    -------
    Bounds
        The same object the matching operator builds.

    Raises
    ------
    TypeError
        For an option that is not one of the six.
    """
    if option not in FILTERING:
        raise TypeError(f"{where}: filtering_option must be one of "
                        f"{list(FILTERING)}, got {option!r}")
    if option == "<":
        return Bounds(lt=value)
    if option == "<=":
        return Bounds(le=value)
    if option == ">":
        return Bounds(gt=value)
    if option == ">=":
        return Bounds(ge=value)
    if option == "==":
        return Bounds(le=value, ge=value)
    return Bounds(lt=value, gt=value, mode_or=True)


class _Comparable:
    """A node that builds :class:`Bounds` from Python's comparisons.

    Notes
    -----
    EACH COMPARISON RETURNS A NEW NODE, never a mutated one, so the
    module-level ``davinci.length`` can be shared and compared against
    as often as a deck likes. ``__hash__`` is removed because ``__eq__``
    no longer answers a question about identity -- exactly as
    ``ProjectionLimits`` does it.
    """

    __slots__ = ()

    def _bound(self, **kw):
        """A copy of this node carrying the comparison.

        Returns
        -------
        _Comparable
            The new node.
        """
        raise NotImplementedError

    def __lt__(self, value):
        """``expr < value``: below it, exclusive.

        Returns
        -------
        _Comparable
            The bounded node.
        """
        return self._bound(lt=value)

    def __le__(self, value):
        """``expr <= value``: below it, inclusive.

        Returns
        -------
        _Comparable
            The bounded node.
        """
        return self._bound(le=value)

    def __gt__(self, value):
        """``expr > value``: above it, exclusive.

        Returns
        -------
        _Comparable
            The bounded node.
        """
        return self._bound(gt=value)

    def __ge__(self, value):
        """``expr >= value``: above it, inclusive.

        Returns
        -------
        _Comparable
            The bounded node.
        """
        return self._bound(ge=value)

    def __eq__(self, value):
        """``expr == value``: EXACTLY it, both bounds at once.

        Returns
        -------
        _Comparable
            The bounded node.
        """
        return self._bound(le=value, ge=value)

    def __ne__(self, value):
        """``expr != value``: either side of it, as a UNION.

        Returns
        -------
        _Comparable
            The bounded node, with ``mode_or`` set.
        """
        return self._bound(lt=value, gt=value, mode_or=True)

    __hash__ = None


class CheckExpr(_Comparable):
    """One distance check, waiting for its comparison.

    Attributes
    ----------
    check : str
        The command's name.
    other : Layer or None
        The second layer of a two-layer check.
    args : tuple
        Positional option markers.
    kwargs : dict
        Keyword option markers.
    bounds : Bounds or None
        The comparison, once one has been made.
    """

    __slots__ = ("check", "other", "args", "kwargs", "bounds")

    def __init__(self, check, other=None, args=(), kwargs=None, bounds=None):
        """Bind the check and its options.

        Parameters
        ----------
        check : str
            The command's name.
        other : Layer, optional
            The second layer.
        args : tuple, optional
            Positional option markers.
        kwargs : dict, optional
            Keyword option markers.
        bounds : Bounds, optional
            The comparison, when one has been made.
        """
        self.check = check
        self.other = other
        self.args = tuple(args)
        self.kwargs = dict(kwargs or {})
        self.bounds = bounds

    def _bound(self, **kw):
        """This check with the comparison applied.

        Returns
        -------
        CheckExpr
            A new node.

        Raises
        ------
        TypeError
            When it already carries one. The reference refuses a second
            bound on the same side the same way.
        """
        if self.bounds is not None:
            raise TypeError(f"{self.check}: the expression already carries "
                            f"a comparison")
        return CheckExpr(self.check, self.other, self.args, self.kwargs,
                         Bounds(**kw))

    def __call__(self, *args, **kwargs):
        """This check with its operand and option markers.

        Parameters
        ----------
        *args
            For a two-layer check the SECOND LAYER first, then the
            option markers :meth:`davinci.Layer.width` takes; for a
            single-layer check the markers alone. The VALUE is not
            among them -- the comparison carries it.
        **kwargs
            The same options by keyword.

        Returns
        -------
        CheckExpr
            A new node, still waiting for a comparison.

        Raises
        ------
        TypeError
            When the node already carries a comparison, or a two-layer
            check was given no layer.
        """
        if self.bounds is not None:
            raise TypeError(f"{self.check}: the expression already carries "
                            f"a comparison; configure it before comparing")
        if self.check not in _TWO_LAYER:
            return CheckExpr(self.check, None, args, kwargs)
        if not args:
            raise TypeError(f"{self.check}: the expression form takes the "
                            f"other layer first, as in "
                            f"`davinci.{self.check}(comp, "
                            f"davinci.projection) == 0.2`")
        return CheckExpr(self.check, args[0], args[1:], kwargs)

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            The check's name and its bounds.
        """
        return f"davinci.{self.check}(...) {self.bounds!r}"


class LengthExpr(_Comparable):
    """The edge LENGTH filter, waiting for its comparison.

    Notes
    -----
    NOT A CHECK. ``drc(length > 50)`` is the reference's per-edge filter
    and not a two-edge relation, so it takes no metric and no other
    layer, and it answers with EDGES rather than with pairs.
    """

    __slots__ = ("bounds",)

    def __init__(self, bounds=None):
        """Bind the comparison, when one has been made.

        Parameters
        ----------
        bounds : Bounds, optional
            The comparison.
        """
        self.bounds = bounds

    def _bound(self, **kw):
        """This filter with the comparison applied.

        Returns
        -------
        LengthExpr
            A new node.

        Raises
        ------
        TypeError
            When it already carries one.
        """
        if self.bounds is not None:
            raise TypeError("length: the expression already carries a "
                            "comparison")
        return LengthExpr(Bounds(**kw))

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            The filter and its bounds.
        """
        return f"davinci.length {self.bounds!r}"


#: The checks whose expression takes a SECOND LAYER as its first
#: argument -- ``enclosing(comp, projection)`` -- as against the
#: single-layer ones, whose arguments are all option markers.
_TWO_LAYER = ("separation", "overlap", "enclosing", "enclosed")

# THE REFERENCE MAKES THESE GLOBAL inside a `drc(...)` block; davinci
# puts them in the package. Each is an unconfigured node, so both
# spellings the reference allows work off one object: `width != 0.18`
# compares the bare check, and `enclosing(comp, projection) == 0.2`
# configures it first. Nothing is mutated -- every call and every
# comparison hands back a NEW node -- so the module-level objects are
# shared by every deck in the process.
width = CheckExpr("width")
space = CheckExpr("space")
isolated = CheckExpr("isolated")
separation = CheckExpr("separation")
sep = CheckExpr("separation")
overlap = CheckExpr("overlap")
enclosing = CheckExpr("enclosing")
enclosed = CheckExpr("enclosed")

#: The edge length filter: ``edges.drc(davinci.length > 50)``.
length = LengthExpr()


class DrcExprMixin:
    """The universal DRC expression form, mixed into ``Layer``."""

    __slots__ = ()

    def drc(self, expression):
        """The reference's universal DRC function, over one expression.

        Parameters
        ----------
        expression : CheckExpr or LengthExpr
            A check or the length filter, compared against a value in
            microns -- ``davinci.width < 0.5``,
            ``davinci.enclosing(b, davinci.projection) == 0.2``,
            ``davinci.length > 50``.

        Returns
        -------
        Layer
            An ``edge_pair`` layer for ``<``, ``<=``, ``>`` and ``>=``;
            an ``edge`` layer for ``==`` and ``!=``, which are a
            difference and a union of EDGES rather than of pairs.

        Raises
        ------
        TypeError
            For anything that is not a bounded davinci expression, or
            for a receiver that is not polygons. The reference refuses
            the same receiver -- ``requires_region`` opens its own
            ``drc`` (_drc_cop_integration.rb:409) -- because the whole
            form is a COMPOUND REGION operation and there is no edge
            equivalent of one.

        Notes
        -----
        THE POLARITY IS THE POINT. ``a.width(0.5)`` reports where the
        width is BELOW 0.5; ``a.drc(davinci.width == 0.5)`` reports
        where it is exactly 0.5, and ``!= 0.5`` reports both sides. The
        ported decks spell the same call as
        ``a.width(0.5, filtering_option="==")``, and the two are ONE
        code path -- see :mod:`davinci.drcexpr`.

        WHAT IS NOT HERE. The reference's ``drc`` also takes shape and
        boolean expressions -- ``if_any``, ``interacting``, ``&`` and
        ``|`` over expression nodes. No rule in the three ported decks
        writes one, and each is a second machine; a node this does not
        recognise is refused by name rather than approximated.
        """
        self._require_kind("polygon")
        raise unanswered("drc")

    def _length_expression(self, bounds):
        """``drc(length <op> value)`` over an edge receiver.

        Parameters
        ----------
        bounds : Bounds
            The comparison.

        Returns
        -------
        Layer
            An ``"edge_ref"`` over the receiver's edges whose length
            passes, or a joined edge layer for ``!=``.

        Notes
        -----
        THE RECEIVER'S EDGES, because ``drc`` takes a polygon layer and
        ``length`` is a per-EDGE filter: the reference's own node reads
        the primary's edges, and ``to_edges`` is where davinci spells
        that.

        EXACT ENDPOINTS, IN DATABASE UNITS. ``with_length`` is
        half-open, ``min <= length < max``, so a strict ``> v`` is the
        window opening at ``v + 1`` dbu and a strict ``< v`` is the one
        closing AT ``v``. The deck comment *"drc(length > 50um) is
        strict -- exclude exactly-50um edges"* is then a bound, not a
        float nudged past the tie.

        THE BOUNDS GO BACK AS MICRONS because that is what
        ``with_length`` takes, and as an exact ``Fraction`` of the dbu
        count rather than as a float, so the conversion inside it is the
        identity and not a second rounding.
        """
        from fractions import Fraction

        dbu = self._dbu()
        below, start = bounds.limits_dbu(dbu)
        lo = None if start is None else Fraction(start, dbu)
        hi = None if below is None else Fraction(below, dbu)
        edges = self.to_edges()
        if not bounds.mode_or:
            return edges.with_length(lo, hi)
        # `!=` IS A UNION, not a window: the edges shorter than the
        # value joined with the ones longer than it. `without_length`
        # would answer the same set only because the window is
        # degenerate, so it is written as the union it is.
        return edges.with_length(None, hi).join(edges.with_length(lo, None))
