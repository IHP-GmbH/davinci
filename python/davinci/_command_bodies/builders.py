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
"""THE COMMANDS THAT BUILD GEOMETRY, as one mixin beside the layer.

Every command here produces rows that did not exist before -- a
boolean's result, a bounding box, an offset outline, a corner marker --
so each one ends in a layer that OWNS its coordinates, registered at
birth with a fresh id. That is the difference between this file and
``selects.py``: a select keeps some of the receiver's rows and changes
no coordinate, and a builder writes new ones.

IT LIVES IN ITS OWN FILE FOR THE SAME MEASURED REASON ``selects.py``
does. ``layer.py`` is 3 459 lines against the battery's 3 500-line
ceiling, and ten documented commands do not fit in the 41 that are
left. ``Layer`` inherits these and they are its methods exactly as if
they were written inline.

THREE RESERVED WORDS DECIDED THE SURFACE. ``and``, ``or`` and ``not``
cannot be method names in Python at all, and the decks had already
answered the question anyway: 269 sites write ``a & b``, 182 write
``a - b``, 83 write ``a | b``, and exactly zero call a method form. So
the operators are the surface, with ``and_``/``or_``/``not_`` aliases
following the sealed ``in_`` precedent.

ONE CARRIER, TEN COMMANDS. :meth:`PolygonBuildMixin.from_rings` is the
polygon twin of group 2's ``Layer.from_edge_array``: integer ring
columns in, a registered owning polygon layer out. Everything in this file that
returns polygons goes through it, and nothing in it builds a layer any
other way.

A GENERATED LAYER IS INDISTINGUISHABLE FROM A READ ONE. It carries the
same ragged vertex stream, the same per-polygon columns, and -- the
part that matters -- the same two conventions: one outline per polygon
with a hole written as a cut line back out to its outer boundary, which
is how both file formats carry one, and outers wound CLOCKWISE so
material is to the right, which is what the reader normalises every
file to. That is what lets a boolean's result be a boolean's operand
with no flag anywhere saying which it was.
"""

from __future__ import annotations

from fractions import Fraction

from davinci._command_bodies import unanswered

# The turn angles a corner test can name EXACTLY. Every one of them has a
# rational tangent, so the test is an integer comparison of the cross and
# dot products and never an angle; anything else would need ``atan2``,
# which misclassifies at coordinate magnitude.
_EXACT_TURNS = (-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0,
                180.0)


def _polygon_only(layer, where):
    """Refuse a receiver that is not a polygon layer or polygon reference.

    Parameters
    ----------
    layer : Layer
        The receiver.
    where : str
        The command, for the refusal.

    Raises
    ------
    TypeError
        For an edge, edge-pair or text receiver.
    """
    if layer.lay_type not in ("polygon", "polygon_ref"):
        raise TypeError(f"{where} needs a polygon layer or polygon "
                        f"reference, this one is {layer.lay_type!r}")


__all__ = ["PolygonBuildMixin"]

# The reference's own name for a `sized` corner mode when the deck does
# not give one. Its cut-off is 90 degrees, so a rectilinear corner is
# mitered and nothing sharper survives.
_DEFAULT_MODE = "square_limit"

# `extended`'s four distances, in the reference's own order, so that the
# positional and keyword spellings are one signature and not two.
_EXTEND_NAMES = ("begin", "end", "outside", "inside")


#: The reference's named extent references: four relative coordinates
#: per name, ``(fx1, fy1, fx2, fy2)``. The LINE specs are directed --
#: ``bottom`` runs right to left because the four lines walk the box
#: clockwise -- and every name is accepted with or without the Ruby
#: symbol's colon.
_EXTENT_REFS = {
    "center": (0.5, 0.5, 0.5, 0.5), "c": (0.5, 0.5, 0.5, 0.5),
    "bottom_center": (0.5, 0.0, 0.5, 0.0), "bc": (0.5, 0.0, 0.5, 0.0),
    "bottom_left": (0.0, 0.0, 0.0, 0.0), "bl": (0.0, 0.0, 0.0, 0.0),
    "bottom_right": (1.0, 0.0, 1.0, 0.0), "br": (1.0, 0.0, 1.0, 0.0),
    "top_center": (0.5, 1.0, 0.5, 1.0), "tc": (0.5, 1.0, 0.5, 1.0),
    "top_left": (0.0, 1.0, 0.0, 1.0), "tl": (0.0, 1.0, 0.0, 1.0),
    "top_right": (1.0, 1.0, 1.0, 1.0), "tr": (1.0, 1.0, 1.0, 1.0),
    "left_center": (0.0, 0.5, 0.0, 0.5), "lc": (0.0, 0.5, 0.0, 0.5),
    "right_center": (1.0, 0.5, 1.0, 0.5), "rc": (1.0, 0.5, 1.0, 0.5),
    "south": (0.5, 0.0, 0.5, 0.0), "s": (0.5, 0.0, 0.5, 0.0),
    "left": (0.0, 0.0, 0.0, 1.0), "l": (0.0, 0.0, 0.0, 1.0),
    "bottom": (1.0, 0.0, 0.0, 0.0), "b": (1.0, 0.0, 0.0, 0.0),
    "right": (1.0, 1.0, 1.0, 0.0), "r": (1.0, 1.0, 1.0, 0.0),
    "top": (0.0, 1.0, 1.0, 1.0), "t": (0.0, 1.0, 1.0, 1.0),
}


def _extent_spec(args, output_mode):
    """The one grammar ``extent_refs`` takes, parsed and padded.

    Parameters
    ----------
    args : tuple
        The caller's arguments.
    output_mode : type
        The ``OutputMode`` marker class, passed in to keep the import
        at the caller.

    Returns
    -------
    tuple
        ``(fx1, fy1, fx2, fy2, mode name or None)`` -- the four
        relative coordinates as exact Fractions, a two-coordinate call
        doubled into a point and a short one padded with halves, the
        reference's own arity rules.

    Raises
    ------
    TypeError
        An unknown name, a fifth coordinate, a second mode, or an
        unexpected argument.
    """
    coords, mode = [], None
    for item in args:                                # loop-ok: args
        if isinstance(item, str):
            name = item.lstrip(":")
            if name not in _EXTENT_REFS:
                raise TypeError(f"extent_refs: unknown reference "
                                f"{item!r}")
            coords = list(_EXTENT_REFS[name])
        elif isinstance(item, output_mode):
            if mode is not None:
                raise TypeError("extent_refs takes one output mode")
            mode = item.name
        elif isinstance(item, (int, float)):
            coords.append(item)
        else:
            raise TypeError(f"extent_refs: unexpected argument "
                            f"{item!r}")
    if len(coords) > 4:
        raise TypeError(f"extent_refs takes at most four relative "
                        f"coordinates, got {len(coords)}")
    if len(coords) == 2:
        coords = coords + coords
    else:
        coords = (coords + [0.5] * 4)[:4]
    parts = [Fraction(str(v))                        # loop-ok: fixed
             for v in coords]
    return parts[0], parts[1], parts[2], parts[3], mode


#: How many auto-origin passes ``multi`` may take before refusing.
#: Each pass either places at least one footprint or stops, and every
#: placement removes area, so this is a ceiling, not a tuning knob.


def _signed_dbu(layer, microns, where):
    """A SIGNED micron value in dbu, half away from zero.

    Parameters
    ----------
    layer : Layer
        The receiver, for its dbu.
    microns : int or float
        Either sign.
    where : str
        The command's name.

    Returns
    -------
    int
        The signed dbu value.
    """
    mag = layer._length_dbu(abs(microns), where)
    return -mag if microns < 0 else mag


def _is_edge(layer):
    """Whether a layer holds EDGE rows -- not edge pairs, not texts.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any layer.

    Returns
    -------
    bool
        True for ``edge`` and ``edge_ref`` only.

    Notes
    -----
    ``lay_type.startswith("edge")`` also matches ``edge_pair``, which
    is a different kind with a different accessor and no place in this
    group -- so the test is the exact pair of names, and an edge-pair
    receiver falls through to the refusal that names ITS kind rather
    than to a message about edges.
    """
    return layer.lay_type in ("edge", "edge_ref")


class PolygonBuildMixin:
    """The ten commands whose answer is geometry the layer did not hold.

    Mixed into :class:`davinci.layer.Layer`. Nothing here is a
    standalone class: every method reads the receiver's rows through
    ``Layer``'s own accessors and returns a ``Layer``.
    """

    __slots__ = ()

    # -------------------------------------------------------- the carrier

    @classmethod
    def from_rings(cls, source, x, y, sizes):
        """Create and register one generated owning polygon layer.

        Parameters
        ----------
        source : Layer
            The receiver the rings were derived from. Its layout, layer
            and datatype are inherited, and its coordinate width is the
            one the rings must already be at.
        x, y : numpy.ndarray
            Ragged vertex stream at the run's coordinate width, rings
            adjacent, first vertex NOT repeated.
        sizes : numpy.ndarray
            Vertices per ring.

        Returns
        -------
        Layer
            A registered ``lay_type="polygon"`` owner with a fresh id.

        Raises
        ------
        TypeError
            If the source is not a Layer, or the ring width disagrees
            with the source's.
        NotImplementedError
            If the source has no layout registry.

        Notes
        -----
        THE POLYGON TWIN OF ``from_edge_array``, deliberately down to
        the argument order and the refusals: a generated layer
        registers AT BIRTH under a fresh id, because a reference into
        it resolves through the layout's store and a layer outside the
        store cannot be named.

        IT IS A CLASSMETHOD ON A MIXIN, which is a ``Layer``
        classmethod at runtime and reads as one at every call site.
        Only its text lives here, for the line-ceiling reason this
        module's docstring gives.

        THE PER-POLYGON COLUMNS ARE BUILT, not left empty. A generated
        layer that answered ``with_holes`` or ``non_rectangles`` with
        "not computed" would be a second class of polygon layer, and
        the whole point of one carrier is that there is not one. The
        variant column is zero because the command surface is FLAT: in
        a flat design every row is in the top cell's own frame.
        """
        raise unanswered("from_rings")

    def _rings_to_layer(self, stream, compress=True):
        """A ring stream as a registered generated owner, in the store's winding.

        Parameters
        ----------
        stream : tuple of numpy.ndarray
            ``(x, y, sizes)``.
        compress : bool, optional
            Drop the rings' collinear joints first -- the reference's
            compression on construction, which every GENERATED ring gets.
            Off for rows that already exist and are handed back as they are.

        Returns
        -------
        Layer
            The registered owner.

        Notes
        -----
        THE ONE PLACE THE WINDING IS SETTLED: every ring is turned to the
        store's own convention, outers CLOCKWISE with material to the right,
        so a generated layer and a read one agree about which corners are
        convex. One compiled pass (``_kernel.tidy_rings``) compresses and
        winds.
        """
        import numpy as np

        from davinci import _kernel

        x, y, sizes = (np.asarray(c) for c in stream)  # loop-ok: three columns
        x, y, sizes = _kernel.tidy_rings(x, y, sizes.astype(np.int64, copy=False),
                                         compress=compress, orient=True)
        return type(self).from_rings(self, x, y, sizes)

    def _length_dbu(self, microns, where):
        """One rule value in microns as an integer dbu distance.

        Parameters
        ----------
        microns : int or float or str
            The rule value.
        where : str
            Command name, used in the refusal.

        Returns
        -------
        int
            The distance in dbu, rounded HALF AWAY FROM ZERO.

        Raises
        ------
        TypeError
            If the value is not a number.
        """
        if isinstance(microns, bool) or not isinstance(microns,
                                                       (int, float, str)):
            raise TypeError(f"{where} needs a distance in microns, got "
                            f"{type(microns).__name__}")
        from davinci._hostforms import length_threshold

        return length_threshold(microns, self._dbu())

    def _same_kind(self, other, where):
        """The other operand, refused unless it is the receiver's kind.

        Parameters
        ----------
        other : Layer
            The argument.
        where : str
            Command name, used in the refusal.

        Returns
        -------
        Layer
            ``other``.

        Raises
        ------
        TypeError
            If it is not a Layer, or holds a different kind of row.

        Notes
        -----
        THE REFERENCE'S OWN RULE: ``join`` and the booleans require the
        SAME TYPE on both sides. A polygon layer and an edge layer are
        not two spellings of one thing -- the reference gives
        ``edges & region`` completely different semantics from
        ``region & region`` -- so mixing them is refused here rather
        than guessed at.
        """
        from davinci.layer import Layer

        if not isinstance(other, Layer):
            raise TypeError(f"{where} needs a Layer, got "
                            f"{type(other).__name__}")
        mine = self.lay_type.removesuffix("_ref")
        theirs = other.lay_type.removesuffix("_ref")
        if mine != theirs:
            raise TypeError(
                f"{where} needs the same type on both sides: this one holds "
                f"{mine} rows and the argument holds {theirs} rows")
        return other

    # ------------------------------------------------------------- join

    def join(self, other):
        """Both layers' rows in one layer, CONCATENATED and not merged.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            The receiver's own kind: polygons for a polygon receiver,
            edges for an edge one, edge PAIRS for a check's answer.

        Raises
        ------
        TypeError
            If the argument is not a Layer of the same kind.

        Notes
        -----
        ``join`` IS NOT ``or``. This one CONCATENATES -- the reference
        says ``Region#+`` "usually creates unmerged regions and polygons
        may overlap" -- while ``or`` MERGES. The difference is invisible
        until a count or an area comes out wrong, so they are two
        implementations here and not one with a flag.

        NOTHING IS DEDUPLICATED, which is what makes ``a.join(a)``
        honestly twice the rows. A reference fast path that combined two
        index sets would quietly answer once for a row both sides name,
        so it is taken only when the two row sets are DISJOINT, and
        anything else materialises.
        """
        other = self._same_kind(other, "join")
        self._check()
        # TWO REFERENCES ON ONE OWNER NEED NO ROUTE AT ALL: a
        # reference's rows sit in exactly the frames its base's rows
        # do, so a combined index names the same rows in the same
        # frames whatever the hierarchy -- the one join that is deep
        # for free. Taken FIRST, before the routing that would refuse
        # a deep owner, and only on the property-free disjoint case
        # the fast path below was already restricted to.
        raise unanswered("join")

    # --------------------------------------------------------- booleans

    def and_(self, other):
        """The polygons covered by BOTH layers, or the edges on both.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            A registered owning polygon layer, merged -- or, for an
            edge receiver, an owning edge layer holding the parts of
            this layer's edges that are COINCIDENT with the other's,
            pointing this layer's way.

        Notes
        -----
        Spelled ``a & b`` at 269 deck sites; ``and`` is a Python
        reserved word and cannot be a method name, so this alias
        follows the sealed ``in_`` precedent.
        """
        return self._boolean("and", other)

    def not_(self, other):
        """The polygons of this layer that the other does not cover.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            A registered owning polygon layer, merged -- or, for an
            edge receiver, an owning edge layer holding the parts of
            this layer's edges that lie on NONE of the other's,
            pointing this layer's way.

        Notes
        -----
        Spelled ``a - b`` at 182 deck sites.
        """
        return self._boolean("not", other)

    def or_(self, other):
        """Both layers' coverage, MERGED into one.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            A registered owning polygon layer, merged.

        Notes
        -----
        Spelled ``a | b`` at 83 deck sites. Unlike :meth:`join` this
        MERGES -- the reference's own contrast, and the reason the two
        are separate primitives here.
        """
        return self._boolean("or", other)

    def xor(self, other):
        """The area covered by exactly ONE of the two layers.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            A registered owning polygon layer, RAW: the pieces of
            ``a - b`` then those of ``b - a`` -- or, for an edge
            receiver, an owning edge layer holding the parts of either
            side's edges that are coincident with NONE of the other
            side's.

        Raises
        ------
        TypeError
            For a mixed pair, or a receiver that holds neither
            polygons nor edges. The reference refuses both -- its
            ``xor`` is documented for polygon and edge layers only,
            and ``Edges ^ Region`` is a type error there, NOT the
            edge-against-region clip that ``-`` would run.

        Notes
        -----
        THE IDENTITY IS ``(a - b) + (b - a)``, a JOIN, and it is exact:
        a point ``a - b`` covers is covered by ``b`` nowhere, so it lies
        in no piece of ``b - a`` -- the two halves never overlap, and
        their union is their concatenation. The merging union that used
        to join them computed nothing, and on a hierarchical layout it
        was the whole cost: on the gf180 SRAM macro (metal1 x via1) it
        pushed the first half's large polygons into every child
        placement to meet an EMPTY second half, 31 of 38 seconds.
        The answer is therefore RAW, like a join's -- two pieces may
        ABUT along an edge -- and marked unclean, so a command that
        reads merged polygons merges it first; coverage is the
        reference's to the last dbu.

        THE SAME-KIND CHECK COMES FIRST and is load-bearing: handed to
        ``not_`` unchecked, an edge receiver with a polygon argument
        would silently CLIP -- a real command, the wrong one.

        The reference spells this ``xor`` and aliases it to ``^``; the
        method is the whole surface here, because the operator aliases
        were ruled out of scope with ``^`` named in the ruling.
        """
        other = self._same_kind(other, "xor")
        if self.lay_type not in ("polygon", "polygon_ref",
                                 "edge", "edge_ref"):
            raise TypeError(f"xor works on polygon or edge layers; this "
                            f"one holds {self.lay_type!r} rows")
        raise unanswered("xor")

    def andnot(self, other):
        """Boolean AND and NOT of one operand pair, as two layers.

        Parameters
        ----------
        other : Layer
            For a polygon receiver, a polygon layer. For an edge
            receiver, an edge OR a polygon layer -- the reference
            allows the clip pair here, and so does this.

        Returns
        -------
        tuple of Layer
            ``(self & other, self - other)``, each exactly what the
            standalone boolean returns.

        Raises
        ------
        TypeError
            For a receiver that holds neither polygons nor edges, or
            an argument the corresponding booleans would refuse.

        Notes
        -----
        THE REFERENCE'S CONTRACT IS THE PAIR, not a new operation: its
        ``andnot`` exists so one sweep can answer both questions, and
        it documents the result as a two-element array for exactly the
        ``(and_result, not_result) = l1.andnot(l2)`` destructuring.
        The tuple here honours that spelling: the two booleans, named.
        """
        raise unanswered("andnot")

    def fill(self, box, hstep=None, vstep=None, origin=None,
             exclude=None, margin=None, multi=False):
        """Place a footprint on a step lattice wherever it fits inside.

        Parameters
        ----------
        box : tuple of float
            ``(x0, y0, x1, y1)`` in microns: the fill cell's footprint
            RELATIVE to a placement point, the reference's ``fc_bbox``.
        hstep, vstep : float or tuple of float, optional
            The row and column step vectors, microns. A bare number is
            ``(x, 0)`` / ``(0, y)``; a tuple adds the skew component.
            Defaults are the footprint's own width and height. The row
            step's x and the column step's y must be positive and the
            cross product of the two positive -- the reference's own
            three refusals.
        origin : tuple of float or None, optional
            A fixed lattice anchor in microns, or ``None`` -- the
            reference's auto origin -- to anchor per island at its
            normalized first hull vertex (lowest y, then lowest x).
        exclude : Layer, optional
            A polygon layer subtracted from the fillable region.
        margin : float or tuple of float, optional
            Kept space around a PLACED footprint, microns. As in the
            reference it constrains nothing at placement; it enlarges
            the placed boxes for the left-over computation and for
            ``multi``'s next pass.
        multi : bool, optional
            The reference's ``multi_origin``: repeat the auto-origin
            fill on what remains until no further footprint fits.
            Requires ``origin=None``.

        Returns
        -------
        Layer
            A registered owning polygon layer, ONE BOX PER PLACEMENT.

        Raises
        ------
        TypeError
            A non-polygon receiver or exclude, a malformed box or
            step, or ``multi`` with a fixed origin.
        ValueError
            A non-positive main step component, a non-positive step
            cross product, or a degenerate footprint.
        OverflowError
            A lattice enumeration past the candidate budget.

        Notes
        -----
        THE REFERENCE STAMPS CELLS INTO AN OUTPUT LAYOUT and hands the
        script nothing back; davinci has no output layout -- the
        engine-configuration family stayed out of scope by ruling --
        so this returns the PLACEMENTS as geometry, which is the part
        of ``fill`` an engine without an output layout can mean. What the
        reference's fill cell would draw at each placement is one ``join``
        away.

        A PLACEMENT IS A FULL-COVERAGE PIXEL. The reference rasterizes
        the region on the step lattice and instantiates where a
        footprint pixel is covered completely and overlaps no exclude;
        containment-in-coverage (:meth:`inside` against the receiver
        minus the exclude) is that test asked exactly, boundary
        touches included on both sides.
        """
        raise unanswered("fill")

    def fill_with_left(self, box, hstep=None, vstep=None, origin=None,
                       exclude=None, margin=None, multi=False):
        """:meth:`fill`, and the area it could not cover, together.

        Parameters
        ----------
        box, hstep, vstep, origin, exclude, margin, multi
            Exactly :meth:`fill`'s.

        Returns
        -------
        tuple of Layer
            ``(placements, left)``: the placed footprints, and the
            fillable region minus the placed footprints ENLARGED by
            the margin -- the reference's ``remaining_parts`` and
            ``remaining_polygons``, which its DRC layer collects into
            one region exactly so.
        """
        raise unanswered("fill_with_left")

    def __and__(self, other):
        """``a & b`` -- the intersection.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            See :meth:`and_`.
        """
        return self.and_(other)

    def __sub__(self, other):
        """``a - b`` -- the difference.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            See :meth:`not_`.
        """
        return self.not_(other)

    def __add__(self, other):
        """``a + b`` -- the reference's own spelling of ``join``.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's kind.

        Returns
        -------
        Layer
            See :meth:`join`. NOT merged -- the reference says
            ``Region#+`` "usually creates unmerged regions and polygons
            may overlap", which is what makes it ``join`` and not
            ``or``.

        Notes
        -----
        IT IS THE SPELLING THE DECKS ARE WRITTEN IN. Upstream GF180
        accumulates a multi-partner rule as
        ``l1 = a.separation(x); l1 += a.separation(y); ...``, and 31
        such sites are live in that deck. ``+=`` falls back to this,
        so no separate ``__iadd__`` is needed and none is written: an
        in-place spelling that mutated the receiver would be a
        different command from the reference's.
        """
        return self.join(other)

    def __or__(self, other):
        """``a | b`` -- the merging union.

        Parameters
        ----------
        other : Layer
            A layer of the receiver's own kind.

        Returns
        -------
        Layer
            See :meth:`or_`.
        """
        return self.or_(other)

    def _boolean(self, op, other):
        """One boolean, dispatched on what the receiver holds.

        Parameters
        ----------
        op : {"and", "not", "or"}
            Which boolean.
        other : Layer
            The argument.

        Returns
        -------
        Layer
            The result.

        Raises
        ------
        TypeError
            For a mixed pair the clip below does not claim -- a
            polygon receiver with an edge argument, or ``or`` between
            the two kinds. :meth:`_same_kind` refuses those rather
            than guessing at them.

        Notes
        -----
        THREE OPERAND PAIRS, THREE ANSWERS, ONE SPELLING, and the
        dispatch is on BOTH operands because the reference gives each
        pair a different command:

        * polygon and polygon -- the geometry core's exact winding
          boolean, in C++.
        * edge and edge -- the C++ per-line scan of the two edge sets
          (``_kernel.port_p2_edges``), where the same three names
          mean what the reference's ``Edges`` class gives them: the
          parts of edges that are COINCIDENT.
        * edge and polygon under ``and`` or ``not`` -- the CLIP, which
          is neither of those and is not ``inside_part`` either: ``&``
          KEEPS a piece lying on the region's outline and ``-`` drops
          it, which is the opposite of the split ``inside_part`` and
          ``outside_part`` make. It is taken FIRST, before the
          same-kind rule gets to refuse the mixed pair.
        """

        raise unanswered(op + "_")

    # ---------------------------------------------- the edge-region clips

    def _clip(self, other, want, where):
        """One edge-against-region clip, as a registered edge layer.

        Parameters
        ----------
        other : Layer
            The polygon argument.
        want : str
            Which clip -- ``inside_part``, ``outside_part``, ``and``
            or ``not``, as the C++ clip (``_kernel.port_p2_clip``)
            names them.
        where : str
            The command's name, for the refusals.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer holding the pieces.

        Raises
        ------
        TypeError
            If the receiver holds no edges, or the argument no
            polygons.

        Notes
        -----
        THE ONE ROUTE FOR FOUR COMMANDS, so the boundary rule is
        decided once. The argument is MERGED, because a region's
        interior is only defined once it is -- the same merge every
        other edge-against-region predicate in this package applies to
        its argument -- and the RECEIVER is taken as it comes, which is
        THE INVARIANT: the caller merges the input.

        THE ANSWER OWNS ITS COORDINATES. A clipped piece is not one of
        the receiver's rows, so it cannot be a reference to them; this
        is a builder and not a select, however much it reads like one.
        """

        if not _is_edge(self):
            raise TypeError(
                f"{where} needs an edge layer, this one is "
                f"{self.lay_type!r}")
        if other.lay_type not in ("polygon", "polygon_ref"):
            raise TypeError(
                f"{where} needs a polygon argument, this one is "
                f"{other.lay_type!r}")
        self._check()
        other._check()
        # The C++ route answers every clip it takes (the region's held
        # material or its cutting rows, else its merged region); a call
        # that reaches this interface is a form it does not answer.

        raise unanswered(where)

    def inside_part(self, other):
        """The parts of this layer's edges STRICTLY inside a region.

        Parameters
        ----------
        other : Layer
            A polygon layer or polygon reference.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer.

        Raises
        ------
        TypeError
            If the receiver holds no edges, or the argument no
            polygons.

        Notes
        -----
        IT IS NOT ``inside``, AND THAT IS THE WHOLE COMMAND.
        ``inside`` keeps WHOLE edges that lie in the region;
        this CUTS each edge at the boundary and returns the pieces, so
        an edge half in and half out contributes nothing to the first
        and one piece to this.

        IT IS NOT ``&`` EITHER. An edge lying ON the region's outline
        is kept by ``&`` and DROPPED here -- measured on a box's own
        side in both directions, where ``&`` returns the edge and this
        returns nothing.

        THE PIECES ARE NOT JOINED. An edge crossing a notched region
        comes back cut at the notch's vertices as well as at the
        crossings, which is the reference's own granularity.
        """
        return self._clip(other, "inside_part", "inside_part")

    def outside_part(self, other):
        """The parts of this layer's edges NOT strictly inside a region.

        Parameters
        ----------
        other : Layer
            A polygon layer or polygon reference.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer.

        Raises
        ------
        TypeError
            If the receiver holds no edges, or the argument no
            polygons.

        Notes
        -----
        THE EXACT COMPLEMENT OF :meth:`inside_part` ON THE SAME CUT,
        which is what makes the boundary a decision rather than an
        accident: a piece lying ON the outline is inside neither
        command's answer to "strictly inside", so it lands HERE.

        WHICH MAKES IT DIFFER FROM ``-``. The subtraction drops the
        on-outline piece from both sides; this keeps it.
        """
        return self._clip(other, "outside_part", "outside_part")

    def centers(self, length, fraction=0.0):
        """The centre part of every edge.

        Parameters
        ----------
        length : int or float
            The minimum length of the part, in MICRONS. Not a
            fraction.
        fraction : int or float, optional
            The part's length as a fraction of the edge's own.
            Defaults to zero, which makes ``length`` the whole rule.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer, one row per input row.

        Raises
        ------
        TypeError
            If the receiver holds no edges.
        OverflowError
            If the integer bracket cannot decide an endpoint.

        Notes
        -----
        THE FIRST ARGUMENT IS A LENGTH AND THE SECOND IS A FRACTION,
        measured against the reference's own signature
        ``centers(unsigned int length, double fraction)``. The part's
        length is the LARGER of the two readings, ``max(|e| * fraction,
        length)``, centred on the edge's midpoint. Both PDKs spell it
        ``centers(0, 0.95)`` or ``centers(0, 0.99)``, which is the
        middle 95 or 99 per cent of each edge.

        ONE ROW OUT PER ROW IN, whatever the arguments. ``centers(0,
        0)`` answers each edge's midpoint as a DEGENERATE edge and
        ``centers(0, 1.0)`` answers the edge itself; the reference
        emits both rather than dropping them, measured.

        THE MIDPOINT IS EXACT ON A HALF-INTEGER and the offset is a
        rational whenever the fraction wins the maximum -- which is
        every deck call -- so no float appears anywhere on that path.
        """

        if not _is_edge(self):
            raise TypeError(
                f"centers needs an edge layer, this one is "
                f"{self.lay_type!r}")
        self._check()
        self._length_dbu(length, "centers")
        Fraction(str(fraction))
        raise unanswered("centers")

    def start_segments(self, length, fraction=0.0):
        """The part at the BEGINNING of every edge.

        Parameters
        ----------
        length : int or float
            The minimum length of the part, in MICRONS.
        fraction : int or float, optional
            The part's length as a fraction of the edge's own; the
            LARGER of the two readings wins, exactly as in
            :meth:`centers`.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer, one row per input row,
            each sharing its START point with its source edge.

        Raises
        ------
        TypeError
            If the receiver holds no edges.
        OverflowError
            If the integer bracket cannot decide an endpoint.

        Notes
        -----
        THE DIRECTION IS THE POLYGON'S: walking a clockwise outline,
        an edge's start is where the walk enters it, so these parts
        hug the corners the walk leaves. The construction is the
        reference's ``EdgeSegmentSelector`` in start mode -- ``p1``
        kept exactly, ``p1 + d * l/|d|`` rounded as a coordinate.
        """
        return self._edge_segments(length, fraction, "start")

    def end_segments(self, length, fraction=0.0):
        """The part at the END of every edge.

        Parameters
        ----------
        length : int or float
            The minimum length of the part, in MICRONS.
        fraction : int or float, optional
            As :meth:`start_segments`.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer, one row per input row,
            each sharing its END point with its source edge.

        Raises
        ------
        TypeError
            If the receiver holds no edges.
        OverflowError
            If the integer bracket cannot decide an endpoint.
        """
        return self._edge_segments(length, fraction, "end")

    def _edge_segments(self, length, fraction, which):
        """One anchored segment selector, shared by the two commands.

        Parameters
        ----------
        length : int or float
            Microns.
        fraction : int or float
            The fractional reading.
        which : {"start", "end"}
            The anchored end.

        Returns
        -------
        Layer
            The registered owning edge layer.
        """

        where = f"{which}_segments"
        if not _is_edge(self):
            raise TypeError(f"{where} needs an edge layer, this one is "
                            f"{self.lay_type!r}")
        self._check()
        self._length_dbu(length, where)
        Fraction(str(fraction))
        raise unanswered(where)

    def smoothed(self, d, hv_keep=False):
        """Vertices removed while the outline stays within ``d``.

        Parameters
        ----------
        d : int or float
            The allowed deviation, microns.
        hv_keep : bool, optional
            Keep vertices participating in horizontal or vertical
            edges -- the reference's own flag, default off.

        Returns
        -------
        Layer
            A registered owning polygon layer, merged semantics
            applied, each hull and each hole simplified as its own
            contour.

        Raises
        ------
        TypeError
            If the receiver holds no polygons.

        Notes
        -----
        THE REFERENCE'S ``smooth_contour`` MADE EXACT: its candidate
        tests rationalise completely -- 0.8 is 4/5 cross-multiplied,
        distances compare as squares, the chord check is a
        cross-multiplied line distance -- so no float exists here and
        the only possible divergence from the reference is on ties
        its ``epsilon`` blurs and this arithmetic resolves (the C++
        route's ``_kernel.port_p1_curve_columns``).
        """

        self._length_dbu(d, "smoothed")
        self._check()
        _polygon_only(self, "smoothed")
        raise unanswered("smoothed")

    def rounded_corners(self, inner, outer, points):
        """Corners replaced by circle segments, the reference's way.

        Parameters
        ----------
        inner : int or float
            The radius for CONCAVE corners, microns.
        outer : int or float
            The radius for CONVEX corners, microns.
        points : int
            Segments approximating a full circle.

        Returns
        -------
        Layer
            A registered owning polygon layer, merged semantics
            applied -- the reference's own caveat -- with the corners
            rounded and the radius shrunk automatically where a short
            edge cannot host two neighbouring arcs.

        Raises
        ------
        TypeError
            If the receiver holds no polygons, or ``points`` is not a
            plain positive integer.

        Notes
        -----
        THE ARC VERTICES COME FROM THE SANCTIONED FLOAT PATH (the C++
        route's ``_kernel.port_p1_curved``): a
        circle approximation has no exact answer to be faithful to,
        so the reference's float64 construction is mirrored -- its
        angles, its shrink rule, its tangent-crossing interpolation,
        its rounding -- rather than re-derived exactly at the cost of
        diverging on every vertex (user ruling 2026-09-06). The tests
        pin agreement AND name the fragility: a rebuilt libm can move
        an arc vertex near a half-dbu boundary by one dbu.

        THE MERGE COMES FIRST AND LAST: the receiver's rings are
        split so each hull and each hole rounds as its own contour --
        the reference iterates them separately -- and the rounded
        rings re-stitch through the union into the store's keyhole
        form.
        """

        if isinstance(points, bool) or not isinstance(points, int) \
                or points < 3:
            raise TypeError(f"rounded_corners needs a plain integer of "
                            f"at least 3 circle points, got {points!r}")
        self._length_dbu(inner, "rounded_corners")
        self._length_dbu(outer, "rounded_corners")
        self._check()
        raise unanswered("rounded_corners")

    def moved(self, dx, dy):
        """The layer shifted by a vector, as a new layer.

        Parameters
        ----------
        dx, dy : int or float
            The shift, in microns.

        Returns
        -------
        Layer
            A registered owning layer of the receiver's own kind --
            polygons or edges -- every coordinate translated.

        Raises
        ------
        TypeError
            For a receiver that is neither polygons nor edges.
        OverflowError
            If a shifted coordinate leaves the run's width -- R9's
            refusal, not a wrap.
        """
        return self._moved_by(dx, dy, "moved")

    def move(self, dx, dy):
        """The reference's in-place spelling of :meth:`moved`.

        Parameters
        ----------
        dx, dy : int or float
            The shift, in microns.

        Returns
        -------
        Layer
            Exactly what :meth:`moved` returns -- the ``select_inside``
            ruling again: the caller rebinds, nothing mutates under
            anyone.
        """
        return self._moved_by(dx, dy, "move")

    def _moved_by(self, dx, dy, where):
        """One translation, shared by the two spellings.

        Parameters
        ----------
        dx, dy : int or float
            Microns.
        where : str
            The command's name, for the refusals.

        Returns
        -------
        Layer
            The registered owning layer.
        """

        _signed_dbu(self, dx, where)
        _signed_dbu(self, dy, where)
        self._check()
        raise unanswered(where)

    def transformed(self, rotation=0.0, magnification=1.0,
                    mirror=False, dx=0.0, dy=0.0):
        """The layer under one affine transformation, as a new layer.

        Parameters
        ----------
        rotation : int or float, optional
            Counter-clockwise degrees.
        magnification : int or float, optional
            The scale factor, positive.
        mirror : bool, optional
            Mirror at the x axis FIRST -- the reference's own order:
            mirror, rotate, magnify, displace.
        dx, dy : int or float, optional
            The displacement, microns, applied last.

        Returns
        -------
        Layer
            A registered owning layer of the receiver's kind --
            polygons or edges.

        Raises
        ------
        TypeError
            For a receiver that is neither, or a non-positive
            magnification.
        OverflowError
            If a coordinate leaves the run's width.

        Notes
        -----
        THE REFERENCE PASSES ONE ``DCplxTrans``; its four degrees of
        freedom are these keywords, because davinci carries no
        transformation object and the components ARE the surface. A
        quarter-turn at magnification one is computed exactly in
        integers; anything else takes the sanctioned float path (the
        C++ route's ring and edge transform, ``_kernel.port_p1_rings``
        / ``_kernel.port_p1_edges``) with the reference's own rounding,
        and the fragility of a transcendental against an environment
        rebuild is pinned at its measured tolerance in the tests.
        """

        if not isinstance(magnification, (int, float)) \
                or isinstance(magnification, bool) or magnification <= 0:
            raise TypeError(f"transformed needs a positive "
                            f"magnification, got {magnification!r}")
        _signed_dbu(self, dx, "transformed")
        _signed_dbu(self, dy, "transformed")
        self._check()
        raise unanswered("transformed")

    def rotated(self, degrees):
        """The layer rotated counter-clockwise, as a new layer.

        Parameters
        ----------
        degrees : int or float
            The angle.

        Returns
        -------
        Layer
            What ``transformed(rotation=degrees)`` returns -- the
            reference's own delegation, one construction so the two
            cannot drift.
        """
        return self.transformed(rotation=degrees)

    def rotate(self, degrees):
        """The reference's in-place spelling of :meth:`rotated`.

        Parameters
        ----------
        degrees : int or float
            The angle.

        Returns
        -------
        Layer
            What :meth:`rotated` returns; the caller rebinds -- the
            ``select_inside`` ruling.
        """
        return self.transformed(rotation=degrees)

    def scaled(self, factor):
        """The layer magnified, as a new layer.

        Parameters
        ----------
        factor : int or float
            The scale, positive.

        Returns
        -------
        Layer
            What ``transformed(magnification=factor)`` returns.
        """
        return self.transformed(magnification=factor)

    def snapped(self, *grids):
        """Every vertex on a grid, as a new layer.

        Parameters
        ----------
        *grids : int or float
            One grid for both axes, or ``(gx, gy)``. Microns; zero
            leaves that axis unsnapped.

        Returns
        -------
        Layer
            A registered owning polygon layer.

        Raises
        ------
        TypeError
            For a non-polygon receiver or a wrong arity.

        Notes
        -----
        THE ROUNDING IS THE REFERENCE'S ``snap_to_grid``
        (dbPolygonTools.h:796): half a grid snaps toward +infinity on
        either sign of the coordinate -- ``g/2`` up for a positive
        ``c``, ``(g-1)/2`` magnitude for a negative one -- transcribed
        in the same integer divisions.

        A KEYHOLE CUT SNAPS CONSISTENTLY: its two coincident vertices
        carry one coordinate and land on one grid point, so the
        stored spelling of a hole survives the snap.
        """
        return self._snapped_to(grids, "snapped")

    def snap(self, *grids):
        """The reference's in-place spelling of :meth:`snapped`.

        Parameters
        ----------
        *grids : int or float
            As :meth:`snapped`.

        Returns
        -------
        Layer
            What :meth:`snapped` returns; the caller rebinds.
        """
        return self._snapped_to(grids, "snap")

    def _snapped_to(self, grids, where):
        """One grid snap, shared by the two spellings.

        Parameters
        ----------
        grids : tuple
            One or two micron values.
        where : str
            The command's name.

        Returns
        -------
        Layer
            The registered owning polygon layer.
        """
        if not 1 <= len(grids) <= 2:
            raise TypeError(f"{where} takes one grid or two, got "
                            f"{len(grids)}")
        self._length_dbu(grids[0], where)
        self._length_dbu(grids[-1], where)
        self._check()
        _polygon_only(self, where)
        raise unanswered(where)

    def extent_refs(self, *args):
        """Bbox-relative points, lines or partial boxes, one per row.

        Parameters
        ----------
        *args
            A NAMED reference -- ``"center"``, ``"bl"``, ``"left"``,
            with or without the reference's leading colon -- or two
            relative coordinates ``(fx, fy)`` for a point, or four
            ``(fx1, fy1, fx2, fy2)`` for a box or line; 0 for the box
            bottom/left, 1 for its top/right. Plus at most one output
            mode: ``davinci.as_boxes`` (the default) makes polygons,
            ``davinci.as_dots`` makes edges -- a directed edge for a
            line spec, a point-like one for a point.

        Returns
        -------
        Layer
            A registered owning polygon layer -- a point or line spec
            enlarged by one dbu each way so the marker survives the
            polygon commands after it -- or an owning ``edge`` layer
            under ``as_dots``, not enlarged.

        Raises
        ------
        TypeError
            An unknown name, a fifth coordinate, a second mode, or a
            receiver with neither polygons nor edges.

        Notes
        -----
        THE COORDINATES ARE THE REFERENCE'S, rounded half away from
        zero against each row's own box: ``p = corner +
        rounded(f * extent)`` (``RelativeExtents``,
        dbRegionProcessors.cc:111). The LINE names are DIRECTED
        clockwise around the box -- ``bottom`` runs right to left --
        which only ``as_dots`` can show and the tests pin there.

        ``middle`` IS ``extent_refs("center")`` with the default
        output, the reference's own synonym.
        """
        from davinci.selects import OutputMode

        fx1, fy1, fx2, fy2, mode = _extent_spec(args, OutputMode)
        self._check()
        raise unanswered("extent_refs")

    def intersections(self, other):
        """The AND parts plus the crossing POINTS of two edge layers.

        Parameters
        ----------
        other : Layer
            An edge layer.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer: the coincident parts
            ``&`` would answer, joined with one DEGENERATE point edge
            per distinct crossing of non-parallel intersecting pairs
            (a true crossing, a T-joint, an endpoint touch) OFF those
            parts: a layer against itself answers its edges, no dot.

        Raises
        ------
        TypeError
            If either side holds no edges -- the reference requires
            edge layers on both.

        Notes
        -----
        THE REFERENCE'S OWN SPLIT: a near-parallel connected pair goes
        to the collinear boolean and never dots, everything else asks
        ``intersect_point`` and the hits are collected as a SET -- so
        the dots arrive deduplicated, and a collinear touch is part of
        the AND answer rather than a point; a dot ON the AND answer,
        ends included, is not written (KLayout 0.30.9 agrees).
        """

        if not _is_edge(self):
            raise TypeError(f"intersections needs an edge layer, this "
                            f"one is {self.lay_type!r}")
        other = self._same_kind(other, "intersections")
        self._check()
        other._check()
        # ROUTED, BOTH SIDES: the crossing-dot machinery has no deep
        # form yet, so a deep receiver takes the router's own named
        # refusal rather than reading stored frames as flat geometry.
        raise unanswered("intersections")

    def middle(self):
        """A two-by-two dbu box on every row's bounding-box centre.

        Returns
        -------
        Layer
            A registered owning polygon layer, one marker per row.

        Raises
        ------
        TypeError
            If the receiver holds neither polygons nor edges.

        Notes
        -----
        THE REFERENCE'S ``extent_refs(:center)``, WITH ITS DEFAULT
        OUTPUT. ``middle`` there is a synonym that fixes the four
        relative coordinates at one half and then ENLARGES the
        resulting point by one dbu in each direction, because a
        zero-area marker would be invisible to every polygon command
        after it. So the marker is a 2x2 box and not a point, and a
        deck that measures a pitch between two of them measures
        between their centres.

        THE CENTRE IS THE BOX'S, NOT THE SHAPE'S. It is
        ``left + round(width/2)`` and ``bottom + round(height/2)``,
        which for an odd extent rounds UP -- the reference's
        ``coord_traits::rounded`` on a positive half.

        THE OUTPUT IS NOT MERGED, unlike ``extents``'s, and that is
        MEASURED rather than chosen: nineteen edges of a raw layer give
        the reference nineteen markers even where four of them overlap,
        and merging them here answered sixteen. One marker per row is
        also what the command is for -- a deck that measures a pitch
        between two pads needs the two.
        """

        self._check()
        raise unanswered("middle")

    # ----------------------------------------------------- pure builders

    def extents(self):
        """Every row's bounding box, as a polygon layer.

        Returns
        -------
        Layer
            One four-vertex box per input row -- per MERGED polygon of
            a polygon receiver, per edge of an edge one -- NOT merged.

        Raises
        ------
        TypeError
            If the receiver holds neither polygons nor edges.

        Notes
        -----
        PER OBJECT, which is what separates this from ``bbox``: the
        same min/max reduction, run once per row instead of once per
        layer, and the answer is a LAYER rather than a scalar box.

        THE ANSWER IS NOT MERGED, as the reference's is not: measured
        on KLayout 0.30.9, an L and the square in its notch give TWO
        boxes (one inside the other), 452 short metal edges give 452
        boxes, and an axis-parallel edge gives its degenerate box.
        The rows go out as built -- no collinear compression, which
        would eat a degenerate box. The RECEIVER is its merged
        polygons (``_merged_view``): two overlapping boxes have ONE
        extent, and a ``raw()`` receiver one per row as drawn.

        A DEGENERATE BOX IS EMITTED. An axis-parallel edge's bounding
        box has no height or no width, and the reference says so in as
        many words -- "giving a 0 for the enlargement will create
        degenerated boxes for horizontal or vertical edges". Dropping
        them here would answer a different question.

        THE OUTPUT OVERLAPS EVEN WHEN THE INPUT DOES NOT -- an L and
        the square in its notch is the smallest case -- and that is why
        the answer is NOT flagged as merged polygons: the next command
        that reads it merges it, as the reference's would.
        """

        self._check()
        self._merged_view()
        # A box is a box under every quarter turn and mirror, so a deep
        # receiver needs no flattening for this; the C++ route's extents
        # generator answers it, and a call reaching this interface is a
        # form that route does not answer.
        raise unanswered("extents")

    def holes(self):
        """The holes inside this layer's polygons, as polygons.

        Returns
        -------
        Layer
            One positively oriented polygon per hole.

        Raises
        ------
        TypeError
            If the receiver holds no polygons.

        Notes
        -----
        MERGED SEMANTICS IS NOT OPTIONAL HERE. Neither file format has
        a hole record -- a hole arrives as a cut line stitched back to
        the outer boundary -- so a hole is not a ring of its own until
        a merge makes it one. That is the reference's own caveat about
        running this on raw polygons.

        THE MERGE IS THE ALGORITHM, not a courtesy to the caller. The
        union already decides for every ring it stitches whether it is
        an outer boundary or a hole inside one, and this reads that
        answer; there is no version of ``holes`` that skips it. So it
        stays where it is under THE INVARIANT, with the booleans and
        the sizing, and the OUTPUT is not merged again -- these rings
        come out of the union already disjoint.
        """

        self._check()
        # The C++ route reads the holes off its merge's own ring parents
        # (a raw receiver's off its drawn rings); a call reaching this
        # interface is a form that route does not answer.
        raise unanswered("holes")

    def corners(self, *bounds):
        """Square markers on the corners whose turn matches.

        Parameters
        ----------
        *bounds : float
            One angle in degrees for an EXACT match, or two for an
            inclusive range. The reference's sign convention: a
            positive angle is a concave (inner) corner.

        Returns
        -------
        Layer
            One two-by-two dbu box per matching corner, MERGED -- two
            corners on the same coordinate are one marker.

        Raises
        ------
        TypeError
            If the receiver holds no polygons, or the arity is wrong.
        NotImplementedError
            For an angle with no rational tangent.

        Notes
        -----
        ONE BOUND IS AN EXACT MATCH AND TWO ARE A RANGE, which is the
        arity split ``area`` and every ``with_*`` filter already use
        -- the same spelling, so a deck reads one
        rule for all of them.

        THE ANSWER IS MERGED, and the case that needs it is two shapes
        meeting at a single POINT: both contribute a corner at that
        coordinate, and the two markers land exactly on top of each
        other. The receiver's own merge is a different thing and stays
        where it is -- see :func:`_split_stream`, which a per-vertex
        command cannot do without.

        THE ANGLE IS NEVER COMPUTED. Every angle this accepts has a
        rational tangent, so the test is an integer comparison of the
        turn's cross and dot products; it was measured that
        both float widths misclassify a 45-degree turn at coordinate
        magnitude, in a way no tolerance fixes.

        A STRAIGHT JOINT IS NOT A CORNER, so ``corners(0)`` is empty.
        The reference's merge compresses collinear vertices away; this
        engine's keeps the joint where two rings met along a line, and
        drops it here instead -- measured on the with_angle fixture,
        whose 64 raw vertices are 56 corners in both engines and were
        62 here before.

        THE RECEIVER IS MERGED FIRST. A merge CHANGES THE VERTEX SET --
        it drops collinear joints and creates new vertices where shapes
        cross -- so this is not a formality: on this group's own case
        the merged receiver has 7 concave corners and the raw one 4.
        """

        self._check()
        wanted = self._corner_angles(bounds)
        _polygon_only(self, "corners")
        for degrees in wanted:  # loop-ok: the call's angles
            if float(degrees) not in _EXACT_TURNS:
                raise NotImplementedError(
                    f"corners({degrees}) needs an angle with a rational "
                    f"tangent -- one of {list(_EXACT_TURNS)}. An exact match "
                    f"against any other angle has no integer test, and a "
                    f"float one misclassifies")
        raise unanswered("corners")

    @staticmethod
    def _corner_angles(bounds):
        """Which turn angles a ``corners`` call selects.

        Parameters
        ----------
        bounds : tuple
            The positional arguments as given.

        Returns
        -------
        list of float
            The exactly-representable angles inside the request.

        Raises
        ------
        TypeError
            For the wrong arity.
        """
        if len(bounds) == 1:
            return [float(bounds[0])]
        if len(bounds) != 2:
            raise TypeError(
                f"corners takes one angle or two, got {len(bounds)}")
        low, high = float(bounds[0]), float(bounds[1])
        return [a for a in _EXACT_TURNS                    # loop-ok: args
                if low <= a <= high]

    def extended(self, *offsets, **named):
        """Each edge extruded into a quadrilateral.

        Parameters
        ----------
        *offsets : float
            ``begin``, ``end``, ``outside``, ``inside`` in microns,
            positionally, in the reference's order. Any of them may be
            given by name instead.
        **named : float
            The same four by name; the reference's own keyword
            spelling, which two IHP deck sites use.

        Returns
        -------
        Layer
            The extruded quadrilaterals, ONE PER EDGE and not merged.

        Raises
        ------
        TypeError
            If the receiver holds no edges, or a distance is named
            twice or not at all.

        Notes
        -----
        THE SIDES ARE THE REFERENCE'S: looking from an edge's start to
        its end, the INSIDE is to the right and the OUTSIDE to the
        left. The store's winding puts material to the right, so
        ``inside`` really is into the polygon the edge came from.

        THE ANSWER IS NOT MERGED, as the reference's is not: every
        edge is extruded along its OWN line, two edges meeting at a
        corner produce quadrilaterals that overlap there, and KLayout
        0.30.9 hands back one polygon per edge (measured: a box's four
        edges under ``extended_in``/``extended_out`` give FOUR
        polygons). The next command that reads the answer merges it.

        THE NAMES ARE THE DECK'S, not the reference's. KLayout spells
        the four keys ``:begin``, ``:end``, ``:out`` and ``:in``, and
        ``in`` cannot be a Python keyword argument at all -- ``f(in=1)``
        is a SyntaxError, not a naming preference. The davinci decks
        already write ``extended(inside=pad_fr_value)``, so the long
        names are the surface. Worth knowing about the reference's
        spelling: an UNKNOWN key is silently ignored and the answer
        comes back EMPTY -- measured, with ``:inside``.
        """
        self._check()
        if not _is_edge(self):
            raise TypeError(
                f"extended needs an edge layer, this one is "
                f"{self.lay_type!r}")
        values = self._extend_values(offsets, named)
        return self._extrude(values)

    def extended_in(self, distance):
        """Each edge extruded INWARD, into the polygon it bounds.

        Parameters
        ----------
        distance : float
            The offset in microns.

        Returns
        -------
        Layer
            The extruded quadrilaterals, one per edge, not merged.

        Notes
        -----
        The reference defines it exactly as ``extended(0, 0, 0, d)``,
        and so does this: one call, no second construction, so the two
        cannot drift apart.
        """
        return self.extended(0, 0, 0, distance)

    def extended_out(self, distance):
        """Polygons hugging each edge's OUTSIDE, one per edge.

        Parameters
        ----------
        distance : int or float
            How far the polygon reaches out of the material, in
            microns. The outside is the LEFT side looking from start
            to end -- material sits to the right by the store's
            winding.

        Returns
        -------
        Layer
            A registered owning polygon layer.

        Raises
        ------
        TypeError
            If the receiver holds no edges.

        Notes
        -----
        THE REFERENCE'S OWN EQUIVALENCE, ``extended(0, 0, dist, 0)``,
        spelled as the delegation for :meth:`extended_in`'s measured
        reason: one construction, so the two cannot drift apart.
        """
        return self.extended(0, 0, distance, 0)

    def hulls(self):
        """The outer boundaries of this layer's polygons, holes gone.

        Returns
        -------
        Layer
            One positively resolved outline per merged polygon.

        Raises
        ------
        TypeError
            If the receiver holds no polygons.

        Notes
        -----
        THE TWIN OF :meth:`holes`, KEEPING THE OTHER HALF of the same
        split: the union resolves every ring into an outer boundary or
        a hole inside one, ``holes`` reads the holes and this reads
        the outers. The reference's own caveat about raw layers is the
        same story told from its side -- a hole is not a ring of its
        own until a merge makes it one, so the merge is the algorithm
        here too, and the output needs no second merge.
        """

        self._check()
        _polygon_only(self, "hulls")
        raise unanswered("hulls")

    def _extend_values(self, offsets, named):
        """The four ``extended`` distances in dbu, however they arrived.

        Parameters
        ----------
        offsets : tuple
            Positional values.
        named : dict
            Keyword values.

        Returns
        -------
        list of int
            ``begin``, ``end``, ``outside``, ``inside`` in dbu.

        Raises
        ------
        TypeError
            For too many positionals, an unknown keyword, or one
            distance given twice.
        """
        if len(offsets) > len(_EXTEND_NAMES):
            raise TypeError(f"extended takes at most {len(_EXTEND_NAMES)} "
                            f"distances, got {len(offsets)}")
        unknown = set(named) - set(_EXTEND_NAMES)
        if unknown:
            raise TypeError(f"extended got unknown distances "
                            f"{sorted(unknown)}; it takes "
                            f"{list(_EXTEND_NAMES)}")
        given = dict(zip(_EXTEND_NAMES, offsets))
        clash = set(given) & set(named)
        if clash:
            raise TypeError(f"extended got {sorted(clash)} both "
                            f"positionally and by name")
        given.update(named)
        return [self._length_dbu(given.get(name, 0),      # loop-ok: args
                                 "extended") for name in _EXTEND_NAMES]

    def _extrude(self, values):
        """Build the extrusion polygons from four dbu distances.

        Parameters
        ----------
        values : list of int
            ``begin``, ``end``, ``outside``, ``inside`` in dbu.

        Returns
        -------
        Layer
            The registered owning polygon layer.
        """

        # The C++ route builds each edge's quad and merges the result;
        # a call reaching this interface is a form it does not answer.
        raise unanswered("extended")

    # ------------------------------------------------------------ sized

    def sized(self, *args):
        """This layer's polygons offset outward, or inward if negative.

        Parameters
        ----------
        *args : float or str
            ``sized(d)`` offsets both axes by ``d`` microns.
            ``sized(dx, dy)`` offsets them by different amounts.
            ``sized(d, mode)`` names a corner mode -- one of
            :func:`davinci._hostforms.cut_modes`, as the string the
            deck writes or the constant it imports.

        Returns
        -------
        Layer
            A registered owning polygon layer, merged.

        Raises
        ------
        TypeError
            If the receiver holds no polygons, or the arity is wrong.
        ValueError
            For an unknown corner mode.

        Notes
        -----
        MERGED BEFORE AND AFTER, and neither is optional. The reference
        is explicit that polygons "will be merged before the sizing is
        applied" and that on output they "are not merged immediately";
        this differs on the second half by ruling, and on the first it
        has no choice. The pre-merge is what makes the offset DEFINED:
        two overlapping rings offset separately do not describe one
        shape's boundary, so it is the command's own arithmetic rather
        than an implicit merge of the caller's data, and THE INVARIANT
        leaves it alone.

        THE SELF-UNION IS NOT OPTIONAL EITHER. An inward offset
        collapses thin features and an outward one makes neighbouring
        shapes overlap, so the offset outline intersects itself and one
        winding pass is what removes that.

        A CONSUMED FEATURE CANCELS ITSELF IN THAT PASS, and a PARTLY
        consumed one keeps what the offset left. When the inward offset
        is more than half a feature's width its offset edges cross the
        ones opposite them, and a mitered outline would enclose ground
        that was never material -- a 4 um square offset by -5 um is a
        positively wound 6 um square. The reference never forms that
        miter: at every corner the offset closes it routes the outline
        through the original vertex and lets a positive-winding merge
        find the crossing, and this offset does the same. The loops
        wind against the material exactly where it was consumed, so a U
        whose base is thinner than twice the offset comes back as its
        two arms, a plate with a slit as its two cores, the square as
        nothing. A per-ring test used to stand here instead, and it
        threw the arms away with the base: any ring whose offset box
        reached outside the shrunken one was dropped whole, which is
        exactly what a partial collapse looks like -- and, once a
        hairpin was bevelled at its feet, what any polygon with a
        corner sharper than 45 degrees looked like too. This matters
        far beyond a corner case: `sized(-w).sized(w)` is the standard
        wide-line derivation, every `M{}.f`-class rule in the decks is
        built on it, and a deck's via-array and slit rules are shrinks
        of shapes that only partly collapse.

        ``sized(0)`` SHORT-CIRCUITS to the merge, which is the whole of
        what the reference does for a zero offset, and is the six
        ``extent.sized(0.0)`` deck sites' entire purpose.
        """

        self._check()
        dist_x, dist_y, mode = self._size_arguments(args)
        # THE DEEP ROUTE, decided on the RECEIVER before any
        # materialisation, exactly as the merge decides: a stored
        # owner at or below the flatten threshold offsets each halo
        # group in its resolution cell and the projection is never
        # built. A raw receiver is never deep here -- raw() hands a
        # stored owner back as a reference, and a deep reference
        # still refuses by the recorded limit.

        raise unanswered("sized")

    def _size_arguments(self, args):
        """``sized``'s three spellings as one triple.

        Parameters
        ----------
        args : tuple
            The positional arguments as given.

        Returns
        -------
        tuple
            ``(dist_x, dist_y, mode)`` -- two dbu distances and a mode
            name. Two distances of opposite signs come back with one sign
            (:func:`davinci._hostforms.one_signed_offsets`).

        Raises
        ------
        TypeError
            For the wrong arity.
        ValueError
            For an unknown mode name.
        """

        from davinci._hostforms import cut_modes, one_signed_offsets

        if not args or len(args) > 2:
            raise TypeError(
                f"sized takes one distance, two distances, or a distance "
                f"and a mode, got {len(args)} arguments")
        first = self._length_dbu(args[0], "sized")
        if len(args) == 1:
            return first, first, _DEFAULT_MODE
        if isinstance(args[1], str):
            if args[1] not in cut_modes():
                raise ValueError(f"sizing mode must be one of "
                                 f"{list(cut_modes())}, got {args[1]!r}")
            return first, first, args[1]
        return (*one_signed_offsets(first, self._length_dbu(args[1], "sized")),
                _DEFAULT_MODE)
