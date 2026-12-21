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
"""THE WHOLE-ROW SELECTS, as one mixin beside the layer they belong to.

Every command here keeps some of a polygon layer's rows and changes no
coordinate: measure, window, negate, ``select`` -- and the answer is a
``polygon_ref`` over the receiver's own rows. Nothing materialises
geometry, and a select of a select stays ONE hop.

THEY LIVE IN THEIR OWN FILE FOR ONE REASON, and it is a measured one:
``layer.py`` is 3 222 lines against the battery's 3 500-line ceiling,
and twenty-one documented methods do not fit in the 278 that are left.
A module that large has usually stopped being one thing, which is what
the ceiling is for; ``Layer`` inherits these and they are its methods
exactly as if they were written inline.

THREE MACHINES CARRY TWENTY-ONE COMMANDS, as they did in release
1.2.0's Python bodies, and every one of the three was built and
verified by an earlier command:

* the flat pair machine, for the six meet relations and
  ``not_covering``;
* its containment half plus the global sweep, for ``not_inside``,
  ``select_inside`` and ``select_not_inside``;
* its identity half, for ``not_in``;
* the one-scalar-then-a-window row filter
  (:func:`davinci._hostforms.window_bounds`), for the ten per-row
  filters.

WHAT IS MEASURED RATHER THAN CHOSEN. The reference's own answers
decided each of these, and the ones that surprise are recorded on the
method that carries them: a touch is OUTSIDE but still INTERACTING;
``not_outside`` is ``overlapping`` and ``outside`` is
``not_overlapping``, so the two pairs are one predicate under two
names; a count is taken over the argument's MERGED polygons (a
``raw()`` argument counts each row as drawn); a single bound is an
EXACT match and a ``without_*`` of one bound is that match's
complement; and ``with_holes`` counts the holes of the MERGED
receiver, so it is empty on file-read outlines only for a ``raw()``
receiver, because neither format has a hole record.

RUBY'S ``n..m`` IS TWO POSITIONALS WITH ``None`` FOR ``nil``. Every
range spelling the reference accepts was probed against its
two-argument twin and returned the same rows, so there is no ``range``
arm, no ``slice`` arm and no tuple arm -- which is also the spelling
the two sibling families already ship.
"""

from __future__ import annotations

from davinci._command_bodies import unanswered


from davinci._command_bodies import labels


# The ten relations an EDGE receiver answers are four machines -- meet,
# inside, outside and identity -- each read straight or as its
# complement, which is the entire difference between the halves of
# every pair here.


class Pattern:
    """A label selector: ``text("Vdd")`` exactly, ``pattern("V*")`` as a glob.

    Attributes
    ----------
    value : str
        The literal or the glob.
    as_glob : bool
        Whether ``value`` is a glob rather than a literal.

    Notes
    -----
    THE REFERENCE'S ``DRCPattern``, and its two globals. A bare string
    is a GLOB there (``_texts_impl`` sets ``as_pattern = true`` for
    one), so ``texts("isolbox")`` selects by ``with_match`` and not by
    ``with_text`` -- which for a label with no metacharacter in it is
    the same answer, and for one with a ``*`` in its name is not.
    """

    __slots__ = ("value", "as_glob")

    def __init__(self, value, as_glob):
        """Bind the selector.

        Parameters
        ----------
        value : str
            The literal or the glob.
        as_glob : bool
            Whether to match it as a glob.
        """
        self.value, self.as_glob = str(value), bool(as_glob)

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.text(...)`` or ``davinci.pattern(...)``.
        """
        name = "pattern" if self.as_glob else "text"
        return f"davinci.{name}({self.value!r})"


class OutputMode:
    """What a selector hands back: ``as_boxes``, ``as_dots``."""

    __slots__ = ("name",)

    def __init__(self, name):
        """Name the mode.

        Parameters
        ----------
        name : str
            ``as_boxes`` or ``as_dots``.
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


# Import scaffolding does not execute a preserved implementation function.
as_boxes = OutputMode.__new__(OutputMode)
as_boxes.name = "as_boxes"
as_dots = OutputMode.__new__(OutputMode)
as_dots.name = "as_dots"


def _text_args(args, where):
    """The one grammar ``texts`` and ``texts_not`` share.

    Parameters
    ----------
    args : tuple
        The caller's arguments.
    where : str
        The command's name, for the refusals.

    Returns
    -------
    tuple
        ``(pattern or None, as_glob, mode name or None)``.

    Raises
    ------
    TypeError
        A second pattern, a second mode, or an unknown argument.
    NotImplementedError
        ``as_dots``, undelivered for the measured reason the message
        carries.
    """
    want, glob, mode = None, True, None
    for item in args:                                 # loop-ok: args
        if isinstance(item, str):
            item = Pattern(item, True)
        if isinstance(item, Pattern):
            if want is not None:
                raise TypeError(f"{where} takes one pattern")
            want, glob = item.value, item.as_glob
        elif isinstance(item, OutputMode):
            if mode is not None:
                raise TypeError(f"{where} takes one output mode")
            mode = item.name
        else:
            raise TypeError(f"{where}: unexpected argument {item!r}")
    if mode == "as_dots":
        raise NotImplementedError(
            f"{where}(as_dots) is not implemented: no deck site, and a "
            f"generated edge layer carries the polygon owner of its "
            f"source, which a label layer has not got")
    return want, glob, mode


#: The enlargement a label's point box is grown by, in DATABASE UNITS.
#: The reference's ``Texts#polygons`` takes ``e`` with a default of 1
#: (gsiDeclDbTexts.cc:813) and ``box.enlarge(Vector(e, e))``
#: (dbAsIfFlatTexts.cc:259-262), so a label becomes a 2x2 dbu box
#: CENTRED on its own point -- the same 2x2 box `corners` makes.
TEXT_BOX_DBU = 1


def text(value):
    """The reference's ``text(s)``: match a label EXACTLY.

    Parameters
    ----------
    value : str
        The literal.

    Returns
    -------
    Pattern
        The selector.
    """
    return Pattern(value, False)


def pattern(value):
    """The reference's ``pattern(s)``: match a label as a GLOB.

    Parameters
    ----------
    value : str
        The glob.

    Returns
    -------
    Pattern
        The selector.
    """
    return Pattern(value, True)


# THE REFERENCE'S SPELLING OF THE PAIR OPTION, a bare word on the same
# terms as `absolute`: `with_length(0.28, nil, both)` there is
# `with_length(0.28, None, davinci.both)` here, and the ported decks
# write the keyword `both=True`. Both are accepted and neither is a
# second code path.
BOTH = "both"


def _both_word(bounds, both):
    """Split a trailing bare ``"both"`` off a length filter's bounds.

    Parameters
    ----------
    bounds : tuple
        The positional arguments as written.
    both : bool
        The keyword as written.

    Returns
    -------
    bounds : tuple
        The bounds without the word.
    both : bool
        True if either spelling asked for it.
    """
    if bounds and isinstance(bounds[-1], str) and bounds[-1] == BOTH:
        return bounds[:-1], True
    return bounds, both


# Which placement facts each per-row measure survives. "ortho": every
# placement a quarter turn (a 45-degree image bends every one of these);
# "norot": no 90/270 anywhere (width and height SWAP under one);
# "unit": no magnification (areas scale by its square, lengths by it).
# Hole COUNTS need nothing: topology rides any rigid map, and a read
# row answers zero everywhere by the recorded convention anyway.
_INVARIANT_NEEDS = {
    "area": ("ortho", "unit"),
    "perimeter": ("ortho", "unit"),
    "holes": (),
    "bbox_min": ("ortho", "unit"),
    "bbox_max": ("ortho", "unit"),
    "bbox_width": ("ortho", "norot", "unit"),
    "bbox_height": ("ortho", "norot", "unit"),
    "area_ratio": ("ortho",),
    "aspect": ("ortho",),
    "relative_height": ("ortho", "norot"),
    "shape": ("ortho", "unit"),
}

#: The placement tree's frame bits (``PlacementTree.cell_frames``): an image
#: under the identity, under quarter turns or a mirror.
_FRAME_IDENTITY, _FRAME_TURNED = 1, 2


def _rows_frames_keep(layer, need):
    """Whether every image of the layer's rows keeps the measure ``need`` names.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A deep polygon layer (owner or reference) of an opened layout.
    need : tuple of str
        The measure's entry of ``_INVARIANT_NEEDS``.

    Returns
    -------
    bool
        True when the frames the rows occur in -- their cells' occurrences
        and their variants' own transforms, asked of the placement tree in
        C++ (``frames_of_variants``) -- keep the measure: no other angle and
        no magnification for any need, and only the identity for one that
        a quarter turn bends ("norot"; the tree's bits do not tell 180 from
        90, so a turned frame refuses there). False when it cannot be told.

    Notes
    -----
    The owner's whole variant column is asked, so a reference is judged
    by its owner's rows: conservative, never wrong. O(rows) in C++.
    """
    from davinci import flatness
    from davinci.placement import _host_column, can_flatten_natively, layout_tree

    core = layer._layout
    if core is None or not can_flatten_natively(core):
        return False
    holder, is_stored = flatness._holder(layer)
    column = flatness._variant_column(
        holder, layer._lay_type.removesuffix("_ref"), is_stored)
    if column is None:
        return False
    frames = layout_tree(core).frames_of_variants(_host_column(column))
    allowed = _FRAME_IDENTITY if "norot" in need else _FRAME_IDENTITY | _FRAME_TURNED
    return frames & ~allowed == 0


def _frame_filter(layer, measure, window):
    """Evaluate a deep measurement window in C++ occurrence classes.

    Parameters
    ----------
    layer : Layer
        Already merged receiver.
    measure : str
        Scalar or ratio name in the native measure enum.
    window : tuple
        Exact bounds, inclusive upper flag and complement flag.

    Returns
    -------
    Layer or None
        Reference for agreeing verdicts, generated owner for differing
        verdicts, or None when the native tree cannot read this layout.
    """
    from davinci._native_builders import deep_owner, top_variant
    from davinci._port_p7_cmds import frame_columns as frame_row_columns
    from davinci.placement import can_flatten_natively, host_plan, layout_tree

    if not can_flatten_natively(layer._layout):      # noqa: SLF001
        return None
    tree = layout_tree(layer._layout)               # noqa: SLF001
    top = top_variant(host_plan(layer._layout))      # noqa: SLF001
    got = tree.frame_filter(*frame_row_columns(layer), measure, window, top)
    if got is None:
        return None
    if not got["generated"]:
        return layer.select(got["positions"])
    return deep_owner(layer, got["owners"], (got["x"], got["y"], got["sizes"]),
                      compress=False, orient=False)


class RowSelectsMixin:
    """The whole-row selects a polygon layer answers.

    Notes
    -----
    A MIXIN, NOT A BASE WITH STATE. Every method here reaches the
    receiver through ``_require_kind``, ``_dbu``, ``row_vertices`` and
    ``select``, all of which belong to ``Layer``; nothing is stored and
    nothing is overridden.

    THE NAME ENDS IN ``Mixin`` AND THAT IS LOAD-BEARING TOO. Those four
    members exist on the composed class and on nothing else, so a
    static reader looking at this file alone is right to say they are
    missing -- the battery's error-only pylint said so fifteen times.
    ``Mixin`` is the standard, checked declaration that the class is
    half of a whole, and it buys the exemption by TELLING THE TRUTH
    rather than by a suppression comment per call site.

    THE EMPTY ``__slots__`` IS LOAD-BEARING. ``Layer`` declares its own
    slots so that a handle carries no ``__dict__`` and can still be
    tracked weakly; a base class WITHOUT slots gives every subclass a
    dictionary back and silently undoes both.
    """

    __slots__ = ()

    def _rows_receiver(self, measure, window=None):
        """The invariant receiver, or a native class-sensitive window answer.

        Parameters
        ----------
        measure : str
            A key of _INVARIANT_NEEDS.
        window : tuple or None
            Exact bounds, inclusive upper and complement flags. A supplied
            window asks C++ to reduce class verdicts before returning.

        Returns
        -------
        Layer
            Ordinary receiver when no window is supplied; otherwise the
            native selection for frames that bend the measure.

        Raises
        ------
        NotImplementedError
            Unsupported predicates or layouts retain the existing refusal.

        Notes
        -----
        Merge first unless raw. Class evaluation touches only rows whose
        occurrence frames change the requested measure; agreeing verdicts
        remain references, differing verdicts alone project their images.
        """
        from davinci import flatness

        self = self._merged_view()
        if (self._layout is None
                or (not self.is_ref and self._polygon_array is None)):
            return self.as_flat()
        # THE ROUTE, THEN THE RECEIVER: above the threshold an OWNER
        # flattens as it always did, and a REFERENCE -- which can never
        # flatten (`prefers_deep`) -- is measured where it is stored,
        # under the same invariance guard a deep owner gets.
        if not flatness.prefers_deep(self):
            return self.as_flat()
        from davinci.placement import host_plan

        plan = host_plan(self._layout)
        need = _INVARIANT_NEEDS[measure]
        from davinci import _kernel

        ok = _kernel.facade_invariant(
            plan["ct_angle"], plan["ct_mag"], "ortho" in need,
            "norot" in need, "unit" in need)
        if window is not None and measure not in ("shape", "holes"):
            answer = _frame_filter(self, measure, window)
            if answer is not None:
                return answer
        if window is None and (ok or _rows_frames_keep(self, need)):
            return self
        raise NotImplementedError(
            f"layer {self._layer}/{self._datatype} is deep and a "
            f"placement in its layout changes what {measure!r} measures "
            f"per image (a rotation off the invariance class, or a "
            f"magnification) -- this predicate or row attribution is unsupported, "
            f"so flatten the design for this filter")

    def _meet(self, other, where, counts, area_only=False, negate=False):
        """The rows one meet relation's count window keeps.

        Parameters
        ----------
        other : Layer
            The argument layer.
        where : str
            The command's name, for the guards' messages.
        counts : tuple
            Nothing, one ``N``, or two ``(N_min, N_max)``.
        area_only : bool, optional
            Count partners sharing AREA rather than any point.
        negate : bool, optional
            Select the rows the window rejects.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        BOTH SIDES ARE THE MERGED POLYGONS (``_merged_view``), as the
        reference reads them: the receiver always (``begin_merged``),
        and the argument because its COUNT is over merged polygons --
        KLayout's own note, "with counting the other region needs to
        be merged", in both its flat and its deep code, measured: two
        abutting argument boxes count ONCE under ``interacting(o, 2,
        2)`` and the un-counted predicate is union-monotone, so the
        merged argument moves neither answer. A raw() side is read as
        drawn.
        """

        raise unanswered(where)

    def _extent(self, which, bounds, negate=False):
        """The rows a LENGTH filter's window keeps.

        Parameters
        ----------
        which : str
            ``"max"``, ``"min"``, ``"width"`` or ``"perimeter"``.
        bounds : tuple
            One value -- the EXACT form -- or two, with ``None`` for an
            open bound. Microns.
        negate : bool, optional
            Select the rows the window rejects.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        ONE CONVERSION PER BOUND, IN EXACT ARITHMETIC, and it ROUNDS
        half away from zero -- measured on a value that lands on half a
        dbu, where truncation selects the wrong row.
        """

        self._require_kind("polygon")
        raise unanswered(("without_" if negate else "with_")
                         + (which if which == "perimeter" else "bbox_" + which))

    # ------------------------------------------------- the edge receiver

    def _routed_edges(self, where):
        """This edge layer itself, ROUTED and NOT merged.

        Parameters
        ----------
        where : str
            The command's name, for the refusal.

        Returns
        -------
        Layer
            ``self``, once the router has accepted it.

        Raises
        ------
        TypeError
            If this holds no edges.
        NotImplementedError
            If the router refuses the design.

        Notes
        -----
        NO MERGE HERE: the selectors that read their receiver merged ask
        :meth:`_edges_read_merged` first and hand this its answer; every
        other caller's rows are taken as they are. What is left is the ROUTE,
        which is not optional -- an edge layer has no flatten of its
        own, so a deep one arriving here would answer about rows in a
        child's frame. It cannot arrive by any ordinary path, because
        ``edges``/``to_edges``/``select_edges`` route their polygon
        receiver first; the check is what makes that a guarantee rather
        than an expectation.

        AND THE ANSWER IS NOW A REFERENCE INTO THE CALLER'S OWN LAYER,
        which the merged form could never be. A select over these rows
        names rows the caller holds.
        """
        from davinci import flatness

        self._require_kind("edge")
        flatness.route(self)
        return self

    # ------------------------------------------------- the meet relations

    def interacting(self, other, *counts):
        """The polygons sharing at least one point with another layer.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon``/``polygon_ref``, or, on a
            polygon receiver, ``edge``/``edge_ref``. Never a number --
            a count is a separate positional.
        *counts : int
            Nothing for the un-counted form; one ``N`` for
            ``count >= N``; two for the closed window
            ``N_min <= count <= N_max``. Ruby's ``N..nil`` is one
            count and ``N..M`` is two.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass, in this
            layer's own row order, owning no geometry.

        Raises
        ------
        TypeError
            If either layer is not polygons, or a count is not a plain
            integer, or more than two counts were given.
        ValueError
            If a count is below one -- the guard RAISES, never clamps.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window.

        Notes
        -----
        ANY SHARED POINT AT ALL, so a KISSING CORNER counts and a
        shared edge counts. That is what separates this from
        ``overlapping``, which needs non-zero area, and it is why a
        touching neighbour is ``interacting`` and ``outside`` at the
        same time.

        THE COUNT IS DISTINCT MERGED ARGUMENT POLYGONS, as the
        reference counts them (``begin_merged`` on the argument
        whenever a count is asked; measured on KLayout 0.30.9): one
        argument polygon touching a subject at two places counts ONCE,
        and two ABUTTING argument rows are one polygon and count ONCE.
        A ``raw()`` argument counts each row as drawn.
        """
        raise unanswered("interacting")

    def not_interacting(self, other, *counts):
        """The polygons sharing no point with another layer.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon``/``polygon_ref``, or, on a
            polygon receiver, ``edge``/``edge_ref``.
        *counts : int
            The same three arities ``interacting`` takes.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons, or a count is not a plain
            integer.
        ValueError
            If a count is below one.

        Notes
        -----
        IT IS NOT ``outside``. A shape sharing an edge with the
        argument is ``outside`` -- there is no area overlap -- and is
        NOT ``not_interacting``, because a shared edge is a shared
        point. The reference's own documentation misleads here and the
        two commands were measured apart.

        THE COUNTED FORM IS THE COMPLEMENT OF THE COUNTED POSITIVE,
        measured: ``not_interacting(o, 2, 2)`` selects exactly the rows
        ``interacting(o, 2, 2)`` does not, which is neither the
        un-counted complement nor ``count <= 2``.
        """
        raise unanswered("not_interacting")

    def overlapping(self, other):
        """The polygons sharing non-zero AREA with another layer.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window.

        Notes
        -----
        A TOUCH IS NOT AN OVERLAP. A kissing corner and a fully shared
        edge are both excluded, which is the whole difference from
        ``interacting`` and the reason a coincident-edge slab flush
        inside a wider box IS included: it shares area even though
        every one of its vertices lies on the boundary.

        MEASURED EQUAL TO ``not_outside``, row for row, on nine anchors
        built to break the identity and again at 2.47 M rows.

        A SHAPE WITH NO INTERIOR OVERLAPS NOTHING. A zero-width box
        lying on a real one's edge is excluded here and kept by
        ``interacting`` -- the rule the oracle uses for every
        area-family relation.
        """
        return self._meet(other, "overlapping", (), area_only=True)

    def not_overlapping(self, other):
        """The polygons sharing no AREA with another layer.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window.

        Notes
        -----
        MEASURED EQUAL TO ``outside``, which is the reference's own
        collapse rather than ours: mode ``+1`` positive and mode ``0``
        negated describe the same set once a touch is excluded from
        both. A touching neighbour is in this answer.
        """
        return self._meet(other, "not_overlapping", (), area_only=True,
                          negate=True)

    def outside(self, other):
        """The polygons lying outside another layer's region.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window.

        Notes
        -----
        A TOUCH IS STILL OUTSIDE, and this is the trap the audit got
        wrong: ``a.outside(b)`` and ``a.not_interacting(b)`` are
        DIFFERENT commands, and a shape sharing a whole edge with the
        argument is in the first and not the second.

        MEASURED EQUAL TO ``not_overlapping``. The two are one
        predicate under two names, so the answer sets are identical
        while the reference's own paths for them are not.
        """
        raise unanswered("outside")

    def not_outside(self, other):
        """The polygons NOT lying outside another layer's region.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window.

        Notes
        -----
        IT IS ``overlapping``, MEASURED, and NOT "has any interaction".
        Because a touch is outside, a touch-only neighbour is excluded
        here and included by ``interacting`` -- the reading 84 deck
        sites ride on, and the one the audit had backwards.
        """
        raise unanswered("not_outside")

    # --------------------------------------------------- the containment

    def not_inside(self, other):
        """The polygon or edge rows NOT lying wholly inside another layer.

        Parameters
        ----------
        other : Layer
            A polygon layer; an edge receiver also accepts an edge layer.
            References are accepted. The argument is merged before the test.

        Returns
        -------
        Layer
            Selected polygon or edge rows. Hierarchical polygon results
            retain stored rows when their copies agree; otherwise they
            contain the passing copies.

        Raises
        ------
        TypeError
            For unsupported layer kinds: a polygon receiver requires
            polygons; an edge receiver accepts polygons or edges.

        Notes
        -----
        THE COMPLEMENT OF CLOSED CONTAINMENT. A row flush with the
        argument's outline, or equal to it, is INSIDE and so is absent
        here; a row that merely touches is not inside and is present.

        THE ARGUMENT MERGES AND THE RECEIVER DOES NOT, measured three
        independent ways: a row spanning two ABUTTING argument rows is
        inside their union and inside neither alone, so it is absent
        from this answer.
        """
        raise unanswered("not_inside")

    def select_inside(self, other):
        """The polygon or edge rows lying wholly inside another layer.

        Parameters
        ----------
        other : Layer
            A polygon layer; an edge receiver also accepts an edge layer.
            References are accepted. The argument is merged before the test.

        Returns
        -------
        Layer
            Selected polygon or edge rows. Hierarchical polygon results
            retain stored rows when their copies agree; otherwise they
            contain the passing copies.

        Raises
        ------
        TypeError
            For unsupported layer kinds: a polygon receiver requires
            polygons; an edge receiver accepts polygons or edges.

        Notes
        -----
        THE SAME RESULT SET AS ``inside``, MEASURED. The reference's
        ``select_*`` spellings rebind their receiver in place rather
        than returning a new layer, which a reference layer does
        anyway; the rows are identical and so is the cost, in time and
        in peak memory both.
        """
        raise unanswered("select_inside")

    def select_not_inside(self, other):
        """The polygon or edge rows not lying wholly inside another layer.

        Parameters
        ----------
        other : Layer
            A polygon layer; an edge receiver also accepts an edge layer.
            References are accepted. The argument is merged before the test.

        Returns
        -------
        Layer
            Selected polygon or edge rows. Hierarchical polygon results
            retain stored rows when their copies agree; otherwise they
            contain the passing copies.

        Raises
        ------
        TypeError
            For unsupported layer kinds: a polygon receiver requires
            polygons; an edge receiver accepts polygons or edges.

        Notes
        -----
        THE SAME RESULT SET AS ``not_inside``, MEASURED at fixture
        scale and again at 2.59 M rows where the two agreed exactly.
        """
        raise unanswered("select_not_inside")

    def not_covering(self, other, *counts):
        """The polygons that do NOT wholly cover rows of another layer.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``.
        *counts : int
            Nothing, one ``N``, or two ``(N_min, N_max)`` -- the same
            window ``covering`` takes, rejected rather than kept.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons, or a count is not a plain
            integer.
        ValueError
            If a count is below one.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window.

        Notes
        -----
        TOUCH-ONLY IS NOT COVERING, so a row whose only argument
        neighbour shares an edge with it from outside is in this
        answer. That is what makes ``covering`` not the dual of
        ``inside`` with the operands swapped.

        THE COUNT IS OVER RAW ARGUMENT ROWS, measured on the very case
        that would have shown a merge: a subject enclosing two ABUTTING
        argument rows is kept by ``covering(o, 2, 2)``, so it scored
        two rather than one.
        """
        return self._covering(other, counts, True, "not_covering")

    def not_in(self, other):
        """The polygons whose ring is NOT one of another layer's values.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``. Its
            VALUES decide; which object they live in does not.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If either layer is not polygons.

        Notes
        -----
        RING IDENTITY, NOT REGION IDENTITY. A donut cut on the other
        side of its hole covers the same area and is a DIFFERENT value,
        so it survives this filter -- measured, in both containers.

        A ROLLED RING IS THE SAME VALUE. The same box written from a
        different start vertex matches, so a ``RECTANGLE`` record and a
        ``POLYGON`` record of one box are not told apart.

        MULTIPLICITY FOLLOWS THE RECEIVER. Three copies of a value the
        argument holds once are three rows dropped; nothing collapses
        on either side, which is the difference between this and every
        relation in the family.
        """

        raise unanswered("not_in")

    # ----------------------------------------------------- the row filters

    def non_rectangles(self):
        """The polygons that are not four-point axis-parallel rectangles.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons.

        Notes
        -----
        A SHAPE TEST, NOT AN AREA TEST, measured. A rectangle written
        with one collinear FIFTH vertex has an area exactly equal to
        its bounding box and is still a non-rectangle; a degenerate
        four-point row with zero area is still a rectangle. Counting
        vertices and checking the corners is the whole predicate.

        IT IS A METHOD AND THE REFERENCE SPELLS IT BARE. Ruby cannot
        tell a no-argument call from an attribute and Python can; a
        property could carry this one and could not carry
        ``with_holes``'s counted arm, and two spellings for two sibling
        filters is worse than one character in a deck port.
        """
        return self._shape("box", negate=True)

    def with_holes(self, *bounds):
        """The polygons whose outline encloses holes.

        Parameters
        ----------
        *bounds : int
            Nothing for "at least one"; one value for exactly that many
            holes; two for ``(min, max)`` with ``None`` for an open
            bound. Holes are a COUNT, so nothing is converted.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither
            nothing, one bound nor two.

        Notes
        -----
        THE RECEIVER IS MERGED BEFORE THE COUNT (``_holes_receiver``),
        as the reference's DRC layer merges it. Neither GDS nor OASIS
        has a hole record -- a ring with a hole arrives as ONE outline
        with a cut stitched to the inner boundary -- but the merge turns
        that cut into a real hole, so a keyhole donut read from a file
        counts one hole here, and so does a guard ring drawn as four
        bars.

        ONLY A ``raw()`` RECEIVER READS THE OUTLINES AS DRAWN, and there
        the answer is empty on file-read shapes: the stored outline has
        no second ring to count, which is also what the reference's
        ``raw.with_holes`` answers.
        """

        self._require_kind("polygon")
        self._holes_receiver()
        raise unanswered("with_holes")

    def _holes_receiver(self):
        """The rows a hole count reads: the MERGED polygons, unless raw.

        Returns
        -------
        Layer
            ``self.merged()`` for a merged-semantics receiver -- the
            reference's DRC layer merges before it counts, so a keyhole
            donut read from a file IS a polygon with a hole there, and
            so is a guard ring drawn as four bars -- or the rows as they
            stand for a ``raw()`` receiver, whose reference answer
            (``raw.with_holes``) is empty on file-read outlines.
        """
        if self.is_raw():
            return self._rows_receiver("holes")
        return self.merged()._rows_receiver("holes")

    def with_bbox_max(self, *bounds):
        """The polygons whose LARGER bbox side falls in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that length EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE WINDOW IS HALF-OPEN -- ``min <= v < max`` -- and the
        minimum is INCLUSIVE: a row whose larger side is exactly the
        bound is KEPT, measured.
        """
        return self._extent("max", bounds)

    def with_bbox_min(self, *bounds):
        """The polygons whose SMALLER bbox side falls in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that length EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        ONE BOUND AND TWO DO NOT COLLAPSE, measured: over eight rows
        the exact form returned two and the open-ended form four. A
        deck's ``with_bbox_min(v..nil)`` is the two-bound spelling with
        ``None``, and it was probed equal to it.
        """
        return self._extent("min", bounds)

    def with_bbox_width(self, *bounds):
        """The polygons whose X extent falls in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that width EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE X EXTENT, NOT THE SMALLER SIDE, measured on a row that is
        wider than it is tall and on one that is not. The maximum is
        EXCLUSIVE, so a row whose width is exactly the upper bound is
        dropped.
        """
        return self._extent("width", bounds)

    def with_perimeter(self, *bounds):
        """The polygons whose perimeter falls in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that perimeter EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        OverflowError
            If an outline is too long, or carries too many sloped
            edges, for the integer bracket to decide its rounding.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE PERIMETER IS THE ROUND OF THE EXACT TOTAL, measured: a
        45-degree square whose exact perimeter is 45 254.83 dbu reads
        45 255, and a twelve-sided ring at 49 955.41 reads 49 955.
        Summing per-edge integer roots gives 45 256 and 49 956 and is
        wrong on both, so the rounding happens ONCE, on the total.

        NO FLOAT IS FORMED. The total is bracketed by two integers at a
        16-bit scale and the rounding is decided from the bracket,
        which terminates because a sum of square roots of positive
        integers is either an integer or irrational and so can never
        sit exactly on a half.
        """
        return self._extent("perimeter", bounds)

    def without_perimeter(self, *bounds):
        """The polygons whose perimeter falls OUTSIDE a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that perimeter EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        OverflowError
            If an outline is too long, or carries too many sloped
            edges, for the integer bracket to decide its rounding.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE COMPLEMENT OF :meth:`with_perimeter` AT WHICHEVER ARITY --
        one bound complements the EXACT match, two complement the same
        half-open ``min <= p < max`` window ``with_perimeter`` keeps,
        so the inclusivity of the pair is one rule and not two. The
        perimeter itself is the same once-rounded exact total the
        ``with_`` half measures.
        """
        return self._extent("perimeter", bounds, negate=True)

    def without_area(self, *bounds):
        """The polygons whose area falls OUTSIDE a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that area EXACTLY; two are ``(min, max)``
            with ``None`` for an open bound. Square microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE COMPLEMENT OF ``with_area``, AT WHICHEVER ARITY. One bound
        is the complement of an EXACT match and never of a window --
        measured on three extractors at 18.2 M rows, where a value no
        row carries kept every row -- and two bounds are the complement
        of the same half-open window ``with_area`` keeps.
        """

        self._require_kind("polygon")
        raise unanswered("without_area")

    def without_bbox_max(self, *bounds):
        """The polygons whose LARGER bbox side falls outside a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that length EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE COMPLEMENT OF AN EXACT MATCH at one bound, measured: on
        eight rows it kept seven, the one it dropped being the row
        whose larger side equalled the value exactly.
        """
        return self._extent("max", bounds, negate=True)

    def without_bbox_min(self, *bounds):
        """The polygons whose SMALLER bbox side falls outside a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that length EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE COMPLEMENT OF AN EXACT MATCH at one bound, measured beside
        its ``max`` twin on the same rows: the two drop different rows
        and keep six and seven of eight.
        """
        return self._extent("min", bounds, negate=True)

    def without_bbox_width(self, *bounds):
        """The polygons whose X extent falls outside a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that width EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE COMPLEMENT OF AN EXACT MATCH on the X extent, measured. It
        differs from its ``bbox_min`` twin on exactly the rows that are
        wider than they are tall, which is what tells the two metrics
        apart at all.
        """
        return self._extent("width", bounds, negate=True)

    # ------------------------------------- the ratio and shape filters

    def _ratio(self, which, bounds, negate=False):
        """The rows a RATIO filter's closed window keeps.

        Parameters
        ----------
        which : {"area", "aspect", "relative_height"}
            Which ratio to measure.
        bounds : tuple
            One value -- the exact form -- or two, with ``None`` for
            an open bound. Dimensionless.
        negate : bool, optional
            Select the rows the window rejects.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        NO CONVERSION AGAINST ``dbu``, because a ratio has no unit. It
        is the one thing this sibling of :meth:`_extent` does not do,
        and the reason it is a second helper rather than a fourth
        metric on the first.

        BOTH ENDS CLOSE, at either arity. The reference's one-value
        spelling is ``(v, true, v, true)`` and its two-value spelling
        defaults ``min_included`` and ``max_included`` to true as
        well, so the ``exact`` flag :func:`window_bounds` returns says
        nothing here and is deliberately dropped.
        """

        self._require_kind("polygon")
        raise unanswered(("without_" if negate else "with_")
                         + {"area": "area_ratio", "aspect": "bbox_aspect_ratio"}.get(which, which))

    def _shape(self, which, negate=False):
        """The rows a per-row SHAPE predicate keeps.

        Parameters
        ----------
        which : {"box", "square", "rectilinear"}
            Which predicate to apply.
        negate : bool, optional
            Select the rows it rejects.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the predicate is not one
            of the three. A guard RAISES.

        Notes
        -----
        THE THIRD CARRIER, beside :meth:`_extent`'s window and
        :meth:`_ratio`'s. A shape predicate has no bound at all: it
        answers per row from the vertices alone, so six public
        commands are one boolean each and no window.
        """

        self._require_kind("polygon")
        self._rows_receiver("shape")
        raise unanswered(("non_" if negate else "")
                         + {"box": "rectangles", "square": "squares"}.get(which, which))

    def with_area_ratio(self, *bounds):
        """The polygons whose BBOX-OVER-AREA ratio falls in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that ratio EXACTLY; two are
            ``(min, max)``, BOTH INCLUSIVE, with ``None`` for an open
            bound. Dimensionless.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.

        Notes
        -----
        THE BOX'S AREA OVER THE POLYGON'S, and never the other way
        round: a rectangle reads 1, an L reads 1.5625, a triangle
        reads 2 and a 32-sided circle reads about 1.28, so a bigger
        number means a WORSE fit -- measured on the reference, which
        is also where the decks' circle test comes from.

        AN EMPTY POLYGON READS ZERO, by the reference's own
        definition, and not by a division it never performs.

        EXACT, NOT DOUBLE. The measurement is a fraction of integers
        and the bound is read from its printed digits, so the
        comparison is a cross-multiplication; the reference divides in
        double and allows a 1e-10 slack, which can only differ on a
        row whose ratio is that close to a bound without equalling it.
        """
        return self._ratio("area", bounds)

    def without_area_ratio(self, *bounds):
        """The polygons whose bbox-over-area ratio falls OUTSIDE it.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that ratio EXACTLY; two are
            ``(min, max)``, both inclusive, with ``None`` for an open
            bound.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.

        Notes
        -----
        THE PLAIN COMPLEMENT of :meth:`with_area_ratio` on the same
        rows, at either arity -- the ``without_*`` shape every filter
        in this module already carries.
        """
        return self._ratio("area", bounds, negate=True)

    def area_ratio(self, *bounds):
        """The deck spelling of :meth:`with_area_ratio`.

        Parameters
        ----------
        *bounds : int or float or None
            As :meth:`with_area_ratio`.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        THE DECKS CALL IT BARE. Both ported ``get_circle`` helpers
        spell it ``polygon_check.area_ratio(1.270, 1.276)``, which is
        the same alias ``area`` already carries for ``with_area`` --
        so the name follows the port rather than adding a second
        convention beside it.
        """
        return self.with_area_ratio(*bounds)

    def with_bbox_aspect_ratio(self, *bounds):
        """The polygons whose bbox LONGER-OVER-SHORTER side is in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that ratio EXACTLY; two are
            ``(min, max)``, BOTH INCLUSIVE, with ``None`` for an open
            bound. Dimensionless.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.

        Notes
        -----
        LARGER OVER SMALLER, NOT WIDTH OVER HEIGHT, measured: a
        2000 x 1000 row and a 1000 x 2000 row both read 2.0, which
        they could not if the metric were signed by axis. The
        reference's ``with_relative_height`` is the axis-ordered one
        and is a different command.

        A BOX UNDER ONE DBU ON ITS SHORTER SIDE READS ZERO. The
        reference guards its division with ``if (d < 1) return
        false``, so a degenerate row does not read infinity and does
        not pass ``(1, 1)``.
        """
        return self._ratio("aspect", bounds)

    def without_bbox_aspect_ratio(self, *bounds):
        """The polygons whose bbox aspect ratio falls OUTSIDE a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that ratio EXACTLY; two are
            ``(min, max)``, both inclusive, with ``None`` for an open
            bound.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.

        Notes
        -----
        THE PLAIN COMPLEMENT of :meth:`with_bbox_aspect_ratio`, which
        means a degenerate row -- whose ratio the reference reports as
        zero -- is KEPT by ``without_bbox_aspect_ratio(1, 1)``.
        """
        return self._ratio("aspect", bounds, negate=True)

    def bbox_aspect_ratio(self, *bounds):
        """The deck spelling of :meth:`with_bbox_aspect_ratio`.

        Parameters
        ----------
        *bounds : int or float or None
            As :meth:`with_bbox_aspect_ratio`.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        BOTH PORTED ``get_circle`` HELPERS AND BOTH ``get_octagon``
        HELPERS spell it ``polygon_check.bbox_aspect_ratio(1, 1)``,
        so the alias exists for the same reason ``area_ratio`` does.
        """
        return self.with_bbox_aspect_ratio(*bounds)

    def with_relative_height(self, *bounds):
        """The polygons whose bbox HEIGHT-OVER-WIDTH ratio is in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that ratio EXACTLY; two are
            ``(min, max)``, BOTH INCLUSIVE, with ``None`` for an open
            bound. Dimensionless.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.

        Notes
        -----
        HEIGHT OVER WIDTH, AXIS-ORDERED AND NOT ISOTROPIC: a tall bar
        reads above 1, a wide one below it, a square exactly 1 -- the
        reference's "tallness", and the one thing separating this from
        :meth:`with_bbox_aspect_ratio`, whose 2000 x 1000 and
        1000 x 2000 rows both read 2.0 where here they read 0.5 and
        2.0.

        A BOX UNDER ONE DBU WIDE READS ZERO. The reference guards the
        division with ``if (d < 1) return false``, exactly as it does
        for the aspect ratio, so a degenerate row reads 0 rather than
        infinity and passes only a window that holds 0.
        """
        return self._ratio("relative_height", bounds)

    def without_relative_height(self, *bounds):
        """The polygons whose height-over-width ratio is OUTSIDE it.

        Parameters
        ----------
        *bounds : int or float or None
            As :meth:`with_relative_height`.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        THE PLAIN COMPLEMENT, both ends of the window still closed --
        the ratio family's convention, kept apart from the length
        filters' half-open one on purpose.
        """
        return self._ratio("relative_height", bounds, negate=True)

    def with_bbox_height(self, *bounds):
        """The polygons whose Y extent falls in a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that height EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE Y EXTENT, THE MISSING TWIN of :meth:`with_bbox_width`. The
        window is the same half-open one -- ``min <= v < max``, the
        maximum EXCLUSIVE -- because it is the same length window, and
        only the axis differs.
        """
        return self._extent("height", bounds)

    def without_bbox_height(self, *bounds):
        """The polygons whose Y extent falls outside a window.

        Parameters
        ----------
        *bounds : int or float or None
            One value rejects that height EXACTLY; two are
            ``(min, max)`` with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against.

        Notes
        -----
        THE COMPLEMENT OF AN EXACT MATCH on the Y extent, the same
        shape its ``width`` twin carries.
        """
        return self._extent("height", bounds, negate=True)

    def without_holes(self, *bounds):
        """The polygons whose outline encloses NO holes.

        Parameters
        ----------
        *bounds : int
            Nothing for "none at all"; one value for any count but
            that one; two for the complement of ``(min, max)`` with
            ``None`` for an open bound. Holes are a COUNT, so nothing
            is converted.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither
            nothing, one bound nor two.

        Notes
        -----
        IT KEEPS EVERY ROW OF ANYTHING READ FROM A FILE, and that is
        the reference's answer as much as ours -- the mirror of the
        fact recorded on :meth:`with_holes`. Neither GDS nor OASIS has
        a hole record, so a ring with a hole arrives as ONE outline
        with a cut stitched to the inner boundary and the count reads
        zero on both engines.

        THE BARE FORM IS THE COMPLEMENT OF THE BARE ``with_holes``,
        which is "at least one" -- so this is "exactly none" and not
        "not exactly one".
        """

        self._require_kind("polygon")
        self._rows_receiver("holes")
        raise unanswered("without_holes")

    def squares(self):
        """The polygons that are four-point axis-parallel SQUARES.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons.

        Notes
        -----
        THE RECTANGLE TEST WITH ONE EQUALITY. The reference's filter
        takes an ``is_square`` flag rather than being a second
        predicate: four points, axis-parallel, and the two bbox sides
        equal.

        THE ORCHESTRATOR NEEDS THIS AND ITS COMPLEMENT TOGETHER. The
        IHP deck splits its contact layer into ``cont_sq`` and
        ``contbar`` with ``squares`` and ``non_squares``, and every
        rule of two tables reads one of the halves.
        """
        return self._shape("square")

    def non_squares(self):
        """The polygons that are NOT four-point axis-parallel squares.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons.

        Notes
        -----
        THE COMPLEMENT OF :meth:`squares` ON THE SAME ROWS, so the two
        partition the layer exactly -- which is what the deck's
        contact split relies on.
        """
        return self._shape("square", negate=True)

    def rectangles(self):
        """The polygons that ARE four-point axis-parallel rectangles.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons.

        Notes
        -----
        THE COMPLEMENT OF :meth:`non_rectangles`, which was written
        first because the decks called it first. Both run the one
        predicate ``row_is_box``, so the pair cannot drift.
        """
        return self._shape("box")

    def rectilinear(self):
        """The polygons whose every edge is axis-parallel.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons.

        Notes
        -----
        WEAKER THAN :meth:`rectangles` AND NOT A SUPERSET BY ACCIDENT.
        An L, a staircase and a rectilinear donut all pass here and
        none of them is a box; a diagonal of one dbu fails.

        THE CLOSING EDGE IS TESTED. The reference walks from the last
        vertex back into the first, so a ring whose only sloped side
        is the implicit one is still rejected.
        """
        return self._shape("rectilinear")

    def non_rectilinear(self):
        """The polygons carrying at least one sloped edge.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            If this layer is not polygons.

        Notes
        -----
        THE COMPLEMENT OF :meth:`rectilinear` on the same rows.
        """
        return self._shape("rectilinear", negate=True)

    # ------------------------------- the three relations moved in

    def covering(self, other, *counts):
        """The polygons that wholly cover rows of another layer.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``. Never a
            number -- the count is a separate positional.
        *counts : int
            Nothing for the un-counted form; one ``N`` for
            ``count >= N``; two for the closed window
            ``N_min <= count <= N_max``.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass, in this
            layer's own row order, owning no geometry.

        Raises
        ------
        TypeError
            If either layer is not polygons, or a count is not a plain
            integer, or more than two counts were given.
        ValueError
            If a count is below one -- the guard RAISES, never clamps.
        OverflowError
            If a coordinate leaves the ``+-2**29`` window the relation's
            integer products are proven inside.

        Notes
        -----
        ``a.covering(b)`` KEEPS ``a`` WHEN IT ENCLOSES ``b``: every
        point of the argument row lies inside or on the receiver row,
        and the two share non-zero AREA. Two consequences that are
        measured rather than documented anywhere, and both load-bearing:
        a COINCIDENT edge counts, so a slab flush inside a wider box is
        covered; and TOUCH-ONLY does not, so this is neither the dual of
        ``b.inside(a)`` nor anything derivable from ``not_interacting``.

        NOTHING IS MERGED, on either operand or on the output. Two
        abutting argument rows count as TWO and two overlapping receiver
        rows are BOTH emitted. What does collapse is byte-identical
        rows -- on the argument side before counting, on the output side
        after selecting -- and a row is never its own partner.

        NOTHING IS MATERIALISED: the relation reads both vertex streams
        and the answer is row POSITIONS, which ``select`` turns into a
        reference.

        AN EDGE RECEIVER IS REFUSED, and that is the reference's own
        rule rather than a gap: ``edges.covering(region)`` answers
        *"Requires input of the same kind"* and ``edges.covering(edges)``
        *"Requires a polygon layer"*. Covering is an AREA relation and
        an edge has none. No shipped PDK deck -- ported or
        original -- calls it on one.
        """
        return self._covering(other, counts, False, "covering")

    def _covering(self, other, counts, negate, where):
        """``covering`` and ``not_covering``, one route decision.

        Parameters
        ----------
        other : Layer
            The argument layer.
        counts : tuple
            The window positionals as given.
        negate : bool
            Select what the window (veto included) rejects.
        where : str
            The command's name.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass.

        Notes
        -----
        THE DEEP ROUTE exactly as the meet family's
        (:func:`_relation_routes_deep`): a self-covering rides it under
        merged semantics, where a polygon covers itself; two raw operands
        over one owner keep the flat route and its identity drop.
        """

        raise unanswered(where)

    def inside(self, other):
        """The polygon or edge rows lying wholly inside another layer.

        Parameters
        ----------
        other : Layer
            A polygon layer; an edge receiver also accepts an edge layer.
            References are accepted. The argument is merged before the test.

        Returns
        -------
        Layer
            Selected polygon or edge rows. Hierarchical polygon results
            retain stored rows when their copies agree; otherwise they
            contain the passing copies.

        Raises
        ------
        TypeError
            For unsupported layer kinds: a polygon receiver requires
            polygons; an edge receiver accepts polygons or edges.

        Notes
        -----
        ``a.inside(b)`` KEEPS ``a`` WHEN ``b`` CONTAINS IT: every point
        of the receiver row lies inside or ON the argument's region.
        TOUCHING IS ALLOWED -- a row flush with the argument's outline,
        or equal to it, is inside -- which is why this is NOT the dual
        of ``b.covering(a)``: ``covering`` excludes a touch, and the two
        answer differently on the same pair. Measured, both ways.

        THE ARGUMENT IS MERGED AND THE RECEIVER IS NOT. Two abutting
        argument rows are ONE container, so a row spanning the join is
        selected though no single stored row holds it; two overlapping
        receiver rows are each answered alone. Byte-identical receiver
        rows collapse on the way out. All three are measured against the
        reference. Hierarchical polygon inputs are supported by the
        native containment route.

        A CHAINED RECEIVER IS THE KNOWN DIVERGENCE. The reference also
        merges a DERIVED layer when the next command consumes it, so
        ``a.inside(b).inside(c)`` asks its question of a union there and
        of the selected rows here. That reaches every command whose
        result feeds another, so it is recorded rather than decided in
        this one.

        A flat selection returns row positions as a reference. A
        hierarchical selection may materialise passing copies when
        placements of a stored row have different containment results.

        AN EDGE RECEIVER ASKS A DIFFERENT QUESTION and gets its own
        machine. Against a REGION it is "no part of the edge lies
        strictly outside", so an edge lying ON the outline is inside --
        and, measured, ``outside`` at the same time, because it has no
        part strictly inside either. Against EDGES it is "lies on one
        MERGED argument edge": abutting argument edges of one direction
        cover together, of opposite directions not (measured).
        """

        raise unanswered("inside")

    def in_(self, other):
        """The polygons whose ring is one of another layer's values.

        Parameters
        ----------
        other : Layer
            The argument layer: ``polygon`` or ``polygon_ref``. Its
            VALUES decide; which object or which registry id they live
            in does not.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass, in this
            layer's own row order, owning no geometry.

        Raises
        ------
        TypeError
            If either layer is not polygons.

        Notes
        -----
        SPELT ``in_`` BECAUSE ``in`` IS A KEYWORD. The trailing
        underscore is the only thing about the name that is ours; the
        semantics are the reference's, measured.

        ``a.in_(b)`` KEEPS ``a`` WHEN ITS RING APPEARS AMONG ``b``'S,
        vertex for vertex, up to which vertex the ring is written from.
        Four consequences, each measured against the reference and none
        of them derivable from the others: it is RING identity and not
        REGION identity, so a donut cut on the other side of its hole is
        a DIFFERENT value even though it covers the same area; it is the
        FULL ring and not the box, so two rows sharing a box are still
        told apart; and a rolled ring -- the same box written from a
        different start vertex, which is what a ``RECTANGLE`` record and
        a ``POLYGON`` record of one box give -- IS the same value.

        NOTHING IS MERGED and nothing is spatial. Overlap plays no part
        at all: two overlapping receiver rows are two values and each
        stands or falls alone, and a receiver row that overlaps an
        argument row without EQUALLING it is dropped.

        MULTIPLICITY FOLLOWS THE RECEIVER. Three copies of a value the
        argument holds once give three rows; one copy of a value the
        argument holds twice gives one. Nothing collapses on either
        side, which is the difference between this and ``covering``.

        DBU NEVER ENTERS -- there is no rule value to convert, and both
        operands are compared at whatever width the run reads them at.

        NOTHING IS MATERIALISED: the comparison streams both owners'
        vertices and the answer is row POSITIONS, so an empty layer
        takes the ordinary path and yields an empty reference rather
        than meeting an early return or a raise.

        ON AN EDGE RECEIVER THE VALUE IS THE ORDERED 4-TUPLE, and the
        ordering is measured: the reference does NOT match an edge
        against its own reversal, though the two describe one segment.
        A rotation is not a reversal, and only the first is normalised
        away. An edge receiver also refuses a Region argument, as the
        reference does.
        """

        raise unanswered("in_")

    # ------------------------------------------ the per-edge scalar filters

    def _corner_angle_filter(self, args, negate):
        """The CORNERS an angle window keeps, as edge pairs.

        Parameters
        ----------
        args : tuple
            One angle -- the reference's own ``[a, a + 1e-4)`` sliver --
            or two, ``(amin, amax)``, HALF-OPEN. Degrees, in the corner
            convention below.
        negate : bool
            The ``without_angle`` configuration.

        Returns
        -------
        Layer
            An owning ``edge_pair`` layer: per matching corner the
            INCOMING edge first and the OUTGOING one second, neither
            truncated, no pair symmetric.

        Raises
        ------
        TypeError
            For an arity the reference does not have, or for
            ``absolute``, ``ortho``, ``diagonal`` or ``diagonal_only``
            -- every one of which the reference refuses on a polygon
            receiver in as many words.

        Notes
        -----
        THE ANGLE IS THE CORNER'S, NOT AN EDGE'S, and the two
        receivers of this command measure different things. Here the
        angle is the one between the incoming edge REVERSED and the
        outgoing edge: 180 degrees is a straight continuation, a
        right-angle CONVEX corner of a clockwise outline is 90 and a
        concave one is 270, and the window runs over the whole circle
        rather than over ``[-90, 90)``. So ``with_angle(0, 87)`` on
        polygons is the acute-corner rule three PDK decks write, and
        ``with_angle(0, 87)`` on that layer's edges is a different
        question with a different answer.

        THE REFERENCE STILL HAS IT, deprecated in the DRC prose and
        live in the code: KLayout 0.30.9's ``_drc_layer.rb`` accepts a
        ``RBA::Region`` receiver and routes it to
        ``Region#with_angle``, which is ``Region::angle_check`` and
        returns ``EdgePairs``. Measured against it on a corpus of known
        corners; ``corners`` is the modern spelling of the same test
        and returns MARKERS, so it is not a drop-in replacement for a
        deck that reports the two edges.

        ONE ARGUMENT IS THE REFERENCE'S SLIVER, not an exact match:
        ``angle_check1`` answers ``with_angle(a)`` as the window
        ``[a, a + 1e-4)``. That is the one place this command differs
        in kind from every other ``with_*`` filter in the group, and it
        is the reference's arithmetic rather than a reading of it.

        THE RECEIVER IS MERGED FIRST, through the split-ring form: the
        reference iterates ``begin_merged()`` and walks the hull and
        each hole in turn, and a merge CHANGES THE VERTEX SET -- it
        drops collinear joints and creates vertices where shapes cross.
        Measured on the oracle layout: a rectangle with a redundant
        mid-edge vertex has four corners after the merge and five
        before, and the reference answers four.

        ``absolute`` IS REFUSED, not ignored. The reference raises
        *"'absolute' keyword is only available for edge or edge pair
        layers"* for a Region, and so do the three family words.

        A COLLINEAR JOINT IS NOT A CORNER, IN EITHER HALF. The
        reference's polygons are compressed on assignment and its merge
        is one more assignment, so a vertex whose two edges are
        collinear -- a straight joint at 180 degrees, or a hairpin at 0
        where a zero-width spike folds back -- never reaches its
        ``angle_check`` at all. This engine's merge keeps the joint
        where two rings met along a line (a seam, the foot of a hole's
        cut line) and keeps a lone ring's spike as drawn, so those rows
        are dropped here instead: measured on the oracle layout, two
        abutting boxes have four corners in the reference and would
        have six with their seam joints, and a plate with a hole has
        eight and not nine. They are removed from ``without_angle`` as
        well, because the reference's complement is over the corners it
        has, and it has none of these.
        """
        raise unanswered("without_angle" if negate else "with_angle")

    def _length_filter(self, bounds, negate, both):
        """The rows a length window or an exact length keeps.

        Parameters
        ----------
        bounds : tuple
            One value -- the EXACT form -- or two, with ``None`` for an
            open bound. Microns. A trailing bare word ``"both"`` is the
            reference's spelling of the option below.
        negate : bool
            The ``without_length`` configuration.
        both : bool
            The edge-PAIR option: both edges must pass, not one.

        Returns
        -------
        Layer
            An ``"edge_ref"`` over the rows that pass, or an
            ``"edge_pair_ref"`` for an edge-pair receiver.

        Raises
        ------
        TypeError
            If the receiver holds neither edges nor edge pairs, or if
            ``both`` was asked of an EDGE receiver. The reference
            refuses that the same way -- *"'both' keyword only
            available for edge pair layers"* -- and every one of the
            eleven deck sites that writes it writes it on a ``width``
            result, which is edge pairs.

        Notes
        -----
        ONE CONVERSION PER BOUND, IN EXACT ARITHMETIC, and the
        comparison is then of SQUARES: the window is monotone under
        squaring because both sides are lengths, so no root is taken
        and the irrational length of a sloped edge is never formed.

        THE PAIR ARM IS THE SAME PREDICATE TWICE. Each edge of a pair
        is put through the edge form's own mask and the two verdicts
        are joined -- OR by default, AND under ``both`` -- which is the
        reference's ``one_must_match`` flag (dbEdgePairFilters.cc),
        measured on 0.30.9 and pinned in ``data/with_length``. A pair
        is not routed: a check's answer is flat by construction.
        """

        where = "without_length" if negate else "with_length"
        _both_word(bounds, both)
        raise unanswered(where)

    def with_angle(self, *args):
        """The edges at a given angle, or inside an angle window.

        Parameters
        ----------
        *args : float or str or bool
            One angle in degrees for the EXACT form; two for the
            half-open window ``[min, max)``; an angle and ``absolute``
            (or ``True``) to compare the angle's MAGNITUDE. A single
            ``"ortho"``, ``"diagonal"`` or ``"diagonal_only"`` names a
            family instead.

        Returns
        -------
        Layer
            An ``"edge_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            For a receiver that is not edges, or a wrong arity.
        ValueError
            For an angle outside ``[-90, 90]`` or an unknown word.
        NotImplementedError
            For an EXACT match against an angle with no rational
            tangent -- the ruling ``corners`` already made.

        Notes
        -----
        THE RANGE IS ``[-90, 90)`` because the edge is measured WITHOUT
        its direction: a vertical edge reads ``+90`` whichever way it
        was written and ``-90`` is a value no edge takes, which is why
        ``with_angle(-90)`` is empty and ``with_angle(-90, 90)`` keeps
        every non-vertical row.

        A SINGLE BOUND IS AN EXACT MATCH, not a window -- measured, and
        the same split every polygon filter makes:
        ``with_angle(0)`` keeps the horizontal rows while
        ``with_angle(0, 0)`` keeps none.

        A ZERO-LENGTH EDGE IS KEPT BY NOTHING, here or in
        ``without_angle``. It satisfies every angle equality at once,
        which is not an answer, and the reference drops it from both
        halves.

        A POLYGON RECEIVER ASKS A DIFFERENT QUESTION and gets a
        different answer kind -- see :meth:`_corner_angle_filter`. The
        reference dispatches on the receiver here too, and its polygon
        form is the CORNER filter that returns edge pairs.
        """
        raise unanswered("with_angle")

    def without_angle(self, *args):
        """The edges NOT at a given angle, or outside an angle window.

        Parameters
        ----------
        *args : float or str or bool
            The same spellings :meth:`with_angle` takes.

        Returns
        -------
        Layer
            An ``"edge_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            For a receiver that is not edges, or a wrong arity.
        ValueError
            For an angle outside ``[-90, 90]`` or an unknown word.

        Notes
        -----
        THE COMPLEMENT OVER LIVE ROWS, NOT OVER ALL OF THEM. A
        degenerate edge is in neither this nor ``with_angle``, so the
        two do not partition the layer -- measured on a ring with a
        repeated vertex, where four raw edges give one and two.

        THIS IS THE GROUP'S LARGEST COMMAND BY USE: 406 deck sites, and
        401 of them are the one chain
        ``.without_angle(0).without_angle(45).without_angle(90)`` that
        asks whether anything is off a multiple of 45 degrees.

        A POLYGON RECEIVER IS THE CORNER FILTER'S COMPLEMENT, over
        every corner rather than over the live ones -- see
        :meth:`_corner_angle_filter`.
        """
        raise unanswered("without_angle")

    def with_length(self, *bounds, both=False):
        """The edges -- or the edge pairs -- whose length falls in a window.

        Parameters
        ----------
        *bounds : float or None
            One value -- the EXACT length -- or two, ``(min, max)``,
            with ``None`` for an open bound. Microns. On an edge-pair
            receiver a trailing ``davinci.both`` (the bare word
            ``"both"``) is the reference's spelling of the option
            below.
        both : bool, optional
            EDGE PAIRS ONLY: keep a pair only when BOTH of its edges
            fall in the window. By default one edge is enough.

        Returns
        -------
        Layer
            An ``"edge_ref"`` over the rows that pass, or an
            ``"edge_pair_ref"`` on an edge-pair receiver.

        Raises
        ------
        TypeError
            For a receiver that is neither edges nor edge pairs, a
            wrong arity, or ``both`` on an edge receiver.
        ValueError
            For a negative bound. A length is not negative; the
            reference answers such a call with an empty layer, which is
            recorded rather than reproduced.

        Notes
        -----
        HALF-OPEN, ``min <= length < max``, measured at the tie: a bar
        exactly 0.5 um wide is kept by ``with_length(0.5, nil)`` and
        dropped by ``with_length(nil, 0.5)``, and ``with_length(0.499,
        0.5)`` keeps the 0.499 bar instead.

        ON A PAIR, ``both`` IS A CONNECTIVE, NOT A SECOND WINDOW: the
        same test runs on each edge and the pair is kept when either
        passes, or when both do. That is what the eleven GF180
        end-of-line rules ask with ``metal.width(0.341).with_length(
        0.28, None, both=True)`` -- a narrow line whose two facing
        edges are BOTH at least 0.28 um long. Confirmed against the
        reference's DRC guide and source, and measured on 0.30.9: over
        hand-built pairs of lengths (10, 3), (3, 3), (10, 10),
        ``with_length(3, 4)`` keeps the first two and its ``both`` form
        keeps only the second.

        A POINT EDGE OF A PAIR IS MEASURED AT ZERO, where the edge form
        drops a degenerate row -- both measured against the reference.
        """
        return self._length_filter(bounds, False, both)

    def without_length(self, *bounds, both=False):
        """The edges -- or the edge pairs -- whose length falls OUTSIDE a window.

        Parameters
        ----------
        *bounds : float or None
            The same spellings :meth:`with_length` takes.
        both : bool, optional
            EDGE PAIRS ONLY: keep a pair only when BOTH of its edges
            are outside the window. By default one outside edge is
            enough.

        Returns
        -------
        Layer
            An ``"edge_ref"`` over the rows that pass, or an
            ``"edge_pair_ref"`` on an edge-pair receiver.

        Raises
        ------
        TypeError
            For a receiver that is neither edges nor edge pairs, a
            wrong arity, or ``both`` on an edge receiver.
        ValueError
            For a negative bound.

        Notes
        -----
        THE COMPLEMENT OVER LIVE ROWS -- see :meth:`without_angle` for
        why that is not the same as the complement over all of them.

        ON A PAIR THE INVERSION IS PER EDGE, and the connective comes
        after it: ``without_length(v)`` keeps every pair with at least
        one edge outside the window and ``without_length(v, both)`` the
        pairs whose two edges are both outside. So the complement of
        ``with_length(v)`` on pairs is ``without_length(v, both)``, not
        ``without_length(v)`` -- the reference's guide says the same
        under ``without_angle``, and 0.30.9 measures it: over pairs of
        lengths (10, 3), (3, 3), (10, 10), ``without_length(3, 4)``
        keeps the first and the third and its ``both`` form only the
        third.
        """
        return self._length_filter(bounds, True, both)

    def with_distance(self, *bounds):
        """The edge pairs whose edge-to-edge distance is in a window.

        Parameters
        ----------
        *bounds : float or None
            One value -- the EXACT rounded distance -- or two,
            ``(min, max)``, with ``None`` for an open bound. Microns.

        Returns
        -------
        Layer
            An ``"edge_pair_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            For a receiver that is not edge pairs, or a wrong arity.
        ValueError
            For a negative bound. A distance is not negative; the
            reference converts such a bound into an unsigned huge one,
            which is recorded rather than reproduced.

        Notes
        -----
        THE DISTANCE IS THE REFERENCE'S ``EdgePair::distance``: zero
        when the edges share a point, otherwise the smallest distance
        between any point of one edge and the other, ROUNDED half up
        -- for a check's own pairs that is the distance the check
        measured. The window is half-open, ``min <= d < max``, and the
        exact form is the reference's own ``[v, v + 1)``, so "exactly
        v" means "rounds to v".
        """
        return self._pair_distance(bounds, False)

    def without_distance(self, *bounds):
        """The edge pairs whose edge-to-edge distance is OUTSIDE it.

        Parameters
        ----------
        *bounds : float or None
            The same spellings :meth:`with_distance` takes.

        Returns
        -------
        Layer
            An ``"edge_pair_ref"`` over the rows that pass.

        Notes
        -----
        THE PLAIN COMPLEMENT. Unlike the length and angle filters
        there is no per-edge inversion and no liveness rule here --
        the reference inverts the whole pair's verdict, so this half
        keeps exactly the pairs the ``with_`` half drops.
        """
        return self._pair_distance(bounds, True)

    def _pair_distance(self, bounds, negate):
        """The rows a pair-distance window keeps, converted and run.

        Parameters
        ----------
        bounds : tuple
            One value or two, microns.
        negate : bool
            The ``without_distance`` configuration.

        Returns
        -------
        Layer
            An ``"edge_pair_ref"`` over the rows that pass.
        """

        where = "without_distance" if negate else "with_distance"
        self._require_kind("edge_pair")
        raise unanswered(where)

    def with_internal_angle(self, *bounds):
        """The edge pairs whose edges enclose an angle in a window.

        Parameters
        ----------
        *bounds : int or float
            One value -- the EXACT angle -- or two, ``(min, max)``.
            Degrees, between 0 (parallel or anti-parallel edges) and
            90 (perpendicular ones).

        Returns
        -------
        Layer
            An ``"edge_pair_ref"`` over the rows that pass.

        Raises
        ------
        TypeError
            For a receiver that is not edge pairs, a wrong arity, or
            an open (``None``) bound -- the reference's two-bound form
            takes numbers only.
        NotImplementedError
            For an exact match against an angle strictly between the
            eighth-turns with no rational tangent -- the same stance
            ``with_angle`` takes, where the reference rounds a rotated
            vector and this package will not.

        Notes
        -----
        THE ANGLE IS ENCLOSED, NOT MEASURED FROM AN AXIS: each pair's
        two directions are normalised the reference's way -- flip one
        until their scalar product is non-negative -- and the angle
        between them is then in ``[0, 90]``, with 0 for parallel and
        anti-parallel edges alike. A width check's facing edges read
        0; a corner's read 90. The window is half-open,
        ``min <= angle < max``; the exact form matches exactly.

        A PAIR WITH A POINT EDGE IS THE REFERENCE'S QUIRK, mirrored
        and pinned: the exact form keeps it AT ANY VALUE and the
        window form never does, because a zero vector sits on every
        ray and inside no window in the reference's sign tests.
        """
        return self._pair_internal_angle(bounds, False)

    def without_internal_angle(self, *bounds):
        """The edge pairs whose enclosed angle is OUTSIDE a window.

        Parameters
        ----------
        *bounds : int or float
            The same spellings :meth:`with_internal_angle` takes.

        Returns
        -------
        Layer
            An ``"edge_pair_ref"`` over the rows that pass.

        Notes
        -----
        THE PLAIN COMPLEMENT of the ``with_`` half, quirk included:
        the pairs it keeps at any exact value this half never keeps,
        and the window form keeps every pair with a point edge.
        """
        return self._pair_internal_angle(bounds, True)

    def _pair_internal_angle(self, bounds, negate):
        """The rows an internal-angle filter keeps, checked and run.

        Parameters
        ----------
        bounds : tuple
            One value or two, degrees.
        negate : bool
            The ``without_internal_angle`` configuration.

        Returns
        -------
        Layer
            An ``"edge_pair_ref"`` over the rows that pass.
        """

        where = ("without_internal_angle" if negate
                 else "with_internal_angle")
        self._require_kind("edge_pair")
        if not 1 <= len(bounds) <= 2:
            raise TypeError(f"{where} takes one exact angle or a "
                            f"(min, max) window -- got {len(bounds)} "
                            f"arguments")
        raise unanswered(where)

    # -------------------------------------------------------------- labels

    def texts(self, *args):
        """The labels matching a string, as labels or as boxes.

        Parameters
        ----------
        *args
            A pattern -- a bare ``str``, which the reference reads as a
            GLOB, or ``davinci.text("x")`` for a literal and
            ``davinci.pattern("x*")`` to say glob out loud -- and at
            most one output mode, ``davinci.as_boxes``. With no pattern
            every label matches.

        Returns
        -------
        Layer
            A ``"text_ref"`` over the labels that matched, or a
            ``"polygon"`` layer of 2x2 dbu boxes under ``as_boxes``.

        Raises
        ------
        TypeError
            For a receiver that is not labels, an unknown argument, or a
            second pattern or mode.
        NotImplementedError
            For ``as_dots``: the point-edge form has no deck site, and a
            generated edge layer takes its polygon owner from its
            source, which a label layer has not got.

        Notes
        -----
        A BARE STRING IS A GLOB, as it is in the reference:
        ``_texts_impl`` sets ``as_pattern = true`` for one and selects
        through ``with_match``. For the deck's own
        ``text_drw.texts("isolbox", davinci.as_boxes)`` that is the same
        answer as an exact match; for a label with a ``*`` in its own
        name it is not, so the two spellings are kept apart rather than
        collapsed. The glob alphabet is Python's ``fnmatch`` -- ``*``,
        ``?`` and ``[...]``; the reference's ``tl::GlobPattern`` also
        reads ``{a,b}`` alternation, which nothing in the three decks
        writes and which is REFUSED by name here rather than silently
        matched as literal braces.

        THE BOX IS 2x2 DATABASE UNITS, centred on the label's own point.
        ``Texts#polygons`` defaults its enlargement to 1 dbu
        (gsiDeclDbTexts.cc:813) and grows the label's degenerate box by
        it on all four sides (dbAsIfFlatTexts.cc:259-262). It is a DBU
        box and not a micron one, so it does not scale with the rule
        values around it -- it exists to be INTERACTED with, which is
        what all six fenced IHP rules do with it.
        """

        self._require_kind("text")
        want, glob, mode = _text_args(args, "texts")
        labels._label_rows(self, want, glob, discard=True)
        raise unanswered("texts")

    def texts_not(self, *args):
        """The labels NOT matching a string, as labels or as boxes.

        Parameters
        ----------
        *args
            Exactly :meth:`texts`' spellings: a pattern -- a bare
            ``str`` read as a GLOB, ``davinci.text("x")`` for a
            literal, ``davinci.pattern("x*")`` -- and at most one
            output mode, ``davinci.as_boxes``. With no pattern every
            label matches, so the bare call selects NOTHING.

        Returns
        -------
        Layer
            A ``"text_ref"`` over the labels that did NOT match, or a
            polygon layer of markers under ``as_boxes``.

        Raises
        ------
        TypeError
            As :meth:`texts` -- same receiver rule, same argument
            grammar, one shared parse so the two cannot drift.
        NotImplementedError
            For ``as_dots``, undelivered on both spellings for the
            same measured reason.

        Notes
        -----
        THE COMPLEMENT OVER THE RECEIVER'S ROWS -- the reference's
        ``_texts_impl(true, ...)`` is ``texts`` with the verdict
        inverted, and so is this.
        """

        self._require_kind("text")
        want, glob, mode = _text_args(args, "texts_not")
        labels._label_rows(self, want, glob, discard=True)
        raise unanswered("texts_not")
