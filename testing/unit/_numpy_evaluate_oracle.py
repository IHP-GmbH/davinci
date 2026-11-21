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
"""`evaluate` and `selected_if`: the two commands that take a program.

THE PAIR IS ONE IDEA IN TWO HALVES. `evaluate` runs an expression for
its SIDE EFFECTS -- what `put` writes onto each row, what `skip`
removes -- and `selected_if` runs one for its VALUE, keeping the rows
it is true of. Both compile through :mod:`davinci.expressions` and
both hand it the same context, so a deck writes one language and gets
one set of answers.

THE MEASUREMENTS THE PROGRAM MAY REACH ARE LAZY. `shape.area` costs a
shoelace over every vertex and `shape.perimeter` costs a bracketed
integer square root over every edge; an expression that names neither
must pay for neither. So the context is handed a mapping that computes
a column the first time the program asks for it and never otherwise,
which is also what keeps the refusal message able to list what IS
available.

MICRONS, BECAUSE THE REFERENCE'S EXPRESSIONS ARE IN MICRONS. Its own
words: the expressions "receive the (merged) shapes in micrometer
units". Every measurement here is therefore an exact integer measured
in dbu and divided ONCE by the run's dbu -- never a float that
accumulated. That is why davinci answers 4.0 for a 2x2 um box where
the reference reads 3.9999999999999716 out of a GDS and 4.0 out of the
OASIS holding the same rings.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from davinci.expressions import Context, compile_expression
from davinci.props import Props

__all__ = ["PropertyCommandsMixin"]


class _Shape(Mapping):
    """The per-row measurements a program may name, computed on demand.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    """

    __slots__ = ("_layer", "_cache")

    # Every measurement, and how to get it. The value is a key into
    # :meth:`_compute`; the mapping's keys are what a refusal lists.
    KEYS = ("area", "perimeter", "holes", "bbox.width", "bbox.height")

    def __init__(self, layer):
        """Bind the receiver and start with nothing measured.

        Parameters
        ----------
        layer : davinci.layer.Layer
            The receiver.
        """
        self._layer = layer
        self._cache = {}

    def __getitem__(self, key):
        """One measurement, computed at most once.

        Parameters
        ----------
        key : str
            One of :data:`KEYS`.

        Returns
        -------
        numpy.ndarray
            One value per row.

        Raises
        ------
        KeyError
            For a name that is not one of :data:`KEYS` -- measured
            nothing, so the expression refuses it.
        """
        if key not in self.KEYS:
            raise KeyError(key)
        if key not in self._cache:
            self._cache[key] = self._compute(key)
        return self._cache[key]

    def __contains__(self, key):
        """Whether ``key`` names a measurement -- without measuring it.

        Parameters
        ----------
        key : str
            A dotted measurement name.

        Returns
        -------
        bool
            True for one of :data:`KEYS`. The mapping protocol's own
            answer would read the value, and so measure the whole layer
            to decide a name.
        """
        return key in self.KEYS

    def __iter__(self):
        """The available names.

        Returns
        -------
        iterator
            Over :data:`KEYS`.
        """
        return iter(self.KEYS)

    def __len__(self):
        """How many measurements exist.

        Returns
        -------
        int
            The count.
        """
        return len(self.KEYS)

    def _compute(self, key):
        """Measure one column, in microns where a micron applies.

        Parameters
        ----------
        key : str
            One of :data:`KEYS`.

        Returns
        -------
        numpy.ndarray
            float64, one per row; ``holes`` is a count and stays whole.

        Notes
        -----
        ONE C++ CALL over the receiver's host row columns
        (``_kernel.port_p4_measure``): each measurement is an exact integer
        in dbu, divided once by the run's dbu.
        """
        from davinci import _kernel

        return _kernel.port_p4_measure(self._layer, key)


class PropertyCommandsMixin:
    """`evaluate` and `selected_if`, and the context they share."""

    __slots__ = ()

    @property
    def props(self):
        """The user property columns this layer carries.

        Returns
        -------
        dict
            Property name to a list with one entry per row, ``None``
            where a row does not carry that name. Empty when nothing
            wrote a property.

        Notes
        -----
        CARRIER, NOT A COMMAND. The reference reads a property through
        an expression -- ``value('x')`` inside ``selected_if`` -- and
        that is the surface a deck uses. This is the plain read the
        engine and its tests need, in the same place and for the same
        reason as ``net_ids``.

        A COPY, ROW BY ROW. The store keeps columns; this hands back
        python lists, so a caller cannot reach in and change what a
        layer carries.
        """
        self._check()
        return {} if self._props is None else self._props.as_dict()

    def _program_context(self, expression, variables, where):
        """Compile one expression and build the context it runs in.

        Parameters
        ----------
        expression : str
            The program.
        variables : dict or None
            Names the caller passed in.
        where : str
            The command, for the refusals.

        Returns
        -------
        tuple
            ``(program, context)``.

        Raises
        ------
        TypeError
            If the receiver is not a polygon layer, or ``variables`` is
            not a mapping.
        """
        self._require_kind("polygon")
        if variables is not None and not isinstance(variables, dict):
            raise TypeError(f"{where} takes variables as a dict, got "
                            f"{type(variables).__name__}")
        program = compile_expression(expression)
        return program, Context(self.size, variables=variables,
                                props=self._props,
                                shape=_Shape(self))

    def evaluate(self, expression, variables=None, keep_properties=False):
        """Run an expression over every row for what it writes.

        Parameters
        ----------
        expression : str
            A program in the reference's expression notation. See
            :mod:`davinci.expressions` for exactly what is supported.
            A ``scales(...)``, ``aniso(...)`` or
            ``aniso_and_scales(...)`` wrapper is accepted and ignored.
        variables : dict, optional
            Values the program may name, each one scalar.
        keep_properties : bool, optional
            Keep the properties the rows already carried. False, the
            default, drops them before ``put`` writes -- which is the
            reference's default too.

        Returns
        -------
        Layer
            The receiver, its property columns updated -- or, when the
            program skipped rows, a reference over the ones it kept.

        Raises
        ------
        TypeError
            If the receiver is not a polygon layer.
        davinci.expressions.ExpressionError
            If the program is malformed or names something this
            language does not implement.

        Notes
        -----
        THE PROPERTY WRITE IS IN PLACE AND THE ROW FILTER IS NOT, and
        the split is deliberate rather than a shortcut. The reference
        modifies the layer in both respects. Here a layer's vertices
        are SHARED -- every reference into them names rows by position
        -- so removing a row in place would silently re-index every
        one of them. So ``put``'s columns land on the receiver, which
        is what a deck's ``layer.evaluate(...)`` relies on, and
        ``skip``'s rows come back as a new layer instead. A program
        that never skips -- every ported deck call -- sees exactly the
        reference's behaviour.

        A SKIPPED ROW STILL EVALUATED. Both halves of a ternary run for
        every row and so does every ``put``, because this evaluates
        COLUMNS; ``skip`` selects which rows survive, not which
        arithmetic happens. Nothing observable depends on the
        difference: the language has no way to fail on a row.
        """
        program, ctx = self._program_context(expression, variables,
                                             "evaluate")
        program.run(ctx)
        _count_evaluate()
        out = self._props.copy() if keep_properties \
            and self._props is not None else Props(self.size)
        for name, value in ctx.written.items():       # loop-ok: layers
            out.put(name, _column(value, self.size))
        # THE SLOT IS ON `Layer`, NOT ON THIS MIXIN, and it cannot be
        # in both: two `__slots__` naming one attribute is a conflict
        # the class statement refuses. Every other per-row column --
        # `_net` among them -- lives the same way.
        self._props = out  # pylint: disable=assigning-non-slot
        # The cached flat and merged views hold the OLD columns.
        self._props_rewritten()
        return _evaluated_rows(self, ctx.skipped)

    def selected_if(self, expression, variables=None):
        """The rows an expression is true of.

        Parameters
        ----------
        expression : str
            A program whose LAST statement is the predicate.
        variables : dict, optional
            Values the program may name, each one scalar.

        Returns
        -------
        Layer
            A reference over the rows the predicate held for, carrying
            whatever properties they carried.

        Raises
        ------
        TypeError
            If the receiver is not a polygon layer.
        davinci.expressions.ExpressionError
            If the program is malformed or names something this
            language does not implement.

        Notes
        -----
        A PROPERTY NO ROW CARRIES SELECTS NOTHING, and that falls out
        of the representation rather than being coded: an absent
        numeric property is NaN, and IEEE says every comparison
        against NaN is false. Measured against the reference: both
        ``value('B') == 0`` and ``value('B') >= 1.0`` select nothing
        on a layer with no ``B``.

        ``skip`` INSIDE A PREDICATE IS HONOURED TOO. It is the same
        language and the same context, so a program that both skips
        and returns a value keeps only the rows that survive both.
        """
        program, ctx = self._program_context(expression, variables,
                                             "selected_if")
        from davinci.expressions import _truth

        keep = _truth(program.run(ctx), self.size) & ~ctx.skipped
        return self.select(np.nonzero(keep)[0].tolist())

    def select_if(self, expression, variables=None):
        """The reference's in-place spelling of :meth:`selected_if`.

        Parameters
        ----------
        expression : str
            A program whose LAST statement is the predicate.
        variables : dict, optional
            Values the program may name, each one scalar.

        Returns
        -------
        Layer
            Exactly what :meth:`selected_if` returns -- a reference
            over the rows the predicate held for. The ruling
            ``select_inside`` sealed: davinci's selectors answer with
            a reference over the receiver's rows, so the in-place
            spelling and the plain one are one command, and a deck
            rebinds its name to the answer.
        """
        return self.selected_if(expression, variables)

    def split_if(self, expression, variables=None):
        """Both halves of :meth:`selected_if`, as the documented tuple.

        Parameters
        ----------
        expression : str
            A program whose LAST statement is the predicate.
        variables : dict, optional
            Values the program may name, each one scalar.

        Returns
        -------
        tuple of Layer
            ``(kept, rejected)``: the rows the predicate held for,
            and all the others -- a row the program ``skip``-ped lands
            with the others, because the reference's split hands every
            row to one side or the other and a skipped row was not
            selected.
        """
        from davinci.expressions import _truth

        program, ctx = self._program_context(expression, variables,
                                             "split_if")
        keep = _truth(program.run(ctx), self.size) & ~ctx.skipped
        return (self.select(np.nonzero(keep)[0].tolist()),
                self.select(np.nonzero(~keep)[0].tolist()))

    def select_props(self, *keys):
        """A new layer keeping only the NAMED property columns.

        Parameters
        ----------
        *keys : str or list
            Property names to keep; a list flattens, as the reference
            flattens its arguments. NO argument removes every
            property -- the reference's own reading of the empty call.

        Returns
        -------
        Layer
            A reference over ALL of the receiver's rows whose property
            store holds only the named columns. The receiver is not
            modified -- the reference's ``select_props`` returns a new
            layer too, in-place naming notwithstanding.

        Notes
        -----
        A NAME NO COLUMN CARRIES SELECTS NOTHING AND REFUSES NOTHING:
        the reference filters by key over whatever keys exist, and a
        key held by no shape simply keeps none -- measured, its
        ``filter_properties([])`` answers the shapes with every
        property gone.

        THE KEYS ARE NAMES. The reference also admits integer keys
        because its property dictionaries do; this store is written by
        ``evaluate``, which names columns with strings, so an integer
        key is accepted and matches nothing.
        """
        flat = []
        for key in keys:                             # loop-ok: args
            flat.extend(key if isinstance(key, (list, tuple)) else [key])
        rows = np.arange(self.size, dtype=np.int64)
        out = self.select(rows.tolist())
        base = self._props
        fresh = Props(self.size)
        for name in flat:                            # loop-ok: args
            if base is not None and name in base.names():
                # the column itself encodes absence (NaN or None), so
                # no presence mask travels beside it
                fresh.put(name, base.column(name))
        out._props = fresh if fresh else None
        return out

    def map_props(self, mapping):
        """A new layer with property keys REMAPPED; others dropped.

        Parameters
        ----------
        mapping : dict
            Old name to new name. A key not in the mapping is
            removed -- the reference's own rule.

        Returns
        -------
        Layer
            A reference over ALL of the receiver's rows whose property
            store holds the renamed columns. The receiver is not
            modified.

        Raises
        ------
        TypeError
            If ``mapping`` is not a dict.

        Notes
        -----
        TWO OLD KEYS MAPPING TO ONE NEW NAME keep the LAST writer, in
        the mapping's own iteration order -- a caller that does this
        has said two columns are one and the store holds one column
        per name.
        """
        if not isinstance(mapping, dict):
            raise TypeError(f"map_props takes a dict of old to new "
                            f"names, got {type(mapping).__name__}")
        rows = np.arange(self.size, dtype=np.int64)
        out = self.select(rows.tolist())
        base = self._props
        fresh = Props(self.size)
        for old, new in mapping.items():             # loop-ok: args
            if base is not None and old in base.names():
                fresh.put(new, base.column(old))
        out._props = fresh if fresh else None
        return out

    def remove_props(self):
        """A new layer with every property removed.

        Returns
        -------
        Layer
            A reference over ALL of the receiver's rows, carrying no
            property columns. The receiver is not modified -- the
            reference's ``remove_props`` returns a new layer too.
        """
        out = self.select(np.arange(self.size,
                                    dtype=np.int64).tolist())
        out._props = None
        return out

    def merge_props(self, overlap_count=1):
        """The reference's in-place spelling of :meth:`merged_props`.

        Parameters
        ----------
        overlap_count : int, optional
            As :meth:`merged_props`.

        Returns
        -------
        Layer
            Exactly what :meth:`merged_props` returns -- the
            ``select_inside`` ruling: the caller rebinds, nothing
            mutates under anyone.
        """
        return self.merged_props(overlap_count)

    def merged_props(self, overlap_count=1):
        """Merge, joining the properties of what merged.

        Parameters
        ----------
        overlap_count : int, optional
            How many input polygons must cover a point, as
            :meth:`Layer.merged` takes it.

        Returns
        -------
        Layer
            The merged rings, each carrying the maximum of its
            constituents' values per property name.

        Raises
        ------
        TypeError
            If the receiver is not a polygon layer. The reference
            refuses an edge receiver here in as many words -- "this
            method is available for polygon layers only" -- where a
            bare ``merged`` accepts one.

        Notes
        -----
        IT IS ``merged`` WITH A NAME, and that is a MEASUREMENT rather
        than a shortcut. The reference documents the two as differing
        in whether properties are joined; its code does not. Its
        ``merged(N)`` reaches the C++ overload
        ``merged(min_coherence, min_wc, join_properties_on_merge)``
        through a binding that passes only the first two, and the third
        DEFAULTS TO TRUE -- so the plain merge joins properties as
        well. Measured on this project's own fixture, over one
        footprint carrying ``{A: 17, C: 2.5}`` and ``{A: 1, B: 5}``:
        ``merged`` and ``merged_props`` both return four rows carrying
        ``{A: 17, B: 5, C: 2.5}``, in clean state, in raw state, with
        ``min_coherence`` both ways, and with an overlap count. The one
        difference left in the reference's code is which
        ``min_coherence`` it passes, and davinci's union has no
        minimum-coherence mode to choose between.

        SO THIS IS NOT A SECOND MERGE. Writing it as one would be
        writing a second answer for a question the engine already
        answers, and the two would drift.
        """
        self._require_kind("polygon")
        return self.merged(overlap_count)


def _join_props(props, got):
    """The merged rings' property columns, joined from their constituents.

    Parameters
    ----------
    props : davinci.props.Props or None
        The input rows' columns.
    got : dict
        A ``_merged_flat`` result: ``group`` per output ring, and the
        ``group_ptr``/``members`` CSR the groups came from.

    Returns
    -------
    davinci.props.Props or None
        One row per output ring, or None when the input carried
        nothing -- which is every layer a file was read into.

    Notes
    -----
    THE CONSTITUENTS OF A RING ARE ITS INTERACTION GROUP, and for the
    union -- ``merged()``, every deck call and every reference spelling
    a deck writes -- that is EXACT: a group is a set of rings that
    touch, the union of a group is one ring, and every member of the
    group is part of it. Above an overlap count of one a group can
    yield several disjoint pieces, and each of them is given the whole
    group's join rather than only the polygons that cover it. That is
    the one place this is broader than the reference, it is stated
    here rather than discovered, and no call in any deck reaches it.

    THE JOIN ITSELF IS THE MAXIMUM, which is the reference's rule; see
    :meth:`davinci.props.Props.join_max`.
    """
    if props is None or not props:
        return None
    # IN NUMPY, BECAUSE THE ANSWER IS. A property column is a host
    # store -- `Props.select` takes numpy positions and `join_max`
    # answers numpy -- and the group table this reads is numpy too.
    ptr = np.asarray(got["group_ptr"])
    counts = np.diff(ptr).astype(np.int64)
    member_group = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    member_row = np.asarray(got["members"])
    # WHICH OUTPUT RING EACH INPUT ROW FEEDS: the row's group, mapped
    # through the groups the output rings came from. A group that
    # produced no ring at all -- every singleton above an overlap count
    # of one -- feeds nothing, and drops out here.
    out_group = np.asarray(got["group"])
    ring_of_group = np.full(int(counts.size), -1, dtype=np.int64)
    ring_of_group[out_group] = np.arange(out_group.size, dtype=np.int64)
    target = ring_of_group[member_group]
    live = target >= 0
    return props.select(member_row[live]).join_max(target[live],
                                                   out_group.size)


def _overlap_count(value):
    """One ``merged`` overlap count, validated and clamped.

    Parameters
    ----------
    value : int
        As the caller spelled it.

    Returns
    -------
    int
        At least 1.

    Raises
    ------
    ValueError
        If it is not an integer. A float count has no meaning -- a
        point is covered a whole number of times -- and accepting one
        would silently truncate.

    Notes
    -----
    CLAMPED, NOT REFUSED, BELOW ONE, and that is the reference's own
    arithmetic rather than a kindness: it stores the count as
    ``max(0, n - 1)`` against a predicate of "winding greater than",
    so 0 and 1 both mean the union there. Measured: ``merged(0)`` and
    ``merged(1)`` return the same six rings on this project's own
    fixture.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"overlap count must be an integer, got "
                         f"{value!r}")
    return max(1, value)


def _column(value, size):
    """One ``put`` result as a stored column.

    Parameters
    ----------
    value : object
        What the expression produced -- a column or a scalar.
    size : int
        Row count.

    Returns
    -------
    numpy.ndarray or object
        Something :meth:`davinci.props.Props.put` accepts.
    """
    if isinstance(value, np.ndarray) and value.ndim == 1:
        if value.dtype == bool:
            return value.astype(np.float64)
        return value
    if isinstance(value, np.ndarray):
        value = value.item()
    return value


def _evaluated_rows(layer, skipped):
    """Wrap the native skip selection, preserving the no-skip receiver.

    Parameters
    ----------
    layer, skipped : Layer, array
        Evaluated receiver and skip mask.

    Returns
    -------
    Layer
        Receiver or selected row view.
    """
    from davinci import _kernel

    kept = _kernel.port_p4_kept(skipped)
    return layer if kept is None else layer.select(kept)


def _count_evaluate():
    """Count successful native property programs without adopting their receiver.

    Returns
    -------
    None
        In-place receiver identity is preserved by the public interface.
    """
    from davinci.cpproute import count_route

    count_route("evaluate")
