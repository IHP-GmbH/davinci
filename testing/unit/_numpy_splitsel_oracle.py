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
"""THE ``select_*`` AND ``split_*`` SPELLINGS of the relation selectors.

The reference has three spellings per relation: ``interacting`` returns
a new layer, ``select_interacting`` rebinds its receiver in place, and
``split_interacting`` answers both halves in one pass. Here the middle
spelling is the first one under another name -- the ruling
``select_inside`` sealed on ``main``: davinci's selectors answer with a
REFERENCE over the receiver's rows, so nothing is copied either way,
the rows are identical, and a deck that writes
``l = l.select_interacting(m)`` gets exactly the reference's state. A
receiver object that silently changed under a caller would be the one
behaviour no other davinci command has.

The ``split_*`` spellings return the ``(kept, rejected)`` TUPLE the
reference documents for destructuring -- each half exactly what the
standalone selector returns, because the one-sweep economy the
reference buys is a performance property and performance carries no
bar yet. That is ``andnot``'s reasoning, reused rather than re-argued.

IT LIVES IN ITS OWN FILE FOR THE MEASURED REASON the other mixins do:
``selects.py`` stands 420 lines under the battery's 3,500-line ceiling
and thirteen documented commands do not fit in it.
"""

from __future__ import annotations

from davinci._command_bodies import unanswered

__all__ = ["SelectSplitMixin"]


def _host_rows(index):
    """A row index as a host int64 array.

    Parameters
    ----------
    index : array-like
        A reference's ``index_ref``.

    Returns
    -------
    numpy.ndarray
        The same positions, where the set arithmetic of the ``if_*``
        conditions runs: Python set logic over row ids, bounded by the
        conditions named.
    """
    import numpy as np

    return np.asarray(index).astype(np.int64, copy=False)


class SelectSplitMixin:
    """The mutating-spelling aliases and the two-way splits."""

    # ------------------------------------------------ the select_ forms

    def select_interacting(self, other, *counts):
        """The reference's in-place spelling of :meth:`interacting`.

        Parameters
        ----------
        other : Layer
            The layer whose shapes are tested against.
        *counts : int, optional
            ``min_count`` and ``max_count``, as the base takes them.

        Returns
        -------
        Layer
            Exactly what :meth:`interacting` returns -- a reference
            over the receiver's own rows, which is what "modifying
            self" can mean for a store nothing mutates. Rebind the
            caller's name to it, as the ported decks do.
        """
        raise unanswered("select_interacting")

    def select_not_interacting(self, other, *counts):
        """The reference's in-place spelling of :meth:`not_interacting`.

        Parameters
        ----------
        other : Layer
            The layer whose shapes are tested against.
        *counts : int, optional
            ``min_count`` and ``max_count``, as the base takes them.

        Returns
        -------
        Layer
            What :meth:`not_interacting` returns.
        """
        raise unanswered("select_not_interacting")

    def select_overlapping(self, other):
        """The reference's in-place spelling of :meth:`overlapping`.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        Layer
            What :meth:`overlapping` returns.
        """
        raise unanswered("select_overlapping")

    def select_not_overlapping(self, other):
        """The reference's in-place spelling of :meth:`not_overlapping`.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        Layer
            What :meth:`not_overlapping` returns.
        """
        raise unanswered("select_not_overlapping")

    def select_covering(self, other, *counts):
        """The reference's in-place spelling of :meth:`covering`.

        Parameters
        ----------
        other : Layer
            The polygon layer whose shapes must be covered.
        *counts : int, optional
            ``min_count`` and ``max_count``, as the base takes them.

        Returns
        -------
        Layer
            What :meth:`covering` returns.
        """
        raise unanswered("select_covering")

    def select_not_covering(self, other, *counts):
        """The reference's in-place spelling of :meth:`not_covering`.

        Parameters
        ----------
        other : Layer
            The polygon layer whose shapes must not all be covered.
        *counts : int, optional
            ``min_count`` and ``max_count``, as the base takes them.

        Returns
        -------
        Layer
            What :meth:`not_covering` returns.
        """
        raise unanswered("select_not_covering")

    def select_outside(self, other):
        """The reference's in-place spelling of :meth:`outside`.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        Layer
            What :meth:`outside` returns.
        """
        raise unanswered("select_outside")

    def select_not_outside(self, other):
        """The reference's in-place spelling of :meth:`not_outside`.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        Layer
            What :meth:`not_outside` returns.
        """
        raise unanswered("select_not_outside")

    # ------------------------------------------------- the split_ forms

    def split_interacting(self, other, *counts):
        """Both halves of :meth:`interacting`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The layer whose shapes are tested against.
        *counts : int, optional
            ``min_count`` and ``max_count``, applied to BOTH halves --
            the reference passes one count window to its one sweep.

        Returns
        -------
        tuple of Layer
            ``(interacting, not_interacting)``, each exactly the
            standalone selector's answer; together they partition the
            receiver's rows.
        """
        raise unanswered("split_interacting")

    def split_overlapping(self, other):
        """Both halves of :meth:`overlapping`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        tuple of Layer
            ``(overlapping, not_overlapping)``.
        """
        raise unanswered("split_overlapping")

    def split_covering(self, other, *counts):
        """Both halves of :meth:`covering`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The polygon layer whose shapes must be covered.
        *counts : int, optional
            ``min_count`` and ``max_count``, applied to both halves.

        Returns
        -------
        tuple of Layer
            ``(covering, not_covering)``.
        """
        raise unanswered("split_covering")

    def split_inside(self, other):
        """Both halves of :meth:`inside`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        tuple of Layer
            ``(inside, not_inside)``.
        """
        raise unanswered("split_inside")

    def split_outside(self, other):
        """Both halves of :meth:`outside`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The polygon layer tested against.

        Returns
        -------
        tuple of Layer
            ``(outside, not_outside)``.
        """
        raise unanswered("split_outside")

    def if_all(self, *conditions):
        """The rows EVERY condition selected -- whole shapes, never cuts.

        Parameters
        ----------
        *conditions : Layer
            Selections FROM THIS LAYER -- references whose rows are
            the receiver's own, taken by row identity -- or any other
            RESULT layer (a check's edge pairs above all), attributed
            to the receiver's shapes by CONTACT.

        Returns
        -------
        Layer
            A reference over the rows every condition satisfied.

        Raises
        ------
        TypeError
            A condition that is not a Layer at all.

        Notes
        -----
        THE REFERENCE'S ``if_all`` KEEPS THE PRIMARY SHAPE when every
        condition's result is non-empty -- per shape, whole shapes,
        THE RESULT'S OWN KIND: a ZERO-AREA edge pair is a real edge
        pair and satisfies its condition (the V4.c1 mechanism, where
        a polygon projection collapsed one to nothing). A davinci
        filter result already IS "the shapes where the condition
        held", so a selection composes by ROW-SET algebra, never a
        geometric boolean: ``sel_a & sel_b`` was MEASURED emitting the
        overlap fragment of two rows neither of which satisfied both
        conditions, where the correct answer is empty.
        """
        return self._if_rows(conditions, "if_all", "and")

    def if_any(self, *conditions):
        """The rows ANY condition selected -- whole shapes.

        Parameters
        ----------
        *conditions : Layer
            Selections from this layer.

        Returns
        -------
        Layer
            A reference over the union of the conditions' rows.

        Raises
        ------
        TypeError
            A condition that is not a Layer at all.
        """
        return self._if_rows(conditions, "if_any", "or")

    def if_none(self, *conditions):
        """The rows NO condition selected -- whole shapes.

        Parameters
        ----------
        *conditions : Layer
            Selections from this layer.

        Returns
        -------
        Layer
            A reference over the receiver's rows outside every
            condition.

        Raises
        ------
        TypeError
            As :meth:`if_all`.
        """
        return self._if_rows(conditions, "if_none", "none")

    def _foreign_condition(self, cond, me, where):
        """The refusal for a condition that names another row space.

        Parameters
        ----------
        cond : Layer
            The reference handed as a condition.
        me : Layer
            The receiver as the command reads it -- its merged view.
        where : str
            The command's name.

        Returns
        -------
        TypeError
            Naming which of the two mistakes was made: a selection
            over a different layer, or a ``select`` of this layer's
            rows AS DRAWN, which number the rows before the merge.
        """
        own = self._ref_base_id if self.is_ref else self.lay_id
        if me is not self and getattr(cond, "_ref_base_id", None) == own:
            return TypeError(
                f"{where}: a selection of this layer's rows as drawn "
                f"(`select`) is not a condition on its merged polygons, "
                f"whose rows a command's selection names -- condition "
                f"with a command (`with_area`, `interacting`, ...), or "
                f"take the rows as drawn on both sides with raw()")
        return TypeError(
            f"{where}: a selection over a different layer "
            f"is not a condition on this one -- row ids "
            f"are receiver-relative, so a foreign "
            f"reference's ids number the other layer's "
            f"rows and mean nothing here; select from the "
            f"receiver itself, or pass the other layer's "
            f"own geometry to attribute by contact")

    def _if_rows(self, conditions, where, mode):
        """The row-set algebra under the three ``if_`` commands.

        Parameters
        ----------
        conditions : tuple of Layer
            The selections.
        where : str
            The command's name.
        mode : str
            ``and``, ``or`` or ``none``.

        Returns
        -------
        Layer
            The reference over the surviving rows.

        Raises
        ------
        TypeError
            For a selection over a DIFFERENT layer. Row ids are
            receiver-relative -- a foreign reference's ids number the
            OTHER layer's rows, so testing them against this
            receiver's rows is not an empty answer but no answer at
            all, and silently returning empty would look exactly like
            a legitimate "nothing matched". Select from the receiver,
            or pass the other layer's own geometry to attribute by
            contact.
        """
        import numpy as np

        # THE ROWS ARE THE MERGED POLYGONS' -- the same view every
        # selection of this layer names its rows in (`_merged_view`),
        # so a condition's row ids and the receiver's number one array.
        me = self._merged_view()
        if me.is_ref:
            base = me._ref_base_id
            mine = _host_rows(me.index_ref)
        else:
            base = me.lay_id if me.lay_id is not None else id(me)
            mine = np.arange(me.size, dtype=np.int64)
        sets = []
        for cond in conditions:                      # loop-ok: args
            if getattr(cond, "is_ref", False):
                if getattr(cond, "_ref_base_id", None) != base:
                    raise self._foreign_condition(cond, me, where)
                sets.append(set(_host_rows(cond.index_ref).tolist()))
                continue
            sets.append(me._if_attributed(cond, where, base))
        if mode == "and":
            hit = (set(mine.tolist()) if not sets
                   else set.intersection(*sets))
        else:
            union = set().union(*sets) if sets else set()
            hit = (union if mode == "or"
                   else set(mine.tolist()) - union)
        keep = np.isin(mine, np.fromiter(hit, dtype=np.int64,
                                         count=len(hit)))
        return me.select(np.nonzero(keep)[0].tolist())

    def _if_attributed(self, cond, where, base):
        """A NON-selection condition, attributed to receiver rows.

        Parameters
        ----------
        cond : Layer
            A check's or command's RESULT -- edge pairs, edges,
            polygons or texts -- standing for a per-shape condition.
        where : str
            The command's name.
        base : int
            The receiver's store id, for the row translation.

        Returns
        -------
        set of int
            The receiver-store row ids the condition touches.

        Raises
        ------
        TypeError
            For anything that is not a Layer at all.

        Notes
        -----
        THE REFERENCE EVALUATES CONDITIONS PER PRIMARY SHAPE, and its
        ``if_any`` tests the RESULT'S OWN KIND for emptiness -- a
        ZERO-AREA edge pair is a real edge pair and satisfies it
        (measured: V4.c1's missed via, one edge pair, zero polygons).
        Here a result layer attributes back to receiver shapes by
        CONTACT: an edge-pair condition through both its edge sides --
        a zero-width pair's edges are full-length lines ON the
        receiver's boundary, so nothing is lost where a polygon
        projection would collapse to nothing -- and an edge, polygon
        or text condition directly. A pair whose edges are single
        POINTS (a corner-only marker) is the one spelling contact can
        under-attribute; none of the check forms emits one without
        its partner edge alongside.
        """

        from davinci.layer import Layer

        if not isinstance(cond, Layer):
            raise TypeError(
                f"{where} takes selections from this layer or result "
                f"layers to attribute by contact, got "
                f"{type(cond).__name__}")
        kind = cond.lay_type.removesuffix("_ref")
        if kind == "edge_pair":
            probe = cond.first_edges().join(cond.second_edges())
            hit = self.interacting(probe)
        else:
            hit = self.interacting(cond)
        return set(_host_rows(hit.index_ref).tolist())

    def pull_interacting(self, other):
        """The OTHER layer's shapes that touch or overlap this one.

        Parameters
        ----------
        other : Layer
            The layer whose shapes are pulled.

        Returns
        -------
        Layer
            What ``other.interacting(self)`` returns -- the
            reference's pull is the same relation asked from the other
            side, with the result in the OTHER layer's kind; spelling
            it as the delegation keeps one relation one code path.
        """
        raise unanswered("pull_interacting")

    def pull_overlapping(self, other):
        """The OTHER layer's shapes that overlap this one.

        Parameters
        ----------
        other : Layer
            The polygon layer whose shapes are pulled.

        Returns
        -------
        Layer
            What ``other.overlapping(self)`` returns.
        """
        raise unanswered("pull_overlapping")

    def pull_inside(self, other):
        """The OTHER layer's shapes lying wholly inside this one.

        Parameters
        ----------
        other : Layer
            The polygon layer whose shapes are pulled.

        Returns
        -------
        Layer
            What ``other.inside(self)`` returns.
        """
        raise unanswered("pull_inside")

    def in_and_out(self, other):
        """Both halves of :meth:`in_`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The layer whose shapes are compared BY VALUE.

        Returns
        -------
        tuple of Layer
            ``(in_, not_in)`` -- the reference documents this pair for
            the ``(in, not_in) = a.in_and_out(b)`` destructuring, its
            one-sweep economy being a performance property with no bar
            yet, exactly ``andnot``'s reasoning.
        """
        raise unanswered("in_and_out")

    def inside_outside_part(self, other):
        """Both halves of :meth:`inside_part`, as the documented tuple.

        Parameters
        ----------
        other : Layer
            The polygon layer the edges are clipped against.

        Returns
        -------
        tuple of Layer
            ``(inside_part, outside_part)`` -- the edge parts strictly
            inside the region and the parts not strictly inside it,
            each exactly the standalone command's answer.
        """
        raise unanswered("inside_outside_part")
