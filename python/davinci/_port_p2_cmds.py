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
"""Interfaces for native collection operations and split selections."""

import functools

from davinci import _kernel

COMMANDS = ("join", "__add__", "merged", "merged_props", "merge_props",
            "in_", "not_in", "in_and_out", "andnot", "intersections",
            "split_covering", "split_inside", "split_interacting",
            "split_outside", "split_overlapping", "pull_inside",
            "pull_interacting", "pull_overlapping", "inside_outside_part", "sized", "holes",
            "select_props", "map_props", "remove_props", "split_if",
            "inside_part", "outside_part", "and_", "not_", "or_", "xor",
            "__and__", "__sub__", "__or__", "__xor__")
KEYWORD_COMMANDS = COMMANDS


class Mixin:
    """Native route implementations; inherited storage belongs to the facade."""

    __slots__ = ()

    def _same_kind(self, other, where):
        """Validate a public operand without entering a preserved body.

        Parameters
        ----------
        other : object
            Candidate layer.
        where : str
            Public command name.
        """
        from davinci._cppops import _kind

        mine, theirs = _kind(self), _kind(other)
        if theirs is None:
            raise TypeError(f"{where} needs a Layer, got {type(other).__name__}")
        if mine != theirs:
            raise TypeError(f"{where} needs the same type on both sides: this one holds "
                            f"{mine} rows and the argument holds {theirs} rows")
        return other

    def join(self, other):
        """Concatenate both collections in their stored order.

        Parameters
        ----------
        other : Layer
            A collection of the same kind.
        """
        from davinci._cppops import _kind
        from davinci.cpproute import CppLayer, count_route

        kind = _kind(self)
        self._same_kind(other, "join")
        other._check()
        shared = _shared_join(self, other)
        if shared is not None:
            count_route("join")
            return shared
        right = CppLayer.adopt(other)
        if kind == "polygon":
            out = _polygon_join(self, other)
        elif kind == "edge":
            out = _edge_join(self, right)
        elif kind == "edge_pair":
            out = _pair_join(self, right)
        else:
            raise TypeError("join requires polygon, edge or edge-pair layers")
        out._raw = self._raw
        return out

    def __add__(self, other):
        """Concatenate collections.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self.join(other)

    def and_(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "and_")

    def not_(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "not_")

    def or_(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "or_")

    def xor(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "xor")

    def __and__(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "__and__")

    def __sub__(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "__sub__")

    def __or__(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "__or__")

    def __xor__(self, other):
        """Dispatch the boolean through the native interface.

        Parameters
        ----------
        other : Layer
            The second operand.
        """
        return self._cpp_boolean(other, "__xor__")

    def _cpp_boolean(self, other, name):
        """Dispatch booleans on native handles for every supported receiver.

        Parameters
        ----------
        other : Layer
            The second operand.
        name : str
            Public operator or command spelling.
        """
        from davinci._cppops import _BOOLEANS, _kind
        from davinci.cpproute import CppLayer, region_of

        op = _BOOLEANS[name]
        kind, partner = _kind(self), _kind(other)
        if not (kind == "edge" and partner == "polygon" and op in ("and", "not")):
            self._same_kind(other, op)
        if kind not in ("polygon", "edge"):
            raise TypeError(f"{op} works on polygon or edge layers; this one holds {self.lay_type!r} rows")
        right = CppLayer.adopt(other)
        if kind == partner == "polygon":
            return _polygon_boolean(self, right, op, name)
        if kind == "edge" and partner == "polygon" and op in ("and", "not"):
            # the region read, not kept, as 1.2.0's _cpp_clip
            # (python/davinci/_cppfilters.py:1653 at tag v1.2.0)
            handle = _kernel.port_p2_clip(self._cpp_edges(), region_of(right), op)
        elif kind == partner == "edge":
            mine, theirs = self._cpp_edges(), right._cpp_edges()
            # xor is one native call: mine - theirs, theirs - mine, then their union
            handle = _kernel.port_p2_edges(mine, theirs, op)
        else:
            raise TypeError("boolean needs layers of the same type on both sides")
        return self._cpp_answer(name, handle, kind="edge")

    def _cpp_edges(self):
        """Read flat or deep edge collections through native handles.

        Returns
        -------
        Edges
            The projected edge set.
        """
        from davinci import flatness
        from davinci._cppcmds import CppCommandsMixin
        from davinci.cpproute import _key

        if self._handle is not None:
            return self._handle
        source = self._source
        if source is not None and (flatness._deep_edge_owner(source)
                                   or not flatness._is_flat_already(source)):
            edges, positions = _deep_edge_input(source, key=_key(self))
            object.__setattr__(self, "_handle", edges)
            object.__setattr__(self, "_rings", positions)
            return self._handle
        return CppCommandsMixin._cpp_edges(self)

    def _p2_rows_props(self):
        """Project polygon metadata with the same native source-row mapping.

        Returns
        -------
        tuple
            Unmerged geometry and aligned property columns.
        """
        from davinci._cppcmds import projected_deep
        from davinci.cpproute import _key
        from davinci.placement import _stored_rings, layout_tree, _memory_box_bytes

        if self._props is None or self._cpp_hollow() or not projected_deep(self._source):
            return self._cpp_rows_region(), self._props
        columns = _stored_rings(self._source)
        sizes, x, y, source = layout_tree(self._layout).expand(
            *columns, with_source=True, host=True, threads=1,
            budget=_memory_box_bytes())
        return (_kernel.Region.from_rings(_key(self), x, y, sizes, merge=False),
                self._props.select(source))

    def _p2_reference(self, name, source, rows, picked, merged=None):
        """Preserve a raw reference's ultimate owner when its rows are flat.

        Parameters
        ----------
        name : str
            Command name.
        source, rows, picked : object
            Native source, row positions and selection.
        """
        from davinci._cppcmds import projected_deep
        from davinci.cpproute import CppLayer

        if self._layout is None and self._source is not None:
            self._source._require_registered()
        if self._lay_type.startswith("edge") and self._source is not None and self._rings is not None:
            owner = CppLayer.born("edge", self, source)
            out = owner._cpp_reference(name, source, rows, picked, merged)
            _reference_net_column(self, rows, out)
            return out
        out = self._cpp_reference(name, source, rows, picked,
                                  merged=False if self._raw else merged)
        if self._raw and self.is_ref and not self._cpp_hollow() and not projected_deep(self._source):
            out._ref_base_id = self._ref_base_id
            out._index_ref = _kernel.port_p2_compose_rows(self._buffer_index_ref, rows, owned=True)
        _reference_net_column(self, rows, out)
        return out

    def _p2_operand(self, merged=True):
        """Read polygon columns under this receiver's semantics.

        Parameters
        ----------
        merged : bool
            Merge unless the receiver has raw semantics.
        """
        from davinci._cppops import _kind

        self._check()
        if _kind(self) != "polygon":
            raise TypeError("command requires a polygon layer")
        if not merged or self._raw:
            return self._cpp_rows_region()
        return self._cpp_region()

    def merged(self, overlap_count=1):
        """Merge polygons or edges using native coverage and winding.

        Parameters
        ----------
        overlap_count : int
            Minimum number of source polygons covering the result.
        """
        from davinci._cppops import _kind

        self._check()
        if isinstance(overlap_count, bool) or not isinstance(overlap_count, int):
            raise ValueError(f"overlap count must be an integer, got {overlap_count!r}")
        overlap_count = max(1, overlap_count)
        if _kind(self) == "edge":
            if overlap_count != 1:
                raise TypeError("an overlap count is only available on polygon layers")
            edges = self._cpp_edges()
            out = self._cpp_answer("merged", edges.merged() or edges, kind="edge")
            out._edges_merged = True
            return out
        if _kind(self) != "polygon":
            raise TypeError("merged requires polygon or edge layers")
        if overlap_count == 1 and self._props is None and self._buffer_net is None and not self._raw:
            from davinci._cppbent import merges_in_clusters

            # UNDER A BENDING PLACEMENT the merge is the cluster pass's, in the cells: no flat view is built for
            # it (merges_in_clusters), and a routed command reading the merged region builds that when it asks.
            view = None if merges_in_clusters(self) else _routed_merge_view(self)
            return view if view is not None else _native_merge_view(self)
        if overlap_count == 1 and self._props is None and not self._raw:
            labelled = _native_labelled_merge_in_cells(self)
            if labelled is not None:
                from davinci.cpproute import CppLayer

                # The callers inside this route continue with route methods.
                return CppLayer.adopt(labelled)
        source, props = self._p2_rows_props()
        # THE GROUP TABLE TRAVELS WITH THE MERGE, as the release before's merge carried its group CSR with
        # its rings and read the joined properties and the net of each merged polygon from it
        # (python/davinci/_command_bodies/layer.py:488-578 at this repository's commit 1b77c2bf, :604-617 at
        # tag v1.2.0): at a count of one the merge
        # hands back its own clusters' rows, and no contributor walk runs. A counted merge keeps the walk.
        shared = None
        if overlap_count == 1 and (props or self._buffer_net is not None):
            handle, shared = _kernel.port_p2_merge_groups(source)
        else:
            handle = _kernel.port_p2_merge(source, overlap_count)
        out = self._cpp_answer("merged", handle)
        if props:
            out._props = _kernel.port_p2_merged_properties(source, handle, props, overlap_count > 1, shared)
        _merged_net_column(self, source, handle, out, shared)
        return out

    def merged_props(self, overlap_count=1):
        """Merge polygons and take each constituent property's maximum.

        Parameters
        ----------
        overlap_count : int
            The minimum coverage.
        """
        from davinci.cpproute import count_route

        self._require_kind("polygon")
        result = self.merged(overlap_count)
        count_route("merged_props")
        return result

    def merge_props(self, overlap_count=1):
        """Return the property-joining merge.

        Parameters
        ----------
        overlap_count : int
            Minimum coverage.
        """
        return self.merged_props(overlap_count)

    def _p2_members(self, other, negate, name):
        """Select values through native ring or directed-edge membership.

        Parameters
        ----------
        other : Layer
            The values to match.
        negate : bool
            Keep unmatched rows.
        name : str
            The public command.
        """
        from davinci._cppops import _kind
        from davinci.cpproute import CppLayer

        kind = _kind(self)
        _relation_argument(self, other, name, identity=True)
        right = CppLayer.adopt(other)
        if kind == "polygon":
            receiver = self.merged() if (self._props or self._buffer_net is not None) and not self._raw else self
            right = right.merged() if (right._props or right._buffer_net is not None) and not right._raw else right
            mine, props = receiver._p2_rows_props() if receiver._raw else (receiver._p2_operand(), receiver._props)
            theirs = right._p2_operand()
            rows = _kernel.port_p2_identity(mine, theirs, negate, owned=True)
            result = receiver._p2_reference(name, mine, rows, mine.select(rows))
        else:
            # MERGED SEMANTICS, as the reference's in / not_in (dbAsIfFlatEdges::in): both
            # operands are read merged -- collinear pieces that overlap or touch in one direction
            # joined, opposite overlaps cancelled -- so the pieces of one edge cut apart by a
            # covered boundary (an edge's inside_part against overlapping polygons) still match the
            # whole edge. The receiver's rows are kept as references when its merge is itself;
            # otherwise the answer is its merged edges, as the reference answers. The merged read
            # is the edge set's own (``Edges.merged``): None when nothing merges, which its first
            # step finds without a copy; edges merged by construction are read as they are.
            mine = self._cpp_edges()
            theirs = right._cpp_edges()
            if not _merged_by_construction(right):
                merged = theirs.merged()
                theirs = theirs if merged is None else merged
            if _edge_properties(self) is None and not _merged_by_construction(self):
                merged = mine.merged()
                if merged is not None:
                    return self._cpp_answer(name, _kernel.port_p2_edges(merged, theirs, name), kind="edge")
            picked = _kernel.port_p2_edges(mine, theirs, name)
            rows = mine.rows_of(picked)
            result = self._p2_reference(name, mine, rows, picked)
        props = props if kind == "polygon" else _edge_properties(self)
        if props is not None:
            result._props = _kernel._p2_select_props(props, rows)
        return result

    def in_(self, other):
        """Select matching values.

        Parameters
        ----------
        other : Layer
            Values to match.
        """
        return self._p2_members(other, False, "in_")

    def not_in(self, other):
        """Select unmatched values.

        Parameters
        ----------
        other : Layer
            Values to exclude.
        """
        return self._p2_members(other, True, "not_in")

    def in_and_out(self, other):
        """Return matching and unmatched values.

        Parameters
        ----------
        other : Layer
            The value collection.
        """
        return self.in_(other), self.not_in(other)

    def andnot(self, other):
        """Return the intersection and difference.

        Parameters
        ----------
        other : Layer
            The clipping collection.
        """
        from davinci.cpproute import CppLayer
        from davinci._cppops import _kind

        if _kind(self) not in ("polygon", "edge"):
            raise TypeError(f"andnot works on polygon or edge layers; this one holds {self.lay_type!r} rows")
        if _kind(self) == "polygon":
            self._same_kind(other, "andnot")
        elif _kind(other) not in ("edge", "polygon"):
            raise TypeError("andnot on an edge layer needs an edge or polygon argument, got "
                            f"{type(other).__name__}")
        if _kind(self) == _kind(other) == "polygon":
            right = CppLayer.adopt(other)
            if _deep_pair(self, right):
                mine, theirs = self._cpp_rows_region(), right._cpp_rows_region()
                # both halves from one native call: each operand merged once, not once per half
                inside, outside = _kernel.port_p2_source_andnot(mine, theirs)
                return (self._cpp_answer("andnot", inside, merged=False),
                        self._cpp_answer("andnot", outside, merged=False))
        return self.and_(other), self.not_(other)

    def intersections(self, other):
        """Return coincident edge parts and distinct crossing points.

        Parameters
        ----------
        other : Layer
            The partner edges.
        """
        from davinci._cppops import _kind
        from davinci.cpproute import CppLayer

        if _kind(self) != "edge":
            raise TypeError(f"intersections needs an edge layer, this one is {self.lay_type!r}")
        self._same_kind(other, "intersections")
        handle = _kernel.port_p2_edges(self._cpp_edges(),
                                       CppLayer.adopt(other)._cpp_edges(), "intersections")
        return self._cpp_answer("intersections", handle, kind="edge")

    def _p2_split(self, other, command, counts=()):
        """Compose both native relation selections with one argument window.

        Parameters
        ----------
        other : Layer
            Relation argument.
        command : str
            Split name in the native result contract.
        counts : tuple
            Inclusive count window.
        """
        from davinci._cppops import _kind

        positive, negative, result_kind = _kernel.port_p2_split_contract(command, _kind(self))
        first = self._p2_relation(other, positive, counts)
        second = self._p2_relation(other, negative, counts)
        if first.lay_type != result_kind or second.lay_type != result_kind:
            raise RuntimeError("native split result violates its kind contract")
        return first, second

    def _p2_relation(self, other, name, counts=()):
        """Select whole rows with compiled relation predicates.

        Parameters
        ----------
        other : Layer
            Relation argument.
        name : str
            Native relation name.
        counts : tuple
            Inclusive count window.
        """
        from davinci._cppops import _kind
        from davinci.cpproute import CppLayer

        _relation_argument(self, other, name)
        window = _counts(counts, name)
        kind, partner = _kind(self), _kind(other)
        right = CppLayer.adopt(other)
        receiver, right = _relation_operands(self, right, kind, partner, name, counts)
        props = receiver._props
        if kind == partner == "polygon":
            mine, props = receiver._p2_rows_props() if receiver._raw else (receiver._p2_operand(), props)
            theirs = right._p2_operand()
            picked = _kernel.port_p2_polygons(mine, theirs, name, *window)
        elif kind == "polygon" and partner == "edge" and name in ("interacting", "not_interacting"):
            mine, props = receiver._p2_rows_props() if receiver._raw else (receiver._p2_operand(), props)
            picked = _kernel.port_p2_polygons(mine, right._cpp_edges(), name, *window)
        elif kind == "edge" and partner in ("edge", "polygon"):
            mine = receiver._cpp_edges()
            theirs = right._cpp_edges() if partner == "edge" else right._p2_operand()
            picked = _kernel.port_p2_edge_relation(mine, theirs, name, *window)
            props = _edge_properties(receiver)
        else:
            raise TypeError(f"{name} requires compatible polygon or edge layers")
        rows = (_kernel.port_p2_selected_rows(mine, picked, owned=True) if kind == "polygon"
                else mine.rows_of(picked))
        out = receiver._p2_reference(name, mine, rows, picked)
        if props is not None:
            out._props = _kernel._p2_select_props(props, rows)
        return out

    def split_interacting(self, other, *counts):
        """Partition the receiver by contact and its count window.

        Parameters
        ----------
        other : Layer
            The partner collection.
        counts : tuple
            Inclusive count bounds.
        """
        return self._p2_split(other, "split_interacting", counts)

    def split_covering(self, other, *counts):
        """Partition the receiver by coverage.

        Parameters
        ----------
        other : Layer
            The partner collection.
        counts : tuple
            Inclusive count bounds.
        """
        return self._p2_split(other, "split_covering", counts)

    def split_inside(self, other):
        """Partition the receiver by containment.

        Parameters
        ----------
        other : Layer
            The partner collection.
        """
        return self._p2_split(other, "split_inside")

    def split_outside(self, other):
        """Partition the receiver by absence of shared area.

        Parameters
        ----------
        other : Layer
            The partner collection.
        """
        return self._p2_split(other, "split_outside")

    def split_overlapping(self, other):
        """Partition the receiver by shared area.

        Parameters
        ----------
        other : Layer
            The partner collection.
        """
        return self._p2_split(other, "split_overlapping")

    def _p2_clip(self, other, name):
        """Clip edge columns through the compiled region kernel.

        Parameters
        ----------
        other : Layer
            Clipping polygons.
        name : str
            Portion to retain.
        """
        from davinci._cppops import _kind
        from davinci.cpproute import CppLayer, _set_slot

        if _kind(self) != "edge":
            raise TypeError(f"{name} needs an edge layer, this one is {self.lay_type!r}")
        if other.lay_type not in ("polygon", "polygon_ref"):
            raise TypeError(f"{name} needs a polygon argument, this one is {other.lay_type!r}")
        argument = CppLayer.adopt(other)
        edges = self._cpp_edges()
        if edges.count() == 0:
            # NO SUBJECT EDGE, NO PIECE: neither the argument's merge nor its rows are read
            import numpy as np

            CUTTING_PROJECTIONS["none"] += 1
            empty = _kernel.Edges.from_rows(edges.layer_key, np.zeros((0, 4), dtype=np.int32))
            return self._cpp_answer(name, empty, kind="edge")
        material = _held_material(argument)
        # the receiver's provenance: the edges of a merged polygon set (``to_edges``)
        outline = _set_slot(self, "_outline") is True
        cutters = None if material is None else _argument_cutters(argument, material)
        if cutters is not None:
            prepared = _kernel.port_p2_clip_prepare_held(edges, cutters, name, outline)
            del cutters
            if prepared is not None:
                return self._cpp_answer(name, prepared.run(material), kind="edge")
        cutting = None if material is None else _cutting_rows(argument, edges)
        if cutting is not None:
            rings, whole = cutting
            del cutting
            prepared = _kernel.port_p2_clip_prepare(edges, rings, name, material, outline, whole)
            # the stream (a deep read's flat projection) is not read again: it goes before the clip
            del rings
            if prepared is not None:
                return self._cpp_answer(name, prepared.run(material), kind="edge")
        region = argument._cpp_rows_region()
        return self._cpp_answer(name, _kernel.port_p2_clip(edges, region, name, material), kind="edge")

    def inside_part(self, other):
        """Return edge portions strictly inside the region.

        Parameters
        ----------
        other : Layer
            Clipping polygons.
        """
        return self._p2_clip(other, "inside_part")

    def outside_part(self, other):
        """Return edge portions outside or on the region outline.

        Parameters
        ----------
        other : Layer
            Clipping polygons.
        """
        return self._p2_clip(other, "outside_part")

    def inside_outside_part(self, other):
        """Return edge portions strictly inside and outside the region.

        Parameters
        ----------
        other : Layer
            The clipping region.
        """
        return self.inside_part(other), self.outside_part(other)

    def pull_inside(self, other):
        """Pull the argument shapes wholly contained by this region.

        Parameters
        ----------
        other : Layer
            The shapes to pull.
        """
        from davinci.cpproute import CppLayer

        getattr(other, "inside")
        return CppLayer.adopt(other)._p2_relation(self, "inside")

    def pull_interacting(self, other):
        """Pull argument shapes contacting this collection.

        Parameters
        ----------
        other : Layer
            The shapes to pull.
        """
        from davinci.cpproute import CppLayer

        getattr(other, "interacting")
        return CppLayer.adopt(other)._p2_relation(self, "interacting")

    def pull_overlapping(self, other):
        """Pull argument shapes sharing area with this region.

        Parameters
        ----------
        other : Layer
            The shapes to pull.
        """
        from davinci.cpproute import CppLayer

        getattr(other, "overlapping")
        return CppLayer.adopt(other)._p2_relation(self, "overlapping")

    def sized(self, *args):
        """Size whole native columns using the receiver's raw semantics.

        Parameters
        ----------
        args : tuple
            Offset, optional second offset or corner mode.
        """
        from davinci._cppops import SIZE_MODES, _kind, size_args

        if not args or len(args) > 2:
            raise TypeError(f"sized takes one distance, two distances, or a distance "
                            f"and a mode, got {len(args)} arguments")
        for value in (args[:1] if len(args) == 1 or isinstance(args[1], str) else args):  # loop-ok: two offsets
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise TypeError(f"sized needs a distance in microns, got {type(value).__name__}")
        parsed = size_args(self, args)
        if parsed is None:
            if len(args) == 2 and isinstance(args[1], str):
                raise ValueError(f"sizing mode must be one of {list(SIZE_MODES)}, got {args[1]!r}")
            raise TypeError("sized requires one or two numeric offsets or an offset and mode")
        if _kind(self) != "polygon":
            raise TypeError(f"sized needs a polygon layer or polygon reference, this one is {self.lay_type!r}")
        kept = _native_sized_in_cells(self, parsed)
        if kept is not None:
            return kept
        source = self._p2_operand()
        if self._raw:
            handle = _kernel.port_p2_raw_sized(source, *parsed)
            return self._cpp_answer("sized", handle, merged=False)
        if source.is_empty():
            return self._cpp_answer("sized", source)
        handle = _kernel.port_p2_sized(source, *parsed)
        return self._cpp_answer("sized", handle)

    def holes(self):
        """Extract holes without entering the preserved body.

        Returns
        -------
        Layer
            One polygon per hole.
        """
        from davinci._cppops import _kind

        if _kind(self) != "polygon":
            raise TypeError(f"holes needs a polygon layer or polygon reference, this one is {self.lay_type!r}")
        source = self._p2_operand()
        handle = _kernel.port_p2_raw_holes(source) if self._raw else source.holes()
        return self._cpp_answer("holes", handle, merged=False)

    def split_if(self, expression, variables=None):
        """Partition native rows, measuring bent placements per integer image.

        Parameters
        ----------
        expression : str
            Predicate program.
        variables : dict, optional
            Caller scalar variables.
        """
        from davinci.expressions import compile_expression

        self._require_kind("polygon")
        if variables is not None and not isinstance(variables, dict):
            raise TypeError(f"split_if takes variables as a dict, got {type(variables).__name__}")
        self._p2_operand(False)
        tree = compile_expression(expression).tree
        source, kept, rejected, props = _expression_partition(self, tree, variables)
        merged = None if self._clean else False
        left = self._p2_reference("split_if", source, kept, source.select(kept), merged)
        right = self._p2_reference("split_if", source, rejected, source.select(rejected), merged)
        if props is not None:
            left._props = _kernel._p2_select_props(props, kept)
            right._props = _kernel._p2_select_props(props, rejected)
        return left, right

    def _p2_properties(self, mapping, name):
        """Copy geometry handles and remap property names at the interface.

        Parameters
        ----------
        mapping : dict
            Old names to new names in assignment order.
        """
        from davinci.cpproute import count_route
        from davinci._cppops import _kind
        from davinci.layer import Layer
        from davinci.props import Props

        kind = _kind(self)
        base, size = self._props, self.size
        if kind == "polygon":
            handle, base = self._p2_rows_props()
            size = handle.count()
        elif kind == "edge":
            handle = self._cpp_edges()
            base, size = _edge_properties(self), handle.count()
        positions = _kernel.port_p2_positions(size, owned=True)
        if kind in ("polygon", "edge"):
            out = self._p2_reference(name, handle, positions, handle,
                                     None if self._clean else False)
        else:
            out = Layer(kind + "_ref", self._layer, self._datatype, layout=self._layout)
            out._ref_base_id = self._ref_base_id if self.is_ref else self._require_registered()
            out._index_ref = (_kernel.port_p2_compose_rows(self._buffer_index_ref, positions, owned=True)
                              if self.is_ref else positions)
            out._clean, out._edge_owner_id = self._clean, self._edge_owner_id
            count_route(name)
            _reference_net_column(self, positions, out)
        fresh = Props(size)
        if base is not None:
            for old, new in mapping.items():  # loop-ok: property names
                if base.kind(old) is not None:
                    fresh.put(new, base.column(old))
        out._props = fresh if fresh else None
        return out

    def select_props(self, *keys):
        """Keep only the named columns.

        Parameters
        ----------
        keys : tuple
            Property names or name lists.
        """
        names = []
        for key in keys:  # loop-ok: property names
            names.extend(key if isinstance(key, (list, tuple)) else [key])
        return self._p2_properties({n: n for n in names}, "select_props")

    def map_props(self, mapping):
        """Remap named property columns in caller order.

        Parameters
        ----------
        mapping : dict
            Old to new names; unmapped columns are dropped.
        """
        if not isinstance(mapping, dict):
            raise TypeError(f"map_props takes a dict of old to new names, got {type(mapping).__name__}")
        return self._p2_properties(mapping, "map_props")

    def remove_props(self):
        """Return a layer without property columns.

        Returns
        -------
        Layer
            The same geometry.
        """
        return self._p2_properties({}, "remove_props")


def _relation_argument(layer, other, where, identity=False):
    """Validate relation kinds in the public interface's established order.

    Parameters
    ----------
    layer, other : Layer
        Receiver and candidate argument.
    where : str
        Relation name.
    identity : bool
        Require an edge argument for directed-edge membership.
    """
    from davinci._cppops import _kind
    from davinci.layer import Layer

    edge = _kind(layer) == "edge" and where not in (
        "covering", "not_covering", "overlapping", "not_overlapping")
    if not edge:
        layer._require_kind("polygon")
    if not isinstance(other, Layer):
        kind = "layer" if edge else "polygon layer"
        raise TypeError(f"{where} takes a {kind}, got {type(other).__name__}")
    if not edge:
        if where in ("interacting", "not_interacting") and _kind(other) == "edge":
            return
        other._require_kind("polygon")
    elif identity and _kind(other) != "edge":
        raise TypeError(f"{where} on an edge layer takes an edge layer -- an "
                        f"identity is a comparison of values, and a "
                        f"{other.lay_type!r} layer holds none of the same kind")
    elif _kind(other) not in ("edge", "polygon"):
        raise TypeError(f"{where} on an edge layer takes an edge or polygon layer, got {other.lay_type!r}")


def _relation_operands(left, right, kind, partner, name, counts):
    """Apply the documented merged semantics before native row selection.

    Parameters
    ----------
    left, right : Layer
        Input handles.
    kind, partner, name : str
        Receiver kinds and relation.
    counts : tuple
        Caller count window.
    """
    if kind == "polygon" and (left._props or left._buffer_net is not None) and not left._raw:
        left = left.merged()
    elif kind == "edge" and not left._raw:
        left = left.merged()
    if partner == "polygon" and (right._props or right._buffer_net is not None) and not right._raw:
        right = right.merged()
    elif partner == "edge":
        if name in ("inside", "not_inside", "outside", "not_outside") and not right._raw:
            right = right.merged()
        elif counts and (counts[0] != 1 or len(counts) == 2):
            right = right.merged()
    return left, right


def _expression_partition(layer, tree, variables):
    """Evaluate stored shapes, then project their selected row identities.

    Parameters
    ----------
    layer : Layer
        Polygon receiver.
    tree : tuple
        Parsed predicate syntax.
    variables : dict or None
        Caller scalar parameters.
    """
    from davinci._cppcmds import projected_deep
    from davinci.cpproute import _key

    props = layer._props
    if not layer._cpp_hollow() and projected_deep(layer._source):
        local, image_props, images = layer._p3_predicate_operand()
        if images is None:
            keep = _kernel.port_p2_expression_rows(local, tree, props, variables, layer._dbu(), owned=True)
            sizes, x, y, original = _kernel._p2_predicate_images(layer._source)
            source = _kernel.Region.from_rings(_key(layer), x, y, sizes, merge=False)
            selected = _kernel.port_p2_membership_positions(original, keep, owned=True)
            rejected = _kernel.port_p2_membership_positions(original, keep, True, owned=True)
            props = _kernel._p2_select_props(props, original) if props is not None else None
        else:
            source, props, original = local, image_props, images
            # one evaluation answers both sides: the rejected rows are every row not kept
            selected, rejected = _kernel.port_p2_expression_partition(
                source, tree, props, variables, layer._dbu(), original=original, stored_rows=layer.size, owned=True)
    else:
        source = layer._p2_operand(False)
        selected, rejected = _kernel.port_p2_expression_partition(source, tree, props, variables, layer._dbu(),
                                                                  owned=True)
    return source, selected, rejected, props


def _counts(counts, where):
    """Validate the public inclusive count spelling.

    Parameters
    ----------
    counts : tuple
        Zero, one or two plain integer bounds.
    where : str
        Public relation name.
    """
    if len(counts) > 2:
        raise TypeError(f"{where} takes one layer and at most two counts -- got {len(counts)} counts")
    for value in counts:  # loop-ok: two bounds
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{where}: a count is a plain integer -- got {value!r}")
        if value < 1:
            raise ValueError(f"{where}: count argument must be a positive, non-zero number -- got {value}")
    return (counts[0] if counts else 1,
            counts[1] if len(counts) == 2 else (1 << 63) - 1)


def _polygon_boolean(left, right, op, name):
    """Preserve native stored, reached and deferred boolean answers.

    Parameters
    ----------
    left, right : Layer
        Polygon operands.
    op, name : str
        Operation and public spelling.
    """
    from davinci._cppcmds import _boolean_of
    from davinci._cppparted import parted_union
    from davinci.cpproute import region_of

    if left._props is None and right._props is None:
        local = _single_cell_boolean(left, right, op, name)
        if local is not None:
            return local
    if not left._raw and not right._raw and left._props is None and right._props is None:
        if op in ("and", "not"):
            near = left._cpp_boolean_near(right)
            if near is not None:
                pieces, merged = _boolean_of(*near, op)
                return left._cpp_answer(name, pieces, merged=merged)
        kept = _native_boolean_in_cells(left, right, op, name)
        if kept is not None:
            return kept
        if op in ("and", "not"):
            # THE ARGUMENT'S REGION IS READ, NOT KEPT (region_of), as 1.2.0's
            # _cpp_boolean did (python/davinci/_cppcmds.py:2483 at tag v1.2.0):
            # an audited deep read hands a region built for this reader and
            # stays deep. Kept, it made the read flat for every later
            # boolean: the GF180 setup's `natcomp = nat & comp` kept comp's
            # region, so each table worker's `poly2 - comp` (PL.3a) was no
            # deep pair and was answered flat (+1.6 GB, 54 s against 22 s).
            split = left._cpp_answer_split(name, region_of(right), op)
            if split is not None:
                return split
    if (left._raw or right._raw) and _deep_pair(left, right):
        handle = _kernel.port_p2_source_boolean(left._cpp_rows_region(), right._cpp_rows_region(), op)
        return left._cpp_answer(name, handle, merged=False)
    # A crossing of sloped edges must be rounded once, in a sweep of the
    # original contours; a separate operand merge would round it first.
    mine, theirs, rows = _boolean_operands(left, right)
    if op == "or":
        parted = parted_union(left, name, mine, theirs)
        if parted is not None:
            return parted
    if rows is None:
        pieces, merged = _boolean_of(mine, theirs, op)
    else:
        pieces, merged = _contour_boolean(rows, mine, theirs, op)
    return left._cpp_answer(name, pieces, merged=merged)


def _contour_boolean(rows, mine, theirs, operation):
    """Hand both operand forms to the compiled boolean of original contours.

    Parameters
    ----------
    rows : tuple of Region
        The two operands' rows as drawn.
    mine, theirs : Region
        The same operands merged.
    operation : str
        Boolean spelling.

    Returns
    -------
    tuple
        ``(pieces, merged)`` as :func:`davinci._cppcmds._boolean_of`.
    """
    return _kernel.port_p2_contour_boolean(rows[0], rows[1], mine, theirs, operation)


def _boolean_operands(left, right):
    """The merged operands, and the rows as drawn where sloped edges need them.

    Parameters
    ----------
    left, right : Layer
        Polygon operands.

    Returns
    -------
    tuple
        ``(mine, theirs, rows)``: the merged regions, and ``rows`` -- both
        operands' rows as drawn -- where :func:`_swept_as_drawn` holds (the
        compiled boolean sweeps the groups holding a sloped edge as drawn
        and reads the rest merged); None otherwise, and the merged operands
        answer.
    """
    from davinci.cpproute import region_of

    # the argument's region read, not kept: 1.2.0's
    # `mine, theirs = self._cpp_region(), region_of(other)`
    # (python/davinci/_cppcmds.py:2486 at tag v1.2.0; see _polygon_boolean)
    mine, theirs = left._cpp_region(), region_of(right)
    if mine.is_empty() or theirs.is_empty() or not _swept_as_drawn(left, right):
        return mine, theirs, None
    return mine, theirs, (left._cpp_rows_region(), right._cpp_rows_region())


def _swept_as_drawn(left, right):
    """Whether a boolean sweeps its two operands as drawn.

    Only a crossing of sloped edges rounds, so only rows with a sloped edge
    can answer differently from their merge. And only DRAWN rows -- shapes
    read from the layout, a join, a raw layer -- are contours of the design:
    a command's answer has its crossings rounded already, and swept against
    drawn rows its rounded edge meets the drawn edge it came from at a
    shallow angle, where the sweep puts a vertex the reference does not have
    (on the flat IHP synth slice ``(passiv & dfpad) & topmetal2`` left
    (35.524,15.270) on a sloped pad edge, and the Pad.dR spacing check
    answered 93 markers the reference does not). So: two flat operands,
    both drawn, with a sloped edge among their rows -- tested in compiled
    code over the rows' own columns, before any merge is built (a merge
    built here would take the reach split's place).

    Parameters
    ----------
    left, right : Layer
        Polygon operands.
    """
    from davinci.cpproute import JoinedRows
    from davinci.layout import design_is_flat

    sides = (left, right)
    if any(side._layout is not None and not design_is_flat(side._layout) for side in sides):  # loop-ok: two
        return False
    if not all(side._raw or side._is_read() or isinstance(side, JoinedRows) for side in sides):  # loop-ok: two
        return False
    return any(_kernel.port_p2_rows_sloped(*side._host_row_vertices()[:3]) for side in sides)  # loop-ok: two


def _single_cell_boolean(left, right, op, name):
    """Decide crossings in the common cell when it has exactly one image.

    Parameters
    ----------
    left, right : Layer
        Polygon reads or references into them, without properties or nets.
    op, name : str
        Operation and public spelling.
    """
    from davinci._cppcmds import _boolean_of
    from davinci.cpproute import _key
    from davinci.placement import can_flatten_natively, host_plan

    a, b = left._source, right._source
    if (a is None or b is None or a._layout is None or a._layout is not b._layout
            or not can_flatten_natively(a._layout)
            or left._buffer_net is not None or right._buffer_net is not None):
        return None
    if (a.is_ref or b.is_ref or left._raw or right._raw) and op not in ("and", "not"):
        return None
    acols, bcols = _local_read_columns(a), _local_read_columns(b)
    if acols is None or bcols is None:
        return None
    plan = host_plan(a._layout)
    cell = _kernel.port_p2_single_cell(plan, acols[4], bcols[4])
    # only the regularity is read: the retained placement columns are not gathered
    if cell < 0 or not _kernel.retained_plan_regular(plan, acols[4], bcols[4]):
        return None
    # A reference or raw side makes the preserved deep clip answer each
    # source item separately on both sides, including overlapping items.
    per_source = left._raw or right._raw or a.is_ref or b.is_ref
    arings = _kernel.port_p2_window_rings(*acols[:4], owned=True)
    brings = _kernel.port_p2_window_rings(*bcols[:4], owned=True)
    first = _kernel.Region.from_rings(_key(left), *arings, merge=False)
    second = _kernel.Region.from_rings(_key(right), *brings, merge=False)
    if per_source:
        handle = _kernel.port_p2_source_boolean(first, second, op)
    else:
        # The merged operands answer (1.2.0's form); where a sloped edge
        # is present, the groups holding one are swept as drawn instead.
        mine = _kernel.Region.from_rings(_key(left), *arings, merge=True)
        theirs = _kernel.Region.from_rings(_key(right), *brings, merge=True)
        if _kernel.port_p2_has_sloped_edge(first) or _kernel.port_p2_has_sloped_edge(second):
            handle = _contour_boolean((first, second), mine, theirs, op)[0]
        else:
            handle = _boolean_of(mine, theirs, op)[0]
    projected = _kernel.port_p2_project_region(a._layout, handle, int(plan["ident"][cell]))
    return left._cpp_answer(name, projected, merged=False)


def _local_read_columns(source):
    """Borrow stored read columns and gather reference windows in compiled code.

    Parameters
    ----------
    source : Layer
        Polygon owner or reference into an original layout read.
    """
    from davinci.cpproute import _host

    base = source._refbase()
    if base is None:
        if not source._is_read():
            return None
        x, y, starts, sizes = source._x, source._y, source._offsets, source._sizes
        owners = source.polygon_array.cell_trans_id
    else:
        if not base.is_original:
            return None
        x, y, starts, sizes = base.x, base.y, base.offsets, base.sizes
        owners = base.polygon_array.cell_trans_id
    x, y, starts, sizes, owners = (_host(c) for c in (x, y, starts, sizes, owners))  # loop-ok: five buffers
    if base is None:
        return x, y, starts[:-1], sizes, owners
    rows = _host(source._index_ref)
    return (x, y, *(_kernel.port_p2_compose_rows(c, rows, owned=True)
                    for c in (starts, sizes, owners)))  # loop-ok: three buffers


def _polygon_join(left, right):
    """Join native polygon rows and their aligned columns.

    Parameters
    ----------
    left, right : Layer
        Operands.
    """
    from davinci._cppcmds import _joined_to_empty, _route_join
    from davinci._cpphier import hier_join
    from davinci.cpproute import CppLayer, count_route

    if not left._raw and not right._raw and left._props is None and right._props is None:
        kept = _joined_to_empty(left, right)
        if kept is not None:
            count_route("join")
            return kept
        kept = hier_join(left, right)
        if kept is not None:
            count_route("join")
            return kept
        kept = _deep_join(left, right)
        if kept is not None:
            count_route("join")
            return kept
        return _route_join(left, right, native_only=True)
    right = CppLayer.adopt(right)
    a, ap = left._p2_rows_props()
    b, bp = right._p2_rows_props()
    out = left._cpp_answer("join", a.boolean(b, "join"), merged=False)
    if ap is not None or bp is not None:
        out._props = _concat_properties(ap, a.count(), bp, b.count())
    return out


def _deep_join(left, right):
    """Two deep reads (or one and an empty layer) joined in their cells, from host columns; or None.

    Parameters
    ----------
    left, right : Layer
        Polygon operands without properties, neither raw.

    Returns
    -------
    CppLayer or None
        A registered deep-generated owner of both sides' stored rows, this
        side's first, each row untouched and with its own variant, when
        ``_deep_pair_wanted(left, right, empty_ok=True)`` -- 1.2.0's join
        rule (its body's deep join); None otherwise, off a CPU run, without
        an open core layout, or where a side's rows carry no attribution or
        the two coordinate widths differ.

    Notes
    -----
    WHY: the booleans over the join stay deep only if the join does. A join
    answered as the route's flat rows is no deep operand, so the ``-`` after
    it merged the whole join flat: on greyhound_09 the cont table's Cnt.c
    ``act_nsram.join(activ_mask) - digibnd_drw`` took the join's 13.3 M flat
    points through a flat merge and boolean, +1.0 GB at Cnt.a-Cnt.d's peak
    (1,818 vs 1,245 MiB private), where 1.2.0 lifts the ``-`` in the cells.
    A join relates no row to another, so no resolve is needed: each column
    is concatenated in C++ (``port_p2_join_column``). O(rows + vertices).
    """
    from davinci._cppcmds import _deep_pair_wanted
    from davinci._native_builders import host_attributed_rows
    from davinci._runcontext import device_word
    from davinci.cpproute import CppLayer
    from davinci.placement import can_flatten_natively, host_plan

    if not _deep_pair_wanted(left, right, empty_ok=True):
        return None
    mine, theirs = (side if getattr(side, "_source", None) is None else side._source
                    for side in (left, right))  # loop-ok: two
    core = mine._layout
    if device_word() != "cpu" or core is None or theirs._layout is not core or not can_flatten_natively(core):
        return None
    plan = host_plan(core)
    a, b = host_attributed_rows(mine, plan), host_attributed_rows(theirs, plan)
    if a is None or b is None or a[0].dtype != b[0].dtype:
        return None
    out = _deep_owner_of_columns(mine, *(_kernel.port_p2_join_column(p, q, owned=True) for p, q in zip(a, b)))  # loop-ok: four
    out._raw = left._raw
    return CppLayer.adopt(out)


def _deep_owner_of_columns(like, x, y, sizes, variants):
    """Existing rows with their variants as a registered deep-generated owner, untouched.

    Parameters
    ----------
    like : Layer
        The layer whose numbers, layout and kept plan the owner takes.
    x, y : numpy.ndarray
        The vertices, each row in its variant's frame.
    sizes, variants : numpy.ndarray
        Vertices and variant per row.

    Returns
    -------
    Layer
        The owner, ``deep_rows`` set, registered as generated; the layout's
        plan kept with it while it still fits.
    """
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer

    counts = _kernel._p2_registry_ids(sizes)
    owners = _kernel._p2_registry_ids(variants)
    made = Layer.from_vertices(like.layer, like.datatype, x, y, sizes,
                               polygon_array=PolygonArray(owners, counts), layout=like._layout)
    made._deep_rows = True
    made._in_cells = False
    try:
        kept = object.__getattribute__(like, "_plan")
    except AttributeError:
        kept = None
    if kept is not None and kept.get("n_ct") == made._nct():
        from davinci.layer import keep_plan

        keep_plan(made, kept)
    made._register(like._layout.store, is_original=False)
    return made


def _merged_by_construction(layer):
    """Whether an edge layer's rows are merged edges by how they were made.

    Parameters
    ----------
    layer : Layer
        An admitted edge layer, hollow or full.

    Returns
    -------
    bool
        True for the edges of a merged polygon set (the outline slot
        ``to_edges`` sets) and for an edge merge's answer or a selection of
        one (:func:`davinci.layer.edges_known_merged`); False otherwise,
        which only costs the merged read's first step.
    """
    from davinci.cpproute import _set_slot
    from davinci.layer import edges_known_merged

    return _set_slot(layer, "_outline") is True or edges_known_merged(layer)


def _edge_properties(layer):
    """Project a deep edge layer's property rows with its geometry.

    Parameters
    ----------
    layer : Layer
        An admitted edge layer.
    """
    if layer._props is not None and layer._source is not None and layer._rings is not None:
        return _kernel._p2_select_props(layer._props, layer._rings)
    return layer._props


def _edge_join(left, right):
    """Join native edge rows, provenance and properties.

    Parameters
    ----------
    left, right : Layer
        Operands.
    """
    a, b = left._cpp_edges(), right._cpp_edges()
    handle = _kernel.port_p2_edges(a, b, "join")
    out = left._cpp_answer("join", handle, kind="edge")
    _edge_join_metadata(left, right, out)
    if left._props is not None or right._props is not None:
        out._props = _concat_properties(_edge_properties(left), a.count(), _edge_properties(right), b.count())
    return out


def _pair_join(left, right):
    """Join native edge-pair rows with each side's symmetry flags.

    Parameters
    ----------
    left, right : Layer
        Operands.
    """
    from davinci.cpproute import count_route
    from davinci.layer import Layer
    from davinci.props import joined_props

    pairs = _kernel.PairRows.from_array(left.edge_pair_array).join(right.edge_pair_array)
    out = Layer("edge_pair", left._layer, left._datatype, edge_pair_array=pairs, layout=left._layout)
    out._register(left._layout.store, is_original=False)
    if left._props is not None or right._props is not None:
        out._props = joined_props(left, right)
    count_route("join")
    return out


def _concat_properties(left, nl, right, nr):
    """Concatenate already aligned native property handles.

    Parameters
    ----------
    left, right : Props or None
        Input stores.
    nl, nr : int
        Geometry row counts.
    """
    from davinci.props import Props

    return (left if left is not None else Props(nl)).concat(
        right if right is not None else Props(nr))


def _deep_edge_input(source, *, key=None):
    """Hand edge buffers and native placement tables to the projection kernel.

    Parameters
    ----------
    source : Layer
        Edge owner or reference in cell frames.
    """
    base = source._refbase()
    holder = source if base is None else base
    own = getattr(holder, "edge_variants", None) if base is not None else source._edge_variants
    ea = source.edge_array
    if own is None:
        polygon = holder.polygon_array if base is not None else source._polygon_array
        own = _kernel.port_p2_compose_rows(_kernel._p2_row_slot(polygon, "cell_trans_id"),
                                           _kernel._p2_row_slot(ea, "poly_id"), owned=True)
    elif source.is_ref:
        own = _kernel.port_p2_compose_rows(own, _kernel._p2_row_slot(source, "_index_ref"), owned=True)
    rows = _kernel._p2_array_edge_table(ea, owned=True)
    return _kernel.port_p2_project_edges(source._layout, rows, own, key=key)


def _edge_join_metadata(left, right, out):
    """Retain edge provenance in its original row space.

    Parameters
    ----------
    left, right, out : Layer
        Join inputs and its native geometry answer.
    """
    from davinci.arrays import EdgeArray
    from davinci.cpproute import _copy_slots
    from davinci.layer import Layer

    a, b = left.edge_array, right.edge_array
    aid, bid = _kernel._p2_row_slot(a, "poly_id"), _kernel._p2_row_slot(b, "poly_id")
    if left._source is not None and left._rings is not None:
        aid = _kernel.port_p2_compose_rows(aid, left._rings, owned=True)
    if right._source is not None and right._rings is not None:
        bid = _kernel.port_p2_compose_rows(bid, right._rings, owned=True)
    same = (left._edge_owner_id == right._edge_owner_id
            if left._edge_owner_id is not None or right._edge_owner_id is not None
            else (left._layer, left._datatype) == (right._layer, right._datatype))
    ids = _kernel.port_p2_join_column(aid, bid, same, owned=True)
    out._cpp_materialise()
    array = out._edge_array
    full = Layer("edge", out._layer, out._datatype,
                 edge_array=EdgeArray(ids, array.x1, array.y1, array.x2, array.y2), layout=out._layout)
    full._edge_owner_id = left._edge_owner_id
    full._register(out._layout.store, is_original=False)
    _copy_slots(full, out)


def _deep_pair(left, right):
    """Whether the existing deep boolean contract retains source items.

    Parameters
    ----------
    left, right : Layer
        Boolean operands.
    """
    from davinci import flatness

    if left._layout is None or left._layout is not right._layout:
        return False
    return flatness.prefers_deep(left) or flatness.prefers_deep(right)


def _shared_join(left, right):
    """Keep disjoint references in their original row space.

    Parameters
    ----------
    left, right : Layer
        Operands whose row spaces may coincide.
    """
    from davinci.layer import Layer

    if not left._lay_type.startswith("polygon"):
        return None
    if not (left.is_ref and right.is_ref and left._ref_base_id == right._ref_base_id):
        return None
    if left._props is not None or right._props is not None:
        return None
    first = left._reference_index()
    second = right._reference_index()
    rows = _kernel.port_p2_join_indices(first, second, owned=True)
    if rows is None:
        return None
    out = Layer(left._lay_type, left._layer, left._datatype, layout=left._layout)
    out._ref_base_id, out._index_ref = left._ref_base_id, rows
    out._edge_owner_id, out._clean = left._edge_owner_id, left._clean and right._clean
    out._raw = left._raw
    return out


def _native_net_values(layer):
    """Align native net identifiers with a projected receiver's row space.

    Parameters
    ----------
    layer : Layer
        Receiver carrying a net column.
    """
    from davinci._cppcmds import projected_deep
    from davinci.placement import _stored_rings, layout_tree, _memory_box_bytes

    values = layer._buffer_net
    if layer._source is not None and layer._rings is not None and layer._lay_type.startswith("edge"):
        return _kernel.port_p2_compose_rows(values, layer._rings, owned=True)
    if not layer._cpp_hollow() and projected_deep(layer._source):
        columns = _stored_rings(layer._source)
        _, _, _, rows = layout_tree(layer._layout).expand(
            *columns, with_source=True, host=True, threads=1, budget=_memory_box_bytes())
        return _kernel.port_p2_compose_rows(values, rows, owned=True)
    return values


def _reference_net_column(layer, rows, out):
    """Keep selected net identifiers exact across a native reference.

    Parameters
    ----------
    layer, out : Layer
        Input and result.
    rows : object
        Selected native row positions.
    """
    if layer._buffer_net is not None:
        out._net = _kernel.port_p2_compose_rows(_native_net_values(layer), rows, owned=True)
        out._net_frame = layer._net_frame


def _merged_net_column(layer, source, merged, out, contributors=None):
    """Keep the first source net of each native merge component.

    Parameters
    ----------
    layer, out : Layer
        Receiver and result.
    source, merged : Region
        Native source rows and merged polygons.
    contributors : P2Contributors, optional
        The merge's contributor groups when the caller holds them.
    """
    if layer._buffer_net is None:
        return
    values = _native_net_values(layer)
    rows = _kernel.port_p2_merge_members(source, merged, contributors, owned=True)
    out._net = _kernel.port_p2_compose_rows(values, rows, owned=True)
    out._net_frame = layer._net_frame


#: The parts project only the argument's rows near the subject when the subject's edges are at
#: most the argument's placed rows over this: measured, the windowed walk takes 0.65 of the
#: whole projection's time at 10,000 windows over 2 M placed rows and 0.95 at 250,000 (K / R =
#: 1/8), 1.21 at 1/4; it writes only the kept rows at any ratio.
_NEAR_BREAK_EVEN = 8

#: How the parts read the argument's rows for their cuts: the whole flat projection, only the
#: rows near the subject's edges, or none at all for a subject without edges (counted for the
#: tests).
CUTTING_PROJECTIONS = {"whole": 0, "near": 0, "none": 0}


def _cutting_rows(argument, edges):
    """The argument's rows as drawn, as the ring stream the parts cut with; or None.

    Parameters
    ----------
    argument : CppLayer
        The clipping polygons, not raw.
    edges : Edges
        The subject edges.

    Returns
    -------
    tuple or None
        ``((x, y, sizes), whole)``: the rows at the layout's own width -- the
        rows ``_cpp_rows_region`` makes its ring set of (``_bridged_rows``'s
        ``_flat_rows``), without that set or the int64 copy -- for a deep
        argument and a small subject only the rows near the subject
        (:func:`_rows_near_subject`); and whether they are all of them (then
        their box covers the argument's merge). None for a layer a command
        produced (its rows' handle is already a set) or one holding no rows;
        the parts then clip with ``_cpp_rows_region``.
    """
    from davinci._cppcmds import _checked_carrier, _flat_rows, _holds_no_rows

    source = argument._source
    if argument._cpp_hollow() or source is None or _holds_no_rows(source):
        return None
    _checked_carrier(source)
    near = _rows_near_subject(source, edges)
    if near is not None:
        CUTTING_PROJECTIONS["near"] += 1
        return near, False
    CUTTING_PROJECTIONS["whole"] += 1
    x, y, sizes, _clockwise, _apart = _flat_rows(source)
    return (x, y, sizes), True


#: Argument cutters kept beside the one used last hold at most this fraction of the process's
#: memory box (:func:`_cutter_budget`), as the hierarchical views' kept parts do
#: (``_cpphier_parts.PART_SHARE``): at the GF180 deck's 10 GB box 160 MiB a worker, where its
#: poly2 table keeps comp's, about 6 MB, cut nine times.
CUTTER_SHARE = 64
# id(argument) -> [weakref to it, its ClipCutters (None: cut once so far, or released; False: never
# kept), their bytes], least recently used first.
_CUTTERS = _kernel._CutterBook()
#: What each parts call did with its argument's cutters: the argument's first cut (nothing kept),
#: cutters found and kept, cutters taken as kept, cutters found but larger than the budget alone
#: (used once, never kept), or no cutters (a stream past int32). Counted for the tests.
CUTTER_COUNTS = {"first": 0, "built": 0, "held": 0, "too_large": 0, "refused": 0}


def _cutter_budget():
    """Bytes of argument cutters kept in this process: its memory box over CUTTER_SHARE.

    Returns
    -------
    int
        ``placement._memory_box_bytes() // CUTTER_SHARE``, read when cutters
        are kept, so the run's own ceiling decides.
    """
    return _kernel._cache_memory_share(CUTTER_SHARE)


def _argument_cutters(argument, material):  # kept: weak references, callbacks, counters and records are Python state
    """The argument's cutters for the parts, kept from its second cut on; or None.

    Parameters
    ----------
    argument : CppLayer
        The clipping polygons, not raw.
    material : Region
        Their merge.

    Returns
    -------
    ClipCutters or None
        Every cutting segment and raw vertex that can add a cut, found from
        all of the argument's rows (``_kernel.port_p2_clip_cutters``); None
        on the argument's first cut, for one holding no rows, and where the
        cutters cannot be found -- the parts then project its rows as before.

    Notes
    -----
    WHY: GF180 poly2 cuts comp nine times (``X.to_edges().inside_part(comp)``),
    and each cut projected comp's rows and gathered its cutters again, 0.5 to
    4.5 s a cut on caravel_1800ff8e, though only the final near-subject filter
    depends on the subject. KEPT FROM THE SECOND CUT: greyhound gatpoly cuts
    Activ once, and its cutters are 226 MB; comp's are 6 MB. KEPT BESIDE THE
    LAYER, NOT ON IT: a weak reference keys the record, which goes with the
    argument, and nothing is set on the layer, so no route decision sees it.
    Past :func:`_cutter_budget` the least recently used are released (found
    again by their next cut); cutters larger than the budget alone are used
    for the cut that found them and never kept.
    """
    import weakref

    key = id(argument)
    entry = _CUTTERS.get(key)
    if entry is None or entry[0]() is not argument:
        _CUTTERS[key] = [weakref.ref(argument, functools.partial(_forget_cutters, key)), None, 0]
        CUTTER_COUNTS["first"] += 1
        return None
    if entry[1] is False:
        return None
    _CUTTERS.move_to_end(key)
    if entry[1] is not None:
        CUTTER_COUNTS["held"] += 1
        return entry[1]
    try:
        rows = _all_rows(argument)
    except NotImplementedError:
        # a projection refused: the near rows may still be projected, as before
        rows = None
    cutters = None if rows is None else _kernel.port_p2_clip_cutters(rows, material)
    del rows
    if cutters is None:
        CUTTER_COUNTS["refused"] += 1
        entry[1] = False
        return None
    _keep_cutters(key, entry, cutters)
    return cutters


def _forget_cutters(key, ref):  # kept: the weak-reference callback of a Python record, read from this module
    """Drop the record of an argument that is gone (only while it is still this one's).

    Parameters
    ----------
    key : int
        The argument's id.
    ref : weakref.ref
        The dead reference.
    """
    if _CUTTERS.get(key, (None,))[0] is ref:
        del _CUTTERS[key]


def _keep_cutters(key, entry, cutters):
    """Keep ``cutters`` in ``entry``; release the least recently used others past :func:`_cutter_budget`.

    Parameters
    ----------
    key : int
        The argument's id, its record ``entry``.
    entry : list
        ``[weakref, cutters, bytes]``.
    cutters : ClipCutters
        Its cutters, just found: never kept when larger than the budget alone.

    Notes
    -----
    The walk is ``_kernel._cache_keep_cutters``, given this module's namespace: the budget, the
    counts and the registry are read from it where the walk uses them.
    """
    _kernel._cache_keep_cutters(globals(), key, entry, cutters)


def _all_rows(argument):
    """All of the argument's rows as drawn, the stream :func:`_cutting_rows` takes whole; or None.

    Parameters
    ----------
    argument : CppLayer
        The clipping polygons, not raw.

    Returns
    -------
    tuple or None
        ``(x, y, sizes)``; None for a layer a command produced or one holding
        no rows (as :func:`_cutting_rows`).
    """
    from davinci._cppcmds import _checked_carrier, _flat_rows, _holds_no_rows

    source = argument._source
    if argument._cpp_hollow() or source is None or _holds_no_rows(source):
        return None
    _checked_carrier(source)
    x, y, sizes, _clockwise, _apart = _flat_rows(source)
    return x, y, sizes


def _rows_near_subject(source, edges):
    """A deep argument's rows whose images touch a subject edge's box, for a small subject; or None.

    Parameters
    ----------
    source : Layer
        The argument's polygon rows.
    edges : Edges
        The subject edges.

    Returns
    -------
    tuple or None
        ``(x, y, sizes)`` of the kept images, as drawn (``route_projection``
        with ``own_frame=False`` and the edges' boxes as windows: the walk
        drops every placement no box reaches). None when the subject's edges
        pass the argument's placed rows over :data:`_NEAR_BREAK_EVEN` (the
        whole projection is then the cheaper walk), when the rows cannot be
        counted, or for an argument whose rows are its own flat columns
        (nothing to project).

    Notes
    -----
    EXACT: a raw row cuts a subject edge only at one of its vertices on the
    edge or where one of its edges crosses it, both inside the edge's box,
    so a row whose box misses every edge's box cuts nothing; the clip's
    material is the argument's whole merge, as before. WHY: GF180 PL.7_LV's
    ``nom_gate.to_edges().inside_part(comp)`` projected all of comp for a
    few gate edges (+200 MiB, 1.6 s, where 1.2.0 projected nothing).
    Memory: 32 B per subject edge for the windows, then the kept rows.
    """
    from davinci._cppcmds import _flat_row_count, projected_deep
    from davinci.placement import route_projection

    if source._lay_type != "polygon" or not projected_deep(source):
        return None
    count, placed = int(edges.count()), _flat_row_count(source)
    if placed is None or count * _NEAR_BREAK_EVEN > placed:
        return None
    # each subject edge's box, read from the edge set itself (no int64 copy of its rows)
    windows = _kernel.port_p2_edge_windows(edges)
    try:
        sizes, x, y = route_projection(source, own_frame=False, windows=windows)[:3]
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f"the flat projection is refused: {exc}") from exc
    return x, y, sizes


def _held_material(argument):
    """The argument's merged region the route already keeps, for edge parts.

    Parameters
    ----------
    argument : CppLayer
        The clipping polygons.

    Returns
    -------
    Region or None
        The merged region the routed commands read (``region_of``), so the
        parts classify against it instead of merging the rows once more;
        None for a raw argument or one the route cannot bridge (the clip
        merges its rows then).
    """
    from davinci.cpproute import region_of

    if argument._raw:
        return None
    try:
        return region_of(argument)
    except (NotImplementedError, OSError):
        return None


def _routed_merge_view(layer):
    """The receiver's merged region as a view, its rows built only when first read.

    Parameters
    ----------
    layer : Layer
        Unqualified polygon receiver of an open layout, without properties
        or nets.

    Returns
    -------
    MergedView or None
        The view kept as the receiver's ``_mview`` (the same one on every
        call); None when the route cannot build the merged region (the merge
        in the cells answers then).

    Notes
    -----
    A routed command reads its receiver through the merged region, so
    ``layer.merged().interacting(...)`` costs the merged region once, as it
    did before the port (``cpproute.MergedView``, ``_cppfilters`` ``merged``
    of release 1.2.0). Merging a deep receiver in its cells first made the
    next routed command flatten and merge that answer again: on
    SG13G2Top_11 Pad.fR_M1's metal1 merge (499,557 rows in the cells) was
    projected to 827,284 rows in 278 s.
    """
    from davinci.cpproute import MergedView, _set_slot, count_route, region_of

    if layer._layout is None:
        return None
    kept = _set_slot(layer, "_mview")
    if kept is not None and kept._valid:
        # A VIEW ALREADY KEPT -- by an earlier call, or the owner a routed
        # selection made over the same merged region -- is handed back.
        count_route("merged")
        return kept
    try:
        # THE SAME HANDLE the routed commands read (`region_of`), so their
        # selections name this view as their owner.
        region = region_of(layer)
    except (OSError, NotImplementedError):
        return None
    if region is None or not region.exportable():
        return None
    view = MergedView.over(layer, region)
    object.__setattr__(layer, "_mview", view)
    count_route("merged")
    return view


def _native_merge_view(layer):
    """Retain a native merge's row identity for the receiver's lifetime.

    Parameters
    ----------
    layer : Layer
        Unqualified polygon receiver without properties.
    """
    from davinci.cpproute import _set_slot, count_route

    cached = _set_slot(layer, "_mview")
    if cached is not None and cached._valid:
        count_route("merged")
        return cached
    out = native_merge_rows(layer)
    object.__setattr__(layer, "_mview", out)
    out._kept_as_view = True
    return out


def native_merge_rows(layer):
    """The receiver's merged polygons as rows: in the cells when deep, else flat.

    Parameters
    ----------
    layer : Layer
        Unqualified polygon receiver without properties or nets.

    Returns
    -------
    Layer
        The merged rows, not kept on the receiver: what a command that reads
        merged ROWS (a generator) takes, where ``merged()`` answers the routed
        commands with a view over the flat merged region.
    """
    out = _native_merge_in_cells(layer)
    if out is not None:
        return out
    handle = _native_merged_handle(layer)
    _merge_answer_width(layer, handle)
    out = layer._cpp_answer("merged", handle)
    if layer._layout is None:
        from davinci.layer import Layer

        width = layer._source.coord_dtype if layer._source is not None else "int64"
        stream = _kernel.frame_run_width(handle, width, _from_region=True)
        out = Layer.from_vertices(layer.layer, layer.datatype, *stream)
        out._clean = True
    return out


def _native_merged_handle(layer):
    """Keep an arithmetic refusal visible to existing scalar budget guards.

    Parameters
    ----------
    layer : Layer
        Native polygon receiver.
    """
    try:
        return layer._cpp_region()
    except NotImplementedError as error:
        if isinstance(error.__cause__, OverflowError):
            raise OverflowError(str(error.__cause__)) from error
        raise


def _merge_answer_width(layer, handle):
    """Refuse an unrepresentable merge while its caller can retain raw rows.

    Parameters
    ----------
    layer : Layer
        Receiver whose layout determines the public coordinate width.
    handle : Region
        Native merged geometry, queried only for its scalar bounds.
    """
    if layer._layout is None or getattr(layer._layout, "coord_width", "int32") == "int64":
        return
    box = handle.bbox()
    if box is not None and (min(box) < -(1 << 31) or max(box) >= 1 << 31):
        raise OverflowError("the route's merge does not fit the run's int32 width")


def _native_merge_in_cells(layer, counted=True, projected=True):
    """Keep a compiled deep merge in the frames it resolves in.

    Parameters
    ----------
    layer : Layer
        Unqualified polygon receiver without properties.
    counted : bool
        Count a ``merged`` route answer; False when a merged view, already
        counted when ``merged()`` handed it out, builds its rows.
    projected : bool
        Where the compiled merge in the cells declines (a bending
        placement), answer with the merge of the placed rows attributed to
        the top; False answers None there instead, for a caller whose
        preserved deep merge merges in the cell frame and then places.
    """
    from davinci import flatness
    from davinci._cppcmds import _host_deep_merge
    from davinci.cpproute import count_route
    from davinci._native_builders import host_deep_generated
    from davinci.placement import host_plan

    source = layer._source
    if source is None or not flatness.prefers_deep(source):
        return None
    answer = _host_deep_merge(source)
    if answer is None and not projected:
        return None
    if answer is None:
        # The native projection handles bending placements. Its merged rows
        # are resolved in the top frame and retain that explicit attribution.
        handle = layer._cpp_region()
        plan = host_plan(source._layout)
        frames = _kernel.port_p2_constant(handle.count(), int(plan["top"]), owned=True)
        stream = _kernel._p2_region_pins(handle)
        answer = host_deep_generated(source, plan, stream, frames, coordinate_dtype=source.coord_dtype)
    answer._clean = True
    if counted:
        count_route("merged")
    return answer


def _native_labelled_merge_in_cells(layer):
    """Merge a deep net-carrying receiver in the cells its groups resolve in.

    Parameters
    ----------
    layer : Layer
        Unqualified polygon receiver with a net column and no properties.

    Returns
    -------
    Layer or None
        A deep-generated owner of the merged polygons, each carrying the net
        of the rows it was merged from; None when the receiver is not deep or
        its plan, rows or resolve are not taken natively (the flat labelled
        merge answers then).

    Notes
    -----
    The rows resolve at halo zero on the exact contact map, so whatever one
    polygon merges is in one frame; ``port_p2_labelled_merge`` merges and
    labels every frame in one compiled call. Memory: the rows once more while
    resolving, then the merged answer and one label per ring.
    """
    from davinci import _cppresolve
    from davinci.cpproute import _key, count_route
    from davinci._native_builders import host_deep_generated
    from davinci._runcontext import resolve_threads

    held = _labelled_deep_rows(layer)
    if held is None:
        return None
    source, plan, combined, labels = held
    got = _cppresolve.resolved(combined, 0, owned=True)
    if got is None:
        return None
    rx, ry, rs, frame, pid = got
    stream, out_frame, out_label, _why = _kernel.port_p2_labelled_merge(
        _key(source), rx, ry, rs, frame, pid, labels, resolve_threads(), owned=True)
    if stream is None:
        return None
    answer = host_deep_generated(source, plan, stream, out_frame, coordinate_dtype=plan["s_dx"].dtype)
    answer._net = out_label
    answer._net_frame = layer._net_frame
    answer._clean = True
    count_route("merged")
    return answer


def _labelled_deep_rows(layer):
    """Bind a deep net-carrying receiver's stored rows for the native resolve.

    Parameters
    ----------
    layer : Layer
        Polygon receiver with a net column.

    Returns
    -------
    tuple or None
        ``(source, plan, rows, labels)``: the product layer, its retained
        placement plan, one owner over its attributed rows and the net label
        of each row; None when the receiver is not deep on a CPU run, its plan
        bends, or its rows or labels cannot be attributed.
    """
    from davinci import _cppresolve, flatness
    from davinci.arrays.polygon import PolygonArray
    from davinci._native_builders import host_attributed_rows
    from davinci._runcontext import device_word
    from davinci.layer import Layer
    from davinci.placement import can_flatten_natively

    source = layer._source
    if (source is None or layer._buffer_net is None or layer._cpp_hollow() or device_word() != "cpu"
            or source._layout is None or not can_flatten_natively(source._layout)
            or not flatness.prefers_deep(source)):
        return None
    plan = _cppresolve.operand_plan(source)
    rows = host_attributed_rows(source, plan) if plan.get("_regular", True) else None
    if rows is None or rows[0].dtype != plan["s_dx"].dtype:
        return None
    x, y, sizes, owners = rows
    labels = _kernel._p2_label_ids(layer._buffer_net, sizes.shape[0])
    if labels is None:
        return None
    variants, counts = _kernel.generate_owner_columns(sizes, owners)
    combined = Layer.from_vertices(source.layer, source.datatype, x, y, sizes, layout=source._layout,
                                   polygon_array=PolygonArray(variants, counts))
    return source, plan, combined, labels


def _native_boolean_in_cells(left, right, op, name):
    """Retain existing native stored-row answers before admitting new forms.

    Parameters
    ----------
    left, right : Layer
        Polygon operands.
    op, name : str
        Native operation and public route name.
    """
    from davinci._cppcmds import _answered_in_cells, _host_deep_union, _holds_no_rows
    from davinci.cpproute import count_route
    from davinci.layout import design_is_flat

    if left._raw or right._raw or left._props is not None or right._props is not None:
        return None
    if (left._layout is not None and left._layout is right._layout and design_is_flat(left._layout)
            and not any(side._source is not None and _holds_no_rows(side._source)
                        for side in (left, right))  # loop-ok: two operands
            and _swept_as_drawn(left, right)):
        return None
    answer = None
    if op == "or" and left._source is not None and right._source is not None:
        sources = left._source, right._source
        if any(getattr(side, "_deep_rows", False) for side in sources):  # loop-ok: two operands
            answer = _host_deep_union(*sources)
            if answer is not None:
                answer._clean = True
    if answer is None:
        answer = _answered_in_cells(left, right, op, native_only=True)
    if answer is not None:
        count_route(name)
    return answer


def _native_sized_in_cells(layer, parsed):
    """Keep the existing compiled per-frame sizing form without body fallback.

    Parameters
    ----------
    layer : Layer
        Polygon receiver.
    parsed : tuple
        Integer offsets and corner mode.
    """
    from davinci import _cppresolve, flatness
    from davinci._cppfilters import _shrunk_from_held
    from davinci.cpproute import _key, count_route
    from davinci._native_builders import host_deep_generated
    from davinci.placement import can_flatten_natively, host_plan

    source = layer._source
    if (source is None or layer._raw or layer._props is not None
            or source.is_ref or not flatness.prefers_deep(source)
            or not can_flatten_natively(source._layout)):
        return None
    shrunk = _shrunk_from_held(layer, *parsed)
    if shrunk is not None:
        return layer._cpp_answer("sized", shrunk)
    plan = host_plan(source._layout)
    dx, dy, mode = parsed
    if not _kernel.port_p2_regular_sizing(plan, dx, dy):
        return None
    got = _cppresolve.resolved(source, 2 * max(dx, dy, 0), owned=True)
    if got is None:
        return None
    x, y, sizes, frame, _ = got
    answer, out_frame, _ = _kernel.sized_per_frame(_key(layer), x, y, sizes, frame, dx, dy, mode, owned=True)
    if answer is None:
        return None
    result = host_deep_generated(source, plan, answer, out_frame)
    count_route("sized")
    return result


def _route(name, method):
    """Respect the run's route while keeping native refusals explicit.

    Parameters
    ----------
    name : str
        Public command name.
    method : callable
        Native interface.
    """
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        """Execute the selected route.

        Returns
        -------
        object
            The command result.
        """
        from davinci._cppcmds import enter_command as enter, leave_command as leave
        from davinci.cpproute import _on_route_host

        self._check()
        scope = enter()
        try:
            return _on_route_host(method, (self, *args), kwargs)
        except TypeError as error:
            from davinci.cpproute import _ORIGINAL

            original = _ORIGINAL.get("xor" if name == "__xor__" else name)
            if original is not None and str(error).startswith(method.__qualname__ + "("):
                raise TypeError(str(error).replace(method.__qualname__, original.__qualname__, 1)) from None
            raise
        finally:
            leave(scope)

    from davinci._flatlog import routed_command

    return routed_command(name, call)


for _name in COMMANDS:  # loop-ok: public command names
    if _name in Mixin.__dict__:
        setattr(Mixin, _name, _route(_name, getattr(Mixin, _name)))
