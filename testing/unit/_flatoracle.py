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
"""The four ORACLE holders of the flat command matrix.

WHY THIS FILE EXISTS. Every implemented flat command had ONE file under
``testing/performance/per_command/flat/`` that was two things bolted
together: a correctness replay of a committed KLayout 0.30.9 oracle over
small generated structures, and a wall/RSS bound on a large generated
subject. The correctness half moved HERE, into the unit suite, so it
runs on every change; the bound stayed there, where the tree is ignored
at collection time. Split 2026-09-04 on a user directive.

WHAT SPLIT WHERE. These four classes hold the ANSWER half -- load the
fixture, rebuild the case, replay the stored answer. The five perf-tree
siblings (``_group1_batch.CommandCheck``, ``_scalar_batch.ScalarCheck``,
``_builder_batch.BuilderCheck``, ``_edgeselect_batch.EdgeSelectCheck``,
``_pair_batch.PairCheck``)
now SUBCLASS these and add only ``assert_cost`` / ``assert_performance``
and the at-scale subject generators. Nothing is duplicated, so the two
halves cannot drift apart.

SIX HOLDERS, BECAUSE THERE ARE SIX KINDS OF ANSWER. A command's
result decides what there is to compare:

======================  =====================================
holder                  the answer it replays
======================  =====================================
:class:`SelectOracle`   a REFERENCE over the receiver's rows,
                        compared as a bbox multiset
:class:`ScalarOracle`   a scalar, a box or a bool -- record
                        equality, exact by construction
:class:`BuilderOracle`  a LAYER THAT OWNS ITS COORDINATES --
                        row count, area in dbu^2, four corners
:class:`EdgeOracle`     a set of EDGES, compared as a sorted
                        ``(x1, y1, x2, y2)`` list with
                        DIRECTION included
:class:`PairOracle`     a multiset of EDGE PAIRS -- two edges
                        and a symmetry flag per marker, in the
                        reference's own lesser/greater order
:class:`PairConversionOracle`
                        a CHECK'S ANSWER CONVERTED -- one
                        polygon per pair as exact rings, the
                        merged command answer as three
                        integers, or one edge per pair
======================  =====================================

A SIXTH, BY INHERITANCE. :class:`EdgeBooleanOracle` is
:class:`EdgeOracle` over group 6's case -- the edge arm of ``and`` and
``not``, whose receivers are polygon layers' boundaries -- and differs
from it in nothing but where the receivers come from.

THE THIRD PARTICIPANT. A stored KLayout answer is a second opinion, not
the standard: the standard is what the CONSTRUCTED geometry predicts.
Where the two engines disagree, the fixture carries both numbers and
:mod:`_flatdivergence` carries the adjudication -- which side matches
the prediction, and why. Nothing here silently prefers the reference.
"""

import _cmdbuilders as cb
import _cmdedgebool as cx
import _cmdedges as ce
import _cmdpairconv as pcv
import _cmdpairs as cp
import _cmdselects as cs
import _scalarcases as sc


class SelectOracle:
    """One select command's committed oracle, replayed.

    The answer is a REFERENCE over the receiver's rows, so what is
    compared is the bbox MULTISET plus the assertion that the answer
    names rows rather than copying them.
    """

    __slots__ = ("command", "variants", "oracle", "answers")

    def __init__(self, command, variants):
        """Load one command's immutable fixture.

        Parameters
        ----------
        command : str
            Public ``Layer`` method name.
        variants : tuple of int
            MATRIX rows owned by the command.
        """
        self.command = command
        self.variants = tuple(variants)
        self.oracle = cs.load(command)
        self.answers = cs.answers(self.oracle)

    def replay(self, root):
        """Rebuild every committed case in a temporary directory.

        Parameters
        ----------
        root : str
            Writable temporary directory.

        Returns
        -------
        dict
            Fixture key to generated layout path.
        """
        return cs.replay(self.oracle, root)

    def ids(self):
        """Readable pytest ids for all measured answers.

        Returns
        -------
        list of str
            Case, container, and reference label.
        """
        return cs.ids(self.answers)

    def assert_matrix(self):
        """The fixture covers every owned MATRIX row.

        Returns
        -------
        None
            Assertions are the result.
        """
        measured = {int(answer["var"]) for _, answer in self.answers}
        assert tuple(self.oracle["vars"]) == self.variants
        assert measured == set(self.variants)
        assert self.oracle["klayout"] == "0.30.9"
        assert all(answer["log"] > 0 for _, answer in self.answers)

    def assert_answer(self, pair, paths):
        """Replay one stored KLayout answer through davinci.

        Parameters
        ----------
        pair : tuple
            ``(case, answer)`` from the committed fixture.
        paths : dict
            Generated fixture layouts.

        Returns
        -------
        None
            Exact bbox-multiset equality is asserted.
        """
        case, answer = pair
        got = cs.run(self.command, case, answer, paths)
        assert cs.boxes(got) == answer["bboxes"]
        assert len(got.index_ref) == int(got.size)


class ScalarOracle:
    """One reduction's committed oracle, replayed.

    There is no answer layer and no index to check: the comparison is
    record equality against an integer numerator and its scale, or four
    integer corners and an explicit empty flag.
    """

    __slots__ = ("command", "variants", "oracle")

    def __init__(self, command, variants):
        """Load one command's fixture.

        Parameters
        ----------
        command : str
            ``area``, ``bbox`` or ``is_empty``.
        variants : tuple of int
            MATRIX rows this command owns.
        """
        self.command = command
        self.variants = tuple(variants)
        self.oracle = sc.load(command)

    def assert_matrix(self):
        """The fixture is the projection it claims, covering its rows.

        Returns
        -------
        None
            Assertions are the result.
        """
        assert self.oracle["command"] == self.command
        assert self.oracle["reference"] == {"tool": "klayout",
                                            "version": "0.30.9"}
        assert len(self.oracle["variants"]) == len(self.variants)
        assert len(self.oracle["layouts"]) == 5
        assert self.oracle["source"]["schema"] == 1
        assert len(self.oracle["source"]["manifest_sha256"]) == 64

    def records(self):
        """Every committed layout record, in fixture order.

        Returns
        -------
        list of dict
            The layout entries.
        """
        return self.oracle["layouts"]

    def ids(self):
        """Readable pytest ids for the committed layouts.

        Returns
        -------
        list of str
            One file name per record.
        """
        return [record["file"] for record in self.records()]

    def source(self, record, root):
        """One committed layout, rebuilt and read.

        Parameters
        ----------
        record : dict
            A layout record.
        root : str
            Writable temporary directory.

        Returns
        -------
        davinci.layer.Layer
            The owning polygon layer of the source layer.
        """
        return sc.source(self.oracle, record, root)

    def receivers(self, root):
        """The four polygon receiver shapes of the eight-ring case.

        Parameters
        ----------
        root : str
            Writable temporary directory.

        Returns
        -------
        list of tuple
            ``(fact, layer)`` pairs.
        """
        owner = self.source(sc.case_record(self.oracle), root)
        return sc.receivers(owner, self.oracle)


class BuilderOracle:
    """One builder's committed oracle, replayed.

    The answer OWNS its coordinates, so three exact integers say
    whether it is right: how many rows, how much area in dbu^2, and
    where the box is. No float is stored and none is compared.
    """

    __slots__ = ("command", "keys", "oracle", "adjudicated")

    def __init__(self, command, keys, adjudicated=None):
        """Bind one command's fixture.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        keys : tuple of str
            The variant categories this command owns.
        adjudicated : dict, optional
            Variant to the area gap in dbu^2 it is held to, for a
            recorded difference from the reference. NOT a waiver:
            the row count and the bounding box still match exactly, and
            the gap may not grow.
        """
        self.command = command
        self.keys = tuple(keys)
        self.adjudicated = dict(adjudicated or {})
        self.oracle = cb.load(command)

    def assert_matrix(self):
        """Every variant this command owns is in its fixture.

        Returns
        -------
        None
            The assertion is the result.
        """
        stored = set(self.oracle["variants"])
        assert stored == set(self.keys), (
            f"{self.command}: fixture carries {sorted(stored)} but the "
            f"battery claims {sorted(self.keys)}")

    def receivers(self, root, container="gds"):
        """The three source layers, from the committed case.

        Parameters
        ----------
        root : str
            Writable temporary directory.
        container : str, optional
            Which container to rebuild.

        Returns
        -------
        tuple
            ``(a, b, edges)``.
        """
        layout = cb.opened(self.oracle, root, container)
        return cb.receivers(self.oracle, layout)

    def assert_answer(self, key, layer, edges=False):
        """One variant against its stored reference answer.

        Parameters
        ----------
        key : str
            The variant category.
        layer : davinci.layer.Layer
            What the command returned.
        edges : bool, optional
            True for an edge result, which carries only a row count.

        Returns
        -------
        None
            The assertion is the result.
        """
        got, want = cb.agrees(layer, self.oracle["variants"][key], edges)
        gap = self.adjudicated.get(key)
        if gap is None:
            assert got == want, f"{self.command} {key}"
            return
        assert got["count"] == want["count"], f"{self.command} {key} count"
        assert got["bbox"] == want["bbox"], f"{self.command} {key} bbox"
        assert abs(got["area_dbu2"] - want["area_dbu2"]) <= gap, (
            f"{self.command} {key}: the recorded difference grew")


class EdgeOracle:
    """One edge command's committed oracle, replayed.

    AN EDGE HAS NO AREA, so counting is not enough and neither is a
    box: two engines that disagree about WHICH edges survive can still
    agree about how many and about the extent. Every assertion compares
    the sorted ``(x1, y1, x2, y2)`` list in dbu, DIRECTION INCLUDED --
    the reference's own ``in`` is direction-sensitive, so normalising
    the endpoints would hide a real class of difference.
    """

    __slots__ = ("command", "categories", "oracle")

    def __init__(self, command, categories):
        """Bind one command's edge fixture.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        categories : tuple of str
            The variant categories this command owns.
        """
        self.command = command
        self.categories = tuple(categories)
        self.oracle = ce.load(command)

    def assert_matrix(self):
        """Every variant this command owns is in its fixture.

        Returns
        -------
        None
            The assertion is the result.
        """
        stored = {row["category"] for row in self.oracle["answers"]}
        assert stored == set(self.categories), (
            f"{self.command}: fixture carries {sorted(stored)} but the "
            f"battery claims {sorted(self.categories)}")

    def receivers(self, root, container="gds"):
        """The five source layers, from the committed case.

        Parameters
        ----------
        root : str
            Writable temporary directory.
        container : str, optional
            Which container to rebuild.

        Returns
        -------
        dict
            From :func:`_cmdedges.receivers`.
        """
        return ce.receivers(self.oracle,
                            ce.opened(self.oracle, root, container))

    def assert_answers(self, layers):
        """Every stored variant, replayed against the engine.

        Parameters
        ----------
        layers : dict
            From :meth:`receivers`.

        Returns
        -------
        None
            The assertion is the result.
        """
        for record in self.oracle["answers"]:            # loop-ok: args
            got = ce.edges_of(ce.call(record, layers))
            assert got == record["edges"], (
                f"{self.command} {record['category']}: "
                f"{len(got)} edges against {record['count']}")


class EdgeBooleanOracle(EdgeOracle):
    """The edge arm of ``and`` and ``not``, replayed.

    THE SAME COMPARISON AS :class:`EdgeOracle` -- the sorted edge list,
    direction included -- over group 6's own case, whose receivers are
    the boundary edges of polygon layers rather than group 5's five
    subjects. Only the receivers differ, so only they are overridden.
    """

    __slots__ = ()

    def __init__(self, command, categories):
        """Bind one command's edge-BOOLEAN fixture.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        categories : tuple of str
            The variant categories this command owns.

        Notes
        -----
        ITS OWN MANIFEST, not :mod:`_cmdedges`'s. The same two commands
        carry a SECOND edge oracle -- group 14's clip, an edge receiver
        with a polygon argument -- under the shared name, so this one
        is loaded through :mod:`_cmdedgebool`.
        """
        self.command = command
        self.categories = tuple(categories)
        self.oracle = cx.load(command)

    def receivers(self, root, container="gds"):
        """The three polygon layers and their derived edge layers.

        Parameters
        ----------
        root : str
            Writable temporary directory.
        container : str, optional
            Which container to rebuild.

        Returns
        -------
        dict
            From :func:`_cmdedgebool.receivers`.
        """
        return cx.receivers(self.oracle,
                            cx.opened(self.oracle, root, container))


class PairOracle:
    """One distance check's committed oracle, replayed.

    THE ANSWER IS THE EDGE-PAIR MULTISET: two edges with their direction
    and a symmetry flag per marker, which is the reference's own
    identity for a marker -- ``(first)|(second)`` for a symmetric pair
    in lesser/greater order, ``(first)/(second)`` otherwise. Every
    assertion compares the sorted nine-column rows in dbu; the
    single-layer EDGE-receiver categories, which the reference writes
    in its scanner's order, are compared with the two edges sorted.
    """

    __slots__ = ("command", "categories", "oracle")

    def __init__(self, command, categories):
        """Bind one command's pair fixture.

        Parameters
        ----------
        command : str
            Which command's fixture to load.
        categories : tuple of str
            The variant categories this command owns.
        """
        self.command = command
        self.categories = tuple(categories)
        self.oracle = cp.load(command)

    def assert_matrix(self):
        """Every variant this command owns is in its fixture.

        Returns
        -------
        None
            The assertion is the result.
        """
        stored = {row["category"] for row in self.oracle["answers"]}
        assert stored == set(self.categories), (
            f"{self.command}: fixture carries {sorted(stored)} but the "
            f"battery claims {sorted(self.categories)}")

    def receivers(self, root, container="gds"):
        """The four receivers, from the committed case.

        Parameters
        ----------
        root : str
            Writable temporary directory.
        container : str, optional
            Which container to rebuild.

        Returns
        -------
        dict
            From :func:`_cmdpairs.receivers`: ``a``, ``b`` merged
            polygons, ``ae``, ``be`` their merged edges.
        """
        return cp.receivers(self.oracle,
                            cp.opened(self.oracle, root, container))

    def assert_answers(self, layers):
        """Every stored variant, replayed against the engine.

        Parameters
        ----------
        layers : dict
            From :meth:`receivers`.

        Returns
        -------
        None
            The assertion is the result.
        """
        for record in self.oracle["answers"]:            # loop-ok: args
            got = cp.pairs_of(cp.call(record, layers), record["unordered"])
            assert got == record["pairs"], (
                f"{self.command} {record['category']}: "
                f"{len(got)} pairs against {record['count']}")


class PairConversionOracle:
    """One edge-pair conversion's committed oracle, replayed.

    THE ANSWER IS A CHECK'S ANSWER CONVERTED: every record names one of
    group 7's checks and one of the three accessors applied to what it
    produced. A raw ``polygons`` record is the reference's one-polygon-
    per-pair region against the kernel's rings, exact sequences; a
    merged one is the command's answer as three exact integers and the
    straight-through-vertex-free rings; an edge record is a direction-
    sensitive multiset under the split its producer allows. See
    :mod:`_cmdpairconv`.
    """

    __slots__ = ("command", "categories", "oracle", "adjudicated")

    def __init__(self, command, categories, adjudicated=None):
        """Bind one command's conversion fixture.

        Parameters
        ----------
        command : str
            ``polygons``, ``first_edges`` or ``second_edges``.
        categories : tuple of str
            The variant categories this command owns.
        adjudicated : dict, optional
            Merged categories held to davinci's own measured numbers,
            each recorded in ``_flatdivergence``.
        """
        self.command = command
        self.categories = tuple(categories)
        self.adjudicated = dict(adjudicated or {})
        self.oracle = pcv.load(command)

    def assert_matrix(self):
        """Every variant this command owns is in its fixture.

        Returns
        -------
        None
            The assertion is the result.
        """
        stored = {row["category"] for row in self.oracle["answers"]}
        assert stored == set(self.categories), (
            f"{self.command}: fixture carries {sorted(stored)} but the "
            f"battery claims {sorted(self.categories)}")

    def receivers(self, root, container="gds"):
        """The four receivers, from the committed case.

        Parameters
        ----------
        root : str
            Writable temporary directory.
        container : str, optional
            Which container to rebuild.

        Returns
        -------
        dict
            From :func:`_cmdpairconv.receivers`.
        """
        # The unit suite's session case, not a fresh one: the twenty
        # producers behind these answers cost a second or two each, and
        # the per-record replays already ran them. `root` is unused.
        del root
        return pcv.session_receivers(container)

    def assert_answers(self, layers):
        """Every stored variant, replayed against the engine.

        Parameters
        ----------
        layers : dict
            From :meth:`receivers`.

        Returns
        -------
        None
            The assertion is the result.
        """
        for record in self.oracle["answers"]:            # loop-ok: args
            pcv.assert_record(record, layers, self.adjudicated)
