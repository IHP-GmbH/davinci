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
"""``davinci.arrays``: the five column blocks a Layer hands out.

THE PROPERTY THAT DEFINES THEM is stated in the package docstring:
none of these classes imports numpy or any other array library. A column's length is
``shape[0]`` whatever produced it, so the class carries an engine view
without knowing what made it. That is what ``TestContainerAgnostic``
asserts, because it is the kind of invariant that decays the first time
someone reaches for ``np.asarray`` inside one of them to fix an
unrelated thing.

They hold no geometry of their own and compute nothing, so the tests
are short by design. What is worth checking is the arithmetic they DO
carry -- ``size`` off the right column, ``BBoxArray.of``'s occupancy
check -- and that each carries no attribute it did not declare.
"""

import numpy as np
import pytest

from davinci.arrays import (BBoxArray, EdgeArray, EdgePairArray,
                            InteractionArray, PolygonArray, TextArray)
from _deliberate import set_header

# The container kind every block must work over: a layer's columns are
# numpy arrays on the C++ route. A parameter rather than a constant so
# the test ids stay what they were.
CONTAINERS = ["numpy"]


def col(values, kind, dtype="int32"):
    """One column, in the container the case asks for.

    Parameters
    ----------
    values : sequence
        The values.
    kind : str
        ``"numpy"``.
    dtype : str, optional
        ``"int32"``, ``"int64"`` or ``"bool"``.

    Returns
    -------
    numpy.ndarray
        The column.
    """
    assert kind == "numpy"
    return np.asarray(values, {"int32": np.int32, "int64": np.int64,
                               "bool": bool}[dtype])


@pytest.fixture(params=CONTAINERS)
def kind(request):
    """Run each test over the container kind.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the parameter.

    Returns
    -------
    str
        ``"numpy"``.
    """
    return request.param


class TestPolygonArray:
    """Per-polygon facts about the rings."""

    def _make(self, kind, n=3):
        """A PolygonArray of ``n`` polygons.

        Parameters
        ----------
        kind : str
            Container kind.
        n : int, optional
            Polygon count.

        Returns
        -------
        PolygonArray
            The block.
        """
        return PolygonArray(col(list(range(n)), kind, "int64"),
                            col([4] * n, kind, "int64"),
                            col([True] * n, kind, "bool"),
                            col([False] * n, kind, "bool"))

    def test_size_and_len_agree(self, kind):
        block = self._make(kind, 3)
        assert block.size == 3
        assert len(block) == 3

    def test_empty(self, kind):
        block = self._make(kind, 0)
        assert block.size == 0 and len(block) == 0

    def test_optional_columns_may_be_absent(self, kind):
        block = PolygonArray(col([0, 1], kind, "int64"),
                             col([4, 5], kind, "int64"))
        assert block.size == 2
        assert block.ortho is None and block.ring is None

    def test_repr_names_the_count(self, kind):
        assert "3" in repr(self._make(kind, 3))

    @pytest.mark.parametrize("form", ["stored", "pinned", "external"])
    def test_repr_observes_ring_without_settling(self, kind, form):
        from davinci import _kernel

        table = PolygonArray(col([0, 1, 2], kind), col([4, 4, 4], kind))
        assert repr(table) == "<PolygonArray polygons=3 derived=no with_holes=->"
        flags = col([True, False, True], kind, "bool")
        if form == "stored":
            table.ring = flags
        elif form == "pinned":
            table.ring = _kernel.facade_column(flags, _native=True)
        else:
            table._ring = flags[::-1]
        table.ortho = flags
        assert repr(table) == "<PolygonArray polygons=3 derived=yes with_holes=2>"
        ring = table.ring
        table.defer_facts(lambda: pytest.fail("repr forced polygon facts"))
        ring[0] = False
        assert repr(table) == "<PolygonArray polygons=3 derived=pending with_holes=1>"
        set_header(ring, shape=(1, 3))
        with pytest.raises(TypeError, match="^expected a one-dimensional numeric column$"):
            repr(table)

    def test_it_declares_its_columns(self, kind):
        """Two writable columns and two facts computed together on first access."""
        block = PolygonArray(col([3], kind), col([4], kind))
        calls = []

        def facts():
            calls.append(True)
            return col([False], kind, "bool"), col([True], kind, "bool")

        block.defer_facts(facts)
        block.cell_trans_id[0] = 5
        block.vertex_count[0] = 7
        assert (block.cell_trans_id[0], block.vertex_count[0]) == (5, 7)
        assert not calls and not hasattr(block, "__dict__")
        assert len(PolygonArray.__slots__) == 5
        assert isinstance(PolygonArray.ortho, property)
        assert isinstance(PolygonArray.ring, property)
        assert block.ring.tolist() == [True] and block.ortho.tolist() == [False]
        assert calls == [True]


class TestEdgeArray:
    """An edge layer's segments."""

    def _make(self, kind, n=2, dtype="int32"):
        """An EdgeArray of ``n`` edges.

        Parameters
        ----------
        kind : str
            Container kind.
        n : int, optional
            Edge count.
        dtype : str, optional
            Coordinate width.

        Returns
        -------
        EdgeArray
            The block.
        """
        z = col([0] * n, kind, dtype)
        return EdgeArray(col(list(range(n)), kind, "int64"), z, z, z, z)

    def test_size_and_len_agree(self, kind):
        assert self._make(kind, 2).size == 2
        assert len(self._make(kind, 2)) == 2

    def test_dtype_is_the_coordinate_width(self, kind):
        assert "int32" in str(self._make(kind, 2, "int32").dtype)
        assert "int64" in str(self._make(kind, 2, "int64").dtype)

    def test_repr_shows_count_and_width(self, kind):
        text = repr(self._make(kind, 2))
        assert "EdgeArray" in text and "edges=2" in text
        assert "int32" in text

    def test_empty(self, kind):
        assert self._make(kind, 0).size == 0


class TestEdgePairArray:
    """A two-edge check's output."""

    def _make(self, kind, n=2):
        """An EdgePairArray of ``n`` pairs.

        Parameters
        ----------
        kind : str
            Container kind.
        n : int, optional
            Pair count.

        Returns
        -------
        EdgePairArray
            The block.
        """
        z = col([0] * n, kind)
        return EdgePairArray(z, z, z, z, z, z, z, z)

    def test_size_and_len_agree(self, kind):
        assert self._make(kind, 2).size == 2
        assert len(self._make(kind, 2)) == 2

    def test_repr_shows_count_and_width(self, kind):
        text = repr(self._make(kind, 2))
        assert "EdgePairArray" in text and "pairs=2" in text
        assert "int32" in text

    def test_it_holds_eight_columns_and_the_symmetric_flag(self):
        assert len(EdgePairArray.__slots__) == 9
        assert self._make("numpy", 2).symmetric is None

    def test_empty(self, kind):
        assert self._make(kind, 0).size == 0


class TestTextArray:
    """Labels: columns, plus the one decoded field."""

    def _make(self, kind, strings=("A", "BB"), counter=None):
        """A TextArray over ``strings``.

        Parameters
        ----------
        kind : str
            Container kind.
        strings : tuple, optional
            The label strings the thunk will produce.
        counter : list, optional
            Appended to each time the thunk runs, so a test can see
            how often it did.

        Returns
        -------
        TextArray
            The block.

        Notes
        -----
        ``strings`` is a CALLABLE, not a list. The labels live in a
        C++ container that cannot be viewed, so the block holds a thunk
        and builds the list once, on demand -- unlike every coordinate
        column beside it, which is a zero-copy view.
        """
        n = len(strings)

        def build():
            if counter is not None:
                counter.append(1)
            return list(strings)

        return TextArray(col(list(range(n)), kind, "int64"),
                         col([0] * n, kind), col([0] * n, kind), build)

    def test_size_and_len_agree(self, kind):
        assert self._make(kind).size == 2
        assert len(self._make(kind)) == 2

    def test_text_builds_the_strings(self, kind):
        assert self._make(kind).text == ["A", "BB"]

    def test_the_strings_are_not_built_until_asked_for(self, kind):
        """Reading coordinates must cost nothing extra.

        The whole point of the thunk: a caller that wants label
        POSITIONS should not pay to decode text it never reads.
        """
        calls = []
        block = self._make(kind, counter=calls)
        assert block.size == 2
        assert int(block.x[0]) == 0
        assert calls == []
        assert block.text == ["A", "BB"]
        assert calls == [1]

    def test_the_strings_are_built_only_once(self, kind):
        calls = []
        block = self._make(kind, counter=calls)
        assert block.text == block.text == ["A", "BB"]
        assert calls == [1]

    def test_dtype_is_the_coordinate_width(self, kind):
        assert "int32" in str(self._make(kind).dtype)

    def test_repr_shows_count_and_width(self, kind):
        text = repr(self._make(kind))
        assert "TextArray" in text and "texts=2" in text

    def test_empty(self, kind):
        assert self._make(kind, ()).size == 0


class TestBBoxArray:
    """Per-variant boxes, and the occupancy flag that guards them."""

    def _make(self, kind, has=(True, False, True)):
        """A BBoxArray whose second variant is empty by default.

        Parameters
        ----------
        kind : str
            Container kind.
        has : tuple, optional
            Occupancy per variant.

        Returns
        -------
        BBoxArray
            The block.
        """
        n = len(has)
        return BBoxArray(col([0, 10, 20][:n], kind),
                         col([1, 11, 21][:n], kind),
                         col([2, 12, 22][:n], kind),
                         col([3, 13, 23][:n], kind),
                         col(list(has), kind, "bool"))

    def test_size_and_len_agree(self, kind):
        assert self._make(kind).size == 3
        assert len(self._make(kind)) == 3

    def test_of_returns_an_occupied_box(self, kind):
        assert self._make(kind).of(0) == (0, 1, 2, 3)
        assert self._make(kind).of(2) == (20, 21, 22, 23)

    def test_of_returns_none_for_an_empty_variant(self, kind):
        """An unoccupied variant has no box, not a zero one.

        A (0, 0, 0, 0) would be a degenerate box AT THE ORIGIN, which
        is a real place a shape can be; None is the only answer that
        cannot be mistaken for geometry.
        """
        assert self._make(kind).of(1) is None

    def test_repr_counts_the_occupied(self, kind):
        text = repr(self._make(kind))
        assert "BBoxArray" in text
        assert "variants=3" in text and "occupied=2" in text

    def test_repr_with_nothing_occupied(self, kind):
        assert "occupied=0" in repr(self._make(kind, (False, False)))

    def test_empty(self, kind):
        assert self._make(kind, ()).size == 0


class TestContainerAgnostic:
    """The property the package exists to keep."""

    def test_no_array_module_imports_an_array_library(self):
        """Stated in the package docstring; asserted here.

        A column's length is ``shape[0]`` whatever produced it. The day
        one of these reaches for ``np.asarray`` to fix something
        unrelated, the classes stop being plain containers and nothing
        else says so.
        """
        import os

        import davinci.arrays as arrays
        root = os.path.dirname(os.path.abspath(arrays.__file__))
        offenders = []
        for name in sorted(os.listdir(root)):        # loop-ok: fixed
            if not name.endswith(".py"):
                continue
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                body = fh.read()
            if "import numpy" in body or "import torch" in body:
                offenders.append(name)
        assert offenders == []

    def test_every_block_is_exported(self):
        import davinci.arrays as arrays
        assert set(arrays.__all__) == {
            "PolygonArray", "EdgeArray", "EdgePairArray",
            "TextArray", "BBoxArray", "InteractionArray",
            "LatticeInteractionArray"}

    @pytest.mark.parametrize("cls", [PolygonArray, EdgeArray, EdgePairArray,
                                     TextArray, BBoxArray, InteractionArray])
    def test_none_carries_an_undeclared_attribute(self, cls):
        assert isinstance(cls.__slots__, tuple)
        assert "__dict__" not in cls.__dict__
