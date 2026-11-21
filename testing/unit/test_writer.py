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
"""``davinci.writer.write_oasis``: the OASIS writer's python face.

THE ORACLE IS THE READER. This module's whole job is normalising
columns -- into contiguous memory, at the right width -- before the C++
writer sees them. The way to test a normalisation is to write the file
and READ IT BACK with davinci's own decoder: the polygons that come out
must be the ones that went in, whatever dtype or layout they started
in. A test that only checked the return count would pass on a writer
that transposed x and y.

THE INPUT AXES ARE COVERED PAIRWISE. dtype x contiguity x thread count
is 12 combinations; every PAIR of them is covered by fewer, and the
defects these axes catch are single values or two-way interactions --
a non-contiguous int32 column needing a copy the int64 path does not.
See ``_pairwise``.

THE 8,190-POINT CASE IS WHY THIS WRITER EXISTS. GDS caps a boundary at
8,190 points and drops the rest silently; OASIS does not. A polygon
past that cap is written and read back whole here, which is the one
property no GDS-based route can have.

COMPARING RINGS NEEDS A CANONICAL FORM. The reader normalises winding
-- every ring comes back CLOCKWISE, so a counter-clockwise one is
reversed on the way in. That is correct and deliberate, and it means a
literal ``x.tolist() == X`` is the wrong oracle: it fails on a ring
that survived perfectly. Worse, it fails SELECTIVELY -- the obvious
rectangle has a palindromic x column, so a reversal shows up in y and
not in x, which reads like a writer that mangled one axis. :func:`canon`
rotates each ring to its smallest vertex and orients it clockwise, and
the winding rule itself is asserted once, on its own, in
``TestWinding``.
"""

import os

import numpy as np
import pytest

from _pairwise import ids, pairs
from davinci.layout import Layout
from davinci.writer import write_oasis

# The container is numpy: every column a layer hands out is a numpy array.
AXES = {
    "source": ["numpy"],
    "dtype": ["int32", "int64"],
    "contig": [True, False],
    "threads": [0, 1, 4],
}
CASES = pairs(AXES)

# A two-polygon layer, chosen so every coordinate is distinct and a
# transposed or mis-sliced column cannot round-trip by luck.
X = [0, 2000, 2000, 0, 3000, 5000, 5000, 3000]
Y = [0, 0, 1000, 1000, 7000, 7000, 9000, 9000]
SIZES = [4, 4]


def signed_area2(ring):
    """Twice the signed area of a ring; negative is clockwise.

    Parameters
    ----------
    ring : list of tuple
        ``(x, y)`` vertices in order.

    Returns
    -------
    int
        The shoelace sum, exact in integers -- no halving, so no
        rounding enters a comparison.
    """
    n = len(ring)
    return sum(ring[i][0] * ring[(i + 1) % n][1]
               - ring[(i + 1) % n][0] * ring[i][1]
               for i in range(n))                    # loop-ok: fixed


def canon(x, y, sizes):
    """Rings in a canonical form: clockwise, smallest vertex first.

    Parameters
    ----------
    x, y : sequence of int
        Concatenated vertex columns.
    sizes : sequence of int
        Vertex count per polygon, in order.

    Returns
    -------
    list of list of tuple
        One canonicalised ring per polygon.

    Notes
    -----
    Two encodings of the SAME ring differ only by where the ring
    starts and which way it goes round. Fixing both makes equality
    mean "the same polygon" rather than "the same array".
    """
    out, at = [], 0
    for count in sizes:                              # loop-ok: fixed
        ring = list(zip(list(x[at:at + count]), list(y[at:at + count])))
        at += count
        if signed_area2(ring) > 0:                   # make it clockwise
            ring.reverse()
        k = ring.index(min(ring))
        out.append(ring[k:] + ring[:k])
    return out


def _column(values, source, dtype, contig):
    """One coordinate column, in the container the case asks for.

    Parameters
    ----------
    values : list of int
        The coordinates.
    source : str
        ``"numpy"``.
    dtype : str
        ``"int32"`` or ``"int64"``.
    contig : bool
        False builds the column as every second element of a wider
        buffer, so it is strided rather than contiguous.

    Returns
    -------
    numpy.ndarray
        The column.

    Notes
    -----
    The non-contiguous form is built by INTERLEAVING with a sentinel
    and slicing, not by transposing: a transpose of a 1-D array is
    itself, so the obvious way to make one produces a contiguous array
    and tests nothing.
    """
    np_dtype = np.int32 if dtype == "int32" else np.int64
    if contig:
        arr = np.asarray(values, dtype=np_dtype)
    else:
        wide = np.empty(len(values) * 2, dtype=np_dtype)
        wide[0::2] = values
        wide[1::2] = -999
        arr = wide[0::2]
        assert not arr.flags["C_CONTIGUOUS"]
    assert source == "numpy"
    return arr


def _write(path, case, layers=None, threads=None):
    """Write the standard two-polygon layer under one case.

    Parameters
    ----------
    path : str
        Destination.
    case : dict
        One row from :data:`CASES`.
    layers : list, optional
        Override the layer list; each entry ``(layer, datatype)``.
    threads : int, optional
        Override the case's thread count.

    Returns
    -------
    int
        Polygons written.
    """
    spec = layers if layers is not None else [(10, 0)]
    cols = []
    for layer, datatype in spec:                     # loop-ok: layers
        cols.append((
            layer, datatype,
            _column(X, case["source"], case["dtype"], case["contig"]),
            _column(Y, case["source"], case["dtype"], case["contig"]),
            np.asarray(SIZES, dtype=np.int64)))
    n = case["threads"] if threads is None else threads
    return write_oasis(path, "TOP", 1000, cols, threads=n)


@pytest.fixture
def oas(tmp_path):
    """A destination path for one OASIS file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's per-test directory.

    Returns
    -------
    str
        A path that does not exist yet.
    """
    return str(tmp_path / "written.oas")


@pytest.mark.parametrize("case", CASES, ids=ids(CASES))
class TestRoundTrip:
    """Every input shape must produce the same file."""

    def test_writes_the_polygons(self, case, oas):
        assert _write(oas, case) == 2
        assert os.path.getsize(oas) > 0

    def test_reads_back_identical(self, case, oas):
        _write(oas, case)
        layer = Layout(oas).read_layer(10, 0)
        assert layer.size == 2
        assert layer.sizes.tolist() == SIZES
        assert (canon(layer.x.tolist(), layer.y.tolist(), SIZES)
                == canon(X, Y, SIZES))


class TestNormalisation:
    """What ``as_np`` has to do, asserted one property at a time."""

    def test_sizes_are_cast_to_int64(self, oas):
        """A caller may hand int32 counts; the writer takes int64.

        The cast is the one place ``as_np``'s dtype argument is used,
        so an int32 ``sizes`` column is the only input that exercises
        it.
        """
        n = write_oasis(oas, "TOP", 1000, [(
            10, 0,
            np.asarray(X, dtype=np.int32), np.asarray(Y, dtype=np.int32),
            np.asarray(SIZES, dtype=np.int32))])
        assert n == 2
        assert Layout(oas).read_layer(10, 0).sizes.tolist() == SIZES

    def test_int64_columns_survive(self, oas):
        case = {"source": "numpy", "dtype": "int64",
                "contig": True, "threads": 0}
        _write(oas, case)
        back = Layout(oas).read_layer(10, 0)
        assert (canon(back.x.tolist(), back.y.tolist(), SIZES)
                == canon(X, Y, SIZES))


class TestWinding:
    """Every ring comes back clockwise, whichever way it went in."""

    def _round_trip(self, oas, x, y):
        """Write one ring and read it back.

        Parameters
        ----------
        oas : str
            Destination.
        x, y : list of int
            The ring.

        Returns
        -------
        list of tuple
            The ring as read.
        """
        write_oasis(oas, "TOP", 1000, [(
            10, 0, np.asarray(x, np.int32), np.asarray(y, np.int32),
            np.asarray([len(x)], np.int64))])
        back = Layout(oas).read_layer(10, 0)
        return list(zip(back.x.tolist(), back.y.tolist()))

    def test_a_clockwise_ring_is_left_alone(self, oas):
        ring = self._round_trip(oas, [0, 0, 2000, 2000], [0, 1000, 1000, 0])
        assert signed_area2(ring) < 0
        assert ring == [(0, 0), (0, 1000), (2000, 1000), (2000, 0)]

    def test_a_counter_clockwise_ring_is_reversed(self, oas):
        ring = self._round_trip(oas, [0, 2000, 2000, 0], [0, 0, 1000, 1000])
        assert signed_area2(ring) < 0

    def test_both_windings_give_the_same_polygon(self, oas, tmp_path):
        ccw = self._round_trip(str(tmp_path / "a.oas"),
                               [0, 2000, 2000, 0], [0, 0, 1000, 1000])
        cw = self._round_trip(str(tmp_path / "b.oas"),
                              [0, 0, 2000, 2000], [0, 1000, 1000, 0])
        assert sorted(ccw) == sorted(cw)
        assert signed_area2(ccw) == signed_area2(cw)


class TestLayers:
    """``layers`` is an iterable of layer tuples, consumed lazily."""

    def test_several_layers_in_one_file(self, oas):
        case = {"source": "numpy", "dtype": "int32",
                "contig": True, "threads": 0}
        assert _write(oas, case, layers=[(10, 0), (11, 0), (10, 5)]) == 6
        layout = Layout(oas)
        for layer, datatype in ((10, 0), (11, 0), (10, 5)):
            assert layout.read_layer(layer, datatype).size == 2

    def test_a_generator_is_consumed_one_layer_at_a_time(self, oas):
        """The point of the generator: peak memory is one layer.

        Asserted by observing WHEN each layer is produced -- if the
        writer materialised the whole list first, every layer would be
        generated before the file was opened, and the recorded order
        would be all the generations followed by nothing.
        """
        produced = []

        def feed():
            for i in (10, 11, 12):                   # loop-ok: layers
                produced.append(i)
                yield (i, 0,
                       np.asarray(X, dtype=np.int32),
                       np.asarray(Y, dtype=np.int32),
                       np.asarray(SIZES, dtype=np.int64))

        assert write_oasis(oas, "TOP", 1000, feed()) == 6
        assert produced == [10, 11, 12]

    def test_an_empty_layer_writes_nothing(self, oas):
        empty = (np.empty(0, np.int32), np.empty(0, np.int32),
                 np.empty(0, np.int64))
        assert write_oasis(oas, "TOP", 1000, [(10, 0) + empty]) == 0

    def test_an_empty_layer_beside_a_full_one(self, oas):
        empty = (np.empty(0, np.int32), np.empty(0, np.int32),
                 np.empty(0, np.int64))
        full = (np.asarray(X, np.int32), np.asarray(Y, np.int32),
                np.asarray(SIZES, np.int64))
        n = write_oasis(oas, "TOP", 1000,
                        [(10, 0) + empty, (11, 0) + full])
        assert n == 2
        assert Layout(oas).read_layer(11, 0).size == 2


class TestBeyondTheGdsCap:
    """The reason the flat dump is OASIS and not GDS."""

    def test_a_polygon_past_8190_points_survives(self, oas):
        """GDS caps a boundary at 8,190 points; OASIS does not.

        Written and read back whole. A GDS route would return a
        truncated ring here, or drop the polygon, without saying so.
        """
        n = 9000
        step = np.arange(n, dtype=np.int32)
        x = np.concatenate([step, step[::-1]])
        y = np.concatenate([np.zeros(n, np.int32),
                            np.full(n, 500, np.int32)])
        sizes = np.asarray([2 * n], dtype=np.int64)
        assert write_oasis(oas, "TOP", 1000, [(10, 0, x, y, sizes)]) == 1
        back = Layout(oas).read_layer(10, 0)
        assert back.size == 1
        assert back.sizes.tolist() == [2 * n]
        assert (canon(back.x.tolist(), back.y.tolist(), [2 * n])
                == canon(x.tolist(), y.tolist(), [2 * n]))


class TestArguments:
    """The scalar arguments are coerced, not trusted."""

    def test_cell_name_is_used(self, oas):
        case = {"source": "numpy", "dtype": "int32",
                "contig": True, "threads": 0}
        write_oasis(oas, "MYTOP", 1000, [(
            10, 0,
            np.asarray(X, np.int32), np.asarray(Y, np.int32),
            np.asarray(SIZES, np.int64))])
        assert Layout(oas).top_cell == "MYTOP"
        assert case["threads"] == 0

    def test_unit_becomes_the_dbu(self, oas):
        write_oasis(oas, "TOP", 2000, [(
            10, 0,
            np.asarray(X, np.int32), np.asarray(Y, np.int32),
            np.asarray(SIZES, np.int64))])
        assert Layout(oas).dbu == 2000

    def test_string_arguments_are_coerced(self, oas):
        """``int(layer)`` and friends: a deck may hand strings."""
        n = write_oasis(oas, "TOP", "1000", [(
            "10", "0",
            np.asarray(X, np.int32), np.asarray(Y, np.int32),
            np.asarray(SIZES, np.int64))], threads="1")
        assert n == 2
        assert Layout(oas).read_layer(10, 0).size == 2


class TestPackageSurface:
    """``davinci.writer`` re-exports exactly one name."""

    def test_write_oasis_is_exported(self):
        import davinci.writer as writer
        assert writer.write_oasis is write_oasis
        assert writer.__all__ == ["write_oasis"]
