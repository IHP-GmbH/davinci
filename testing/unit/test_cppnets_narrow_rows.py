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
"""The stored row kept for each flat copy of a deep layer is int32 where the rows fit.

The expansion answers an int64 stored row per copy; the extraction keeps
those rows for every torn layer (``torn_sources``) for the whole life of its
record, so a later extension can tell a torn row from a whole one.
:func:`davinci.cppnets._narrow_rows` keeps them as int32 -- half the bytes
a copy -- and leaves them as they came where a row does not fit.

What is pinned: an expanded feed's rows and the eager expansion's rows are
int32 with the expansion's values; rows past int32 stay int64; the one-call
``rows_and_forks`` admits int32 rows and answers as for int64 ones; an
extraction and its extension answer exactly as with int64 rows (labels, torn
flags, copy labels, the torn layers' rows), and the record keeps int32 rows.

The case is ``data/antenna_hier`` (one unit placed five times): the poly,
gate and contact layers are expanded, the diode and metal are the top's own.
"""

import numpy as np
import pytest

import _cmdantenna as ca
import _cmdconn as cc
from davinci import _kernel, cppnets
from davinci.placement import _memory_box_bytes, layout_tree
from davinci.settings import settings

pytestmark = pytest.mark.host

FIXTURE = ca.load("antenna_hier")
ORDER = ["p", "g", "c", "m1", "d1"]
PAIRS = sorted({(ORDER.index(a), ORDER.index(b)) for a, b in FIXTURE["connects"]}  # loop-ok: fixed
               | {(k, k) for k in range(len(ORDER))})                                # loop-ok: fixed


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """The case opened once; the layers in ORDER."""
    layout = ca.opened(FIXTURE, str(tmp_path_factory.mktemp("narrowrows")), "gds")
    found = cc.layers(FIXTURE, layout)
    return layout, [found[name] for name in ORDER]  # loop-ok: fixed


@pytest.fixture()
def cpp_deep():
    """Every layer of this case deep; restored on exit."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def _top(layers):
    plan = cppnets._stack_plan(layers)                       # pylint: disable=protected-access
    return int(plan["ident"][int(plan["top"])])


def _feeds(layers):
    return cppnets._layer_feeds(layers, _top(layers), 1)   # pylint: disable=protected-access


def _core_rows(layout, inputs):
    """The core's own int64 stored row per copy."""
    got = layout_tree(layout).expand(*inputs, with_source=True, threads=1,
                                     budget=_memory_box_bytes(), host=True)
    return np.asarray(got[3])


class TestTheRows:
    """The kept rows are int32 with the expansion's values; rows past int32 stay."""

    def test_an_expanded_feed_keeps_int32_rows(self, opened):
        layout, layers = opened
        expanded = [feed for feed in _feeds(layers) if feed.inputs is not None]  # loop-ok: fixed
        assert expanded
        for feed in expanded:                                # loop-ok: fixed
            feed()
            assert feed.source.dtype == np.int32
            want = _core_rows(layout, feed.inputs)
            assert want.dtype == np.int64
            np.testing.assert_array_equal(feed.source, want)

    def test_the_eager_expansion_keeps_int32_rows_too(self, opened):
        layout, layers = opened
        _streams, sources, _counts, inputs = cppnets._expand_layers(layers, _top(layers), 1)  # pylint: disable=protected-access
        assert any(src is not None for src in sources)       # loop-ok: fixed
        for src, read in zip(sources, inputs):               # loop-ok: fixed
            if src is None:
                assert read is None
                continue
            assert src.dtype == np.int32
            np.testing.assert_array_equal(src, _core_rows(layout, read))

    def test_rows_past_int32_stay_as_they_came(self):
        wide = np.array([0, 3, 1 << 40, 2], dtype=np.int64)
        got = cppnets._narrow_rows(wide)                     # pylint: disable=protected-access
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, wide)
        fits = np.array([0, 3, (1 << 31) - 1, 2], dtype=np.int64)
        got = cppnets._narrow_rows(fits)                     # pylint: disable=protected-access
        assert got.dtype == np.int32
        np.testing.assert_array_equal(got, fits)
        assert cppnets._narrow_rows(np.zeros(0, dtype=np.int64)).dtype == np.int32  # pylint: disable=protected-access


class TestRowsAndForks:
    """The one-call answer admits int32 rows and answers as for int64 ones."""

    def test_the_one_call_answer_takes_int32_rows(self, opened):
        _layout, layers = opened
        feeds = _feeds(layers)
        streams = [feed() for feed in feeds]                 # loop-ok: fixed
        dense, _stats = _kernel.net_components(streams, PAIRS, 1)
        dense = np.asarray(dense)
        counts = [feed.rows for feed in feeds]               # loop-ok: fixed
        cbounds = [0]
        for feed in feeds:                                   # loop-ok: fixed
            cbounds.append(cbounds[-1] + feed.summary[0])
        narrow = [feed.source for feed in feeds]             # loop-ok: fixed
        wide = [None if s is None else np.asarray(s, dtype=np.int64) for s in narrow]  # loop-ok: fixed
        assert any(s is not None and s.dtype == np.int32 for s in narrow)  # loop-ok: fixed
        got = _kernel.port_netstack_rows_and_forks(dense, narrow, counts, cbounds, set())
        want = _kernel.port_netstack_rows_and_forks(dense, wide, counts, cbounds, set())
        assert got is not None and want is not None
        for mine, theirs in zip(got[0], want[0]):            # loop-ok: fixed
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
        np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(want[1]))
        assert bool(np.asarray(got[1]).any()), "the case has a torn row"


def _extracted(conn):
    copies = conn._copies                                    # pylint: disable=protected-access
    return (conn._n_nets, [np.asarray(lab) for lab in conn._labels],  # loop-ok: fixed  # pylint: disable=protected-access
            np.asarray(copies["comp"]), np.asarray(copies["torn"]),
            {k: np.asarray(v) for k, v in copies["torn_sources"].items()})  # loop-ok: layers


def _grown(layout, layers):
    """A connectivity extracted after two declarations, then extended by the rest."""
    conn = layout.connectivity()
    first, rest = FIXTURE["connects"][:2], FIXTURE["connects"][2:]
    for a, b in first:                                       # loop-ok: fixed
        conn.connect(layers[ORDER.index(a)], layers[ORDER.index(b)])
    conn.extract()
    before = _extracted(conn)
    for a, b in rest:                                        # loop-ok: fixed
        conn.connect(layers[ORDER.index(a)], layers[ORDER.index(b)])
    conn.extract()
    assert conn._cpp == "deep"                               # pylint: disable=protected-access
    return before, _extracted(conn), conn


class TestTheExtraction:
    """An extraction and its extension answer as with int64 rows; the record keeps int32."""

    def test_the_record_keeps_int32_rows_through_an_extension(self, opened, cpp_deep):
        layout, layers = opened
        before, after, _conn = _grown(layout, layers)
        assert before[4] and after[4], "the case has torn layers"
        for rows in (*before[4].values(), *after[4].values()):  # loop-ok: fixed
            assert rows.dtype == np.int32
        assert bool(after[3].any())

    def test_the_answers_equal_the_int64_form(self, opened, cpp_deep, monkeypatch):
        layout, layers = opened
        before, after, _conn = _grown(layout, layers)
        monkeypatch.setattr(cppnets, "_narrow_rows", cppnets._host)  # pylint: disable=protected-access
        wide_before, wide_after, _conn = _grown(layout, layers)
        for rows in (*wide_before[4].values(), *wide_after[4].values()):  # loop-ok: fixed
            assert rows.dtype == np.int64
        for mine, theirs in ((before, wide_before), (after, wide_after)):  # loop-ok: fixed
            assert mine[0] == theirs[0]
            for a, b in zip(mine[1], theirs[1]):             # loop-ok: fixed
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(mine[2], theirs[2])
            np.testing.assert_array_equal(mine[3], theirs[3])
            assert mine[4].keys() == theirs[4].keys()
            for k in mine[4]:                                # loop-ok: layers
                np.testing.assert_array_equal(mine[4][k], theirs[4][k])
