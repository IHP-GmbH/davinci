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
"""A deep layer's flat copies are expanded as int32 where its stored rows fit.

The placement tree writes a layer's copies at the width it reads the stored
rows at. A derived layer's columns are int64 whatever the run's width, so its
copies were int64 too -- 16 B a vertex where a read layer's copies take 8.
:func:`davinci.cppnets._narrowed` hands the expansion int32 rows when every
stored coordinate fits, and :func:`davinci.cppnets._placed` (and its native
form) expands the rows wide again when the tree refuses int32 copies: stored
rows that fit do not make every placed copy fit.

What is pinned: int32 rows stay as they are; int64 rows that fit come back
int32, with the same values; rows that do not fit stay int64; the copies of
narrowed rows equal the copies of the wide rows, at int32; a placement past
int32 falls back to int64 copies, equal to the wide expansion, on both the
NumPy and the native (compiled columns) path; the retry happens only after the
tree's refusal and only for int32 rows.

The case is ``data/antenna_hier`` (one unit placed five times), and a twin
with three placements of its unit, the first with its origin just below
2**31, so that copy reaches past int32 while every stored coordinate fits.
"""

import copy

import numpy as np
import pytest

import _cmdantenna as ca
import _cmdconn as cc
from davinci import cppnets
from davinci.placement import _memory_box_bytes, layout_tree

pytestmark = pytest.mark.host

FIXTURE = ca.load("antenna_hier")
ORDER = ["p", "g", "c", "m1", "d1"]
#: The twin's first placement: the unit (1000 wide) put here reaches 499
#: past int32's largest coordinate; every origin still fits GDS (no array:
#: the GDS writer refuses an array whose end point does not).
FAR = (1 << 31) - 500


def _opened(fixture, root):
    layout = ca.opened(fixture, root, "gds")
    found = cc.layers(fixture, layout)
    return layout, [found[name] for name in ORDER]  # loop-ok: fixed


def _top(layers):
    plan = cppnets._stack_plan(layers)                       # pylint: disable=protected-access
    return int(plan["ident"][int(plan["top"])])


def _feeds(layers):
    return cppnets._layer_feeds(layers, _top(layers), 1)   # pylint: disable=protected-access


def _wide(inputs):
    x, y, *rest = inputs
    return (np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64), *rest)


def _expanded(layout, inputs):
    """The core's own expansion of the inputs, at their width."""
    fs, fx, fy, src = layout_tree(layout).expand(*inputs, with_source=True, threads=1,
                                                 budget=_memory_box_bytes(), host=True)
    return np.asarray(fx), np.asarray(fy), np.asarray(fs), np.asarray(src)


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """The case as committed: an int32 run."""
    return _opened(FIXTURE, str(tmp_path_factory.mktemp("narrow")))


@pytest.fixture(scope="module")
def far(tmp_path_factory):
    """The twin whose unit copies reach past int32 while its stored rows fit."""
    fixture = copy.deepcopy(FIXTURE)
    fixture["instances"] = [
        {"cell": "UNIT", "mirror": False, "rot": 0, "x": FAR, "y": 0},
        {"cell": "UNIT", "mirror": False, "rot": 0, "x": FAR - 20000, "y": 0},
        {"cell": "UNIT", "mirror": False, "rot": 180, "x": FAR - 39000, "y": 40000},
    ]
    return _opened(fixture, str(tmp_path_factory.mktemp("far")))


class TestNarrowing:
    """int64 rows that fit int32 are handed over as int32, the rest untouched."""

    def test_int32_rows_are_handed_over_as_they_are(self, opened):
        _layout, layers = opened
        expanded = [feed for feed in _feeds(layers) if feed.inputs is not None]  # loop-ok: fixed
        assert expanded
        for feed in expanded:                                # loop-ok: fixed
            assert feed.inputs[0].dtype == np.int32
            assert cppnets._narrowed(feed.inputs) is feed.inputs  # pylint: disable=protected-access

    def test_wide_rows_that_fit_come_back_int32_with_the_same_values(self, opened):
        _layout, layers = opened
        feed = next(feed for feed in _feeds(layers) if feed.inputs is not None)
        wide = _wide(feed.inputs)
        got = cppnets._narrowed(wide)                        # pylint: disable=protected-access
        assert got[0].dtype == got[1].dtype == np.int32
        np.testing.assert_array_equal(got[0], wide[0])
        np.testing.assert_array_equal(got[1], wide[1])
        assert all(a is b for a, b in zip(got[2:], wide[2:]))  # loop-ok: fixed

    def test_rows_past_int32_stay_wide(self, opened):
        _layout, layers = opened
        feed = next(feed for feed in _feeds(layers) if feed.inputs is not None)
        x, y, *rest = _wide(feed.inputs)
        far_x = x.copy()
        far_x[-1] = 1 << 40
        wide = (far_x, y, *rest)
        assert cppnets._narrowed(wide) is wide               # pylint: disable=protected-access
        far_y = y.copy()
        far_y[0] = -(1 << 31) - 1
        wide = (x, far_y, *rest)
        assert cppnets._narrowed(wide) is wide               # pylint: disable=protected-access


class TestTheCopies:
    """Copies of narrowed rows equal the copies of the wide rows, at int32."""

    def test_the_feeds_copies_are_int32_and_equal_the_wide_expansion(self, opened):
        layout, layers = opened
        for feed in _feeds(layers):                          # loop-ok: fixed
            if feed.inputs is None:
                continue
            x, y, sizes = feed()
            assert x.dtype == y.dtype == np.int32
            wx, wy, ws, wsrc = _expanded(layout, _wide(feed.inputs))
            np.testing.assert_array_equal(x, wx)
            np.testing.assert_array_equal(y, wy)
            np.testing.assert_array_equal(sizes, ws)
            np.testing.assert_array_equal(feed.source, wsrc)

    def test_the_eager_copies_and_the_kept_streams_agree(self, opened):
        _layout, layers = opened
        streams, _sources, _counts, inputs = cppnets._expand_layers(layers, _top(layers), 1)  # pylint: disable=protected-access
        kept = cppnets.CopyStreams(layers, streams, inputs, 1)
        for k, read in enumerate(inputs):                    # loop-ok: fixed
            if read is None:
                continue
            assert read[0].dtype == np.int32
            x, y, sizes = (np.asarray(c) for c in kept[k])   # the native path
            assert x.dtype == np.int32
            np.testing.assert_array_equal(x, streams[k][0])
            np.testing.assert_array_equal(y, streams[k][1])
            np.testing.assert_array_equal(sizes, streams[k][2])


class TestTheFallback:
    """A placement past int32 expands the rows wide again."""

    def test_the_far_twins_unit_rows_are_handed_over_as_int32(self, far):
        _layout, layers = far
        feeds = _feeds(layers)
        expanded = [feed for feed in feeds if feed.inputs is not None]  # loop-ok: fixed
        assert expanded
        for feed in expanded:                                # loop-ok: fixed
            assert feed.inputs[0].dtype == feed.inputs[1].dtype == np.int32

    def test_the_copies_come_back_int64_and_equal_the_wide_expansion(self, far):
        layout, layers = far
        for feed in _feeds(layers):                          # loop-ok: fixed
            if feed.inputs is None:
                continue
            x, y, sizes = feed()
            assert x.dtype == y.dtype == np.int64
            wx, wy, ws, wsrc = _expanded(layout, _wide(feed.inputs))
            assert int(wx.max()) > np.iinfo(np.int32).max, "the case reaches past int32"
            np.testing.assert_array_equal(x, wx)
            np.testing.assert_array_equal(y, wy)
            np.testing.assert_array_equal(sizes, ws)
            np.testing.assert_array_equal(feed.source, wsrc)

    def test_the_native_path_falls_back_too(self, far):
        _layout, layers = far
        streams, _sources, _counts, inputs = cppnets._expand_layers(layers, _top(layers), 1)  # pylint: disable=protected-access
        kept = cppnets.CopyStreams(layers, streams, inputs, 1)
        for k, read in enumerate(inputs):                    # loop-ok: fixed
            if read is None:
                continue
            assert read[0].dtype == np.int32
            x, y, sizes = (np.asarray(c) for c in kept[k])
            assert x.dtype == np.int64
            np.testing.assert_array_equal(x, streams[k][0])
            np.testing.assert_array_equal(y, streams[k][1])
            np.testing.assert_array_equal(sizes, streams[k][2])
            fresh = cppnets.CopyStreams(layers, streams, inputs, 1)
            once = fresh.reader(k)()                         # the NumPy path, not kept
            assert once[0].dtype == np.int64
            np.testing.assert_array_equal(once[0], x)

    def test_the_retry_follows_the_refusal_and_only_for_int32_rows(self, opened):
        _layout, layers = opened
        feed = next(feed for feed in _feeds(layers) if feed.inputs is not None)
        calls = []

        class Refusing:
            """A tree that refuses int32 rows once."""

            def expand(self, x, y, *rest, **options):
                calls.append((x.dtype, options))
                if x.dtype == np.int32:
                    raise OverflowError("past the width")
                return x, y, rest

        got = cppnets._placed(Refusing(), feed.inputs, host=True)  # pylint: disable=protected-access
        assert [c[0] for c in calls] == [np.int32, np.int64]  # loop-ok: fixed
        assert all(c[1] == {"host": True} for c in calls)    # loop-ok: fixed
        np.testing.assert_array_equal(got[0], feed.inputs[0])
        assert got[0].dtype == np.int64

        class Failing:
            """A tree that refuses every width: the refusal comes back."""

            def expand(self, x, y, *rest, **options):
                raise OverflowError("past int64 too")

        with pytest.raises(OverflowError, match="int64 too"):
            cppnets._placed(Failing(), _wide(feed.inputs))   # pylint: disable=protected-access
        with pytest.raises(OverflowError, match="int64 too"):
            cppnets._placed(Failing(), feed.inputs)          # pylint: disable=protected-access
