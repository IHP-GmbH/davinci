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
"""Differential tests of polygon reads, promotion and dependent lifetimes."""

import gc
import weakref

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel
from davinci.cpproute import CppLayer
from davinci.layer import Layer
from _deliberate import set_header

pytestmark = pytest.mark.host

TRIANGLE = [(2, 4), (13, 1), (3, 11)]
HOLE = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
        (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]
HI = (1 << 31) - 1
WIDE = [(HI - 10, -1), (HI - 2, 0), (HI, -4)]
KEY = (1, 0, "polygon")
STALE = ("layer 1/0 has been forgotten -- its arrays viewed engine memory that is now "
         "released. Read it again to get a live layer.")


def _write(tmp_path, rings, path_name="rows.gds", extra=b""):
    path = tmp_path / path_name
    polygons = b"".join(gds.boundary(1, 0, ring) for ring in rings)
    path.write_bytes(gds.library(gds.structure("TOP", polygons + extra + gds.boundary(2, 0, WIDE))))
    return path


def _columns(rings, dtype):
    normalized = []
    for ring in rings:
        points = [p for i, p in enumerate(ring) if i == 0 or p != ring[i - 1]]
        if points[-1] == points[0]:
            points.pop()
        closed = points[1:] + points[:1]
        area = sum(x * y2 - y * x2 for (x, y), (x2, y2) in zip(points, closed))
        normalized.append(points if area < 0 else points[::-1])
    all_xy = np.asarray([p for row in normalized for p in row], dtype=dtype).reshape(-1, 2)
    return (all_xy[:, 0], all_xy[:, 1], np.asarray(list(map(len, normalized)), dtype=np.uint32),
            np.zeros(len(normalized), dtype=np.uint32))


def _assert_columns(handle, columns):
    x, y, sizes, variants = columns
    assert handle.lay_type == "polygon" and handle.size == len(sizes)
    for actual, expected in [(handle.x, x), (handle.y, y), (handle.sizes, sizes),
                             (handle.polygon_array.cell_trans_id, variants),
                             (handle.polygon_array.vertex_count, sizes)]:
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype and actual.flags.writeable


def _duplicate_error(number, size):
    return (f"layer {number}/0 has already been read ({size} polygons). Reading it again "
            "would hand out a second handle onto the same arrays, and forgetting through "
            "either would invalidate both. The layer the first read returned is still "
            "valid (forget() does not release a read): reuse it.")


def _error(call, error_type, message):
    with pytest.raises(error_type) as exc:
        call()
    assert type(exc.value) is error_type and str(exc.value) == message


@pytest.mark.parametrize("rings", [[], [TRIANGLE], [TRIANGLE, HOLE, TRIANGLE]])
def test_read_forget_and_reread(tmp_path, rings):
    db = _core.Layout(_write(tmp_path, rings))
    first = db.read_layer(1)
    source = _columns(rings, np.int32)
    _assert_columns(first, source)
    first_id = first.lay_id
    bare = first.x
    _error(lambda: db.read_layer(1), RuntimeError, _duplicate_error(1, len(rings)))
    if rings:
        bare[1] += 17
        assert db.store.base(first_id).x[1] == source[0][1] + 17
        first.sizes[0] += 1
        assert first.polygon_array.vertex_count[0] == source[2][0] + 1
        first.sizes[0] -= 1
    saved = bare.copy()
    assert db._forget(*KEY) and not first.valid and not db.store.is_live(first_id)
    _error(lambda: first.x, RuntimeError, STALE)
    assert not db._forget(*KEY)
    second = db.read_layer(1)
    _assert_columns(second, source)
    assert first_id != second.lay_id
    np.testing.assert_array_equal(bare, saved)


def test_mutable_export_headers(tmp_path):
    db = _core.Layout(_write(tmp_path, [TRIANGLE, HOLE]))
    read = db.read_layer(1)
    record = db.store.base(read.lay_id)
    x_ref = weakref.ref(read.x)
    read.x.setflags(write=False)
    assert x_ref() is not None and read.x is x_ref() is record.x
    assert not read.x.flags.writeable
    sizes_ref = weakref.ref(read.sizes)
    set_header(read.sizes, shape=(1, 2))
    assert sizes_ref() is not None and read.sizes is sizes_ref() is record.sizes
    assert read.sizes.shape == (1, 2)
    count = read.polygon_array.vertex_count
    assert count.shape == (2,) and count is not read.sizes
    assert np.shares_memory(count, read.sizes)
    count[0] = 17
    assert read.sizes[0, 0] == 17
    count[0] = len(TRIANGLE)
    set_header(read.sizes, shape=(2,))
    del count
    assert read.polygon_array.vertex_count.shape == (2,)


def test_raw_hollow_lookup_and_materialisation(tmp_path, monkeypatch):
    db = _core.Layout(_write(tmp_path, [TRIANGLE]))
    source = db.read_layer(1)
    x, y, sizes, _ = _columns([TRIANGLE], np.int64)
    region = _kernel.Region.from_rings(1 << 16, x, y, sizes)
    hollow = CppLayer.born("polygon", source, region)
    calls = []
    original = CppLayer._cpp_materialise

    def materialise(layer):
        calls.append(layer)
        original(layer)

    monkeypatch.setattr(CppLayer, "_cpp_materialise", materialise)
    for attr in ("_x", "_y", "_sizes", "_offsets"):
        with pytest.raises(AttributeError):
            object.__getattribute__(hollow, attr)
    hollow._at_run_width()
    assert not calls
    assert sorted(hollow._x.tolist()) == sorted(x.tolist())
    np.testing.assert_array_equal(hollow.sizes, sizes)
    assert len(calls) == 1 and calls[0] is hollow


def test_promotion_rebinds_the_record_and_preserves_views(tmp_path):
    db = _core.Layout(_write(tmp_path, [TRIANGLE, HOLE], extra=gds.boundary(3, 0, TRIANGLE)))
    marker = object()
    db._tree_cache = marker
    narrow = db.read_layer(1)
    other = db.read_layer(3)
    assert db._tree_cache is marker and db.coord_width == "int32"
    record = db.store.base(narrow.lay_id)
    reference = narrow.select([1])
    old = (narrow.x, narrow.y)
    old[1][0] += 7
    expected = _columns([TRIANGLE, HOLE], np.int32)
    expected[1][0] += 7
    record.y = None
    assert record.y is None
    wide = db.read_layer(2)
    _assert_columns(wide, _columns([WIDE], np.int64))
    assert wide.x.max() == HI and db.coord_width == "int64" and db._tree_cache is None
    assert record.x.dtype == record.y.dtype == other.x.dtype == np.int64
    assert np.shares_memory(record.x, narrow.x) and np.shares_memory(reference.y, narrow.y)
    for prev, current, values in zip(old, (record.x, record.y), expected[:2]):
        assert prev.dtype == np.int32 and not np.shares_memory(prev, current)
        np.testing.assert_array_equal(prev, values)
        np.testing.assert_array_equal(current, values)
    narrow.x[1] -= 10
    assert old[0][1] == expected[0][1] and reference.x[1] == expected[0][1] - 10
    assert db._forget(*KEY)
    np.testing.assert_array_equal(old[0], expected[0])


def test_handles_are_weak_and_views_outlive_both_owners(tmp_path):
    db = _core.Layout(_write(tmp_path, [TRIANGLE]))
    handle = db.read_layer(1)
    read_ref, db_ref = weakref.ref(handle), weakref.ref(db)
    x = handle.x
    del handle
    gc.collect()
    assert read_ref() is None
    assert db._forget(*KEY)
    del db
    gc.collect()
    assert db_ref() is None
    np.testing.assert_array_equal(x, _columns([TRIANGLE], np.int32)[0])


@pytest.mark.parametrize("width", ["int32", "int64"])
def test_dropped_polygon_handle_releases_its_claim_immediately(tmp_path, width):
    db = _core.Layout(_write(tmp_path, [TRIANGLE]))
    if width == "int64":
        db.read_layer(2)
    handle = db.read_layer(1)
    assert db.coord_width == width
    ref, ident = weakref.ref(handle), handle.lay_id
    assert db.store.claims(ident) == 1
    del handle
    assert ref() is None
    assert db.store.claims(ident) == 0


class _Reference:
    """Weak dependents and separately claimed generated records of one read."""

    def __init__(self):
        self.entries = {}
        self.live = set()

    def add(self, key, obj, own_id=None):
        kept = [(r, i) for r, i in self.entries.get(key, ())
                if r() is not None or i is not None and int(i) in self.live]
        kept.append((weakref.ref(obj), own_id))
        self.entries[key] = kept

    def count(self, key):
        return len(self.entries.get(key, ()))

    def release(self, key):
        for ref, own_id in self.entries.pop(key, ()):
            if own_id is not None:
                self.live.discard(int(own_id))
            obj = ref()
            if obj is not None:
                obj._invalidate()


class _Listener:
    def __init__(self, call=None):
        self.call = call

    def _invalidate(self):
        if self.call is not None:
            self.call()


def _generated(db, handle):
    store = db.store
    own_id = store.register(1, 0, "polygon", handle.x, handle.y, handle.sizes,
                            handle.offsets, handle.polygon_array, is_original=False)
    store.claim(own_id)
    return own_id


def test_dependents_and_claimed_ids(tmp_path):
    db = _core.Layout(_write(tmp_path, [TRIANGLE]))
    read = db.read_layer(1)
    model = _Reference()
    claimed = _generated(db, read)
    model.live.add(claimed)
    ephemeral, permanent = _Listener(), _Listener()
    for obj, own_id in [(ephemeral, claimed), (ephemeral, None), (permanent, None)]:
        db._invalidate_with(*KEY, obj, own_id)
        model.add(KEY, obj, own_id)
    del ephemeral
    assert db._dependent_count(*KEY) == model.count(KEY) == 3
    db._invalidate_with(*KEY, permanent)
    model.add(KEY, permanent)
    assert db._dependent_count(*KEY) == model.count(KEY) == 3
    assert not db._dependent_count(1, 1, "polygon")
    model.release(KEY)
    assert db._forget(*KEY)
    assert db.store.is_live(claimed) == (claimed in model.live)
    assert db.store.claims(claimed) == 1
    db.store.release(claimed)
    assert db._dependent_count(*KEY) == model.count(KEY) == 0


@pytest.mark.parametrize("fail_at", ["original", "second", None])
def test_forget_calls_and_failures_in_order(tmp_path, monkeypatch, fail_at):
    db = _core.Layout(_write(tmp_path, [TRIANGLE]))
    read = db.read_layer(1)
    original_id, first_id, second_id = read.lay_id, _generated(db, read), _generated(db, read)
    ids = [original_id, first_id, second_id]
    events = []
    listeners = []

    def visit(name):
        events.append((name, db._dependent_count(*KEY), read.valid, tuple(map(db.store.is_live, ids))))
        if name == fail_at and sum(row[0] == name for row in events) == 1:
            raise LookupError(name)

    original = Layer._invalidate

    def invalidate(handle):
        visit("original")
        original(handle)

    monkeypatch.setattr(Layer, "_invalidate", invalidate)
    for name, own_id in [("first", first_id), ("second", second_id), ("last", None)]:
        observer = _Listener(lambda n=name: visit(n))
        listeners.append(observer)
        db._invalidate_with(*KEY, observer, own_id)
    if fail_at is not None:
        _error(lambda: db._forget(*KEY), LookupError, fail_at)
        assert db.store.is_live(original_id)
        _error(lambda: db.read_layer(1), RuntimeError, _duplicate_error(1, 1))
    assert db._forget(*KEY)
    uninvalidated = fail_at == "original"
    expected = [("original", 3, True, (True, True, True)),
                ("first", 0, uninvalidated, (True, False, True)),
                ("second", 0, uninvalidated, (True, False, False))]
    if fail_at != "second":
        expected.append(("last", 0, uninvalidated, (True, False, False)))
    assert events == expected
    assert not db.store.is_live(original_id) and read.valid == uninvalidated


def test_bad_weakref_and_bad_id_first_error(tmp_path):
    db = _core.Layout(_write(tmp_path, []))
    model = _Reference()
    different = (1, 0, "unlisted")

    class BadId:
        def __int__(self):
            raise ArithmeticError("bad record id")

    expired = _Listener()
    bad = BadId()
    db._invalidate_with(*different, expired, bad)
    model.add(different, expired, bad)
    del expired
    for key in (different, KEY):
        with pytest.raises(Exception) as ref:
            model.add(key, 7)
        _error(lambda: db._invalidate_with(*key, 7), type(ref.value), str(ref.value))
        assert db._dependent_count(*key) == model.count(key)
    _error(lambda: db._forget(*different), ValueError, "unknown lay_type 'unlisted'")
    assert db._dependent_count(*different) == 1
