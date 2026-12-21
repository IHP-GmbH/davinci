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
"""The record of a ``nets`` answer against the 67173255 bodies (PY123).

``NetRegion`` holds Python-object state: the answer's ring callable (a closure over the
extraction's native copies) and the extraction's token. ``merged`` composes three compiled calls
on ONE int64 stream (``check_stream``, ``Region.from_rings(merge=True)``,
``Region.labels_from_rings``) and keeps a refusal as an answer; ``register_answer`` and
``net_region`` are a weak registry keyed by the answer object and by the route's adoption of it.
All four stay interface. Each is compared with its 67173255 body, copied verbatim: the merged region
and the net of each polygon of flat and hierarchical answers, a refusal kept and never retried (each
refused class, and the native calls' own refusals), an unlisted error propagated and retried, the
registry's lookups (the answer, its adoption, an unregistered layer, a non-layer) and its weak keys.
"""
import gc
import weakref

import numpy as np
import pytest

from davinci import cppnets
from davinci.cppnets import _column, _host
from davinci.cpproute import CppLayer
from davinci.layer import Layer

import _distance_net_scenes as scenes

pytestmark = pytest.mark.host


class BaseNetRegion:
    """``NetRegion`` at 67173255 (``cppnets.py:1144-1221``), verbatim but for its name and docstrings."""

    __slots__ = ("_rings", "_merged", "origin")

    def __init__(self, rings, origin):
        self._rings = rings
        self._merged = None
        self.origin = origin

    def merged(self, key):
        if self._merged is None:
            from davinci import _kernel

            try:
                x, y, sizes, nets = (_host(c) for c in self._rings())
                # ONE int64 STREAM FOR BOTH CALLS: each would otherwise
                # widen an int32 stream again (16 B per vertex each)
                x, y, sizes = _kernel.check_stream(x, y, sizes)
                region = _kernel.Region.from_rings(key, x, y, sizes,
                                                   merge=True)
                polygon_nets = region.labels_from_rings(x, y, sizes, nets)
            except (ValueError, ArithmeticError, OverflowError, RuntimeError,
                    MemoryError):
                polygon_nets = region = None
            # A REFUSAL IS KEPT as an answer: False, never retried
            self._merged = False if region is None else (region, _column(polygon_nets))
            self._rings = None
        return (self._merged[0], _host(self._merged[1])) if self._merged else None


BASE_ANSWERS = weakref.WeakKeyDictionary()


def base_register_answer(answer, rings, origin):
    """``register_answer`` at 67173255, verbatim (its own registry)."""
    BASE_ANSWERS[answer] = BaseNetRegion(rings, origin)


def base_net_region(layer):
    """``net_region`` at 67173255, verbatim (its own registry)."""
    if not isinstance(layer, Layer):
        return None
    found = BASE_ANSWERS.get(layer)
    if found is None and isinstance(layer, CppLayer):
        source = object.__getattribute__(layer, "_source")
        if source is not None:
            found = BASE_ANSWERS.get(source)
    return found


def key_of(layer):
    return (int(layer.layer) << 16) | int(layer.datatype)


def outcome(call, *args):
    try:
        return "value", call(*args)
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)


def same_merge(got, want):
    """Both None, or the same merged rings and the same net per polygon (dtype included)."""
    assert (got is None) == (want is None)
    if want is None:
        return
    assert [np.asarray(c).tolist() for c in got[0].rings()] == [np.asarray(c).tolist() for c in want[0].rings()]
    assert isinstance(got[1], np.ndarray) and got[1].dtype == want[1].dtype
    assert got[1].tolist() == want[1].tolist()


@pytest.fixture(params=["flat", "hier"])
def answers(request, tmp_path):
    return scenes._extracted(str(tmp_path / "scene.gds"), request.param)


def captured(record):
    """Make the record's ring callable keep what it answers (it is called once, as before)."""
    original, kept = record._rings, []

    def once():
        kept.append(tuple(original()))
        return kept[-1]
    record._rings = once
    return kept


def test_the_merged_region_and_nets_match_the_reference(answers):
    for answer in answers:  # loop-ok: the two answers
        record = cppnets.net_region(answer)
        assert isinstance(record, cppnets.NetRegion)
        kept = captured(record)
        mine = record.merged(key_of(answer))
        assert len(kept) == 1 and mine is not None and len(mine[1]) > 0
        same_merge(mine, BaseNetRegion(lambda: kept[0], "token").merged(key_of(answer)))
        same_merge(cppnets.NetRegion(lambda: kept[0], "token").merged(key_of(answer)), mine)
        # built once: the callable is dropped and the same region comes back
        assert record._rings is None and record.merged(key_of(answer))[0] is mine[0] and len(kept) == 1


def test_owned_hands_out_the_stored_pair(answers):
    answer = answers[0]
    record = cppnets.net_region(answer)
    kept = captured(record)
    plain = record.merged(key_of(answer))
    owned = record.merged(key_of(answer), owned=True)
    assert owned is record._merged and owned[0] is plain[0]
    same_merge(plain, BaseNetRegion(lambda: kept[0], "token").merged(key_of(answer)))


@pytest.mark.parametrize("error", [ValueError, ArithmeticError, OverflowError, RuntimeError, MemoryError,
                                   ZeroDivisionError])
def test_a_refusal_is_kept_and_never_retried(error):
    for cls in (cppnets.NetRegion, BaseNetRegion):  # loop-ok: the two bodies
        calls = []

        def rings():
            calls.append(1)
            raise error("refused")
        record = cls(rings, "token")
        assert record.merged(1 << 16) is None
        assert record.merged(1 << 16) is None
        assert calls == [1] and record._rings is None and record._merged is False


def rings_of(x, y, sizes, nets):
    columns = (np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64), np.asarray(sizes, dtype=np.int64),
               np.asarray(nets, dtype=np.int64))
    return lambda: columns


@pytest.mark.parametrize("case", ["untiled sizes", "a net per vertex", "no rings", "two nets", "int32 stream"])
def test_the_native_refusals_and_answers_match_the_reference(case):
    square = ([0, 0, 10, 10], [0, 10, 10, 0])
    rings = {
        "untiled sizes": rings_of(*square, [5], [3]),
        "a net per vertex": rings_of(*square, [4], [3, 3, 3, 3]),
        "no rings": rings_of([], [], [], []),
        "two nets": rings_of([0, 0, 10, 10, 20, 20, 30, 30], [0, 10, 10, 0] * 2, [4, 4], [7, 2]),
        "int32 stream": lambda: (np.array(square[0], dtype=np.int32), np.array(square[1], dtype=np.int32),
                                 np.array([4], dtype=np.int32), np.array([9], dtype=np.int64)),
    }[case]
    got_kind, got = outcome(cppnets.NetRegion(rings, "t").merged, 1 << 16)
    want_kind, want = outcome(BaseNetRegion(rings, "t").merged, 1 << 16)
    assert got_kind == want_kind
    if want_kind == "value":
        same_merge(got, want)
    else:
        assert got == want
    if case in ("untiled sizes", "a net per vertex"):
        assert (got_kind, got) == ("value", None)  # refused natively, kept as None


def test_an_unlisted_error_propagates_and_is_retried():
    for cls in (cppnets.NetRegion, BaseNetRegion):  # loop-ok: the two bodies
        calls = []

        def rings():
            calls.append(1)
            raise KeyError("not a refusal")
        record = cls(rings, "token")
        for _ in range(2):  # loop-ok: twice
            with pytest.raises(KeyError, match="not a refusal"):
                record.merged(1 << 16)
        assert calls == [1, 1] and record._merged is None and record._rings is rings


def small_layer():
    """A plain product Layer of one square, that no registry has seen."""
    x = np.array([0, 0, 10, 10], dtype=np.int32)
    y = np.array([0, 10, 10, 0], dtype=np.int32)
    return Layer.from_vertices(5, 0, x, y, np.array([4], dtype=np.int64))


def test_the_registry_matches_the_reference(answers):
    rings = rings_of([0, 0, 10, 10], [0, 10, 10, 0], [4], [3])
    token = object()
    released = []
    for register, lookup, registry in ((cppnets.register_answer, cppnets.net_region, cppnets._ANSWERS),
                                       (base_register_answer, base_net_region, BASE_ANSWERS)):  # loop-ok: two
        fresh = small_layer()
        assert not isinstance(fresh, CppLayer)
        # Settle first: answers of earlier extractions that sit in reference cycles leave the weak registry
        # at the next collection, which must not land inside the count below (it is of THIS answer only).
        gc.collect()
        before = len(registry)
        register(fresh, rings, token)
        found = lookup(fresh)
        assert found is registry[fresh] and found.origin is token and len(registry) == before + 1
        assert found._rings is rings and found._merged is None
        adopted = CppLayer.adopt(fresh)
        assert adopted is not fresh and lookup(adopted) is found
        for stranger in (5, None, "layer", rings()[0], small_layer(), CppLayer.adopt(small_layer())):  # loop-ok: misses
            assert lookup(stranger) is None
        alive = weakref.ref(fresh)
        del found, adopted, fresh
        gc.collect()
        assert alive() is None
        released.append(len(registry) - before)  # the record lives as long as the answer object does
    assert released == [0, 0]
    # a nets answer is registered as the route adopted it: the same record whichever form is asked
    for answer in answers:  # loop-ok: the two answers
        assert isinstance(cppnets.net_region(answer), cppnets.NetRegion)
        assert cppnets.net_region(CppLayer.adopt(answer)) is cppnets.net_region(answer)
