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
"""The deep-pair routing decisions of the boolean commands, pinned against the stored bodies."""

import itertools

import pytest

from davinci import _cppcmds as cmds, _cppresolve, flatness, placement
from davinci.cpproute import CppLayer, JoinedRows

pytestmark = pytest.mark.host

FLOOR = cmds._DEEP_PAIR_FLAT_FLOOR
SHARE = cmds._JOIN_UNION_SHARE


class Source:
    """A product layer stand-in carrying what the routing reads."""

    def __init__(self, name, deep=False, empty=False, flat=0, fault=None, valid=True, read=True,
                 props=None, layout="L", lay_type="polygon"):
        self.name, self.deep, self.empty, self.flat, self.fault = name, deep, empty, flat, fault
        self._valid, self._props, self.read = valid, props, read
        self._layout, self.lay_type = layout, lay_type

    def _is_read(self):
        return self.read

    def __repr__(self):
        return self.name


NEUTRAL = Source("route")


def route(cls=CppLayer, **slots):
    layer = cls.__new__(cls)
    for name, value in slots.items():
        object.__setattr__(layer, name, value)
    return layer


@pytest.fixture
def log(monkeypatch):
    """Patch the flatness questions and the emptiness read; every question is recorded."""
    calls = []

    def facts(layer):
        # a route layer used as a source answers like an ordinary flat, non-empty one
        return NEUTRAL if isinstance(layer, CppLayer) else layer

    def prefers_deep(layer):
        known = facts(layer)
        calls.append(("deep", known.name))
        if known.fault in ("deep", "both"):
            raise NotImplementedError("deep")
        return known.deep

    def flat_size(layer):
        known = facts(layer)
        calls.append(("size", known.name))
        if known.fault in ("size", "both"):
            raise ValueError("size")
        return known.flat

    def holds_no_rows(layer):
        known = facts(layer)
        calls.append(("empty", known.name))
        return known.empty

    monkeypatch.setattr(flatness, "prefers_deep", prefers_deep)
    monkeypatch.setattr(flatness, "_flat_size", flat_size)
    monkeypatch.setattr(cmds, "_holds_no_rows", holds_no_rows)
    return calls


def operands(src):
    """The shapes an operand takes around one product layer."""
    return {
        "product": src,
        "adopted": route(_source=src, _handle=None, _mhandle=None),
        "built_flat": route(_source=src, _handle="h", _mhandle=None),
        "built_merged": route(_source=src, _handle=None, _mhandle="m"),
        "made": route(_source=None, _handle=None, _mhandle=None),
        "joined": route(JoinedRows, _source=src, _handle=None, _mhandle=None),
        "over_route": route(_source=route(_source=src, _handle=None, _mhandle=None), _handle=None, _mhandle=None),
    }


# The 67173255 bodies, as the oracle.

def ref_deep_source(layer, built_ok=False):
    if not isinstance(layer, CppLayer):
        return layer
    if isinstance(layer, JoinedRows):
        return None
    slots = CppLayer.__dict__
    try:
        source = slots["_source"].__get__(layer, CppLayer)
    except AttributeError:
        source = None
    if built_ok and type(layer) is CppLayer and source is not None and not isinstance(source, CppLayer):
        return source
    if slots["_handle"].__get__(layer, CppLayer) is not None \
            or slots["_mhandle"].__get__(layer, CppLayer) is not None:
        return None
    return source


def ref_empty_source(layer, built_ok=False):
    source = ref_deep_source(layer, built_ok)
    return source is not None and cmds._holds_no_rows(source)


def ref_deep_operand(layer, built_ok=False):
    source = ref_deep_source(layer, built_ok)
    if source is None:
        return False
    try:
        return bool(flatness.prefers_deep(source))
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return False


def ref_deep_pair_wanted(mine, theirs, empty_ok=False, built_ok=False):
    deep = [ref_deep_operand(mine, built_ok), ref_deep_operand(theirs, built_ok)]
    if not any(deep):
        return False
    if empty_ok:
        deep = [d or ref_empty_source(lay, built_ok) for d, lay in zip(deep, (mine, theirs))]
    if not all(deep):
        return False
    try:
        flat = max(flatness._flat_size(ref_deep_source(lay, built_ok))
                   for lay in (mine, theirs) if ref_deep_operand(lay, built_ok))
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return False
    return flat >= cmds._DEEP_PAIR_FLAT_FLOOR


def ref_deep_pair(a, b):
    for lay in (a, b):
        if lay._layout is None or lay.lay_type not in ("polygon", "polygon_ref"):
            return False
    if a._layout is not b._layout:
        return False
    return flatness.prefers_deep(a) or flatness.prefers_deep(b)


def ref_deep_lifted(mine, theirs, op, built_ok=False, native_only=False):
    del native_only
    left, right = ref_deep_source(mine, built_ok), ref_deep_source(theirs, built_ok)
    if left is None or right is None or not ref_deep_pair(left, right):
        return None
    got = _cppresolve.lifted(op, left, right)
    return None if got is _cppresolve.REFUSED else got


def ref_joined_to_empty(mine, theirs):
    if not ref_deep_pair_wanted(mine, theirs, empty_ok=True, built_ok=True):
        return None
    for empty, kept in ((theirs, mine), (mine, theirs)):
        if not ref_empty_source(empty, built_ok=True):
            continue
        source = ref_deep_source(kept, built_ok=True)
        if source is None or not _set(source, "_valid") or not source._is_read() \
                or _set(ref_deep_source(empty, built_ok=True), "_props") is not None \
                or _set(source, "_props") is not None:
            return None
        return CppLayer.adopt(source)
    return None


def ref_projected_deep(layer):
    kind = object.__getattribute__(layer, "_lay_type")
    if kind not in ("polygon", "polygon_ref") or flatness._is_flat_already(layer) \
            or (kind == "polygon" and flatness._all_in_top(layer)):
        return False
    if kind == "polygon_ref":
        return bool(placement.can_flatten_natively(layer._layout))
    return bool(flatness._flattens_natively(layer))


def _set(layer, name):
    try:
        return object.__getattribute__(layer, name)
    except AttributeError:
        return None


def outcome(fn, *args, **kwargs):
    try:
        return "value", fn(*args, **kwargs)
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)


def same(got, want):
    assert got[0] == want[0]
    assert got[1] == want[1]


SOURCES = [Source("a"), Source("b", deep=True, flat=FLOOR), Source("c", deep=True, flat=FLOOR - 1),
           Source("d", deep=True, flat=FLOOR + 5, fault="size"), Source("e", deep=True, fault="deep"),
           Source("f", empty=True), Source("g", deep=True, empty=True, flat=FLOOR),
           Source("h", fault="deep", empty=True)]


@pytest.mark.parametrize("built_ok", [False, True])
@pytest.mark.parametrize("shape", list(operands(SOURCES[0])))
@pytest.mark.parametrize("src", SOURCES, ids=lambda s: s.name)
def test_deep_source_and_its_views(src, shape, built_ok, log):
    layer = operands(src)[shape]
    for live, base in ((cmds._deep_source, ref_deep_source), (cmds._empty_source, ref_empty_source),
                       (cmds._deep_operand, ref_deep_operand)):
        log.clear()
        got = live(layer, built_ok)
        asked = list(log)
        log.clear()
        want = base(layer, built_ok)
        assert got is want or got == want
        assert asked == log


def test_deep_source_reads_the_slots_as_set():
    # a hollow route layer holds no slot at all: the read is a refusal, never a materialisation
    for layer in (route(), route(_source="s", _handle=None), route(_source="s", _mhandle=None)):
        for built_ok in (False, True):
            same(outcome(cmds._deep_source, layer, built_ok), outcome(ref_deep_source, layer, built_ok))
    assert outcome(cmds._deep_source, route())[0] is AttributeError


@pytest.mark.parametrize("empty_ok", [False, True])
@pytest.mark.parametrize("built_ok", [False, True])
@pytest.mark.parametrize("pair", list(itertools.product(range(len(SOURCES)), repeat=2)))
def test_deep_pair_wanted_answers_and_asks_in_the_stored_order(pair, built_ok, empty_ok, log):
    first, second = (SOURCES[i] for i in pair)
    for left_shape, right_shape in (("product", "product"), ("adopted", "built_flat"), ("built_merged", "adopted"),
                                    ("joined", "product"), ("made", "adopted"), ("over_route", "adopted")):
        mine, theirs = operands(first)[left_shape], operands(second)[right_shape]
        log.clear()
        got = outcome(cmds._deep_pair_wanted, mine, theirs, empty_ok, built_ok)
        asked = list(log)
        log.clear()
        want = outcome(ref_deep_pair_wanted, mine, theirs, empty_ok, built_ok)
        same(got, want)
        assert asked == log


def test_the_floor_is_inclusive_and_the_larger_operand_decides(log):
    big, small = Source("big", deep=True, flat=FLOOR), Source("small", deep=True, flat=3)
    assert cmds._deep_pair_wanted(big, small) and cmds._deep_pair_wanted(small, big)
    assert not cmds._deep_pair_wanted(small, Source("s2", deep=True, flat=FLOOR - 1))
    assert not cmds._deep_pair_wanted(big, Source("flat"))
    assert cmds._deep_pair_wanted(big, Source("empty", empty=True), empty_ok=True)
    assert not cmds._deep_pair_wanted(big, Source("empty", empty=True))


def test_a_size_fault_declines_after_the_deep_questions(log):
    good, bad = Source("p", deep=True, flat=FLOOR), Source("q", deep=True, flat=FLOOR, fault="size")
    assert cmds._deep_pair_wanted(good, bad) is False
    assert log == [("deep", "p"), ("deep", "q"), ("deep", "p"), ("size", "p"), ("deep", "q"), ("size", "q")]


LAYOUT = object()
OTHER = object()


class Probed:
    """A pair operand whose ``_layout`` and ``lay_type`` reads are recorded."""

    def __init__(self, name, layout, lay_type, deep, seen):
        self.name, self.deep, self.fault = name, deep, None
        self._l, self._t, self._seen = layout, lay_type, seen

    @property
    def _layout(self):
        self._seen.append(("layout", self.name))
        return self._l

    @property
    def lay_type(self):
        self._seen.append(("type", self.name))
        return self._t


@pytest.mark.parametrize("a_layout,b_layout", [(LAYOUT, LAYOUT), (LAYOUT, OTHER), (None, LAYOUT), (LAYOUT, None),
                                               (None, None)])
@pytest.mark.parametrize("a_type", ["polygon", "polygon_ref", "edge", "edge_ref"])
@pytest.mark.parametrize("b_type", ["polygon", "polygon_ref", "edge_pair"])
@pytest.mark.parametrize("deep", [(False, False), (True, False), (False, True), (True, True)])
def test_deep_pair_asks_the_arguments_in_order(a_layout, b_layout, a_type, b_type, deep, log):
    seen = []
    a = Probed("a", a_layout, a_type, deep[0], seen)
    b = Probed("b", b_layout, b_type, deep[1], seen)
    got = cmds.deep_pair(a, b)
    asked, seen_got = list(log), list(seen)
    log.clear()
    seen.clear()
    want = ref_deep_pair(a, b)
    assert got == want and asked == log and seen_got == seen


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("built_ok", [False, True])
@pytest.mark.parametrize("answer", ["refused", "rows"])
@pytest.mark.parametrize("pair", [(0, 0), (1, 0), (0, 1), (1, 1), (2, 5), (3, 3)])
@pytest.mark.parametrize("shapes", [("product", "product"), ("adopted", "built_flat"), ("built_merged", "adopted"),
                                    ("joined", "product"), ("made", "product")])
def test_deep_lifted_hands_the_two_sources_to_the_lift(op, built_ok, answer, pair, shapes, monkeypatch, log):
    first = [Source("l0", deep=True), Source("l1", deep=False), Source("l2", deep=True, layout=None),
             Source("l3", deep=True, layout="X"), Source("l4"), Source("l5", deep=True, lay_type="edge")]
    second = [Source("r0", deep=True, layout=first[0]._layout), Source("r1", layout=first[0]._layout, deep=False),
              Source("r2"), Source("r3", deep=False), Source("r4"), Source("r5", deep=True)]
    mine = operands(first[pair[0]])[shapes[0]]
    theirs = operands(second[pair[1]])[shapes[1]]
    marker = object()
    calls = []

    def lifted(which, left, right):
        calls.append((which, left, right))
        return _cppresolve.REFUSED if answer == "refused" else marker

    monkeypatch.setattr(_cppresolve, "lifted", lifted)
    got = outcome(cmds._deep_lifted, mine, theirs, op, built_ok, True)
    got_calls, got_log = list(calls), list(log)
    calls.clear()
    log.clear()
    want = outcome(ref_deep_lifted, mine, theirs, op, built_ok, True)
    same(got, want)
    assert got_calls == calls and got_log == log


def test_deep_lifted_reports_the_lifts_answer_and_declines_refusals(monkeypatch, log):
    marker = object()
    left, right = Source("x", deep=True), Source("y", deep=True)
    monkeypatch.setattr(_cppresolve, "lifted", lambda op, a, b: marker)
    assert cmds._deep_lifted(left, right, "and") is marker
    monkeypatch.setattr(_cppresolve, "lifted", lambda op, a, b: _cppresolve.REFUSED)
    assert cmds._deep_lifted(left, right, "not") is None
    assert cmds._deep_lifted(route(_source=None, _handle=None, _mhandle=None), right, "not") is None


@pytest.fixture
def adopted(monkeypatch):
    """CppLayer.adopt answers the layer it was given, tagged, so the test needs no store."""
    monkeypatch.setattr(CppLayer, "adopt", classmethod(lambda cls, layer: ("adopted", layer)))


JOIN_SOURCES = [Source("kept", deep=True, flat=FLOOR), Source("none", empty=True),
                Source("dead", deep=True, flat=FLOOR, valid=False), Source("gen", deep=True, flat=FLOOR, read=False),
                Source("props", deep=True, flat=FLOOR, props=[1]), Source("eprops", empty=True, props=[1]),
                Source("small", deep=True, flat=3), Source("flat")]


@pytest.mark.parametrize("pair", list(itertools.product(range(len(JOIN_SOURCES)), repeat=2)))
@pytest.mark.parametrize("shapes", [("product", "product"), ("adopted", "built_flat"), ("built_merged", "adopted"),
                                    ("joined", "product"), ("made", "adopted")])
def test_joined_to_empty_adopts_the_non_empty_read(pair, shapes, adopted, log):
    mine = operands(JOIN_SOURCES[pair[0]])[shapes[0]]
    theirs = operands(JOIN_SOURCES[pair[1]])[shapes[1]]
    got = outcome(cmds._joined_to_empty, mine, theirs)
    asked = list(log)
    log.clear()
    want = outcome(ref_joined_to_empty, mine, theirs)
    same(got, want)
    assert asked == log


def test_joined_to_empty_hands_back_the_kept_side(adopted, log):
    kept, none = Source("kept", deep=True, flat=FLOOR), Source("none", empty=True)
    assert cmds._joined_to_empty(kept, none) == ("adopted", kept)
    assert cmds._joined_to_empty(none, kept) == ("adopted", kept)
    assert cmds._joined_to_empty(kept, Source("full", deep=True, flat=FLOOR)) is None


class Counted:
    def __init__(self, count):
        self._count = count

    def count(self):
        return self._count


@pytest.mark.parametrize("share", [SHARE, 0.5, 1.0])
@pytest.mark.parametrize("counts", [(1, 100), (100, 1), (3, 3), (0, 0), (0, 9), (64, 1), (1, 64), (2, 100), (5, 1)])
@pytest.mark.parametrize("held", ["both", "first_pending", "second_pending", "neither"])
def test_joined_view_unites_the_small_into_the_large_only_when_it_is_small(counts, held, share, monkeypatch):
    regions = [Counted(counts[0]), Counted(counts[1])]
    seen = []
    marker, merged = object(), object()

    def held_region(layer):
        seen.append(layer)
        return None if (held, layer) in (("first_pending", "a"), ("second_pending", "b"), ("neither", "a"),
                                         ("neither", "b")) else regions[0 if layer == "a" else 1]

    def union(big, small, op):
        seen.append((big, small, op))
        return marker, merged

    monkeypatch.setattr(cmds, "_held_region", held_region)
    monkeypatch.setattr(cmds, "_boolean_of", union)
    monkeypatch.setattr(cmds, "_JOIN_UNION_SHARE", share)
    got = cmds._joined_view("a", "b")
    if held != "both":
        assert got is False and seen == ["a", "b"]
        return
    small, large = sorted(regions, key=lambda region: int(region.count()))
    if int(small.count()) > int(large.count()) * share:
        assert got is False and seen == ["a", "b"]
    else:
        assert got is merged and seen == ["a", "b", (large, small, "or")]


def test_a_union_with_no_merged_view_answers_its_pieces(monkeypatch):
    pieces = object()
    monkeypatch.setattr(cmds, "_held_region", lambda layer: Counted(1 if layer == "a" else 2))
    monkeypatch.setattr(cmds, "_boolean_of", lambda big, small, op: (pieces, None))
    monkeypatch.setattr(cmds, "_JOIN_UNION_SHARE", 1.0)
    assert cmds._joined_view("a", "b") is pieces


KINDS = ["polygon", "polygon_ref", "edge", "edge_ref", "polygon_pair"]


class Layered:
    def __init__(self, kind, layout="core"):
        self._lay_type, self._layout = kind, layout


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=4)))
def test_projected_deep_asks_in_the_stored_order(kind, flags, monkeypatch):
    flat_already, all_in_top, natively, layer_natively = flags
    calls = []

    def answer(name, value):
        def ask(layer):
            calls.append(name)
            return value
        return ask

    monkeypatch.setattr(flatness, "_is_flat_already", answer("flat", flat_already))
    monkeypatch.setattr(flatness, "_all_in_top", answer("top", all_in_top))
    monkeypatch.setattr(flatness, "_flattens_natively", answer("layer", layer_natively))
    monkeypatch.setattr(placement, "can_flatten_natively", answer("core", natively))
    layer = Layered(kind)
    got = cmds.projected_deep(layer)
    asked = list(calls)
    calls.clear()
    assert got is ref_projected_deep(layer) and asked == calls
