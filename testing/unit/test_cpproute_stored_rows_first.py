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
"""Which form a deep pair's ``&`` / ``-`` answers in on the C++ route, pinned.

THE ROUTE CHOICE, NOT ONLY THE ANSWER. Three forms answer a pair of two deep
layers exactly: the receiver's view (an isolated read's stored rows, kept or
dropped whole, the rest a flat part), the lift (a generated owner in the
cells) and the cover route (an abutting read's rows). Every one is KLayout's
answer, so a test of the answer alone cannot tell them apart -- but the
commands after the boolean can: a selection decides a view's stored rows one
by one, while a lifted owner is projected and merged flat for it. So these
tests pin the FORM:

- an isolated read's boolean keeps its view, and a selection over the answer
  is decided per stored row, wherever the lift would also take the pair;
- a receiver with no view (an abutting read) still takes the lift before the
  cover route -- also after an earlier command built its flat region, while
  such a pair the cover route would not take keeps the flat route, and such
  a read joined to an empty layer is handed back;
- a partner of reads placing few images is related through its merged
  region, not its placed images, below ``PLACED_PARTNER_MIN_IMAGES``.

The block is ``test_cpphier_image_context``'s planted contact block: STD
placed in an array, in all eight orientations and under a MID cell, with
foreign poly over single images. Every answer is checked against KLayout
0.30.9's flat answer as well.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import pytest

import test_cpphier_image_context as block
from davinci import _cppcmds, _cpphier, _cpphier_cover, _cppresolve, _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

CONT, GATE, ACT = block.CONT, block.GATE, block.ACT
SHIPPED_MAX_FLAT_SHARE = _cpphier.MAX_FLAT_SHARE   # read before any fixture changes it


@pytest.fixture(autouse=True)
def _deep_cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's and the deep forms' size floors off.

    Yields
    ------
    None
        Nothing; the session's device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    # the lift takes the block's pairs, as it takes a chip's
    monkeypatch.setattr(_cppcmds, "_DEEP_PAIR_FLAT_FLOOR", 0)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    was = _cpphier.set_enabled(True)
    # the view relates to the partner's merged region (the placed-partner
    # route is the last test's subject)
    was_cover = _cpphier_cover.set_cover_enabled(True, small_receiver=False, placed_partial=False)
    was_contexts = _kernel._image_contexts(True)
    yield
    _kernel._image_contexts(was_contexts)
    _cpphier_cover.set_cover_enabled(was_cover, small_receiver=True, placed_partial=True)
    _cpphier.set_enabled(was)
    settings.device = before


def _lifts(reads, receiver, partner):
    """Whether the lift alone answers ``receiver & partner``: the pair it would take."""
    from davinci.cpproute import CppLayer

    mine, theirs = CppLayer.adopt(reads[receiver]), CppLayer.adopt(reads[partner])
    return (_cppcmds._deep_pair_wanted(mine, theirs)
            and _cppcmds._deep_lifted(mine, theirs, "and") is not None)


@pytest.mark.parametrize("op", ["and", "not"])
def test_an_isolated_read_keeps_its_view_where_the_lift_also_answers(tmp_path, op):
    """``cont & gate`` / ``cont - gate``: the contacts' view answers, not the lift; KLayout's answer."""
    path = str(tmp_path / "cont.gds")
    block._block(path)
    _layout, reads = block._open(path)
    assert _cpphier.audit_entry(reads[CONT]) is not None, "the contacts are an audited read"
    assert _lifts(reads, CONT, GATE), "the fixture's pair is one the lift takes"
    got = reads[CONT] & reads[GATE] if op == "and" else reads[CONT] - reads[GATE]
    assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
    want = (lambda k: k[CONT] & k[GATE]) if op == "and" else (lambda k: k[CONT] - k[GATE])
    assert block._same_as_klayout(got, path, want)


def test_a_selection_over_the_answer_is_decided_per_stored_row(tmp_path):
    """``(cont & gate).interacting(act)``: answered on the view's stored rows (hier_meet), as KLayout."""
    path = str(tmp_path / "cont.gds")
    block._block(path, union=True)
    _layout, reads = block._open(path)
    both = reads[CONT] & reads[GATE]
    before = _cpphier.route_counts()["hier"].get("interacting", 0)
    got = both.interacting(reads[ACT])
    assert _cpphier.route_counts()["hier"].get("interacting", 0) == before + 1
    assert block._same_as_klayout(got, path, lambda k: (k[CONT] & k[GATE]).interacting(k[ACT]))


def test_a_receiver_without_a_view_still_takes_the_lift(tmp_path, monkeypatch):
    """``act & gate`` over the abutting active strip: the lift answers (a deep owner), before the cover route."""
    path = str(tmp_path / "cont.gds")
    block._block(path, union=True)
    _layout, reads = block._open(path)
    from davinci.cpproute import CppLayer

    # the shipped share: the strip, every image of it abutting its
    # neighbours', is an abutting read (the fixture's 1.0 keeps it isolated)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", SHIPPED_MAX_FLAT_SHARE)
    assert _cpphier.hier_view(CppLayer.adopt(reads[ACT])) is None, "the strip is no isolated read"
    assert _lifts(reads, ACT, GATE), "the fixture's pair is one the lift takes"
    got = reads[ACT] & reads[GATE]
    assert not isinstance(got, CppLayer), type(got).__name__
    assert block._same_as_klayout(got, path, lambda k: k[ACT] & k[GATE])


def _built_reads(tmp_path, monkeypatch):
    """The block with the abutting strip, both ACT's and GATE's flat regions built as an earlier command builds them."""
    from davinci.cpproute import CppLayer

    path = str(tmp_path / "cont.gds")
    block._block(path, union=True)
    _layout, reads = block._open(path)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", SHIPPED_MAX_FLAT_SHARE)
    assert _cpphier.hier_view(CppLayer.adopt(reads[ACT])) is None, "the strip is no isolated read"
    for key in (ACT, GATE):                          # loop-ok: two reads
        assert isinstance(reads[key], CppLayer), "the route adopts each read once"
        reads[key]._cpp_region()                     # noqa: SLF001 -- what an earlier command does
        assert CppLayer.__dict__["_handle"].__get__(reads[key], CppLayer) is not None
    return path, reads


@pytest.mark.parametrize("op", ["and", "not"])
def test_a_read_whose_flat_region_was_built_takes_the_lift_in_the_cover_routes_place(
        tmp_path, monkeypatch, op):
    """``act & gate`` / ``act - gate`` after earlier commands built both reads' flat regions: the lift.

    A deck that shares its reads with a deck run before it in one process
    (the IHP antenna deck after the main deck's setup) receives each read
    with the flat region that setup's commands built. Where the cover route
    would take such a pair (an abutting read), the lift answers it instead
    (a deep owner), as for fresh reads: the cover route's flat answer made
    every boolean after it flat too. Measured on
    FMD_QNC_09_greyhound_ihp_top: the antenna deck's derivation block took
    400-421 s through the cover route and 11 s lifted.
    """
    from davinci.cpproute import CppLayer

    path, reads = _built_reads(tmp_path, monkeypatch)
    assert not _cppcmds._deep_pair_wanted(reads[ACT], reads[GATE]), "built reads are flat by default"
    assert _cppcmds._deep_pair_wanted(reads[ACT], reads[GATE], built_ok=True)
    assert _cpphier_cover.cover_takes(reads[ACT], reads[GATE]), "the strip is an abutting read"
    got = reads[ACT] & reads[GATE] if op == "and" else reads[ACT] - reads[GATE]
    assert not isinstance(got, CppLayer), type(got).__name__
    want = (lambda k: k[ACT] & k[GATE]) if op == "and" else (lambda k: k[ACT] - k[GATE])
    assert block._same_as_klayout(got, path, want)


@pytest.mark.parametrize("op", ["and", "not"])
def test_a_built_pair_the_cover_route_would_not_take_stays_flat(tmp_path, monkeypatch, op):
    """With the cover route off, the same built pair is answered by the flat route from the regions it holds."""
    from davinci.cpproute import CppLayer

    path, reads = _built_reads(tmp_path, monkeypatch)
    _cpphier_cover.set_cover_enabled(False, small_receiver=False, placed_partial=False)
    assert not _cpphier_cover.cover_takes(reads[ACT], reads[GATE])
    got = reads[ACT] & reads[GATE] if op == "and" else reads[ACT] - reads[GATE]
    assert isinstance(got, CppLayer), type(got).__name__
    want = (lambda k: k[ACT] & k[GATE]) if op == "and" else (lambda k: k[ACT] - k[GATE])
    assert block._same_as_klayout(got, path, want)


def test_a_built_read_joined_to_an_empty_layer_is_the_read_again(tmp_path, monkeypatch):
    """``act.join(empty)`` after act's region was built: the read re-adopted, no handle -- nothing computed."""
    from davinci.cpproute import CppLayer

    path, reads = _built_reads(tmp_path, monkeypatch)
    got = reads[ACT].join(reads[block.EMPTY])
    assert type(got) is CppLayer, type(got).__name__
    assert got is not reads[ACT]
    assert CppLayer.__dict__["_handle"].__get__(got, CppLayer) is None
    assert object.__getattribute__(got, "_source") is object.__getattribute__(reads[ACT], "_source")
    assert block._same_as_klayout(got, path, lambda k: k[ACT])


@pytest.mark.parametrize("floor", ["shipped", 0])
def test_a_partner_of_few_images_is_related_merged(tmp_path, monkeypatch, floor):
    """Gate's few placed images: merged below the floor, placed at a floor of 0; KLayout's answer either way."""
    path = str(tmp_path / "cont.gds")
    block._block(path, union=True)
    _layout, reads = block._open(path)
    _cpphier_cover.set_cover_enabled(True, placed_partial=True)
    if floor == 0:
        monkeypatch.setattr(_cpphier_cover, "PLACED_PARTNER_MIN_IMAGES", 0)
    assert _cpphier_cover.PLACED_PARTNER_MIN_IMAGES > 1000 or floor == 0, "the shipped floor is a chip's"
    counts = _cpphier.route_counts()
    placed = counts["hier"].get("partial against placed images", 0)
    merged = counts["refused"].get("placed partner: few images, merged", 0)
    got = reads[CONT] & reads[GATE]
    counts = _cpphier.route_counts()
    moved_placed = counts["hier"].get("partial against placed images", 0) - placed
    moved_merged = counts["refused"].get("placed partner: few images, merged", 0) - merged
    assert (moved_placed, moved_merged) == ((0, 1) if floor == "shipped" else (1, 0))
    assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
    assert block._same_as_klayout(got, path, lambda k: k[CONT] & k[GATE])
