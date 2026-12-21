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
"""The deep net extraction reads each layer's copies ON DEMAND.

``davinci._kernel.net_components`` takes, beside eager ``(x, y, sizes)``
streams, a CALLABLE per layer with a summary ``(rings, vertices,
banded_edges)`` known before the call: the C++ extraction calls it just
before the layer's first join and drops what it answered after the
layer's last. :func:`davinci.cppnets.stack_nets` feeds it so
(:class:`davinci.cppnets._LayerFeed`): a hierarchical layer's copies are
expanded when its first join needs them, not all layers' at once.

What is pinned: the summary a feed knows equals what its expansion
answers; the labels of the on-demand form are the eager form's, at the
C++ entry and through ``Connectivity``; every layer is read once, in join
order, and its arrays are gone when a layer whose first join follows its
last is read; a stream of other than the summary's rings is refused; a
provider's own exception comes back as itself.

The case is ``data/antenna_hier`` (one unit placed five times, a strap in
the top cell): the contact and poly layers are expanded, the diode (top
cell only) is its own rows.
"""

import gc
import weakref

import numpy as np
import pytest

import _cmdantenna as ca
import _cmdconn as cc
from davinci import _kernel, cppnets
from davinci.settings import settings

pytestmark = pytest.mark.host

FIXTURE = ca.load("antenna_hier")
ORDER = ["p", "g", "c", "m1", "d1"]
#: The declared pairs over ORDER, self pairs included (what stack_nets joins).
PAIRS = sorted({(ORDER.index(a), ORDER.index(b)) for a, b in FIXTURE["connects"]}  # loop-ok: fixed
               | {(k, k) for k in range(len(ORDER))})                                # loop-ok: fixed


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """The case opened once; the layers in ORDER.

    Returns
    -------
    tuple
        The layout and the list of layers.
    """
    layout = ca.opened(FIXTURE, str(tmp_path_factory.mktemp("lazynets")), "gds")
    found = cc.layers(FIXTURE, layout)
    return layout, [found[name] for name in ORDER]  # loop-ok: fixed


@pytest.fixture()
def cpp_deep():
    """Every layer of this case deep (its ratio is 0.43); restored on exit."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def _top(layers):
    plan = cppnets._stack_plan(layers)                       # pylint: disable=protected-access
    return int(plan["ident"][int(plan["top"])])


def _eager(layers):
    """The eager expansion: streams and sources per layer."""
    streams, sources, _counts, _inputs = cppnets._expand_layers(layers, _top(layers), 1)  # pylint: disable=protected-access
    return streams, sources


def _feeds(layers):
    return cppnets._layer_feeds(layers, _top(layers), 1)   # pylint: disable=protected-access


def _summary_of(sizes):
    sizes = np.asarray(sizes)
    big = sizes > _kernel.NET_INDEXED_RING_VERTICES
    return int(sizes.shape[0]), int(sizes.sum()), int(sizes[big].sum())


def _recorded(streams, calls, refs):
    """Providers over eager streams that record their calls and weak-reference their arrays."""
    def provider(k, stream):
        def read():
            gc.collect()
            calls.append((k, sorted(j for j, ref in refs.items() if ref() is None)))  # loop-ok: fixed
            x, y, sizes = (np.array(c) for c in stream)      # fresh arrays, this call's own
            refs[k] = weakref.ref(sizes)
            return x, y, sizes
        return read
    return [provider(k, stream) for k, stream in enumerate(streams)]  # loop-ok: fixed


class TestTheSummaries:
    """A feed knows its stream's rings, vertices and banded edges before reading it."""

    def test_each_feed_knows_its_stream_before_reading_it(self, opened):
        _layout, layers = opened
        for feed in _feeds(layers):                          # loop-ok: fixed
            assert feed.source is None
            stream = feed()
            assert feed.summary == _summary_of(stream[2])
            if feed.inputs is None:
                assert feed.source is None, "its own rows have no source row per copy"
            else:
                assert feed.source is not None and feed.source.shape[0] == feed.summary[0]

    def test_the_case_expands_some_layers_and_keeps_the_others_rows(self, opened):
        _layout, layers = opened
        feeds = _feeds(layers)
        expanded = [feed for feed in feeds if feed.inputs is not None]   # loop-ok: fixed
        own = [feed for feed in feeds if feed.inputs is None]            # loop-ok: fixed
        assert expanded and own
        assert all(feed.summary[0] > feed.rows for feed in expanded)    # loop-ok: fixed
        assert all(feed.summary[0] == feed.rows for feed in own)        # loop-ok: fixed
        assert all(feed.stream is None for feed in expanded)            # loop-ok: fixed

    def test_the_summaries_are_the_eager_expansions(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        assert [feed.summary for feed in _feeds(layers)] == [_summary_of(s[2]) for s in streams]  # loop-ok: fixed

    def test_the_indexed_ring_bound_is_the_extractions(self):
        assert _kernel.NET_INDEXED_RING_VERTICES == 32

    def test_the_native_summary_weights_each_row_by_its_copies(self):
        sizes = np.array([4, 40, 8, 33], dtype=np.int64)
        assert _kernel.port_netstack_summary(sizes) == _summary_of(sizes) == (4, 85, 73)
        assert _kernel.port_netstack_summary(sizes, np.array([1, 2, 0, 3])) == (6, 4 + 80 + 99, 80 + 99)
        assert _kernel.port_netstack_summary(sizes, threshold=40) == (4, 85, 0)
        assert _kernel.port_netstack_summary(np.empty(0, dtype=np.int64)) == (0, 0, 0)
        with pytest.raises(ValueError, match="multiplicities"):
            _kernel.port_netstack_summary(sizes, np.array([1, 2]))


class TestTheLabels:
    """The on-demand form labels exactly as the eager form."""

    def test_on_demand_and_eager_label_alike_at_the_entry(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        want, want_stats = _kernel.net_components(streams, PAIRS, 1)
        feeds = _feeds(layers)
        got, stats = _kernel.net_components(feeds, PAIRS, 1, summaries=[f.summary for f in feeds])  # loop-ok: fixed
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        assert stats["nets"] == want_stats["nets"] > 1
        assert stats["box_candidates"] == want_stats["box_candidates"]
        assert all(feed.source is not None for feed in feeds if feed.inputs is not None)  # loop-ok: fixed

    def test_eager_entries_and_callables_may_mix(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        want, _ = _kernel.net_components(streams, PAIRS, 1)
        mixed = [s if k % 2 else (lambda s=s: s) for k, s in enumerate(streams)]  # loop-ok: fixed
        got, _ = _kernel.net_components(mixed, PAIRS, 1, summaries=[_summary_of(s[2]) for s in streams])  # loop-ok: fixed
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_the_connectivity_extracts_as_the_eager_form_did(self, opened, cpp_deep, monkeypatch):
        layout, layers = opened

        def eager(feeds, links, threads):
            """The eager call over the feeds' streams."""
            return cppnets._net_components([feed() for feed in feeds], links, threads)  # loop-ok: fixed  # pylint: disable=protected-access

        def extracted(conn):
            copies = conn._copies                              # pylint: disable=protected-access
            return (conn._n_nets, [np.asarray(lab) for lab in conn._labels],  # loop-ok: fixed  # pylint: disable=protected-access
                    np.asarray(copies["comp"]), np.asarray(copies["torn"]),
                    np.asarray(copies["bounds"]), list(copies["cbounds"]))

        lazy = layout.connectivity()
        for a, b in FIXTURE["connects"]:                      # loop-ok: fixed
            lazy.connect(layers[ORDER.index(a)], layers[ORDER.index(b)])
        lazy.extract()
        assert lazy._cpp == "deep"                             # pylint: disable=protected-access
        monkeypatch.setattr(cppnets, "_net_components_source", eager)
        fresh = layout.connectivity()
        for a, b in FIXTURE["connects"]:                      # loop-ok: fixed
            fresh.connect(layers[ORDER.index(a)], layers[ORDER.index(b)])
        fresh.extract()
        got, want = extracted(lazy), extracted(fresh)
        assert got[0] == want[0]
        for mine, theirs in zip(got[1], want[1]):            # loop-ok: fixed
            np.testing.assert_array_equal(mine, theirs)
        for mine, theirs in zip(got[2:5], want[2:5]):        # loop-ok: fixed
            np.testing.assert_array_equal(mine, theirs)
        assert got[5] == want[5]
        assert bool(got[3].any()), "the case has a torn row"
        # and the answers read the copies again, identically
        m1 = layers[ORDER.index("m1")]
        np.testing.assert_array_equal(np.asarray(lazy.nets(m1).net_ids), np.asarray(fresh.nets(m1).net_ids))


class TestOnDemand:
    """Each layer is read once, in join order, and dropped after its last join."""

    def test_each_layer_is_read_once_in_join_order_and_dropped_after_its_last_join(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        want, _ = _kernel.net_components(streams, PAIRS, 1)
        calls, refs = [], {}
        got, _ = _kernel.net_components(_recorded(streams, calls, refs), PAIRS, 1,
                                        summaries=[_summary_of(s[2]) for s in streams])  # loop-ok: fixed
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        # the cross joins run in stack order -- (0,1), (0,2), (2,3), (2,4) -- each layer's self
        # join before its first cross join, or after its last for a layer that only asks, so
        # the layers are read 0, 1, 2, 3, 4, once each
        assert [k for k, _dead in calls] == [0, 1, 2, 3, 4]  # loop-ok: fixed
        dead_when_read = dict(calls)
        assert 1 in dead_when_read[2], "g's last join (0,1) precedes c's first"
        assert 0 in dead_when_read[3], "p's last join (0,2) precedes m1's first"
        assert 2 not in dead_when_read[4], "c is still joined after d1 is read"
        gc.collect()
        assert all(ref() is None for ref in refs.values()), "every stream is released when the call returns"  # loop-ok: fixed

    def test_a_stream_of_other_than_the_summarys_rings_is_refused(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        summaries = [_summary_of(s[2]) for s in streams]  # loop-ok: fixed
        rings, vertices, banded = summaries[2]
        summaries[2] = (rings + 1, vertices, banded)
        with pytest.raises(ValueError, match="rings"):
            _kernel.net_components([(lambda s=s: s) for s in streams], PAIRS, 1, summaries=summaries)  # loop-ok: fixed

    def test_a_providers_failure_comes_back_as_itself_and_releases_the_rest(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        calls, refs = [], {}
        providers = _recorded(streams, calls, refs)

        def failing():
            raise MemoryError("no room for the contacts")

        providers[2] = failing
        with pytest.raises(MemoryError, match="no room for the contacts"):
            _kernel.net_components(providers, PAIRS, 1, summaries=[_summary_of(s[2]) for s in streams])  # loop-ok: fixed
        assert [k for k, _dead in calls] == [0, 1], "nothing past the failing layer was read"  # loop-ok: fixed
        gc.collect()
        assert all(ref() is None for ref in refs.values())  # loop-ok: fixed

    def test_the_summary_count_must_match_the_layers(self, opened):
        _layout, layers = opened
        streams, _sources = _eager(layers)
        with pytest.raises(ValueError, match="summaries"):
            _kernel.net_components(streams, PAIRS, 1, summaries=[_summary_of(s[2]) for s in streams][:-1])  # loop-ok: fixed


class TestTotalsKeepNoCopies:
    """``component_totals`` sweeps a layer's copies once and keeps none it did not find held.

    The IHP antenna deck's ``antenna_check`` measures the contacts (70.9 M placed rings on
    basilisk) once; kept expanded, they stayed 2.8 GB until the next extension dropped them,
    read by nothing. A layer its extension holds (the newest of a growing stack) is read as held.
    """

    def _extracted(self, opened):
        layout, layers = opened
        conn = layout.connectivity()
        for a, b in FIXTURE["connects"]:                      # loop-ok: fixed
            conn.connect(layers[ORDER.index(a)], layers[ORDER.index(b)])
        conn.extract()
        assert conn._cpp == "deep"                             # pylint: disable=protected-access
        return conn, layers

    def test_an_antenna_check_leaves_no_layer_expanded(self, opened, cpp_deep):
        conn, layers = self._extracted(opened)
        streams = conn._copies["streams"]                      # pylint: disable=protected-access
        g, c = layers[ORDER.index("g")], layers[ORDER.index("c")]
        assert all(held is None for held in streams._held[:4]), "nothing is held after the extraction"  # loop-ok: fixed  # pylint: disable=protected-access
        got = conn.antenna_check(g, c, 0.0)
        assert int(got.size) > 0, "every net with a contact violates a ratio of 0"
        assert all(held is None for held in streams._held[:4]), "the sweep kept no copies"  # loop-ok: fixed  # pylint: disable=protected-access

    def test_a_held_layer_is_read_as_held_and_the_totals_agree(self, opened, cpp_deep):
        conn, layers = self._extracted(opened)
        other, _ = self._extracted(opened)
        streams = conn._copies["streams"]                      # pylint: disable=protected-access
        g, c = layers[ORDER.index("g")], layers[ORDER.index("c")]
        k = ORDER.index("c")
        held = streams[k]
        assert streams._held[k] is held                        # pylint: disable=protected-access
        got = conn.antenna_check(g, c, 0.0)
        assert streams._held[k] is held, "a held layer stays held"  # pylint: disable=protected-access
        want = other.antenna_check(g, c, 0.0)
        assert other._copies["streams"]._held[k] is None       # pylint: disable=protected-access
        np.testing.assert_array_equal(np.asarray(got.sizes), np.asarray(want.sizes))
        np.testing.assert_array_equal(np.asarray(got.net_ids), np.asarray(want.net_ids))
