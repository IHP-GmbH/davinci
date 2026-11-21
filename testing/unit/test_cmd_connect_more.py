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
"""The group-10 six: netter, connect_global, the soft pair, and the
two recorded flags.

``connect_global`` is the load-bearing one: a global net is ONE net
everywhere, so disconnected components on the declared layer -- and
anything hard-connected to them -- collapse into one net id after
extraction, whatever the geometry between them. Two names stay two
nets; a layer under two names pulls both into one. The soft pair forms
connectivity exactly as the hard commands -- their missing directional
check is a NAMED GAP, asserted here as absent so its arrival is a
visible event. ``top_level`` and ``name_prefix`` record and change
nothing, which is all the reference's netlist-database semantics can
mean on an engine that builds none.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci


def _layout(tmp_path, name, layers):
    """Write boxes per layer; return the opened davinci layout.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    layers : dict
        ``{layer: [boxes]}``.

    Returns
    -------
    davinci.layout.Layout
        The opened layout.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for num, boxes in layers.items():                # loop-ok: fixtures
        for box in boxes:                            # loop-ok: fixtures
            top.shapes(layout.layer(num, 0)).insert(box)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path)


def _net_ids(conn, layer):
    """The distinct net ids on a layer, as a sorted list."""
    got = conn.nets(layer)
    # READ BACK FROM WHEREVER THE RUN PUT THEM: the ids are a tensor on
    # the run's device (a numpy view of a device tensor raises), or numpy
    # on a CPU run's C++ route.
    return sorted(set(np.asarray(got.net_ids).tolist()))


class TestNetter:
    """The reference's name for a fresh connectivity."""

    def test_it_is_a_fresh_connectivity(self, tmp_path):
        layout = _layout(tmp_path, "nt", {1: [kdb.Box(0, 0, 100, 100)]})
        a = layout.netter()
        b = layout.netter()
        assert type(a).__name__ == "Connectivity"
        assert a is not b                    # fresh each time


class TestConnectGlobal:
    """One name, one net, whatever the geometry."""

    def test_disconnected_shapes_share_the_global_net(self, tmp_path):
        layout = _layout(tmp_path, "gl", {1: [
            kdb.Box(0, 0, 1000, 1000), kdb.Box(50000, 0, 51000, 1000)]})
        sub = layout.read_layer(1, 0)
        conn = layout.netter()
        conn.connect_global(sub, "BULK")
        assert len(_net_ids(conn, sub)) == 1

    def test_without_the_global_they_are_two_nets(self, tmp_path):
        """The baseline that makes the join meaningful."""
        layout = _layout(tmp_path, "gl0", {1: [
            kdb.Box(0, 0, 1000, 1000), kdb.Box(50000, 0, 51000, 1000)]})
        sub = layout.read_layer(1, 0)
        conn = layout.netter()
        conn.connect(sub, sub)
        assert len(_net_ids(conn, sub)) == 2

    def test_hard_connections_follow_the_global(self, tmp_path):
        """A metal touching one bulk shape joins the global net."""
        layout = _layout(tmp_path, "glh", {
            1: [kdb.Box(0, 0, 1000, 1000),
                kdb.Box(50000, 0, 51000, 1000)],
            2: [kdb.Box(500, 500, 2000, 800)]})
        bulk = layout.read_layer(1, 0)
        metal = layout.read_layer(2, 0)
        conn = layout.netter()
        conn.connect_global(bulk, "BULK")
        conn.connect(metal, bulk)
        both = set(_net_ids(conn, bulk)) | set(_net_ids(conn, metal))
        assert len(both) == 1

    def test_two_names_are_two_nets(self, tmp_path):
        layout = _layout(tmp_path, "gl2", {
            1: [kdb.Box(0, 0, 1000, 1000)],
            2: [kdb.Box(50000, 0, 51000, 1000)]})
        a = layout.read_layer(1, 0)
        b = layout.read_layer(2, 0)
        conn = layout.netter()
        conn.connect_global(a, "VDD")
        conn.connect_global(b, "VSS")
        assert _net_ids(conn, a) != _net_ids(conn, b)

    def test_a_layer_under_two_names_joins_them(self, tmp_path):
        """One physical layer in both names makes one net of both."""
        layout = _layout(tmp_path, "glj", {
            1: [kdb.Box(0, 0, 1000, 1000)],
            2: [kdb.Box(50000, 0, 51000, 1000)],
            3: [kdb.Box(90000, 0, 91000, 1000)]})
        a = layout.read_layer(1, 0)
        b = layout.read_layer(2, 0)
        c = layout.read_layer(3, 0)
        conn = layout.netter()
        conn.connect_global(a, "N1")
        conn.connect_global(b, "N1")
        conn.connect_global(b, "N2")
        conn.connect_global(c, "N2")
        ids = (set(_net_ids(conn, a)) | set(_net_ids(conn, b))
               | set(_net_ids(conn, c)))
        assert len(ids) == 1


class TestTheSoftPair:
    """Connectivity like the hard twins; the check a NAMED absence."""

    def test_soft_connect_joins_like_connect(self, tmp_path):
        layout = _layout(tmp_path, "sc", {
            1: [kdb.Box(0, 0, 1000, 1000)],
            2: [kdb.Box(500, 500, 2000, 800)]})
        a = layout.read_layer(1, 0)
        b = layout.read_layer(2, 0)
        conn = layout.netter()
        conn.soft_connect(a, b)
        assert len(set(_net_ids(conn, a)) | set(_net_ids(conn, b))) == 1

    def test_soft_connect_global_joins_like_its_twin(self, tmp_path):
        layout = _layout(tmp_path, "scg", {1: [
            kdb.Box(0, 0, 1000, 1000), kdb.Box(50000, 0, 51000, 1000)]})
        sub = layout.read_layer(1, 0)
        conn = layout.netter()
        conn.soft_connect_global(sub, "BULK")
        assert len(_net_ids(conn, sub)) == 1

    def test_the_missing_check_is_a_named_absence(self, tmp_path):
        """No error channel exists: the netter exposes NO method that
        reports soft-connection violations. When one arrives this
        test fails, which is the point -- its arrival must be a
        visible event, not a silent change."""
        layout = _layout(tmp_path, "gap", {1: [kdb.Box(0, 0, 10, 10)]})
        conn = layout.netter()
        assert not any("soft" in name and "violation" in name
                       for name in dir(conn))        # loop-ok: fixed


class TestTheRecordedFlags:
    """Accepted, recorded, consumed by nothing -- honestly."""

    def test_top_level_records(self, tmp_path):
        layout = _layout(tmp_path, "tl", {1: [kdb.Box(0, 0, 10, 10)]})
        conn = layout.netter()
        conn.top_level(True)
        assert conn._top_level is True
        conn.top_level(False)
        assert conn._top_level is False

    def test_name_prefix_records(self, tmp_path):
        layout = _layout(tmp_path, "np", {1: [kdb.Box(0, 0, 10, 10)]})
        conn = layout.netter()
        assert conn._name_prefix == "l"      # the reference's default
        conn.name_prefix("net_")
        assert conn._name_prefix == "net_"


class TestConnectImplicitExplicit:
    """The must-connect joins, label names to net ids."""

    @staticmethod
    def _with_labels(tmp_path, name):
        """Two disconnected bars, each labelled, plus a stranger.

        Returns
        -------
        tuple
            ``(layout, metal layer, labels layer)`` -- bars at x=0 and
            x=50, both labelled VDD; a third at x=90 labelled CLK.
        """
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        lay = layout.layer(1, 0)
        txt = layout.layer(5, 0)
        for x0, label in ((0, "VDD"), (50000, "VDD"),
                          (90000, "CLK")):           # loop-ok: fixtures
            top.shapes(lay).insert(kdb.Box(x0, 0, x0 + 1000, 1000))
            top.shapes(txt).insert(kdb.Text(label, kdb.Trans(
                kdb.Vector(x0 + 500, 500))))
        path = str(tmp_path / f"{name}.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        return (opened, opened.read_layer(1, 0),
                opened.read_labels(5, 0))

    def test_implicit_joins_same_named_subnets(self, tmp_path):
        layout, metal, labels = self._with_labels(tmp_path, "imp")
        conn = layout.netter()
        conn.connect(metal, labels)
        conn.connect_implicit("VDD")
        assert len(_net_ids(conn, metal)) == 2       # VDD one, CLK one

    def test_without_the_declaration_they_stay_apart(self, tmp_path):
        """The baseline: three bars, three nets."""
        layout, metal, labels = self._with_labels(tmp_path, "imp0")
        conn = layout.netter()
        conn.connect(metal, labels)
        assert len(_net_ids(conn, metal)) == 3

    def test_the_glob_discriminates(self, tmp_path):
        layout, metal, labels = self._with_labels(tmp_path, "impg")
        conn = layout.netter()
        conn.connect(metal, labels)
        conn.connect_implicit("V*")
        assert len(_net_ids(conn, metal)) == 2
        conn2 = layout.netter()
        conn2.connect(metal, labels)
        conn2.connect_implicit("X*")
        assert len(_net_ids(conn2, metal)) == 3      # nothing matched

    def test_the_cell_glob_gates_the_join(self, tmp_path):
        layout, metal, labels = self._with_labels(tmp_path, "impc")
        conn = layout.netter()
        conn.connect(metal, labels)
        conn.connect_implicit("NOPE*", "VDD")
        assert len(_net_ids(conn, metal)) == 3       # cell unmatched
        conn2 = layout.netter()
        conn2.connect(metal, labels)
        conn2.connect_implicit("*", "VDD")
        assert len(_net_ids(conn2, metal)) == 2

    def test_explicit_joins_the_listed_names(self, tmp_path):
        """VDD and CLK joined by name, connected or not."""
        layout, metal, labels = self._with_labels(tmp_path, "exp")
        conn = layout.netter()
        conn.connect(metal, labels)
        conn.connect_explicit(["VDD", "CLK"])
        assert len(_net_ids(conn, metal)) == 1

    def test_explicit_matches_names_exactly_not_as_globs(self, tmp_path):
        layout, metal, labels = self._with_labels(tmp_path, "expx")
        conn = layout.netter()
        conn.connect(metal, labels)
        conn.connect_explicit(["V*", "C*"])          # literal names
        assert len(_net_ids(conn, metal)) == 3

    def test_clear_connections_clears_the_declarations(self, tmp_path):
        layout, metal, labels = self._with_labels(tmp_path, "clr")
        conn = layout.netter()
        conn.connect(metal, labels)
        conn.connect_implicit("VDD")
        conn.clear_connections()
        conn.connect(metal, labels)
        assert len(_net_ids(conn, metal)) == 3

    def test_bad_arguments_are_refused(self, tmp_path):
        layout, _metal, _labels = self._with_labels(tmp_path, "bad")
        conn = layout.netter()
        with pytest.raises(TypeError, match="non-empty"):
            conn.connect_implicit("")
        with pytest.raises(TypeError, match="list of net names"):
            conn.connect_explicit("VDD")
