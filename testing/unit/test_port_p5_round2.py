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
"""Name matching and strict extraction through native connectivity columns."""

import fnmatch

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel as core
from davinci.settings import settings


NAMES = ["", "a", "b", "^", "!", "-", "[", "]", "a/b", "a\\b", "a\nb", "a\0b", "é", "界", "🙂", "é界", "a-b", ":", "alpha"]
PATTERNS = ["", "*", "?", "??", "[a-b]", "[^a]", "[!a]", "[!]]", "[]]", "[z-a]", "[!z-a]", "[a--b]", "[a--!]", "[[:alpha:]]", "[a-b--c]", "[", "[!]", "*?*?*", "[é-🙂]", "a?b", "a\0*", "a\\*"]


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("cell", [None, "?", "[^a]", "[!a]", "*界", "[z-a]"])
def test_native_implicit_globs_equal_the_reference_case_sensitive_match(pattern, cell):
    # Each distinct name appears on two isolated nets. A matching name joins
    # only its two nets; names that share a glob never join each other.
    strings = [name for name in NAMES for _ in range(2)]
    labels = np.arange(len(strings), dtype=np.int64)
    got = core.port_p5_name_remap(len(labels), [(strings, labels)],
                                  [(cell, pattern)], [], "界", threads=1)
    first = labels[::2]
    active = cell is None or fnmatch.fnmatchcase("界", cell)
    matches = np.array([active and fnmatch.fnmatchcase(name, pattern) for name in NAMES])
    assert got[::2].tolist() == first.tolist()
    assert got[1::2].tolist() == np.where(matches, first, first+1).tolist()


@pytest.mark.parametrize("cell,top", [("[^a]", "^"), ("[^a]", "b"), ("?", "🙂"), ("a?b", "a\0b")])
def test_native_explicit_cell_globs_keep_the_reference_meaning(cell, top):
    names = ["é", "界", "🙂", "é"]
    got = core.port_p5_name_remap(4, [(names, np.arange(4))], [],
                                  [(cell, names)], top, threads=1)
    assert got.tolist() == ([0]*4 if fnmatch.fnmatchcase(top, cell) else list(range(4)))


def _layout_file(tmp_path, deep, angle, mag):
    import _gdsgen as g

    gate = [(0, 0), (0, 100), (100, 100), (100, 0)]
    metal = [(0, 0), (0, 100), (250, 100), (250, 0)]
    body = g.boundary(1, 0, gate) + g.boundary(2, 0, metal)
    cells = g.structure("LEAF", body)
    cells += g.structure("MID", g.sref("LEAF", 7, -3, angle=angle, mag=mag, reflect=True))
    cells += g.structure("UP", g.sref("MID", 31, 17, reflect=True, angle=90))
    refs = b"".join(g.sref("UP", 3000*i, 0, reflect=bool(i % 2), angle=90*(i % 4)) for i in range(8))
    refs += g.aref("UP", 30000, 0, 2, 2, 3000, 3000)
    cells += g.structure("TOP", refs)
    path = tmp_path / "transforms.gds"
    path.write_bytes(g.library(cells))
    if not deep:
        layout = kdb.Layout()
        layout.read(str(path))
        layout.top_cell().flatten(True)
        layout.write(str(path))
    return str(path)


def _answers(path):
    from _cmdantenna import region_of, values_of

    layout = davinci.Layout(path)
    gate, metal = layout.read_layer(1), layout.read_layer(2)
    conn = layout.connectivity()
    conn.connect(gate, metal)
    conn.extract()
    count = len(set(conn.nets(metal).net_ids.tolist()))
    hit = conn.antenna_check(gate, metal, 1)
    answer = region_of(hit), sorted(values_of(hit))
    return count, answer, conn._cpp


def _antenna_answer(region, values):
    """An antenna answer as data: its merged polygons, row count and values."""
    return {"merged": sorted(str(polygon) for polygon in region.merged().each()),
            "rows": region.count(), "values": values}


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("angle,mag", [(0, 1), (90, 2), (30, 1), (37, .75)])
def test_extraction_and_antenna_match_the_old_body_on_general_placements(
        request, tmp_path, monkeypatch, deep, angle, mag):
    """The old body's antenna answer (its flat extraction, even on a deep
    source, which also covers placements the old deep grouping cannot
    resolve) is frozen in ``data/frozen/test_port_p5_round2.json``."""
    from _frozen import Frozen

    path = _layout_file(tmp_path, deep, angle, mag)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99 if deep else 0)
    got_count, (got_region, got_values), native = _answers(path)
    assert native == ("deep" if deep else "flat")
    assert got_count == 12
    got, want = Frozen(__file__).expect(request, _antenna_answer(got_region, got_values))
    assert got == want
    reference = kdb.Layout()
    reference.read(path)
    metal = kdb.Region(reference.top_cell().begin_shapes_rec(reference.layer(2, 0))).merged()
    assert (got_region ^ metal).is_empty()


@pytest.mark.parametrize("failure", [MemoryError, OverflowError, ValueError, NotImplementedError])
def test_deep_native_errors_propagate_without_reentering_the_old_extraction(tmp_path, monkeypatch, failure):
    from davinci import cppnets, cpproute

    path = _layout_file(tmp_path, True, 0, 1)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99)
    layout = davinci.Layout(path)
    gate, metal = layout.read_layer(1), layout.read_layer(2)
    conn = layout.connectivity()
    conn.connect(gate, metal)
    calls = []

    def cannot_expand(*_args, **_kwargs):
        calls.append(True)
        raise failure("native expansion declined")

    real_expand = cppnets._expand_layers
    monkeypatch.setattr(cppnets, "_expand_layers", cannot_expand)
    before = cpproute.route_counts()
    with pytest.raises(failure, match="native expansion declined"):
        conn.extract()
    assert calls == [True]
    assert cpproute.route_counts() == before
    assert conn._labels is None
    # Optional shortcut callers retain their documented decline result.
    assert cppnets.stack_nets([gate, metal], {(0, 1)}) is None
    monkeypatch.setattr(cppnets, "_expand_layers", real_expand)
    if failure is MemoryError:
        # An allocation failure leaves the connectivity unextracted, so a
        # retry once memory is back extracts it deep.
        conn.extract()
        assert conn._cpp == "deep"


@pytest.mark.parametrize("anonymous_first", [False, True])
def test_deep_attribution_refusal_is_the_old_bodys_error(tmp_path, monkeypatch, anonymous_first):
    path = _layout_file(tmp_path, True, 0, 1)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99)
    layout = davinci.Layout(path)
    gate = layout.read_layer(1)
    anonymous = davinci.Layer.from_vertices(7, 0, np.array([0, 0, 100, 100], dtype=np.int32),
                                            np.array([0, 100, 100, 0], dtype=np.int32), np.array([4]))
    conn = layout.connectivity()
    conn.connect(*((anonymous, gate) if anonymous_first else (gate, anonymous)))
    # a layer with no cell attribution refuses the deep extraction
    with pytest.raises(NotImplementedError):
        conn.extract()
