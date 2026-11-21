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
"""Exact net partitions, antenna markers and per-net values across the corpus."""

import davinci
import klayout.db as db
import pytest

from hiercorpus import FAMILIES, write
from hiercorpus.commands import connectivity
from hiercorpus.compare import assert_equal, assert_flat_equal, marker_rows, polygon, report_snapshot, snapshot
from hiercorpus.runtime import corpus_runtime as corpus_runtime

pytestmark = [pytest.mark.host]
__all__ = ["corpus_runtime"]
VARIANTS = ("connect", "connect_global", "soft_connect", "soft_connect_global",
            "connect_implicit", "connect_explicit", "top_level", "name_prefix",
            "clear_connections", "cache_rule_pairs", "extract", "nets",
            "antenna_check", "evaluate_nets")


@pytest.fixture(scope="module", params=FAMILIES)
def corpus(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("nets_" + request.param)
    return request.param, write(root, request.param)


def _configured(path, variant):
    layout = davinci.Layout(str(path), top_cell="TOP")
    conn, gate, metal = connectivity(layout)
    if variant == "connect_global":
        conn.connect_global(metal, "supply")
    elif variant == "soft_connect":
        conn.soft_connect(gate, metal)
    elif variant == "soft_connect_global":
        conn.soft_connect_global(metal, "supply")
    elif variant == "connect_implicit":
        conn.connect_implicit("signal*")
    elif variant == "connect_explicit":
        conn.connect_explicit(["signal", "supply"])
    elif variant == "top_level":
        conn.top_level(True)
    elif variant == "name_prefix":
        conn.name_prefix("net_")
    elif variant == "clear_connections":
        conn.clear_connections()
        conn.connect(gate, metal)
    elif variant == "cache_rule_pairs":
        conn.cache_rule_pairs(False)
    elif variant == "extract":
        conn.extract()
    return conn, gate, metal


def _partition(layer):
    """Net numbers are local; compare the exact polygon set belonging to each."""
    ids = layer.net_ids
    records = marker_rows(layer, provenance=True)
    frames = layer._net_frame
    core = getattr(layer.layout, "core", layer.layout)
    names = core.cells.names
    groups = {}
    for values, row, trace in records:
        net = int(ids[row])
        frame = "TOP" if frames is None else names[int(frames[net])]
        assert frame in trace, ("net resolution frame missing from report ancestry", frame)
        region = groups.setdefault((net, trace[frame].to_s()), db.Region())
        mark = values[0]
        for contour in mark:
            region.insert(db.Polygon.from_s(contour))
    return sorted(tuple(sorted(polygon(p) for p in region.merged().each()))
                  for region in groups.values())


@pytest.mark.parametrize("variant", VARIANTS)
def test_connectivity_flat_equivalence(corpus, variant, tmp_path):
    _, paths = corpus
    answers = []
    for path in paths:
        conn, gate, metal = _configured(path, variant)
        if variant == "antenna_check":
            answer = conn.antenna_check(gate, metal, 2)
            answers.append((snapshot(answer), report_snapshot(answer, tmp_path / (path.stem + ".lyrdb"))))
        elif variant == "evaluate_nets":
            answer = conn.evaluate_nets(gate, {"metal": metal}, "put('metal_area', area(metal))")
            answers.append(snapshot(answer))
        else:
            answers.append(_partition(conn.nets(metal)))
    assert_equal(answers[0], answers[1])


def _oracle(path):
    layout = db.Layout()
    layout.read(str(path))
    l2n = db.LayoutToNetlist(layout.cell("TOP").begin_shapes_rec(layout.layer(1, 0)))
    l2n.threads = 1
    l2n.include_floating_subcircuits = True
    l2n.max_vertex_count = 0
    l2n.area_ratio = 0
    regions = {k: l2n.make_layer(layout.layer(k, 0), str(k)) for k in (5, 6, 8, 19, 10)}
    for a, b in ((5, 6), (6, 8), (8, 19), (19, 10)):
        l2n.connect(regions[a])
        l2n.connect(regions[b])
        l2n.connect(regions[a], regions[b])
    l2n.extract_netlist()
    return layout, l2n, regions


def test_nets_deep_reference(corpus):
    _, paths = corpus
    conn, _, metal = _configured(paths[0], "connect")
    got = _partition(conn.nets(metal))
    layout, l2n, regions = _oracle(paths[0])
    # Extraction is hierarchical. Flatten the extracted netlist to enumerate
    # independently placed floating subcircuits in the original top frame.
    l2n.netlist().flatten()
    top = l2n.netlist().top_circuit()
    want = []
    if top is not None:
        for net in top.each_net():
            shapes = l2n.shapes_of_net(net, regions[8], True).merged()
            if not shapes.is_empty():
                want.append(tuple(sorted(polygon(p) for p in shapes.each())))
    assert layout.cell("TOP") is not None  # Keep source alive through retrieval.
    assert_equal(got, sorted(want))


@pytest.mark.parametrize("ratio", (2, 25))
def test_antenna_deep_reference(corpus, ratio):
    _, paths = corpus
    conn, gate, metal = _configured(paths[0], "connect")
    got = conn.antenna_check(gate, metal, ratio)
    layout, l2n, regions = _oracle(paths[0])
    # Compared as flattened geometry: NOT both ways (1-dbu opening).
    assert_flat_equal(got, l2n.antenna_check(regions[5], regions[8], ratio))
    assert layout.cell("TOP") is not None
