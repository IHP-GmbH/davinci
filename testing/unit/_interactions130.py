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
"""Compare public calls with the installed 1.3.0 release's frozen answers."""

import functools
import json
from pathlib import Path

import pytest
from _frozen import comparable

TABLE = Path(__file__).parent / "data/frozen/test_interactions_130.json"


def _frames(layer, pairs):
    """Return sorted realisations, retaining the exact transform values."""
    frames = layer._pair_frames
    if frames is None:
        return None
    ptr = frames["ptr"].tolist()
    return sorted((int(a), int(b), *row) for k, (a, b) in enumerate(pairs)
                  for row in zip(*(frames[key][ptr[k]:ptr[k+1]].tolist()
                                   for key in ("angle", "mag", "mirror", "dx", "dy"))))


def _groups(layer):
    """Canonical group members and the cell and level where each resolves."""
    groups = layer.interaction_groups_csr
    if groups is None:
        return None
    ptr, mem = groups["group_ptr"].tolist(), groups["members"].tolist()
    return sorted((sorted(mem[a:b]), int(groups["top_cell"][k]), int(groups["top_level"][k]))
                  for k, (a, b) in enumerate(zip(ptr, ptr[1:])))


def snapshot(layer, method, result):
    """Read the public command's tables in their frozen comparable form."""
    ia = layer.polygon_interactions_array
    pairs = list(zip(ia.pid_1.tolist(), ia.pid_2.tolist()))
    lat = layer.lattice_interactions_array
    out = {"command": method, "pairs": sorted(pairs), "lattice": sorted(zip(*(
        getattr(lat, key).tolist() for key in ("pid_1", "pid_2", "aref", "dcol", "drow", "cell"))))}
    frames, groups = _frames(layer, pairs), _groups(layer)
    if frames is not None:
        out["frames"] = frames
    if groups is not None:
        out["groups"] = groups
    if method == "merge_interaction_groups":
        from test_port_p5_round3 import _result_rows

        out["merged"] = _result_rows(result)
    return out


def _observe(original, name, calls, depth):
    """Wrap only the outer public call; nested calls are in its snapshot."""
    @functools.wraps(original)
    def call(layer, *args, **kwargs):
        depth[0] += 1
        try:
            result = original(layer, *args, **kwargs)
            if depth[0] == 1:
                calls.append(snapshot(layer, name, result))
            return result
        finally:
            depth[0] -= 1

    return call


@pytest.fixture(autouse=True)
def recorded_interactions(request, monkeypatch):
    """Hold each formerly refused case to its own recorded public calls."""
    import davinci

    key = request.node.nodeid
    if request.node.originalname == "test_general_interaction_forms":
        key = "extra#" + request.node.callspec.params["kind"]
    with TABLE.open(encoding="utf-8") as source:
        answers = json.load(source)["answers"]
    if key not in answers:
        yield
        return
    calls, depth = [], [0]
    for name in ("find_polygon_interactions", "find_interaction_groups", "merge_interaction_groups"):
        monkeypatch.setattr(davinci.Layer, name, _observe(getattr(davinci.Layer, name), name, calls, depth))
    from davinci.cpproute import CppLayer

    name = "merge_interaction_groups"
    monkeypatch.setattr(CppLayer, name, _observe(getattr(CppLayer, name), name, calls, depth))
    yield
    assert calls, "the recorded case must exercise a public interaction command"
    assert comparable(calls) == answers[key], key


def expect_value(key, got):
    """Compare a native table with a separately recorded public call."""
    with TABLE.open(encoding="utf-8") as source:
        answers = json.load(source)["answers"]
    assert comparable(got) == answers[key], key
