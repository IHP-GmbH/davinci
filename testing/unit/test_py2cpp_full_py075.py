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
"""A deferred join's operand streams, pinned while memory allows (67173255 + the memory-adaptive rule).

The separation of a deferred join streams each waiting operand into the native near join, and a
second time when sloped rows reach the partner (the slope pass). The reference (67173255) exported
every operand again for that pass, one stream alive at a time. Now each export is kept for the
slope pass while the kept exports fit the memory box's share (``JOIN_PIN_SHARE``); past it an
operand is exported again, as before. The answers are the reference body's in every mode (all
pinned, none, the first only); a pinned operand is exported once; the first operand that fails to
export fails first, in operand order, in every mode.
"""
import pytest

import davinci
from davinci import _cpphier, _cpphier_join, _kernel
from davinci.cpproute import CppLayer
from test_cpphier_partial import _pairs
from test_port_p7_near_join import _fixture, _route  # noqa: F401 -- its autouse route fixture applies here

pytestmark = pytest.mark.host


def base_near_carrier(self, rows, theirs, reach, sloped_reach):
    """``_DeferredHierJoin._near_carrier`` at 67173255, verbatim."""
    from davinci.cpproute import _key, _sync_threads

    _sync_threads()
    native = _kernel.P7NearJoin(
        self._haudit.impl, self._haudit.native.mask(rows), self._haudit.native.images(rows),
        theirs, _key(self), reach, sloped_reach, _cpphier.TILE_IMAGES,
        _cpphier._TILE_CELLS[0], _cpphier.CELL_HALOS, _cpphier.CELL_GRID_SIDE, _cpphier_join.ZONE_GRID_SIDE)
    layers = list(self._waiting())
    part = _cpphier_join._HPART_SLOT.__get__(self, _cpphier.HierCppLayer)
    if part is not None:
        layers.append(part)
    layers = _cpphier_join._stream_layers(layers)
    for layer in layers:  # loop-ok: operand handles, one exported stream at a time
        native.add(*_cpphier_join._exact_stream(CppLayer.adopt(layer)))
    phase = native.prepare()
    if not phase:
        return None
    if phase == 2:
        for layer in layers:  # loop-ok: operand handles for the native slope pass
            native.add(*_cpphier_join._exact_stream(CppLayer.adopt(layer)))
    picked, merged, images, operands = native.finish()
    _cpphier._ANSWERED["join images gathered"] += images
    _cpphier._ANSWERED["join operand rows gathered"] += operands
    return CppLayer.born("polygon", self, picked, merged)


class Trace:
    """The near joins built and the operand exports made, in order."""

    def __init__(self, monkeypatch, fail_at=None):
        self.joins, self.exports, self.sizes = [], [], []
        native_join, export = _kernel.P7NearJoin, _cpphier_join._exact_stream
        trace = self

        class Join:
            def __init__(self, *args):
                self.native, self.adds, self.phase = native_join(*args), 0, None
                trace.joins.append(self)

            def add(self, *stream):
                self.adds += 1
                return self.native.add(*stream)

            def prepare(self):
                self.phase = self.native.prepare()
                return self.phase

            def finish(self):
                return self.native.finish()

        def exported(layer):
            self.exports.append(layer)
            if fail_at is not None and len(self.exports) == fail_at:
                raise MemoryError(f"export {fail_at} refused")
            stream = export(layer)
            self.sizes.append(sum(len(c) * c.dtype.itemsize for c in stream))  # loop-ok: three columns
            return stream

        monkeypatch.setattr(_kernel, "P7NearJoin", Join)
        monkeypatch.setattr(_cpphier_join, "_exact_stream", exported)


def _manhattan(path):
    """Vias arrayed in a cell, a strip beside them and one partner near one via: no sloped edge anywhere."""
    import _gdsgen as g

    def box(layer, x0, y0, x1, y1):
        return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])

    top = g.aref("VIA", 0, 0, 10, 10, 1000, 1000) + box(2, -500, -500, -200, 9500) + box(3, 1250, 0, 1300, 100)
    path.write_bytes(g.library(g.structure("VIA", box(1, 0, 0, 100, 100)) + g.structure("TOP", top)))


def operands(tmp_path, sloped, extra):
    """A deferred join of layer 1 with layer 2 (and ``extra - 1`` more layers), and its partner.

    ``sloped``: True or False for test_port_p7_near_join's fixtures, "manhattan" for :func:`_manhattan`.
    """
    path = tmp_path / f"near_{sloped}.gds"
    if sloped == "manhattan":
        _manhattan(path)
    else:
        _fixture(path, False, sloped)
    layout = davinci.Layout(str(path))
    via, other, partner = [CppLayer.adopt(layout.read_layer(i, 0)) for i in (1, 2, 3)]
    joined = via.join(other)
    for n in range(extra - 1):  # loop-ok: fixture
        joined = joined.join(other.sized(0.01 * (n + 1)) if n % 2 else via)
    assert isinstance(joined, _cpphier_join._DeferredHierJoin)
    return joined, partner


def outcome(call):
    try:
        return call()
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)


def reference(tmp_path, monkeypatch, sloped, extra, fail_at=None):
    """The reference body's answer and its trace."""
    with monkeypatch.context() as patch:
        patch.setattr(_cpphier_join._DeferredHierJoin, "_near_carrier", base_near_carrier)
        joined, partner = operands(tmp_path, sloped, extra)
        trace = Trace(patch, fail_at)
        got = outcome(lambda: _pairs(joined.separation(partner, 0.35)))
    return got, trace


def pinned_count(sizes, budget):
    """How many of the operands' exports the rule keeps: in order, while the kept ones fit."""
    held = count = 0
    for size in sizes:  # loop-ok: operands
        if held + size <= budget:
            held, count = held + size, count + 1
    return count


@pytest.mark.parametrize("sloped", [True, False])
@pytest.mark.parametrize("pin", ["all", "none", "first"])
@pytest.mark.parametrize("extra", [1, 3])
def test_the_near_separation_matches_the_reference(tmp_path, monkeypatch, sloped, pin, extra):
    want, base = reference(tmp_path, monkeypatch, sloped, extra)
    assert want and not isinstance(want[0], type) and len(base.joins) == 1
    two = base.joins[0].phase == 2
    assert two or not sloped, "the fixture stopped taking the slope pass"
    streamed = base.joins[0].adds // (2 if two else 1)
    budget = {"all": 1 << 62, "none": 0, "first": base.sizes[0]}[pin]
    joined, partner = operands(tmp_path, sloped, extra)
    monkeypatch.setattr(_kernel, "_cache_memory_share", lambda share: budget)
    trace = Trace(monkeypatch)
    before = _cpphier.route_counts()["hier"].get("separation near the partner", 0)
    assert _pairs(joined.separation(partner, 0.35)) == want
    assert _cpphier.route_counts()["hier"]["separation near the partner"] == before + 1
    assert trace.joins[0].adds == base.joins[0].adds and trace.joins[0].phase == base.joins[0].phase
    assert trace.sizes[:streamed] == base.sizes[:streamed]
    again = streamed - pinned_count(base.sizes[:streamed], budget) if two else 0
    assert len(trace.exports) == streamed + again
    if two and pin == "all":
        assert len(trace.exports) == streamed
    if two and pin == "first" and streamed > 1:
        assert again >= 1


@pytest.mark.parametrize("pin", ["all", "none", "first"])
@pytest.mark.parametrize("extra", [1, 3])
def test_the_one_pass_join_exports_each_operand_once(tmp_path, monkeypatch, pin, extra):
    want, base = reference(tmp_path, monkeypatch, "manhattan", extra)
    assert want and not isinstance(want[0], type) and len(base.joins) == 1
    assert base.joins[0].phase == 1, "the Manhattan fixture took the slope pass"
    streamed = base.joins[0].adds
    assert len(base.exports) == streamed
    budget = {"all": 1 << 62, "none": 0, "first": base.sizes[0]}[pin]
    joined, partner = operands(tmp_path, "manhattan", extra)
    monkeypatch.setattr(_kernel, "_cache_memory_share", lambda share: budget)
    trace = Trace(monkeypatch)
    assert _pairs(joined.separation(partner, 0.35)) == want
    assert trace.joins[0].phase == 1 and trace.joins[0].adds == streamed
    assert len(trace.exports) == streamed, "a one-pass join exports each operand once, whatever it keeps"


@pytest.mark.parametrize("pin", ["all", "none"])
@pytest.mark.parametrize("fail_at", [1, 2])
def test_the_first_failing_export_fails_first(tmp_path, monkeypatch, pin, fail_at):
    want, base = reference(tmp_path, monkeypatch, True, 3, fail_at)
    joined, partner = operands(tmp_path, True, 3)
    monkeypatch.setattr(_kernel, "_cache_memory_share", lambda share: {"all": 1 << 62, "none": 0}[pin])
    trace = Trace(monkeypatch, fail_at)
    assert outcome(lambda: _pairs(joined.separation(partner, 0.35))) == want
    assert want == (MemoryError, f"export {fail_at} refused")
    assert len(trace.exports) == len(base.exports) == fail_at


def test_the_budget_follows_the_memory_box(monkeypatch):
    from davinci import placement

    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 8 * 1000)
    assert _kernel._cache_memory_share(_cpphier_join.JOIN_PIN_SHARE) == 1000
