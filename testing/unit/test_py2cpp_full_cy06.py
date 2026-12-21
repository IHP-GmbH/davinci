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
"""Compare eager report dispatch, lazy calibration, and repeat saves with the report contract."""

import gc
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _core
from davinci.arrays import EdgePairArray
from davinci.layer import Layer
from davinci.settings import settings
from davinci.writer import lyrdb_calibration
from davinci.writer import notes as notes_module
from test_py2cpp_full_cy05 import OUTLINES, byte_oracle, design, polygon, polygon_reference

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


class ReportModel:
    """State visible through the report object and the unfinalized destination."""

    def __init__(self, threads):
        self.request = int(threads)
        if self.request < 0:
            raise ValueError("report threads must be zero or a positive integer")
        self.record = None
        self.categories = {}
        self.items = []
        self.saved = False

    def width(self, count):
        if count > 1024 and self.record is None:
            self.record = {"threads": max(1, min(2, self.request or 2))}

    def write(self, category, description, items, selection_size):
        self.width(selection_size)
        if self.saved:
            raise RuntimeError("lyrdb: cannot add a layer after save() -- the report is closed")
        self.categories.setdefault(category, description)
        self.items.extend(items)
        return len(items)

    def save(self, path):
        if self.saved:
            raise RuntimeError(f"lyrdb: save() called twice on {path}")
        self.saved = True
        return len(self.items)


def assert_error(call, error, text):
    with pytest.raises(error) as caught:
        call()
    assert type(caught.value) is error
    assert str(caught.value) == text


def calibration(monkeypatch):
    calls = []

    def calibrated(path, user, runtime, *, _native):
        assert _native
        calls.append((path, user, runtime))
        return {"threads": max(1, min(2, user or 2))}

    monkeypatch.setattr(lyrdb_calibration, "calibrate", calibrated)
    return calls


@pytest.mark.parametrize("threads", [-1, "-2"])
def test_constructor_precedence(tmp_path, threads):
    core = design(tmp_path)
    path = tmp_path / "new.lyrdb"
    with pytest.raises(ValueError) as expected:
        ReportModel(threads)
    assert_error(lambda: _core.Report(path, core, "title", threads), ValueError, str(expected.value))
    assert not path.exists()


def test_eager_categories_notes_and_closed_state(tmp_path, monkeypatch):
    core = design(tmp_path)
    calls = calibration(monkeypatch)
    original = core.read_layer(7, 1)
    path = tmp_path / "sequence.lyrdb"
    report = _core.Report(path, core, "D<&", 1)
    model = ReportModel(1)
    assert report.layout is core
    assert (report.saved, report.item_count, report.layer_count) == (False, 0, 0)
    layer = polygon(core, OUTLINES)
    for name, desc, rows in [("A&B", "<first>", []), ("A&B", "ignored", [1]), ("B", "", [0, 2])]:
        notes = [[f"row {i}"] for i in range(len(OUTLINES))]
        item_name = name if name.isalnum() else f"'{name}'"
        items = [(item_name, "TOP", "text: 'row %d'" % i) for i in rows]
        count = model.write(name, desc, items, len(rows))
        assert report.add_output(layer, name, desc, rows=rows, notes=notes) == count
        assert (report.layer_count, report.item_count) == (len(model.categories), len(model.items))
        assert not path.exists() and not calls
    # A whole stored read used an unknown row count when deciding calibration.
    assert report.add_output(original, "stored", notes_format="source") == model.write(
        "stored", "", [("stored", "LEAF", "text: 'source'")], 1 << 63)
    assert len(calls) == 1 and calls[0][:2] == (str(path), 1)
    original.forget()
    assert report.save() == model.save(path)
    assert report.saved and path.exists()
    root = ET.parse(path).getroot()
    assert root.findtext("description") == "D<&"
    assert [(c.findtext("name"), c.findtext("description")) for c in root.findall("categories/category")] == list(
        model.categories.items())
    assert [(item.findtext("category"), item.findtext("cell"), item.findall("values/value")[-1].text)
            for item in root.iter("item")] == model.items
    frozen = path.read_bytes()
    with pytest.raises(RuntimeError) as expected:
        model.save(path)
    assert_error(report.save, RuntimeError, str(expected.value))
    with pytest.raises(RuntimeError) as expected:
        model.write("later", "", [], 0)
    assert_error(lambda: report.add_output(layer, rows=[], notes=None), RuntimeError, str(expected.value))
    assert_error(lambda: report.add_output(layer, rows=[0, 0], notes=b"bad"), ValueError,
                 "rows must be strictly ascending and unique")
    assert path.read_bytes() == frozen


@pytest.mark.parametrize("count", [0, 1, 1024, 1025])
def test_width_threshold_and_copy(tmp_path, monkeypatch, count):
    core = design(tmp_path)
    calls = calibration(monkeypatch)
    path = tmp_path / "width.lyrdb"
    report = _core.Report(path, core, threads=4)
    model = ReportModel(4)
    z = np.zeros(count, np.int32)
    layer = Layer("edge_pair", 2, 0, layout=core, edge_pair_array=EdgePairArray(*([z] * 8)))
    model.width(count)
    assert report.add_output(layer, notes=None) == count
    assert len(calls) == int(model.record is not None)
    model.width(1025)
    assert report.threads == model.record["threads"]
    exported = report.calibration
    assert exported == model.record
    exported["threads"] = -5
    assert report.calibration == model.record and len(calls) == 1
    assert report.save() == count


def test_input_and_note_admission_order(tmp_path, monkeypatch):
    calls = calibration(monkeypatch)
    core = design(tmp_path)
    report = _core.Report(tmp_path / "status.lyrdb", core)
    assert_error(lambda: report.add_output(object(), rows=[-1]), TypeError,
                 "add_output takes a davinci.Layer (it reads lay_type off it), got object")
    foreign = SimpleNamespace(layer=7, datatype=1, valid=False, lay_type="wrong", layout=core)
    assert_error(lambda: report.add_output(foreign), RuntimeError,
                 "layer 7/1 has been forgotten -- add it to the report before forgetting it")
    foreign.valid = True
    assert_error(lambda: report.add_output(foreign, notes=b"bad"), ValueError, "unknown lay_type 'wrong'")
    foreign.lay_type, foreign.size = "text", 1
    assert_error(lambda: report.add_output(foreign, notes=b"bad"), TypeError, "notes are str, not bytes")
    assert_error(lambda: report.add_output(foreign, notes=None), TypeError,
                 "layer 7/1 is a text layer and cannot be written to a .lyrdb -- the format has no text item, "
                 "and a label is not a shape")
    assert not calls and report.save() == 0


def test_notes_callback_and_coordinate_snapshots(tmp_path):
    core = design(tmp_path)
    z = np.array([0, 10, 20], np.int32)
    layer = Layer("edge_pair", 4, 1, layout=core, edge_pair_array=EdgePairArray(*([z] * 8)))
    snapshot = layer.edge_pair_array.a_x1.copy()
    seen = []

    def notes(i):
        seen.append(i)
        layer.edge_pair_array.a_x1[:] = 99
        return [str(i)]

    rows = [0, 2]
    # A callable is refused before it runs (rulings 5 and 21), so it cannot move the coordinates;
    # the same per-row lines come from notes_format, and the bytes are the snapshot's.
    report = _core.Report(tmp_path / "refused.lyrdb", core)
    assert_error(lambda: report.add_output(layer, rows=rows, notes=notes), TypeError,
                 "notes take None, a property name or a sequence; a callable is not taken -- "
                 "write the line with notes_format=")
    assert seen == [] and np.array_equal(layer.edge_pair_array.a_x1, snapshot)
    fields = [np.full(2, core.cells.names.index("TOP"), np.uint32),
              *([snapshot[rows]] * 8), np.zeros(2, np.uint8)]
    byte_oracle(tmp_path, core, layer, rows, fields, "add_output_edge_pair_arrays",
                notes_module.NoteFormat("%(row)d"), [["0"], ["2"]])


def test_declared_owner_lifetime_and_abandoned_output(tmp_path):
    path = tmp_path / "abandoned.lyrdb"
    path.write_bytes(b"previous")
    core = design(tmp_path)
    layer = polygon(core, OUTLINES)
    report = _core.Report(path, core, "replacement", 1)
    expected = polygon_reference(core, OUTLINES, [], np.int32)
    del core
    assert report.add_output(layer, rows=[], notes=None) == len(expected[0])
    del layer, report
    gc.collect()
    assert path.read_bytes() == b"previous"


def test_stored_selection_and_error_order(tmp_path, monkeypatch):
    calibration(monkeypatch)
    core = design(tmp_path)
    original = core.read_layer(7, 1)
    ref = original.select([0])
    path = tmp_path / "stored.lyrdb"
    report = _core.Report(path, core, "selected")
    assert report.add_output(ref, "markers", rows=[0], notes_format="%(row)d") == 1
    assert report.add_output(ref, "empty", rows=[], notes=[]) == 0
    assert_error(lambda: report.add_output(ref, rows=[3], notes=b"bad"), ValueError, "rows must lie inside the layer")
    assert_error(lambda: report.add_output(original, rows=[1], notes=None), RuntimeError,
                 "lyrdb: row selection must be strictly ascending indices inside the layer (offending position 0)")
    assert_error(lambda: report.add_output(original, rows=[[0]], notes=None), ValueError,
                 "rows must be a 1-D index array")
    assert report.save() == 1
    item, = ET.parse(path).iter("item")
    assert (item.findtext("category"), item.findtext("cell")) == ("markers", "LEAF")
    assert item.findall("values/value")[-1].text == "text: '0'"
    other = _core.Layout(core.path)
    foreign = Layer("polygon", 7, 1, layout=other)
    assert_error(lambda: report.add_output(foreign, rows=[[0]]), ValueError,
                 f"layer 7/1 was read from a different layout than this report was declared against "
                 f"({other.path!r} vs {core.path!r}) -- its cell ids do not mean anything in this one")


def test_mixed_width_refusal_after_notes(tmp_path):
    core = design(tmp_path)
    z = np.array([0], np.int32)
    fields = (*([z] * 7), z.astype(np.int64))
    layer = Layer("edge_pair", 2, 0, layout=core, edge_pair_array=EdgePairArray(*fields))
    report = _core.Report(tmp_path / "mixed.lyrdb", core)
    assert_error(lambda: report.add_output(layer, notes=b"bad"), TypeError, "notes are str, not bytes")
    assert_error(lambda: report.add_output(layer, notes=None), TypeError,
                 "edge-pair coordinates must share int32 or int64 width")
    assert report.layer_count == report.item_count == 0


def test_notes_can_change_polygon_buffer_before_writer_admission(tmp_path):
    core = design(tmp_path)
    layer = polygon(core, [[(0, 0), (0, 10), (10, 10), (10, 0)]])
    report = _core.Report(tmp_path / "callback.lyrdb", core)

    calls = []

    def reshape(row):
        calls.append(row)
        layer._x.shape = (2, 2)
        return []

    # A callable is refused before it runs (rulings 5 and 21), so it cannot reshape the buffer.
    assert_error(lambda: report.add_output(layer, notes=reshape), TypeError,
                 "notes take None, a property name or a sequence; a callable is not taken -- "
                 "write the line with notes_format=")
    assert calls == [] and layer._x.shape == (4,)
    assert report.save() == 0


def test_subclass_receives_public_arrays_and_packed_notes(tmp_path):
    core = design(tmp_path)
    layer = polygon(core, OUTLINES)
    reference = polygon_reference(core, OUTLINES, [1], np.int32)

    class Inspect(_core.Report):
        def add_output_arrays(self, category, description, *arrays, notes=None):
            assert (category, description) == ("layer_7_1", "rule")
            for value, expected in zip(arrays, reference):
                assert isinstance(value, np.ndarray) and value.dtype == expected.dtype
                np.testing.assert_array_equal(value, expected)
            assert notes.count == 1 and notes.text.tobytes() == b"note"
            return super().add_output_arrays(category, description, *arrays, notes=notes)

    writer = Inspect(tmp_path / "subclass.lyrdb", core)
    assert writer.add_output(layer, description="rule", rows=[1], notes_format="note") == 1
    assert writer.save() == 1
