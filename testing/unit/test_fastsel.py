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
"""The fast subset's selector, which decides what CI runs.

WHY THIS IS TESTED AT ALL. `--fast` is what CI runs and what an edit
loop runs, so a bug here does not fail loudly -- it silently runs fewer
tests than anyone thinks and every run stays green. The three
properties below are the ones whose failure would be invisible: that a
stale entry raises, that the device proofs survive the cut, and that
the pinned list selects every case of a parametrised function rather
than the first one.
"""

import os

import pytest

import _fastsel


class _Item:
    """The two attributes _fastsel reads off a collected item."""

    def __init__(self, nodeid):
        self.nodeid = nodeid


class _Config:
    def __init__(self, rootdir):
        self.rootdir = rootdir


class TestFunctionId:
    """The id a line of the selection file has to match."""

    def test_the_parametrisation_is_stripped(self):
        item = _Item("testing/unit/test_a.py::TestB::test_c[1-2]")
        assert (_fastsel.function_id(item, ".")
                == "unit/test_a.py::TestB::test_c")

    def test_the_testing_prefix_is_stripped(self):
        item = _Item("testing/unit/test_a.py::test_c")
        assert _fastsel.function_id(item, ".") == "unit/test_a.py::test_c"

    def test_a_module_level_id_keeps_its_shape(self):
        item = _Item("testing/tools/test_t.py::test_u")
        assert _fastsel.function_id(item, ".") == "tools/test_t.py::test_u"


class TestLoad:
    """Reading the pinned list."""

    def test_comments_and_blanks_are_ignored(self, tmp_path):
        p = tmp_path / "sel.txt"
        p.write_text("# a header\n\nunit/test_a.py::test_b\n"
                     "unit/test_c.py::test_d  # why\n", encoding="utf-8")
        assert _fastsel.load(str(p)) == {"unit/test_a.py::test_b",
                                         "unit/test_c.py::test_d"}

    def test_a_missing_file_raises_rather_than_running_everything(
            self, tmp_path):
        # THE POINT OF THE WHOLE MODULE. Falling back to the full suite
        # would report a three-minute gate that took twenty-four
        # minutes, and nobody reads a green log.
        with pytest.raises(pytest.UsageError, match="does not exist"):
            _fastsel.load(str(tmp_path / "absent.txt"))

    def test_a_file_naming_nothing_raises(self, tmp_path):
        p = tmp_path / "sel.txt"
        p.write_text("# only comments\n", encoding="utf-8")
        with pytest.raises(pytest.UsageError, match="names no tests"):
            _fastsel.load(str(p))


class TestApply:
    """Cutting the collected set down to the pinned one."""

    @staticmethod
    def _setup(tmp_path, pinned, nodeids):
        root = tmp_path
        (root / "testing").mkdir(exist_ok=True)
        (root / "testing" / _fastsel.SELECTION_FILE).write_text(
            "\n".join(pinned) + "\n", encoding="utf-8")
        items = [_Item(os.path.join("testing", n).replace(os.sep, "/"))
                 for n in nodeids]
        return _Config(root), items

    def test_every_case_of_a_pinned_function_is_kept(self, tmp_path):
        cfg, items = self._setup(
            tmp_path, ["unit/test_a.py::test_b"],
            ["unit/test_a.py::test_b[1]", "unit/test_a.py::test_b[2]",
             "unit/test_a.py::test_z"])
        dropped = _fastsel.apply(cfg, items)
        assert [i.nodeid for i in items] == [
            "testing/unit/test_a.py::test_b[1]",
            "testing/unit/test_a.py::test_b[2]"]
        assert len(dropped) == 1

    def test_a_stale_entry_raises_and_names_itself(self, tmp_path):
        # A selection that quietly stops selecting is worse than none:
        # the gate still reports green over a smaller set.
        cfg, items = self._setup(
            tmp_path, ["unit/test_a.py::test_gone"],
            ["unit/test_a.py::test_b"])
        with pytest.raises(pytest.UsageError, match="test_gone"):
            _fastsel.apply(cfg, items)

    def test_a_narrowed_run_does_not_call_the_rest_stale(self, tmp_path):
        # `pytest testing/unit/test_layer.py --fast` collects one
        # module. Every other entry is out of scope, not drifted --
        # calling them stale would make --fast unusable for narrowing.
        cfg, items = self._setup(
            tmp_path,
            ["unit/test_a.py::test_b", "unit/test_elsewhere.py::test_x"],
            ["unit/test_a.py::test_b"])
        _fastsel.apply(cfg, items)
        assert [i.nodeid for i in items] == ["testing/unit/test_a.py::test_b"]

    def test_the_device_proofs_are_never_cut(self, tmp_path):
        # testing/gpu is the only thing that can answer "did the gpu do
        # the work"; re-running the same tests on the device cannot.
        cfg, items = self._setup(
            tmp_path, ["unit/test_a.py::test_b"],
            ["unit/test_a.py::test_b", "gpu/test_device_seam.py::test_s",
             "unit/test_a.py::test_other"])
        dropped = _fastsel.apply(cfg, items)
        kept = [i.nodeid for i in items]
        assert "testing/gpu/test_device_seam.py::test_s" in kept
        assert len(dropped) == 1

    def test_staleness_is_measured_before_the_cut_not_after(self, tmp_path):
        # An entry that was collected is not stale merely because this
        # run's filter dropped something else.
        cfg, items = self._setup(
            tmp_path, ["unit/test_a.py::test_b"],
            ["unit/test_a.py::test_b", "unit/test_c.py::test_d"])
        _fastsel.apply(cfg, items)
        assert [i.nodeid for i in items] == ["testing/unit/test_a.py::test_b"]
