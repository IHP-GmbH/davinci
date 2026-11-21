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
"""Report coordinates on any grid, and the tool reading them back.

THE DEFECTS THIS PINS.

1. The report printed a coordinate with as many decimals as the DIGITS OF
   the units per micron, not as many as one unit needs. At 4000 units/um a
   unit is 0.00025 um but the report printed 0.0002; at 8000 and 1024 the
   same. Every such marker moved by up to a unit -- silently, and only on
   grids that are not a power of ten, which is why 1000 and 200 (the decks'
   grids) never showed it.
2. ``davinci-lyrdb2layout`` read a coordinate back by TRUNCATING, so even
   a correctly printed value on a grid with no finite decimal expansion
   (a 1/3 nm grid: one unit is 0.000333... um) came back a unit short; and
   its digit accumulator had no bound, so a value with 70 fraction digits
   wrapped it to zero and the scaling loop never ended (the tool hung).

THE ORACLE (``data/report_dbu/klayout_0_30_9.json``): for each layout of
``_reportdbu`` (every grid, GDS and OASIS), the polygons KLayout 0.30.9
reads on layer 1/0 and the polygon values of KLayout's OWN report of
them. The tests ask that the engine's report, read to the nearest unit
with exact rational arithmetic, gives exactly KLayout's polygons -- the
same answer KLayout's report gives -- and that the tool turns the
engine's report back into exactly those polygons.
"""
import hashlib
import json
import os
import re
import subprocess
from fractions import Fraction

import pytest

import davinci

import _layoutgen
import _reportdbu

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "unit", "data", "report_dbu", "klayout_0_30_9.json")
with open(DATA, encoding="utf-8") as _fh:
    ORACLE = json.load(_fh)

CASES = [(units, fmt) for units in _reportdbu.UNITS for fmt in ("gds", "oas")]
POLYGON = re.compile(r"polygon: \(([^)]*)\)")


def to_units(text, units_per_micron):
    """A micron value read to the nearest database unit, ties away from
    zero, with exact rational arithmetic."""
    value = Fraction(text) * units_per_micron
    half = Fraction(1, 2)
    return int(value + half) if value >= 0 else -int(-value + half)


def rings_from_values(values, units_per_micron):
    """Report polygon values -> sorted vertex lists (order and start of
    each ring do not matter here; every SHAPES ring is a simple polygon)."""
    out = []
    for value in values:                                 # loop-ok: args
        out.append(sorted(
            (to_units(x, units_per_micron), to_units(y, units_per_micron))
            for x, y in (point.split(",") for point in value.split(";"))))
    return sorted(out)


def klayout_rings(name):
    """KLayout's polygons for one layout file, in rings_from_values' form."""
    return sorted(sorted((x, y) for x, y in ring)
                  for ring in ORACLE["answers"][name]["layout"])


def _layout(tmp_path, units, fmt):
    return _layoutgen.write(str(tmp_path / f"dbu{units}.{fmt}"),
                            _reportdbu.layout_bytes(units, fmt))


def _report(tmp_path, layout_path):
    """The engine's report of layer 1/0, and its polygon values."""
    import davinci.report as report_module

    out = str(tmp_path / "r.lyrdb")
    layout = davinci.Layout(layout_path)
    rep = report_module.report(out, layout, "dbu test")
    rep.add_output(layout.read_layer(1, 0))
    rep.save()
    with open(out, encoding="utf-8") as fh:
        return out, POLYGON.findall(fh.read())


def test_the_layouts_are_the_ones_the_oracle_was_made_from():
    for units, fmt in CASES:                              # loop-ok: args
        name = f"dbu{units}.{fmt}"
        blob = _reportdbu.layout_bytes(units, fmt)
        assert hashlib.sha256(blob).hexdigest() == ORACLE["digest"][name]
    assert ORACLE["klayout"] == "0.30.9"


@pytest.mark.parametrize("units,fmt", CASES)
def test_klayout_reads_the_layout_as_written(units, fmt):
    """The oracle's own consistency: KLayout's polygons are the SHAPES,
    and KLayout's report of them reads back to them."""
    name = f"dbu{units}.{fmt}"
    expected = sorted(sorted(ring) for ring in _reportdbu.SHAPES)
    assert klayout_rings(name) == expected
    assert rings_from_values(ORACLE["answers"][name]["report"],
                             units) == expected


@pytest.mark.parametrize("units,fmt", CASES)
def test_the_report_gives_klayouts_polygons(tmp_path, units, fmt):
    _, values = _report(tmp_path, _layout(tmp_path, units, fmt))
    assert rings_from_values(values, units) == klayout_rings(
        f"dbu{units}.{fmt}")


@pytest.mark.parametrize("units", [4000, 8000, 1024])
def test_a_finite_expansion_is_printed_whole(tmp_path, units):
    """At 2^a * 5^b units per micron every coordinate has a finite decimal
    expansion, and the report prints all of it: the unit box corner (1, 3)
    is exactly 1/units, 3/units um."""
    _, values = _report(tmp_path, _layout(tmp_path, units, "gds"))
    points = {p for v in values for p in v.split(";")}
    one = Fraction(1, units)
    three = Fraction(3, units)
    assert any(Fraction(x) == one and Fraction(y) == three
               for x, y in (p.split(",") for p in points))


@pytest.mark.parametrize("units,fmt", CASES)
def test_the_tool_gives_klayouts_polygons_back(tmp_path, run_tool, units,
                                               fmt):
    src = _layout(tmp_path, units, fmt)
    report, _ = _report(tmp_path, src)
    out = str(tmp_path / "back.oas")
    done = run_tool("--report", report, "--layout", src, "--out", out,
                    "--quiet")
    assert done.returncode == 0, done.stderr
    back = davinci.Layout(out).read_layer(10001, 0)
    rings = sorted(sorted((int(p[0]), int(p[1])) for p in back.vertices_of(i))
                   for i in range(back.size))             # loop-ok: args
    assert rings == klayout_rings(f"dbu{units}.{fmt}")


@pytest.mark.parametrize("bad", ["0." + "0" * 70 + "1",
                                 "99999999999999999999.5",
                                 "1." + "9" * 19,
                                 "3000000"])
def test_an_unreadable_coordinate_is_a_clean_error(tmp_path, tool, bad):
    """Too many digits, a whole part past int64, a value past the int32 the
    output stores: each is counted as a value that could not be read, and
    the tool exits 1 promptly (it used to hang on the first, so the call
    carries its own time limit)."""
    src = _layout(tmp_path, 1000, "gds")
    report, _ = _report(tmp_path, src)
    with open(report, encoding="utf-8") as fh:
        text = fh.read()
    start = text.index("polygon: (") + len("polygon: (")
    text = text[:start] + bad + text[text.index(",", start):]
    with open(report, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        done = subprocess.run([tool, "--report", report, "--layout", src,
                               "--out", str(tmp_path / "bad.oas"), "--quiet"],
                              capture_output=True, text=True, check=False,
                              timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail("the tool did not finish within 30 s on " + bad[:24])
    assert done.returncode == 1
    assert "could not be read" in done.stderr
