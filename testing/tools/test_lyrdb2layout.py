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
"""``davinci-lyrdb2layout``: a report and its original, back to a layout.

WHAT THIS PROGRAM IS FOR, AND WHY IT HAS TO BE RIGHT

A .lyrdb is the engine's output. The only way to check that output
geometrically -- against KLayout, or against the design it came from --
is to turn it back into a layout and difference the two. So this tool
sits underneath every geometric verification the project does, and a
fault in it reads as a fault in the engine.

It was also, until this file existed, the least tested code in the
repository, and for a structural reason rather than an oversight:
**nothing built it.** `python/setup.py` then compiled the extension and
did not touch `src/tools/`; there is no CMakeLists on this branch; the
only build recipe was a shell snippet in a planning document, and that
snippet had gone stale -- it still named the file by a name it had not
had since the OASIS writer was added. The coverage instrument reported
`oasis_writer.cpp` at 56% with no way to reach the rest, and
`gds_writer.cpp` and `lyrdb_probe.cpp` did not appear at all.

The install settles both halves of that now. `pip install .` compiles
the tool from the one source list in `python/_toolbuild.py` and puts it
in the environment's `bin/`, so a recipe that rots fails the install,
not a test that somebody has to remember to run; and THESE TESTS RUN
THAT INSTALLED BINARY AND BUILD NOTHING -- the program under test is the
program a user has, from the same install as the extension beside it.

The three properties worth testing here, in order

1.  THE GEOMETRY SURVIVES. Every marker in the report comes out as a
    polygon, on the layer the category names, in the cell the report
    attributes it to.
2.  THE OUTPUT IS REPRODUCIBLE, AND `--jobs` IS NOT IN IT. The tool
    splits a cell's markers into span chunks, parses each in a worker,
    and splices the encoded buffers back in chunk order. Its header
    claims R6 for this -- byte-identical output whatever `--jobs` says.
    That is a claim a test can settle, but only once the OTHER thing
    that varies between two runs of one binary is held still: the GDS
    library header carries a timestamp, and two runs a second apart
    differ in it with any job count. `SOURCE_DATE_EPOCH` pins it, and
    the tests below set it before they compare anything.
3.  IT REFUSES WHAT IT CANNOT DO HONESTLY. A report whose cells are not
    the layout's cells is not a conversion with a few pieces missing,
    it is the wrong pair of files.
"""
import calendar
import os
import struct
import time

import numpy as np
import pytest

import davinci

# A fixed instant for the tests that only need the clock out of the way.
PINNED_EPOCH = 1_000_000_000                         # 2001-09-09 01:46:40 UTC


def _polygons(path, layer, datatype):
    """Read one layer back out of a written layout.

    Returns
    -------
    tuple
        ``(count, sorted vertices)`` -- the vertex list is order
        independent, because which vertex a ring starts at is the
        writer's business.
    """
    lay = davinci.Layout(path)
    got = lay.read_layer(layer, datatype)
    verts = sorted(zip(np.asarray(got.x).tolist(),
                       np.asarray(got.y).tolist()))
    return got.size, verts


class TestRoundTrip:
    """A report goes out as the geometry it describes."""

    @pytest.mark.parametrize("suffix,fmt", [(".gds", None), (".oas", None),
                                            (".gds", "oasis"),
                                            (".dat", None)])
    def test_the_markers_come_back(self, tool_layouts, run_tool, report_of,
                                   tmp_path, suffix, fmt):
        """Both formats, chosen both ways.

        `--format` wins; without it the SUFFIX decides, and a name that
        says nothing (`.dat`) means GDS. The last case is the one worth
        having: a tool that guessed OASIS there would write a file no
        GDS reader opens, named as though it should.
        """
        src = tool_layouts["flat"]
        report, items = report_of(src, 1, 0)
        out = str(tmp_path / ("res" + suffix))
        args = ["--report", report, "--layout", src, "--out", out, "--quiet"]
        if fmt:
            args += ["--format", fmt]

        assert run_tool(*args).returncode == 0
        assert os.path.getsize(out) > 0
        # Default --layer-offset is 10000, so layer 1 lands on 10001.
        count, _ = _polygons(out, 10001, 0)
        assert count == items

    def test_tagged_values_ride_along_and_are_skipped(
            self, tool_layouts, run_tool, tmp_path):
        """A marker's tagged property values -- what an antenna check
        writes -- are values the tool has no use for: it reads the
        geometry value and skips the rest, so a report carrying them
        comes back as the same markers."""
        import davinci.report as report_module
        from davinci.props import Props
        src = tool_layouts["flat"]
        report = str(tmp_path / "tagged.lyrdb")
        layout = davinci.Layout(src)
        layer = layout.read_layer(1, 0)
        props = Props(layer.size)
        props.put("ratio", np.full(layer.size, 34.0))
        props.put("adiodes", np.array(["(0,3)"] * layer.size, dtype=object))
        layer._props = props                                # noqa: SLF001
        rep = report_module.report(report, layout, "tool test")
        items = rep.add_output(layer)
        rep.save()
        with open(report, encoding="utf-8") as fh:
            assert fh.read().count("[#ratio] float: 34") == items
        out = str(tmp_path / "res.gds")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--quiet").returncode == 0
        count, verts = _polygons(out, 10001, 0)
        assert count == items
        xs, ys = np.asarray(layer.x).tolist(), np.asarray(layer.y).tolist()
        assert verts == sorted(zip(xs, ys))

    def test_the_vertices_are_the_originals(self, tool_layouts, run_tool,
                                            report_of, tmp_path):
        """Not just the count -- the coordinates.

        A conversion that dropped a vertex, or rounded through microns
        and back, keeps the polygon count exactly and changes the
        shape. OASIS out, because GDS caps a boundary at 8,190 points
        and this test wants the writer that never fractures.
        """
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        out = str(tmp_path / "res.oas")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--quiet").returncode == 0

        want_n, want_v = _polygons(src, 1, 0)
        got_n, got_v = _polygons(out, 10001, 0)
        assert (got_n, got_v) == (want_n, want_v)

    def test_a_hierarchical_original_keeps_its_tree(self, tool_layouts,
                                                    run_tool, report_of,
                                                    tmp_path):
        """The placements come from the ORIGINAL, not from the report.

        A .lyrdb ``<ref>`` is a context, not a census -- the writer
        emits one only for a cell that would otherwise have none. A
        tool that rebuilt the tree from those would place every cell
        exactly once and lose every array. So the cell count has to
        match the original's, not the report's.
        """
        src = tool_layouts["hier"]
        report, _ = report_of(src, 10, 0)
        out = str(tmp_path / "res.oas")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--quiet").returncode == 0
        assert davinci.Layout(out).cell_count == davinci.Layout(src).cell_count

    def test_the_cell_prefix_and_layer_offset_are_applied(
            self, tool_layouts, run_tool, report_of, tmp_path):
        """Both exist so a result can be loaded BESIDE its original
        without colliding with it -- which is the whole point of
        converting it."""
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        out = str(tmp_path / "res.oas")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--layer-offset", 500, "--cell-prefix", "X_",
                        "--quiet").returncode == 0
        lay = davinci.Layout(out)
        assert lay.read_layer(501, 0).size > 0
        assert lay.read_layer(1, 0).size == 0
        assert lay.top_cell.startswith("X_")

    def test_a_zero_offset_writes_the_original_layer(self, tool_layouts,
                                                     run_tool, report_of,
                                                     tmp_path):
        """0 must mean zero, not "unset, use the default"."""
        src = tool_layouts["flat"]
        report, items = report_of(src, 1, 0)
        out = str(tmp_path / "res.oas")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--layer-offset", 0, "--quiet").returncode == 0
        assert davinci.Layout(out).read_layer(1, 0).size == items


def _gds_header_stamps(data):
    """Take a GDS file apart at its library header.

    Returns
    -------
    tuple
        ``(modification, access, rest)`` -- the two six-field timestamps
        BGNLIB carries, as ``(year, month, day, hour, minute, second)``
        tuples, and every byte after the record.

    Notes
    -----
    HEADER is the first record and is six bytes; BGNLIB is the second,
    a four-byte record header (length 28, type 0x0102) and twelve
    big-endian int16. Nothing else in the file is derived from a clock,
    so ``rest`` is where two runs over the same input have to agree.
    """
    assert data[:4] == b"\x00\x06\x00\x02", "not a GDS file"
    assert data[6:10] == b"\x00\x1c\x01\x02", "BGNLIB is not the second record"
    fields = struct.unpack(">12h", data[10:34])
    return fields[:6], fields[6:], data[34:]


def _epoch_of(stamp):
    """A BGNLIB timestamp back to seconds since the epoch, taking it as
    UTC, which is what the writer stamps."""
    return calendar.timegm((*stamp, 0, 0, 0))


def _fields_of(epoch):
    """The six BGNLIB fields the writer stamps for ``epoch``."""
    t = time.gmtime(epoch)
    return (t.tm_year, t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec)


class TestJobsDoesNotChangeTheBytesWithTheClockPinned:
    """R6 -- the file is identical whatever `--jobs` says -- measured
    with the ONE OTHER thing that varies between two runs held still.

    Markers are split into span chunks, each worker parses its own and
    encodes into a private buffer, and an ordered section splices the
    buffers in chunk order. The claim is that the bytes a worker
    produces do not depend on WHICH worker produced them.

    WHAT HAD TO BE PINNED FIRST, AND WHY THIS CLASS WAS RENAMED. The
    `[gds]` case here failed once, on a loaded machine, and was recorded
    as a threading race -- the class was called
    `TestThreadCountDoesNotChangeTheOutput` and its docstring said the
    failure mode "is a race", so three separate investigations went to
    the splice and found nothing. It was the clock. A GDS library header
    carries a modification and an access timestamp to the second, and
    this test writes the file twice in succession: when the two runs
    straddle a second the twelve bytes of BGNLIB differ, with any job
    count -- and for the small subject below `--jobs 1` and `--jobs 8`
    do not even take different code paths. OASIS carries no timestamp,
    which is why `[oasis]` never failed. So `SOURCE_DATE_EPOCH` is set
    for both runs, and a difference here now means what the name says:
    the job count reached the bytes. The separate class below proves
    the variable actually reaches the stamp.
    """

    @pytest.mark.parametrize("fmt", ["gds", "oasis"])
    def test_one_job_and_many_agree_byte_for_byte(self, tool_layouts,
                                                  run_tool, report_of,
                                                  tmp_path, fmt):
        """``phot_mzi``, not one of the toy fixtures.

        A photonics design -- nine cells, eleven markers, polygons of up to
        254 points -- so the per-cell grouping and the point handling
        are exercised. It is NOT large enough to leave the serial branch:
        the tool takes that for any cell with at most ``kChunkSpans``
        markers whatever `--jobs` says, so this case holds the format
        and the geometry constant and the next test holds the splice.
        """
        src = tool_layouts["phot_mzi"]
        report, items = report_of(src, 1, 0)
        assert items > 1, "a one-marker report proves nothing here"
        made = []
        for jobs in (1, 8):                            # loop-ok: two runs
            out = str(tmp_path / f"j{jobs}.{fmt}")
            assert run_tool("--report", report, "--layout", src, "--out", out,
                            "--format", fmt, "--jobs", jobs, "--quiet",
                            env={"SOURCE_DATE_EPOCH": PINNED_EPOCH}
                            ).returncode == 0
            made.append(open(out, "rb").read())
        assert made[0] == made[1]
        assert made[0]

    @pytest.mark.parametrize("fmt", ["gds", "oasis"])
    def test_the_ordered_splice_agrees_with_the_serial_path(
            self, report_over_a_chunk, run_tool, tmp_path, fmt):
        """More markers in one cell than a work item holds, so `--jobs 8`
        really parses in parallel and really splices -- against the
        serial path, byte for byte. This is the case that tests R6; the
        one above cannot reach the code it is about.
        """
        src, report, items = report_over_a_chunk
        made = []
        for jobs in (1, 8):                            # loop-ok: two runs
            out = str(tmp_path / f"big_j{jobs}.{fmt}")
            done = run_tool("--report", report, "--layout", src, "--out", out,
                            "--format", fmt, "--jobs", jobs,
                            env={"SOURCE_DATE_EPOCH": PINNED_EPOCH})
            assert done.returncode == 0, done.stderr
            assert f"polygons={items}" in done.stdout
            made.append(open(out, "rb").read())
        assert made[0] == made[1]


class TestSourceDateEpochPinsTheGdsStamp:
    """The variable reaches the stamp -- and only the stamp.

    Two halves, and the second is the one that matters: two runs with
    the same value agreeing could be luck (both inside one second, the
    variable ignored), so two runs with DIFFERENT values have to differ
    in the library header and nowhere else, and the header has to
    decode to the value that was set. Together they show the pinning
    is real and confined to the twelve bytes it is meant for.
    """

    def _write(self, tool_layouts, run_tool, report_of, out, **env):
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        done = run_tool("--report", report, "--layout", src, "--out", out,
                        "--format", "gds", "--quiet", env=env)
        assert done.returncode == 0, done.stderr
        return open(out, "rb").read()

    def test_the_same_value_across_a_second_gives_the_same_bytes(
            self, tool_layouts, run_tool, report_of, tmp_path):
        """The original failure, arranged on purpose: two writes that
        straddle a second boundary. The sleep IS the test -- without it
        both runs usually land in one second and pass for the wrong
        reason -- and both stamps have to decode to the pinned instant,
        not merely agree with each other."""
        first = self._write(tool_layouts, run_tool, report_of,
                            str(tmp_path / "a.gds"),
                            SOURCE_DATE_EPOCH=PINNED_EPOCH)
        time.sleep(1.05)                      # straddle a second, on purpose
        second = self._write(tool_layouts, run_tool, report_of,
                             str(tmp_path / "b.gds"),
                             SOURCE_DATE_EPOCH=PINNED_EPOCH)
        assert first == second
        modified, accessed, _ = _gds_header_stamps(first)
        assert modified == accessed == _fields_of(PINNED_EPOCH)

    def test_different_values_differ_only_in_the_header(
            self, tool_layouts, run_tool, report_of, tmp_path):
        """A day apart, so every field but the year moves."""
        other = PINNED_EPOCH + 86_400 + 3_661
        first = self._write(tool_layouts, run_tool, report_of,
                            str(tmp_path / "a.gds"),
                            SOURCE_DATE_EPOCH=PINNED_EPOCH)
        second = self._write(tool_layouts, run_tool, report_of,
                             str(tmp_path / "b.gds"),
                             SOURCE_DATE_EPOCH=other)
        assert first != second
        mod_a, acc_a, rest_a = _gds_header_stamps(first)
        mod_b, acc_b, rest_b = _gds_header_stamps(second)
        assert rest_a == rest_b, "the difference leaked past BGNLIB"
        assert mod_a == acc_a == _fields_of(PINNED_EPOCH)
        assert mod_b == acc_b == _fields_of(other)

    def test_unset_stamps_the_clock(self, tool_layouts, run_tool, report_of,
                                    tmp_path):
        """The default did not change: no variable, a real timestamp.

        Cleared for this call even if the surrounding environment sets
        it -- a distribution build might -- so the test measures the
        tool and not its caller.
        """
        before = int(time.time())
        data = self._write(tool_layouts, run_tool, report_of,
                           str(tmp_path / "now.gds"), SOURCE_DATE_EPOCH=None)
        after = int(time.time())
        modified, accessed, _ = _gds_header_stamps(data)
        assert modified == accessed
        assert before <= _epoch_of(modified) <= after

    @pytest.mark.parametrize("bad", ["", "yesterday", "12abc", "-1", " 1",
                                     "+1", "1e9", "0x10",
                                     "99999999999999999999"])
    def test_a_malformed_value_is_ignored_not_fatal(
            self, tool_layouts, run_tool, report_of, tmp_path, bad):
        """Metadata is no reason to refuse to write a layout. Each of
        these is rejected by a strict parse -- empty, words, trailing
        text, a sign, whitespace, an exponent, a base prefix, too big
        for time_t -- and the tool writes the file with the clock."""
        before = int(time.time())
        data = self._write(tool_layouts, run_tool, report_of,
                           str(tmp_path / "bad.gds"), SOURCE_DATE_EPOCH=bad)
        after = int(time.time())
        modified, accessed, _ = _gds_header_stamps(data)
        assert modified == accessed
        assert before <= _epoch_of(modified) <= after

    def test_oasis_has_no_stamp_to_pin(self, tool_layouts, run_tool,
                                       report_of, tmp_path):
        """The other format needed nothing: two OASIS writes with
        different values are identical, because there is no timestamp
        in the file for the variable to reach."""
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        made = []
        for epoch in (PINNED_EPOCH, PINNED_EPOCH + 86_400):  # loop-ok: two
            out = str(tmp_path / f"{epoch}.oas")
            assert run_tool("--report", report, "--layout", src, "--out", out,
                            "--quiet", env={"SOURCE_DATE_EPOCH": epoch}
                            ).returncode == 0
            made.append(open(out, "rb").read())
        assert made[0] == made[1]

    def test_the_curves_survive_a_round_trip(self, tool_layouts, run_tool,
                                             report_of, tmp_path):
        """A 254-point polygon through the report and back.

        Everything else here is four-vertex boxes, which say nothing
        about a writer's point handling. OASIS out, because a GDS
        boundary caps at 8,190 points and the fracture path is a
        different question from this one.
        """
        src = tool_layouts["phot_mzi"]
        report, _ = report_of(src, 1, 0)
        out = str(tmp_path / "curves.oas")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--layer-offset", 0, "--quiet").returncode == 0
        want_n, want_v = _polygons(src, 1, 0)
        got_n, got_v = _polygons(out, 1, 0)
        assert got_n == want_n
        assert got_v == want_v


def _area(path, layer, datatype):
    """Total enclosed area of a layer, by the shoelace formula.

    Returns
    -------
    int
        Twice the area, summed over every polygon -- doubled so it
        stays an exact integer, and absolute so winding does not
        matter.
    """
    lay = davinci.Layout(path)
    got = lay.read_layer(layer, datatype)
    xs, ys = np.asarray(got.x), np.asarray(got.y)
    sizes = np.asarray(got.sizes)
    total, at = 0, 0
    for n in sizes.tolist():                            # loop-ok: per polygon
        px, py = xs[at:at + n].astype(object), ys[at:at + n].astype(object)
        total += abs(sum(px[i] * py[(i + 1) % n] - px[(i + 1) % n] * py[i]
                         for i in range(n)))
        at += n
    return total


class TestTheGdsPointLimit:
    """8,190 points to a boundary, and a marker that does not fit.

    A GDS BOUNDARY caps at 8,190 vertices. OASIS has no such cap. So
    the same report written both ways is not the same geometry twice:
    OASIS carries the ring whole, GDS cuts it into pieces that TILE it.
    The area is preserved and the polygon count is not, and the tool's
    own header says so in those words.

    That path had never run. Every fixture in the suite was small, and
    the only ones that could have held a ring this big were GDS files,
    where whoever wrote them had already applied the cap. It takes an
    OASIS original with a 10,000-vertex polygon to reach it, which is
    what ``oas_huge_polygon`` is for.
    """

    LIMIT = 8190

    def test_oasis_writes_it_whole(self, tool_layouts, run_tool, report_of,
                                   tmp_path):
        src = tool_layouts["oas_huge_polygon"]
        report, _ = report_of(src, 60, 0)
        out = str(tmp_path / "whole.oas")
        assert run_tool("--report", report, "--layout", src, "--out", out,
                        "--layer-offset", 0, "--quiet").returncode == 0
        count, _ = _polygons(out, 60, 0)
        assert count == 1
        assert _area(out, 60, 0) == _area(src, 60, 0)

    def test_gds_fractures_it(self, tool_layouts, run_tool, report_of,
                              tmp_path):
        """More polygons than went in, none of them over the cap, and
        the same area between them."""
        src = tool_layouts["oas_huge_polygon"]
        report, _ = report_of(src, 60, 0)
        out = str(tmp_path / "cut.gds")
        done = run_tool("--report", report, "--layout", src, "--out", out,
                        "--layer-offset", 0)
        assert done.returncode == 0
        assert "fractured=" in done.stdout

        lay = davinci.Layout(out)
        got = lay.read_layer(60, 0)
        sizes = np.asarray(got.sizes).tolist()
        assert got.size > 1, "a 10,000-point ring cannot be one boundary"
        assert max(sizes) <= self.LIMIT
        # THE AREA IS THE POINT. A fracture that dropped a piece, or
        # overlapped two, would still satisfy everything above.
        assert _area(out, 60, 0) == _area(src, 60, 0)


class TestRefusals:
    """What it will not do, and the exit code it says so with.

    Two codes and they mean different things: **2** is the command line
    being wrong, printed with the usage; **1** is the command line being
    fine and the files not.
    """

    @pytest.mark.parametrize("missing", ["--report", "--layout", "--out"])
    def test_each_required_option_is_required(self, tool_layouts, run_tool,
                                              report_of, tmp_path, missing):
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        full = {"--report": report, "--layout": src,
                "--out": str(tmp_path / "res.gds")}
        args = [a for k, v in full.items() if k != missing for a in (k, v)]
        done = run_tool(*args)
        assert done.returncode == 2
        assert "are all required" in done.stderr

    def test_an_option_that_does_not_exist(self, run_tool):
        done = run_tool("--nonsense")
        assert done.returncode == 2
        assert "unknown option" in done.stderr
        assert "usage:" in done.stderr
        assert done.stdout == ""

    def test_an_option_with_no_value(self, run_tool):
        """The last argument being a flag that wants a value is an
        off-by-one in the caller, not an empty string."""
        done = run_tool("--report")
        assert done.returncode == 2
        assert "needs a value" in done.stderr

    @pytest.mark.parametrize("flag", ["-h", "--help"])
    def test_help_prints_usage_to_stdout(self, run_tool, flag):
        done = run_tool(flag)
        assert done.returncode == 0
        assert done.stdout.startswith("usage:")
        assert done.stderr == ""

    def test_a_format_that_is_not_a_format(self, tool_layouts, run_tool,
                                           report_of, tmp_path):
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        done = run_tool("--report", report, "--layout", src,
                        "--out", str(tmp_path / "res.gds"),
                        "--format", "dxf")
        assert done.returncode == 1
        assert "must be gds or oasis" in done.stderr

    def test_a_report_and_a_layout_that_are_not_the_same_design(
            self, tool_layouts, run_tool, report_of, tmp_path):
        """THE IMPORTANT ONE.

        The report names cells; the tool looks each up in the original.
        If the pair does not match, every marker would be attributed to
        whichever cell happened to answer -- a result layout that opens
        cleanly and puts the geometry in the wrong place. It refuses
        instead, and names the cell it could not find.
        """
        report, _ = report_of(tool_layouts["flat"], 1, 0)
        done = run_tool("--report", report,
                        "--layout", tool_layouts["two_top"],
                        "--out", str(tmp_path / "res.gds"))
        assert done.returncode == 1
        assert "not the same design" in done.stderr

    def test_a_missing_file(self, tool_layouts, run_tool, tmp_path):
        """The report is opened AFTER the layout is probed, so the probe's
        own log line comes first -- the ERROR is in stderr, not at the
        front of it."""
        done = run_tool("--report", str(tmp_path / "nope.lyrdb"),
                        "--layout", tool_layouts["flat"],
                        "--out", str(tmp_path / "res.gds"))
        assert done.returncode == 1
        assert "ERROR" in done.stderr
        assert "cannot open" in done.stderr


class TestTheEmptyReport:
    """Nothing found is a result, and it is not the same as a failure.

    A DRC run with no violations writes a report with no markers. The
    tool refuses it by default -- because the overwhelmingly likelier
    cause is that the wrong file was passed -- and `--allow-empty` is
    how a caller that can prove otherwise says so.
    """

    def _empty(self, layout_path, out):
        import davinci.report as report_module

        layout = davinci.Layout(layout_path)
        rep = report_module.report(out, layout, "nothing")
        # The DEFAULT category, not a name of our own. Category names
        # are parsed as layer_<layer>_<datatype> -- and that parse
        # happens AFTER the --allow-empty check, so a category called
        # anything else fails the second test for the wrong reason.
        rep.add_output(layout.read_layer(1, 0),
                       rows=np.empty(0, dtype=np.uint64))
        rep.save()
        return out

    def test_refused_by_default(self, tool_layouts, run_tool, tmp_path):
        src = tool_layouts["flat"]
        report = self._empty(src, str(tmp_path / "empty.lyrdb"))
        done = run_tool("--report", report, "--layout", src,
                        "--out", str(tmp_path / "res.gds"))
        assert done.returncode == 1
        assert "--allow-empty" in done.stderr

    def test_written_when_the_caller_insists(self, tool_layouts, run_tool,
                                             tmp_path):
        """An empty layout, not a zero-byte file: the cell tree is
        still the original's, there is simply no geometry in it."""
        src = tool_layouts["flat"]
        report = self._empty(src, str(tmp_path / "empty.lyrdb"))
        out = str(tmp_path / "res.oas")
        done = run_tool("--report", report, "--layout", src, "--out", out,
                        "--allow-empty", "--quiet")
        assert done.returncode == 0
        assert davinci.Layout(out).read_layer(10001, 0).size == 0


class TestTheReportItPrints:
    """`--quiet` is a switch, so what it silences has to say something.

    The summary is the only record a corpus run keeps of what the
    conversion did, so the counts in it are load bearing.
    """

    def test_it_counts_what_it_wrote(self, tool_layouts, run_tool,
                                     report_of, tmp_path):
        src = tool_layouts["flat"]
        report, items = report_of(src, 1, 0)
        done = run_tool("--report", report, "--layout", src,
                        "--out", str(tmp_path / "res.oas"))
        assert done.returncode == 0
        assert f"polygons={items}" in done.stdout
        assert "format=oasis" in done.stdout

    def test_quiet_prints_nothing_at_all(self, tool_layouts, run_tool,
                                         report_of, tmp_path):
        src = tool_layouts["flat"]
        report, _ = report_of(src, 1, 0)
        done = run_tool("--report", report, "--layout", src,
                        "--out", str(tmp_path / "res.oas"), "--quiet")
        assert done.returncode == 0
        assert done.stdout == ""


class TestTextValuesAreSkipped:
    """A report whose items carry text and float values beside the geometry.

    The reference decks write them (a density window's measurements, an
    antenna ratio) and so does this engine. They are not markers: the
    probe counts them and passes over them, the geometry converts, and
    the summary says how many were skipped.
    """

    def test_a_wheel_written_report_with_text_converts(self, tool_layouts,
                                                       run_tool, tmp_path):
        from klayout import db, rdb

        src = tool_layouts["flat"]
        report = str(tmp_path / "wheel.lyrdb")
        wheel = rdb.ReportDatabase("wheel")
        wheel.top_cell_name = "FLAT"
        cell = wheel.create_cell("FLAT").rdb_id()
        item = wheel.create_item(cell,
                                 wheel.create_category("layer_1_0").rdb_id())
        item.add_value(db.DPolygon(db.DBox(0, 0, 1, 1)))
        item.add_value("Local Density Window Violation")
        item.add_value("ratio_percent     : 12.345")
        item.add_value(0.375)
        wheel.save(report)
        out = str(tmp_path / "res.oas")
        done = run_tool("--report", report, "--layout", src, "--out", out)
        assert done.returncode == 0
        assert "skipped=3" in done.stdout
        count, verts = _polygons(out, 10001, 0)
        assert count == 1
        assert verts == [(0, 0), (0, 1000), (1000, 0), (1000, 1000)]
