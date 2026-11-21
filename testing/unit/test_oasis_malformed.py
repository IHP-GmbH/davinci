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
"""Malformed OASIS: refused with an error at open -- never a crash, a hang
or an allocation the file did not earn.

Each file below is under a hundred bytes and each used to end the process
or the machine's memory:

- a CELLNAME or TEXTSTRING reference number of 2**64-1 wrapped the table
  size ``refnum + 1`` to zero and wrote before the table's buffer (heap
  corruption, then a segfault); a number of 2**30 value-initialised
  ~43 GB for one name;
- a cell that places itself, directly or through another cell, recursed
  through the box computation until the thread's stack overflowed;
- a CBLOCK whose byte count is 2**64-13 became a BACKWARD seek in the
  probe, which then re-read the same block forever;
- a declared string length or CBLOCK size was allocated (and zero-filled)
  before it was checked against the file;
- a varint longer than 64 bits was shifted out of range (undefined) or had
  its top bits dropped.

Each case opens in a CHILD interpreter with a timeout and an address-space
cap, so a regression is a failing test -- not a killed test worker, and not
a runner out of memory. The cap is skipped under a sanitizer build, whose
shadow memory needs the address space.
"""

import json
import subprocess
import sys

import pytest

import _oasisgen as oas

pytestmark = pytest.mark.host

# The child: open the file, read every layer and label layer, report.
# Exit 3 with {"raised", "message"} when anything raised, 0 when it opened.
_CHILD = r"""
import json, resource, sys, time
import davinci

def _vm_bytes():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024
    return 0

with open("/proc/self/maps") as fh:
    sanitized = "libasan" in fh.read()
cap = int(sys.argv[2])
if cap and not sanitized:
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    resource.setrlimit(resource.RLIMIT_AS, (_vm_bytes() + cap, hard))
start = time.monotonic()
try:
    lay = davinci.Layout(sys.argv[1])
    for key in lay.core.layers:
        lay.read_layer(*key)
    for key in lay.core.label_layers:
        lay.read_labels(*key)
except BaseException as exc:
    print(json.dumps({"raised": type(exc).__name__, "message": str(exc),
                      "seconds": time.monotonic() - start}))
    sys.exit(3)
print(json.dumps({"opened": int(lay.core.cell_count),
                  "seconds": time.monotonic() - start}))
"""

GIB = 1 << 30


def _open_in_child(tmp_path, name, data, cap=GIB, timeout=120):
    """Write `data` as `name` and open it in a fresh interpreter.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the file is written.
    name : str
        File name.
    data : bytes
        The whole file.
    cap : int, optional
        Address space the child may add after importing davinci, in bytes;
        0 for no cap.
    timeout : float, optional
        Seconds before the child counts as hung.

    Returns
    -------
    tuple
        ``(returncode, report)``: the child's exit status (negative for a
        signal) and its JSON line, or ``None`` when it printed none.
    """
    path = tmp_path / name
    path.write_bytes(data)
    run = subprocess.run([sys.executable, "-c", _CHILD, str(path), str(cap)],
                         cwd=tmp_path, capture_output=True, text=True,
                         timeout=timeout, check=False)
    report = None
    for line in run.stdout.splitlines():
        if line.startswith("{"):
            report = json.loads(line)
    assert report is not None, (
        f"the child died without a report (rc {run.returncode}):\n"
        f"{run.stderr[-2000:]}")
    return run.returncode, report


def _assert_refused(result, *patterns):
    """The child raised a RuntimeError whose message contains one of
    `patterns`."""
    returncode, report = result
    assert returncode == 3, f"the file was accepted: {report}"
    assert report["raised"] == "RuntimeError", report
    assert any(p in report["message"] for p in patterns), report


# The open-time probe reads a varint outside a CBLOCK before the geometry
# index does, so either reader's refusal is the right answer there.
_TOO_WIDE = ("exceeds 64-bit range", "unsigned integer too wide")


def _rect():
    """One small rectangle, so a cell has something to read."""
    return oas.rectangle(1, 0, 0, 0, 10, 10)


class TestOneCellPerName:
    """Two CELL records of one name are refused, naming both records.

    A placement names its cell, so it could mean either definition; reading
    one of them would answer for a design the file may not describe.
    KLayout 0.30.9 refuses such a file too ("A cell with name TWICE is
    defined already"), as it refuses a GDS library with two structures of
    one name.
    """

    def test_two_cells_named_inline_alike(self, tmp_path):
        data = oas.assemble(oas.cell(name="TWICE") + _rect()
                            + oas.cell(name="TWICE") + oas.rectangle(2, 0, 0, 0, 5, 5)
                            + oas.cell(name="PARENT") + oas.placement(name="TWICE", x=0, y=0))
        _assert_refused(_open_in_child(tmp_path, "dup_inline.oas", data),
                        "defines cell 'TWICE' twice (CELL records at byte offsets")

    def test_one_reference_number_cited_by_two_cells(self, tmp_path):
        data = oas.assemble(oas.cellname("TWICE") + oas.cellname("PARENT")
                            + oas.cell(ref=0) + _rect()
                            + oas.cell(ref=0) + oas.rectangle(2, 0, 0, 0, 5, 5)
                            + oas.cell(ref=1) + oas.placement(ref=0, x=0, y=0))
        _assert_refused(_open_in_child(tmp_path, "dup_ref.oas", data),
                        "defines cell 'TWICE' twice")


class TestNameTableReferenceNumbers:
    """An explicit reference number sizes the name table; a number no table
    in the file could reach is refused before anything is allocated."""

    def test_cellname_refnum_that_wraps(self, tmp_path):
        data = oas.assemble(oas.cellname("A") + oas.cellname("B", ref=(1 << 64) - 1)
                            + oas.cell(ref=0) + _rect())
        _assert_refused(_open_in_child(tmp_path, "wrap.oas", data),
                        "CELLNAME reference number 18446744073709551615")

    def test_textstring_refnum_that_wraps(self, tmp_path):
        data = oas.assemble(oas.record(oas.TEXTSTRING_E, oas.astr("T") + oas.uns((1 << 64) - 1))
                            + oas.cell(name="TOP") + _rect())
        _assert_refused(_open_in_child(tmp_path, "twrap.oas", data),
                        "TEXTSTRING reference number")

    def test_cellname_refnum_far_past_the_file(self, tmp_path):
        # A sparse number is legal: number 2**30 costs one table entry, not
        # 43 GB value-initialised (which under this cap was a MemoryError).
        data = oas.assemble(oas.cellname("A") + oas.cellname("B", ref=1 << 30)
                            + oas.cell(ref=0) + _rect())
        returncode, report = _open_in_child(tmp_path, "huge.oas", data)
        assert returncode == 0, report
        assert report["opened"] == 1

    def test_a_flattened_file_keeps_its_one_sparse_number(self, tmp_path):
        # A flattened file keeps its only cell's original number (1651 in a
        # flat caravel), and a hierarchy may cite sparse numbers too.
        flat = oas.assemble(oas.cellname("caravel", ref=1651) + oas.cell(ref=1651) + _rect())
        returncode, report = _open_in_child(tmp_path, "flat1651.oas", flat)
        assert returncode == 0, report
        assert report["opened"] == 1
        names = (oas.cellname("LEAF", ref=90_000) + oas.cellname("TOP", ref=7))
        body = (oas.cell(ref=90_000) + _rect()
                + oas.cell(ref=7) + oas.placement(ref=90_000, x=100, y=0))
        returncode, report = _open_in_child(tmp_path, "sparse.oas", oas.assemble(names + body))
        assert returncode == 0, report
        assert report["opened"] == 2

    def test_a_label_citing_a_sparse_textstring_reads_its_string(self, tmp_path):
        data = oas.assemble(oas.record(oas.TEXTSTRING_E, oas.astr("VDD") + oas.uns(50_000))
                            + oas.cell(name="TOP") + _rect()
                            + oas.text_record(9, 0, 10, 20, string_ref=50_000))
        path = tmp_path / "sparse_text.oas"
        path.write_bytes(data)
        child = ("import sys, davinci\n"
                 "lay = davinci.Layout(sys.argv[1])\n"
                 "labels = lay.read_labels(9, 0)\n"
                 "print(labels.size, labels.texts('VDD').size, labels.texts('GND').size)\n")
        run = subprocess.run([sys.executable, "-c", child, str(path)], cwd=tmp_path,
                             capture_output=True, text=True, timeout=120, check=False)
        assert run.returncode == 0, run.stderr[-2000:]
        assert run.stdout.split("\n")[-2] == "1 1 0"

    def test_explicit_numbers_in_reverse_order_still_read(self, tmp_path):
        # 3,000 names numbered from the top down: every one waits until the
        # scan ends, then the table is sized once.
        count = 3000
        names = b"".join(oas.cellname(f"C{k}", ref=k) for k in reversed(range(count)))
        body = b"".join(oas.cell(ref=k) + _rect() for k in range(1, count))
        body += oas.cell(ref=0) + b"".join(oas.placement(ref=k, x=k, y=0) for k in range(1, count))
        returncode, report = _open_in_child(tmp_path, "reverse.oas", oas.assemble(names + body))
        assert returncode == 0, report
        assert report["opened"] == count

    def test_dense_explicit_numbers_in_any_order_still_read(self, tmp_path):
        # Explicit numbers stated out of order are legal and keep reading.
        names = (oas.cellname("LEAF", ref=2) + oas.cellname("TOP", ref=0)
                 + oas.cellname("MID", ref=1))
        body = (oas.cell(ref=2) + _rect()
                + oas.cell(ref=1) + oas.placement(ref=2, x=100, y=0)
                + oas.cell(ref=0) + oas.placement(ref=1, x=0, y=100))
        returncode, report = _open_in_child(tmp_path, "order.oas", oas.assemble(names + body))
        assert returncode == 0, report
        assert report["opened"] == 3


class TestCellCycles:
    """A cell inside its own subtree is refused at open, by name."""

    def test_a_cell_that_places_itself(self, tmp_path):
        data = oas.assemble(oas.cell(name="TOP") + oas.placement(name="A")
                            + oas.cell(name="A") + _rect() + oas.placement(name="A", x=5, y=5))
        _assert_refused(_open_in_child(tmp_path, "self.oas", data),
                        "cyclic cell hierarchy -- cell 'A'")

    def test_two_cells_that_place_each_other(self, tmp_path):
        data = oas.assemble(oas.cell(name="TOP") + oas.placement(name="A")
                            + oas.cell(name="A") + _rect() + oas.placement(name="B", x=5, y=5)
                            + oas.cell(name="B") + oas.placement(name="A", x=7, y=7))
        _assert_refused(_open_in_child(tmp_path, "pair.oas", data),
                        "cyclic cell hierarchy")

    def test_a_299_deep_chain_still_reads(self, tmp_path):
        # The deepest chain a flatten accepts (levels 0..299), read through.
        depth = 299
        body = b""
        for level in range(depth):
            body += oas.cell(name=f"C{level}") + oas.placement(name=f"C{level + 1}", x=1, y=0)
        body += oas.cell(name=f"C{depth}") + _rect()
        returncode, report = _open_in_child(tmp_path, "deep.oas", oas.assemble(body))
        assert returncode == 0, report
        assert report["opened"] == depth + 1

    def test_a_chain_deeper_than_any_stack_still_opens(self, tmp_path):
        # 100,000 levels: the recursive box walk needed a stack frame per
        # level and overflowed long before this. Opened only -- a flatten
        # refuses anything past 300 levels by design.
        depth = 100_000
        parts = [oas.cell(name=f"C{level}") + oas.placement(name=f"C{level + 1}", x=1, y=0)
                 for level in range(depth)]
        data = oas.assemble(b"".join(parts) + oas.cell(name=f"C{depth}") + _rect())
        path = tmp_path / "abyss.oas"
        path.write_bytes(data)
        child = ("import sys, davinci\n"
                 "lay = davinci.Layout(sys.argv[1])\n"
                 "print(int(lay.core.cell_count))\n")
        run = subprocess.run([sys.executable, "-c", child, str(path)], cwd=tmp_path,
                             capture_output=True, text=True, timeout=300, check=False)
        assert run.returncode == 0, run.stderr[-2000:]
        assert run.stdout.split()[-1] == str(depth + 1)


class TestDeclaredSizes:
    """A size the file declares is checked against the file before it is
    allocated, sought or skipped."""

    def test_cblock_byte_count_that_would_seek_backwards(self, tmp_path):
        # comp = 2**64-13: as a signed seek offset that is -13, the start of
        # this very record, which the probe used to re-read forever.
        head_len = 1 + 1 + 1 + 10
        block = (oas.record(oas.CBLOCK, oas.uns(0) + oas.uns(10) + oas.uns((1 << 64) - head_len))
                 + b"\x00\x00")
        data = oas.assemble(oas.cell(name="TOP") + _rect() + block)
        returncode, report = _open_in_child(tmp_path, "back.oas", data, timeout=60)
        _assert_refused((returncode, report), "oasis probe")
        assert report["seconds"] < 10, report

    @pytest.mark.parametrize("declared, refusal", [
        (1_000_000_000, "more than deflate can expand to"),
        (40_000_000_000, "exceeds the 4 GiB a block can be inflated in")])
    def test_cblock_that_claims_more_than_it_can_hold(self, tmp_path, declared, refusal):
        # 10 compressed bytes cannot inflate to 1 GB, and no block to 40 GB:
        # refused before the buffer is allocated (under the cap both used to
        # be a MemoryError, and uncapped a zero-filled allocation).
        junk = b"\x03\x00" + b"\x00" * 8
        block = oas.record(oas.CBLOCK, oas.uns(0) + oas.uns(declared) + oas.uns(len(junk)) + junk)
        data = oas.assemble(oas.cell(name="TOP") + _rect() + block)
        _assert_refused(_open_in_child(tmp_path, "bomb.oas", data), refusal)

    def test_cblock_that_inflates_short_of_its_declared_size(self, tmp_path):
        # A size that lies by a little is refused too, as the index always
        # did; the probe used to accept the short block.
        data = oas.with_cblocks(mode="per_cell", uncomp_bytes=999_999)
        returncode, report = _open_in_child(tmp_path, "short.oas", data)
        assert returncode == 3, report

    def test_string_longer_than_the_file(self, tmp_path):
        # 8 GiB declared by a 3-byte string: an error, not a reservation
        # (under the cap that used to be a MemoryError).
        data = oas.assemble(oas.record(oas.TEXTSTRING_I, oas.uns(1 << 33) + b"abc")
                            + oas.cell(name="TOP") + _rect())
        # The open-time probe steps over the string first and refuses it.
        _assert_refused(_open_in_child(tmp_path, "longstr.oas", data),
                        "past the end", "end of file while skipping")


def _overlong_unsigned(value, length):
    """`value` as an unsigned varint padded to exactly `length` bytes."""
    out = bytearray()
    for i in range(length):
        septet = (value >> (7 * i)) & 0x7F
        out.append(septet | (0x80 if i + 1 < length else 0))
    return bytes(out)


def _rect_with_raw_width(width_bytes):
    """A RECTANGLE whose width field is the given raw bytes."""
    info = 0x01 | 0x02 | 0x40 | 0x20 | 0x10 | 0x08
    return oas.record(oas.RECTANGLE, bytes([info]) + oas.uns(1) + oas.uns(0) + width_bytes
                      + oas.uns(10) + oas.sgn(0) + oas.sgn(0))


def _rect_with_raw_x(x_bytes):
    """A RECTANGLE whose x field is the given raw bytes."""
    info = 0x01 | 0x02 | 0x40 | 0x20 | 0x10 | 0x08
    return oas.record(oas.RECTANGLE, bytes([info]) + oas.uns(1) + oas.uns(0) + oas.uns(10)
                      + oas.uns(10) + x_bytes + oas.sgn(0))


class TestVarintWidth:
    """A varint is at most 64 bits; anything wider is refused, never
    shifted out of range or truncated."""

    def test_twelve_byte_unsigned_inside_a_cblock(self, tmp_path):
        rect = _rect_with_raw_width(b"\xff" * 11 + b"\x01")
        data = oas.assemble(oas.cell(name="TOP") + oas.cblock(rect))
        _assert_refused(_open_in_child(tmp_path, "u12.oas", data), "exceeds 64-bit range")

    def test_twelve_byte_signed_inside_a_cblock(self, tmp_path):
        rect = _rect_with_raw_x(b"\xff" * 11 + b"\x01")
        data = oas.assemble(oas.cell(name="TOP") + oas.cblock(rect))
        _assert_refused(_open_in_child(tmp_path, "s12.oas", data), "exceeds 64-bit range")

    def test_bits_above_64_are_not_dropped(self, tmp_path):
        # 2**64 + 10 in ten bytes used to read as a width of 10.
        rect = _rect_with_raw_width(_overlong_unsigned((1 << 64) + 10, 10))
        data = oas.assemble(oas.cell(name="TOP") + rect)
        _assert_refused(_open_in_child(tmp_path, "u65.oas", data), *_TOO_WIDE)

    def test_bits_above_64_inside_a_cblock_are_not_dropped(self, tmp_path):
        rect = _rect_with_raw_width(_overlong_unsigned((1 << 64) + 10, 10))
        data = oas.assemble(oas.cell(name="TOP") + oas.cblock(rect))
        _assert_refused(_open_in_child(tmp_path, "u65c.oas", data), "exceeds 64-bit range")

    def test_signed_magnitude_of_2_to_the_63_is_refused(self, tmp_path):
        # Magnitude 2**63 with the sign bit: not an int64 -- used to wrap.
        rect = _rect_with_raw_x(_overlong_unsigned((1 << 64) | 1, 10))
        data = oas.assemble(oas.cell(name="TOP") + oas.cblock(rect))
        _assert_refused(_open_in_child(tmp_path, "s63.oas", data), "exceeds 64-bit range")

    def test_widest_legal_values_still_read(self, tmp_path):
        # A ten-byte varint carrying exactly bit 63 is legal; as a width it
        # is then refused by the shape bound, not by the varint reader.
        rect = _rect_with_raw_width(_overlong_unsigned(1 << 63, 10))
        data = oas.assemble(oas.cell(name="TOP") + rect)
        returncode, report = _open_in_child(tmp_path, "u64.oas", data)
        assert returncode == 3, report
        assert not any(p in report["message"] for p in _TOO_WIDE), report


class TestLabelKeys:
    """Text layers are listed once each, in first-seen order, however many
    TEXT records repeat them."""

    def test_repeated_text_layers_list_once(self, tmp_path):
        texts = b""
        for i in range(600):
            layer = (7, 3, 11)[i % 3]
            texts += oas.text_record(layer, 0, i * 10, 0, string=f"L{i}")
        data = oas.assemble(oas.cell(name="TOP") + _rect() + texts)
        path = tmp_path / "labels.oas"
        path.write_bytes(data)
        child = ("import sys, json, davinci\n"
                 "lay = davinci.Layout(sys.argv[1])\n"
                 "keys = [list(k) for k in lay.core.label_layers]\n"
                 "n = [len(lay.read_labels(*k)) for k in lay.core.label_layers]\n"
                 "print(json.dumps({'keys': keys, 'n': n}))\n")
        run = subprocess.run([sys.executable, "-c", child, str(path)], cwd=tmp_path,
                             capture_output=True, text=True, timeout=120, check=False)
        assert run.returncode == 0, run.stderr[-2000:]
        got = json.loads(run.stdout.splitlines()[-1])
        assert sorted(map(tuple, got["keys"])) == [(3, 0), (7, 0), (11, 0)]
        assert got["n"] == [200, 200, 200]
