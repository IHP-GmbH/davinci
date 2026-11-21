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
"""The ``select_*`` and ``split_*`` spellings of the relation selectors.

Three claims, each held against KLayout in process:

* a ``select_X`` answers exactly what ``X`` answers -- the
  ``select_inside`` ruling extended to the other seven relations: the
  reference mutates its receiver, davinci's selectors return references
  over the receiver's rows, and rebinding the caller's name closes the
  gap. The oracle is the reference's own mutating call on a duplicate.
* a ``split_X`` answers BOTH halves as the documented tuple, each half
  the standalone selector's answer, together a partition of the rows.
* the count window still discriminates through the wrappers -- the
  option must change the answer, not merely parse.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name):
    """The standing fixture: three subjects, one straddling partner.

    Layer 1: a box the partner overlaps, a box it merely touches, and
    a far box. Layer 2: the partner, plus a second partner inside the
    first box -- so interacting counts can discriminate 1 from 2.

    Returns
    -------
    tuple
        ``(davinci layer 1, davinci layer 2, Region 1, Region 2)``.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    r1, r2 = kdb.Region(), kdb.Region()
    ones = [kdb.Box(0, 0, 2000, 2000), kdb.Box(3000, 0, 5000, 2000),
            kdb.Box(9000, 0, 11000, 2000)]
    twos = [kdb.Box(1500, 500, 3000, 1500), kdb.Box(200, 200, 700, 700)]
    for box in ones:                                 # loop-ok: fixtures
        top.shapes(layout.layer(1, 0)).insert(box)
        r1.insert(box)
    for box in twos:                                 # loop-ok: fixtures
        top.shapes(layout.layer(2, 0)).insert(box)
        r2.insert(box)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    opened = davinci.Layout(path)
    return opened.read_layer(1, 0), opened.read_layer(2, 0), r1, r2


def _rows(layer):
    """A davinci polygon selection as a set of bbox tuples."""
    x, y, sizes, _ = layer.row_vertices()
    out, off = set(), 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        xs = [int(x[off + i]) for i in range(n)]
        ys = [int(y[off + i]) for i in range(n)]
        out.add((min(xs), min(ys), max(xs), max(ys)))
        off += n
    return out


def _kl_rows(region):
    """A KLayout region as the same set of bbox tuples."""
    return {(p.bbox().left, p.bbox().bottom, p.bbox().right,
             p.bbox().top) for p in region.each()}   # loop-ok: rows


#: The eight aliased relations: wrapper name, base name, counts taken.
PAIRS = [("select_interacting", "interacting", True),
         ("select_not_interacting", "not_interacting", True),
         ("select_overlapping", "overlapping", False),
         ("select_not_overlapping", "not_overlapping", False),
         ("select_covering", "covering", True),
         ("select_not_covering", "not_covering", True),
         ("select_outside", "outside", False),
         ("select_not_outside", "not_outside", False)]

#: The five splits: split name, kept base, rejected base, counts taken.
SPLITS = [("split_interacting", "interacting", "not_interacting", True),
          ("split_overlapping", "overlapping", "not_overlapping", False),
          ("split_covering", "covering", "not_covering", True),
          ("split_inside", "inside", "not_inside", False),
          ("split_outside", "outside", "not_outside", False)]


class TestTheAliases:
    """Each select_X answers its base, and the reference's mutation."""

    @pytest.mark.parametrize("wrapper,base,_c", PAIRS,
                             ids=[p[0] for p in PAIRS])
    def test_the_wrapper_is_the_base(self, tmp_path, wrapper, base, _c):
        a, b, _r1, _r2 = _written(tmp_path, wrapper)
        got = getattr(a, wrapper)(b)
        want = getattr(a, base)(b)
        assert _rows(got) == _rows(want)

    @pytest.mark.parametrize("wrapper,base,_c", PAIRS,
                             ids=[p[0] for p in PAIRS])
    def test_the_wrapper_matches_the_references_mutation(
            self, tmp_path, wrapper, base, _c):
        """The reference's select_X mutates a duplicate; same rows.

        The covering pair is in here since the veto ruling landed:
        this fixture's straddler is exactly what the base's fix was
        commissioned on.
        """
        a, b, r1, r2 = _written(tmp_path, wrapper)
        got = getattr(a, wrapper)(b)
        dup = r1.dup()
        getattr(dup, wrapper)(r2)
        assert _rows(got) == _kl_rows(dup)

    def test_a_count_window_discriminates_through_the_wrapper(
            self, tmp_path):
        """interacting(b, 2) keeps only the doubly-hit box."""
        a, b, r1, r2 = _written(tmp_path, "counts")
        loose = a.select_interacting(b)
        tight = a.select_interacting(b, 2)
        assert loose.size == 2 and tight.size == 1
        dup = r1.dup()
        dup.select_interacting(r2, 2)
        assert _rows(tight) == _kl_rows(dup)
        dup1 = r1.dup()
        dup1.select_not_interacting(r2, 2)
        assert _rows(a.select_not_interacting(b, 2)) == _kl_rows(dup1)


class TestTheSplits:
    """Each split_X is the documented (kept, rejected) tuple."""

    @pytest.mark.parametrize("split,keep,drop,_c", SPLITS,
                             ids=[s[0] for s in SPLITS])
    def test_the_halves_are_the_standalones(self, tmp_path, split,
                                            keep, drop, _c):
        a, b, _r1, _r2 = _written(tmp_path, split)
        kept, rejected = getattr(a, split)(b)
        assert _rows(kept) == _rows(getattr(a, keep)(b))
        assert _rows(rejected) == _rows(getattr(a, drop)(b))

    @pytest.mark.parametrize("split,keep,drop,_c", SPLITS,
                             ids=[s[0] for s in SPLITS])
    def test_the_halves_partition_the_rows(self, tmp_path, split,
                                           keep, drop, _c):
        a, b, _r1, _r2 = _written(tmp_path, split)
        kept, rejected = getattr(a, split)(b)
        assert kept.size + rejected.size == a.size
        assert _rows(kept) | _rows(rejected) == _rows(a)
        assert _rows(kept) & _rows(rejected) == set()

    def test_split_interacting_matches_the_reference(self, tmp_path):
        """The reference's own split, both halves, with a count."""
        a, b, r1, r2 = _written(tmp_path, "klsplit")
        kept, rejected = a.split_interacting(b)
        want = r1.split_interacting(r2)
        assert _rows(kept) == _kl_rows(want[0])
        assert _rows(rejected) == _kl_rows(want[1])
        kept2, rejected2 = a.split_interacting(b, 2)
        want2 = r1.split_interacting(r2, min_count=2)
        assert _rows(kept2) == _kl_rows(want2[0])
        assert _rows(rejected2) == _kl_rows(want2[1])

    def test_split_covering_matches_the_reference(self, tmp_path):
        a, b, r1, r2 = _written(tmp_path, "klcov")
        kept, rejected = a.split_covering(b)
        want = r1.split_covering(r2)
        assert _rows(kept) == _kl_rows(want[0])
        assert _rows(rejected) == _kl_rows(want[1])


class TestDegenerates:
    """Empty operands through the wrappers."""

    def test_an_empty_receiver_splits_into_two_empties(self, tmp_path):
        a, b, _r1, _r2 = _written(tmp_path, "er")
        empty = a.select([])
        kept, rejected = empty.split_interacting(b)
        assert kept.size == rejected.size == 0

    def test_an_empty_other_rejects_everything(self, tmp_path):
        a, b, _r1, _r2 = _written(tmp_path, "eo")
        kept, rejected = a.split_interacting(b.select([]))
        assert kept.size == 0 and rejected.size == a.size
        assert a.select_not_interacting(b.select([])).size == a.size


class TestRefusals:
    """The wrappers inherit their bases' refusals."""

    def test_a_non_layer_is_refused(self, tmp_path):
        a, _b, _r1, _r2 = _written(tmp_path, "nl")
        with pytest.raises(TypeError):
            a.select_interacting(7)
        with pytest.raises(TypeError):
            a.split_covering("m2")

    def test_an_edge_pair_receiver_is_refused_where_the_base_refuses(
            self, tmp_path):
        a, _b, _r1, _r2 = _written(tmp_path, "ep")
        pairs = a.width(5.0)
        with pytest.raises(TypeError):
            pairs.select_covering(a)


class TestTheCoveringVeto:
    """The reference's second clause, now installed by ruling.

    A subject is covering only when the covered count fits the window
    AND no shape of the other region OVERLAPS it without being
    covered -- measured on 0.30.12 and fixed in ``covering_rows`` on
    2026-09-06. This class was the divergence pin while the ruling was
    pending; it now pins the agreement on the same fixture, so a
    regression on either side still fails here first.
    """

    def test_both_engines_on_the_straddler_fixture(self, tmp_path):
        a, b, r1, r2 = _written(tmp_path, "veto")
        got = a.covering(b)
        assert _rows(got) == set()                   # vetoed, both
        assert r1.covering(r2).count() == 0
        dup = r1.dup()
        dup.select_covering(r2)
        assert dup.count() == 0
        assert _rows(a.select_covering(b)) == set()

    def test_without_the_straddler_the_engines_agree(self, tmp_path):
        """The baseline that makes the pin meaningful."""
        import klayout.db as kdb

        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        r1, r2 = kdb.Region(), kdb.Region()
        for lay, box in ((1, kdb.Box(0, 0, 2000, 2000)),
                         (2, kdb.Box(200, 200, 700, 700)),
                         (2, kdb.Box(2000, 0, 3000, 1000))):
            top.shapes(layout.layer(lay, 0)).insert(box)
            (r1 if lay == 1 else r2).insert(box)
        path = str(tmp_path / "clean.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        a, b = opened.read_layer(1, 0), opened.read_layer(2, 0)
        got = a.select_covering(b)
        dup = r1.dup()
        dup.select_covering(r2)
        assert _rows(got) == _kl_rows(dup) == {(0, 0, 2000, 2000)}
