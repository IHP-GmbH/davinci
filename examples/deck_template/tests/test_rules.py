# SPDX-License-Identifier: GPL-3.0-or-later
"""Every rule must flag a bad shape and accept a shape exactly at the limit.

Run with: python -m pytest tests
"""
import klayout.db as kdb
import pytest

from my_pdk_drc.cli import count_markers, main
from my_pdk_drc.layers import LAYERS

# Boxes are (layer, left, bottom, right, top) in um.
# rule: (shapes that break only this rule, the same shapes exactly at the limit)
CASES = {
    "M1.a": ([("metal1", 0, 0, 0.22, 2)],
             [("metal1", 0, 0, 0.23, 2)]),
    "M1.b": ([("metal1", 0, 0, 1, 1), ("metal1", 1.22, 0, 2, 1)],
             [("metal1", 0, 0, 1, 1), ("metal1", 1.23, 0, 2, 1)]),
    "V1.a": ([("metal1", 0, 0, 2, 1), ("via1", 0.3, 0.3, 0.5, 0.5), ("via1", 0.69, 0.3, 0.89, 0.5)],
             [("metal1", 0, 0, 2, 1), ("via1", 0.3, 0.3, 0.5, 0.5), ("via1", 0.70, 0.3, 0.90, 0.5)]),
    "V1.b": ([("metal1", 0, 0, 1, 1), ("via1", 0.05, 0.3, 0.25, 0.5)],
             [("metal1", 0, 0, 1, 1), ("via1", 0.06, 0.3, 0.26, 0.5)]),
}


def run_on(boxes, folder):
    """Draw the boxes, run the deck and return (exit status, {rule: markers})."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for layer, *box in boxes:
        top.shapes(layout.layer(*LAYERS[layer])).insert(kdb.DBox(*box))
    layout.write(str(folder / "case.gds"))
    status = main([f"--path={folder / 'case.gds'}", f"--run_dir={folder}"])
    return status, count_markers(folder / "case.lyrdb")


@pytest.mark.parametrize("rule", CASES)
def test_rule(rule, tmp_path):
    """The bad shapes break this rule and no other; the good shapes break nothing."""
    bad, good = CASES[rule]
    status, counts = run_on(bad, tmp_path)
    assert (status, [r for r, n in counts.items() if n]) == (1, [rule])
    status, counts = run_on(good, tmp_path)
    assert (status, counts.total()) == (0, 0)


def test_via_outside_metal(tmp_path):
    """V1.b also flags a via with no metal at all."""
    assert run_on([("via1", 0, 0, 0.2, 0.2)], tmp_path)[1]["V1.b"] == 1


def test_every_rule_has_a_case(tmp_path):
    """A rule added to the deck without a test fails here."""
    assert set(CASES) == set(run_on([], tmp_path)[1])


def test_failed_run_is_not_a_pass(tmp_path):
    """A layout that cannot be read gives status 2 and leaves no report."""
    assert main([f"--path={tmp_path / 'missing.gds'}", f"--run_dir={tmp_path}"]) == 2
    assert not list(tmp_path.glob("*.lyrdb"))
