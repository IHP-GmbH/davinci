# Writing a rule deck for a new PDK

This guide takes you from an empty folder to a tested deck, using the template in
[`examples/deck_template`](../examples/deck_template). You need Davinci installed ([INSTALLING.md](INSTALLING.md)) and
basic Python.

[1. Copy](#1-copy-the-template) · [2. Layers](#2-list-the-layers) · [3. Rules](#3-add-a-rule) ·
[4. Test](#4-test-every-rule) · [5. Compare with KLayout](#5-compare-with-klayout) ·
[6. Install](#6-install-the-deck) · [Finding the right command](#finding-the-right-command) ·
[Keeping the deck healthy](#keeping-the-deck-healthy)

## What a deck is

A deck is a normal Python package. It opens a layout, reads its layers, runs the rules and writes a marker database
(`.lyrdb`) that KLayout opens. Each kind of change has one place:

| file | what it holds | edit it when |
|---|---|---|
| `my_pdk_drc/layers.py` | layer names and GDS numbers | the PDK has a new layer |
| `my_pdk_drc/rules.json` | the rule values, in um | a value changes in the design manual |
| `my_pdk_drc/rule_decks/` | the rules, one file per table of the manual | you add or change a rule |
| `my_pdk_drc/cli.py` | the command: options, report, exit status | rarely |
| `tests/test_rules.py` | one bad and one good shape per rule | you add or change a rule |
| `tests/reference.drc`, `tests/compare_klayout.py` | the comparison with KLayout | you add or change a rule |

## 1. Copy the template

Run this from the Davinci checkout, with the Davinci environment active (`source <path>/activate`, the path that
`install.sh` printed):

```bash
cp -r examples/deck_template ../my_pdk_drc
cp examples/example.gds ../my_pdk_drc/
cd ../my_pdk_drc
python -m pip install -e .                     # -e: your edits take effect without reinstalling
python -m pip install pytest klayout==0.30.9   # for the tests only
```

Run it on the example layout:

```bash
my-pdk-drc --path=example.gds --run_dir=drc_out
```

After the engine's log it prints one line per rule, and exits with 1 because the layout has violations:

```text
M1.a       1
M1.b       1
V1.a       0
V1.b       2
VIOLATIONS: drc_out/example.lyrdb
```

To see the markers, open the layout in KLayout, then *Tools > Marker Browser*, and load the `.lyrdb` file.

| exit status | meaning |
|---|---|
| 0 | clean |
| 1 | violations found |
| 2 | the run failed, so there is no verdict and no report |

To rename the deck, replace `my_pdk_drc` (the package folder and every mention of it), `my-pdk-drc` (the command) and
`My PDK` (the titles). Then run the `pip install -e .` line again.

## 2. List the layers

Add each layer to `LAYERS` in `layers.py`, with the numbers from the PDK's layer table:

```python
LAYERS = {
    "metal1": (8, 0),
    "via1": (19, 0),
    "metal2": (10, 0),
}
```

The runner reads every layer once and merges it, so touching shapes count as one. Rules use the names, never the
numbers.

## 3. Add a rule

As an example, add `M2.a`, a minimum metal2 width of 0.28 um.

**The value**, in `rules.json`:

```json
"M2.a": 0.28
```

**The rule**, in a new file `rule_decks/metal2.py`:

```python
"""Metal2 rules."""


def run(layers, values):
    """Check the metal2 table."""
    metal2 = layers["metal2"]

    # M2.a: minimum width
    value = values["M2.a"]
    metal2.width(value).output("M2.a", f"Min. metal2 width: {value} um")
```

**The table**, in `rule_decks/__init__.py` (only for a new file):

```python
from . import metal1, metal2, via1

TABLES = {
    "metal1": metal1,
    "metal2": metal2,
    "via1": via1,
}
```

A check returns the violations as a layer, and `.output(name, text)` writes them to the report. A rule with no
violations still appears in the report, with 0 markers.

## 4. Test every rule

Add a case to `CASES` in `tests/test_rules.py`: shapes that break only this rule, then the same shapes exactly at the
limit. A shape at the limit is legal.

```python
    "M2.a": ([("metal2", 0, 0, 0.27, 2)],
             [("metal2", 0, 0, 0.28, 2)]),
```

```bash
python -m pytest tests
```

A rule without a case makes the tests fail.

## 5. Compare with KLayout

The tests show that a rule works on simple shapes. A comparison on real layouts also finds the cases nobody thought
of. If the PDK already has a KLayout deck, use it as the reference, with the same rule names. If not, write each rule in
`tests/reference.drc` too, here for `M2.a`:

```ruby
metal2 = input(10, 0)
metal2.width(0.28.um, euclidian).output("M2.a", "Min. metal2 width")
```

Run both tools on the same layout and compare (this needs the `klayout` program, not only the Python package):

```bash
my-pdk-drc --path=design.gds --run_dir=drc_out
rm -f drc_out/klayout.lyrdb
klayout -b -r tests/reference.drc -rd input=$PWD/design.gds -rd output=$PWD/drc_out/klayout.lyrdb
python tests/compare_klayout.py drc_out/design.lyrdb drc_out/klayout.lyrdb
```

Keep the full paths (`$PWD/...`) for KLayout: it looks for relative ones in the layout's folder. If you use an existing
KLayout deck, run it in flat mode, because deep-mode reports do not list every placement.

The comparison lists the markers that only one of the tools reports and exits with 1 if there are any. Look at each one in the
layout before you decide which tool is right. Some differences are known: [KNOWN_DIFFERENCES.md](KNOWN_DIFFERENCES.md).

## 6. Install the deck

Users do not need the `-e` install. From the Davinci checkout, this adds the deck to the Davinci environment:

```bash
./install_pdk.sh ../my_pdk_drc
```

This installs a copy, which replaces the `-e` install. To keep editing the deck, run `pip install -e .` in its folder again.

## Finding the right command

Most commands have the same name as in KLayout's DRC language. The main differences: a layer is read with
`layout.read_layer(8, 0)` instead of `input(8, 0)`, and values are plain numbers in um (`0.23`, not `0.23.um`).

| to check | write |
|---|---|
| width | `metal1.width(d)` |
| space, including notches | `metal1.space(d)` |
| space between two layers | `metal1.separation(nwell, d)` |
| enclosure of `via1` by `metal1` | `via1.enclosed(metal1, d)`, plus `via1 - metal1` for vias outside the metal |
| shapes that must not exist | `via1 - metal1`, or `poly & nwell` |
| shapes inside or touching others | `metal1.inside(nwell)`, `metal1.interacting(via1)` |
| minimum area | `metal1.with_area(0.0, a)` |
| off-grid corners | `metal1.ongrid(0.005)` |
| antenna and connectivity | [SYNTAX.md, section 11](SYNTAX.md#11-connectivity-and-antenna) |
| density | [SYNTAX.md, section 13](SYNTAX.md#13-density) |

All commands and options: [SYNTAX.md](SYNTAX.md). How layers and hierarchy work: [USAGE.md](USAGE.md).

## Keeping the deck healthy

- Use the rule names of the design manual, and keep the rules in the manual's order.
- Keep numbers out of the rule files: layer numbers go in `layers.py`, values in `rules.json`.
- For a process variant, copy `rules.json`, change the values and run with `--drc_json=variant.json`.
- When several rules need the same derived layer (such as `gate = poly & active`), compute it once in `read_layers`.
- For a new Davinci version, run the tests and the comparison first, then update the range in `pyproject.toml`.

The template runs its tables one after another. For a deck with hundreds of rules, the
[IHP SG13G2 deck](https://github.com/IHP-GmbH/davinci_IHP_PDK) shows how to run them in parallel, with density, antenna
and a full regression.
