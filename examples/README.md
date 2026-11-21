# Examples

| file | what it is |
|---|---|
| `quick_start.py` | the README's first rule deck: five rules, written as a script |
| `example.gds` | a tiny layout for it: metal1 on 8/0, via1 on 19/0, one top cell `EXAMPLE` |
| `photonics/phot_deck.py`, `photonics/phot.drc` | a 40-rule curved-shape deck for photonic layouts, for Davinci and for KLayout (the same rules and values), used by the README's photonics speed check |

```bash
cd examples
python quick_start.py        # writes drc.lyrdb
```

`example.gds` holds exactly one deliberate violation of each rule, plus a clean
metal1 plate with a well-enclosed via1 that must stay unflagged:

| rule | what is drawn (microns; database unit 1 nm) | markers |
|---|---|---:|
| `M1.1` width 0.23 | a metal1 strip 0.20 wide, at x 3.0-3.2 | 1 |
| `M1.2` space 0.23 | two metal1 rectangles 0.20 apart, at x 5.0-6.0 and 6.2-7.2 | 1 |
| `M1.4` island size 0.5 | a metal1 island 0.25 x 0.30, at x 14.0 | 1 |
| `V1.3` enclosure 0.06 | a via1 0.03 from the left edge of its metal1, at x 8.03 | 1 |
| `V1.1` via outside metal1 | a via1 with no metal1 under it, at x 12.0 | 1 |
| clean | a 2 x 1 metal1 plate with a via1 at least 0.4 inside every edge | 0 |

`testing/unit/test_examples.py` runs `quick_start.py` on this file and holds
those counts.

`example.gds` is the committed example fixture; open it in KLayout to see the
shapes.
