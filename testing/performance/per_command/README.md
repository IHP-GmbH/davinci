# `per_command/` — what a command costs

The correctness suite (`testing/unit/`) runs on purpose-built fixtures a few
hundred polygons wide. That is the right size for proving an answer and a
useless size for proving a cost — a fixture that fits in cache exercises none of
the memory behaviour that decides whether a command is usable on a real design.
So the two are kept apart: correctness there, cost here.

## What is shipped

```
per_command/
    flat/                 78 generated-input cost-test modules (test_flatcmd_*.py),
                          their shared holders, and two deck templates
        dv_template.py.j2   Jinja templates: rendered with one row of the list of
        kl_template.drc.j2  distinct KLayout deck commands into a single-case
                            quick deck per engine
    IHP/  GF/             documentation only: the production subjects and layers
    deep/IHP/  deep/GF/   documentation only: the same, for hierarchical runs
```

The IHP and GF folders contain documentation only. No per-command
production-layout deck pairs or `results.json` files are included. Run the cost
tests with

```bash
pytest testing/performance/per_command/flat --performance
```

## Production subjects

| | source deck | subject |
|---|---|---|
| IHP SG13G2 | `davinci_IHP_PDK/rule_decks/` | `basilisk.gds` from the `TO_May2024` drop |
| GF180MCU | `davinci_gf180/rule_decks/` | one of the 40 MPW-0 `caravel_*` designs |

Pick benchmark layers from the committed read-evaluation CSVs
(`testing/performance/klayout_read_evaluation/`), naming the exact source
variant: not the largest layer and not the smallest. Run both engines in deep
(hierarchical) mode — comparing Davinci's deep path against KLayout's flat path
would not be a comparison.

## Measuring a command

Establish correctness on the subject **before** trusting any timing: the two
engines must agree on the rule and the layer, compared through the report
database (`not_interacting` for a distance check's markers, an A/B `not` for
geometry). A fast wrong answer is not a result. Then record the command, the
input, the engine revision, the wall time and the peak memory of each engine.
No fixed number of optimisation iterations and no speed target is imposed by
these shipped tests.
