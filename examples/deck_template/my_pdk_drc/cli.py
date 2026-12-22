# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the deck on one layout and write a KLayout marker database.

Exit status: 0 = clean, 1 = violations found, 2 = the run failed (no verdict).
"""
import argparse
import contextlib
import json
import sys
import traceback
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import davinci
from davinci.report import report

from . import __version__
from .layers import read_layers
from .rule_decks import TABLES

DEFAULT_VALUES = Path(__file__).with_name("rules.json")


def parse_args(argv=None):
    """The command line."""
    parser = argparse.ArgumentParser(prog="my-pdk-drc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version",
                        version=f"my-pdk-drc {__version__} -- Davinci {davinci.__version__}")
    parser.add_argument("--path", required=True, help="the layout (GDSII or OASIS)")
    parser.add_argument("--run_dir", default="drc_out", help="output folder (default: %(default)s)")
    parser.add_argument("--topcell", help="needed only when the layout has several top cells")
    parser.add_argument("--table", action="append", choices=sorted(TABLES), help="run only this table (repeatable)")
    parser.add_argument("--drc_json", default=DEFAULT_VALUES, help="another file of rule values")
    parser.add_argument("--max_threads", type=int, help="limit the CPU threads")
    return parser.parse_args(argv)


def run_deck(args, out):
    """Run the selected tables and write the report to out."""
    if args.max_threads:
        davinci.settings.max_threads = args.max_threads
    values = json.loads(Path(args.drc_json).read_text(encoding="utf-8"))
    layout = davinci.Layout(args.path, top_cell=args.topcell)
    rep = report(str(out), layout, "My PDK DRC")
    layers = read_layers(layout)
    for name in args.table or TABLES:
        TABLES[name].run(layers, values)
    rep.save()


def count_markers(path):
    """Read a report back: {rule: number of markers}, with 0 for a clean rule."""
    root = ET.parse(path).getroot()
    counts = Counter({c.findtext("name").strip("'"): 0 for c in root.find("categories")})
    counts.update(item.findtext("category").strip("'") for item in root.iter("item"))
    return counts


def main(argv=None):
    """Run the deck, print a summary and return the exit status."""
    args = parse_args(argv)
    out = Path(args.run_dir) / f"{Path(args.path).stem}.lyrdb"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)  # an old report must never look like this run's
        run_deck(args, out)
        counts = count_markers(out)
    except Exception:
        traceback.print_exc()
        with contextlib.suppress(OSError):
            out.unlink()
        print("DRC FAILED: no verdict", file=sys.stderr)
        return 2
    for rule, count in counts.items():
        print(f"{rule:<10} {count}")
    print(f"{'VIOLATIONS' if counts.total() else 'CLEAN'}: {out}")
    return 1 if counts.total() else 0


if __name__ == "__main__":
    sys.exit(main())
