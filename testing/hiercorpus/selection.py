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
"""Collect a bounded CI cross and opt into the exhaustive small-input matrix."""

import pytest

# Shared deep cells, nested arrays, and nonrectangular shapes with holes.
CI_FAMILIES = ("deep", "arrays", "holes")
CI_COMMANDS = ("flatten", "merged", "to_edges", "width", "__and__")
CI_CONNECTIVITY = ("connect", "antenna_check", "evaluate_nets")


def pytest_addoption(parser):
    """Keep exhaustive coverage and large generated layouts as separate opt-ins."""
    group = parser.getgroup("davinci")
    group.addoption("--hier-corpus", choices=("ci", "full"), default="ci",
                    help="hierarchy corpus: CI cross (default) or full small-input matrix")
    group.addoption("--hier-corpus-large", action="store_true", default=False,
                    help="with --hier-corpus=full, also collect large projection fixtures")


def pytest_configure(config):
    """An exhaustive command matrix does not itself authorize large layouts."""
    if config.getoption("--hier-corpus-large") and config.getoption("--hier-corpus") != "full":
        raise pytest.UsageError("--hier-corpus-large requires --hier-corpus=full")


def ci_case(family, command=None, variant=None):
    """Every command on three families, plus five commands on every family.

    Structural tests and independent connectivity references run on all families.
    Connectivity variants use the same three representative families and a
    three-command cross on the remaining families.
    """
    if family in CI_FAMILIES:
        return True
    if command is not None:
        return command in CI_COMMANDS
    if variant is not None:
        return variant in CI_CONNECTIVITY
    return True


def _selected(item, full, large):
    """Only the corpus's own test files participate in this selection."""
    if not item.path.name.startswith("test_hier_equiv_"):
        return True
    if item.originalname == "test_large_projection":
        return large
    if full:
        return True
    params = getattr(getattr(item, "callspec", None), "params", {})
    command = params.get("command")
    return ci_case(params.get("corpus"), getattr(command, "name", None), params.get("variant"))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Deselect before route splitting, so route reports describe the same cross."""
    full = config.getoption("--hier-corpus") == "full"
    large = config.getoption("--hier-corpus-large")
    keep, drop = [], []
    for item in items:
        (keep if _selected(item, full, large) else drop).append(item)
    if drop:
        items[:] = keep
        config.hook.pytest_deselected(items=drop)
