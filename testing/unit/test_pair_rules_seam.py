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
"""The pair rules of the C++ distance checks are reached through ONE seam.

``src/kernel/checks/pair_rules.hpp`` declares the two questions the
check pipeline asks of a single edge pair (``PairRules::find_marker``,
``shields_marker``); exactly one source file implements them, and it must
be replaceable by another implementation of that header without touching
anything else. That holds only while

* exactly one source defines the seam, and the build compiles it;
* that source includes no project header but the seam (it reads nothing
  else of the pipeline's);
* no other source of the distance checks includes it, or names anything
  it defines besides the seam -- a call that bypasses the seam (the
  pipeline calling one of its helpers directly) fails here.

The build refuses most bypasses on its own (the implementation's helpers
have internal linkage); this module also refuses the ones a forward
declaration or a shared header would let through. It reads the sources
only: nothing is built or run.
"""

import os
import re

import pytest

# Reads source files: the same answer on every device.
pytestmark = pytest.mark.host

ENGINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KERNEL = os.path.join(ENGINE, "src", "kernel")
SEAM = "checks/pair_rules.hpp"

#: The sources of the distance checks: everything that could reach the pair
#: rules other than through the seam.
SCOPE_DIRS = ("checks",)
SCOPE_FILES = ("bridge/distance.cpp", "bridge/distance.hpp")

_KEYWORDS = frozenset(("if", "for", "while", "switch", "return", "catch",
                       "sizeof", "alignof", "decltype", "static_assert"))

# A function definition: a name, its parenthesised parameters (one level of
# nested parentheses), optional qualifiers, then the opening brace.
_DEFINITION = re.compile(
    r"\b(\w+)\s*\((?:[^;{}()]|\([^;{}()]*\))*\)\s*(?:const\s*)?"
    r"(?:noexcept\s*)?(?::[^;{}]*)?\{")
_TYPE = re.compile(r"\b(?:struct|class|enum(?:\s+class)?)\s+(\w+)\s*[:{]")
_CONSTANT = re.compile(r"\bconstexpr\s+[\w:]+\s+(\w+)\s*=")
_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


def _read(path):
    """The text of a source file."""
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _code(text):
    """The text with comments and string literals blanked.

    Parameters
    ----------
    text : str
        C++ source.

    Returns
    -------
    str
        What the compiler reads as names: a word in a comment ("rounded")
        is no call.
    """
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


def _scope():
    """Every distance-check source, as paths relative to ``src/kernel/``.

    Returns
    -------
    list of str
        Sorted, so the parametrised ids are stable.
    """
    found = [os.path.join(d, name)
             for d in SCOPE_DIRS                                  # loop-ok: fixed
             for name in os.listdir(os.path.join(KERNEL, d))
             if name.endswith((".cpp", ".hpp"))]
    return sorted(found + list(SCOPE_FILES))


def _defined_names(code):
    """The functions, types and constants a source defines.

    Parameters
    ----------
    code : str
        Source with comments blanked (:func:`_code`).

    Returns
    -------
    set of str
        Unqualified names; ``A::f`` contributes ``f``.
    """
    names = {m.group(1) for m in _DEFINITION.finditer(code)}
    names |= {m.group(1) for m in _TYPE.finditer(code)}
    names |= {m.group(1) for m in _CONSTANT.finditer(code)}
    return names - _KEYWORDS


def _implementations():
    """The sources that define the seam's pair test.

    Returns
    -------
    list of str
        Paths relative to ``src/kernel/``.
    """
    return [rel for rel in _scope()
            if rel.endswith(".cpp")
            and re.search(r"\bPairRules::find_marker\s*\(", _code(_read(os.path.join(KERNEL, rel))))]


@pytest.fixture(scope="module")
def implementation():
    """The one source implementing the seam (relative to ``src/kernel/``)."""
    found = _implementations()
    assert len(found) == 1, f"the seam must have exactly one implementation, found {found}"
    return found[0]


@pytest.fixture(scope="module")
def private_names(implementation):
    """What the implementation defines that is neither the seam nor defined elsewhere.

    Returns
    -------
    set of str
        The names no other source may use: a use is a call (or a type, a
        constant) reached around the seam.
    """
    seam_names = set(re.findall(r"\b\w+\b", _code(_read(os.path.join(KERNEL, SEAM)))))
    elsewhere = set()
    for rel in _scope():                                          # loop-ok: fixed
        if rel != implementation:
            elsewhere |= _defined_names(_code(_read(os.path.join(KERNEL, rel))))
    own = _defined_names(_code(_read(os.path.join(KERNEL, implementation))))
    return own - seam_names - elsewhere


class TestTheImplementation:
    """One file implements the seam, and it reads nothing else of ours."""

    def test_exactly_one_source_defines_the_seam(self, implementation):
        code = _code(_read(os.path.join(KERNEL, implementation)))
        assert re.search(r"\bshields_marker\s*\([^;]*\)\s*\{", code)
        assert re.search(r"\bPairRules::PairRules\s*\(", code)

    def test_the_build_compiles_it(self, implementation):
        setup = _read(os.path.join(ENGINE, "python", "setup.py"))
        assert '"' + implementation + '"' in setup

    def test_it_includes_the_seam_and_nothing_else_of_ours(self, implementation):
        includes = _INCLUDE.findall(_read(os.path.join(KERNEL, implementation)))
        assert includes == [SEAM]

    def test_it_keeps_its_helpers_private(self, private_names):
        assert private_names, "the implementation defines helpers of its own"


@pytest.mark.parametrize("rel", _scope())
class TestNothingBypassesTheSeam:
    """No other distance-check source reaches the implementation directly."""

    def test_it_is_not_included(self, rel, implementation):
        if rel == implementation:
            return
        stem = os.path.splitext(os.path.basename(implementation))[0]
        includes = _INCLUDE.findall(_read(os.path.join(KERNEL, rel)))
        # the seam header itself may share the implementation's stem (pair_rules.hpp /
        # pair_rules.cpp): including the seam is what every caller is meant to do
        assert not [inc for inc in includes if inc.endswith(".cpp") or (stem in inc and inc != SEAM)]

    def test_none_of_its_names_is_used(self, rel, implementation, private_names):
        if rel == implementation:
            return
        used = set(re.findall(r"\b\w+\b", _code(_read(os.path.join(KERNEL, rel)))))
        assert not used & private_names, (
            f"{rel} uses the pair rules' implementation around the seam: "
            f"{sorted(used & private_names)}")
