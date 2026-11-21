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
"""THE CODE RULES, checked over the engine's own source.

Read with ``ast`` -- nothing is imported and nothing runs:

* per FUNCTION in ``python/davinci``, nested functions included under their
  qualified name (``outer.inner``):

  - at most 40 lines of CODE. Blank lines, comment-only lines and docstring
    statements -- the function's own and those of functions nested in it --
    are not code: the rule is about how much a reader holds at once, not
    how far they scroll;
  - control flow nested at most 4 deep. Only ``if`` / ``for`` / ``while`` /
    ``with`` / ``try`` / ``match`` count, the body is depth 0, and a nested
    ``def`` starts again because it is checked as a function of its own;
  - a NumPy-style docstring: at least one underlined section header
    (``Parameters`` over ``----------``). Four functions are recorded
    exceptions, named in ``RECORDED_EXCEPTIONS``; any other function
    without one fails;

* per FILE in ``python/davinci`` and ``testing``:

  - the GPL-3.0 header, within the first 25 lines. A header is a HEADER --
    the phrase halfway down a module is a discussion, not a declaration;
  - at most 3,500 lines. Past that nobody reads the whole module before
    changing part of it.

Each rule is paired with a test that hands its checker source written to
break it, so a checker that stopped seeing violations fails here instead
of passing everything.
"""

import ast
import functools
import os
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PKG = os.path.join(ROOT, "python", "davinci")
TREES = (PKG, os.path.join(ROOT, "testing"))

MAX_CODE_LINES = 40
MAX_DEPTH = 4
MAX_FILE_LINES = 3500
LICENCE_MARK = "GNU General Public License"
HEADER_LINES = 25

# The functions allowed to go without a NumPy docstring, by file and
# qualified name. The list may shrink and may not grow.
RECORDED_EXCEPTIONS = {
    ("compute/common.py", "_idle_cores.sample"),
    ("compute/unioncut.py", "_Stuck.__init__"),
    ("compute/wideint.py", "_checked_factors"),
    ("compute/wideint.py", "_from_int64"),
}

# Control-flow statements. A `def` is not one of these: it restarts the
# count and is checked on its own. `Match` and `TryStar` are newer than the
# oldest interpreter the package declares, so they are looked up by name.
BLOCKS = tuple(getattr(ast, name) for name in
               ("If", "For", "AsyncFor", "While", "With", "AsyncWith", "Try",
                "TryStar", "Match") if hasattr(ast, name))
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _docstring_of(fn):
    """The docstring statement of a function, or None."""
    body = fn.body
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[0]
    return None


def _code_lines(fn, src_lines):
    """Lines of real code in a function body.

    Parameters
    ----------
    fn : ast.FunctionDef or ast.AsyncFunctionDef
        The function to measure.
    src_lines : list of str
        The module source, split into lines.

    Returns
    -------
    int
        Lines in the body that are neither blank, comment-only, nor part
        of a docstring statement -- its own, or one of a nested function.
    """
    body = fn.body[1:] if _docstring_of(fn) is not None else fn.body
    if not body:
        return 0
    skip = set()
    for sub in ast.walk(fn):
        doc = _docstring_of(sub) if isinstance(sub, FUNCS) and sub is not fn \
            else None
        if doc is not None:
            skip.update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    lo, hi = body[0].lineno, body[-1].end_lineno or body[-1].lineno
    return sum(1 for i in range(lo, hi + 1)
               if i not in skip and src_lines[i - 1].strip()
               and not src_lines[i - 1].strip().startswith("#"))


def _depth(node, level=0):
    """The deepest control-flow nesting under a node, stopping at a ``def``."""
    worst = level
    for child in ast.iter_child_nodes(node):
        if isinstance(child, FUNCS):
            continue
        step = 1 if isinstance(child, BLOCKS) else 0
        worst = max(worst, _depth(child, level + step))
    return worst


def _doc_style(fn):
    """``numpy``, ``plain`` or ``none``.

    Parameters
    ----------
    fn : ast.FunctionDef or ast.AsyncFunctionDef
        The function to classify.

    Returns
    -------
    str
        ``numpy`` when the docstring has an underlined section header,
        ``plain`` when it has prose only, ``none`` when it is absent.
    """
    doc = ast.get_docstring(fn, clean=False)
    if not doc:
        return "none"
    lines = [ln.strip() for ln in doc.splitlines()]
    for head, rule in zip(lines, lines[1:]):
        if head and rule and set(rule) == {"-"} and len(rule) >= len(head):
            return "numpy"
    return "plain"


def _functions_in(src, rel):
    """One record per function defined in a module's source.

    Parameters
    ----------
    src : str
        The module source.
    rel : str
        The path to report it under.

    Returns
    -------
    list of dict
        ``file``, ``qual``, ``line``, ``loc``, ``depth`` and ``doc`` per
        function, nested functions included under their qualified name.
    """
    src_lines = src.splitlines()
    out = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, FUNCS):
                qual = f"{prefix}{child.name}"
                out.append({"file": rel, "qual": qual, "line": child.lineno,
                            "loc": _code_lines(child, src_lines),
                            "depth": _depth(child), "doc": _doc_style(child)})
                visit(child, qual + ".")
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            else:
                visit(child, prefix)

    visit(ast.parse(src), "")
    return out


def _python_files(tree):
    """Every ``.py`` file under one tree, caches and build trees excluded."""
    out = []
    for root, dirs, files in os.walk(tree):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "build")]
        out += [os.path.join(root, f) for f in files if f.endswith(".py")]
    return sorted(out)


@functools.lru_cache(maxsize=None)
def _package_functions():
    """Every function record in the package, read once per process."""
    recs = []
    for path in _python_files(PKG):
        with open(path, encoding="utf-8") as fh:
            recs += _functions_in(fh.read(), os.path.relpath(path, PKG))
    return tuple(recs)


def _file_problems(lines, rel):
    """What one file breaks of the two per-file rules.

    Parameters
    ----------
    lines : list of str
        The file, split into lines.
    rel : str
        The path to report it under.

    Returns
    -------
    list of str
        One line per broken rule; empty when both hold.
    """
    bad = []
    if LICENCE_MARK not in "\n".join(lines[:HEADER_LINES]):
        bad.append(f"no GPL header in the first {HEADER_LINES} lines: {rel}")
    if len(lines) > MAX_FILE_LINES:
        bad.append(f"{len(lines)} lines (max {MAX_FILE_LINES}): {rel}")
    return bad


@functools.lru_cache(maxsize=None)
def _covered_files():
    """Every file the per-file rules cover, as ``(rel, lines)``."""
    out = []
    for tree in TREES:
        for path in _python_files(tree):
            with open(path, encoding="utf-8") as fh:
                out.append((os.path.relpath(path, ROOT),
                            tuple(fh.read().splitlines())))
    return tuple(out)


def _where(rec):
    """``file:line qualname`` for a failure message."""
    return f"{rec['file']}:{rec['line']} {rec['qual']}"


# -- the engine's source ------------------------------------------------------


def test_the_package_and_the_tests_are_both_read():
    """An empty walk would pass every rule below."""
    assert len(_package_functions()) >= 1000
    rels = [rel for rel, _ in _covered_files()]
    assert any(r.startswith("python") for r in rels)
    assert any(r.startswith("testing") for r in rels)


def test_no_function_is_longer_than_40_code_lines():
    """A long function is the one nobody reads whole before changing it."""
    over = [f"{_where(r)} ({r['loc']} code lines)"
            for r in _package_functions() if r["loc"] > MAX_CODE_LINES]
    assert over == []


def test_no_function_nests_control_flow_deeper_than_4():
    """Past four levels the reader is tracking state, not logic."""
    over = [f"{_where(r)} (depth {r['depth']})"
            for r in _package_functions() if r["depth"] > MAX_DEPTH]
    assert over == []


def test_every_function_has_a_numpy_docstring():
    """Apart from the recorded exceptions, which may only shrink."""
    missing = [f"{_where(r)} ({r['doc']})" for r in _package_functions()
               if r["doc"] != "numpy"
               and (r["file"], r["qual"]) not in RECORDED_EXCEPTIONS]
    assert missing == []


def test_every_file_carries_the_gpl_header_and_fits_the_length():
    """The two per-file rules, over the package and the test tree."""
    bad = [line for rel, lines in _covered_files()
           for line in _file_problems(list(lines), rel)]
    assert bad == []


# -- the checkers can fail --------------------------------------------------


def _one(src):
    """The record of the single function in ``src``."""
    recs = _functions_in(textwrap.dedent(src), "planted.py")
    assert len(recs) == 1, recs
    return recs[0]


def test_the_length_rule_sees_a_41_line_function():
    """41 statements are 41 lines; comments and docstrings are not code."""
    body = "".join(f"    x{i} = {i}\n" for i in range(41))
    rec = _one('def f():\n    """Doc."""\n    # a comment\n\n' + body)
    assert rec["loc"] == 41


def test_a_nested_docstring_is_not_code_in_its_parent():
    """The parent is not charged for its closures' documentation."""
    rec = _functions_in(textwrap.dedent('''
        def outer():
            def inner():
                """Line one.

                Line three.
                """
                return 1
            return inner
        '''), "planted.py")[0]
    assert rec["qual"] == "outer" and rec["loc"] == 3


def test_the_depth_rule_sees_five_levels():
    """Five nested blocks are depth 5; a nested def starts again at 0."""
    rec = _one('''
        def f(xs):
            for a in xs:
                if a:
                    while a:
                        with open(a) as fh:
                            try:
                                fh.read()
                            except OSError:
                                pass
        ''')
    assert rec["depth"] == 5
    recs = _functions_in(textwrap.dedent('''
        def f(xs):
            for a in xs:
                def g():
                    if a:
                        return a
                return g
        '''), "planted.py")
    assert [(r["qual"], r["depth"]) for r in recs] == [("f", 1), ("f.g", 1)]


def test_the_docstring_rule_tells_numpy_from_plain_and_none():
    """Only an underlined section header makes a NumPy docstring."""
    numpy_doc = '''
        def f(x):
            """Do it.

            Parameters
            ----------
            x : int
                The input.
            """
        '''
    assert _one(numpy_doc)["doc"] == "numpy"
    assert _one('def f():\n    """Just prose."""\n')["doc"] == "plain"
    assert _one("def f():\n    return 1\n")["doc"] == "none"


def test_the_file_rules_see_a_missing_header_and_a_long_file():
    """A licence quoted below line 25 is not a header."""
    late = [""] * HEADER_LINES + [f"# {LICENCE_MARK}"]
    assert len(_file_problems(late, "late.py")) == 1
    long = [f"# {LICENCE_MARK}"] + [""] * MAX_FILE_LINES
    assert len(_file_problems(long, "long.py")) == 1
    good = [f"# {LICENCE_MARK}", "x = 1"]
    assert _file_problems(good, "good.py") == []


# Kept separate from the command-path inventory so independent ports can merge.
NPB_NATIVE_FUNCTIONS = {
    "_command_bodies/labels.py": ("label_boxes",),
    "_command_bodies/layer.py": ("_select_rows",),
    "_command_bodies/selects.py": ("_rows_receiver",),
    "_command_bodies/splitsel.py": ("_if_rows", "_if_attributed"),
    "_command_bodies/expressions.py": ("_eval",),
    "_cppcmds.py": ("windows", "_cpp_density"),
    "_cppparted.py": ("_cpp_density",),
    "_native_builders.py": ("drawn_edges",),
    "connectivity.py": ("_register_text",),
    "evaluate.py": ("selected_if", "split_if", "select_props", "map_props", "remove_props", "_predicate_rows"),
    "expressions.py": ("_eval",),
    "flatness.py": ("_flat_as_stored", "host_flatten_labels"),
    "_core.pyx": ("neighbour_checks",),
    "_port_p2.pxi": ("port_row_hole_loops",),
    "_port_p8.pxi": ("facade_numpy_take", "facade_invariant", "facade_point_boxes"),
    "_native_payloads.pxi": ("missing",),
}
NPB_COMPUTATION_CALLS = frozenset((
    "concatenate", "stack", "vstack", "hstack", "column_stack", "cumsum",
    "cumprod", "repeat", "tile", "arange", "bincount", "unique", "nonzero",
    "flatnonzero", "where", "lexsort", "argsort", "sort", "diff", "minimum",
    "maximum", "sum", "any", "all", "min", "max", "amin", "amax", "add.at",
    "minimum.at", "maximum.at", "searchsorted", "isin", "in1d", "meshgrid",
    "full", "full_like", "ones", "ones_like", "zeros", "zeros_like",
    "floor_divide", "true_divide", "fmod", "sign", "abs", "nan_to_num",
    "add", "subtract", "multiply", "divide", "power", "sqrt", "square",
    "reciprocal", "negative", "positive", "equal", "not_equal", "greater",
    "greater_equal", "less", "less_equal", "logical_and", "logical_or",
    "logical_not", "bitwise_and", "bitwise_or", "invert", "remainder", "mod",
    "floor", "ceil", "rint", "clip", "take", "compress", "count_nonzero",
    "reduce", "reduceat", "accumulate", "outer",
))
# Interface-only checks of user-supplied ragged sizes: they validate tiling and
# nonnegative counts before taking native pointers. They do not build results.
NPB_INTERFACE_CALLS = {
    ("_port_p2.pxi", "port_row_hole_loops"): {"ca.sum", "ca.min"},
    # Zero-length arrays only allocate the historical empty public result dtype.
    ("_core.pyx", "neighbour_checks"): set(),
}


def _npb_computation_calls(source):
    """Find forbidden column calls, including aliases and scatter operations."""
    import re

    return re.findall(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(", source)


def _npb_function_source(source, name):
    """Extract a Python or Cython function without importing product modules."""
    import re

    found = re.search(r"^( *)def " + re.escape(name) + r"\(", source, re.M)
    assert found is not None, f"native function missing: {name}"
    start = found.start()
    following = source[found.end():]
    end = re.search(r"^ {0," + str(len(found[1])) + r"}(?:def |cdef |class |@)", following, re.M)
    return source[start:found.end() + end.start()] if end else source[start:]


def _npb_forbidden_calls(source, allowed=()):
    """Recognize computation calls while allowing native and scalar helpers."""
    calls = _npb_computation_calls(source)
    return [call for call in calls if call not in allowed
            and (call.rsplit(".", 1)[-1] in NPB_COMPUTATION_CALLS
                 or ".".join(call.split(".")[-2:]) in NPB_COMPUTATION_CALLS)
            and not call.startswith(("_kernel.", "math."))]


def test_npb_array_computation_stays_native():
    """The converted API-only sites cannot regain array execution."""
    violations = []
    for relative, names in NPB_NATIVE_FUNCTIONS.items():
        with open(os.path.join(PKG, relative), encoding="utf-8") as stream:
            source = stream.read()
        for name in names:
            body = _npb_function_source(source, name)
            allowed = NPB_INTERFACE_CALLS.get((relative, name), ())
            violations.extend((relative, name, call)
                              for call in _npb_forbidden_calls(body, allowed))
    assert not violations, violations
    for relative in ("_command_bodies/density.py", "_command_bodies/expressions.py"):
        with open(os.path.join(PKG, relative), encoding="utf-8") as stream:
            assert "import numpy" not in stream.read()


def test_npb_guard_recognizes_calls_and_interface_exceptions():
    """Aliases, array methods and scatter calls cannot bypass the guard."""
    source = "alias.concatenate(x); np.add.at(a, b, c); x.sum(); ca.min()"
    assert _npb_forbidden_calls(source, {"ca.min"}) == [
        "alias.concatenate", "np.add.at", "x.sum"]
    assert not _npb_forbidden_calls("_kernel.facade_sequence(n); math.nextafter(x, math.inf)")


# These functions belong to the independent command-path port; that port owns
# their function guard. Keep this list distinct from NPB_NATIVE_FUNCTIONS.
NPB_OTHER_PORT_FUNCTIONS = {
    ("_cppbent.py", "_bent_placements"), ("_cppbent.py", "_array_members"),
    ("_cppcmds.py", "_host_rectilinear"), ("_cppcmds.py", "_host_deep_merged"),
    ("_cppcmds.py", "_cpp_selection"), ("_cppfilters.py", "_ring_boundary_edges"),
    ("_cpphier_polygons.py", "sizes"), ("_native_builders.py", "attributed_columns"),
    ("_port_p2_cmds.py", "_rows_near_subject"), ("_port_p5_cmds.py", "split_totals"),
    ("_port_p5_cmds.py", "fork_owner"), ("_port_p5_cmds.py", "attributed_rows"),
    ("connectivity.py", "_violating_metal"), ("connectivity.py", "_native_primary"),
    ("connectivity.py", "_native_totals"), ("cppnets.py", "_copies_record"),
    ("cppnets.py", "_rows_and_forks"), ("cppnets.py", "_relabelled"),
}
# Short interface allow-list: validation of a caller's row-index column and
# validation of a fixed-size scalar corner window. No output computation.
NPB_ARRAY_METHODS = frozenset(("sum", "any", "all", "min", "max", "argsort",
                               "sort", "cumsum", "searchsorted", "repeat", "nonzero"))
NPB_INTERFACE_REDUCTIONS = {
    ("_hostforms.py", "host_check_rings", "all"),
    ("_cpphier_polygons.py", "angle", "all"),
    # Coordinate-window and output-width admission before native pointer use.
    ("_command_bodies/labels.py", "_require_window", "min"),
    ("_command_bodies/labels.py", "_require_window", "max"),
    ("_cppchecks.py", "polygons", "min"), ("_cppchecks.py", "polygons", "max"),
}


def _npb_numpy_violations(source, relative):
    """Reject NumPy namespace computation anywhere in a Python module."""
    tree = ast.parse(source)
    parents = {child: parent for parent in ast.walk(tree)
               for child in ast.iter_child_nodes(parent)}
    aliases = {alias.asname or alias.name for node in ast.walk(tree)
               if isinstance(node, ast.Import) for alias in node.names
               if alias.name == "numpy"}
    direct = {alias.asname or alias.name: alias.name for node in ast.walk(tree)
              if isinstance(node, ast.ImportFrom) and node.module == "numpy"
              for alias in node.names}
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        parts = name.split(".")
        operation = (".".join(parts[1:]) if parts[0] in aliases else direct.get(name))
        if operation is None and isinstance(node.func, ast.Attribute) and parts[-1] in NPB_ARRAY_METHODS:
            operation = parts[-1]
        if operation not in NPB_COMPUTATION_CALLS:
            continue
        parent = node
        while parent in parents and not isinstance(parent, FUNCS):
            parent = parents[parent]
        function = getattr(parent, "name", "<module>")
        if (relative, function) in NPB_OTHER_PORT_FUNCTIONS:
            continue
        if (relative, function, operation) in NPB_INTERFACE_REDUCTIONS:
            continue
        shape = node.args[0] if node.args else None
        dimensions = shape.elts if isinstance(shape, (ast.Tuple, ast.List)) else [shape]
        if operation == "zeros" and any(isinstance(d, ast.Constant) and d.value == 0
                                        for d in dimensions):
            continue  # Empty output allocation at an array boundary.
        bad.append((relative, function, node.lineno, name))
    return bad


def test_npb_no_new_numpy_computation_in_python_modules():
    """New helpers cannot hide computation outside the named port sites."""
    violations = []
    for directory, _children, files in os.walk(PKG):
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(directory, name)
                with open(path, encoding="utf-8") as stream:
                    violations.extend(_npb_numpy_violations(
                        stream.read(), os.path.relpath(path, PKG)))
    assert not violations, violations


def test_npb_namespace_guard_resolves_import_aliases_and_empty_allocations():
    """Both NumPy import forms are checked; empty output allocation is allowed."""
    source = "import numpy as alias\nfrom numpy import concatenate as cat\n"
    source += "def prepare(x):\n return alias.repeat(x, 2), cat([x, x]), alias.zeros(0), x.sum()\n"
    assert [entry[-1] for entry in _npb_numpy_violations(source, "new.py")] == [
        "alias.repeat", "cat", "x.sum"]
