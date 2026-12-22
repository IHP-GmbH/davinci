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
"""Sphinx configuration for the davinci documentation.

Prefer an in-place build with both extensions for this interpreter. Otherwise
use the built package on the import path and check its identity before autodoc.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import distributions
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_DIR = DOCS_DIR.parent
NATIVE_MODULES = ("_core", "_kernel")


def _has_built_extensions(package_dir: Path) -> bool:
    """Whether ``package_dir`` is a davinci package with both native extensions."""
    return (package_dir / "__init__.py").is_file() and all(
        any((package_dir / (name + suffix)).is_file() for suffix in EXTENSION_SUFFIXES)
        for name in NATIVE_MODULES)


def _prefer_built_package() -> None:
    """Order ``sys.path`` so ``import davinci`` finds a complete package."""
    source = REPO_DIR / "python"
    if _has_built_extensions(source / "davinci"):
        sys.path.insert(0, str(source))
        return
    # Demote trees missing a compatible extension behind complete packages.
    demoted = [p for p in sys.path
               if (Path(p or ".") / "davinci" / "__init__.py").is_file()
               and not _has_built_extensions(Path(p or ".") / "davinci")]
    for entry in demoted:
        sys.path.remove(entry)
    sys.path.extend(demoted)


# -- Project -----------------------------------------------------------------

project = "Davinci"
author = "Davinci Authors"
copyright = "2026, Davinci Authors"


def _engine_version() -> str:
    """The version written in ``python/davinci/_version.py``, read as text.

    Read from the checkout rather than imported, so the site always states
    the version of the source it documents, whichever package autodoc found.
    """
    text = (REPO_DIR / "python" / "davinci" / "_version.py").read_text(
        encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', text, re.M)
    if match is None:
        raise RuntimeError("python/davinci/_version.py holds no __version__")
    return match.group(1)


def _installed_revision(package_dir):
    """Read PEP 610 VCS provenance from the selected installation, when present."""
    for dist in distributions(name="davinci", path=[str(package_dir.parent)]):
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            return json.loads(direct_url).get("vcs_info", {}).get("commit_id")
    return None


def _check_build(expected):
    """Report the autodoc inputs and reject mismatches before Sphinx loads them."""
    checkout = f"checkout {expected} at {REPO_DIR}"
    spec = importlib.util.find_spec("davinci")
    if spec is None or not spec.origin:
        raise RuntimeError(f"{checkout}: install davinci or build both extensions in place")
    try:
        package = importlib.import_module("davinci")
    except ImportError as exc:
        raise RuntimeError(f"{checkout}: cannot import davinci from {spec.origin}: {exc}") from exc

    package_path = Path(package.__file__).resolve()
    actual = getattr(package, "__version__", "unknown")
    details = [checkout, f"davinci {actual} at {package_path}"]
    problems = []
    if actual != expected:
        problems.append("package version differs")
    for name in NATIVE_MODULES:
        try:
            module = importlib.import_module("davinci." + name)
        except ImportError as exc:
            raise RuntimeError(f"{'; '.join(details)}: cannot import davinci.{name}: {exc}") from exc
        path = Path(module.__file__).resolve()
        details.append(f"davinci.{name} at {path}")
        if path.parent != package_path.parent or not path.name.endswith(tuple(EXTENSION_SUFFIXES)):
            problems.append(f"{name} must be a compiled extension in {package_path.parent}")

    revision = _installed_revision(package_path.parent)
    details.append(f"installed source revision: {revision or 'unrecorded'}")
    if revision:
        try:
            head = subprocess.check_output(
                ["git", "-C", str(REPO_DIR), "rev-parse", "--verify", "HEAD"],
                text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            head = None
        details.append(f"checkout revision: {head or 'unavailable'}")
        if revision != head:
            problems.append("installed source revision does not match checkout HEAD")

    summary = "\n  ".join(details + problems)
    if problems:
        override = "DAVINCI_DOCS_ALLOW_BUILD_MISMATCH=1"
        if os.environ.get("DAVINCI_DOCS_ALLOW_BUILD_MISMATCH") != "1":
            raise RuntimeError(f"Davinci docs build mismatch:\n  {summary}\nFor a preview set {override}")
        print(f"WARNING: DAVINCI DOCS BUILD MISMATCH ({override})\n  {summary}", file=sys.stderr)
    else:
        print(f"Davinci autodoc build:\n  {summary}")


_prefer_built_package()
release = _engine_version()
_check_build(release)
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "myst_parser",
    "sphinx.ext.extlinks",
]

# Links from the site to files of the repository outside the docs tree: :repo:`path` or :repo:`title <path>`.
# Each copy of the repository names its own home here.
repository_url = "https://github.com/IHP-GmbH/davinci"
extlinks = {"repo": (repository_url + "/blob/main/%s", "%s")}

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    # The Markdown guides live beside the site and are not site sources.
    "BUILDING.md",
    "INSTALLING.md",
    "KNOWN_DIFFERENCES.md",
    "NEW_DECK.md",
    "RESULTS.md",
    "SYNTAX.md",
    "TOOLS.md",
    "USAGE.md",
]
source_suffix = {
    ".rst": "restructuredtext",
}
root_doc = "index"
language = "en"
todo_include_todos = True

# -- Autodoc and napoleon -----------------------------------------------------

# Members are listed explicitly by every directive that wants them; a
# default of ``members`` would pull the eleven Layer mixins' methods in
# twice (once under the mixin, once under Layer).
autosummary_generate = False
autodoc_default_options = {}
# A class's constructor parameters are documented on its ``__init__``
# (``Layout(path, top_cell=None)``, ``Box``, ``ScaledInteger``, ...); "both"
# renders that docstring under the class's own, so they reach the page.
autoclass_content = "both"
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True
# Napoleon converts the type words of every field into cross references.
# The informal words the docstrings use are mapped onto glossary terms so
# the strict build resolves them; the library classes are documented as
# stubs in api/external.rst so they link to their own manuals.
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "array": ":term:`array`",
    "array-like": ":term:`array-like`",
    "array_like": ":term:`array-like`",
    "sequence": ":term:`sequence`",
    "callable": ":term:`callable`",
    "Layer": "~davinci.Layer",
    "Layout": "~davinci.Layout",
    "Report": "~davinci.Report",
    "Box": "~davinci.Box",
    "ScaledInteger": "~davinci.ScaledInteger",
    "Connectivity": "~davinci.Connectivity",
    "Cells": "~davinci.Cells",
    "PolygonArray": "~davinci.PolygonArray",
    "EdgeArray": "~davinci.EdgeArray",
    "EdgePairArray": "~davinci.EdgePairArray",
    "TextArray": "~davinci.TextArray",
    "BBoxArray": "~davinci.arrays.BBoxArray",
    "InteractionArray": "~davinci.arrays.InteractionArray",
    "LatticeInteractionArray": "~davinci.arrays.LatticeInteractionArray",
    "Bounds": "~davinci.drcexpr.Bounds",
    "CheckExpr": "~davinci.drcexpr.CheckExpr",
    "LengthExpr": "~davinci.drcexpr.LengthExpr",
    "Metric": "~davinci.checks.Metric",
    "Flag": "~davinci.checks.Flag",
    "AngleLimit": "~davinci.checks.AngleLimit",
    "ProjectionLimits": "~davinci.checks.ProjectionLimits",
    "RectFilter": "~davinci.checks.RectFilter",
    "PropertyConstraint": "~davinci.checks.PropertyConstraint",
    "AreaAndPerimeter": "~davinci.connectivity.AreaAndPerimeter",
    "TileSize": "~davinci.density.TileSize",
    "TileStep": "~davinci.density.TileStep",
    "TileOrigin": "~davinci.density.TileOrigin",
    "TileCount": "~davinci.density.TileCount",
    "TileBoundary": "~davinci.density.TileBoundary",
    "DensityPadding": "~davinci.density.DensityPadding",
    "OutputMode": "~davinci.selects.OutputMode",
}

# -- Strictness ---------------------------------------------------------------

nitpicky = True
# Internal pointers inside docstrings that name private or module-level
# implementation detail. They are kept as plain text rather than
# documenting the internals they point at.
nitpick_ignore = [
    ("py:func", "coord_width"),
    ("py:attr", "davinci.results.Box.empty"),
    # Type words of constructor docstrings, rendered since
    # autoclass_content is "both": the standard library's fractions.Fraction
    # and the informal "iterable".
    ("py:class", "Fraction"),
    ("py:class", "iterable"),
    # Named by a released section of the changelog, which stays as it was
    # released; the setting no longer exists.
    ("py:attr", "davinci.Settings.compute"),
]
nitpick_ignore_regex = [
    # Kernels, hierarchy machinery and the writer are implementation.
    ("py:(func|meth|mod|class|attr|exc|data)",
     r"davinci\.(_hostforms|_native_builders|writer|flatness|layout)(\..*)?"),
    # Private helpers named as pointers inside a public docstring.
    ("py:(func|meth)", r"_[A-Za-z0-9_]+"),
]

# The strict build runs without network access, so no external inventory
# is fetched; the library types that appear in signatures are documented
# as linked stubs in api/external.rst instead.
intersphinx_mapping = {}
intersphinx_timeout = 2

# -- Doctest ------------------------------------------------------------------
#
# Sphinx runs doctest and testcode blocks. Unit tests also classify the
# ordinary Python blocks in the README, usage guide, tutorials and guides
# and execute or compile them as appropriate.
# The doctest blocks open ``demo.gds`` / ``demo.oas`` (and the guide's ``flat.gds`` /
# ``merge.gds``) from the working directory, so the doctest build is started
# from a directory holding those fixtures; they are not part of this
# repository -- ``docs/fixtures/make_doc_fixtures.py <dir>`` writes all four.
# The HTML build (``-W -n``) needs none of them.

doctest_global_setup = """
import davinci
from davinci.report import report
"""
doctest_default_flags = (__import__("doctest").ELLIPSIS
                         | __import__("doctest").NORMALIZE_WHITESPACE
                         | __import__("doctest").IGNORE_EXCEPTION_DETAIL
                         | __import__("doctest").DONT_ACCEPT_TRUE_FOR_1)

# -- HTML ---------------------------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
    "titles_only": False,
}
html_last_updated_fmt = "%Y-%m-%d"

# -- Documentation-only docstring repairs -------------------------------------
#
# The engine source is not edited from here. Two things are repaired at
# render time instead:
#
# * The module-level option markers (``whole_edges``, ``width``,
#   ``diamond_limit``, ...) are INSTANCES, so autodoc would render each
#   one with its class's docstring -- seven identical copies of Flag's,
#   and ``str``'s for the corner modes. Each gets its own sentence here,
#   and its class is documented once in api/options.rst.
# * ``Report``'s docstring starts with an indented example that is not
#   introduced by ``::``; the marker is added so it renders as code.
#
# The hook runs BEFORE napoleon (priority 400 against napoleon's 500),
# so the replacement text is what napoleon parses.

_DATA_DOCS = {
    # -- the process-wide settings instance
    "davinci.settings":
        "The process-wide :class:`~davinci.Settings` instance. Assign to "
        "its attributes to configure a run. Environment variables "
        "(``DAVINCI_DEVICE`` and the others the "
        "settings guide lists) set defaults only, and an assignment wins.",
    # -- corner modes of sized()
    "davinci.diamond_limit":
        "Corner mode of :meth:`~davinci.Layer.sized` whose cap bends 0 "
        "degrees, so an opened corner is cut flat (a grown box becomes a "
        "diamond-cornered shape).",
    "davinci.octagon_limit":
        "Corner mode of :meth:`~davinci.Layer.sized` whose cap bends 45 "
        "degrees (a grown box becomes an octagon).",
    "davinci.square_limit":
        "Corner mode of :meth:`~davinci.Layer.sized` whose cap bends 90 "
        "degrees, so a right angle stays a right angle. **The default.**",
    "davinci.acute_limit":
        "Corner mode of :meth:`~davinci.Layer.sized` whose cap bends 135 "
        "degrees, so only very sharp miters are cut.",
    "davinci.no_limit":
        "Corner mode of :meth:`~davinci.Layer.sized` with an unlimited "
        "miter -- every opened corner lands on its miter point.",
    # -- angle families of with_angle()
    "davinci.ortho":
        "Angle family for :meth:`~davinci.Layer.with_angle` on an edge "
        "layer -- keeps the horizontal and vertical edges.",
    "davinci.diagonal":
        "Angle family for :meth:`~davinci.Layer.with_angle` on an edge "
        "layer -- keeps the orthogonal edges and the 45-degree ones.",
    "davinci.diagonal_only":
        "Angle family for :meth:`~davinci.Layer.with_angle` on an edge "
        "layer -- keeps the 45-degree edges only.",
    "davinci.absolute":
        "Modifier for :meth:`~davinci.Layer.with_angle` on an edge layer "
        "-- compare the magnitude of the angle, so ``with_angle(45, "
        "absolute)`` keeps both diagonals.",
    "davinci.both":
        "Connective for :meth:`~davinci.Layer.with_length` on an edge-pair "
        "layer -- keep a pair only when **both** of its edges pass the "
        "window (the default keeps a pair when either does).",
    # -- metrics
    "davinci.euclidian":
        "The straight-line distance metric, the default of every check. "
        "This is the reference's spelling; :data:`~davinci.euclidean` is "
        "the same object.",
    "davinci.euclidean":
        "The correctly spelled alias of :data:`~davinci.euclidian`.",
    "davinci.square":
        "The square search region can include diagonal neighbours beyond "
        "the Euclidean radius. At an axis-aligned corner, offsets of one "
        "unit in both directions give a square distance of one unit.",
    "davinci.projection":
        "The projection metric -- only the distance between the parts of "
        "two edges that project onto each other is measured.",
    "davinci.projecting":
        "The comparable projection-limit marker (``projecting >= 0.3``, "
        "``0.5 <= projecting < 2.0``) -- the reference's other spelling of "
        ":func:`~davinci.projection_limits`.",
    # -- bare option flags
    "davinci.whole_edges":
        "Report the whole participating edges rather than the parts "
        "inside the rule distance.",
    "davinci.shielded":
        "Let intervening material hide a pair of edges from a check. "
        "**The default**; :data:`~davinci.transparent` turns it off.",
    "davinci.transparent":
        "Measure through intervening material -- no shielding.",
    "davinci.without_touching_corners":
        "Drop the pairs whose edges meet only at a corner.",
    "davinci.without_touching_edges":
        "Drop the pairs whose edges share an edge (touch along a line).",
    "davinci.negative":
        "Return the complement of a check -- where the rule is satisfied "
        "rather than where it is violated. Polygon receivers only, as in "
        "the reference; it does not combine with a property constraint.",
    "davinci.foreign":
        "The other layer of :meth:`~davinci.Layer.separation` (and "
        ":meth:`~davinci.Layer.sep`): measure each polygon of the receiver "
        "against every **other** polygon, never against its own edges. "
        "Every other two-layer check refuses it with a ``TypeError``.",
    # -- property constraints
    "davinci.props_eq":
        "Check only the pairs whose two shapes carry the **same** property "
        "(net). The receiver must carry nets; see "
        ":meth:`~davinci.Connectivity.nets`.",
    "davinci.props_ne":
        "Check only the pairs whose two shapes carry **different** "
        "properties (nets). The receiver must carry nets.",
    "davinci.props_copy":
        "Copy the subject polygon's property (its net id) onto every "
        "marker the check produces. Combine with ``+``: ``props_eq + "
        "props_copy``.",
    # -- rectangle error filter
    "davinci.one_side_allowed":
        "Rectangle error filter -- waive a box's markers when they sit on "
        "one side only.",
    "davinci.two_sides_allowed":
        "Rectangle error filter -- waive a box's markers when they sit on "
        "any two sides.",
    "davinci.two_connected_sides_allowed":
        "Rectangle error filter -- waive a box's markers when they sit on "
        "two adjacent sides (a corner).",
    "davinci.two_opposite_sides_allowed":
        "Rectangle error filter -- waive a box's markers when they sit on "
        "two opposite sides.",
    "davinci.three_sides_allowed":
        "Rectangle error filter -- waive a box's markers when they sit on "
        "three sides.",
    "davinci.four_sides_allowed":
        "Rectangle error filter -- waive a box's markers when they sit on "
        "all four sides.",
    # -- check expressions for drc()
    "davinci.width":
        "The width check as an expression for :meth:`~davinci.Layer.drc` "
        "-- ``layer.drc(davinci.width < 0.23)``.",
    "davinci.space":
        "The space check as an expression for :meth:`~davinci.Layer.drc` "
        "-- ``layer.drc(davinci.space > 0.1)``.",
    "davinci.isolated":
        "The isolated check (space between different polygons) as an "
        "expression for :meth:`~davinci.Layer.drc`.",
    "davinci.separation":
        "The two-layer separation check as an expression for "
        ":meth:`~davinci.Layer.drc` -- ``davinci.separation(other) < d``.",
    "davinci.sep":
        "The reference's short spelling of :data:`~davinci.separation`.",
    "davinci.overlap":
        "The two-layer overlap check as an expression for "
        ":meth:`~davinci.Layer.drc`.",
    "davinci.enclosing":
        "The enclosing check (this layer around the other) as an "
        "expression for :meth:`~davinci.Layer.drc`.",
    "davinci.enclosed":
        "The enclosed check (this layer inside the other) as an expression "
        "for :meth:`~davinci.Layer.drc`.",
    "davinci.length":
        "The edge-length filter as an expression for "
        ":meth:`~davinci.Layer.drc` -- ``layer.drc(davinci.length > 0.5)``. "
        "It is a filter, not a check.",
    # -- output modes and label matchers
    "davinci.as_boxes":
        "Output mode -- ask :meth:`~davinci.Layer.texts` or "
        ":meth:`~davinci.Layer.extent_refs` for a polygon layer of boxes. "
        "The default of ``extent_refs``.",
    "davinci.as_dots":
        "Output mode -- ask :meth:`~davinci.Layer.extent_refs` for an edge "
        "layer of degenerate (point) edges. :meth:`~davinci.Layer.texts` "
        "refuses it with ``NotImplementedError``: a label layer has no "
        "polygon owner to give the edges.",
    # -- density padding
    "davinci.padding_zero":
        "Density padding -- the part of a window outside the boundary "
        "counts as empty, so the window keeps its full denominator.",
    "davinci.padding_ignore":
        "Density padding -- the part of a window outside the boundary is "
        "left out of the denominator (the window is clipped).",
}


_PROSE_COLON = re.compile(r"^([^:`]+\s[^:`]+):\s+(\S.*)$")

# Cross references inside a docstring that point at names the reference
# does not document (module-internal helpers) or spell a public name
# relative to a module the reader never sees. Rewritten per object.
_TEXT_FIXES = {
    "davinci.run_setup": [
        (":func:`resolve_threads`", ":func:`davinci.host.resolve_threads`"),
    ],
    "davinci.host.run_setup": [
        (":func:`resolve_threads`", ":func:`davinci.host.resolve_threads`"),
    ],
    "davinci.drcexpr": [
        (":mod:`davinci.checks`", "``davinci.checks``"),
        (":func:`bounds_of`", "``bounds_of``"),
        (":func:`evaluate`", "``evaluate``"),
    ],
    "davinci.report.current": [
        (":func:`report`", ":func:`davinci.report`"),
    ],
    # ``|x-or-y|`` is an absolute value in the text, a substitution to RST.
    "davinci._core.Layout.max_abs_coord": [
        ("|x-or-y|", "``|x-or-y|``"),
    ],
}


def _repair_docstrings(_app, what, name, _obj, _options, lines):
    """Documentation-only repairs of what autodoc is about to render."""
    if what == "data" and name in _DATA_DOCS:
        lines[:] = [_DATA_DOCS[name]]
    elif what == "class" and name in ("davinci.Report", "davinci._core.Report"):
        if lines and len(lines) > 2 and lines[2].startswith("    "):
            lines[0] = lines[0].rstrip() + " ::"
    for old, new in _TEXT_FIXES.get(name, ()):
        lines[:] = [line.replace(old, new) for line in lines]
    if what in ("property", "attribute") and lines:
        # Napoleon reads "words: more words" on an attribute's first line
        # as "type: description" and makes the words a class reference.
        match = _PROSE_COLON.match(lines[0])
        if match:
            lines[0] = f"{match.group(1)} -- {match.group(2)}"


def _repair_summary(_app, _what, name, _obj, _options, lines):
    """Keep a range spelling from being mistaken for a sentence boundary."""
    if name == "davinci.projection_limits" and lines:
        lines[0] = "Create a projected-overlap range for a distance check."


def _resolve_corelayout(app, env, node, contnode):
    """Let prose name the extension class's members by the public name.

    ``davinci.CoreLayout`` is the package-level alias of
    ``davinci._core.Layout``; autodoc documents the members under the
    class's own name, so a ``:attr:`davinci.CoreLayout.dbu``` in a page is
    resolved against ``davinci._core.Layout.dbu`` here.
    """
    prefix = "davinci.CoreLayout."
    target = node.get("reftarget", "")
    if node.get("refdomain") != "py" or not target.startswith(prefix):
        return None
    real = "davinci._core.Layout." + target[len(prefix):]
    return env.domains["py"].resolve_xref(
        env, node.get("refdoc"), app.builder, node.get("reftype"), real,
        node, contnode)


def setup(app):
    """Register the documentation-only docstring repairs."""
    app.connect("autodoc-process-docstring", _repair_docstrings, priority=400)
    app.connect("autodoc-process-docstring", _repair_summary)
    app.connect("missing-reference", _resolve_corelayout)
