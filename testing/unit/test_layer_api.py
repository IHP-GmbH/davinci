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
"""Does the ``Layer`` command surface match KLayout's DRC layer API?

An API-CONFORMANCE test, not a behaviour one. It reads ``Layer`` from the
source with ``ast`` -- no import of the engine, no geometry -- and joins it to
the reference in ``data/layer_api/klayout_commands.json``: the KLayout
layer commands as the PDK rule decks spell them, and the engine's command
scope.

FOUR OUTCOMES per reference command, and they are not collapsed:

    implemented, and the signature matches      passes silently
    implemented, and the signature DIFFERS      FAILS -- a real defect
    implemented, but not every variant          a RATCHET (MAX_PARTIAL)
    not implemented at all                      a RATCHET (MAX_MISSING)

and the one nobody looks for unless a test does: a public ``Layer`` name
with NO KLayout counterpart. An invented command is as much a divergence
as a missing one, so it fails too, unless it is carrier or plumbing
surface allowlisted by name and reason below.

A signature DIFFERS when no deck call can spell it as the engine has it --
a property where the reference passes an argument, a required keyword-only
argument, an arity floor above everything the reference supplies. It is
PARTIAL when the engine implements the command and only some of its
variants. The ratchets hold today's numbers as caps: a fall is progress, a
rise is a command lost.

WHAT CAN BE COMPARED. The reference records a signature in a placeholder
alphabet -- ``L`` a layer, ``N`` a number, ``S`` a string, ``N..N`` a
range, option words verbatim -- and carries no argument NAMES. So the
comparison is arity, argument KIND and method-versus-property; it is not
a name-by-name diff.

METHOD VERSUS PROPERTY IS NOT DERIVABLE FROM THE REFERENCE. Ruby calls a
zero-argument method without parentheses, so ``layer.edges`` in a rule
deck says nothing about whether an attribute is meant. Paren-less
spellings are read as zero-argument CALLABLES, and the handful of places
the engine deliberately chose otherwise are on ``RULED_KIND`` with their
reason. Anything else that is a property where the reference takes an
argument fails: a property called like a method is the defect class this
exists for.

WHY IT READS THE SOURCE AND NOT THE INSTALLED PACKAGE. ``Layer`` and the
mixins it is assembled from install nothing dynamically and the class has
no ``__getattr__``, so a static read is complete -- and it cannot be
broken by a half-built extension. Every base ``Layer`` declares must be
found and read, or its commands would silently leave the comparison.

Each verdict is paired with a test that feeds the comparison a surface
written to break it, so a comparison that stopped seeing differences
fails here instead of passing everything.
"""

import ast
import functools
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PKG = os.path.join(ROOT, "python", "davinci")
REFERENCE = os.path.join(HERE, "data", "layer_api", "klayout_commands.json")

# THE RATCHETS. A fall is the command set growing; a rise is a command lost.
MAX_MISSING = 4
MAX_EXTRA = 0
MAX_PARTIAL = 1

# REFERENCE ROWS THAT ARE NOT A LAYER COMMAND. The harvest read the Ruby
# decks by NAME, and Ruby's own `join` came with it: `layout_dir.join(...)`
# is Pathname#join, `TABLES.join(' ')` and a bare `end.join` are
# Array#join, and `File.join(script_dir, '..')` read as `join(L, S)`. The
# genuine `join(L)` row stays. The `conn_*` pair are deck-local Ruby
# helpers of the retired efabless gf180 deck, not KLayout commands; the
# current oracle spells the same rules with `nets.space` /
# `nets.separation` under `props_eq` / `props_ne`, which are implemented.
REFERENCE_NOISE = {
    ("join", "join"): "Ruby Array#join with no separator "
                      "(ihp-sg13g2.drc:236, antenna.drc:326)",
    ("join", "join(S)"): "Ruby Array#join / Pathname#join "
                         "(ihp-sg13g2.drc:107, :91)",
    ("join", "join(L, S)"): "Ruby File.join(script_dir, ...) "
                            "(ihp-sg13g2.drc:183-184)",
    ("conn_space", "conn_space(L, N, N, euclidian)"):
        "a deck-local Ruby helper of the retired efabless deck; the "
        "current oracle spells it nets.space(N, props_eq/props_ne)",
    ("conn_space", "conn_space(L, N, N, transparent)"):
        "the same helper, its transparent form",
    ("conn_separation", "conn_separation(L, L, N, N, euclidian)"):
        "the same helper for two layers; the current oracle spells it "
        "nets.separation(other_nets, N, props_eq/props_ne)",
}

# The reference spells four of these as Python keywords and one with a
# question mark. Every alias in the engine is a separate `def`.
SPELLING = {"and": "and_", "not": "not_", "or": "or_", "in": "in_",
            "is_empty?": "is_empty"}

# Where the engine deliberately departs from the reference's spelling,
# with the ruling that decided it. Anything NOT here is held to the
# default.
RULED_KIND = {
    "bbox": ("property",
             "6 deck sites write `chip_bbox = CHIP.bbox` and then read "
             ".width/.height off it"),
    "area": ("method",
             "split on arity: no argument is the scalar total, one or "
             "two bounds delegate to with_area -- 32 deck sites call "
             ".area(min, max) as a filter and none reads a bare .area"),
    "is_empty?": ("method",
                  "2 deck sites write seal_l_l1.is_empty(); `is_empty?` "
                  "is not a legal Python identifier"),
}

# Engine surface with no reference command, and why it is not an
# invention: carrier, plumbing and construction -- none of it claims to be
# a DRC command -- and real KLayout commands the harvest could not see.
# Checked BOTH ways: an entry naming something no longer on `Layer` FAILS,
# because a dead entry would let the same name come back unseen.
ALLOWED_EXTRA = {
    "strange_polygon_check": "Region strange-polygon check: design rules require avoiding self-intersecting polygons",
    "output": "a real reference command the harvest dropped",
    "forget": "a real reference command the harvest dropped",
    "merged": "reference `merged`, handled apart from the numbered groups",
    "to_edges": "the reference spells this `edges`, which is covered",
    "select": "row selection, the carrier under every select command",
    "select_edges": "row selection on the edge carrier",
    "as_flat": "carrier: materialise a reference",
    "flatten": "carrier: hierarchy",
    "size": "carrier: row count",
    "sizes": "carrier: ring lengths",
    "rows_with_vertices": "carrier: native row positions selected by ring vertex count",
    "starts": "carrier: ring offsets",
    "offsets": "carrier: ring offsets",
    "x": "carrier: the coordinate column",
    "y": "carrier: the coordinate column",
    "coord_dtype": "carrier: the run width",
    "layer": "carrier: the layer number",
    "datatype": "carrier: the datatype",
    "layout": "carrier: the owning layout",
    "lay_id": "carrier: identity",
    "lay_type": "carrier: which kind of layer this is",
    "is_ref": "carrier: reference or owner",
    "index_ref": "carrier: the referenced rows",
    "edge_owner_id": "carrier: the edge layer's owner",
    "valid": "carrier: liveness after forget",
    "polygon_array": "carrier: the stored array",
    "edge_array": "carrier: the stored array",
    "edge_pair_array": "carrier: the stored array",
    "text_array": "carrier: the stored array",
    "merged_polygon_array": "carrier: the stored array",
    "local_bbox_array": "carrier: the stored array",
    "deep_bbox_array": "carrier: the stored array",
    "multiplicity": "carrier: array multiplicity",
    "multiplicity_totals": "carrier: array multiplicity",
    "flatness_ratio": "carrier: the flat/deep route decision",
    "merge_route": "carrier: the flat/deep route decision",
    "lattice_interactions_array": "the interaction map, not a command",
    "polygon_interactions_array": "the interaction map, not a command",
    "interaction_groups_csr": "the interaction map, not a command",
    "find_polygon_interactions": "the interaction map, not a command",
    "find_interaction_groups": "the interaction map, not a command",
    "merge_interaction_groups": "the interaction map, not a command",
    "row_vertices": "construction: read a ring back",
    "vertices_of": "construction: read a ring back",
    "from_rings": "construction: build a layer from vertex lists",
    "from_vertices": "construction: build a layer from vertex lists",
    "from_edge_array": "construction: build an edge layer",
    "from_edge_pairs": "construction: build an edge-pair layer",
    "drc": "a real reference command the harvest dropped -- "
           "`Layer#drc` (_drc_cop_integration.rb:407)",
    "texts": "a real reference command the harvest dropped -- "
             "`Layer#texts` (_drc_layer.rb:1221)",
    "without_density": "the reference's complementary form of "
                       "`with_density` (_drc_layer.rb:4636)",
    "net_ids": "carrier: the net column a reference from nets() carries",
    "props": "carrier: the user property columns `evaluate` and "
             "`evaluate_nets` write and `selected_if` reads",
    # THE SHAPE SELECTORS. Real KLayout commands the harvest could not
    # see: the decks call none of them, and KLayout defines them by
    # metaprogramming. Verified name by name against KLayout 0.30.11.
    "rectangles": "generated by %w(rectangles rectilinear non_rectangles "
                  "non_rectilinear squares non_squares holes hulls).each "
                  "-- _drc_layer.rb:3291",
    "rectilinear": "the same generator, _drc_layer.rb:3291; documented "
                   "at _drc_complex_ops.rb:982",
    "squares": "the same generator, _drc_layer.rb:3291",
    "non_squares": "the same generator; # @name non_squares at "
                   "_drc_layer.rb:3232",
    "non_rectilinear": "the same generator; # @name non_rectilinear at "
                       "_drc_layer.rb:3248",
    "with_area_ratio": "# @name with_area_ratio, _drc_layer.rb:644; the "
                       "with/without pair generator at :690",
    "without_area_ratio": "# @name without_area_ratio, _drc_layer.rb:656",
    "with_bbox_aspect_ratio": "# @name with_bbox_aspect_ratio, "
                              "_drc_layer.rb:620",
    "without_bbox_aspect_ratio": "the `inv` half of the pair generator "
                                 "at _drc_layer.rb:690",
    "with_bbox_height": "# @name with_bbox_height, _drc_layer.rb:508",
    "without_bbox_height": "# @name without_bbox_height, "
                           "_drc_layer.rb:520",
    "without_holes": "# @name without_holes, _drc_layer.rb:572",
    "area_ratio": "# @name area_ratio, _drc_layer.rb:620; the node form "
                  "at _drc_complex_ops.rb:641",
    "bbox_aspect_ratio": "# @name bbox_aspect_ratio, _drc_layer.rb:560; "
                         "the node form at _drc_complex_ops.rb:581",
    "middle": "# @name middle, _drc_layer.rb:839 -- the reference's "
              "extent_refs(:center) synonym",
}

# THE 71-COMMAND SCOPE beyond the reference tables: real KLayout commands
# added after the harvest, each with where KLayout defines it. Unlike
# ALLOWED_EXTRA, an entry here that is not (or no longer) on `Layer` is
# reported, never failed.
IN_FLIGHT = {
    "xor": "reference `xor` (_drc_layer.rb:1946), group 1 of the 71",
    "andnot": "reference `andnot` (_drc_layer.rb:2021), group 1 of the 71",
    "with_distance": "reference `with_distance` (_drc_layer.rb:815), "
                     "group 2",
    "without_distance": "reference `without_distance` "
                        "(_drc_layer.rb:833), group 2",
    "with_internal_angle": "reference `with_internal_angle` "
                           "(_drc_layer.rb:986), group 2",
    "without_internal_angle": "reference `without_internal_angle` "
                              "(_drc_layer.rb:1007), group 2",
    "with_relative_height": "reference `with_relative_height` "
                            "(_drc_layer.rb:665), group 2",
    "without_relative_height": "reference `without_relative_height` "
                               "(_drc_layer.rb:680), group 2",
    "without_perimeter": "reference `without_perimeter` "
                         "(_drc_layer.rb:419), group 2",
    "count": "reference `count` (_drc_layer.rb:294), group 3",
    "hier_count": "reference `hier_count` (_drc_layer.rb:311), group 3",
    "perimeter": "reference `perimeter` (_drc_layer.rb:3683 scalar + "
                 "with_perimeter window by arity, the `area` split), "
                 "group 3",
    "notch": "reference `notch` (_drc_layer.rb:4036), group 4",
    "fill": "reference `fill` (_drc_layer.rb:5734), group 4",
    "fill_with_left": "reference `fill_with_left` (_drc_layer.rb:5875), "
                      "group 4",
    "select_interacting": "reference `select_interacting`, group 5",
    "select_not_interacting": "reference `select_not_interacting`, "
                              "group 5",
    "select_overlapping": "reference `select_overlapping`, group 5",
    "select_not_overlapping": "reference `select_not_overlapping`, "
                              "group 5",
    "select_covering": "reference `select_covering`, group 5",
    "select_not_covering": "reference `select_not_covering`, group 5",
    "select_outside": "reference `select_outside`, group 5",
    "select_not_outside": "reference `select_not_outside`, group 5",
    "split_interacting": "reference `split_interacting`, group 5",
    "split_overlapping": "reference `split_overlapping`, group 5",
    "split_covering": "reference `split_covering`, group 5",
    "split_inside": "reference `split_inside`, group 5",
    "split_outside": "reference `split_outside`, group 5",
    "select_if": "reference `select_if`, group 5",
    "split_if": "reference `split_if`, group 5",
    "select_props": "reference `select_props`, group 5",
    "start_segments": "reference `start_segments`, group 6",
    "end_segments": "reference `end_segments`, group 6",
    "extended_out": "reference `extended_out`, group 6",
    "hulls": "reference `hulls`, group 6",
    "in_and_out": "reference `in_and_out`, group 6",
    "inside_outside_part": "reference `inside_outside_part`, group 6",
    "texts_not": "reference `texts_not`, group 6",
    "is_edge_pairs": "reference `is_edge_pairs`, group 6",
    "intersections": "reference `intersections`, group 6",
    "extent_refs": "reference `extent_refs`, group 6",
    "moved": "reference `moved`, group 7",
    "move": "reference `move`, group 7",
    "snapped": "reference `snapped`, group 7",
    "snap": "reference `snap`, group 7",
    "transformed": "reference `transformed`, group 7",
    "rotated": "reference `rotated`, group 7",
    "rotate": "reference `rotate`, group 7",
    "scaled": "reference `scaled`, group 7",
    "smoothed": "reference `smoothed`, groups 6b and 8-11",
    "rounded_corners": "reference `rounded_corners`, groups 6b and 8-11",
    "pull_inside": "reference `pull_inside`, groups 6b and 8-11",
    "pull_interacting": "reference `pull_interacting`, groups 6b and 8-11",
    "pull_overlapping": "reference `pull_overlapping`, groups 6b and 8-11",
    "if_all": "reference `if_all`, groups 6b and 8-11",
    "if_any": "reference `if_any`, groups 6b and 8-11",
    "if_none": "reference `if_none`, groups 6b and 8-11",
    "map_props": "reference `map_props`, groups 6b and 8-11",
    "remove_props": "reference `remove_props`, groups 6b and 8-11",
    "merge_props": "reference `merge_props`, groups 6b and 8-11",
}


def _arity(signature):
    """How many arguments one reference signature takes.

    Parameters
    ----------
    signature : str
        A spelling such as ``sized(N, octagon_limit)``.

    Returns
    -------
    int or None
        The count, or None when the spelling carries no parentheses --
        which in Ruby means zero arguments, not an attribute.
    """
    _head, sep, rest = signature.partition("(")
    if not sep:
        return None
    body = rest[:rest.rfind(")")]
    if not body.strip():
        return 0
    depth, count = 0, 1
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count


def _record(group):
    """A fresh reference record for a command first seen in ``group``."""
    return {"group": group["n"], "status": group["status"],
            "arities": set(), "signatures": set()}


def _from_groups(blob):
    """The numbered command scope, noise rows excluded.

    Parameters
    ----------
    blob : dict
        The reference file.

    Returns
    -------
    dict
        Command name to its record.
    """
    commands = {}
    for group in blob["groups"]:
        for pair in group["pairs"]:
            rec = commands.setdefault(pair["command"], _record(group))
            # `and`, `not` and `or` are in TWO groups -- a sealed polygon
            # pair and a pending edge one. The SEALED group wins, or the
            # pending entry reports a working command as missing.
            if group["status"] == "sealed":
                rec["group"], rec["status"] = group["n"], "sealed"
            for sig in pair["signatures"]:
                if (pair["command"], sig) in REFERENCE_NOISE:
                    continue
                rec["arities"].add(_arity(sig))
                rec["signatures"].add(sig)
    return commands


@functools.lru_cache(maxsize=None)
def _reference():
    """The KLayout command surface the engine is held to.

    Returns
    -------
    dict
        Command name to a record with its group, status, the set of
        arities its variants take and the signatures themselves. A
        command the harvest has but the scope does not number is
        ``unnumbered``; a command whose every variant is noise is not a
        command and is dropped.
    """
    with open(REFERENCE, encoding="utf-8") as fh:
        blob = json.load(fh)
    commands = _from_groups(blob)
    from_rows = {}
    for command, variant in blob["variants"]:
        if (command, variant) in REFERENCE_NOISE:
            continue
        from_rows.setdefault(command, set()).add(variant)
    for name in sorted(set(from_rows) - set(commands)):
        commands[name] = {"group": None, "status": "unnumbered",
                          "arities": {_arity(s) for s in from_rows[name]},
                          "signatures": set(from_rows[name])}
    return {name: rec for name, rec in commands.items() if rec["signatures"]}


def _kind(node):
    """``method``, ``property``, ``classmethod`` or ``staticmethod``.

    Parameters
    ----------
    node : ast.FunctionDef
        A class-body function.

    Returns
    -------
    str
        Which of the four it is.
    """
    for dec in node.decorator_list:
        text = ast.unparse(dec)
        if text.endswith("property"):
            return "property"
        if text == "classmethod":
            return "classmethod"
        if text == "staticmethod":
            return "staticmethod"
        if text.endswith(".setter") or text.endswith(".deleter"):
            return "property"
    return "method"


def _bounds(node):
    """The positional arity a def accepts, after ``self``.

    Parameters
    ----------
    node : ast.FunctionDef
        A class-body function.

    Returns
    -------
    tuple
        ``(low, high, required_kwonly)``; ``high`` is None for ``*args``.
    """
    positional = [a.arg for a in node.args.posonlyargs + node.args.args]
    if positional and positional[0] in ("self", "cls"):
        positional = positional[1:]
    low = len(positional) - len(node.args.defaults)
    high = None if node.args.vararg else len(positional)
    needed = [a.arg for a, d in zip(node.args.kwonlyargs,
                                    node.args.kw_defaults) if d is None]
    return max(low, 0), high, needed


def _classes(path):
    """Every top-level class in one module, by name."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}


def _chain():
    """``Layer`` and the base classes it is assembled from.

    Returns
    -------
    list of tuple
        ``(name, ast.ClassDef)``, ``Layer`` first, then each base that
        ``layer.py`` imports from a module of the package.
    """
    layer_py = os.path.join(PKG, "layer.py")
    with open(layer_py, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    modules = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                modules[alias.name] = node.module.split(".")[-1]
    layer = _classes(layer_py)["Layer"]
    chain = [("Layer", layer)]
    for base in layer.bases:
        name = ast.unparse(base)
        where = os.path.join(PKG, modules.get(name, "") + ".py")
        if os.path.isfile(where) and name in _classes(where):
            chain.append((name, _classes(where)[name]))
    return chain


@functools.lru_cache(maxsize=None)
def _ours():
    """The engine's public ``Layer`` surface, read from the source.

    Returns
    -------
    dict
        Public name to ``(kind, low, high, kwonly, owner)``; the first
        class in the chain that defines a name owns it.
    """
    out = {}
    for owner, node in _chain():
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if item.name.startswith("_") or item.name in out:
                continue
            low, high, kwonly = _bounds(item)
            out[item.name] = (_kind(item), low, high, kwonly, owner)
    return out


def _conforms(name, want, got):
    """How one implemented command departs from the reference.

    Parameters
    ----------
    name : str
        The reference spelling.
    want : dict
        The reference record.
    got : tuple
        ``(kind, low, high, kwonly, owner)``.

    Returns
    -------
    tuple of list
        ``(bad, thin)``: what makes it DIFFER, and which reference
        variants it does not implement. Both empty when it conforms.
    """
    kind, low, high, kwonly, _owner = got
    arities = {0 if a is None else a for a in want["arities"]}
    ruled = RULED_KIND.get(name)
    top = f"{low}..{'*' if high is None else high}"
    bad, thin = [], []
    if kind == "property":
        if ruled is None or ruled[0] != "property":
            bad.append(f"ours=property, theirs="
                       f"{sorted(want['signatures'])[0]!r} -- a property "
                       f"cannot spell a command that takes arguments")
        return bad, thin
    if ruled is not None and ruled[0] == "property":
        bad.append(f"ours={kind}, theirs=property by ruling ({ruled[1]})")
    if kwonly:
        bad.append(f"ours requires keyword-only {kwonly}, theirs has no "
                   f"keyword arguments at all")
    if arities and low > max(arities):
        bad.append(f"ours needs {top} arguments, theirs never supplies "
                   f"more than {max(arities)} -- no call can spell it")
    for arity in sorted(arities):
        if arity >= low and high is not None and arity > high:
            spelled = sorted(s for s in want["signatures"]
                             if (_arity(s) or 0) == arity)
            thin.append(f"ours takes {top}, theirs also spells "
                        f"{spelled[0]!r} -- that variant is not "
                        f"implemented")
    return bad, thin


def _compare(want, have):
    """Join the reference to a surface and sort every name into a verdict.

    Parameters
    ----------
    want : dict
        Reference command to record (``_reference()``).
    have : dict
        Public name to ``(kind, low, high, kwonly, owner)`` (``_ours()``).

    Returns
    -------
    dict
        ``conforming``, ``differing``, ``partial`` and ``missing`` over
        the reference; ``extra`` (public names with no counterpart and no
        allowlist entry), ``stale`` (ALLOWED_EXTRA entries not on the
        surface) and ``awaited`` (IN_FLIGHT entries not on it).
    """
    out = {"conforming": [], "differing": [], "partial": [], "missing": []}
    named = set()
    for name in sorted(want):
        ours_name = SPELLING.get(name, name)
        if ours_name not in have:
            out["missing"].append(name)
            continue
        named.add(ours_name)
        bad, thin = _conforms(name, want[name], have[ours_name])
        if bad:
            out["differing"].append(f"{name} -> Layer.{ours_name}: "
                                    + "; ".join(bad))
        if thin:
            out["partial"].append(f"{name} -> Layer.{ours_name}: "
                                  + "; ".join(thin))
        if not bad and not thin:
            out["conforming"].append(name)
    allowed = set(ALLOWED_EXTRA) | set(IN_FLIGHT)
    out["extra"] = sorted(set(have) - named - allowed)
    out["stale"] = sorted(set(ALLOWED_EXTRA) - set(have))
    out["awaited"] = sorted(set(IN_FLIGHT) - set(have))
    return out


@functools.lru_cache(maxsize=None)
def _verdict():
    """The comparison of the real surface, computed once per process."""
    return _compare(_reference(), _ours())


# -- the real surface ---------------------------------------------------------


def test_the_reference_and_the_surface_are_both_read():
    """Neither side of the join may be empty, or every verdict is vacuous."""
    assert len(_reference()) >= 60, sorted(_reference())
    assert len(_ours()) >= 100, sorted(_ours())
    assert len(_verdict()["conforming"]) >= 60


def test_every_base_of_layer_is_read():
    """A mixin the reader cannot find takes its commands out of the join."""
    layer = _classes(os.path.join(PKG, "layer.py"))["Layer"]
    declared = [ast.unparse(base) for base in layer.bases]
    read = [name for name, _node in _chain()[1:]]
    assert read == declared, sorted(set(declared) - set(read))


def test_no_implemented_command_differs_from_the_reference():
    """A signature no deck call can spell is a defect, not a ratchet."""
    assert _verdict()["differing"] == []


def test_partial_commands_stay_within_the_ratchet():
    """Implemented-but-not-every-variant may fall, and may not rise."""
    partial = _verdict()["partial"]
    assert len(partial) <= MAX_PARTIAL, partial


def test_missing_commands_stay_within_the_ratchet():
    """Not-implemented may fall as commands land, and may not rise."""
    missing = _verdict()["missing"]
    assert len(missing) <= MAX_MISSING, missing


def test_no_public_layer_name_is_an_invented_command():
    """A name with no KLayout counterpart must be allowlisted with a reason."""
    extra = _verdict()["extra"]
    assert len(extra) <= MAX_EXTRA, (
        f"Layer names with no KLayout command and no allowlist entry: "
        f"{extra}")


def test_no_allowlist_entry_is_stale():
    """A dead ALLOWED_EXTRA entry would hide a future invention."""
    assert _verdict()["stale"] == [], (
        "ALLOWED_EXTRA names that are not on Layer -- remove them: "
        f"{_verdict()['stale']}")


def test_every_reference_noise_row_is_in_the_reference_file():
    """An exclusion that matches nothing is an exclusion of nothing."""
    with open(REFERENCE, encoding="utf-8") as fh:
        blob = json.load(fh)
    rows = {tuple(r) for r in blob["variants"]}
    rows |= {(p["command"], s) for g in blob["groups"]
             for p in g["pairs"] for s in p["signatures"]}
    assert set(REFERENCE_NOISE) <= rows, set(REFERENCE_NOISE) - rows


# -- the comparison can fail ------------------------------------------------


def test_arity_reads_the_placeholder_spellings():
    """Parentheses, nesting and the paren-less Ruby call."""
    assert _arity("edges") is None
    assert _arity("merged()") == 0
    assert _arity("sized(N, octagon_limit)") == 2
    assert _arity("with_area(N..N)") == 1
    assert _arity("pull(L, (a, b), [c, d])") == 3


def test_a_property_where_the_reference_takes_an_argument_differs():
    """The defect class this file exists for: a property called like a method."""
    want = {"widths": {"arities": {1}, "signatures": {"widths(N)"}}}
    have = {"widths": ("property", 0, 0, [], "Layer")}
    assert len(_compare(want, have)["differing"]) == 1


def test_a_required_keyword_only_argument_differs():
    """No reference call passes keywords, so a required one cannot be met."""
    want = {"space": {"arities": {1}, "signatures": {"space(N)"}}}
    have = {"space": ("method", 1, 1, ["metric"], "Layer")}
    assert len(_compare(want, have)["differing"]) == 1


def test_an_arity_floor_above_the_reference_differs():
    """A def that needs more arguments than any deck call supplies."""
    want = {"sized": {"arities": {1}, "signatures": {"sized(N)"}}}
    have = {"sized": ("method", 2, 2, [], "Layer")}
    assert len(_compare(want, have)["differing"]) == 1


def test_an_unimplemented_variant_is_partial_not_differing():
    """Some variants implemented is progress, counted on its own ratchet."""
    want = {"sized": {"arities": {1, 3},
                      "signatures": {"sized(N)", "sized(N, N, S)"}}}
    have = {"sized": ("method", 1, 2, [], "Layer")}
    got = _compare(want, have)
    assert got["differing"] == [] and len(got["partial"]) == 1


def test_a_missing_command_and_an_invented_one_are_both_seen():
    """The join is checked in both directions."""
    want = {"holes": {"arities": {None}, "signatures": {"holes"}}}
    have = {"wobble": ("method", 0, 0, [], "Layer")}
    got = _compare(want, have)
    assert got["missing"] == ["holes"] and got["extra"] == ["wobble"]


def test_a_conforming_command_lands_in_no_failing_bucket():
    """The positive case, so the buckets above are not simply always full."""
    want = {"sized": {"arities": {1, 2},
                      "signatures": {"sized(N)", "sized(N, S)"}}}
    have = {"sized": ("method", 1, 2, [], "Layer")}
    got = _compare(want, have)
    assert got["conforming"] == ["sized"]
    assert got["differing"] == got["partial"] == got["missing"] == []
