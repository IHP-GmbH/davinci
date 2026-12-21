# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Davinci -- a hierarchical DRC engine for large IC layouts.

Configuration is `davinci.settings`. Some of its defaults come from the
environment when set -- `DAVINCI_DEVICE` (the device) among them -- so a
deck run can name them without a deck edit; an assignment to the setting
still wins. Every command runs in the engine's C++ kernels; the only
Python package it needs at run time is numpy. Diagnostics are separate:
the engine logs its phases, sizes and memory to the `davinci` logger at
DEBUG level, and writes nothing to stdout of its own. (The development
switches the C++ kernels read are listed in the settings guide; none of
them is a supported setting.)
"""
# THE KERNEL'S PARTS are modules inside davinci._kernel's shared object; the
# finder that imports them is in place before anything imports the kernel.
from davinci import _kernelparts  # noqa: E402
_kernelparts.install()
# THE NATIVE GUARD reads DAVINCI_NATIVE_STRICT once, here, before any
# command can run (see davinci._native_guard).
from davinci import _native_guard  # noqa: E402,F401
from davinci.settings import Settings, settings  # noqa: E402
from davinci.host import run_setup  # noqa: E402
from davinci.arrays import (EdgeArray, EdgePairArray,  # noqa: E402
                            PolygonArray, TextArray)
from davinci.layer import Layer  # noqa: E402
from davinci.cells import Cells  # noqa: E402
from davinci.results import Box, ScaledInteger  # noqa: E402
# The user-facing Layout is the PYTHON constructor: it calls the C one to
# populate the arrays, then derives the cell graph + hier_depth and settles
# the top cell. The C class stays reachable for callers that want the bare
# open.
from davinci.layout import Layout  # noqa: E402
from davinci._core import Layout as CoreLayout  # noqa: E402  # pylint: disable=import-error,no-name-in-module
from davinci._core import Report, apply_settings, report  # noqa: E402  # pylint: disable=import-error,no-name-in-module

# THE SIZING CORNER MODES, as the decks import them:
# `from davinci import octagon_limit`, then `.sized(0.5, octagon_limit)`.
# They are their own names, so the constant and the string spelling a
# deck may write instead -- `.sized(0.2, "square_limit")`, which the
# GF180 via decks do -- are the SAME argument and not two code paths.
diamond_limit = "diamond_limit"
octagon_limit = "octagon_limit"
square_limit = "square_limit"
acute_limit = "acute_limit"
no_limit = "no_limit"

# THE ANGLE MARKERS `with_angle` / `without_angle` TAKE, on the same
# terms: `from davinci import ortho`, then `.with_angle(ortho)`. The
# PORTED decks spell the `absolute` option as Python's `True` -- which
# the reference itself refuses -- so both are accepted and neither is a
# second code path.
ortho = "ortho"
diagonal = "diagonal"
diagonal_only = "diagonal_only"
absolute = "absolute"

# THE EDGE-PAIR OPTION `with_length` / `without_length` TAKE, spelled as
# the reference spells it -- a bare word after the bounds -- so a deck
# can write `pairs.with_length(0.28, None, both)` verbatim. The PORTED
# decks write the keyword `both=True`; same option, one code path.
both = "both"

# THE DISTANCE CHECK OPTIONS, as the reference spells them and as the
# ported decks spell them: `space(0.5, euclidian, angle_limit(135))` and
# `space(0.5, metric=davinci.euclidean, transparent=True)` are one call.
from davinci.checks import (euclidian, euclidean, square,  # noqa: E402
                            projection, angle_limit, projection_limits,
                            projecting, whole_edges, shielded, transparent,
                            without_touching_corners, without_touching_edges,
                            negative, foreign, props_eq, props_ne,
                            props_copy,
                            one_side_allowed, two_sides_allowed,
                            two_connected_sides_allowed,
                            two_opposite_sides_allowed, three_sides_allowed,
                            four_sides_allowed)

# THE UNIVERSAL DRC EXPRESSION FORM's own names, which the reference
# makes global inside a `drc(...)` block and davinci puts in the
# package: `poly2.drc(davinci.enclosing(comp, davinci.projection)
# == 0.2)`. `length` is an OBJECT and not a function, like
# `projecting`, because the comparison is what builds the node.
from davinci.drcexpr import (width, space, isolated,  # noqa: E402
                             separation, sep, overlap, enclosing,
                             enclosed, length)

# THE LABEL SELECTOR's markers, as the IHP deck writes them:
# `text_drw.texts("isolbox", davinci.as_boxes)`. A bare string is a GLOB
# there, as it is in the reference; `text(...)` says exact and
# `pattern(...)` says glob out loud.
from davinci.selects import (as_boxes, as_dots,  # noqa: E402
                             text, pattern)

# THE TILED DENSITY SCAN's options, as the reference spells them:
# `activ.with_density(0.0 .. 0.35, tile_size(200.um), tile_step(100.um))`.
# The ported decks spell the same options as keywords.
from davinci.density import (tile_size, tile_step,  # noqa: E402
                             tile_origin, tile_count, tile_boundary,
                             padding_zero, padding_ignore)
# THE CONNECTIVITY SURFACE, as the decks spell it: `layout.connectivity()`
# returns the netter, and the antenna operand constructors are module
# names -- `davinci.perimeter_only(metal1, 0.54)`.
from davinci.connectivity import (Connectivity, area_only,  # noqa: E402
                                  perimeter_only, area_and_perimeter,
                                  evaluate_nets)
# EVERY PUBLIC COMMAND RUNS INSIDE A COMMAND SCOPE: one free-memory reading
# for its length, and a long command's freed heap handed back when it ends.
from davinci.cmdscope import install as _install_scopes  # noqa: E402

_install_scopes(Layer, Connectivity)
del _install_scopes

# THE C++ ROUTE'S DISPATCHERS, over the Layer commands: the commands
# davinci.cpproute names run in the C++ kernels; a form of a call the route
# does not answer reaches the command's interface, which refuses it.
from davinci.cpproute import install as _install_cpp  # noqa: E402

_install_cpp()
del _install_cpp


__all__ = ["Layout", "CoreLayout", "Report", "Settings", "settings", "run_setup",
           "apply_settings", "report", "Layer", "Cells",
           # what a command returns when it is not a layer
           "Box", "ScaledInteger",
           # the corner modes `sized` takes, by the names the decks import
           "diamond_limit", "octagon_limit", "square_limit",
           "acute_limit", "no_limit",
           # the angle markers `with_angle` / `without_angle` take
           "ortho", "diagonal", "diagonal_only", "absolute",
           # the edge-pair option `with_length` / `without_length` take
           "both",
           # the distance check options
           "euclidian", "euclidean", "square", "projection",
           "angle_limit", "projection_limits", "projecting",
           "whole_edges", "shielded", "transparent",
           "without_touching_corners", "without_touching_edges",
           "negative", "props_eq", "props_ne", "props_copy",
           "one_side_allowed", "two_sides_allowed",
           "two_connected_sides_allowed", "two_opposite_sides_allowed",
           "three_sides_allowed", "four_sides_allowed",
           # the universal DRC expression form's checks and filter
           "width", "space", "isolated", "separation", "sep", "overlap",
           "enclosing", "enclosed", "length",
           # the label selector's markers
           "as_boxes", "as_dots", "foreign", "text", "pattern",
           # the tiled density scan's options
           "tile_size", "tile_step", "tile_origin", "tile_count",
           "tile_boundary", "padding_zero", "padding_ignore",
           # the connectivity surface
           "Connectivity", "area_only", "perimeter_only",
           "evaluate_nets",
           "area_and_perimeter",
           # the column blocks, from davinci.arrays
           "PolygonArray", "EdgeArray", "EdgePairArray",
           "TextArray"]

from davinci._version import __version__  # noqa: E402,F401

# Push anything already configured into the freshly-loaded extension.
settings._push()
