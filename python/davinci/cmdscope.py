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
"""The span of one top-level command, and what is measured once inside it.

WHY. The kernels size their slabs from the machine's free memory, and
they ask often: 1.7-5 k reads of /proc and the cgroup per deck run, one
or more per command. So the first reading is kept until the command
ends (:func:`reading`), and a user corrects it for what the process
itself has grown since (as release 1.2.0's free-memory reader did: one
statm read instead of five /proc and /sys reads). The run's own memory
ceiling is NOT a reading: ``settings.max_memory_gb`` and the measured
RSS it is checked against stay live, so a changed cap is seen at once.

WHERE. Every public command opens a scope around its run (:func:`install`
wraps them; the C++ route's commands open one of their own as well,
:func:`enter` / :func:`leave`). Scopes nest -- a command a command calls
-- and only the outermost one ends the readings and
returns a long command's freed heap (:func:`davinci.heap.after_command`).
Outside any command every reading is taken live, so a direct call from
a script or a test sees the machine as it is.

THREADS. The depth and the readings belong to the THREAD that opened
the scope: two threads running commands at once each have their own
command, their own readings and their own outermost close.
"""
from __future__ import annotations

import threading
from time import perf_counter

from davinci.heap import after_command


class _CommandState(threading.local):
    """One thread's open command scopes and the readings taken in them.

    Attributes
    ----------
    depth : int
        Open command scopes: 0 outside any command.
    readings : dict
        Readings taken in the current outermost command, by name.
    """

    def __init__(self):
        """Start a thread outside any command, with no readings.

        Notes
        -----
        ``threading.local`` runs this once in every thread that first
        touches :data:`_STATE`.
        """
        super().__init__()
        self.depth = 0
        self.readings = {}


_STATE = _CommandState()


def enter():
    """Open a command scope.

    Returns
    -------
    float
        ``time.perf_counter()`` at entry, for :func:`leave`.
    """
    if not _STATE.depth:
        from davinci._runcontext import sync

        sync()
    _STATE.depth += 1
    return perf_counter()


def leave(started):
    """Close the scope :func:`enter` opened.

    Parameters
    ----------
    started : float
        What :func:`enter` returned.

    Notes
    -----
    Closing the OUTERMOST scope drops the command's readings and hands
    back its freed heap if it ran long and freed a lot. Call it from a
    ``finally``: a failed command ends its scope too.
    """
    state = _STATE
    state.depth -= 1
    if state.depth == 0:
        state.readings.clear()
        after_command(started)


def reading(name, read):
    """A machine reading, taken once per command.

    Parameters
    ----------
    name : str
        What is read, the cache key.
    read : callable
        Takes the reading; called with no arguments.

    Returns
    -------
    object
        The command's first reading under ``name``; outside any command,
        a fresh one every call.
    """
    state = _STATE
    if not state.depth:
        return read()
    try:
        return state.readings[name]
    except KeyError:
        value = state.readings[name] = read()
        return value


#: The public Layer commands that run inside a command scope of their own
#: (and under the flatten log's command name), whichever class defines
#: them. A command the C++ route answers opens its own scope too; scopes
#: nest, so the outermost one is the one that closes the readings.
SCOPED_LAYER_COMMANDS = (
    "and_", "andnot", "area", "area_ratio", "as_flat", "bbox_aspect_ratio",
    "centers", "corners", "count", "covering", "drc", "edges", "enclosed",
    "enclosing", "end_segments", "evaluate", "extended", "extended_in",
    "extended_out", "extent_refs", "extents", "fill", "fill_with_left",
    "find_interaction_groups", "find_polygon_interactions", "first_edges",
    "flatten", "hier_count", "holes", "hulls", "if_all", "if_any", "if_none",
    "in_", "in_and_out", "inside", "inside_outside_part", "inside_part",
    "interacting", "intersections", "is_edge_pairs", "is_empty", "is_raw",
    "isolated", "join", "map_props", "merge_interaction_groups", "merge_props",
    "merged", "merged_props", "middle", "move", "moved", "multiplicity_totals",
    "nets", "non_rectangles", "non_rectilinear", "non_squares", "not_",
    "not_covering", "not_in", "not_inside", "not_interacting", "not_outside",
    "not_overlapping", "notch", "ongrid", "or_", "outside", "outside_part",
    "overlap", "overlapping", "perimeter", "polygons", "pull_inside",
    "pull_interacting", "pull_overlapping", "raw", "rectangles", "rectilinear",
    "remove_props", "rotate", "rotated", "rounded_corners", "scaled",
    "second_edges", "select", "select_covering", "select_edges", "select_if",
    "select_inside", "select_interacting", "select_not_covering",
    "select_not_inside", "select_not_interacting", "select_not_outside",
    "select_not_overlapping", "select_outside", "select_overlapping",
    "select_props", "selected_if", "sep", "separation", "sized", "smoothed",
    "snap", "snapped", "space", "split_covering", "split_if", "split_inside",
    "split_interacting", "split_outside", "split_overlapping", "squares",
    "start_segments", "strange_polygon_check", "texts", "texts_not",
    "to_edges", "transformed", "width", "with_angle", "with_area",
    "with_area_ratio", "with_bbox_aspect_ratio", "with_bbox_height",
    "with_bbox_max", "with_bbox_min", "with_bbox_width", "with_density",
    "with_distance", "with_holes", "with_internal_angle", "with_length",
    "with_perimeter", "with_relative_height", "without_angle", "without_area",
    "without_area_ratio", "without_bbox_aspect_ratio", "without_bbox_height",
    "without_bbox_max", "without_bbox_min", "without_bbox_width",
    "without_density", "without_distance", "without_holes",
    "without_internal_angle", "without_length", "without_perimeter",
    "without_relative_height", "xor")

#: The connectivity commands that run inside a command scope of their own.
SCOPED_CONNECTIVITY_COMMANDS = ("antenna_check", "evaluate_nets", "extract",
                                "nets")

_INSTALLED = []


def scoped(name, method):
    """A command method that runs inside a command scope.

    Parameters
    ----------
    name : str
        The public command name, which the flatten log attributes its
        flattens to.
    method : callable
        The method, called as ``method(self, *args, **kwargs)``.

    Returns
    -------
    callable
        The method, opening a scope (:func:`enter`) before the call and
        closing it (:func:`leave`) after it, whether it returns or raises.
        Its name, docs and signature are the method's.
    """
    import functools

    from davinci import _flatlog

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        """Run one public command inside its scope.

        Returns
        -------
        object
            The command's answer.
        """
        started = enter()
        try:
            with _flatlog.command(name, self):
                return method(self, *args, **kwargs)
        finally:
            leave(started)

    return call


def install(layer_class, connectivity_class):
    """Put every scoped command inside its scope, once per process.

    Parameters
    ----------
    layer_class : type
        :class:`davinci.layer.Layer`; each command is wrapped on the mixin
        class that defines it, so the class's own attributes stay as the
        mixins define them.
    connectivity_class : type
        :class:`davinci.connectivity.Connectivity`.

    Returns
    -------
    None
        Nothing; a second call changes nothing.
    """
    if _INSTALLED:
        return
    for cls, names in ((layer_class, SCOPED_LAYER_COMMANDS),  # loop-ok: two classes
                       (connectivity_class, SCOPED_CONNECTIVITY_COMMANDS)):
        for name in names:  # loop-ok: command names
            owner = next((k for k in cls.__mro__ if name in vars(k)), None)
            if owner is None or not callable(vars(owner)[name]):
                continue
            setattr(owner, name, scoped(name, vars(owner)[name]))
    _INSTALLED.append(True)


__all__ = ["enter", "install", "leave", "reading", "scoped",
           "SCOPED_CONNECTIVITY_COMMANDS", "SCOPED_LAYER_COMMANDS"]
