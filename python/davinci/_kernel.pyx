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
"""The geometry core's C++ geometry, as handles.

A SECOND EXTENSION, NOT A SECOND ENGINE. ``davinci._core`` reads, holds
the hierarchy and writes; this module holds the geometry core's compute
(``src/kernel/`` in the tree: Clipper2 booleans, selectors, edges) and nothing
reads a file through it. Its symbols are hidden: both trees define
``davinci::common`` and ``davinci::io`` names, and only the Python
entry points below leave the shared object.

NO READER, AND THE ROUTE'S OWN SIZER. The geometry core's sizer and its
path stroker were taken out of this module; :meth:`Region.sized` is the
route's own (``bridge/sizer.cpp``); what it refuses, the caller hands to
the command's interface, which refuses the call in the command's words.

A :class:`Region` OWNS one flat-engine ``PolygonSet``; an :class:`Edges`
one ``EdgeSet``. Every operation answers a new handle and never copies
geometry into Python: columns cross only when :meth:`Region.rings` or
:meth:`Edges.rows` is asked, which is what :mod:`davinci.cpproute` does
when a command without a C++ route needs the layer.

COORDINATES ARE INT64 HERE, whatever the run width: the geometry core's
polygons are Clipper2 ``Point64``. Its EDGES are int32 (the geometry core
stores them so), and an edge beyond int32 is refused, not wrapped.
"""

# ONE MODULE OF SEVERAL. The bindings are compiled from this file and the
# davinci/_kernel_<part>.pyx files, all linked into this module's shared
# object (setup.py), so that no generated C++ unit takes minutes on one core
# and the C++ kernel and its state still exist once. This file holds the
# pinned-column owner that davinci._core cimports (_kernel.pxd), and joins
# the parts' names into this module at the end (_join_parts below):
# davinci._kernel answers every name, as it did when it was one module.

from cpython.buffer cimport PyBUF_WRITABLE
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr
from libcpp.string cimport string
from libcpp.vector cimport vector

from davinci._kernel_extern cimport *
from davinci._kernel_p8 cimport (_p8_view)
from davinci._kernel_store cimport (_store_export)
from davinci._kernel_net cimport (connectivity_session_v1 as _base_connectivity_session_v1)
from davinci._kernel_p3 cimport (p3_projection_buffer_v1 as _base_p3_projection_buffer_v1,
                                 pinned_labels as _base_pinned_labels,
                                 pinned_labels_v1 as _base_pinned_labels_v1,
                                 placement_view_v1 as _base_placement_view_v1)

import numpy as np

include "_kernel_tables.pxi"
include "_port_owner.pxi"


cdef object pinned_labels(const vector[string]* labels, object owner):
    return _base_pinned_labels(labels, owner)


cdef object pinned_labels_v1(object owner, const TextColumn& words):
    return _base_pinned_labels_v1(owner, words)


cdef _PinnedColumn p3_projection_buffer_v1(size_t size, cppbool wide):
    return _base_p3_projection_buffer_v1(size, wide)


cdef object connectivity_session_v1(const OwnerToken& layout, object netter):
    return _base_connectivity_session_v1(layout, netter)


cdef object placement_view_v1(PlacementSnapshot& snapshot, object tree, bint host):
    return _base_placement_view_v1(snapshot, tree, host)


def _join_parts():
    """Give this module and each of its parts every name any of them defines.

    Notes
    -----
    The parts are imported (davinci._kernelparts finds them in this
    module's file), then every name of each one -- functions, classes,
    constants, imported modules, Cython's own helpers -- is copied into
    the others that lack it, this module first. So ``davinci._kernel.X``
    answers whatever part defines ``X``, and a part's code finds a name
    defined in another part as it did when they were one module.

    An attribute SET or DELETED on this module afterwards (a test's
    monkeypatch, a deck's switch) is set or deleted in every part too:
    the code that reads it may live in any of them.
    """
    import importlib
    import sys
    import types

    here = sys.modules[__name__]
    parts = tuple(importlib.import_module(name) for name in _engine_modules[2:])
    own = frozenset(("__name__", "__doc__", "__file__", "__loader__", "__package__", "__spec__",
                     "__builtins__", "__test__", "__pyx_capi__", "_join_parts"))
    union = {}
    for module in (here,) + parts:
        for key, value in vars(module).items():
            if key not in own:
                union.setdefault(key, value)
    for module in (here,) + parts:
        space = vars(module)
        for key, value in union.items():
            space.setdefault(key, value)

    class KernelModule(types.ModuleType):
        """davinci._kernel, whose attribute writes reach every part."""

        def __setattr__(self, name, value):
            types.ModuleType.__setattr__(self, name, value)
            for part in KernelModule.parts:
                setattr(part, name, value)

        def __delattr__(self, name):
            types.ModuleType.__delattr__(self, name)
            for part in KernelModule.parts:
                if name in vars(part):
                    delattr(part, name)

    KernelModule.parts = parts
    here.__class__ = KernelModule


_join_parts()
del _join_parts
