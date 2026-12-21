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
"""The bindings of davinci._kernel for the layer and the route.

One of the Cython modules davinci._kernel is compiled from, linked into
its shared object; davinci._kernel re-exports every name defined here
(see davinci/_kernelparts.py).
"""

from cpython.buffer cimport PyBUF_WRITABLE
from cpython.ref cimport PyObject, Py_XDECREF, Py_XINCREF
from cython cimport view
from cython.operator cimport dereference as deref
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free
from libc.string cimport memcpy
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move, pair
from libcpp.vector cimport vector

from davinci._kernel_extern cimport *
from davinci._kernel cimport (CheckedView, ColumnKind, OwnerToken, PlacementSnapshot, ReadColumnSlot,
                              TextColumn, TypedSpan, _CoordinateOverride, _FormattedColumn, _PinnedBuffer,
                              _PinnedColumn, _admit_export, _formatted_column, numpy_column_v1,
                              pinned_column_v1)
from davinci._kernel_base cimport *
from davinci._kernel_p1 cimport *
from davinci._kernel_hierarchy cimport *
from davinci._kernel_net cimport *
from davinci._kernel_p8 cimport *
from davinci._kernel_machine cimport *
from davinci._kernel_store cimport *
from davinci._kernel_p3 cimport *
from davinci._kernel_p7 cimport *
from davinci._kernel_p2 cimport *
from davinci._kernel_p5 cimport *
from davinci._kernel_hier cimport *
from davinci._kernel_p4 cimport *

import json
import logging
import os

import numpy as np

# Names this module reads that another part of davinci._kernel defines (davinci._kernel
# gives every part every name once all are imported); declared here, nothing runs.
global _PAIR_NAMES, _array_dtype, _array_engine_owned, _array_public_column, _column_weakref
global _p2_array_edge_table, _p2_compose_reference, _p2_reference_rows, _p2_reference_size, _p3_marker_pairs
global _slot_argument, _slotnames, check_stream, facade_column, facade_fits, facade_gather_rings
global facade_offsets, facade_point_boxes, facade_points, facade_selection_rows, facade_sequence
global facade_strings, frame_variants, frame_vertices, p7_all_equal, p7_row_count, p7_take, p7_variants
global port_p1_metadata, port_p1_rings, port_p2_check_windows, port_p2_rows_sloped, port_p3_gather
global read_coordinates_current, tidy_rings

include "_kernel_tables.pxi"
cdef list _storage_table_types = _storage_table_registry()

include "_port_layer.pxi"
include "_port_route.pxi"
