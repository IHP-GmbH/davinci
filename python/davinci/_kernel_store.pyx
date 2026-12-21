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
"""The bindings of davinci._kernel for storage, arrays, labels and reads.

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
from davinci._kernel_layer cimport *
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
global _label_outside, _slot_argument, facade_column, facade_numpy_take, facade_sequence, facade_strings
global tidy_rings

include "_kernel_tables.pxi"

include "_port_storage.pxi"
include "_port_sp01.pxi"
include "_port_sp02.pxi"
include "_port_lift_boxes.pxi"
include "_port_sp03.pxi"
include "_port_sp04.pxi"
include "_port_read.pxi"
