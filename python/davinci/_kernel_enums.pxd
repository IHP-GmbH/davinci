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
# The C++ enums davinci._kernel also shows to Python (cpdef). A cpdef enum gets its Python
# object in the module whose own .pxd declares it, so they are declared here, in a part
# of davinci._kernel, and _kernel_extern.pxd cimports them.

# The math interface's reductions (machine/math.hpp).
cdef extern from "machine/math.hpp" namespace "davinci::machine::math":
    cpdef enum class CReduceKind "davinci::machine::math::ReduceKind":
        Sum
        Min
        Max
