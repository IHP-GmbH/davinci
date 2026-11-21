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
"""Small, seeded hierarchy fixtures, generated exclusively in test temp space.

``build(family, size="small", seed=130)`` returns a KLayout Layout. ``write``
also creates an independently read and flattened GDS copy. No input binaries
or external layout processes are needed. See README.md for family contents.
"""

from .builders import FAMILIES, IHP, build, write

__all__ = ["FAMILIES", "IHP", "build", "write"]
