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
"""Registration facade for the ``measure`` family."""

from __future__ import annotations

from davinci._command_bodies import measure as _bodies

__all__ = _bodies.__all__


class MeasureMixin(_bodies.MeasureMixin):
    """Public measure commands over preserved bodies."""

    __slots__ = ()

    def count(self):
        """Run the preserved ``count`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().count()

    def hier_count(self):
        """Run the preserved ``hier_count`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().hier_count()

    def is_edge_pairs(self):
        """Run the preserved ``is_edge_pairs`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().is_edge_pairs()

    def perimeter(self, *bounds):
        """Run the preserved ``perimeter`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().perimeter(*bounds)


MeasureMixin.__doc__ = _bodies.MeasureMixin.__doc__
MeasureMixin.count.__doc__ = _bodies.MeasureMixin.count.__doc__
MeasureMixin.hier_count.__doc__ = _bodies.MeasureMixin.hier_count.__doc__
MeasureMixin.is_edge_pairs.__doc__ = _bodies.MeasureMixin.is_edge_pairs.__doc__
MeasureMixin.perimeter.__doc__ = _bodies.MeasureMixin.perimeter.__doc__


def __getattr__(name):
    """Forward private implementation helpers.

    Parameters
    ----------
    name : str
        Module attribute name.

    Returns
    -------
    object
        Attribute from the preserved body module.
    """
    return getattr(_bodies, name)
