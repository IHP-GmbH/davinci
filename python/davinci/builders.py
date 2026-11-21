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
"""Registration facade for the ``builders`` family."""

from __future__ import annotations

from davinci._command_bodies import builders as _bodies

__all__ = _bodies.__all__


class PolygonBuildMixin(_bodies.PolygonBuildMixin):
    """Public builders commands over preserved bodies."""

    __slots__ = ()

    @classmethod
    def from_rings(cls, source, x, y, sizes, *, copy=True):
        """Run the preserved ``from_rings`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        from davinci._port_p1_cmds import from_rings

        return from_rings(source, x, y, sizes, copy=copy)

    def join(self, other):
        """Run the preserved ``join`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().join(other)

    def __and__(self, other):
        """Run the preserved ``__and__`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().__and__(other)

    def __sub__(self, other):
        """Run the preserved ``__sub__`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().__sub__(other)

    def __add__(self, other):
        """Run the preserved ``__add__`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().__add__(other)

    def __or__(self, other):
        """Run the preserved ``__or__`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().__or__(other)

    def and_(self, other):
        """Run the preserved ``and_`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().and_(other)

    def not_(self, other):
        """Run the preserved ``not_`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_(other)

    def or_(self, other):
        """Run the preserved ``or_`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().or_(other)

    def xor(self, other):
        """Run the preserved ``xor`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().xor(other)

    def andnot(self, other):
        """Run the preserved ``andnot`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().andnot(other)

    def fill(self, box, hstep=None, vstep=None, origin=None, exclude=None, margin=None, multi=False):
        """Run the preserved ``fill`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().fill(box, hstep, vstep, origin, exclude, margin, multi)

    def fill_with_left(self, box, hstep=None, vstep=None, origin=None, exclude=None, margin=None, multi=False):
        """Run the preserved ``fill_with_left`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().fill_with_left(box, hstep, vstep, origin, exclude, margin, multi)

    def inside_part(self, other):
        """Run the preserved ``inside_part`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().inside_part(other)

    def outside_part(self, other):
        """Run the preserved ``outside_part`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().outside_part(other)

    def centers(self, length, fraction=0.0):
        """Run the preserved ``centers`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().centers(length, fraction)

    def start_segments(self, length, fraction=0.0):
        """Run the preserved ``start_segments`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().start_segments(length, fraction)

    def end_segments(self, length, fraction=0.0):
        """Run the preserved ``end_segments`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().end_segments(length, fraction)

    def smoothed(self, d, hv_keep=False):
        """Run the preserved ``smoothed`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().smoothed(d, hv_keep)

    def rounded_corners(self, inner, outer, points):
        """Run the preserved ``rounded_corners`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().rounded_corners(inner, outer, points)

    def moved(self, dx, dy):
        """Run the preserved ``moved`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().moved(dx, dy)

    def move(self, dx, dy):
        """Run the preserved ``move`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().move(dx, dy)

    def transformed(self, rotation=0.0, magnification=1.0, mirror=False, dx=0.0, dy=0.0):
        """Run the preserved ``transformed`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().transformed(rotation, magnification, mirror, dx, dy)

    def rotated(self, degrees):
        """Run the preserved ``rotated`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().rotated(degrees)

    def rotate(self, degrees):
        """Run the preserved ``rotate`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().rotate(degrees)

    def scaled(self, factor):
        """Run the preserved ``scaled`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().scaled(factor)

    def snapped(self, *grids):
        """Run the preserved ``snapped`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().snapped(*grids)

    def snap(self, *grids):
        """Run the preserved ``snap`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().snap(*grids)

    def extent_refs(self, *args):
        """Run the preserved ``extent_refs`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().extent_refs(*args)

    def intersections(self, other):
        """Run the preserved ``intersections`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().intersections(other)

    def middle(self):
        """Run the preserved ``middle`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().middle()

    def extents(self):
        """Run the preserved ``extents`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().extents()

    def holes(self):
        """Run the preserved ``holes`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().holes()

    def corners(self, *bounds):
        """Run the preserved ``corners`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().corners(*bounds)

    def extended(self, *offsets, **named):
        """Run the preserved ``extended`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().extended(*offsets, **named)

    def extended_in(self, distance):
        """Run the preserved ``extended_in`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().extended_in(distance)

    def extended_out(self, distance):
        """Run the preserved ``extended_out`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().extended_out(distance)

    def hulls(self):
        """Run the preserved ``hulls`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().hulls()

    def sized(self, *args):
        """Run the preserved ``sized`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().sized(*args)


PolygonBuildMixin.__doc__ = _bodies.PolygonBuildMixin.__doc__
PolygonBuildMixin.from_rings.__func__.__doc__ = _bodies.PolygonBuildMixin.from_rings.__doc__
PolygonBuildMixin.join.__doc__ = _bodies.PolygonBuildMixin.join.__doc__
PolygonBuildMixin.__and__.__doc__ = _bodies.PolygonBuildMixin.__and__.__doc__
PolygonBuildMixin.__sub__.__doc__ = _bodies.PolygonBuildMixin.__sub__.__doc__
PolygonBuildMixin.__add__.__doc__ = _bodies.PolygonBuildMixin.__add__.__doc__
PolygonBuildMixin.__or__.__doc__ = _bodies.PolygonBuildMixin.__or__.__doc__
PolygonBuildMixin.and_.__doc__ = _bodies.PolygonBuildMixin.and_.__doc__
PolygonBuildMixin.not_.__doc__ = _bodies.PolygonBuildMixin.not_.__doc__
PolygonBuildMixin.or_.__doc__ = _bodies.PolygonBuildMixin.or_.__doc__
PolygonBuildMixin.xor.__doc__ = _bodies.PolygonBuildMixin.xor.__doc__
PolygonBuildMixin.andnot.__doc__ = _bodies.PolygonBuildMixin.andnot.__doc__
PolygonBuildMixin.fill.__doc__ = _bodies.PolygonBuildMixin.fill.__doc__
PolygonBuildMixin.fill_with_left.__doc__ = _bodies.PolygonBuildMixin.fill_with_left.__doc__
PolygonBuildMixin.inside_part.__doc__ = _bodies.PolygonBuildMixin.inside_part.__doc__
PolygonBuildMixin.outside_part.__doc__ = _bodies.PolygonBuildMixin.outside_part.__doc__
PolygonBuildMixin.centers.__doc__ = _bodies.PolygonBuildMixin.centers.__doc__
PolygonBuildMixin.start_segments.__doc__ = _bodies.PolygonBuildMixin.start_segments.__doc__
PolygonBuildMixin.end_segments.__doc__ = _bodies.PolygonBuildMixin.end_segments.__doc__
PolygonBuildMixin.smoothed.__doc__ = _bodies.PolygonBuildMixin.smoothed.__doc__
PolygonBuildMixin.rounded_corners.__doc__ = _bodies.PolygonBuildMixin.rounded_corners.__doc__
PolygonBuildMixin.moved.__doc__ = _bodies.PolygonBuildMixin.moved.__doc__
PolygonBuildMixin.move.__doc__ = _bodies.PolygonBuildMixin.move.__doc__
PolygonBuildMixin.transformed.__doc__ = _bodies.PolygonBuildMixin.transformed.__doc__
PolygonBuildMixin.rotated.__doc__ = _bodies.PolygonBuildMixin.rotated.__doc__
PolygonBuildMixin.rotate.__doc__ = _bodies.PolygonBuildMixin.rotate.__doc__
PolygonBuildMixin.scaled.__doc__ = _bodies.PolygonBuildMixin.scaled.__doc__
PolygonBuildMixin.snapped.__doc__ = _bodies.PolygonBuildMixin.snapped.__doc__
PolygonBuildMixin.snap.__doc__ = _bodies.PolygonBuildMixin.snap.__doc__
PolygonBuildMixin.extent_refs.__doc__ = _bodies.PolygonBuildMixin.extent_refs.__doc__
PolygonBuildMixin.intersections.__doc__ = _bodies.PolygonBuildMixin.intersections.__doc__
PolygonBuildMixin.middle.__doc__ = _bodies.PolygonBuildMixin.middle.__doc__
PolygonBuildMixin.extents.__doc__ = _bodies.PolygonBuildMixin.extents.__doc__
PolygonBuildMixin.holes.__doc__ = _bodies.PolygonBuildMixin.holes.__doc__
PolygonBuildMixin.corners.__doc__ = _bodies.PolygonBuildMixin.corners.__doc__
PolygonBuildMixin.extended.__doc__ = _bodies.PolygonBuildMixin.extended.__doc__
PolygonBuildMixin.extended_in.__doc__ = _bodies.PolygonBuildMixin.extended_in.__doc__
PolygonBuildMixin.extended_out.__doc__ = _bodies.PolygonBuildMixin.extended_out.__doc__
PolygonBuildMixin.hulls.__doc__ = _bodies.PolygonBuildMixin.hulls.__doc__
PolygonBuildMixin.sized.__doc__ = _bodies.PolygonBuildMixin.sized.__doc__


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
