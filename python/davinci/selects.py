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
"""Registration facade for the ``selects`` family."""

from __future__ import annotations

from davinci._command_bodies import selects as _bodies

Pattern = _bodies.Pattern
OutputMode = _bodies.OutputMode
as_boxes = _bodies.as_boxes
as_dots = _bodies.as_dots
TEXT_BOX_DBU = _bodies.TEXT_BOX_DBU
text = _bodies.text
pattern = _bodies.pattern
_text_args = _bodies._text_args


class RowSelectsMixin(_bodies.RowSelectsMixin):
    """Public selects commands over preserved bodies."""

    __slots__ = ()

    def _edges_read_merged(self):
        """This edge receiver as the edge selectors read it: MERGED.

        Returns
        -------
        Layer
            ``self`` when its rows are read as they stand -- a ``raw()``
            layer, or one whose rows are merged edges already
            (``davinci.layer.edges_known_merged``) -- and otherwise
            its merged edges, :meth:`davinci.layer.Layer.merged` (the
            geometry core's merge).

        Notes
        -----
        THE REFERENCE READS AN EDGE RECEIVER MERGED before ``with_length``,
        ``without_length``, ``interacting`` and ``not_interacting`` --
        measured on KLayout 0.30.9 (``data/edge_receiver_merged``): two
        abutting 500-unit halves are one 1000-unit edge to a length window,
        an edge and its reverse cancel, a repeated edge is one edge, and a
        polygon's edge that another polygon's vertex touches at a point --
        which ``to_edges`` splits there, as the reference's own ``edges``
        does -- is read whole again. Its ``raw`` mode switches that off,
        and so does ``raw()`` here.

        THE ANSWER IS THEN A SELECTION OF THE MERGED EDGES: a new owner's
        rows, not the receiver's, wherever the merge changed something.
        """
        from davinci.layer import edges_known_merged

        if self.is_raw() or edges_known_merged(self):
            return self
        return self.merged()

    def interacting(self, other, *counts):
        """Run the preserved ``interacting`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().interacting(other, *counts)

    def not_interacting(self, other, *counts):
        """Run the preserved ``not_interacting`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_interacting(other, *counts)

    def overlapping(self, other):
        """Run the preserved ``overlapping`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().overlapping(other)

    def not_overlapping(self, other):
        """Run the preserved ``not_overlapping`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_overlapping(other)

    def outside(self, other):
        """Run the preserved ``outside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().outside(other)

    def not_outside(self, other):
        """Run the preserved ``not_outside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_outside(other)

    def not_inside(self, other):
        """Run the preserved ``not_inside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_inside(other)

    def select_inside(self, other):
        """Run the preserved ``select_inside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_inside(other)

    def select_not_inside(self, other):
        """Run the preserved ``select_not_inside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_not_inside(other)

    def not_covering(self, other, *counts):
        """Run the preserved ``not_covering`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_covering(other, *counts)

    def not_in(self, other):
        """Run the preserved ``not_in`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().not_in(other)

    def non_rectangles(self):
        """Run the preserved ``non_rectangles`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().non_rectangles()

    def with_holes(self, *bounds):
        """Run the preserved ``with_holes`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_holes(*bounds)

    def with_bbox_max(self, *bounds):
        """Run the preserved ``with_bbox_max`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_bbox_max(*bounds)

    def with_bbox_min(self, *bounds):
        """Run the preserved ``with_bbox_min`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_bbox_min(*bounds)

    def with_bbox_width(self, *bounds):
        """Run the preserved ``with_bbox_width`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_bbox_width(*bounds)

    def with_perimeter(self, *bounds):
        """Run the preserved ``with_perimeter`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_perimeter(*bounds)

    def without_perimeter(self, *bounds):
        """Run the preserved ``without_perimeter`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_perimeter(*bounds)

    def without_area(self, *bounds):
        """Run the preserved ``without_area`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_area(*bounds)

    def without_bbox_max(self, *bounds):
        """Run the preserved ``without_bbox_max`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_bbox_max(*bounds)

    def without_bbox_min(self, *bounds):
        """Run the preserved ``without_bbox_min`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_bbox_min(*bounds)

    def without_bbox_width(self, *bounds):
        """Run the preserved ``without_bbox_width`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_bbox_width(*bounds)

    def with_area_ratio(self, *bounds):
        """Run the preserved ``with_area_ratio`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_area_ratio(*bounds)

    def without_area_ratio(self, *bounds):
        """Run the preserved ``without_area_ratio`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_area_ratio(*bounds)

    def area_ratio(self, *bounds):
        """Run the preserved ``area_ratio`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().area_ratio(*bounds)

    def with_bbox_aspect_ratio(self, *bounds):
        """Run the preserved ``with_bbox_aspect_ratio`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_bbox_aspect_ratio(*bounds)

    def without_bbox_aspect_ratio(self, *bounds):
        """Run the preserved ``without_bbox_aspect_ratio`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_bbox_aspect_ratio(*bounds)

    def bbox_aspect_ratio(self, *bounds):
        """Run the preserved ``bbox_aspect_ratio`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().bbox_aspect_ratio(*bounds)

    def with_relative_height(self, *bounds):
        """Run the preserved ``with_relative_height`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_relative_height(*bounds)

    def without_relative_height(self, *bounds):
        """Run the preserved ``without_relative_height`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_relative_height(*bounds)

    def with_bbox_height(self, *bounds):
        """Run the preserved ``with_bbox_height`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_bbox_height(*bounds)

    def without_bbox_height(self, *bounds):
        """Run the preserved ``without_bbox_height`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_bbox_height(*bounds)

    def without_holes(self, *bounds):
        """Run the preserved ``without_holes`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_holes(*bounds)

    def squares(self):
        """Run the preserved ``squares`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().squares()

    def non_squares(self):
        """Run the preserved ``non_squares`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().non_squares()

    def rectangles(self):
        """Run the preserved ``rectangles`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().rectangles()

    def rectilinear(self):
        """Run the preserved ``rectilinear`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().rectilinear()

    def non_rectilinear(self):
        """Run the preserved ``non_rectilinear`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().non_rectilinear()

    def covering(self, other, *counts):
        """Run the preserved ``covering`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().covering(other, *counts)

    def inside(self, other):
        """Run the preserved ``inside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().inside(other)

    def in_(self, other):
        """Run the preserved ``in_`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().in_(other)

    def with_angle(self, *args):
        """Run the preserved ``with_angle`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_angle(*args)

    def without_angle(self, *args):
        """Run the preserved ``without_angle`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_angle(*args)

    def with_length(self, *bounds, both=False):
        """Run the preserved ``with_length`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_length(*bounds, both=both)

    def without_length(self, *bounds, both=False):
        """Run the preserved ``without_length`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_length(*bounds, both=both)

    def with_distance(self, *bounds):
        """Run the preserved ``with_distance`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_distance(*bounds)

    def without_distance(self, *bounds):
        """Run the preserved ``without_distance`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_distance(*bounds)

    def with_internal_angle(self, *bounds):
        """Run the preserved ``with_internal_angle`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().with_internal_angle(*bounds)

    def without_internal_angle(self, *bounds):
        """Run the preserved ``without_internal_angle`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().without_internal_angle(*bounds)

    def texts(self, *args):
        """Run the preserved ``texts`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().texts(*args)

    def texts_not(self, *args):
        """Run the preserved ``texts_not`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().texts_not(*args)


RowSelectsMixin.__doc__ = _bodies.RowSelectsMixin.__doc__
RowSelectsMixin.interacting.__doc__ = _bodies.RowSelectsMixin.interacting.__doc__
RowSelectsMixin.not_interacting.__doc__ = _bodies.RowSelectsMixin.not_interacting.__doc__
RowSelectsMixin.overlapping.__doc__ = _bodies.RowSelectsMixin.overlapping.__doc__
RowSelectsMixin.not_overlapping.__doc__ = _bodies.RowSelectsMixin.not_overlapping.__doc__
RowSelectsMixin.outside.__doc__ = _bodies.RowSelectsMixin.outside.__doc__
RowSelectsMixin.not_outside.__doc__ = _bodies.RowSelectsMixin.not_outside.__doc__
RowSelectsMixin.not_inside.__doc__ = _bodies.RowSelectsMixin.not_inside.__doc__
RowSelectsMixin.select_inside.__doc__ = _bodies.RowSelectsMixin.select_inside.__doc__
RowSelectsMixin.select_not_inside.__doc__ = _bodies.RowSelectsMixin.select_not_inside.__doc__
RowSelectsMixin.not_covering.__doc__ = _bodies.RowSelectsMixin.not_covering.__doc__
RowSelectsMixin.not_in.__doc__ = _bodies.RowSelectsMixin.not_in.__doc__
RowSelectsMixin.non_rectangles.__doc__ = _bodies.RowSelectsMixin.non_rectangles.__doc__
RowSelectsMixin.with_holes.__doc__ = _bodies.RowSelectsMixin.with_holes.__doc__
RowSelectsMixin.with_bbox_max.__doc__ = _bodies.RowSelectsMixin.with_bbox_max.__doc__
RowSelectsMixin.with_bbox_min.__doc__ = _bodies.RowSelectsMixin.with_bbox_min.__doc__
RowSelectsMixin.with_bbox_width.__doc__ = _bodies.RowSelectsMixin.with_bbox_width.__doc__
RowSelectsMixin.with_perimeter.__doc__ = _bodies.RowSelectsMixin.with_perimeter.__doc__
RowSelectsMixin.without_perimeter.__doc__ = _bodies.RowSelectsMixin.without_perimeter.__doc__
RowSelectsMixin.without_area.__doc__ = _bodies.RowSelectsMixin.without_area.__doc__
RowSelectsMixin.without_bbox_max.__doc__ = _bodies.RowSelectsMixin.without_bbox_max.__doc__
RowSelectsMixin.without_bbox_min.__doc__ = _bodies.RowSelectsMixin.without_bbox_min.__doc__
RowSelectsMixin.without_bbox_width.__doc__ = _bodies.RowSelectsMixin.without_bbox_width.__doc__
RowSelectsMixin.with_area_ratio.__doc__ = _bodies.RowSelectsMixin.with_area_ratio.__doc__
RowSelectsMixin.without_area_ratio.__doc__ = _bodies.RowSelectsMixin.without_area_ratio.__doc__
RowSelectsMixin.area_ratio.__doc__ = _bodies.RowSelectsMixin.area_ratio.__doc__
RowSelectsMixin.with_bbox_aspect_ratio.__doc__ = _bodies.RowSelectsMixin.with_bbox_aspect_ratio.__doc__
RowSelectsMixin.without_bbox_aspect_ratio.__doc__ = _bodies.RowSelectsMixin.without_bbox_aspect_ratio.__doc__
RowSelectsMixin.bbox_aspect_ratio.__doc__ = _bodies.RowSelectsMixin.bbox_aspect_ratio.__doc__
RowSelectsMixin.with_relative_height.__doc__ = _bodies.RowSelectsMixin.with_relative_height.__doc__
RowSelectsMixin.without_relative_height.__doc__ = _bodies.RowSelectsMixin.without_relative_height.__doc__
RowSelectsMixin.with_bbox_height.__doc__ = _bodies.RowSelectsMixin.with_bbox_height.__doc__
RowSelectsMixin.without_bbox_height.__doc__ = _bodies.RowSelectsMixin.without_bbox_height.__doc__
RowSelectsMixin.without_holes.__doc__ = _bodies.RowSelectsMixin.without_holes.__doc__
RowSelectsMixin.squares.__doc__ = _bodies.RowSelectsMixin.squares.__doc__
RowSelectsMixin.non_squares.__doc__ = _bodies.RowSelectsMixin.non_squares.__doc__
RowSelectsMixin.rectangles.__doc__ = _bodies.RowSelectsMixin.rectangles.__doc__
RowSelectsMixin.rectilinear.__doc__ = _bodies.RowSelectsMixin.rectilinear.__doc__
RowSelectsMixin.non_rectilinear.__doc__ = _bodies.RowSelectsMixin.non_rectilinear.__doc__
RowSelectsMixin.covering.__doc__ = _bodies.RowSelectsMixin.covering.__doc__
RowSelectsMixin.inside.__doc__ = _bodies.RowSelectsMixin.inside.__doc__
RowSelectsMixin.in_.__doc__ = _bodies.RowSelectsMixin.in_.__doc__
RowSelectsMixin.with_angle.__doc__ = _bodies.RowSelectsMixin.with_angle.__doc__
RowSelectsMixin.without_angle.__doc__ = _bodies.RowSelectsMixin.without_angle.__doc__
RowSelectsMixin.with_length.__doc__ = _bodies.RowSelectsMixin.with_length.__doc__
RowSelectsMixin.without_length.__doc__ = _bodies.RowSelectsMixin.without_length.__doc__
RowSelectsMixin.with_distance.__doc__ = _bodies.RowSelectsMixin.with_distance.__doc__
RowSelectsMixin.without_distance.__doc__ = _bodies.RowSelectsMixin.without_distance.__doc__
RowSelectsMixin.with_internal_angle.__doc__ = _bodies.RowSelectsMixin.with_internal_angle.__doc__
RowSelectsMixin.without_internal_angle.__doc__ = _bodies.RowSelectsMixin.without_internal_angle.__doc__
RowSelectsMixin.texts.__doc__ = _bodies.RowSelectsMixin.texts.__doc__
RowSelectsMixin.texts_not.__doc__ = _bodies.RowSelectsMixin.texts_not.__doc__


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
