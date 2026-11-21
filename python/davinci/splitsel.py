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
"""Registration facade for the ``splitsel`` family."""

from __future__ import annotations

from davinci._command_bodies import splitsel as _bodies

__all__ = _bodies.__all__


class SelectSplitMixin(_bodies.SelectSplitMixin):
    """Public splitsel commands over preserved bodies."""

    __slots__ = ()

    def select_interacting(self, other, *counts):
        """Run the preserved ``select_interacting`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_interacting(other, *counts)

    def select_not_interacting(self, other, *counts):
        """Run the preserved ``select_not_interacting`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_not_interacting(other, *counts)

    def select_overlapping(self, other):
        """Run the preserved ``select_overlapping`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_overlapping(other)

    def select_not_overlapping(self, other):
        """Run the preserved ``select_not_overlapping`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_not_overlapping(other)

    def select_covering(self, other, *counts):
        """Run the preserved ``select_covering`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_covering(other, *counts)

    def select_not_covering(self, other, *counts):
        """Run the preserved ``select_not_covering`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_not_covering(other, *counts)

    def select_outside(self, other):
        """Run the preserved ``select_outside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_outside(other)

    def select_not_outside(self, other):
        """Run the preserved ``select_not_outside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().select_not_outside(other)

    def split_interacting(self, other, *counts):
        """Run the preserved ``split_interacting`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().split_interacting(other, *counts)

    def split_overlapping(self, other):
        """Run the preserved ``split_overlapping`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().split_overlapping(other)

    def split_covering(self, other, *counts):
        """Run the preserved ``split_covering`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().split_covering(other, *counts)

    def split_inside(self, other):
        """Run the preserved ``split_inside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().split_inside(other)

    def split_outside(self, other):
        """Run the preserved ``split_outside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().split_outside(other)

    def if_all(self, *conditions):
        """Run the preserved ``if_all`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().if_all(*conditions)

    def if_any(self, *conditions):
        """Run the preserved ``if_any`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().if_any(*conditions)

    def if_none(self, *conditions):
        """Run the preserved ``if_none`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().if_none(*conditions)

    def pull_interacting(self, other):
        """Run the preserved ``pull_interacting`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().pull_interacting(other)

    def pull_overlapping(self, other):
        """Run the preserved ``pull_overlapping`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().pull_overlapping(other)

    def pull_inside(self, other):
        """Run the preserved ``pull_inside`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().pull_inside(other)

    def in_and_out(self, other):
        """Run the preserved ``in_and_out`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().in_and_out(other)

    def inside_outside_part(self, other):
        """Run the preserved ``inside_outside_part`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return super().inside_outside_part(other)


SelectSplitMixin.__doc__ = _bodies.SelectSplitMixin.__doc__
SelectSplitMixin.select_interacting.__doc__ = _bodies.SelectSplitMixin.select_interacting.__doc__
SelectSplitMixin.select_not_interacting.__doc__ = _bodies.SelectSplitMixin.select_not_interacting.__doc__
SelectSplitMixin.select_overlapping.__doc__ = _bodies.SelectSplitMixin.select_overlapping.__doc__
SelectSplitMixin.select_not_overlapping.__doc__ = _bodies.SelectSplitMixin.select_not_overlapping.__doc__
SelectSplitMixin.select_covering.__doc__ = _bodies.SelectSplitMixin.select_covering.__doc__
SelectSplitMixin.select_not_covering.__doc__ = _bodies.SelectSplitMixin.select_not_covering.__doc__
SelectSplitMixin.select_outside.__doc__ = _bodies.SelectSplitMixin.select_outside.__doc__
SelectSplitMixin.select_not_outside.__doc__ = _bodies.SelectSplitMixin.select_not_outside.__doc__
SelectSplitMixin.split_interacting.__doc__ = _bodies.SelectSplitMixin.split_interacting.__doc__
SelectSplitMixin.split_overlapping.__doc__ = _bodies.SelectSplitMixin.split_overlapping.__doc__
SelectSplitMixin.split_covering.__doc__ = _bodies.SelectSplitMixin.split_covering.__doc__
SelectSplitMixin.split_inside.__doc__ = _bodies.SelectSplitMixin.split_inside.__doc__
SelectSplitMixin.split_outside.__doc__ = _bodies.SelectSplitMixin.split_outside.__doc__
SelectSplitMixin.if_all.__doc__ = _bodies.SelectSplitMixin.if_all.__doc__
SelectSplitMixin.if_any.__doc__ = _bodies.SelectSplitMixin.if_any.__doc__
SelectSplitMixin.if_none.__doc__ = _bodies.SelectSplitMixin.if_none.__doc__
SelectSplitMixin.pull_interacting.__doc__ = _bodies.SelectSplitMixin.pull_interacting.__doc__
SelectSplitMixin.pull_overlapping.__doc__ = _bodies.SelectSplitMixin.pull_overlapping.__doc__
SelectSplitMixin.pull_inside.__doc__ = _bodies.SelectSplitMixin.pull_inside.__doc__
SelectSplitMixin.in_and_out.__doc__ = _bodies.SelectSplitMixin.in_and_out.__doc__
SelectSplitMixin.inside_outside_part.__doc__ = _bodies.SelectSplitMixin.inside_outside_part.__doc__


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
