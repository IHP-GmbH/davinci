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
"""Property interface over compiled contiguous numeric and string stores."""

from davinci._kernel import P2Props as Props
from davinci._kernel import port_p2_property_column, port_p2_property_list

__all__ = ["Props", "joined_props"]
NUMBER, STRING = "number", "string"


def _as_column(values, size):
    """Validate a caller's column or broadcast its scalar in native code.

    Parameters
    ----------
    values : object
        A number, string or caller-owned column.
    size : int
        Required row count.
    """
    return port_p2_property_column(values, size)


def _as_list(column):
    """Export a column at the public interface.

    Parameters
    ----------
    column : numpy.ndarray
        Numeric or string values.
    """
    return port_p2_property_list(column)


def joined_props(left, right):
    """Both operands' property columns, stacked in the join's row order.

    Parameters
    ----------
    left, right : davinci.layer.Layer
        The two operands, in the order their rows come out.

    Returns
    -------
    davinci.props.Props
        One store of ``left.size + right.size`` rows. A name only one
        side carries is ABSENT on the other's rows, which is what makes
        a later ``merged_props`` take the value that exists.
    """
    mine = left._props if left._props is not None else Props(left.size)
    theirs = right._props if right._props is not None else Props(right.size)
    return mine.concat(theirs)
