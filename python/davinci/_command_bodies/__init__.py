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
"""The commands' interface: each command's signature, documentation and argument checks.

Every command is answered by the C++ route (``davinci.cpproute``). The
methods here are what a call reaches when the route's own method cannot
take it -- a keyword it does not read, a wrong arity, an argument of the
wrong kind or value: they check the call and refuse it in the command's
own words. A well-formed call that reaches one (no C++ method answers
that form) raises :class:`Unanswered`, which names the command.
"""

__all__ = ["Unanswered", "unanswered"]


class Unanswered(NotImplementedError):
    """A well-formed call no C++ method of the engine answers."""


def unanswered(name):
    """The exception for a well-formed call of ``name`` nothing answers.

    Parameters
    ----------
    name : str
        The command, as the deck spells it.

    Returns
    -------
    Unanswered
        To raise: ``raise unanswered("centers")``.
    """
    return Unanswered(f"{name}: this form of the call has no answer in this engine")
