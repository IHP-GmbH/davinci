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
"""Import the modules that live inside ``davinci._kernel``'s shared object.

``davinci._kernel`` is compiled from several Cython modules --
``_kernel.pyx`` and one ``_kernel_<part>.pyx`` per group of bindings -- so
that no generated C++ unit takes minutes on one core. They are linked into
ONE shared object, so the C++ kernel and its state exist once. Python finds
an extension module by its file, and a part has no file of its own:
:class:`KernelParts` answers ``davinci._kernel_<part>`` with ``_kernel``'s
file, where the part's ``PyInit__kernel_<part>`` is. The parts reach each
other (and ``davinci._kernel`` reaches them) through ordinary imports.
"""
import importlib.machinery
import importlib.util
import sys

PREFIX = "davinci._kernel_"


class KernelParts:
    """The meta path finder of the parts of ``davinci._kernel``."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        """The spec of a part: an extension module in ``_kernel``'s file.

        Parameters
        ----------
        fullname : str
            The module asked for.
        path : list of str or None
            The ``davinci`` package's ``__path__``.
        target : module or None
            Not used (the import system's own argument).

        Returns
        -------
        importlib.machinery.ModuleSpec or None
            None for any other module, or when ``davinci._kernel`` is not
            built as an extension.
        """
        del target
        if not fullname.startswith(PREFIX) or not path:
            return None
        kernel = importlib.machinery.PathFinder.find_spec("davinci._kernel", path)
        if kernel is None or not isinstance(kernel.loader, importlib.machinery.ExtensionFileLoader):
            return None
        loader = importlib.machinery.ExtensionFileLoader(fullname, kernel.origin)
        return importlib.util.spec_from_file_location(fullname, kernel.origin, loader=loader)


def install():
    """Put :class:`KernelParts` on ``sys.meta_path``, once.

    Returns
    -------
    None
    """
    if KernelParts not in sys.meta_path:
        sys.meta_path.append(KernelParts)
