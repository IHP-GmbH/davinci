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
"""The NumPy column expression evaluator: the reference the compiled program is tested against."""

import numpy as np

from davinci.expressions import (ExpressionError, _column)


def _eval(node, ctx):
    """Evaluate one AST node.

    Parameters
    ----------
    node : tuple
        The node.
    ctx : Context
        The context.

    Returns
    -------
    numpy.ndarray or float or str
        Its value.
    """
    return _KINDS[node[0]](node, ctx)


def _seq(node, ctx):
    """Every statement in order; the value is the last one's.

    Parameters
    ----------
    node : tuple
        A ``seq`` node.
    ctx : Context
        The context.

    Returns
    -------
    object
        The last statement's value, or 0.0 for an empty program.
    """
    values = [_eval(stmt, ctx) for stmt in node[1]]    # loop-ok: args
    return values[-1] if values else 0.0


def _var(node, ctx):
    """A ``var`` declaration; the value is what was bound.

    Parameters
    ----------
    node : tuple
        A ``var`` node.
    ctx : Context
        The context.

    Returns
    -------
    object
        The bound value.
    """
    value = _eval(node[2], ctx)
    ctx.locals[node[1]] = value
    return value


def _truth(value, size):
    """One value as a boolean column.

    Parameters
    ----------
    value : object
        A column, a number or a string.
    size : int
        Row count, for broadcasting a scalar.

    Returns
    -------
    numpy.ndarray
        Boolean, one per row. NaN is FALSE, which is what makes a
        missing property compare false the way the reference does.
    """
    arr = np.asarray(value)
    if arr.dtype == object:
        # None is false and so is the empty string, both by elementwise
        # comparison -- there is no row loop here.
        out = np.not_equal(arr, None) & np.not_equal(arr, "")
    elif arr.dtype == bool:
        out = arr
    else:
        out = np.nan_to_num(arr.astype(np.float64), nan=0.0) != 0.0
    return np.broadcast_to(out, (size,)) if out.ndim == 0 else out


def _numeric(value, where):
    """One value as a float column, refusing a string.

    Parameters
    ----------
    value : object
        A column or a scalar.
    where : str
        The operator, for the refusal.

    Returns
    -------
    numpy.ndarray or float
        The same value as floats.

    Raises
    ------
    ExpressionError
        If it holds strings.
    """
    if isinstance(value, str):
        raise ExpressionError(f"{where} needs a number, got a string")
    arr = np.asarray(value)
    if arr.dtype == object:
        raise ExpressionError(f"{where} needs a number, got a string "
                              f"property")
    return arr.astype(np.float64)


def _bin(node, ctx):
    """A binary operator.

    Parameters
    ----------
    node : tuple
        A ``bin`` node.
    ctx : Context
        The context.

    Returns
    -------
    numpy.ndarray
        The result column.
    """
    op = node[1]
    left = _eval(node[2], ctx)
    right = _eval(node[3], ctx)
    if op == "&&":
        return _truth(left, ctx.size) & _truth(right, ctx.size)
    if op == "||":
        return _truth(left, ctx.size) | _truth(right, ctx.size)
    if op in ("==", "!="):
        same = _equal(left, right)
        return same if op == "==" else ~same
    a, b = _numeric(left, op), _numeric(right, op)
    if op == "/":
        # A NET WITH NO PRIMARY AREA WOULD DIVIDE BY ZERO, and the
        # reference answers a ratio there rather than raising -- so
        # the divide is taken with numpy's own errors silenced and the
        # infinity or NaN carried, exactly as IEEE defines it.
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.true_divide(a, b)
    if op == "%":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.fmod(a, b)
    return _ARITH[op](a, b)


def _equal(left, right):
    """Equality, with a string on either side compared as text.

    Parameters
    ----------
    left, right : object
        The two operands.

    Returns
    -------
    numpy.ndarray
        Boolean.
    """
    a, b = np.asarray(left), np.asarray(right)
    if a.dtype == object or b.dtype == object or \
            a.dtype.kind == "U" or b.dtype.kind == "U":
        return np.asarray(a == b, dtype=bool)
    return a.astype(np.float64) == b.astype(np.float64)


def _un(node, ctx):
    """A prefix operator.

    Parameters
    ----------
    node : tuple
        A ``un`` node.
    ctx : Context
        The context.

    Returns
    -------
    numpy.ndarray
        The result column.
    """
    value = _eval(node[2], ctx)
    if node[1] == "!":
        return ~_truth(value, ctx.size)
    if node[1] == "-":
        return -_numeric(value, "unary -")
    return _numeric(value, "unary +")


def _if(node, ctx):
    """The ternary, both arms evaluated and selected between.

    Parameters
    ----------
    node : tuple
        An ``if`` node.
    ctx : Context
        The context.

    Returns
    -------
    numpy.ndarray
        The result column.

    Notes
    -----
    BOTH ARMS RUN. That is what a column evaluation means -- some rows
    take one arm and some the other, so both have to exist. Neither
    arm may have a side effect for that to be sound, and none can:
    ``put`` and ``skip`` are statements, and a ternary's arms are
    expressions.
    """
    cond = _truth(_eval(node[1], ctx), ctx.size)
    yes, no = _eval(node[2], ctx), _eval(node[3], ctx)
    if isinstance(yes, str) or isinstance(no, str) or \
            np.asarray(yes).dtype == object or \
            np.asarray(no).dtype == object:
        return np.where(cond, np.asarray(yes, dtype=object),
                        np.asarray(no, dtype=object))
    return np.where(cond, _numeric(yes, "?:"), _numeric(no, "?:"))


def _name(node, ctx):
    """A bare name: a local, a caller variable, then a property.

    Parameters
    ----------
    node : tuple
        A ``name`` node.
    ctx : Context
        The context.

    Returns
    -------
    object
        Its value.

    Raises
    ------
    ExpressionError
        When nothing carries that name.

    Notes
    -----
    THE ORDER IS EXPLICIT BEFORE IMPLICIT. A `var` binding wins, then
    a variable the caller passed, then the property shortcut the
    reference documents ("properties with well-formed names are
    available as variables ... as a shortcut"). A deck that names a
    variable after a property means the variable, which is the one it
    wrote down.
    """
    name = node[1]
    if name in ctx.locals:
        return ctx.locals[name]
    if name in ctx.variables:
        return ctx.variables[name]
    if name in ctx.scalars:
        return _column(ctx.scalars, name)
    if name == "skip":
        ctx.skipped |= True
        return True
    got = _property(ctx, name)
    if got is not None:
        return got
    raise ExpressionError(f"{name!r} is not a variable, a property or "
                          f"anything this expression language provides")


def _property(ctx, name):
    """One property column, or None when the name is unknown.

    Parameters
    ----------
    ctx : Context
        The context.
    name : str
        The property name.

    Returns
    -------
    numpy.ndarray or None
        The column.
    """
    if ctx.props is None:
        return None
    return ctx.props.column(name)


def _call(node, ctx):
    """A call: the two side effects, the property read, the geometry.

    Parameters
    ----------
    node : tuple
        A ``call`` node.
    ctx : Context
        The context.

    Returns
    -------
    object
        Its value.

    Raises
    ------
    ExpressionError
        For an unsupported function or the wrong argument count.
    """
    name, args = node[1], node[2]
    if name == "put":
        return _put(args, ctx)
    if name == "skip":
        flag = _truth(_eval(args[0], ctx), ctx.size) if args else \
            np.ones(ctx.size, dtype=bool)
        if len(args) > 1:
            raise ExpressionError("skip takes one argument at most")
        ctx.skipped = ctx.skipped | flag
        return flag
    if name == "value":
        if len(args) != 1:
            raise ExpressionError("value(name) takes exactly one name")
        key = _literal(args[0], "value")
        got = _property(ctx, key)
        return np.full(ctx.size, np.nan) if got is None else got
    if name in ctx.keyed:
        if len(args) != 1:
            raise ExpressionError(f"{name}(symbol) takes exactly one "
                                  f"symbol")
        return _keyed(ctx, name, args[0])
    raise ExpressionError(f"{name}() is not part of the expression "
                          f"language this engine implements")


def _keyed(ctx, name, arg):
    """One per-net measurement of a named secondary layer.

    Parameters
    ----------
    ctx : Context
        The context.
    name : str
        ``area`` or ``perimeter``.
    arg : tuple
        The argument node -- a bare symbol or a string.

    Returns
    -------
    numpy.ndarray
        The column.

    Raises
    ------
    ExpressionError
        When the symbol names no secondary layer.
    """
    key = arg[1] if arg[0] in ("name", "str") else None
    table = ctx.keyed[name]
    if key not in table:
        raise ExpressionError(f"{name}({key!r}): no secondary layer was "
                              f"given that name -- have "
                              f"{sorted(table)}")
    return _column(table, key)


def _put(args, ctx):
    """The ``put`` side effect.

    Parameters
    ----------
    args : list
        Its two argument nodes.
    ctx : Context
        The context.

    Returns
    -------
    object
        The value written, so ``put`` composes in an expression.

    Raises
    ------
    ExpressionError
        On the wrong arity or a non-literal name.
    """
    if len(args) != 2:
        raise ExpressionError("put(name, value) takes a name and a value")
    name = _literal(args[0], "put")
    value = _eval(args[1], ctx)
    ctx.written[name] = value
    return value


def _literal(node, where):
    """One argument that has to be a name spelled out in the source.

    Parameters
    ----------
    node : tuple
        The argument node.
    where : str
        The function, for the refusal.

    Returns
    -------
    str
        The name.

    Raises
    ------
    ExpressionError
        When it is computed rather than written down.
    """
    if node[0] in ("str", "name"):
        return node[1]
    raise ExpressionError(f"{where} needs a property name written out, "
                          f"not a computed one")


def _attr(node, ctx):
    """A dotted access, which is only ever ``shape.<something>``.

    Parameters
    ----------
    node : tuple
        An ``attr`` node.
    ctx : Context
        The context.

    Returns
    -------
    numpy.ndarray
        The measurement column.

    Raises
    ------
    ExpressionError
        For a measurement this engine does not provide.
    """
    path = _path(node)
    if path is None or path[0] != "shape":
        raise ExpressionError(f"{_spell(node)} is not something this "
                              f"expression language provides")
    key = ".".join(path[1:])
    if key not in ctx.shape:
        # loop-ok: fixed
        have = ["shape." + k for k in sorted(ctx.shape)]
        raise ExpressionError(
            f"shape.{key} is not a measurement this engine provides -- "
            f"have {have}")
    return ctx.shape[key]


def _path(node):
    """A dotted chain as a list of names, or None if it is not one.

    Parameters
    ----------
    node : tuple
        The node.

    Returns
    -------
    list of str or None
        The chain, root first.
    """
    if node[0] == "name":
        return [node[1]]
    if node[0] != "attr":
        return None
    head = _path(node[1])
    return None if head is None else head + [node[2]]


def _spell(node):
    """A node's dotted spelling, for a message.

    Parameters
    ----------
    node : tuple
        The node.

    Returns
    -------
    str
        Its source-ish form.
    """
    path = _path(node)
    return ".".join(path) if path else "that expression"


_ARITH = {"+": np.add, "-": np.subtract, "*": np.multiply,
          "<": np.less, "<=": np.less_equal,
          ">": np.greater, ">=": np.greater_equal}

_KINDS = {"seq": _seq, "var": _var, "bin": _bin, "un": _un, "if": _if,
          "name": _name, "call": _call, "attr": _attr,
          "num": lambda node, ctx: node[1],
          "str": lambda node, ctx: node[1]}
