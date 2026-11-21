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
"""The expression language `evaluate`, `selected_if` and `evaluate_nets` read.

WHY THIS EXISTS AT ALL. Three of the reference's commands take their
work as a STRING -- `put('ar', area(m)/area)`, `value('has_diode') == 0
&& value('AR') >= 500` -- so a deck's rule is not a call this engine
can dispatch, it is a program this engine has to run. IHP's antenna
deck is written entirely in it.

The Python interface parses a typed tree and binds lazy property and
measurement columns. One compiled program evaluates whole columns in C++
with OpenMP, including local bindings and the put/skip side effects.
The NumPy reference implementation in the test suite is
kept only as the reference the compiled program is tested against; no
command runs it.

A MISSING PROPERTY IS NaN AND THAT IS THE FEATURE. The reference
answers FALSE for every comparison against a property the row does not
carry -- measured, both `value('B') == 0` and `value('B') >= 1.0`
select nothing -- and IEEE says exactly the same about NaN. So the
representation gives the reference's answer without a special case.

WHAT IS SUPPORTED IS A CLOSED LIST, and everything outside it RAISES
rather than being quietly approximated. The list is the language the
ported decks actually write plus what makes it whole:

    var NAME = expr ; expr ; ...     declarations and sequencing
    numbers, 'single' and "double" quoted strings
    + - * / %  unary - +             arithmetic
    == != < <= > >=                  comparison
    && || !                          logic
    cond ? a : b                     the ternary
    value('name'), NAME              a property, both spellings
    put('name', v), skip(f), skip    the two side effects
    shape.area, shape.perimeter      per-row geometry
    shape.bbox.width/.height
    area, area(sym)                  per-NET geometry, in evaluate_nets
    perimeter, perimeter(sym)

THE TRANSFORMATION-VARIANT HINTS ARE ACCEPTED AND IGNORED. A deck
writes `scales("put('a', shape.area)")` so that KLayout forms a cell
variant per magnification; this surface is FLAT, there are no cell
variants to form, and the hinted and unhinted forms of an expression
are the same program here. Stripping the wrapper is what lets a deck
line be copied across unchanged. It is also, measured, the safer
reading: in the reference, one `aniso_and_scales` anywhere in a run
perturbs every LATER expression's numeric literals -- `put('A', 2)`
reads back 1.9999999999999996 -- and nothing here can inherit that.

NO LOOPS. The parser is recursive descent and its left-associative
chains recurse on their own tail rather than iterating, so the only
repetition in this module is over an expression's own tokens, which
`re.findall` does natively.
"""

from __future__ import annotations

import re


__all__ = ["Program", "compile_expression"]

# One regex, one pass: `findall` returns the token list with no loop
# of ours. Order matters -- the two-character operators come before
# the one-character ones, or `<=` would tokenise as `<` then `=`.
_TOKEN = re.compile(r"""
    (?P<space>\s+)
  | (?P<number>\d+\.\d*(?:[eE][-+]?\d+)?
             | \.\d+(?:[eE][-+]?\d+)?
             | \d+(?:[eE][-+]?\d+)?)
  | (?P<string>'[^']*'|"[^"]*")
  | (?P<name>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op><=|>=|==|!=|&&|\|\||[-+*/%<>!?:;.,()=])
  | (?P<bad>.)
""", re.VERBOSE)

# The three hints a deck may wrap a whole expression in. See the
# module docstring for why they are stripped rather than honoured.
HINTS = ("scales", "aniso", "aniso_and_scales")

# Left-associative binary operators, tightest binding last. Each tier
# is one `_binary` level in the parser.
_TIERS = (("||",), ("&&",), ("==", "!="), ("<", "<=", ">", ">="),
          ("+", "-"), ("*", "/", "%"))


class ExpressionError(ValueError):
    """A malformed expression, or one using something not supported."""


class _Token:
    """One lexical token: what kind it is and what it says.

    Parameters
    ----------
    kind : str
        ``number``, ``string``, ``name`` or ``op``.
    text : str
        The token's own text.
    """

    __slots__ = ("kind", "text")

    def __init__(self, kind, text):
        """Store the two fields.

        Parameters
        ----------
        kind, text : str
            As above.
        """
        self.kind, self.text = kind, text

    def __repr__(self):
        """A short form for a parse error.

        Returns
        -------
        str
            The token's text in quotes.
        """
        return repr(self.text)


def _tokens(text):
    """One expression's tokens, whitespace dropped.

    Parameters
    ----------
    text : str
        The expression.

    Returns
    -------
    list of _Token
        In source order.

    Raises
    ------
    ExpressionError
        On a character the language has no token for.
    """
    found = _TOKEN.findall(text)
    kinds = ("space", "number", "string", "name", "op", "bad")
    rows = [(k, v) for row in found                   # loop-ok: args
            for k, v in zip(kinds, row) if v != ""]
    bad = [v for k, v in rows if k == "bad"]          # loop-ok: args
    if bad:
        raise ExpressionError(f"unexpected character {bad[0]!r} in "
                              f"expression")
    return [_Token(k, v) for k, v in rows              # loop-ok: args
            if k != "space"]


# --------------------------------------------------------------- the AST
#
# A node is a plain tuple whose first element names it. There are nine
# shapes and the evaluator is one dispatch table over them, which is
# smaller and easier to read than nine classes with one method each.


class _Parser:
    """Recursive-descent parser for the supported grammar.

    Parameters
    ----------
    toks : list of _Token
        From :func:`_tokens`.
    """

    __slots__ = ("toks", "pos")

    def __init__(self, toks):
        """Start at the first token.

        Parameters
        ----------
        toks : list of _Token
            The token list.
        """
        self.toks, self.pos = toks, 0

    # ---------------------------------------------------------- plumbing

    def peek(self):
        """The next token without consuming it.

        Returns
        -------
        _Token or None
            None at the end of the input.
        """
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def at(self, *texts):
        """Whether the next token is one of these operators.

        Parameters
        ----------
        *texts : str
            Operator spellings.

        Returns
        -------
        bool
            True when it matches.
        """
        tok = self.peek()
        return tok is not None and tok.kind == "op" and tok.text in texts

    def take(self, *texts):
        """Consume the next token, requiring it to be one of these.

        Parameters
        ----------
        *texts : str
            Acceptable spellings; empty accepts anything.

        Returns
        -------
        _Token
            The consumed token.

        Raises
        ------
        ExpressionError
            On the end of input or the wrong token.
        """
        tok = self.peek()
        if tok is None:
            raise ExpressionError(f"expression ends where "
                                  f"{' or '.join(texts) or 'a token'} "
                                  f"was expected")
        if texts and tok.text not in texts:
            raise ExpressionError(f"expected {' or '.join(texts)}, got "
                                  f"{tok.text!r}")
        self.pos += 1
        return tok

    # ----------------------------------------------------------- grammar

    def program(self):
        """The whole input: statements separated by ``;``.

        Returns
        -------
        tuple
            A ``("seq", [statement, ...])`` node.
        """
        stmts = self._statements([])
        if self.peek() is not None:
            raise ExpressionError(f"trailing {self.peek()!r} in expression")
        return ("seq", stmts)

    def _statements(self, done):
        """One statement, then whatever follows a ``;``.

        Parameters
        ----------
        done : list
            The statements parsed so far.

        Returns
        -------
        list
            All of them.
        """
        done = done + [self.statement()]
        if not self.at(";"):
            return done
        self.take(";")
        if self.peek() is None:
            return done
        return self._statements(done)

    def statement(self):
        """A ``var`` declaration or a bare expression.

        Returns
        -------
        tuple
            A ``("var", name, node)`` or an expression node.
        """
        tok = self.peek()
        if tok is not None and tok.kind == "name" and tok.text == "var":
            self.take("var")
            name = self.take()
            if name.kind != "name":
                raise ExpressionError(f"var needs a name, got {name!r}")
            self.take("=")
            return ("var", name.text, self.ternary())
        return self.ternary()

    def ternary(self):
        """``cond ? a : b``, or the condition alone.

        Returns
        -------
        tuple
            A ``("if", cond, a, b)`` node or the condition's.
        """
        cond = self.binary(0)
        if not self.at("?"):
            return cond
        self.take("?")
        yes = self.ternary()
        self.take(":")
        return ("if", cond, yes, self.ternary())

    def binary(self, tier):
        """One precedence tier, left-associative.

        Parameters
        ----------
        tier : int
            Index into :data:`_TIERS`; past the end is a unary.

        Returns
        -------
        tuple
            The node.
        """
        if tier >= len(_TIERS):
            return self.unary()
        return self._chain(tier, self.binary(tier + 1))

    def _chain(self, tier, left):
        """The rest of one left-associative chain, by tail recursion.

        Parameters
        ----------
        tier : int
            The tier being parsed.
        left : tuple
            What has been folded so far.

        Returns
        -------
        tuple
            The folded node.

        Notes
        -----
        RECURSION, NOT A `while`. Folding `a - b - c` left needs
        repetition, and a loop here would be a loop over an operand
        count -- so the fold recurses on its own tail instead, which
        says the same thing and keeps this module free of loops.
        """
        if not self.at(*_TIERS[tier]):
            return left
        op = self.take().text
        right = self.binary(tier + 1)
        return self._chain(tier, ("bin", op, left, right))

    def unary(self):
        """A prefix ``!``, ``-`` or ``+``, or a postfix.

        Returns
        -------
        tuple
            The node.
        """
        if self.at("!", "-", "+"):
            op = self.take().text
            return ("un", op, self.unary())
        return self.postfix()

    def postfix(self):
        """A primary followed by any number of ``.name`` accesses.

        Returns
        -------
        tuple
            The node.
        """
        return self._attrs(self.primary())

    def _attrs(self, base):
        """The rest of a dotted chain, by tail recursion.

        Parameters
        ----------
        base : tuple
            What has been parsed so far.

        Returns
        -------
        tuple
            An ``("attr", base, name)`` chain.
        """
        if not self.at("."):
            return base
        self.take(".")
        name = self.take()
        if name.kind != "name":
            raise ExpressionError(f"expected a name after '.', got "
                                  f"{name!r}")
        return self._attrs(("attr", base, name.text))

    def primary(self):
        """A literal, a name, a call, or a parenthesised expression.

        Returns
        -------
        tuple
            The node.
        """
        if self.at("("):
            self.take("(")
            inner = self.ternary()
            self.take(")")
            return inner
        tok = self.take()
        if tok.kind == "number":
            return ("num", float(tok.text))
        if tok.kind == "string":
            return ("str", tok.text[1:-1])
        if tok.kind != "name":
            raise ExpressionError(f"unexpected {tok!r} in expression")
        if not self.at("("):
            return ("name", tok.text)
        self.take("(")
        args = [] if self.at(")") else self._args([])
        self.take(")")
        return ("call", tok.text, args)

    def _args(self, done):
        """A comma-separated argument list, by tail recursion.

        Parameters
        ----------
        done : list
            The arguments parsed so far.

        Returns
        -------
        list
            All of them.
        """
        done = done + [self.ternary()]
        if not self.at(","):
            return done
        self.take(",")
        return self._args(done)


def _strip_hint(text):
    """One expression with a transformation-variant wrapper removed.

    Parameters
    ----------
    text : str
        As the caller spelled it.

    Returns
    -------
    str
        The inner expression, or the input unchanged.

    Notes
    -----
    Only a WHOLE-expression wrapper around a single string literal is
    stripped, which is the only shape a deck writes. Anything else is
    left alone and will be parsed -- and refused -- as itself.
    """
    stripped = text.strip()
    for hint in HINTS:                                 # loop-ok: fixed
        head = hint + "("
        if not stripped.startswith(head) or not stripped.endswith(")"):
            continue
        inner = stripped[len(head):-1].strip()
        if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in "'\"":
            return inner[1:-1]
    return stripped


# ----------------------------------------------------------- evaluation


class Program:
    """A parsed expression, ready to run over a column context.

    Parameters
    ----------
    source : str
        The expression, hint stripped.
    tree : tuple
        Its AST.
    """

    __slots__ = ("source", "tree")

    def __init__(self, source, tree):
        """Store the source and its tree.

        Parameters
        ----------
        source : str
            The expression.
        tree : tuple
            Its AST.
        """
        self.source, self.tree = source, tree

    def run(self, context):
        """Evaluate the program against one context.

        Parameters
        ----------
        context : Context
            The columns and functions the expression may reach.

        Returns
        -------
        numpy.ndarray or float or str
            The last statement's value. ``put`` and ``skip`` have
            already written into the context.
        """
        from davinci import _kernel

        try:
            return _kernel.facade_expression_program(self.tree, context)
        except (ValueError, IndexError) as exc:
            raise ExpressionError(str(exc)) from exc

    def __repr__(self):
        """The source, for a failure message.

        Returns
        -------
        str
            ``Program(<source>)``.
        """
        return f"Program({self.source!r})"


def compile_expression(text):
    """Parse one expression string.

    Parameters
    ----------
    text : str
        The expression, optionally wrapped in a variant hint.

    Returns
    -------
    Program
        The parsed program.

    Raises
    ------
    ExpressionError
        On anything the language does not accept.
    """
    if not isinstance(text, str):
        raise ExpressionError(f"an expression is a string, got "
                              f"{type(text).__name__}")
    source = _strip_hint(text)
    return Program(source, _Parser(_tokens(source)).program())


def _expression_may_skip(text):
    """Whether an expression can execute the row-filter side effect.

    Parameters
    ----------
    text : str
        Expression source accepted by :func:`compile_expression`.

    Returns
    -------
    bool
        True when a bare or called ``skip`` node occurs in its AST.
    """
    return _tree_has_skip(compile_expression(text).tree)


def _tree_has_skip(node):
    """Find a ``skip`` node recursively in one parsed call tree.

    Parameters
    ----------
    node : object
        Tuple/list AST node or one of its scalar leaves.

    Returns
    -------
    bool
        True when this subtree contains a skip side effect.
    """
    if not isinstance(node, (tuple, list)):
        return False
    if len(node) > 1 and node[0] in ("call", "name") and node[1] == "skip":
        return True
    # loop-ok: args
    return any(_tree_has_skip(item) for item in node)


class Context:
    """What one expression may reach: columns, variables, side effects.

    Parameters
    ----------
    size : int
        Row count. Every column has this length.
    variables : dict
        Names the caller passed in, each one scalar.
    props : davinci.props.Props or None
        The row properties ``value()`` reads.
    scalars : dict
        Zero-argument geometry the expression may name -- ``area`` and
        ``perimeter`` for a net context, nothing for a plain one. A
        value may be a :class:`Deferred`, computed on its first read.
    keyed : dict
        One-argument geometry: ``{"area": {"m": column}}``; a column
        may be a :class:`Deferred` too.
    shape : collections.abc.Mapping
        Per-row shape measurements, by dotted name:
        ``{"area": col, "perimeter": col, "bbox.width": col, ...}``.
        Held as given, never copied, so a lazy mapping measures only
        the columns a program reads.

    Attributes
    ----------
    written : dict
        What ``put`` wrote, name to column.
    skipped : numpy.ndarray
        Boolean per row; True means the row is dropped.
    """

    __slots__ = ("size", "variables", "props", "scalars", "keyed",
                 "shape", "written", "skipped", "locals")

    def __init__(self, size, variables=None, props=None, scalars=None,
                 keyed=None, shape=None):
        """Bind the inputs and start with nothing written.

        Parameters
        ----------
        size : int
            Row count.
        variables, scalars, keyed : dict, optional
            As above; each is copied.
        shape : collections.abc.Mapping, optional
            As above; held, not copied.
        props : davinci.props.Props, optional
            The row properties.
        """
        self.size = int(size)
        self.variables = dict(variables or {})
        self.props = props
        self.scalars = dict(scalars or {})
        self.keyed = dict(keyed or {})
        # THE SHAPE MAPPING IS KEPT, NOT COPIED. A layer hands a lazy
        # mapping that measures a column on its first read; `dict()`
        # would read all five -- the perimeter splits every row's ring
        # into contours -- for a program that names none of them (the
        # IHP antenna's Ant.b/e/d/f filter stored values only, and the
        # copy was ~15 % of a deep-hierarchy run). The context only
        # reads it: `in`, `sorted()` and `[]`.
        self.shape = shape if shape is not None else {}
        self.written = {}
        from davinci import _kernel

        self.skipped = _kernel.facade_sequence(self.size, "bool")
        self.locals = {}


class Deferred:
    """A context column computed only if the program reads it.

    Parameters
    ----------
    make : callable
        ``() -> column``, called at most once.

    Notes
    -----
    A NET CONTEXT OFFERS MORE THAN A PROGRAM READS. ``area`` and
    ``perimeter`` are offered for the primary and for every secondary,
    and the perimeter is the dear one -- every merged ring split into
    its real contours -- while the IHP antenna deck reads areas alone,
    thirteen times. The value is the one an eager context would hold;
    only when it is computed changes.
    """

    __slots__ = ("_make",)

    def __init__(self, make):
        """Keep the callable.

        Parameters
        ----------
        make : callable
            As above.
        """
        self._make = make


def _column(table, name):
    """A context table's entry, computing a :class:`Deferred` one first.

    Parameters
    ----------
    table : dict
        ``Context.scalars`` or one of ``Context.keyed``'s tables.
    name : str
        A key the table holds.

    Returns
    -------
    object
        The value; a computed one replaces its :class:`Deferred` in the
        table, so a second read costs nothing.
    """
    value = table[name]
    if isinstance(value, Deferred):
        value = table[name] = value._make()          # noqa: SLF001
    return value


def _eval(node, ctx):
    """Execute a parsed expression through the native program.

    Returns
    -------
    object
        Native result with context writes and skipped rows applied.
    """
    from davinci.expressions import Program
    return Program("", node).run(ctx)


def _truth(value, size):
    """Bind a value to the compiled truth-column operation.

    Returns
    -------
    numpy.ndarray
        Boolean column owned by the native operation.
    """
    from davinci import _kernel

    return _kernel.facade_expression_truth(value, size)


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
