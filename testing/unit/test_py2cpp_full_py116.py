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
"""Lowering of the scalar language and the shape measurement columns, against the preserved bodies."""

from collections import OrderedDict, defaultdict
from collections.abc import Mapping

import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.expressions import ExpressionError, compile_expression
from davinci.props import Props

from _numpy_evaluate_oracle import _Shape as ReferenceShape
from test_cpproute_distance import write_scene

ROWS = 40
MEASURES = ("area", "perimeter", "holes", "bbox.width", "bbox.height")


# ---------------------------------------------------------------- the preserved bodies (67173255)

def ref_emit(code, tag, word, value, children):
    code.append((tag, word, value, children))
    return len(code) - 1


def ref_shape(node):
    words = []
    while node[0] == "attr":
        words.append(node[2])
        node = node[1]
    word = ".".join(reversed(words))
    if node != ("name", "shape") or word not in MEASURES:
        raise ExpressionError("unknown shape measurement")
    return word


def ref_call(node, variables, code):
    name, args = node[1:]
    if name == "skip" and len(args) <= 1:
        return "skip", "", [ref_code(n, variables, code) for n in args]
    if name not in ("value", "put") or len(args) != (1 if name == "value" else 2):
        raise ExpressionError(f"unsupported call or argument count: {name}")
    if args[0][0] not in ("str", "name"):
        raise ExpressionError("a property name must be literal")
    children = [] if name == "value" else [ref_code(args[1], variables, code)]
    return "property" if name == "value" else "put", args[0][1], children


def ref_code(node, variables, code):
    tag = node[0]
    if tag == "num":
        return ref_emit(code, tag, "", node[1], [])
    if tag == "str":
        return ref_emit(code, tag, node[1], 0.0, [])
    if tag == "name":
        if node[1] not in variables or any(n[0] == "var" and n[1] == node[1] for n in code):
            return ref_emit(code, tag, node[1], 0.0, [])
        item = variables[node[1]]
        return ref_emit(code, "str", item, 0.0, []) if isinstance(item, str) else ref_emit(code, "num", "", float(item), [])
    if tag == "attr":
        return ref_emit(code, "shape", ref_shape(node), 0.0, [])
    if tag == "call":
        kind_name, word, children = ref_call(node, variables, code)
        return ref_emit(code, kind_name, word, 0.0, children)
    if tag in ("seq", "bin", "un", "var", "if"):
        word = node[1] if tag in ("bin", "un", "var") else ""
        operands = node[1] if tag == "seq" else node[2:] if word else node[1:]
        children = [ref_code(n, variables, code) for n in operands]
        return ref_emit(code, tag, word, 0.0, children)
    raise ExpressionError(f"unsupported expression syntax {tag}")


# ---------------------------------------------------------------- helpers

def outcome(fn):
    """The value of a call, or its exception's class and text."""
    try:
        return "ok", fn()
    except BaseException as error:  # the comparison is of the failure itself
        return "error", type(error), str(error)


def reference_lowering(tree, variables):
    code = []
    root = ref_code(tree, variables or {}, code)
    return code, root


def native_lowering(tree, variables):
    program = _kernel.port_expr_lower(tree, variables)
    return program.instructions(), program.root_index


def region():
    """ROWS unit boxes in a row."""
    x = np.array([v for i in range(ROWS) for v in (10 * i, 10 * i + 5, 10 * i + 5, 10 * i)], dtype=np.int32)
    y = np.tile(np.array([0, 0, 5, 5], dtype=np.int32), ROWS)
    return _kernel.Region.from_rings(0, x, y, np.full(ROWS, 4, dtype=np.int64), merge=False)


def properties():
    """Two numeric columns with NaNs, and a string column on every row."""
    rng = np.random.default_rng(7)
    props = Props(ROWS)
    for name in ("p", "q"):
        values = rng.integers(-3, 4, ROWS).astype(np.float64) / 2
        values[rng.random(ROWS) < 0.1] = np.nan
        props.put(name, values)
    props.put("s", np.array(["a", "b"] * (ROWS // 2), dtype=object))
    return props


def reference_rows(tree, variables):
    def run():
        code, root = reference_lowering(tree, variables)
        return _kernel.port_p3_expression(region(), code, root, properties(), 0.001).tolist()
    return outcome(run)


def native_rows(tree, variables):
    def run():
        program = _kernel.port_expr_lower(tree, variables)
        return _kernel.port_p3_expression(region(), program, None, properties(), 0.001).tolist()
    return outcome(run)


class Failing:
    """A binding whose conversion to a number fails, counting the attempts."""

    def __init__(self):
        self.calls = 0

    def __float__(self):
        self.calls += 1
        raise ArithmeticError("no number here")


class Counting:
    """A binding that converts, counting the conversions."""

    def __init__(self, value):
        self.value, self.calls = value, 0

    def __float__(self):
        self.calls += 1
        return self.value


def prop(name):
    return ("call", "value", [("str", name)])


# ---------------------------------------------------------------- lowering: instructions and refusals

SOURCES = [
    ("1", None), ("'a'", None), ("x", None), ("value('p') > 1", None), ("put('A', 5)", None), ("skip", None),
    ("skip(value('p') < 2)", None), ("var t = value('p') * 2; t + 1", None), ("value('p') ? 1 : 2", None),
    ("-value('p') + +value('q')", None), ("!value('p') || value('q') % 2 == 1", None),
    ("shape.area > 1", None), ("shape.bbox.width * 2 + shape.bbox.height", None),
    ("put('B', shape.perimeter); put('C', shape.holes)", None), ("a + b * c", {"a": 1, "b": 2.5, "c": True}),
    ("name == 's'", {"name": "s"}), ("var n = 3; n * thr", {"n": 7, "thr": 2.0}),
    ("put(label, 1); value(label)", {"label": "unused"}), ("v + 1", {"v": np.float64(2.5)}),
    ("v + 1", {"v": np.int32(4)}), ("var u = 1; u + u", {"u": 9}), ("value('p') == k", {"k": "text"}),
    ("a ? b : c", {"a": 0, "b": "yes", "c": "no"}), ("q", {"unrelated": object()}),
]


@pytest.mark.parametrize("source,variables", SOURCES)
def test_instructions_equal_the_preserved_lowering(source, variables):
    tree = compile_expression(source).tree
    assert outcome(lambda: native_lowering(tree, variables)) == outcome(lambda: reference_lowering(tree, variables))
    assert native_lowering(tree, variables)[0]


REFUSED = [
    ("call", "value", []),
    ("call", "value", [("str", "a"), ("str", "b")]),
    ("call", "put", [("str", "a")]),
    ("call", "put", [("str", "a"), ("num", 1.0), ("num", 2.0)]),
    ("call", "skip", [("num", 1.0), ("num", 2.0)]),
    ("call", "area", []),
    ("call", "value", [("num", 1.0)]),
    ("call", "put", [("num", 1.0), ("num", 2.0)]),
    ("call", "value", [prop("a")]),
    ("attr", ("name", "other"), "area"),
    ("attr", ("name", "shape"), "volume"),
    ("attr", ("attr", ("name", "shape"), "bbox"), "depth"),
    ("attr", ("name", "shape"), "bbox"),
    ("attr", ("call", "value", [("str", "a")]), "area"),
    ("zzz", 1),
    ("seq", [("num", 1.0), ("zzz", 2)]),
    ("bin", "+", ("num", 1.0), ("call", "nope", [])),
    ("if", ("num", 1.0), ("attr", ("name", "other"), "x"), ("zzz",)),
]


@pytest.mark.parametrize("tree", REFUSED)
def test_refusals_keep_their_class_and_text(tree):
    got, want = outcome(lambda: native_lowering(tree, None)), outcome(lambda: reference_lowering(tree, None))
    assert want[0] == "error" and want[1] is ExpressionError
    assert got == want


def test_the_first_refusal_in_walk_order_wins():
    first = ("seq", [("call", "area", []), ("attr", ("name", "other"), "x"), ("zzz",)])
    second = ("seq", [("attr", ("name", "other"), "x"), ("call", "area", [])])
    assert outcome(lambda: native_lowering(first, None))[2] == "unsupported call or argument count: area"
    assert outcome(lambda: native_lowering(second, None))[2] == "unknown shape measurement"
    for tree in (first, second):
        assert outcome(lambda: native_lowering(tree, None)) == outcome(lambda: reference_lowering(tree, None))


def test_bindings_convert_lazily_in_walk_order():
    bad, other = Failing(), Counting(3.0)
    ahead = ("seq", [("name", "bad"), ("call", "area", [])])
    behind = ("seq", [("call", "area", []), ("name", "bad")])
    shadowed = ("seq", [("var", "bad", ("num", 1.0)), ("name", "bad"), ("name", "other")])
    for tree, calls in ((ahead, 1), (behind, 0), (shadowed, 0)):
        for lower in (native_lowering, reference_lowering):
            bad.calls = other.calls = 0
            got = outcome(lambda: lower(tree, {"bad": bad, "other": other, "unused": Failing()}))
            assert bad.calls == calls, (lower.__name__, tree)
            assert other.calls == (1 if tree is shadowed else 0)
            if tree is ahead:
                assert got[1] is ArithmeticError and got[2] == "no number here"
            elif tree is behind:
                assert got[1] is ExpressionError
            else:
                assert got[0] == "ok"


@pytest.mark.parametrize("item", [None, [1], "x", 10 ** 400, float("nan"), -0.0, True, np.bool_(True)])
def test_a_binding_converts_like_the_preserved_body(item):
    tree = ("bin", "+", ("name", "v"), ("num", 1.0))
    got, want = outcome(lambda: native_lowering(tree, {"v": item})), outcome(lambda: reference_lowering(tree, {"v": item}))
    assert repr(got) == repr(want)


class Watching(dict):
    """A dict subclass that answers membership and lookup its own way, and records the questions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asked = []

    def __contains__(self, key):
        self.asked.append(("in", key))
        return key == "derived" or super().__contains__(key)

    def __getitem__(self, key):
        self.asked.append(("get", key))
        return 41.0 if key == "derived" else super().__getitem__(key)


def test_dict_subclasses_are_accepted_as_bindings():
    tree = compile_expression("a + derived + b").tree
    for make in (lambda: OrderedDict(a=1, b=2.5), lambda: defaultdict(float, a=1, b=2.5), lambda: Watching(a=1, b=2.5)):
        got, want = outcome(lambda: native_lowering(tree, make())), outcome(lambda: reference_lowering(tree, make()))
        assert got == want
        assert got[0] == "ok"
    watched, reference = Watching(a=1, b=2.5), Watching(a=1, b=2.5)
    native_lowering(tree, watched)
    reference_lowering(tree, reference)
    assert watched.asked == reference.asked and ("get", "derived") in watched.asked


def test_selected_if_takes_dict_subclasses(scene):
    layer = davinci.Layout(scene).read_layer(1, 0).merged()
    want = layer.selected_if("shape.area > cut", {"cut": 0.0}).size
    for variables in (OrderedDict(cut=0.0), defaultdict(float, cut=0.0), Watching(cut=0.0)):
        assert layer.selected_if("shape.area > cut", variables).size == want


def test_the_call_count_is_refused_before_a_later_shape_path():
    tree = ("call", "skip", [("num", 1.0), ("num", 2.0), ("attr", ("name", "shape"), "bogus")])
    got, want = outcome(lambda: native_lowering(tree, None)), outcome(lambda: reference_lowering(tree, None))
    assert got == want and got[2] == "unsupported call or argument count: skip"


def test_a_variable_declared_earlier_shadows_a_binding():
    tree = compile_expression("var x = 1; x + 2").tree
    code, _ = native_lowering(tree, {"x": 99})
    assert [row[0] for row in code] == ["num", "var", "name", "num", "bin", "seq"]
    assert native_lowering(tree, {"x": 99}) == reference_lowering(tree, {"x": 99})


# ---------------------------------------------------------------- evaluation of a lowered program

PREDICATES = [
    ("value('p') == 0 && value('q') >= 0.5", None), ("value('p') > thr", {"thr": 0.5}),
    ("value('s') == 'a'", None), ("value('s') == tag", {"tag": "b"}), ("s == 'a' || p > 1", None),
    ("var t = value('p') * 2; t >= value('q')", None), ("skip(value('p') > 1); value('q') > 0", None),
    ("value('absent') != value('absent')", None), ("shape.area > 24 && shape.bbox.width == 5", None),
    ("put('z', value('p')); value('z') > 0", None), ("zz > 1", None), ("p + 'a'", None),
    ("value('p') > big", {"big": 10 ** 400}),
]


@pytest.mark.parametrize("source,variables", PREDICATES)
def test_the_rows_equal_the_preserved_path(source, variables):
    tree = compile_expression(source).tree
    got, want = native_rows(tree, variables), reference_rows(tree, variables)
    assert got == want


def test_a_text_without_strict_encoding_fails_where_it_used_to():
    bad, worse = "\ud800", "\ud801x"
    cases = [
        (("bin", "==", prop("s"), ("str", bad)), None),
        (("call", "value", [("str", bad)]), None),
        (("name", bad), None),
        (("seq", [("str", bad), ("str", worse)]), None),
        (("seq", [("str", worse), ("str", bad)]), None),
        (("bin", "==", prop("s"), ("name", "t")), {"t": bad}),
        (("seq", [("str", bad), ("call", "area", [])]), None),
        (("seq", [("name", "t"), ("call", "area", [])]), {"t": bad}),
        (("var", bad, ("num", 1.0)), None),
    ]
    for tree, variables in cases:
        got, want = native_rows(tree, variables), reference_rows(tree, variables)
        assert got == want, tree
        assert want[0] == "error"
    assert reference_rows(cases[0][0], None)[1] is UnicodeEncodeError
    bound = ("bin", "+", ("num", 1.0), ("name", bad))
    assert native_rows(bound, {bad: 2}) == reference_rows(bound, {bad: 2})


def test_the_instruction_rows_still_run_through_the_bridging_form():
    tree = compile_expression("value('p') > 0.5").tree
    program = _kernel.port_expr_lower(tree, None)
    code, root = reference_lowering(tree, None)
    assert program.instructions() == code and program.root_index == root
    rows = _kernel.port_p3_expression(region(), code, root, properties(), 0.001).tolist()
    assert rows == _kernel.port_p3_expression(region(), program, None, properties(), 0.001).tolist() != []


# ---------------------------------------------------------------- selected_if on layers

@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance differentials' scene."""
    return write_scene(str(tmp_path_factory.mktemp("py116") / "scene.gds"))


def measured(layer, key):
    return np.asarray(_kernel.port_p4_measure(layer, key))


@pytest.mark.parametrize("layer_number", [1, 3])
def test_selected_if_keeps_the_rows_an_oracle_keeps(scene, layer_number):
    layer = davinci.Layout(scene).read_layer(layer_number, 0).merged()
    layer = layer.evaluate("put('v', shape.area); put('w', shape.perimeter)")
    area = measured(layer, "area")
    perimeter = measured(layer, "perimeter")
    cut = float(np.median(area)) - 1e-9
    for source, variables, mask in (
            ("value('v') > cut", {"cut": cut}, area > cut),
            ("shape.area > cut && w < big", {"cut": cut, "big": 1e18}, (area > cut) & (perimeter < 1e18)),
            ("skip(v > cut); w > 0", {"cut": cut}, (area <= cut) & (perimeter > 0))):
        got = layer.selected_if(source, variables)
        assert got.size == int(mask.sum())
        assert got.props["v"] == area[mask].tolist() and got.props["w"] == perimeter[mask].tolist()
    assert layer.selected_if("value('absent') >= 1").size == 0


def test_selected_if_refusals_keep_their_order_and_text(scene):
    layer = davinci.Layout(scene).read_layer(1, 0).merged()
    unknown = "'zz' is not a variable, a property or anything this expression language provides"
    for (source, variables), error, text in (
            (("zz > 1", None), ExpressionError, unknown),
            (("1", [("x", 1)]), TypeError, "selected_if takes variables as a dict, got list"),
            (("value('a', 'b') > 1", None), ExpressionError, "unsupported call or argument count: value")):
        with pytest.raises(error) as caught:
            layer.selected_if(source, variables)
        assert type(caught.value) is error and str(caught.value) == text
    bad = Failing()
    with pytest.raises(ArithmeticError, match="no number here"):
        layer.selected_if("bad > 1", {"bad": bad})
    assert bad.calls == 1


# ---------------------------------------------------------------- the shape measurement columns

@pytest.mark.parametrize("layer_number", [1, 3, 99])
def test_shape_columns_equal_the_preserved_mapping(scene, layer_number):
    from davinci.evaluate import _Shape

    layer = davinci.Layout(scene).read_layer(layer_number, 0).merged()
    shape, reference = _Shape(layer), ReferenceShape(layer)
    assert isinstance(shape, Mapping) and list(shape) == list(ReferenceShape.KEYS) and len(shape) == 5
    for key in reversed(MEASURES):
        got, want = shape[key], np.asarray(reference[key])
        assert got.dtype == want.dtype and got.tolist() == want.tolist()
        assert shape._measurement(key) is shape._measurement(key)


def test_shape_columns_refuse_other_keys_before_measuring():
    from davinci.evaluate import _Shape

    shape = _Shape(None)
    assert "area" in shape and "bbox" not in shape
    for key in ("volume", "", 3, None, ("area",), [1], "area ", "Area"):
        error = outcome(lambda: shape[key])
        assert error[1] is KeyError and error[2] == str(KeyError(key))
        assert outcome(lambda: ReferenceShape(None)[key]) == error
