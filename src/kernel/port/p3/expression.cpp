/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */
#include "port/p3/expression.hpp"
#include "port/p3/filters.hpp"
#include "port/expression_columns.hpp"
#include "port/geom/geometry_columns.hpp"
#include "port/p8/payload_columns.hpp"
#include "bridge/distance.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

namespace davinci::port::p3 {
void ExpressionProperties::prepare(const p8::NumericProps& store) {
    names.resize(store.numbers.size());
    types.assign(names.size(), 2);
}

void ExpressionProperties::bind(const p8::NumericProps& store, size_t slot, std::string name) {
    if (slot >= names.size()) throw std::invalid_argument("property column length differs");
    names[slot] = std::move(name);
    types[slot] = store.textual(slot);
}

std::string ExpressionProperties::bind_native(const p8::NumericProps& store) {
    prepare(store);
    // Position order also determines which surrogate name fails strict encoding first.
    for (auto& [name, slot] : store.ordered_items()) bind(store, slot, std::move(name));
    const size_t invalid = p8::next_invalid_text(names, 0);
    return invalid < names.size() ? names[invalid] : std::string{};
}

std::vector<int64_t> ExpressionProperties::evaluate(api::PolygonSet& region,
        const std::vector<ExprNode>& code, int root, double dbu,
        const p8::NumericProps& store, size_t original_rows) {
    store.check_borrowed_columns(types, original_rows);
    return expression(region, code, root, dbu, names, store.numbers, store.text, types, store.present);
}

void PayloadMap::locate(api::PolygonSet& source, api::PolygonSet& merged, bool nets) {
    groups = payload_groups(source);
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(source, stream);
    labels = bridge::polygon_labels_from_rings(merged, stream.x.data(), stream.y.data(),
        stream.sizes.data(), stream.sizes.size(), stream.x.size(), groups.data());
    if (nets) net_rows = p8::first_contributors(groups, labels);
}

void PayloadMap::properties(const p8::NumericProps& source, int64_t count, p8::NumericProps& result) const {
    p8::NumericProps joined;
    joined.reset(count);
    source.validate_groups(groups.data(), groups.size(), count);
    source.group_max(groups.data(), groups.size(), count, joined);
    const p8::Column selected{labels.data(), static_cast<int64_t>(labels.size()), sizeof(int64_t), p8::I64};
    joined.gather(selected, false, result);
}

int64_t implicit_size(InputColumn& starts, InputColumn& sizes) {
    if (starts.rows.size() < sizes.rows.size())
        throw std::invalid_argument("implicit edge windows differ in length");
    return geom::implicit_count(sizes.words(), sizes.rows.size());
}

std::vector<int64_t> implicit_rows(InputColumn& starts, InputColumn& sizes, InputColumn& selected) {
    std::vector<int64_t> out(selected.rows.size());
    if (!out.empty())
        geom::implicit_positions(starts.words(), starts.rows.size(), sizes.words(), sizes.rows.size(),
                                 selected.words(), out.size(), out.data());
    return out;
}

namespace {
using Value = std::variant<double, std::string>;
using NodeColumn = expression_columns::NodeColumn<Value>;
double number(const Value& v) {
    if (!std::holds_alternative<double>(v)) throw std::invalid_argument("numeric expression required");
    return std::get<double>(v);
}
bool truth(const Value& v) {
    if (std::holds_alternative<std::string>(v)) return !std::get<std::string>(v).empty();
    const auto n = number(v);
    return !std::isnan(n) && n != 0;
}
bool equal(const Value& a, const Value& b) {
    return a.index() == b.index() && a == b;
}
Value binary(const std::string& op, const Value& a, const Value& b) {
    if (op == "==") return double(equal(a, b));
    if (op == "!=") return double(!equal(a, b));
    if (op == "&&") return double(truth(a) && truth(b));
    if (op == "||") return double(truth(a) || truth(b));
    const auto x = number(a), y = number(b);
    if (op == "+") return x + y;
    if (op == "-") return x - y;
    if (op == "*") return x * y;
    if (op == "/") return x / y;
    if (op == "%") return x - std::floor(x / y) * y;
    if (op == "<") return double(x < y);
    if (op == "<=") return double(x <= y);
    if (op == ">") return double(x > y);
    if (op == ">=") return double(x >= y);
    throw std::invalid_argument("unsupported native expression node");
}
// The nodes in the order a recursive walk from the root evaluates them:
// children first, left to right, then the node (post-order).
std::vector<int> evaluation_order(const std::vector<ExprNode>& nodes, int root) {
    std::vector<int> order;
    std::vector<std::pair<int, size_t>> stack{{root, 0}};
    while (!stack.empty()) {
        auto& [index, next] = stack.back();
        const auto& children = nodes.at(index).children;
        if (next < children.size()) { stack.push_back({children[next++], 0}); continue; }
        order.push_back(index);
        stack.pop_back();
    }
    return order;
}
struct Columns {
    const std::vector<ExprNode>& nodes;
    const std::unordered_map<std::string, size_t>& positions;
    const std::vector<std::vector<double>>& values;
    const std::vector<std::vector<std::string>>& strings;
    const std::vector<uint8_t>& is_string;
    const std::vector<std::vector<uint8_t>>& present;
    const std::unordered_map<std::string, std::vector<double>>& shape;
    size_t n;
    std::vector<NodeColumn> result;          // per node, its latest evaluation
    std::unordered_map<std::string, int> locals;   // variable -> the node holding its value
    std::vector<uint8_t> skipped;
    void property(NodeColumn& out, const std::string& name, bool missing_allowed) {
        const auto at = positions.find(name);
        if (at == positions.end()) {
            if (!missing_allowed) throw std::invalid_argument("unknown expression name: " + name);
            expression_columns::node_pass(out, n, true, [](size_t) { return Value(std::numeric_limits<double>::quiet_NaN()); });
            return;
        }
        const auto p = at->second;
        if (is_string.at(p) ? strings.at(p).size() < n || present.at(p).size() < n :
                              values.at(p).size() < n)
            throw std::invalid_argument("property column length differs");
        expression_columns::node_pass(out, n, false, [&](size_t r) -> Value {
            if (!is_string[p]) return values[p][r];
            if (!present[p][r]) return std::numeric_limits<double>::quiet_NaN();
            return strings[p][r];
        });
    }
    // ONE NODE OVER EVERY ROW, its inputs already evaluated.
    void evaluate(int index) {
        const auto& node = nodes.at(index);
        NodeColumn out;
        auto child = [&](size_t i) -> const NodeColumn& { return result.at(node.children.at(i)); };
        bool scalar = true;
        for (auto c : node.children) scalar = scalar && result.at(c).scalar;
        auto pass = [&](auto row_value) { expression_columns::node_pass(out, n, scalar, row_value); };
        const auto& kind = node.kind;
        if (kind == "num") pass([&](size_t) { return Value(node.number); });
        else if (kind == "str") pass([&](size_t) { return Value(node.text); });
        else if (kind == "shape") {
            const auto& column = shape.at(node.text);
            expression_columns::node_pass(out, n, false, [&](size_t r) { return Value(column[r]); });
        } else if (kind == "property") property(out, node.text, true);
        else if (kind == "name") {
            const auto local = locals.find(node.text);
            if (local != locals.end()) { out = result.at(local->second); expression_columns::node_passes += 1; }
            else if (node.text == "skip") {
                pass([](size_t) { return Value(1.0); });
                std::fill(skipped.begin(), skipped.end(), uint8_t{1});
            } else property(out, node.text, false);
        } else if (kind == "seq") {
            if (node.children.empty()) pass([](size_t) { return Value(0.0); });
            else pass([&](size_t r) { return child(node.children.size() - 1).at(r); });
        } else if (kind == "var" || kind == "put") {
            pass([&](size_t r) { return child(0).at(r); });
            if (kind == "var") locals[node.text] = index;
        } else if (kind == "skip") {
            pass([&](size_t r) { return Value(double(node.children.empty() || truth(child(0).at(r)))); });
            expression_columns::each_row(n, [&](size_t r) { skipped[r] |= std::get<double>(out.at(r)) != 0; });
        } else if (kind == "if")
            pass([&](size_t r) { return truth(child(0).at(r)) ? child(1).at(r) : child(2).at(r); });
        else if (kind == "un")
            pass([&](size_t r) -> Value {
                const auto& a = child(0).at(r);
                if (node.text == "!") return double(!truth(a));
                if (node.text == "-") return -number(a);
                return number(a);
            });
        else if (kind == "bin") pass([&](size_t r) { return binary(node.text, child(0).at(r), child(1).at(r)); });
        else throw std::invalid_argument("unsupported native expression node");
        result[index] = std::move(out);
    }
};
// THE SAME NODE-BY-NODE PASSES ON TYPED COLUMNS, for a predicate whose every node is a number (no string
// literal, no string property, no skip): 1.2.0 evaluated such a predicate as float columns, one element-wise
// pass per node (expressions.py _eval 731-959 at 7e98fa4d). The general path above holds each row's value as
// a number-or-string variant and matches the operator's name on every row; here the operator is resolved once
// per node. The value rules are the general path's, for numbers: `==` is x == y (NaN unequal), truth is "not
// NaN and not 0", `&&` / `||` evaluate both sides, `%` is x - floor(x / y) * y.
using Number = expression_columns::NodeColumn<double>;
bool truth_of(double v) { return !std::isnan(v) && v != 0; }
enum class Op { eq, ne, conj, disj, add, sub, mul, div, mod, lt, le, gt, ge };
Op op_of(const std::string& op) {
    static const std::unordered_map<std::string, Op> ops{
        {"==", Op::eq}, {"!=", Op::ne}, {"&&", Op::conj}, {"||", Op::disj}, {"+", Op::add}, {"-", Op::sub},
        {"*", Op::mul}, {"/", Op::div}, {"%", Op::mod}, {"<", Op::lt}, {"<=", Op::le}, {">", Op::gt}, {">=", Op::ge}};
    const auto at = ops.find(op);
    if (at == ops.end()) throw std::invalid_argument("unsupported native expression node");
    return at->second;
}
double apply(Op op, double x, double y) {
    switch (op) {
        case Op::eq: return double(x == y);
        case Op::ne: return double(!(x == y));
        case Op::conj: return double(truth_of(x) && truth_of(y));
        case Op::disj: return double(truth_of(x) || truth_of(y));
        case Op::add: return x + y;
        case Op::sub: return x - y;
        case Op::mul: return x * y;
        case Op::div: return x / y;
        case Op::mod: return x - std::floor(x / y) * y;
        case Op::lt: return double(x < y);
        case Op::le: return double(x <= y);
        case Op::gt: return double(x > y);
        case Op::ge: return double(x >= y);
    }
    return 0;
}
struct NumberColumns {
    const std::vector<ExprNode>& nodes;
    const std::unordered_map<std::string, size_t>& positions;
    const std::vector<std::vector<double>>& values;
    const std::unordered_map<std::string, std::vector<double>>& shape;
    size_t n;
    std::vector<Number> result;
    std::unordered_map<std::string, int> locals;
    void property(Number& out, const std::string& name, bool missing_allowed) {
        const auto at = positions.find(name);
        if (at == positions.end()) {
            if (!missing_allowed) throw std::invalid_argument("unknown expression name: " + name);
            expression_columns::node_pass(out, n, true, [](size_t) { return std::numeric_limits<double>::quiet_NaN(); });
            return;
        }
        const auto& column = values.at(at->second);
        if (column.size() < n) throw std::invalid_argument("property column length differs");
        expression_columns::node_pass(out, n, false, [&](size_t r) { return column[r]; });
    }
    void evaluate(int index) {
        const auto& node = nodes.at(index);
        Number out;
        auto child = [&](size_t i) -> const Number& { return result.at(node.children.at(i)); };
        bool scalar = true;
        for (auto c : node.children) scalar = scalar && result.at(c).scalar;
        auto pass = [&](auto row_value) { expression_columns::node_pass(out, n, scalar, row_value); };
        const auto& kind = node.kind;
        if (kind == "num") pass([&](size_t) { return node.number; });
        else if (kind == "shape") {
            const auto& column = shape.at(node.text);
            expression_columns::node_pass(out, n, false, [&](size_t r) { return column[r]; });
        } else if (kind == "property") property(out, node.text, true);
        else if (kind == "name") {
            const auto local = locals.find(node.text);
            if (local != locals.end()) { out = result.at(local->second); expression_columns::node_passes += 1; }
            else property(out, node.text, false);
        } else if (kind == "seq") {
            if (node.children.empty()) pass([](size_t) { return 0.0; });
            else { const auto& last = child(node.children.size() - 1); pass([&](size_t r) { return last.at(r); }); }
        } else if (kind == "var" || kind == "put") {
            const auto& a = child(0);
            pass([&](size_t r) { return a.at(r); });
            if (kind == "var") locals[node.text] = index;
        } else if (kind == "if") {
            const auto& c = child(0); const auto& a = child(1); const auto& b = child(2);
            pass([&](size_t r) { return truth_of(c.at(r)) ? a.at(r) : b.at(r); });
        } else if (kind == "un") {
            const auto& a = child(0);
            if (node.text == "!") pass([&](size_t r) { return double(!truth_of(a.at(r))); });
            else if (node.text == "-") pass([&](size_t r) { return -a.at(r); });
            else pass([&](size_t r) { return a.at(r); });
        } else if (kind == "bin") {
            const auto op = op_of(node.text);
            const auto& a = child(0); const auto& b = child(1);
            pass([&](size_t r) { return apply(op, a.at(r), b.at(r)); });
        } else throw std::invalid_argument("unsupported native expression node");
        result[index] = std::move(out);
    }
};
// Whether every node the root reaches is a number: no string literal, no skip, and no name or property that
// names a string property (even one a variable may shadow -- that is the general path's to decide).
bool numeric_program(const std::vector<ExprNode>& nodes, const std::vector<int>& order,
                     const std::unordered_map<std::string, size_t>& positions, const std::vector<uint8_t>& is_string) {
    for (int index : order) {
        const auto& node = nodes.at(index);
        if (node.kind == "str" || node.kind == "skip") return false;
        if (node.kind == "name" && node.text == "skip") return false;
        if (node.kind == "property" || node.kind == "name") {
            const auto at = positions.find(node.text);
            if (at != positions.end() && is_string[at->second]) return false;
        }
    }
    return true;
}
}
// The predicate over all rows NODE BY NODE (port/expression_columns.hpp; the
// release before's python/davinci/expressions.py at 7e98fa4d, _eval 731-959):
// the nodes in the order the per-row walk visits them -- no operator short-
// circuits and every variable binds on every row, so that order is the same
// for all rows -- each one element-wise pass, constants kept scalar.
std::vector<int64_t> expression(api::PolygonSet& set, const std::vector<ExprNode>& nodes,
    int root, double dbu, const std::vector<std::string>& names,
    const std::vector<std::vector<double>>& values,
    const std::vector<std::vector<std::string>>& strings,
    const std::vector<uint8_t>& is_string, const std::vector<std::vector<uint8_t>>& present) {
    const size_t n = bridge::polygon_count(set);
    std::unordered_map<std::string, size_t> positions;
    for (size_t p = 0; p < names.size(); ++p) positions[names[p]] = p;
    std::unordered_set<std::string> declared;
    for (const auto& node : nodes) {
        if (node.kind == "name" && node.text != "skip" && !positions.count(node.text) && !declared.count(node.text))
            throw std::invalid_argument("unknown expression name: " + node.text);
        if (node.kind == "var") declared.insert(node.text);
    }
    if (n == 0) return {};       // no row is evaluated
    std::unordered_map<std::string, std::vector<double>> shape;
    for (const auto& node : nodes) {
        if (node.kind != "shape" || shape.count(node.text)) continue;
        const auto measure = node.text == "bbox.width" ? "width" :
                             node.text == "bbox.height" ? "height" : node.text;
        auto column = measurements(set, measure);
        const double scale = measure == "area" ? dbu * dbu : measure == "holes" ? 1 : dbu;
        for (auto& v : column) v /= scale;
        shape.emplace(node.text, std::move(column));
    }
    const auto order = evaluation_order(nodes, root);
    if (numeric_program(nodes, order, positions, is_string)) {
        numeric_runs.fetch_add(1, std::memory_order_relaxed);
        NumberColumns columns{nodes, positions, values, shape, n, std::vector<Number>(nodes.size()), {}};
        for (int index : order) columns.evaluate(index);
        const auto& last = columns.result.at(root);
        std::vector<int64_t> out;
        for (size_t r = 0; r < n; ++r) if (truth_of(last.at(r))) out.push_back(static_cast<int64_t>(r));
        return out;
    }
    general_runs.fetch_add(1, std::memory_order_relaxed);
    Columns columns{nodes, positions, values, strings, is_string, present, shape, n,
                    std::vector<NodeColumn>(nodes.size()), {}, std::vector<uint8_t>(n, 0)};
    for (int index : order) columns.evaluate(index);
    const auto& last = columns.result.at(root);
    std::vector<uint8_t> keep(n);
    expression_columns::each_row(n, [&](size_t r) { keep[r] = truth(last.at(r)) && !columns.skipped[r]; });
    std::vector<int64_t> out;
    for (size_t r = 0; r < n; ++r) if (keep[r]) out.push_back(r);
    return out;
}
}
