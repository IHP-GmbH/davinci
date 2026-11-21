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
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "port/p2/expression.hpp"
#include "port/expression_columns.hpp"
#include "port/ring_measures.hpp"
#include "machine/column_ops.hpp"
#include "bridge/edge_lines.hpp"
#include "geometry/topology.hpp"
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <variant>
#include <algorithm>
#include <cstdlib>
#include <cctype>
#include <atomic>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
namespace davinci::port::p2 {
namespace {
using Value = std::variant<double, std::string, std::monostate>;
enum class Kind { Number, Object, String, TextArray };
double scalar_number(const std::string& text) {
    char* end=nullptr;
    const double value=std::strtod(text.c_str(),&end);
    if (end==text.c_str()) throw std::invalid_argument("could not convert string to float");
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end) throw std::invalid_argument("could not convert string to float");
    return value;
}
bool truth(const Value& v,Kind kind) {
    if (kind==Kind::Object) {
        if (auto p=std::get_if<std::string>(&v)) return !p->empty();
        return !std::holds_alternative<std::monostate>(v);
    }
    const double x=(kind==Kind::String || kind==Kind::TextArray) ? scalar_number(std::get<std::string>(v)) : std::get<double>(v);
    return !std::isnan(x) && x!=0;
}
std::vector<Kind> types(const std::vector<ExpressionNode>& program,
                         const std::vector<ExpressionColumn>& columns) {
    std::vector<Kind> out;
    for (const auto& node : program) {
        auto child=[&](size_t i) { return out.at(node.inputs.at(i)); };
        Kind kind=Kind::Number;
        if (node.op=="str") kind=Kind::String;
        else if (node.op=="column" && columns.at(node.column).text_kind)
            kind=columns.at(node.column).text_numeric ? Kind::TextArray : Kind::Object;
        else if (node.op=="if" && ((child(1)==Kind::Object || child(1)==Kind::String) ||
                                        (child(2)==Kind::Object || child(2)==Kind::String))) kind=Kind::Object;
        else if ((node.op=="seq" || node.op=="alias") && !node.inputs.empty()) kind=child(node.inputs.size()-1);
        if ((node.op=="bin" && node.text!="&&" && node.text!="||" && node.text!="==" && node.text!="!=") ||
            (node.op=="un" && node.text!="!")) {
            for (size_t i=0;i<node.inputs.size();++i)
                if (child(i)==Kind::Object || child(i)==Kind::String)
                    throw std::invalid_argument("expression arithmetic requires numbers");
        }
        out.push_back(kind);
    }
    // Scalar string truth is checked even for empty geometry, as in a
    // whole-column evaluation. Object property columns use presence truth.
    auto check_truth=[&](size_t i) {
        if (out.at(i)!=Kind::String && out.at(i)!=Kind::TextArray) return;
        while (program.at(i).op!="str" && program.at(i).op!="column") i=program.at(i).inputs.back();
        if (program.at(i).op=="str") scalar_number(program.at(i).text);
        else for (const auto& text : columns.at(program.at(i).column).strings) scalar_number(text);
    };
    for (const auto& node : program) {
        if (node.op=="if" || node.op=="skip" || (node.op=="un" && node.text=="!")) {
            if (!node.inputs.empty()) check_truth(node.inputs.front());
        } else if (node.op=="bin" && node.text!="==" && node.text!="!=")
            for (auto i : node.inputs) if (out.at(i)==Kind::TextArray || node.text=="&&" || node.text=="||") check_truth(i);
        if ((node.op=="un" && node.text!="!") || node.op=="if")
            for (auto i : node.inputs) if (out.at(i)==Kind::TextArray) check_truth(i);
    }
    if (!out.empty()) check_truth(out.size()-1);
    return out;
}
double number(const Value& v,Kind kind) {
    if (kind==Kind::TextArray) return scalar_number(std::get<std::string>(v));
    if (auto p = std::get_if<double>(&v)) return *p;
    if (std::holds_alternative<std::monostate>(v)) return std::numeric_limits<double>::quiet_NaN();
    throw std::invalid_argument("expression arithmetic requires numbers");
}
Value binary(const std::string& op, const Value& a, const Value& b,Kind ak,Kind bk) {
    if (op == "&&") return double(truth(a,ak) && truth(b,bk));
    if (op == "||") return double(truth(a,ak) || truth(b,bk));
    if (op == "==" || op == "!=") {
        const bool equal = a == b;
        return double(op == "==" ? equal : !equal);
    }
    const double x = number(a,ak), y = number(b,bk);
    if (op == "+") return x + y;
    if (op == "-") return x - y;
    if (op == "*") return x * y;
    if (op == "/") return x / y;
    if (op == "%") return std::fmod(x, y);
    if (op == "<") return double(x < y);
    if (op == "<=") return double(x <= y);
    if (op == ">") return double(x > y);
    if (op == ">=") return double(x >= y);
    throw std::invalid_argument("unknown expression operator");
}
struct Measurements { double area=0, width=0, height=0; };
std::atomic<int64_t> perimeter_edges{0};    // edges handed to the whole-layer perimeter pass
using expression_columns::each_row;
using NodeColumn = expression_columns::NodeColumn<Value>;
// One row's area and box (arithmetic over its own vertices; the perimeter and
// the hole count are port/ring_measures', over all rows at once).
Measurements measure(const geometry::LayerPolygons& data, const std::vector<size_t>& paths, int64_t dbu) {
    Measurements out;
    if (paths.empty()) return out;
    int64_t x0=0, x1=0, y0=0, y1=0;
    bool first = true;
    __int128 area = 0;
    for (size_t index : paths) {
        const auto& path = data.paths[index];
        __int128 twice = 0;
        for (size_t i=0; i<path.size(); ++i) {
            const auto& p = path[i];
            const auto& q = path[(i+1)%path.size()];
            twice += static_cast<__int128>(p.x)*q.y - static_cast<__int128>(q.x)*p.y;
            if (index == paths.front()) {
                if (first) { x0=x1=p.x; y0=y1=p.y; first=false; }
                x0=std::min(x0,p.x); x1=std::max(x1,p.x);
                y0=std::min(y0,p.y); y1=std::max(y1,p.y);
            }
        }
        twice = twice < 0 ? -twice : twice;
        area += index == paths.front() ? twice : -twice;
    }
    out.area = static_cast<double>(area) / (2.0 * static_cast<double>(dbu) * static_cast<double>(dbu));
    out.width = static_cast<double>(x1-x0)/dbu;
    out.height = static_cast<double>(y1-y0)/dbu;
    return out;
}
Value measurement(const std::string& key, const Measurements& m) {
    if (key == "shape.area") return m.area;
    if (key == "shape.bbox.width") return m.width;
    if (key == "shape.bbox.height") return m.height;
    throw std::invalid_argument("unknown shape measurement");
}
// The whole program over all rows, NODE BY NODE, as the release before
// evaluated it (python/davinci/expressions.py at 7e98fa4d, _eval 731-959: each
// node once over whole columns): one element-wise pass per node
// (port/expression_columns.hpp), constants kept scalar. Answers per row: kept
// (not skipped and the last node true).
std::vector<uint8_t> evaluate_columns(size_t n, const std::vector<ExpressionNode>& program,
                                      const std::vector<ExpressionColumn>& columns,
                                      const std::vector<Kind>& kinds,
                                      const std::map<std::string, std::vector<double>>& shape) {
    if (n == 0) return {};       // no row is evaluated (the types were checked already)
    std::vector<NodeColumn> values(program.size());
    std::vector<uint8_t> skipped(n, 0);
    for (size_t k = 0; k < program.size(); ++k) {
        const auto& node = program[k];
        auto& out = values[k];
        auto child = [&](size_t i) -> const NodeColumn& { return values.at(node.inputs.at(i)); };
        auto kind = [&](size_t i) { return kinds.at(node.inputs.at(i)); };
        bool scalar = true;
        for (auto i : node.inputs) scalar = scalar && values.at(i).scalar;
        auto pass = [&](auto row_value) { expression_columns::node_pass(out, n, scalar, row_value); };
        if (node.op == "num") pass([&](size_t) { return Value(node.number); });
        else if (node.op == "str") pass([&](size_t) { return Value(node.text); });
        else if (node.op == "missing") pass([&](size_t) { return Value(std::numeric_limits<double>::quiet_NaN()); });
        else if (node.op == "column") {
            const auto& column = columns.at(node.column);
            scalar = false;
            pass([&](size_t r) -> Value {
                if (!column.text_kind) return column.numbers.at(r);
                if (column.present.at(r) == 2) return column.numbers.at(r);
                return column.present.at(r) ? Value(column.strings.at(r)) : Value(std::monostate{});
            });
        } else if (node.op == "shape") {
            const auto& measured = shape.at(node.text);
            scalar = false;
            pass([&](size_t r) -> Value { return measured[r]; });
        } else if (node.op == "bin")
            pass([&](size_t r) { return binary(node.text, child(0).at(r), child(1).at(r), kind(0), kind(1)); });
        else if (node.op == "un")
            pass([&](size_t r) -> Value {
                if (node.text == "!") return double(!truth(child(0).at(r), kind(0)));
                const double x = number(child(0).at(r), kind(0));
                return node.text == "-" ? -x : x;
            });
        else if (node.op == "if")
            pass([&](size_t r) -> Value {
                const size_t chosen = truth(child(0).at(r), kind(0)) ? 1 : 2;
                return kinds.at(k) == Kind::Number ? Value(number(child(chosen).at(r), kind(chosen)))
                                                   : child(chosen).at(r);
            });
        else if (node.op == "skip") {
            pass([&](size_t r) -> Value { return double(node.inputs.empty() || truth(child(0).at(r), kind(0))); });
            each_row(n, [&](size_t r) { skipped[r] |= std::get<double>(out.at(r)) != 0; });
        } else if (node.op == "seq" || node.op == "alias") {
            if (node.inputs.empty()) pass([&](size_t) { return Value(0.); });
            else pass([&](size_t r) { return child(node.inputs.size() - 1).at(r); });
        } else throw std::invalid_argument("unknown expression node");
    }
    std::vector<uint8_t> keep(n, 0);
    if (program.empty()) return keep;
    const auto& last = values.back();
    each_row(n, [&](size_t r) { keep[r] = !skipped[r] && truth(last.at(r), kinds.back()); });
    return keep;
}
}
std::pair<int64_t, int64_t> expression_work() {
    return {expression_columns::node_passes.load(), perimeter_edges.load()};
}

void image_columns(std::vector<ExpressionColumn>& columns, size_t first,
                   const std::vector<int64_t>& original) {
    if (first > columns.size()) throw std::invalid_argument("invalid expression column range");
    for (size_t k = first; k < columns.size(); ++k)
        for (const auto row : original)
            if (row < 0 || static_cast<size_t>(row) >= columns[k].numbers.size())
                throw std::out_of_range("expression image source row outside variable column");
    std::vector<ExpressionColumn> images(columns.size() - first);
    for (size_t k = 0; k < images.size(); ++k) {
        const auto& source = columns[first + k];
        auto& out = images[k];
        out.text_kind = source.text_kind; out.text_numeric = source.text_numeric;
        out.numbers.resize(original.size());
        if (!source.strings.empty()) out.strings.resize(original.size());
        if (!source.present.empty()) out.present.resize(original.size());
    }
    std::vector<std::exception_ptr> errors(original.size());
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(original.size()); ++i) {
        try {
            for (size_t k = 0; k < images.size(); ++k) {
                const auto& source = columns[first + k];
                auto& out = images[k];
                out.numbers[i] = source.numbers[original[i]];
                if (!out.strings.empty()) out.strings[i] = source.strings[original[i]];
                if (!out.present.empty()) out.present[i] = source.present[original[i]];
            }
        } catch (...) { errors[i] = std::current_exception(); }
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    for (size_t k = 0; k < images.size(); ++k) columns[first + k] = std::move(images[k]);
}

std::vector<int64_t> expression_rows(api::PolygonSet& source,
                                    const std::vector<ExpressionNode>& program,
                                    const std::vector<ExpressionColumn>& columns,
                                    int64_t dbu, bool rejected) {
    if (dbu <= 0) throw std::invalid_argument("dbu must be positive");
    const auto kinds=types(program,columns);
    const auto& data = source.get_data();
    // The rows (a hull and the paths it owns), as every row predicate takes them.
    const auto stored = stored_rows(data);
    const size_t n = static_cast<size_t>(stored.rows);
    std::vector<std::vector<size_t>> groups(n);
    for (size_t k = 0; k < stored.ring_path.size(); ++k)
        groups[static_cast<size_t>(stored.ring_row[k])].push_back(static_cast<size_t>(stored.ring_path[k]));
    // the shape columns the program reads, each once over all rows
    std::map<std::string, std::vector<double>> shape;
    bool need_box = false;
    for (const auto& node : program)
        if (node.op == "shape") {
            if (node.text != "shape.perimeter" && node.text != "shape.holes") need_box = true;
            shape[node.text];
        }
    if (need_box) {
        std::vector<Measurements> measured(n);
        each_row(n, [&](size_t r) { measured[r] = measure(data, groups[r], dbu); });
        for (auto& [key, column] : shape) {
            if (key == "shape.perimeter" || key == "shape.holes") continue;
            column.resize(n);
            for (size_t r = 0; r < n; ++r) column[r] = std::get<double>(measurement(key, measured[r]));
        }
    }
    // perimeter and holes: port/ring_measures, the one counter of both predicates
    machine::math::ColumnOps ops;
    auto to_column = [&](const std::vector<int64_t>& values, double scale) {
        std::vector<double> out(values.size());
        each_row(values.size(), [&](size_t r) { out[r] = static_cast<double>(values[r]) / scale; });
        return out;
    };
    if (shape.count("shape.perimeter")) {
        perimeter_edges.fetch_add(stored.off.back(), std::memory_order_relaxed);
        shape["shape.perimeter"] = to_column(stored_perimeters(ops, stored), static_cast<double>(dbu));
    }
    if (shape.count("shape.holes")) shape["shape.holes"] = to_column(stored_hole_counts(ops, stored), 1.0);
    const auto kept = evaluate_columns(n, program, columns, kinds, shape);
    std::vector<int64_t> rows;
    for (size_t row = 0; row < n; ++row)
        if (bool(kept[row]) != rejected) rows.push_back(int64_t(row));
    return rows;
}
}
