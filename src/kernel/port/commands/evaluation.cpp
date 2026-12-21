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

#include "port/commands/evaluation.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace davinci::port::commands::evaluation {
namespace {
struct Refusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct LookupFailed {};

constexpr std::array<const char*, 5> measures{"area", "perimeter", "holes", "bbox.width", "bbox.height"};

class Lowering {
public:
    Lowering(const std::vector<Syntax>& syntax, Lookup lookup, void* context, Lowered& out)
        : syntax_(syntax), lookup_(lookup), context_(context), out_(out) {}

    int code(int at) {
        const Syntax& node = syntax_.at(at);
        const std::string& tag = node.tag;
        if (tag == "num") return emit("num", "", node.number, {}, -1);
        if (tag == "str") return emit(tag, node.text, 0.0, {}, node.source);
        if (tag == "name") return name(node);
        if (tag == "attr") return shape(node);
        if (tag == "call") return call(node);
        if (tag == "seq" || tag == "bin" || tag == "un" || tag == "var" || tag == "if") {
            std::vector<int> children;
            children.reserve(node.children.size());
            for (int child : node.children) children.push_back(code(child));
            const bool worded = tag == "bin" || tag == "un" || tag == "var";
            return emit(tag, worded ? node.text : std::string{}, 0.0, std::move(children), worded ? node.source : -1);
        }
        throw Refusal("unsupported expression syntax " + tag);
    }

private:
    int emit(const std::string& kind, std::string text, double number, std::vector<int> children, int64_t source) {
        p3::ExprNode instruction;
        instruction.kind = kind;
        instruction.text = std::move(text);
        instruction.number = number;
        instruction.children = std::move(children);
        if (kind == "var") declared_.insert(instruction.text);
        out_.code.push_back(std::move(instruction));
        out_.sources.push_back(source);
        return static_cast<int>(out_.code.size()) - 1;
    }

    int name(const Syntax& node) {
        if (!declared_.count(node.text)) {
            Variable bound;
            const int found = lookup_(context_, node.text, bound);
            if (found < 0) throw LookupFailed{};
            if (found > 0) {
                if (bound.textual) return emit("str", std::move(bound.text), 0.0, {}, bound.source);
                return emit("num", "", bound.number, {}, -1);
            }
        }
        return emit("name", node.text, 0.0, {}, node.source);
    }

    int shape(const Syntax& node) {
        if (!node.shape_root || measure_slot(node.text) < 0) throw Refusal("unknown shape measurement");
        return emit("shape", node.text, 0.0, {}, -1);
    }

    int call(const Syntax& node) {
        const std::string& name = node.text;
        const auto& args = node.children;
        if (name == "skip" && args.size() <= 1) {
            std::vector<int> children;
            for (int arg : args) children.push_back(code(arg));
            return emit("skip", "", 0.0, std::move(children), -1);
        }
        const bool value = name == "value";
        if ((!value && name != "put") || args.size() != (value ? 1u : 2u))
            throw Refusal("unsupported call or argument count: " + name);
        const Syntax& property = syntax_.at(args[0]);
        if (property.tag != "str" && property.tag != "name") throw Refusal("a property name must be literal");
        std::vector<int> children;
        if (!value) children.push_back(code(args[1]));
        return emit(value ? "property" : "put", property.text, 0.0, std::move(children), property.source);
    }

    const std::vector<Syntax>& syntax_;
    Lookup lookup_;
    void* context_;
    Lowered& out_;
    std::unordered_set<std::string> declared_;
};
}

int measure_slot(const std::string& name) {
    const auto at = std::find(measures.begin(), measures.end(), name);
    return at == measures.end() ? -1 : static_cast<int>(at - measures.begin());
}

Lowered lower(const std::vector<Syntax>& syntax, int root, Lookup lookup, void* context) {
    Lowered out;
    try {
        out.root = Lowering(syntax, lookup, context, out).code(root);
    } catch (const Refusal& refusal) {
        out.status = status_refused;
        out.message = refusal.what();
        return out;
    } catch (const LookupFailed&) {
        out.status = status_lookup_failed;
        return out;
    }
    for (int64_t source : out.sources) {
        if (source >= 0) { out.unencodable = source; break; }
    }
    return out;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> split_rows(
        const uint8_t* truth, int64_t rows, const uint8_t* skipped, int64_t skips) {
    if (rows != skips) throw std::invalid_argument("expression column has the wrong row count");
    std::pair<std::vector<int64_t>, std::vector<int64_t>> out;
    for (int64_t row = 0; row < rows; ++row)
        (truth[row] == 1 && skipped[row] == 0 ? out.first : out.second).push_back(row);
    return out;
}

std::vector<int64_t> predicate_rows(const uint8_t* truth, int64_t rows, const uint8_t* skipped, int64_t skips) {
    if (rows != skips) throw std::invalid_argument("expression column has the wrong row count");
    std::vector<int64_t> out;
    for (int64_t row = 0; row < rows; ++row)
        if (truth[row] == 1 && skipped[row] == 0) out.push_back(row);
    return out;
}

}
