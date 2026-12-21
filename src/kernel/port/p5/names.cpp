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
#include "port/p5/graph.hpp"
#include "port/arrays/label_glob.hpp"
#include <omp.h>
#include <string_view>
#include <limits>
#include <map>
#include <stdexcept>

namespace davinci::port::p5 {
using arrays::codepoints;
using arrays::Glob;

Column name_remap(int64_t nets, const std::vector<NamedColumn>& columns,
    const std::vector<NameRule>& implicit, const std::vector<NameRule>& explicit_rules,
    const std::string& top, int threads) {
    std::map<std::string, Column> names;
    for (const auto& c : columns) {
        if (c.names.size() != c.labels.size()) throw std::invalid_argument("names: label column length differs");
        for (size_t i = 0; i < c.names.size(); ++i) names[c.names[i]].push_back(c.labels[i]);
    }
    std::vector<Column> groups;
    const auto top_name = codepoints(top);
    std::vector<std::u32string> text;
    std::vector<const Column*> labels;
    for (const auto& entry : names) {
        text.push_back(codepoints(entry.first)); labels.push_back(&entry.second);
    }
    const int team = threads > 0 ? threads : omp_get_max_threads();
    for (const auto& rule : implicit) {
        if (rule.has_cell && !Glob(rule.cell).matches(top_name)) continue;
        if (rule.names.size() != 1) throw std::invalid_argument("names: implicit join needs one pattern");
        const Glob glob(rule.names[0]);
        std::vector<uint8_t> matched(text.size());
#pragma omp parallel for num_threads(team) schedule(static)
        for (size_t i = 0; i < text.size(); ++i) matched[i] = glob.matches(text[i]);
        for (size_t i = 0; i < text.size(); ++i) if (matched[i]) groups.push_back(*labels[i]);
    }
    for (const auto& rule : explicit_rules) {
        if (rule.has_cell && !Glob(rule.cell).matches(top_name)) continue;
        Column joined;
        for (const auto& name : rule.names) {
            auto at = names.find(name); if (at == names.end()) continue;
            joined.insert(joined.end(), at->second.begin(), at->second.end());
        }
        groups.push_back(std::move(joined));
    }
    return net_remap(nets, groups, threads);
}
Rings text_markers(ColumnView x, ColumnView y) {
    if (x.size() != y.size()) throw std::invalid_argument("texts: coordinate lengths differ");
    Rings out; out.x.resize(4*x.size()); out.y.resize(4*x.size()); out.sizes.assign(x.size(), 4);
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] == std::numeric_limits<int64_t>::min() || x[i] == std::numeric_limits<int64_t>::max() ||
            y[i] == std::numeric_limits<int64_t>::min() || y[i] == std::numeric_limits<int64_t>::max())
            throw std::overflow_error("texts: marker exceeds int64 coordinates");
        out.x[4*i] = x[i]-1; out.x[4*i+1] = x[i]-1; out.x[4*i+2] = x[i]+1; out.x[4*i+3] = x[i]+1;
        out.y[4*i] = y[i]-1; out.y[4*i+1] = y[i]+1; out.y[4*i+2] = y[i]+1; out.y[4*i+3] = y[i]-1;
    }
    return out;
}
std::vector<std::string> take_texts(const std::vector<std::string>& names, ColumnView source) {
    std::vector<std::string> out; out.reserve(source.size());
    for (auto i : source) {
        if (i < 0 || static_cast<uint64_t>(i) >= names.size()) throw std::invalid_argument("texts: source out of range");
        out.push_back(names[i]);
    }
    return out;
}
Column keep_rows(ColumnView skip) {
    Column out;
    for (size_t i = 0; i < skip.size(); ++i) if (!skip[i]) out.push_back(i);
    return out;
}
Column carry_totals(ColumnView values, ColumnView remap, int64_t nets) {
    if (nets < 0 || values.size() != remap.size()) throw std::invalid_argument("totals: invalid columns");
    Column out(nets, 0);
    for (size_t i = 0; i < values.size(); ++i) {
        if (remap[i] < 0 || remap[i] >= nets) throw std::invalid_argument("totals: net id outside range");
        int64_t sum;
        if (__builtin_add_overflow(out[remap[i]], values[i], &sum)) throw std::overflow_error("totals: carried sum exceeds int64");
        out[remap[i]] = sum;
    }
    return out;
}
}  // namespace davinci::port::p5
