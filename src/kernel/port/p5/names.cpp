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
#include <omp.h>
#include <string_view>
#include <limits>
#include <map>
#include <stdexcept>

namespace davinci::port::p5 {
namespace {
// Match the interface's case-sensitive globs by Unicode scalar, independent
// of the process locale. In particular ^ is literal in a bracket expression,
// POSIX character classes have no special meaning and NUL does not end a name.
std::u32string codepoints(std::string_view input) {
    std::u32string out;
    for (size_t i = 0; i < input.size();) {
        const auto first = static_cast<unsigned char>(input[i++]);
        char32_t cp = first;
        size_t rest = 0;
        if (first >= 0xf0) { cp &= 7; rest = 3; }
        else if (first >= 0xe0) { cp &= 15; rest = 2; }
        else if (first >= 0xc0) { cp &= 31; rest = 1; }
        for (size_t k = 0; k < rest; ++k) {
            if (i == input.size() || (static_cast<unsigned char>(input[i]) & 0xc0) != 0x80)
                throw std::invalid_argument("names: invalid UTF-8");
            cp = (cp << 6) | (static_cast<unsigned char>(input[i++]) & 63);
        }
        out.push_back(cp);
    }
    return out;
}
struct Token {
    enum Kind { literal, any, star, bracket } kind = literal;
    char32_t value = 0;
    bool negated = false;
    std::vector<std::pair<char32_t, char32_t>> ranges;
    bool matches(char32_t c) const {
        if (kind == any) return true;
        if (kind == literal) return c == value;
        bool found = false;
        for (auto [lo, hi] : ranges) found |= lo <= c && c <= hi;
        return found != negated;
    }
};
Token bracket_token(const std::u32string& pat, size_t begin, size_t end) {
    Token token; token.kind = Token::bracket;
    std::vector<std::u32string> chunks;
    size_t scan = begin + (pat[begin] == U'!' ? 2 : 1);
    while (true) {
        const auto dash = pat.find(U'-', scan);
        if (dash == std::u32string::npos || dash >= end) break;
        chunks.push_back(pat.substr(begin, dash - begin));
        begin = dash + 1; scan = dash + 3;
    }
    if (begin < end) chunks.push_back(pat.substr(begin, end - begin));
    else chunks.back().push_back(U'-');
    // The interface removes inverted ranges before interpreting negation.
    // That order matters: [a--!] becomes [!] and matches any character.
    for (size_t k = chunks.size() - 1; k > 0; --k) {
        if (chunks[k - 1].back() > chunks[k].front()) {
            chunks[k - 1].pop_back();
            chunks[k - 1] += chunks[k].substr(1);
            chunks.erase(chunks.begin() + k);
        }
    }
    std::vector<std::pair<char32_t, bool>> chars;
    for (size_t k = 0; k < chunks.size(); ++k) {
        if (k) chars.emplace_back(U'-', true);
        for (auto c : chunks[k]) chars.emplace_back(c, false);
    }
    size_t i = 0;
    if (!chars.empty() && chars[0].first == U'!') { token.negated = true; ++i; }
    while (i < chars.size()) {
        if (i + 2 < chars.size() && chars[i + 1].second) {
            token.ranges.emplace_back(chars[i].first, chars[i + 2].first); i += 3;
        } else { token.ranges.emplace_back(chars[i].first, chars[i].first); ++i; }
    }
    return token;
}
class Glob {
    std::vector<Token> tokens_;
public:
    explicit Glob(const std::string& pattern) {
        const auto pat = codepoints(pattern);
        for (size_t i = 0; i < pat.size();) {
            Token token; token.value = pat[i++];
            if (token.value == U'*') {
                token.kind = Token::star;
                if (!tokens_.empty() && tokens_.back().kind == Token::star) continue;
            } else if (token.value == U'?') token.kind = Token::any;
            else if (token.value == U'[') {
                size_t end = i;
                if (end < pat.size() && pat[end] == U'!') ++end;
                if (end < pat.size() && pat[end] == U']') ++end;
                while (end < pat.size() && pat[end] != U']') ++end;
                if (end < pat.size()) {
                    token = bracket_token(pat, i, end);
                    i = end + 1;
                }
            }
            tokens_.push_back(std::move(token));
        }
    }
    bool matches(const std::u32string& name) const {
        // Whole-name wildcard matching, with backtracking only to the most
        // recent star; no recursion or locale-dependent regular expressions.
        size_t at = 0, token = 0, star = tokens_.size(), retry = 0;
        while (at < name.size()) {
            if (token < tokens_.size() && tokens_[token].kind == Token::star) {
                star = token++; retry = at;
            } else if (token < tokens_.size() && tokens_[token].matches(name[at])) {
                ++token; ++at;
            } else if (star != tokens_.size() && retry < name.size()) {
                token = star + 1; at = ++retry;
            } else return false;
        }
        while (token < tokens_.size() && tokens_[token].kind == Token::star) ++token;
        return token == tokens_.size();
    }
};
}  // namespace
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
