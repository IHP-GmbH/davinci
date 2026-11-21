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

#include "operations/edge_boolean_operation.hpp"

#include "api/edge_set.hpp"
#include "geometry/property_sidecar.hpp"
#include "io/stream_reader.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) && defined(_GLIBCXX_PARALLEL)
#include <parallel/algorithm>
#define DAVINCI_EDGE_BOOL_SORT __gnu_parallel::sort
#else
#define DAVINCI_EDGE_BOOL_SORT std::sort
#endif

namespace davinci::operations::detail {
std::unique_ptr<davinci::api::EdgeSet> compute_intersections(
    davinci::api::EdgeSet& lhs,
    davinci::api::EdgeSet& rhs
);
}

namespace {

constexpr size_t kEdgeBooleanFlushEdges = 262144;

using I128 = __int128_t;

struct EdgeEvent {
    int64_t ux = 0;
    int64_t uy = 0;
    I128 intercept = 0;
    I128 t = 0;
    int32_t lhs_delta = 0;
    int32_t rhs_delta = 0;
};

struct PendingSpan {
    int64_t ux = 0;
    int64_t uy = 0;
    I128 intercept = 0;
    I128 start = 0;
    I128 end = 0;
    int32_t sign = 0;
};

bool event_less(const EdgeEvent& a, const EdgeEvent& b) {
    if (a.ux != b.ux) return a.ux < b.ux;
    if (a.uy != b.uy) return a.uy < b.uy;
    if (a.intercept != b.intercept) return a.intercept < b.intercept;
    if (a.t != b.t) return a.t < b.t;
    if (a.lhs_delta != b.lhs_delta) return a.lhs_delta < b.lhs_delta;
    return a.rhs_delta < b.rhs_delta;
}

bool same_line(const EdgeEvent& a, const EdgeEvent& b) {
    return a.ux == b.ux &&
           a.uy == b.uy &&
           a.intercept == b.intercept;
}

I128 dot_coord(int64_t ux, int64_t uy, int32_t x, int32_t y) {
    return (static_cast<I128>(ux) * static_cast<I128>(x)) +
           (static_cast<I128>(uy) * static_cast<I128>(y));
}

I128 line_intercept(int64_t ux, int64_t uy, int32_t x, int32_t y) {
    return (-static_cast<I128>(uy) * static_cast<I128>(x)) +
           (static_cast<I128>(ux) * static_cast<I128>(y));
}

bool make_interval(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    bool lhs_side,
    EdgeEvent& start_event,
    EdgeEvent& end_event
) {
    start_event = EdgeEvent{};
    end_event = EdgeEvent{};

    int64_t dx = static_cast<int64_t>(x2) - static_cast<int64_t>(x1);
    int64_t dy = static_cast<int64_t>(y2) - static_cast<int64_t>(y1);
    if (dx == 0 && dy == 0) {
        return false;
    }

    const int64_t g = std::gcd(std::llabs(dx), std::llabs(dy));
    dx /= g;
    dy /= g;

    if (dx < 0 || (dx == 0 && dy < 0)) {
        dx = -dx;
        dy = -dy;
    }

    const I128 t1 = dot_coord(dx, dy, x1, y1);
    const I128 t2 = dot_coord(dx, dy, x2, y2);
    if (t1 == t2) {
        return false;
    }

    const I128 intercept = line_intercept(dx, dy, x1, y1);
    const I128 start = std::min(t1, t2);
    const I128 end = std::max(t1, t2);
    const int32_t sign = (t2 > t1) ? 1 : -1;

    start_event.ux = dx;
    start_event.uy = dy;
    start_event.intercept = intercept;
    start_event.t = start;

    end_event.ux = dx;
    end_event.uy = dy;
    end_event.intercept = intercept;
    end_event.t = end;

    if (lhs_side) {
        start_event.lhs_delta = sign;
        end_event.lhs_delta = -sign;
    } else {
        start_event.rhs_delta = sign;
        end_event.rhs_delta = -sign;
    }
    return true;
}

int32_t signed_coverage_sign(int64_t value) {
    if (value > 0) return 1;
    if (value < 0) return -1;
    return 0;
}

int32_t boolean_span_sign(
    int64_t lhs_active,
    int64_t rhs_active,
    davinci::operations::EdgeBooleanOp op
) {
    switch (op) {
        case davinci::operations::EdgeBooleanOp::Or:
            return signed_coverage_sign(lhs_active + rhs_active);
        case davinci::operations::EdgeBooleanOp::And:
            if (lhs_active == 0 || rhs_active == 0) {
                return 0;
            }
            return signed_coverage_sign(lhs_active);
        case davinci::operations::EdgeBooleanOp::Xor:
            if ((lhs_active == 0) == (rhs_active == 0)) {
                return 0;
            }
            return lhs_active != 0
                ? signed_coverage_sign(lhs_active)
                : signed_coverage_sign(rhs_active);
        case davinci::operations::EdgeBooleanOp::Not:
            if (lhs_active == 0 || rhs_active != 0) {
                return 0;
            }
            return signed_coverage_sign(lhs_active);
    }
    throw std::runtime_error("unsupported edge boolean operation");
}

int32_t checked_i128_to_i32(I128 value) {
    if (value < static_cast<I128>(std::numeric_limits<int32_t>::min()) ||
        value > static_cast<I128>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("edge boolean output coordinate exceeds int32 range");
    }
    return static_cast<int32_t>(value);
}

int32_t divide_coord_exact(I128 numerator, I128 denominator) {
    if (denominator == 0) {
        throw std::runtime_error("edge boolean encountered a degenerate line key");
    }
    if ((numerator % denominator) != 0) {
        throw std::runtime_error("edge boolean failed to reconstruct an integral endpoint");
    }
    return checked_i128_to_i32(numerator / denominator);
}

void point_from_line_param(
    int64_t ux,
    int64_t uy,
    I128 intercept,
    I128 t,
    int32_t& out_x,
    int32_t& out_y
) {
    const I128 ux_i = static_cast<I128>(ux);
    const I128 uy_i = static_cast<I128>(uy);
    const I128 denom = (ux_i * ux_i) + (uy_i * uy_i);

    out_x = divide_coord_exact((ux_i * t) - (uy_i * intercept), denom);
    out_y = divide_coord_exact((uy_i * t) + (ux_i * intercept), denom);
}

bool append_interval_edge(
    const PendingSpan& span,
    std::vector<int32_t>& coords
) {
    if (span.sign == 0 || span.start == span.end) {
        return false;
    }

    const I128 start_t = span.sign > 0 ? span.start : span.end;
    const I128 end_t = span.sign > 0 ? span.end : span.start;

    int32_t x1 = 0;
    int32_t y1 = 0;
    int32_t x2 = 0;
    int32_t y2 = 0;
    point_from_line_param(
        span.ux,
        span.uy,
        span.intercept,
        start_t,
        x1,
        y1
    );
    point_from_line_param(
        span.ux,
        span.uy,
        span.intercept,
        end_t,
        x2,
        y2
    );

    if (x1 == x2 && y1 == y2) {
        return false;
    }

    coords.push_back(x1);
    coords.push_back(y1);
    coords.push_back(x2);
    coords.push_back(y2);
    return true;
}

void collect_intervals(
    davinci::api::EdgeSet& source,
    std::vector<EdgeEvent>& events,
    bool lhs_side
) {
    source.finalize_writes();
    if (source.size() == 0) {
        return;
    }

    davinci::io::StreamReader reader(source.path());
    const size_t expected_bytes = source.size() * 4u * sizeof(int32_t);
    if (reader.size() < expected_bytes) {
        throw std::runtime_error("edge boolean encountered truncated edge cache");
    }

    const int32_t* coords = reinterpret_cast<const int32_t*>(reader.data());
    EdgeEvent start_event;
    EdgeEvent end_event;
    for (size_t i = 0; i < source.size(); ++i) {
        const size_t off = i * 4u;
        if (make_interval(
                coords[off],
                coords[off + 1u],
                coords[off + 2u],
                coords[off + 3u],
                lhs_side,
                start_event,
                end_event)) {
            events.push_back(start_event);
            events.push_back(end_event);
        }
    }
}


struct PropertyEdgeEvent {
    int64_t ux = 0;
    int64_t uy = 0;
    I128 intercept = 0;
    I128 t = 0;
    int32_t property_id = 0;
    int32_t delta = 0;
    bool lhs_side = false;
};

bool property_event_less(const PropertyEdgeEvent& a, const PropertyEdgeEvent& b) {
    if (a.ux != b.ux) return a.ux < b.ux;
    if (a.uy != b.uy) return a.uy < b.uy;
    if (a.intercept != b.intercept) return a.intercept < b.intercept;
    if (a.t != b.t) return a.t < b.t;
    if (a.lhs_side != b.lhs_side) return a.lhs_side < b.lhs_side;
    if (a.property_id != b.property_id) return a.property_id < b.property_id;
    return a.delta < b.delta;
}

bool same_property_line(const PropertyEdgeEvent& a, const PropertyEdgeEvent& b) {
    return a.ux == b.ux &&
           a.uy == b.uy &&
           a.intercept == b.intercept;
}

struct PropertyCanonicalizer {
    std::unordered_map<std::string, int32_t> signature_to_id;
    std::vector<int32_t> output_property_by_canonical;
    std::vector<davinci::geometry::OutputPropertySet> output_property_sets;

    PropertyCanonicalizer() {
        signature_to_id.emplace(std::string{}, 0);
        output_property_by_canonical.push_back(-1);
    }

    int32_t canonical_id_for(
        const davinci::api::EdgeSet& source,
        int32_t property_set_idx
    ) {
        std::string signature;
        if (property_set_idx >= 0 &&
            static_cast<size_t>(property_set_idx) < source.property_sets().size()) {
            signature = davinci::geometry::properties::canonical_property_signature(
                source.property_sets()[static_cast<size_t>(property_set_idx)]
            );
        }

        auto it = signature_to_id.find(signature);
        if (it != signature_to_id.end()) {
            return it->second;
        }

        const int32_t id = static_cast<int32_t>(signature_to_id.size());
        signature_to_id.emplace(std::move(signature), id);
        output_property_by_canonical.resize(static_cast<size_t>(id) + 1u, -1);
        return id;
    }

    int32_t output_property_for_lhs(
        int32_t canonical_id,
        const davinci::api::EdgeSet& source,
        int32_t source_property_set_idx
    ) {
        if (canonical_id <= 0 ||
            source_property_set_idx < 0 ||
            static_cast<size_t>(source_property_set_idx) >= source.property_sets().size()) {
            return -1;
        }

        if (static_cast<size_t>(canonical_id) >= output_property_by_canonical.size()) {
            output_property_by_canonical.resize(static_cast<size_t>(canonical_id) + 1u, -1);
        }

        int32_t& out_idx = output_property_by_canonical[static_cast<size_t>(canonical_id)];
        if (out_idx < 0) {
            out_idx = static_cast<int32_t>(output_property_sets.size());
            output_property_sets.push_back(
                source.property_sets()[static_cast<size_t>(source_property_set_idx)]
            );
        }
        return out_idx;
    }

    int32_t output_property_for_canonical(int32_t canonical_id) const {
        if (canonical_id < 0 ||
            static_cast<size_t>(canonical_id) >= output_property_by_canonical.size()) {
            return -1;
        }
        return output_property_by_canonical[static_cast<size_t>(canonical_id)];
    }
};

void collect_property_intervals(
    davinci::api::EdgeSet& source,
    std::vector<PropertyEdgeEvent>& events,
    bool lhs_side,
    bool keep_lhs_properties,
    PropertyCanonicalizer& canonicalizer
) {
    source.finalize_writes();
    if (source.size() == 0) {
        return;
    }

    davinci::io::StreamReader reader(source.path());
    const size_t expected_bytes = source.size() * 4u * sizeof(int32_t);
    if (reader.size() < expected_bytes) {
        throw std::runtime_error("edge property boolean encountered truncated edge cache");
    }

    std::unique_ptr<davinci::io::StreamReader> property_reader;
    const int32_t* property_ids = nullptr;
    if (source.has_properties()) {
        property_reader = std::make_unique<davinci::io::StreamReader>(source.property_ids_path());
        const size_t expected_property_bytes = source.size() * sizeof(int32_t);
        if (property_reader->size() < expected_property_bytes) {
            throw std::runtime_error("edge property boolean encountered truncated property sidecar");
        }
        property_ids = reinterpret_cast<const int32_t*>(property_reader->data());
    }

    const int32_t* coords = reinterpret_cast<const int32_t*>(reader.data());
    EdgeEvent start_event;
    EdgeEvent end_event;
    for (size_t i = 0; i < source.size(); ++i) {
        const size_t off = i * 4u;
        if (!make_interval(
                coords[off],
                coords[off + 1u],
                coords[off + 2u],
                coords[off + 3u],
                lhs_side,
                start_event,
                end_event)) {
            continue;
        }

        const int32_t source_property_id = property_ids ? property_ids[i] : -1;
        const int32_t canonical_id = canonicalizer.canonical_id_for(source, source_property_id);
        if (lhs_side && keep_lhs_properties) {
            canonicalizer.output_property_for_lhs(canonical_id, source, source_property_id);
        }

        PropertyEdgeEvent property_start;
        property_start.ux = start_event.ux;
        property_start.uy = start_event.uy;
        property_start.intercept = start_event.intercept;
        property_start.t = start_event.t;
        property_start.property_id = canonical_id;
        property_start.delta = lhs_side ? start_event.lhs_delta : start_event.rhs_delta;
        property_start.lhs_side = lhs_side;

        PropertyEdgeEvent property_end = property_start;
        property_end.t = end_event.t;
        property_end.delta = lhs_side ? end_event.lhs_delta : end_event.rhs_delta;

        events.push_back(property_start);
        events.push_back(property_end);
    }
}

int64_t active_value(const std::map<int32_t, int64_t>& active, int32_t property_id) {
    const auto it = active.find(property_id);
    return it == active.end() ? 0 : it->second;
}

bool property_boolean_selected(
    int32_t lhs_property_id,
    const std::map<int32_t, int64_t>& rhs_active,
    int64_t rhs_total,
    davinci::operations::EdgeBooleanOp op,
    davinci::geometry::PropertyConstraint property_constraint
) {
    int64_t related_rhs = rhs_total;
    switch (property_constraint) {
        case davinci::geometry::PropertyConstraint::IgnoreProperties:
        case davinci::geometry::PropertyConstraint::NoPropertyConstraint:
            related_rhs = rhs_total;
            break;
        case davinci::geometry::PropertyConstraint::SamePropertiesConstraint:
        case davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop:
            related_rhs = active_value(rhs_active, lhs_property_id);
            break;
        case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraint:
        case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop:
            related_rhs = rhs_total - active_value(rhs_active, lhs_property_id);
            break;
    }

    if (op == davinci::operations::EdgeBooleanOp::And) {
        return related_rhs != 0;
    }
    if (op == davinci::operations::EdgeBooleanOp::Not) {
        return related_rhs == 0;
    }
    throw std::runtime_error("property-constrained edge boolean only supports and/not");
}

void apply_property_delta(
    std::map<int32_t, int64_t>& active,
    int64_t& total,
    int32_t property_id,
    int32_t delta
) {
    if (delta == 0) {
        return;
    }
    total += delta;
    int64_t& value = active[property_id];
    value += delta;
    if (value == 0) {
        active.erase(property_id);
    }
}

std::unique_ptr<davinci::api::EdgeSet> compute_property_boolean(
    davinci::api::EdgeSet& lhs,
    davinci::api::EdgeSet& rhs,
    davinci::operations::EdgeBooleanOp op,
    davinci::geometry::PropertyConstraint property_constraint
) {
    if (op != davinci::operations::EdgeBooleanOp::And &&
        op != davinci::operations::EdgeBooleanOp::Not) {
        throw std::runtime_error("property-constrained edge boolean only supports and/not");
    }

    const uint32_t layer_key = lhs.layer_key();
    if ((op == davinci::operations::EdgeBooleanOp::And && (lhs.size() == 0 || rhs.size() == 0)) ||
        (op == davinci::operations::EdgeBooleanOp::Not && lhs.size() == 0)) {
        auto output = std::make_unique<davinci::api::EdgeSet>(layer_key, false);
        output->finalize_writes();
        return output;
    }

    const bool keep_lhs_properties = davinci::geometry::pc_keep(property_constraint);
    PropertyCanonicalizer canonicalizer;
    std::vector<PropertyEdgeEvent> events;
    events.reserve((lhs.size() + rhs.size()) * 2u);
    collect_property_intervals(lhs, events, true, keep_lhs_properties, canonicalizer);
    collect_property_intervals(rhs, events, false, false, canonicalizer);

    const bool output_has_properties = keep_lhs_properties && !canonicalizer.output_property_sets.empty();
    auto output = std::make_unique<davinci::api::EdgeSet>(layer_key, false, output_has_properties);
    if (output_has_properties) {
        output->set_property_sets(std::move(canonicalizer.output_property_sets));
    }

    if (events.empty()) {
        output->finalize_writes();
        return output;
    }

    DAVINCI_EDGE_BOOL_SORT(events.begin(), events.end(), property_event_less);

    std::vector<int32_t> out_coords;
    std::vector<int32_t> out_property_ids;
    out_coords.reserve(kEdgeBooleanFlushEdges * 4u);
    if (output_has_properties) {
        out_property_ids.reserve(kEdgeBooleanFlushEdges);
    }

    auto flush_output = [&]() {
        if (out_coords.empty()) {
            return;
        }
        output->append_raw_edges(
            out_coords.data(),
            out_coords.size() / 4u,
            nullptr,
            output_has_properties ? out_property_ids.data() : nullptr
        );
        out_coords.clear();
        out_property_ids.clear();
    };

    auto flush_span = [&](const PendingSpan& span, int32_t output_property_id) {
        if (!append_interval_edge(span, out_coords)) {
            return;
        }
        if (output_has_properties) {
            out_property_ids.push_back(output_property_id);
        }
        if ((out_coords.size() / 4u) >= kEdgeBooleanFlushEdges) {
            flush_output();
        }
    };

    std::map<int32_t, int64_t> lhs_active;
    std::map<int32_t, int64_t> rhs_active;
    std::map<int32_t, PendingSpan> pending_by_output_property;

    size_t i = 0;
    while (i < events.size()) {
        const PropertyEdgeEvent line = events[i];
        I128 previous_t = line.t;
        lhs_active.clear();
        rhs_active.clear();
        pending_by_output_property.clear();
        int64_t lhs_total = 0;
        int64_t rhs_total = 0;

        while (i < events.size() && same_property_line(line, events[i])) {
            const I128 current_t = events[i].t;
            if (current_t > previous_t) {
                std::map<int32_t, int64_t> selected_by_output_property;
                if (!lhs_active.empty()) {
                    for (const auto& [lhs_property_id, lhs_value] : lhs_active) {
                        if (lhs_value == 0) {
                            continue;
                        }
                        if (!property_boolean_selected(
                                lhs_property_id,
                                rhs_active,
                                rhs_total,
                                op,
                                property_constraint)) {
                            continue;
                        }
                        const int32_t output_property_id = output_has_properties
                            ? canonicalizer.output_property_for_canonical(lhs_property_id)
                            : 0;
                        selected_by_output_property[output_property_id] += lhs_value;
                    }
                }

                for (auto it = pending_by_output_property.begin();
                     it != pending_by_output_property.end();) {
                    const auto selected_it = selected_by_output_property.find(it->first);
                    const int32_t selected_sign = selected_it == selected_by_output_property.end()
                        ? 0
                        : signed_coverage_sign(selected_it->second);
                    if (selected_sign == 0 || selected_sign != it->second.sign) {
                        flush_span(it->second, it->first);
                        it = pending_by_output_property.erase(it);
                    } else {
                        ++it;
                    }
                }

                for (const auto& [output_property_id, selected_value] : selected_by_output_property) {
                    const int32_t span_sign = signed_coverage_sign(selected_value);
                    if (span_sign == 0) {
                        continue;
                    }

                    auto pending_it = pending_by_output_property.find(output_property_id);
                    if (pending_it != pending_by_output_property.end()) {
                        if (pending_it->second.sign == span_sign &&
                            pending_it->second.end == previous_t) {
                            pending_it->second.end = current_t;
                            continue;
                        }
                        flush_span(pending_it->second, output_property_id);
                        pending_by_output_property.erase(pending_it);
                    }

                    PendingSpan span;
                    span.ux = line.ux;
                    span.uy = line.uy;
                    span.intercept = line.intercept;
                    span.start = previous_t;
                    span.end = current_t;
                    span.sign = span_sign;
                    pending_by_output_property.emplace(output_property_id, span);
                }

                previous_t = current_t;
            }

            while (i < events.size() &&
                   same_property_line(line, events[i]) &&
                   events[i].t == current_t) {
                if (events[i].lhs_side) {
                    apply_property_delta(
                        lhs_active,
                        lhs_total,
                        events[i].property_id,
                        events[i].delta
                    );
                } else {
                    apply_property_delta(
                        rhs_active,
                        rhs_total,
                        events[i].property_id,
                        events[i].delta
                    );
                }
                ++i;
            }
        }

        for (const auto& [output_property_id, pending] : pending_by_output_property) {
            flush_span(pending, output_property_id);
        }
    }

    flush_output();
    output->finalize_writes();
    return output;
}

std::unique_ptr<davinci::api::EdgeSet> compute_boolean(
    davinci::api::EdgeSet& lhs,
    davinci::api::EdgeSet& rhs,
    davinci::operations::EdgeBooleanOp op
) {
    const uint32_t layer_key = lhs.layer_key();
    auto output = std::make_unique<davinci::api::EdgeSet>(layer_key, false);

    if (((op == davinci::operations::EdgeBooleanOp::Or ||
          op == davinci::operations::EdgeBooleanOp::Xor) && lhs.size() == 0 && rhs.size() == 0) ||
        (op == davinci::operations::EdgeBooleanOp::And && (lhs.size() == 0 || rhs.size() == 0)) ||
        (op == davinci::operations::EdgeBooleanOp::Not && lhs.size() == 0)) {
        output->finalize_writes();
        return output;
    }

    std::vector<EdgeEvent> events;
    events.reserve((lhs.size() + rhs.size()) * 2u);
    collect_intervals(lhs, events, true);
    collect_intervals(rhs, events, false);

    if (events.empty()) {
        output->finalize_writes();
        return output;
    }

    DAVINCI_EDGE_BOOL_SORT(events.begin(), events.end(), event_less);

    std::vector<int32_t> out_coords;
    out_coords.reserve(kEdgeBooleanFlushEdges * 4u);
    auto flush_output = [&]() {
        if (out_coords.empty()) {
            return;
        }
        output->append_raw_edges(out_coords.data(), out_coords.size() / 4u, nullptr);
        out_coords.clear();
    };
    auto flush_span = [&](PendingSpan& span, bool& has_span) {
        if (!has_span) {
            return;
        }
        append_interval_edge(span, out_coords);
        if ((out_coords.size() / 4u) >= kEdgeBooleanFlushEdges) {
            flush_output();
        }
        has_span = false;
    };

    size_t i = 0;
    while (i < events.size()) {
        const EdgeEvent line = events[i];
        I128 previous_t = line.t;
        int64_t lhs_active = 0;
        int64_t rhs_active = 0;
        PendingSpan pending;
        bool has_pending = false;

        while (i < events.size() && same_line(line, events[i])) {
            const I128 current_t = events[i].t;
            if (current_t > previous_t) {
                const int32_t span_sign = boolean_span_sign(lhs_active, rhs_active, op);
                if (span_sign == 0) {
                    flush_span(pending, has_pending);
                } else if (has_pending &&
                           pending.sign == span_sign &&
                           pending.end == previous_t) {
                    pending.end = current_t;
                } else {
                    flush_span(pending, has_pending);
                    pending.ux = line.ux;
                    pending.uy = line.uy;
                    pending.intercept = line.intercept;
                    pending.start = previous_t;
                    pending.end = current_t;
                    pending.sign = span_sign;
                    has_pending = true;
                }
                previous_t = current_t;
            }

            while (i < events.size() &&
                   same_line(line, events[i]) &&
                   events[i].t == current_t) {
                lhs_active += events[i].lhs_delta;
                rhs_active += events[i].rhs_delta;
                ++i;
            }
        }

        flush_span(pending, has_pending);
    }

    flush_output();
    output->finalize_writes();
    return output;
}


std::pair<std::unique_ptr<davinci::api::EdgeSet>, std::unique_ptr<davinci::api::EdgeSet>>
compute_andnot(
    davinci::api::EdgeSet& lhs,
    davinci::api::EdgeSet& rhs
) {
    const uint32_t layer_key = lhs.layer_key();
    auto and_output = std::make_unique<davinci::api::EdgeSet>(layer_key, false);
    auto not_output = std::make_unique<davinci::api::EdgeSet>(layer_key, false);

    if (lhs.size() == 0) {
        and_output->finalize_writes();
        not_output->finalize_writes();
        return {std::move(and_output), std::move(not_output)};
    }

    std::vector<EdgeEvent> events;
    events.reserve((lhs.size() + rhs.size()) * 2u);
    collect_intervals(lhs, events, true);
    collect_intervals(rhs, events, false);

    if (events.empty()) {
        and_output->finalize_writes();
        not_output->finalize_writes();
        return {std::move(and_output), std::move(not_output)};
    }

    DAVINCI_EDGE_BOOL_SORT(events.begin(), events.end(), event_less);

    std::vector<int32_t> and_coords;
    std::vector<int32_t> not_coords;
    and_coords.reserve(kEdgeBooleanFlushEdges * 4u);
    not_coords.reserve(kEdgeBooleanFlushEdges * 4u);

    auto flush_output = [](davinci::api::EdgeSet& output, std::vector<int32_t>& coords) {
        if (coords.empty()) {
            return;
        }
        output.append_raw_edges(coords.data(), coords.size() / 4u, nullptr);
        coords.clear();
    };

    auto flush_span = [&](PendingSpan& span,
                          bool& has_span,
                          std::vector<int32_t>& coords,
                          davinci::api::EdgeSet& output) {
        if (!has_span) {
            return;
        }
        append_interval_edge(span, coords);
        if ((coords.size() / 4u) >= kEdgeBooleanFlushEdges) {
            flush_output(output, coords);
        }
        has_span = false;
    };

    auto update_span = [&](int32_t span_sign,
                           const EdgeEvent& line,
                           I128 previous_t,
                           I128 current_t,
                           PendingSpan& pending,
                           bool& has_pending,
                           std::vector<int32_t>& coords,
                           davinci::api::EdgeSet& output) {
        if (span_sign == 0) {
            flush_span(pending, has_pending, coords, output);
        } else if (has_pending &&
                   pending.sign == span_sign &&
                   pending.end == previous_t) {
            pending.end = current_t;
        } else {
            flush_span(pending, has_pending, coords, output);
            pending.ux = line.ux;
            pending.uy = line.uy;
            pending.intercept = line.intercept;
            pending.start = previous_t;
            pending.end = current_t;
            pending.sign = span_sign;
            has_pending = true;
        }
    };

    size_t i = 0;
    while (i < events.size()) {
        const EdgeEvent line = events[i];
        I128 previous_t = line.t;
        int64_t lhs_active = 0;
        int64_t rhs_active = 0;
        PendingSpan and_pending;
        PendingSpan not_pending;
        bool has_and_pending = false;
        bool has_not_pending = false;

        while (i < events.size() && same_line(line, events[i])) {
            const I128 current_t = events[i].t;
            if (current_t > previous_t) {
                update_span(
                    boolean_span_sign(lhs_active, rhs_active, davinci::operations::EdgeBooleanOp::And),
                    line,
                    previous_t,
                    current_t,
                    and_pending,
                    has_and_pending,
                    and_coords,
                    *and_output
                );
                update_span(
                    boolean_span_sign(lhs_active, rhs_active, davinci::operations::EdgeBooleanOp::Not),
                    line,
                    previous_t,
                    current_t,
                    not_pending,
                    has_not_pending,
                    not_coords,
                    *not_output
                );
                previous_t = current_t;
            }

            while (i < events.size() &&
                   same_line(line, events[i]) &&
                   events[i].t == current_t) {
                lhs_active += events[i].lhs_delta;
                rhs_active += events[i].rhs_delta;
                ++i;
            }
        }

        flush_span(and_pending, has_and_pending, and_coords, *and_output);
        flush_span(not_pending, has_not_pending, not_coords, *not_output);
    }

    flush_output(*and_output, and_coords);
    flush_output(*not_output, not_coords);
    and_output->finalize_writes();
    not_output->finalize_writes();
    return {std::move(and_output), std::move(not_output)};
}

} // namespace

namespace davinci::operations {

std::unique_ptr<api::EdgeSet> boolean_edges(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs,
    EdgeBooleanOp op
) {
    switch (op) {
        case EdgeBooleanOp::Or:
        case EdgeBooleanOp::And:
        case EdgeBooleanOp::Xor:
        case EdgeBooleanOp::Not:
            return compute_boolean(lhs, rhs, op);
    }
    throw std::runtime_error("unsupported edge boolean operation");
}

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>> andnot_edges(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs
) {
    return compute_andnot(lhs, rhs);
}

std::unique_ptr<api::EdgeSet> intersections_edges(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs
) {
    return detail::compute_intersections(lhs, rhs);
}

std::unique_ptr<api::EdgeSet> boolean_edges_with_properties(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs,
    EdgeBooleanOp op,
    davinci::geometry::PropertyConstraint property_constraint
) {
    if (davinci::geometry::pc_skip(property_constraint)) {
        return boolean_edges(lhs, rhs, op);
    }
    return compute_property_boolean(lhs, rhs, op, property_constraint);
}

} // namespace davinci::operations
