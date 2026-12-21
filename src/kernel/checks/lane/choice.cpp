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

// Deterministic engine workloads, exactness checks and persistent per-operation choices.
#include "checks/lane/choice.hpp"
#include "checks/lane/cache.hpp"
#include <link.h>
#include <cstring>
#include <sched.h>
#include "checks/distance_checks.hpp"
#include "connectivity/net_components.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace davinci::checks::lane {
namespace {
// A synthetic layer of `edges / 4` boxes on a grid, edges clockwise (interior on the right),
// 100 dbu boxes 140 apart with every seventh one moved 13 dbu: gaps of 27, 40 and 53 dbu
// against a 50 dbu rule, so some pairs violate, some do not, and some are shielded.
struct BoxLayer {
    std::vector<std::int32_t> rows;  // (n, 4)
    std::vector<std::int32_t> ids;   // (n,)
    std::int64_t edges = 0;
};

// The calibration workloads' divisor: 1 (the full workloads, 262,144 edges and 131,072 rings)
// unless DAVINCI_LANE_CALIBRATION_DIVISOR names a power of two from 2 to 256. FOR TESTS ONLY: the
// test suite runs the same calibration code path on workloads 64x smaller, so a test that
// calibrates in a subprocess under a loaded CI machine finishes in a fraction of a second
// instead of several seconds. The divisor is part of the choice key, so a choice measured on a
// small workload is never reused by a full one. Read at every call (tests set it per process). O(1).
std::int64_t calibration_divisor() {
    const char* text = std::getenv("DAVINCI_LANE_CALIBRATION_DIVISOR");
    if (text == nullptr) return 1;
    const long long value = std::atoll(text);
    return (value >= 2 && value <= 256 && (value & (value - 1)) == 0) ? value : 1;
}

// Construct a deterministic grid with the requested edge count; O(edges) space and time.
BoxLayer make_boxes(std::int64_t edges) {
    BoxLayer layer;
    const std::int64_t boxes = std::max<std::int64_t>(1, edges / 4);
    const auto side = static_cast<std::int64_t>(std::ceil(std::sqrt(static_cast<double>(boxes))));
    layer.rows.reserve(static_cast<std::size_t>(boxes * 16));
    layer.ids.reserve(static_cast<std::size_t>(boxes * 4));
    for (std::int64_t b = 0; b < boxes; ++b) {
        const std::int64_t col = b % side;
        const std::int64_t row = b / side;
        const std::int32_t shift = (b % 7 == 0) ? 13 : 0;
        const auto x0 = static_cast<std::int32_t>(col * 140 + shift);
        const auto y0 = static_cast<std::int32_t>(row * 140);
        const std::int32_t x1 = x0 + 100;
        const std::int32_t y1 = y0 + 100;
        const std::int32_t ring[5][2] = {{x0, y0}, {x0, y1}, {x1, y1}, {x1, y0}, {x0, y0}};
        for (int e = 0; e < 4; ++e) {
            layer.rows.insert(layer.rows.end(), {ring[e][0], ring[e][1], ring[e + 1][0], ring[e + 1][1]});
            layer.ids.push_back(static_cast<std::int32_t>(b));
        }
    }
    layer.edges = boxes * 4;
    return layer;
}

// The check's rows as a sorted list of 8-value rows (first edge, second edge).
std::vector<std::array<std::int64_t, 8>> row_set(const checks::PositiveResult& result) {
    std::vector<std::array<std::int64_t, 8>> rows(static_cast<std::size_t>(result.rows));
    for (std::int64_t r = 0; r < result.rows; ++r) {
        for (int c = 0; c < 4; ++c) {
            rows[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                result.first[static_cast<std::size_t>(4 * r + c)];
            rows[static_cast<std::size_t>(r)][static_cast<std::size_t>(4 + c)] =
                result.second[static_cast<std::size_t>(4 * r + c)];
        }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// A two-layer stack with overlapping, touching-only and separated rectangles. O(rings).
struct RingLayer {
    std::vector<std::int32_t> x, y;
    std::vector<std::int64_t> sizes;
};

// Construct 65,536 rings on each layer (divided by calibration_divisor()); every third upper
// ring only touches its lower ring. Returns owned coordinates; no engine work is timed while
// preparing them. O(rings).
std::array<RingLayer, 2> make_stack(bool small) {
    std::array<RingLayer, 2> stack;
    const int per_layer = static_cast<int>(65536 / calibration_divisor() / (small ? 4 : 1));
    for (int layer = 0; layer < 2; ++layer) {
        RingLayer& out = stack[layer];
        for (int ring = 0; ring < per_layer; ++ring) {
            const int x = (ring % 256) * 140 + (layer ? 95 + (ring % 3) * 5 : 0);
            const int y = (ring / 256) * 140 + (layer ? 45 : 0);
            const int width = layer ? 20 : 100;
            out.x.insert(out.x.end(), {x, x, x + width, x + width});
            out.y.insert(out.y.end(), {y, y + width, y + width, y});
            out.sizes.push_back(4);
        }
    }
    return stack;
}

// Canonical rows of one space answer, flattened after sorting; O(rows log rows).
std::vector<std::int64_t> canonical_rows(const checks::PositiveResult& result) {
    const auto rows = row_set(result);
    std::vector<std::int64_t> out;
    out.reserve(rows.size() * 8);
    for (const auto& row : rows) out.insert(out.end(), row.begin(), row.end());
    return out;
}

// Warm once and retain the best of two engine calls. Exactness covers every call and
// device participation must be observed each time. O(three calls + answer comparisons).
template <class Run>
ChoiceMeasurement time_calls(Run run, int repeats = 3) {
    ChoiceMeasurement result;
    result.seconds = std::numeric_limits<double>::infinity();
    result.answered = true;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        double seconds = 0;
        bool answered = false;
        auto answer = run(seconds, answered);
        result.answered = result.answered && answered;
        if (repeat == 0) {
            result.answer = std::move(answer);
            if (repeats == 1) result.seconds = seconds;
        }
        else {
            result.answered = result.answered && answer == result.answer;
            result.seconds = std::min(result.seconds, seconds);
        }
    }
    return result;
}

// Measure the real positive-check pipeline with exactly the same options and input on
// CPU and device; sorting is outside the timer. Requires a selected trial for device. O(check).
// `keep_answer` false (a run fitting its CPU lines, which needs only the row count): no sorted
// copies of the rows, which on the output-heavy point would triple the call's peak memory.
ChoiceMeasurement measure_space(int threads, bool device, bool small, int repeats = 3, bool dense = false,
                                bool keep_answer = true) {
    const BoxLayer layer = make_boxes(262144 / calibration_divisor() / ((small || dense) ? 4 : 1));
    checks::EdgeSpan span;
    span.edges = layer.rows.data();
    span.poly_ids = layer.ids.data();
    span.n = layer.edges;
    checks::CheckOptions options;
    options.pool = checks::POOL_SELF;
    options.rule_dbu = dense ? 700.0 : 50.0;
    // The output-heavy point isolates record production and ordering from shielding.
    options.with_shielding = !dense;
    options.threads = threads;
    options.lane_budget_bytes = device ? (std::int64_t{1} << 30) : 0;
    options.lane_min_edges = 0;
    std::int64_t rows = -1;
    auto measured = time_calls([&](double& seconds, bool& answered) {
        const auto before = counters();
        checks::PositiveResult result;
        const auto began = std::chrono::steady_clock::now();
        checks::positive_check_pairs(checks::CompareOp::Lt, span, span, options, result);
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        const auto after = counters();
        answered = !device || (after.device_decided_calls > before.device_decided_calls &&
                               after.rejected_answers == before.rejected_answers);
        if (rows < 0) rows = result.rows;
        return keep_answer ? canonical_rows(result) : std::vector<std::int64_t>();
    }, repeats);
    measured.rows = rows;
    return measured;
}

// Measure cppnets' C++ entry point on the same two-layer stack; dense labels compare
// directly. Requires a selected trial for device; all three joins must run there. O(extraction).
ChoiceMeasurement measure_nets(int threads, bool device, bool small, int repeats = 3) {
    const auto stack = make_stack(small);
    std::vector<connectivity::RingSpan> layers;
    for (const auto& layer : stack)
        layers.push_back({layer.x.data(), layer.y.data(), false, layer.sizes.data(),
                          layer.sizes.size(), layer.x.size()});
    connectivity::NetLaneOptions options;
    options.min_rings = device ? 1 : 0;
    options.min_join_rings = 1;
    options.budget_bytes = device ? (std::int64_t{1} << 30) : 0;
    return time_calls([&](double& seconds, bool& answered) {
        std::vector<std::int64_t> labels(layers[0].rings + layers[1].rings);
        connectivity::NetComponentStats stats;
        const auto before = counters().net_decided_joins;
        const auto began = std::chrono::steady_clock::now();
        connectivity::net_components(layers, {{0, 0}, {1, 1}, {0, 1}}, threads, labels.data(), stats, options);
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        answered = !device || (stats.device_joins == 3 && counters().net_decided_joins - before == 3);
        return labels;
    }, repeats);
}

// Lowercase ASCII selectors/device names, preserving other bytes. O(text).
std::string lower(std::string value) {
    for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

// Stable FNV-1a key for source, candidate facts and host team; O(text).
std::uint64_t hash_text(const std::string& text) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (unsigned char c : text) hash = (hash ^ c) * 1099511628211ULL;
    return hash;
}

// CPU model from the local kernel; no external process or network. O(cpuinfo).
std::string cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line))
        // a prefix test that C++17 compiles (the tests build this file as C++17)
        if (line.compare(0, 10, "model name") == 0 || line.compare(0, 8, "Hardware") == 0) return line;
    return "unknown CPU";
}

// Read GNU build-id notes from the loaded object containing the CPU reference. No file
// is reopened: an installer can replace that pathname while this image stays mapped.
// Include the exact CPU affinity mask: equal CPU counts can hide different core speeds.
// Empty means no reusable evidence; O(loaded program headers + note bytes + CPU_SETSIZE).
std::string reference_fingerprint(bool with_affinity = true) {
    struct Search { std::uintptr_t address; std::string id; } search{reinterpret_cast<std::uintptr_t>(&measure_choice), {}};
    ::dl_iterate_phdr(+[](dl_phdr_info* image, std::size_t, void* opaque) {
        auto& search = *static_cast<Search*>(opaque);
        bool contains = false;
        for (ElfW(Half) i = 0; i < image->dlpi_phnum; ++i) {
            const auto& segment = image->dlpi_phdr[i];
            const auto begin = image->dlpi_addr + segment.p_vaddr;
            if (segment.p_type == PT_LOAD && search.address >= begin && search.address - begin < segment.p_memsz)
                contains = true;
        }
        if (!contains) return 0;
        for (ElfW(Half) i = 0; i < image->dlpi_phnum; ++i) {
            const auto& segment = image->dlpi_phdr[i];
            if (segment.p_type != PT_NOTE) continue;
            const auto* bytes = reinterpret_cast<const unsigned char*>(image->dlpi_addr + segment.p_vaddr);
            std::size_t offset = 0;
            while (offset <= segment.p_memsz && segment.p_memsz - offset >= sizeof(ElfW(Nhdr))) {
                ElfW(Nhdr) note{};
                std::memcpy(&note, bytes + offset, sizeof(note));
                offset += sizeof(note);
                const auto names = (std::size_t(note.n_namesz) + 3) & ~std::size_t(3);
                const auto data = (std::size_t(note.n_descsz) + 3) & ~std::size_t(3);
                if (names > segment.p_memsz - offset || data > segment.p_memsz - offset - names) break;
                if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                    std::memcmp(bytes + offset, "GNU", 4) == 0 && note.n_descsz > 0) {
                    constexpr char hex[] = "0123456789abcdef";
                    for (std::size_t j = 0; j < note.n_descsz; ++j) {
                        const auto value = bytes[offset + names + j];
                        search.id += hex[value >> 4];
                        search.id += hex[value & 15];
                    }
                    return 1;
                }
                offset += names + data;
            }
        }
        return 1;
    }, &search);
    if (search.id.empty()) return {};
    if (!with_affinity) return search.id;
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    if (::sched_getaffinity(0, sizeof(affinity), &affinity) != 0) return {};
    std::string mask;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &affinity)) mask += std::to_string(cpu) + ",";
    return search.id + "|affinity=" + mask;
}

// Marker counts are the engine's rows (the first call's); net labels are not markers. O(1).
double marker_count(Op op, const ChoiceMeasurement& measured) {
    if (op != Op::Space) return 0;
    return static_cast<double>(measured.rows >= 0 ? measured.rows
                                                  : static_cast<std::int64_t>(measured.answer.size() / 8));
}

// Validate additional cache evidence even for refused devices. O(1).
bool valid_density(double dense, double small, double large, double many, bool exact = true) {
    return std::isfinite(dense) && std::isfinite(small) && std::isfinite(large) && std::isfinite(many) &&
        dense >= 0 && (!exact || dense > 0) && small >= 0 && large >= 0 && many >= 0;
}

// Space uses three independent output densities; nets retains its two input sizes. O(1).
CostLine fit_cost(Op op, double n, double small, double large, double dense,
                  double small_markers, double markers, double dense_markers) {
    if (op == Op::Nets) return CostLine::fit(n / 4, small, n, large);
    return CostLine::fit({{{n / 4, small_markers, small}, {n, markers, large}, {n / 4, dense_markers, dense}}});
}

struct Timing {
    double seconds = 0, small = 0, startup = 0;
    bool exact = false;
    std::string reason;
    double dense = 0, small_markers = 0, markers = 0, dense_markers = 0;
};
struct Measurements {
    double cpu = 0, small_cpu = 0;
    int chosen = -1;
    std::vector<Timing> devices;
    double dense_cpu = 0, small_markers = 0, markers = 0, dense_markers = 0;
};

// The fastest exact device at the large calibration point; run admission uses the fitted lines. O(devices).
int winner(const Measurements& values) {
    int chosen = -1;
    double best = values.cpu;
    for (std::size_t i = 0; i < values.devices.size(); ++i) {
        const auto& d = values.devices[i];
        if (d.exact && d.seconds < best) { best = d.seconds; chosen = static_cast<int>(i); }
    }
    return chosen;
}

// Read a bounded, checksummed cache and validate every identity, timing and decision.
// False on any malformed/truncated/stale record; no driver sees this text. O(cache bytes).
bool read_choice(const CacheDirectory& directory, const std::string& path, const std::vector<DeviceIdentity>& candidates, Measurements& values) {
    std::string reason;
    std::istringstream in(read_private_cache(directory, path, 65536, reason));
    std::string magic, chosen, payload;
    std::uint64_t checksum = 0;
    if (!(in >> magic >> checksum) || magic != "lane-choice-3") return false;
    in.get();
    payload.assign(std::istreambuf_iterator<char>(in), {});
    if (hash_text(payload) != checksum) return false;
    std::istringstream data(payload);
    if (!(data >> std::quoted(chosen) >> values.cpu >> values.small_cpu >> values.dense_cpu >> values.small_markers >> values.markers >> values.dense_markers) || !std::isfinite(values.cpu) || values.cpu <= 0 || !std::isfinite(values.small_cpu) || values.small_cpu <= 0 ||
        !valid_density(values.dense_cpu, values.small_markers, values.markers, values.dense_markers)) return false;
    values.devices.clear();
    for (const auto& candidate : candidates) {
        std::string identity;
        Timing timing;
        int exact = 0;
        if (!(data >> std::quoted(identity) >> timing.seconds >> timing.small >> timing.startup >> exact >> std::quoted(timing.reason) >> timing.dense >> timing.small_markers >> timing.markers >> timing.dense_markers) ||
            identity != candidate.key() || !valid_density(timing.dense, timing.small_markers, timing.markers, timing.dense_markers, exact) || !std::isfinite(timing.seconds) || timing.seconds < 0 ||
            !std::isfinite(timing.small) || timing.small < 0 ||
            !std::isfinite(timing.startup) || timing.startup < 0 ||
            (exact && timing.small == 0) || (exact != 0 && exact != 1) || (exact && timing.seconds == 0)) return false;
        timing.exact = exact != 0;
        values.devices.push_back(timing);
    }
    data >> std::ws;
    if (!data.eof()) return false;
    values.chosen = winner(values);
    return chosen == (values.chosen < 0 ? "cpu" : candidates[values.chosen].key());
}

// Write complete measurements to a process-specific temporary and atomically replace.
// Caller owns the lock. Cache failure does not affect the chosen lane. O(cache bytes).
void write_choice(const CacheDirectory& directory, const std::string& path, const std::vector<DeviceIdentity>& candidates, const Measurements& values) {
    std::ostringstream body;
    body << std::setprecision(17) << std::quoted(values.chosen < 0 ? "cpu" : candidates[values.chosen].key())
         << ' ' << values.cpu << ' ' << values.small_cpu << ' ' << values.dense_cpu << ' ' << values.small_markers << ' ' << values.markers << ' ' << values.dense_markers << '\n';
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& d = values.devices[i];
        body << std::quoted(candidates[i].key()) << ' ' << d.seconds << ' ' << d.small << ' ' << d.startup << ' ' << d.exact
             << ' ' << std::quoted(d.reason) << ' ' << d.dense << ' ' << d.small_markers << ' ' << d.markers << ' ' << d.dense_markers << '\n';
    }
    const std::string payload = body.str();
    write_private_cache(directory, path, "lane-choice-3 " + std::to_string(hash_text(payload)) + "\n" + payload);
}

// The manifest is only a pointer to versioned, checksummed timing evidence. It is
// keyed by the loaded CPU image, affinity, team and kernel source before any driver opens.
std::string base_key_for(Op op, const std::string& source, int threads) {
    const auto reference = reference_fingerprint();
    if (reference.empty()) return {};
    return "lane-choice-workload-5|" + std::string(op == Op::Space ? "space" : "nets") +
        "|" + source + "|" + cpu_model() + "|" + std::to_string(threads) + "|" + reference +
        "|divisor " + std::to_string(calibration_divisor());
}
// Device evidence survives CPU team and affinity changes, but never an engine,
// program, workload or device identity change. O(source + image notes).
std::string device_key_for(Op op, const std::string& source) {
    const auto image = reference_fingerprint(false);
    if (image.empty()) return {};
    return "lane-device-workload-6|" + std::string(op == Op::Space ? "space" : "nets") +
        "|" + source + "|" + image + "|divisor " + std::to_string(calibration_divisor());
}

// Versioned individual device evidence contains no CPU measurements. O(record bytes).
std::string device_evidence_name(const std::string& base, const DeviceIdentity& device) {
    return "lane-device-" + std::to_string(hash_text(base + "|" + device.key()));
}

// Publish measured device input/output points, startup and exact verdict atomically.
// The calibration lock serializes publishers. O(record bytes).
void write_device(const CacheDirectory& cache, const std::string& base,
                  const DeviceIdentity& device, const Timing& timing) {
    std::ostringstream body;
    body << std::setprecision(17) << std::quoted(device.key()) << ' ' << timing.seconds << ' '
         << timing.small << ' ' << timing.startup << ' ' << timing.exact << ' '
         << std::quoted(timing.reason) << ' ' << timing.dense << ' ' << timing.small_markers << ' ' << timing.markers << ' ' << timing.dense_markers << '\n';
    const auto payload = body.str();
    const auto name = device_evidence_name(base, device);
    std::string reason;
    if (cache_trusted(cache, name, reason))
        write_private_cache(cache, name, "lane-device-2 " + std::to_string(hash_text(payload)) + "\n" + payload);
}

// Reject malformed, stale or unchecked device costs before any CPU measurement or driver.
// O(record bytes), bounded to 64 KiB.
bool read_device(const CacheDirectory& cache, const std::string& base,
                 const DeviceIdentity& device, Timing& timing) {
    std::string reason, magic, identity;
    std::istringstream file(read_private_cache(cache, device_evidence_name(base, device), 65536, reason));
    std::uint64_t checksum = 0;
    if (!(file >> magic >> checksum) || magic != "lane-device-2") return false;
    file.get();
    const std::string payload(std::istreambuf_iterator<char>(file), {});
    if (hash_text(payload) != checksum) return false;
    std::istringstream data(payload);
    int exact = 0;
    if (!(data >> std::quoted(identity) >> timing.seconds >> timing.small >> timing.startup >> exact
               >> std::quoted(timing.reason) >> timing.dense >> timing.small_markers >> timing.markers >> timing.dense_markers) || identity != device.key() || !valid_density(timing.dense, timing.small_markers, timing.markers, timing.dense_markers, exact) ||
        !std::isfinite(timing.seconds) || !std::isfinite(timing.small) || !std::isfinite(timing.startup) ||
        timing.seconds < 0 || timing.small < 0 || timing.startup < 0 || (exact != 0 && exact != 1) ||
        (exact && (timing.seconds == 0 || timing.small == 0))) return false;
    data >> std::ws;
    timing.exact = exact != 0;
    return data.eof();
}

struct CpuTiming { double large = 0, small = 0, dense = 0, small_markers = 0, markers = 0, dense_markers = 0; };
std::map<std::string, CpuTiming> cpu_cost_cache;

// Team/mask-specific CPU costs are separate from all device records. Atomic replacement
// needs no long calibration lock: simultaneous workers publish equivalent measurements.
void write_cpu(const CacheDirectory& cache, const std::string& key, const CpuTiming& timing) {
    if (key.empty()) return;
    cpu_cost_cache[key] = timing;
    if (!cache) return;
    std::ostringstream body;
    body << std::setprecision(17) << timing.large << ' ' << timing.small << ' ' << timing.dense << ' ' << timing.small_markers << ' ' << timing.markers << ' ' << timing.dense_markers << '\n';
    const auto payload = body.str();
    const auto name = "lane-cpu-" + std::to_string(hash_text(key));
    std::string reason;
    if (cache_trusted(cache, name, reason))
        write_private_cache(cache, name, "lane-cpu-2 " + std::to_string(hash_text(payload)) + "\n" + payload);
}

// Read CPU evidence for exactly this image, team, mask and workload; O(cache bytes).
bool read_cpu(const CacheDirectory& cache, const std::string& key, CpuTiming& timing) {
    std::string reason, magic;
    std::istringstream file(read_private_cache(cache, "lane-cpu-" + std::to_string(hash_text(key)), 4096, reason));
    std::uint64_t checksum = 0;
    if (!(file >> magic >> checksum) || magic != "lane-cpu-2") return false;
    file.get();
    const std::string payload(std::istreambuf_iterator<char>(file), {});
    if (hash_text(payload) != checksum) return false;
    std::istringstream data(payload);
    if (!(data >> timing.large >> timing.small >> timing.dense >> timing.small_markers >> timing.markers >> timing.dense_markers) || !std::isfinite(timing.large) ||
        !std::isfinite(timing.small) || timing.large <= 0 || timing.small <= 0 || !valid_density(timing.dense, timing.small_markers, timing.markers, timing.dense_markers)) return false;
    data >> std::ws;
    return data.eof();
}

// First need on a new CPU team: three space calls or two net calls, without
// warm-up, retries, device enumeration or driver loading. Work is capped at 262144 edges
// or 131072 rings plus the quarter-size cases, rather than a time-based repeat loop.
// The driver's configuration lock serializes this process cache. O(bounded workloads).
CpuTiming cpu_for_run(Op op, int threads, const CacheDirectory& cache, const std::string& key,
                      double& measurement_seconds) {
    const auto found = cpu_cost_cache.find(key);
    if (found != cpu_cost_cache.end()) return found->second;
    CpuTiming timing;
    if (!read_cpu(cache, key, timing)) {
        const auto began = std::chrono::steady_clock::now();
        // a run's own fit needs the times and the row counts only: no sorted copies of the rows
        const auto large = op == Op::Space ? measure_space(threads, false, false, 1, false, false)
                                           : measure_nets(threads, false, false, 1);
        const auto small = op == Op::Space ? measure_space(threads, false, true, 1, false, false)
                                           : measure_nets(threads, false, true, 1);
        const auto dense = op == Op::Space ? measure_space(threads, false, false, 1, true, false) : large;
        timing = {large.seconds, small.seconds, dense.seconds,
                  marker_count(op, small), marker_count(op, large), marker_count(op, dense)};
        measurement_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        write_cpu(cache, key, timing);
    }
    cpu_cost_cache.emplace(key, timing);
    return timing;
}

std::string manifest_name(const std::string& key) { return "lane-run-" + std::to_string(hash_text(key)); }
void publish_manifest(const CacheDirectory& cache, const std::string& key,
                      const std::vector<DeviceIdentity>& candidates) {
    if (key.empty()) return;
    std::ostringstream body;
    body << candidates.size() << '\n';
    for (const auto& d : candidates)
        body << d.platform_index << ' ' << d.device_index << ' ' << std::quoted(d.platform) << ' '
             << std::quoted(d.name) << ' ' << std::quoted(d.driver) << ' ' << std::quoted(d.pci) << ' '
             << std::quoted(d.platform_version) << ' ' << std::quoted(d.build_options) << ' ' << d.route << '\n';
    const auto payload = body.str();
    std::string reason;
    if (cache_trusted(cache, manifest_name(key), reason))
        write_private_cache(cache, manifest_name(key), std::to_string(hash_text(payload)) + "\n" + payload);
}
// A bounded interprocess cache lock. After 120 seconds proceed without writing. O(wait).
struct ChoiceLock {
    int fd = -1;
    bool held = false;
    // Acquire only within the already validated directory; O(bounded wait).
    explicit ChoiceLock(const CacheDirectory& directory, bool enabled) {
        if (!enabled) return;
        fd = ::openat(directory.fd, "lane-choice.lock", O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (fd < 0) return;
        struct stat st{};
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 0022)) {
            ::close(fd); fd = -1; return;
        }
        ::fchmod(fd, 0600);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        do {
            if (::flock(fd, LOCK_EX | LOCK_NB) == 0) { held = true; return; }
            if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        } while (std::chrono::steady_clock::now() < deadline);
    }
    // Closing also releases the flock on exception paths. O(1).
    ~ChoiceLock() { if (fd >= 0) ::close(fd); }
};

// Explain both successful and CPU choices, with every timing and exactness refusal. O(devices).
std::string describe(Op op, const std::vector<DeviceIdentity>& candidates, const Measurements& values,
                     const std::string& origin, bool forced) {
    const char* name = op == Op::Space ? "space" : "nets";
    std::ostringstream text;
    text << std::setprecision(6) << name << ": ";
    if (values.chosen >= 0) text << candidates[values.chosen].platform << " / " << candidates[values.chosen].name
                                << (forced ? "; explicitly selected; verified exact" : "; measured faster than CPU; run payback pending");
    else {
        int best = -1;
        for (std::size_t i = 0; i < values.devices.size(); ++i)
            if (values.devices[i].exact && (best < 0 || values.devices[i].seconds < values.devices[best].seconds))
                best = static_cast<int>(i);
        text << "cpu; no device faster than the CPU for " << name;
        if (best >= 0) text << ": best " << candidates[best].name << ' ' << values.devices[best].seconds << " s";
    }
    text << "; CPU " << values.cpu << " s (small " << values.small_cpu << " s)";
    if (op == Op::Space) text << "; dense CPU " << values.dense_cpu << " s; calibration markers="
                             << values.small_markers << ',' << values.markers << ',' << values.dense_markers;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        text << "; " << candidates[i].platform << " / " << candidates[i].name << " [" << candidates[i].pci << "] "
             << values.devices[i].seconds
             << " s (small " << values.devices[i].small << " s; startup " << values.devices[i].startup
             << " s; dense " << values.devices[i].dense << " s) " << (values.devices[i].exact ? "exact" : values.devices[i].reason);
    text << "; " << origin;
    const auto divisor = calibration_divisor();
    if (divisor > 1) text << "; calibrated on 1/" << divisor << " of the workload";
    return text.str();
}
// Preserve measured refusals as well as the winner, including when loaded from cache.
// The driver excludes these identities on a later test-mode retry. O(candidates).
OperationChoice measured_choice(Op op, const std::vector<DeviceIdentity>& candidates,
                                Measurements values, const std::string& origin, bool forced) {
    if (forced) values.chosen = values.devices[0].exact ? 0 : -1;
    OperationChoice choice{values.chosen, describe(op, candidates, values, origin, forced), {}, {}, {}};
    for (std::size_t i = 0; i < values.devices.size(); ++i)
        if (!values.devices[i].exact) choice.rejected.push_back(i);
    choice.identities = candidates;
    const double count = (op == Op::Space ? 262144.0 : 131072.0) / calibration_divisor();
    for (const auto& timing : values.devices) {
        OperationCost cost;
        cost.cpu = fit_cost(op, count, values.small_cpu, values.cpu, values.dense_cpu,
                            values.small_markers, values.markers, values.dense_markers);
        if (timing.exact) cost.device = fit_cost(op, count, timing.small, timing.seconds, timing.dense,
                                               timing.small_markers, timing.markers, timing.dense_markers);
        cost.few_marker_ratio = values.markers / count;
        cost.startup = timing.startup;
        choice.costs.push_back(cost);
        std::ostringstream fitted;
        fitted << std::setprecision(17) << "; model " << candidates[choice.costs.size() - 1].name
               << " cpu=" << cost.cpu.fixed << ',' << cost.cpu.per_element << ',' << cost.cpu.per_marker
               << " device=" << cost.device.fixed << ',' << cost.device.per_element << ',' << cost.device.per_marker
               << " few_markers_per_edge=" << cost.few_marker_ratio;
        choice.report += fitted.str();
    }
    return choice;
}
}  // namespace

// Abandon a possibly mid-update parent cache in a forked child. No allocation or locks.
void reset_cpu_cache_after_fork() { new (&cpu_cost_cache) std::map<std::string, CpuTiming>; }

// Stable device identity includes the driver and PCI address; O(text).
std::string DeviceIdentity::key() const {
    return platform + " / " + platform_version + " / " + name + " / " + driver + " / " + build_options + " / " +
           (pci.empty() ? std::to_string(platform_index) + ":" + std::to_string(device_index) : pci);
}

namespace {
// DAVINCI_GPU_ROUTE read: whether it names `route`, and whether it offers every route (unset,
// empty or "auto" among its tokens). O(text).
struct RouteFilter {
    bool every = false, named = false;
};
// The merges' or the two-layer checks' device work named by a token (merge_work_named,
// two_layer_named): not a route, so a filter of these tokens alone offers every route.
bool is_merge_token(const std::string& token) {
    return token == "merges" || token == "clusters" || token == "union" || token == "two_layer" ||
           token == "width" || token == "distance" || token == "net_checks" || token == "relations";
}

RouteFilter read_route_filter(int route) {
    const char* given = std::getenv("DAVINCI_GPU_ROUTE");
    const std::string text = given == nullptr ? std::string() : lower(given);
    RouteFilter filter;
    filter.every = text.find_first_not_of(" \t") == std::string::npos;
    bool merge_tokens_only = !filter.every;
    std::istringstream tokens(text);
    std::string token;
    while (std::getline(tokens, token, ',')) {
        const auto start = token.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        token = token.substr(start, token.find_last_not_of(" \t\r\n") - start + 1);
        merge_tokens_only &= is_merge_token(token);
        filter.every |= token == "auto";
        static const std::pair<const char*, int> kNames[] = {
            {"opencl", 1}, {"1", 1}, {"cuda", 2}, {"2", 2}, {"cuda-uvm", 3}, {"3", 3}, {"tandem", 4}, {"4", 4},
            {"opencl-cpu", 5}, {"5", 5}, {"cpu", 6}, {"6", 6}};
        for (const auto& [name, number] : kNames)
            filter.named |= token == name && number == route;
    }
    filter.every |= merge_tokens_only;
    return filter;
}
}  // namespace

bool merge_work_named(MergeWork work) {
    const char* given = std::getenv("DAVINCI_GPU_ROUTE");
    if (given == nullptr) return false;
    std::istringstream tokens(lower(given));
    std::string token;
    while (std::getline(tokens, token, ',')) {
        const auto start = token.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        token = token.substr(start, token.find_last_not_of(" \t\r\n") - start + 1);
        if (token == "merges" || token == (work == MergeWork::Clusters ? "clusters" : "union")) return true;
    }
    return false;
}

namespace {
// Whether DAVINCI_GPU_ROUTE holds `token` or "distance". O(text).
bool distance_token_named(const char* wanted) {
    const char* given = std::getenv("DAVINCI_GPU_ROUTE");
    if (given == nullptr) return false;
    std::istringstream tokens(lower(given));
    std::string token;
    while (std::getline(tokens, token, ',')) {
        const auto start = token.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        token = token.substr(start, token.find_last_not_of(" \t\r\n") - start + 1);
        if (token == wanted || token == "distance") return true;
    }
    return false;
}
}  // namespace

bool two_layer_named() { return distance_token_named("two_layer"); }

bool own_polygon_named() { return distance_token_named("width"); }

bool net_checks_named() {
    const char* given = std::getenv("DAVINCI_GPU_ROUTE");
    if (given == nullptr) return false;
    std::istringstream tokens(lower(given));
    std::string token;
    while (std::getline(tokens, token, ',')) {
        const auto start = token.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        if (token.substr(start, token.find_last_not_of(" \t\r\n") - start + 1) == "net_checks") return true;
    }
    return false;
}

bool relations_named() {
    const char* given = std::getenv("DAVINCI_GPU_ROUTE");
    if (given == nullptr) return false;
    std::istringstream tokens(lower(given));
    std::string token;
    while (std::getline(tokens, token, ',')) {
        const auto start = token.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        if (token.substr(start, token.find_last_not_of(" \t\r\n") - start + 1) == "relations") return true;
    }
    return false;
}

bool route_allowed(int route) {
    // an identity of no known route (one made by hand, not by the lane's enumeration) is never
    // filtered out
    if (route <= 0) return true;
    const RouteFilter filter = read_route_filter(route);
    return filter.every || filter.named;
}

bool route_named(int route) { return read_route_filter(route).named; }

// Match comma-separated tokens without accepting trailing junk in index/PCI forms. O(text).
bool selector_matches(const std::string& selector, const DeviceIdentity& device) {
    if (selector.empty()) return true;
    std::istringstream tokens(lower(selector));
    std::string token;
    while (std::getline(tokens, token, ',')) {
        const auto start = token.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        token = token.substr(start, token.find_last_not_of(" \t\r\n") - start + 1);
        int platform = -1, index = -1, used = 0;
        if (std::sscanf(token.c_str(), "%d:%d%n", &platform, &index, &used) == 2 &&
            used == static_cast<int>(token.size())) {
            if (platform == device.platform_index && index == device.device_index) return true;
        } else if (token.compare(0, 4, "pci:") == 0) {
            unsigned domain = 0, bus = 0, slot = 0, function = 0;
            if (std::sscanf(token.c_str() + 4, "%x:%x:%x.%x%n", &domain, &bus, &slot, &function, &used) == 4 &&
                used + 4 == static_cast<int>(token.size()) && domain <= 65535 && bus <= 255 && slot <= 31 && function <= 7) {
                char address[32];
                std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", domain, bus, slot, function);
                if (device.pci == address) return true;
            }
        } else if (lower(device.platform + " / " + device.name).find(token) != std::string::npos) return true;
    }
    return false;
}

// The real CPU/device workloads; all data generation and answer comparison stay in C++.
// Requires a trial selected by the driver for device=true; O(three engine calls).
ChoiceMeasurement measure_choice(Op op, int threads, bool device, bool small) {
    return op == Op::Space ? measure_space(threads, device, small) : measure_nets(threads, device, small);
}

// Select with verified timing or restore a verified cache; CPU OpenCL test mode and a
// single explicit match deliberately bypass the speed gate. O(builds + engine workloads).
OperationChoice choose_operation(Op op, const std::vector<DeviceIdentity>& candidates,
                                 const std::string& source, const std::string& directory,
                                 int threads, bool forced, bool test_mode,
                                 const std::function<bool(std::size_t, std::string&)>& activate,
                                 const std::function<double(std::size_t)>& startup) {
    const std::string name = op == Op::Space ? "space" : "nets";
    if (candidates.empty()) return {-1, name + ": cpu; no device meets the operation's requirements", {}, {}, {}};
    if (test_mode) {
        return {0, name + ": " + candidates[0].platform + " / " + candidates[0].name +
                   "; first compatible device (test mode)" + "; not calibrated", {}, {}, {}};
    }
    const auto reference = reference_fingerprint();
    const std::string base_key = base_key_for(op, source, threads);
    std::string key_text = base_key;
    for (const auto& c : candidates) key_text += "|" + c.key();
    std::string path, cache_reason;
    std::vector<std::string> evidence;
    if (reference.empty()) cache_reason = "choice cache disabled: loaded image has no GNU build-id or CPU affinity is unavailable";
    const auto cache = prepare_cache(reference.empty() ? "" : directory, cache_reason);
    if (cache) {
        path = "lane-choice-" + name + "-" + std::to_string(hash_text(key_text)) + ".txt";
        bool trusted = cache_trusted(cache, path, cache_reason);
        for (const auto& c : candidates) {
            evidence.push_back("lane-evidence-" + name + "-" +
                               std::to_string(hash_text(base_key + "|" + c.key())));
            trusted = cache_trusted(cache, evidence.back(), cache_reason) && trusted;
        }
        trusted = cache_trusted(cache, "lane-choice.lock", cache_reason) && trusted;
        if (!trusted) { path.clear(); evidence.clear(); }
    }
    const char* env = std::getenv("DAVINCI_OPENCL_RECALIBRATE");
    const bool recalibrate = env != nullptr && std::string(env) == "1";
    Measurements values;
    ChoiceLock lock(cache, !path.empty());

    if (!path.empty() && (lock.held || lock.fd < 0) && !recalibrate && read_choice(cache, path, candidates, values))
        return measured_choice(op, candidates, values, "cached choice", forced);
    // Reuse a per-device verdict made during AUTO even when a later selector narrows the list.
    if (forced && !evidence.empty() && !recalibrate && read_choice(cache, evidence[0], candidates, values))
        return measured_choice(op, candidates, values, "cached choice", true);
    values = Measurements{};  // a malformed cache may have parsed only part of its timings
    const auto cpu = measure_choice(op, threads, false);
    const auto small_cpu = measure_choice(op, threads, false, true);
    values.cpu = cpu.seconds;
    values.small_cpu = small_cpu.seconds;
    const auto dense_cpu = op == Op::Space ? measure_space(threads, false, false, 3, true) : cpu;
    values.dense_cpu = dense_cpu.seconds;
    values.small_markers = marker_count(op, small_cpu);
    values.markers = marker_count(op, cpu);
    values.dense_markers = marker_count(op, dense_cpu);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        Timing timing;
        try {
            const auto began = std::chrono::steady_clock::now();
            if (activate(i, timing.reason)) {
                timing.startup = startup ? startup(i) :
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                const auto measured = measure_choice(op, threads, true);
                const auto small = measure_choice(op, threads, true, true);
                const auto dense = op == Op::Space ? measure_space(threads, true, false, 3, true) : measured;
                timing.dense = dense.seconds;
                timing.small_markers = marker_count(op, small);
                timing.markers = marker_count(op, measured);
                timing.dense_markers = marker_count(op, dense);
                timing.small = small.seconds;
                timing.seconds = measured.seconds;
                timing.exact = cpu.answered && measured.answered && measured.answer == cpu.answer &&
                    small_cpu.answered && small.answered && small.answer == small_cpu.answer &&
                    dense_cpu.answered && dense.answered && dense.answer == dense_cpu.answer;
                if (!timing.exact) timing.reason = "ineligible: answer mismatch, device declined or all work handed back";
            }
        } catch (const std::exception& error) { timing.reason = std::string("ineligible: ") + error.what(); }
        values.devices.push_back(timing);
    }
    values.chosen = winner(values);
    if (lock.held) {
        write_choice(cache, path, candidates, values);
        write_cpu(cache, base_key, {values.cpu, values.small_cpu, values.dense_cpu, values.small_markers, values.markers, values.dense_markers});
        const auto device_base = device_key_for(op, source);
        for (std::size_t i = 0; i < candidates.size(); ++i)
            write_device(cache, device_base, candidates[i], values.devices[i]);
        publish_manifest(cache, device_base, candidates);
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            Measurements single = values;
            single.devices = {values.devices[i]};
            single.chosen = winner(single);
            write_choice(cache, evidence[i], {candidates[i]}, single);
        }
    }
    return measured_choice(op, candidates, values, "calibrated" +
                           (cache_reason.empty() ? "" : "; " + cache_reason), forced);
}

// Read device evidence first; only eligible evidence can trigger CPU fitting. No driver.
// The report says which case a CPU answer is: kNoDeviceEvidence when no device was ever
// measured for this engine build (the interface then measures once, in a child process),
// otherwise why the evidence there is not usable.
OperationChoice cached_operation(Op op, const std::string& source, const std::string& directory,
                                 int threads, const std::string& selector) {
    OperationChoice none;
    const std::string name = op == Op::Space ? "space: " : "nets: ";
    none.report = name + "cpu; " + kNoDeviceEvidence;
    const auto base = device_key_for(op, source);
    if (base.empty()) {
        none.report = name + "cpu; device evidence unavailable: the loaded image has no GNU build-id";
        return none;
    }
    std::string reason;
    const auto cache = prepare_cache(directory, reason);
    if (!cache) {
        none.report = name + "cpu; device evidence unavailable: " + (reason.empty() ? "no cache directory" : reason);
        return none;
    }
    std::istringstream manifest(read_private_cache(cache, manifest_name(base), 65536, reason));
    uint64_t checksum;
    if (!(manifest >> checksum)) return none;
    manifest.get();
    const std::string payload(std::istreambuf_iterator<char>(manifest), {});
    if (hash_text(payload) != checksum) return none;
    std::istringstream data(payload);
    size_t count;
    if (!(data >> count) || count > 256) return none;
    std::vector<DeviceIdentity> candidates(count);
    for (auto& d : candidates) {
        if (!(data >> d.platform_index >> d.device_index >> std::quoted(d.platform) >> std::quoted(d.name)
              >> std::quoted(d.driver) >> std::quoted(d.pci) >> std::quoted(d.platform_version)
              >> std::quoted(d.build_options) >> d.route)) return none;
    }
    data >> std::ws;
    if (!data.eof()) return none;
    Measurements values;
    bool eligible = false, measured = false;
    for (const auto& candidate : candidates) {
        Timing timing;
        if (!read_device(cache, base, candidate, timing)) {
            timing = Timing{};
            timing.reason = "missing device evidence";
        } else {
            measured = true;
        }
        eligible |= timing.exact && selector_matches(selector, candidate) && route_allowed(candidate.route);
        values.devices.push_back(timing);
    }
    if (!eligible) {
        if (measured) none.report = name + "cpu; no eligible device evidence (no exact device, or none selected)";
        return none;
    }
    const auto cpu_key = base_key_for(op, source, threads);
    if (cpu_key.empty()) {
        none.report = name + "cpu; device evidence unavailable: the CPU affinity cannot be read";
        return none;
    }
    double measurement_seconds = 0;
    const auto cpu = cpu_for_run(op, threads, cache, cpu_key, measurement_seconds);
    values.cpu = cpu.large;
    values.small_cpu = cpu.small;
    values.dense_cpu = cpu.dense;
    values.small_markers = cpu.small_markers;
    values.markers = cpu.markers;
    values.dense_markers = cpu.dense_markers;
    values.chosen = winner(values);
    std::ostringstream origin;
    origin << "cached device costs; device unopened; CPU measurement " << std::setprecision(6)
           << measurement_seconds << " s (" << (measurement_seconds > 0 ? (op == Op::Space ? "three in-process calls" : "two in-process calls") : "cached team/mask") << ")";
    auto result = measured_choice(op, candidates, values, origin.str(), false);
    for (size_t i = 0; i < candidates.size(); ++i)
        if ((!selector_matches(selector, candidates[i]) || !route_allowed(candidates[i].route)) &&
            std::find(result.rejected.begin(), result.rejected.end(), i) == result.rejected.end())
            result.rejected.push_back(i);
    return result;
}

}  // namespace davinci::checks::lane
