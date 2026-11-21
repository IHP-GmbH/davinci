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

// THE DEVICE LANE OF THE DISTANCE CHECKS: one self-pool check (space, isolated) answered
// by fused kernels on an OpenCL device, from C++.
//
// The kernels are OpenCL C source (lane/kernel_source.cpp) built at first use for the
// chosen device, the binary cached per device where the driver returns one. The OpenCL
// library (the installable-client loader, libOpenCL.so.1) is opened with dlopen and its
// entry points taken with dlsym (lane/opencl_api.hpp declares the few it uses), so nothing
// here links against it: a build without an OpenCL SDK, or a machine without an OpenCL
// device, simply has the lane off (configure() says why). Any vendor's device that offers
// OpenCL 1.2 with 64-bit floating point runs space; nets needs only integer arithmetic. The caller -- checks::positive_check_pairs
// -- hands the lane the check's grouped edges and an edge grid; the lane answers the
// markers of every subject polygon it can decide, and names the subjects it hands back (an
// unsure float64 decision, an order-dependent shield verdict of one polygon), which the CPU
// pipeline then answers whole. The two together answer exactly the CPU pipeline's rows (as
// a set).
//
// Memory (up to 256 MiB of the device buffers is kept between calls and reused; a larger
// set is released once its answer is taken): on the device 16 B per edge (int32 rows), 4 B per edge (its
// polygon), the edge grid the device builds (8 B per cell -- at most about four cells per
// edge -- and 4 B per grid entry), 21 B per polygon (box, offset, flag),
// 49 B per marker slot (12 int32 + a verdict byte; two slots per edge at first, grown to
// the count a check finds) and 48 B per kept row; in pinned host memory two transfer
// buffers of 16 MiB, whatever the check's size (the inputs and the rows stream through
// their halves, the host filling or draining one while the other is in flight).

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace davinci::checks::lane {

// An edge row, material on the right (layout-compatible with checks::Edge).
struct EdgeRow {
    std::int64_t x1, y1, x2, y2;
};

// A polygon bounding box (layout-compatible with checks::detail::BBox).
struct Box {
    std::int64_t xlo, ylo, xhi, yhi;
};

// Stable operation/layer identity supplied by the owning C++ handle. Zero is an
// anonymous caller: it uses calibration density and does not share learned density.
using RunKey = std::array<std::uint64_t, 3>;
// Snapshot at admission so concurrent completions cannot change a call's prediction.
struct CallPrediction { double cpu_seconds = -1, startup_seconds = 0; };

// One self-pool check, as positive_check_pairs has prepared it.
struct SelfCheck {
    RunKey run_key{};
    const EdgeRow* edges = nullptr;  // grouped per polygon, CSR `offsets`
    std::int64_t edge_count = 0;
    const std::int64_t* offsets = nullptr;  // polygons + 1
    const Box* boxes = nullptr;             // polygons
    std::int64_t polygons = 0;
    // the pair rules' query (checks/pair_rules.hpp, PairQuery), as plain values
    int first_faces = 1, second_faces = 1, metric = 0, zero_distance = 3;
    double angle_limit_deg = 90.0;
    std::int64_t distance = 0;
    std::int64_t min_projection = 0, max_projection = -1;
    bool whole_edges = false;
    // the pipeline's options
    bool different_polygons = false;
    bool with_shielding = true;
    // the rule value in whole dbu (PipelineParams::rule_reach): how far a subject's scan set
    // reaches when a one-polygon shield verdict depends on which part leads
    std::int64_t rule_reach = 0;
    // host bytes the call may pin (the upload's int32 copy, the kept rows read back); 0 = the
    // lane is not asked. The device side is bounded by three quarters of the device's memory.
    std::int64_t budget_bytes = 0;
};

// What the lane answers. The rows stay on the device, and the answer holds the lane until it
// is released or destroyed, so the caller widens them once, streamed straight into its own
// result buffer, after sizing that buffer for the CPU pipeline's rows too.
struct SelfAnswer {
    CallPrediction prediction;
    SelfAnswer() = default;
    SelfAnswer(SelfAnswer&&) = default;
    SelfAnswer& operator=(SelfAnswer&&) = default;
    SelfAnswer(const SelfAnswer&) = delete;
    SelfAnswer& operator=(const SelfAnswer&) = delete;

    // Rows of the subjects not handed back: 10 int32 columns each, as the CPU pipeline
    // writes them in int64 -- first edge, second edge, subject polygon, partner polygon.
    std::int64_t row_count = 0;
    // Original global edge indices retained through compaction for CPU-order keys.
    std::vector<std::array<std::int64_t, 2>> source_edges;
    // per polygon, 1 when the CPU pipeline must answer that subject whole
    std::vector<std::uint8_t> host_subjects;
    std::int64_t host_subject_count = 0;
    // markers of one polygon whose shield verdict depended on which part leads, settled on
    // the device by the CPU pipeline's leading-part order
    std::int64_t ordered_records = 0;
    // where the call's time went, for the checks' debug lines: seconds per step, and how many
    // times pass 0 ran (twice when the record buffer was short)
    double prepare_s = 0, upload_s = 0, grid_s = 0, pairs_s = 0, shields_s = 0, download_s = 0, widen_s = 0;
    int pass0_rounds = 0;

    // Writes the rows, widened to int64, to `destination` (row_count * 10 values), on up to
    // `threads` threads. O(rows); valid until release(). False when reading them back from the
    // device failed (a device lost or reset): `destination` is then incomplete, the call is
    // counted as declined, and the caller must answer every subject on the CPU instead.
    [[nodiscard]] bool widen_rows_into(std::int64_t* destination, int threads);

    // Lets the lane go (and with it the pinned rows). Idempotent; the destructor calls it.
    void release();
    ~SelfAnswer() { release(); }

    // the hold on the lane that keeps the rows on the device until they are widened
    // (driver.cpp)
    std::unique_lock<std::mutex> hold;
};

// Independently chosen operations; only Space requires double precision.
enum class Op { Space, Nets };

// Configure both operations once, using the environment selector and OpenMP default team.
// Fork workers from a thread that has run no OpenMP parallel region: calibration runs
// CPU pipelines on its calling thread, like any engine command. The atfork child handler
// abandons inherited driver objects and resets lane/configuration locks. If the OpenCL
// library was loaded (or loading) before fork, the child's lanes stay off for its lifetime:
// external code cannot repair inherited driver locks. The parent scans mapped libOpenCL.so*
// basenames and recorded ICD object names before fork, whoever loaded them, and retains
// the lane's own loading flag. Otherwise the child configures normally.
// May retry with CPU devices after a failed GPU-only attempt. Cost: enumeration/build/calibration.
bool configure(bool allow_cpu_device, std::string& reason);

// Configure using comma-separated indices, PCI addresses or case-insensitive name substrings.
// Empty selector means AUTO; threads <= 0 uses OpenMP's default. A single named device or
// allow_cpu_device bypasses the speed gate. Returns whether either operation is ready.
bool configure_ops(bool allow_cpu_device, const std::string& selector, int threads, std::string& reason);

// Device descriptions, or cpu for an unavailable operation. The combined form is empty
// before configuration or when both are off, a single device when shared, else two labels. O(1).
std::string device_description(Op op);
std::string device_description();

// Explicit configuration: device readiness. Deferred setup: eligible cached costs,
// even before a context opens; run admission still applies. O(candidates).
bool ready(Op op);
bool ready();

// One line per operation: device, reason, CPU/candidate measurements and cache status. O(report).
std::string choice_report();

// One deterministic workload, warmed once and timed twice. The canonical answer is sorted
// space rows or dense net labels; answered is false if a device run fell back entirely.
// Requires an active trial lane for a device measurement. Cost: three engine calls.
struct ChoiceMeasurement {
    double seconds = 0.0;
    bool answered = false;
    std::vector<std::int64_t> answer;
};
ChoiceMeasurement measure_choice(Op op, int threads, bool device, bool small = false);

// Start a fresh automatic run from device evidence, fitting missing CPU costs without a driver.
// Explicit test mode/recalibration uses configure_ops instead. O(cache + three CPU space calls and two CPU nets calls).
bool prepare_run(const std::string& selector, int threads, std::string& reason);

// Learn output density after a complete CPU or device call. A measured device loss
// against its predicted CPU time permanently stops this operation for this run.
// Counts are engine scalars; elapsed covers preparation, delivery, ordering and merge.
// Explicit configurations and calibration do not update automatic-run history. O(log pairs).
void finish_run_call(Op op, const RunKey& key, double edges, double markers, double seconds, bool device, CallPrediction prediction = {});

// Runs one check. False (answer left empty, `reason` set) when the lane cannot take it:
// not configured, a coordinate or the distance outside +-2^29, over the byte budget, or
// a device error -- the caller then runs the CPU pipeline for every subject. On success the
// answer holds the lane (one check at a time) until it is released.
bool run_self_check(const SelfCheck& job, SelfAnswer& answer, std::string& reason);

// ------------------------------------------------------------------ the nets' join
//
// THE NET EXTRACTION'S DEVICE JOIN (connectivity/net_components.cpp): which ring pairs of two
// layers (or of one layer with itself) share a point, found on the device. The extraction
// uploads its whole stack once (NetSession::open) and runs each declared join on it; the
// kernels (lane/net_kernel_source.cpp) decide every pair they can exactly and list the rest
// for the host, so the nets are the CPU kernel's.

// The extraction's rings, every layer together (global ring numbers), as the host prepared
// them. The arrays are the caller's and must outlive the session.
struct NetStack {
    std::uint64_t vertices = 0;               // over every layer
    std::uint64_t rings = 0;                  // over every layer
    const std::uint32_t* first = nullptr;     // per ring: its first vertex in the stack
    const std::uint32_t* count = nullptr;     // per ring: its vertex count
    const std::int32_t* boxes = nullptr;      // per ring: x0, y0, x1, y1 (an empty ring: x0 > x1)
    // writes vertices [begin, end) of the stack as x, y pairs to `xy` (2 * (end - begin)
    // values); every coordinate lies inside +-2^29 (the caller checked)
    std::function<void(std::uint64_t begin, std::uint64_t end, std::int32_t* xy)> fill_vertices;
    std::int64_t budget_bytes = 0;            // host bytes the session may pin
    // THE EDGE BANDS of every ring past 32 vertices (connectivity/net_components.cpp's
    // EdgeBands), flattened: per ring its banded slot or -1; per banded ring (first band start,
    // first listed edge, band count, lowest y) and its y extent plus one; the band starts (per
    // banded ring, bands + 1 offsets into its listed edges) and the listed edges (edge numbers
    // within the ring)
    const std::int32_t* band_slot = nullptr;    // rings
    std::uint64_t banded = 0;
    const std::int32_t* band_meta = nullptr;    // 4 per banded ring
    const std::int32_t* band_height = nullptr;  // 1 per banded ring
    std::uint64_t band_start_count = 0;
    const std::int32_t* band_starts = nullptr;
    std::uint64_t band_edge_count = 0;
    const std::int32_t* band_edges = nullptr;
};

// One join's answer, in global ring numbers.
struct NetJoinAnswer {
    // ring pairs the device found sharing a point
    std::vector<std::pair<std::uint32_t, std::uint32_t>> touching;
    // ring pairs whose exact test is the host's (larger than the device's edge-pair bound)
    std::vector<std::pair<std::uint32_t, std::uint32_t>> undecided;
    // query rings whose candidates the host searches itself (their box meets too many cells)
    std::vector<std::uint32_t> host_queries;
    double seconds = 0.0;  // the join on the device, its transfers included
    // where it went: grid planning on the host and building on the device, the candidate pass,
    // the exact tests, reading the pairs back; and how many candidates the device listed
    double grid_s = 0.0, candidates_s = 0.0, decide_s = 0.0, read_s = 0.0;
    std::uint64_t candidates = 0;
};

// The lane held for one extraction: opened on its stack, then any number of joins.
class NetSession {
public:
    CallPrediction prediction;
    NetSession() = default;
    NetSession(const NetSession&) = delete;
    NetSession& operator=(const NetSession&) = delete;
    ~NetSession() { close(); }

    // Takes the lane and uploads the stack. False (with `reason`; nothing held) when the lane
    // is not configured, the stack is past its sizes (2^31 vertices or rings) or the device's
    // memory, or a transfer fails -- the extraction then runs on the CPU.
    bool open(const NetStack& stack, std::string& reason);

    // The ring pairs of query rings [query_base, query_base + n_query) against tree rings
    // [tree_base, tree_base + n_tree) whose boxes meet and which share a point (`same`: one
    // layer with itself, each pair once, lower ring first). False with `reason` on a device
    // failure or a join past the budgets; the caller then runs that join on the CPU.
    bool join(std::uint32_t query_base, std::uint32_t n_query, std::uint32_t tree_base, std::uint32_t n_tree,
              bool same, NetJoinAnswer& answer, std::string& reason);

    // Lets the lane go (its large buffers released). Idempotent.
    void close();

    bool is_open() const { return hold_.owns_lock(); }

private:
    const NetStack* stack_ = nullptr;
    std::unique_lock<std::mutex> hold_;  // the lane, held for the extraction (driver.cpp)
};

// Process-wide counts, for the route's bookkeeping and the tests.
struct Counters {
    std::int64_t device_decided_calls = 0;  // calls with at least one device-decided subject
    std::int64_t net_decided_joins = 0;  // joins with a device-decided query or pair
    std::int64_t calls = 0;          // checks answered by the lane
    std::int64_t declined = 0;       // checks the lane declined (the CPU answered)
    std::int64_t rejected_answers = 0;  // delivered answers rejected by host validation
    std::int64_t read_back_failures = 0;  // of those, checks whose rows could not be read back
    std::int64_t host_subjects = 0;  // subjects handed back to the CPU, summed
    std::int64_t device_markers = 0; // markers the device kept, summed
    std::int64_t ordered_records = 0; // one-polygon markers settled by the leading-part order
    double build_seconds = 0.0;      // the one program build (or cached binary load)
    std::int64_t net_joins = 0;      // nets' joins the device answered
    std::int64_t net_undecided = 0;  // of their pairs, decided by the host
    std::int64_t net_host_queries = 0;  // of their query rings, searched by the host
};
Counters counters();

// Count and warn once after releasing a rejected answer. O(message length).
void reject_answer(Op op, const std::string& operation, std::int64_t rows, std::int64_t unmatched);
// Install the interface's WARNING sink once, before calls; native callers use stderr.
using WarningHandler = void (*)(const std::string&);
void set_warning_handler(WarningHandler handler);


}  // namespace davinci::checks::lane
