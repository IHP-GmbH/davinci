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
    // THE TANDEM (route 4): the first `host_first` subject polygons are the CPU pipeline's,
    // which answers them on the host while the device answers the rest; the device skips
    // their edges and names them handed back. 0: the device takes every subject.
    std::int64_t host_first = 0;
    // A TWO-LAYER CHECK (run_two_layer_check; separation, enclosing, overlap): the intruder
    // layer's grouped edges, polygon offsets and boxes, beside the subject's above, and the
    // subject polygons the CPU pipeline answers from the start (1 per such polygon; null:
    // none) -- the hollow ones, whose pool the CPU gathers near their edges only.
    const EdgeRow* intruder_edges = nullptr;
    std::int64_t intruder_edge_count = 0;
    const std::int64_t* intruder_offsets = nullptr;  // intruder polygons + 1
    const Box* intruder_boxes = nullptr;
    std::int64_t intruder_polygons = 0;
    const std::uint8_t* host_flags = nullptr;
    bool two_layer = false;
    // AN OWN-POLYGON CHECK (width, notch; run_self_check): a subject's partners, shields and
    // scan set are its own polygon's edges alone. Taken where own_polygon_taken() says so.
    bool own_polygon = false;
    // A NET CONSTRAINT (props_eq / props_ne between `nets` answers; checks::NetMatch): 0 none;
    // 1 same -- a subject meets only the polygons of its own net, as partners and as shields
    // (a one-polygon marker whose shield verdict depends on which part leads goes to the CPU,
    // whose scan set the net decides); 2 different -- partners of other nets only, no pair of
    // one polygon, and (one layer) a pair dropped only when a shield stands in both of its
    // polygons' views (pipeline.cpp, pair_is_shielded); on two layers an intruder polygon
    // outside the constraint is neither a partner nor a shield. `subject_nets` holds the net of
    // every subject polygon, `intruder_nets` of every intruder polygon (two layers); a net
    // outside int32 declines the check. Taken where net_checks_taken() says so.
    int net_match = 0;
    const std::int64_t* subject_nets = nullptr;
    const std::int64_t* intruder_nets = nullptr;
    // A TWO-LAYER SEPARATION: for every intruder edge, the subject polygon whose own boundary it
    // runs along (-1: none); left out of that subject's pool as partner and as shield
    // (pipeline.hpp, twin_edge_owner). Null: no twin edges.
    const std::int32_t* intruder_twin_owners = nullptr;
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
    // a two-layer (own-polygon, net-constrained) check's answer, for the counters
    bool two_layer = false;
    bool own_polygon = false;
    bool net_constrained = false;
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
    std::int64_t rows = -1;  // space: the rows of the first call (kept even when `answer` is not)
};
ChoiceMeasurement measure_choice(Op op, int threads, bool device, bool small = false);

// Start a fresh automatic run from device evidence, fitting missing CPU costs without a driver.
// Explicit test mode/recalibration uses configure_ops instead. O(cache + three CPU space calls and two CPU nets calls).
bool prepare_run(const std::string& selector, int threads, std::string& reason);

// Learn output density after a complete CPU or device call. A measured device loss
// against the CPU's time for the call permanently stops this operation for this run, in every
// process of it (run_learning.hpp): the CPU's time is the line the run learned from its own host
// calls of the same kind (scaled as the calibration's line), else the calibration's prediction.
// Counts are engine scalars; elapsed covers preparation, delivery, ordering and merge.
// Explicit configurations and calibration do not update automatic-run history. O(log pairs).
void finish_run_call(Op op, const RunKey& key, double edges, double markers, double seconds, bool device, CallPrediction prediction = {});

// THE DEVICE MEMORY the lane may hold on any one device (G3, settings.max_gpu_memory_gb), in
// bytes; 0 (the default) is three quarters of the device's memory, a cap is never more. A
// process that holds its GPU alone (an automatic run's device lock) keeps up to an eighth of
// that room between calls, at most 4 GiB (ruling 14); others keep 256 MiB. O(1).
void set_device_budget(std::uint64_t bytes);
std::uint64_t device_budget();

// THE FORCED DEVICE: a run that ASKS for the device (settings.device = "gpu", settings.gpu =
// "on") admits every eligible call of an automatic run to its fastest exact device candidate,
// whatever the measured costs predict, and a measured loss stops nothing for it; the memory
// budgets (set_device_budget, the card's room), the fork rule and the rejected (inexact) devices
// still hold, and an explicit configuration (a test, a calibration) is untouched. Off (the
// default) the measured payback decides. Set by the Python side at each request from the
// settings; kept across a fork. O(1).
void set_forced_device(bool forced);
bool forced_device();

// THE CARD'S SLOTS: how many processes of this machine may hold one card at once in automatic
// runs (hold_device): its processor threads (omp_get_num_procs), or DAVINCI_LANE_DEVICE_SLOTS
// (tests). The holders share the card's room (room_on_device divides it among the live
// holders, read from the slot files at most once a second). O(1).
int device_slots();

// THE TANDEM'S SHARE (route 4: the CPU and the device on one check at once): the share of a
// self-pool check's `edges` the CPU pipeline takes, so that both halves end together by the
// measured cost lines (the CPU's seconds against the chosen device's: share = device /
// (CPU + device)), or 0 for no tandem. Only where DAVINCI_GPU_ROUTE NAMES the tandem ("tandem"
// or 4; "auto" does not take it until a whole run is measured faster with it, W153);
// DAVINCI_LANE_TANDEM_SHARE (tests only) fixes the share. A share under 5 % is no tandem, and
// a calibration's trial checks run none (they measure the device alone). O(candidates); opens
// no device.
double tandem_share(Op op, double edges);

// Runs one check. False (answer left empty, `reason` set) when the lane cannot take it:
// not configured, a coordinate or the distance outside +-2^29, over the byte budget, or
// a device error -- the caller then runs the CPU pipeline for every subject. On success the
// answer holds the lane (one check at a time) until it is released.
bool run_self_check(const SelfCheck& job, SelfAnswer& answer, std::string& reason);

// THE TWO-LAYER CHECKS (separation, enclosing, overlap) on the space lane's device and program:
// `job.two_layer` set, the intruder's part given. The answer is run_self_check's, its rows those
// of the subjects not handed back, with two differences the caller resolves (checks/
// distance_checks_rows.cpp, canonical_two_layer_rows): a row's partner column holds the partner
// EDGE (an index past the subject's edges), and its two retained values are the subject edge
// and the CPU pool grid's cell where the CPU pipeline meets the partner, which order the rows
// as the CPU pipeline does. Taken only where two_layer_taken() says so; whole-edge markers and
// coordinates outside +-2^29 are declined as for one layer. O(edges + pairs) on the device.
bool run_two_layer_check(const SelfCheck& job, SelfAnswer& answer, std::string& reason);

// Whether DAVINCI_GPU_ROUTE names the two-layer checks ("two_layer") or the own-polygon checks
// ("width"); "distance" names both. Read at each call. O(text).
bool two_layer_named();
bool own_polygon_named();

// Whether a two-layer (own-polygon) check may go to the lane: where it is named, in an explicit
// configuration (a test, a calibration), or in an automatic run while such checks are taken by
// default (driver.cpp, kTwoLayerInAuto, kOwnPolygonInAuto). O(text).
bool two_layer_taken();
bool own_polygon_taken();

// THE NET-CONSTRAINED CHECKS (family B: props_eq / props_ne between `nets` answers, one layer or
// two; SelfCheck::net_match): whether DAVINCI_GPU_ROUTE names them ("net_checks"), and whether
// one may go to the lane -- where named, in an explicit configuration, or in an automatic run
// while they are taken by default (driver.cpp, kNetChecksInAuto). A two-layer one also needs
// two_layer_taken(). O(text).
bool net_checks_named();
bool net_checks_taken();

// THE RELATIONS (family E: interacting / not_interacting between two merged polygon layers,
// filtering/polygon_relation.cpp, select_interacting_on_device): whether DAVINCI_GPU_ROUTE names
// them ("relations"), and whether one may go to the lane -- where named, in an explicit
// configuration, or in an automatic run while they are taken by default (driver.cpp,
// kRelationsInAuto) and no measured loss stopped them (finish_relation_call). Their join is the
// nets' join on the nets' program, through a NetSession (connectivity/net_components.cpp,
// device_meeting_pairs). O(text).
bool relations_named();
bool relations_taken();
// Whether a relation between polygons WITH HOLES may go to the lane: where named, in an
// explicit configuration, or in an automatic run while they are taken by default (driver.cpp,
// kHoledRelationsInAuto). O(text).
bool relations_with_holes_taken();
// Whether this thread's lane calls run under an automatic run's admission (not an explicit
// configuration, not a calibration): where NetSession::admit applies the optimization curve, so a
// caller can leave unbuilt what the curve would refuse. O(1).
bool automatic_run();

// Counts one relation selection the device answered and its distinct polygon pairs. O(1).
void count_relation_call(std::int64_t pairs);

// One call's outcome in an automatic run for the WIDENED distance checks, two-layer and
// own-polygon (finish_run_call's for the space operation, under their own feedback): a device
// call slower than its predicted CPU time stops their device work for the rest of the run, not
// the space checks'.
void finish_widened_call(const RunKey& key, double edges, double markers, double seconds, bool device,
                         CallPrediction prediction);

// One RELATION's outcome in an automatic run (interacting / not_interacting between merged polygon
// layers, either path): `edges` of both layers, the call's elapsed seconds, whether the device
// answered it, and the lane start-up it paid. The host calls teach the run the CPU relation's cost
// (a line in edges, run_learning.hpp); a device call slower than that line's seconds for its edges
// stops the relations' device work for the rest of the run, in every process of it
// (relations_taken). Before the line is learned no device call is judged. Explicit configurations
// and calibration learn nothing. O(1).
void finish_relation_call(double edges, double seconds, bool device, double startup_seconds = 0);

// Whether this process runs an automatic run that learns from its calls (prepare_run, not an
// explicit configuration, not a forked child of a process that loaded a driver, with at least one
// device candidate): a caller asks before it counts a call's work for finish_relation_call. O(1).
bool run_learning_active();

// THE NETS' ADMISSION, ASKED EARLY (a caller whose host work before the admission is large -- the
// relations build their polygon groups and an int32 copy of every vertex first): true, with
// `why`, where an automatic run's nets admission would refuse any call now, whatever its size --
// the operation stopped by a measured loss (here or in another process of the run), or no lane of
// this process holding a card while every candidate card is held by another process (the device
// lock, probed and released at once: a deck's table workers that do not hold the card). False
// otherwise and in an explicit configuration (the call's own admission then decides). Feeds no
// payback ledger, opens nothing, keeps no lock. O(candidates).
bool nets_lane_refuses_now(std::string& why);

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

    // The run's admission for a stack of `rings` (the measured payback; in an automatic run the
    // device's lock), asked BEFORE the caller builds the stack's columns, so a process the lane
    // would not take (another process holds the device, the savings have not repaid start-up)
    // builds nothing. `device_bytes` and `host_bytes` are the work's host memory as the caller
    // estimates it on the device path and on its host path (an extraction's host join, a
    // relation's CPU relation): an automatic run gives the device only work whose device path
    // holds no more host memory than its host path -- the owner's optimization curve (decision
    // W222): at the same speed no more memory, and a device path is not faster by the 1.5x the
    // curve asks before memory may grow; an explicit configuration takes it whatever the bytes.
    // False with `reason`. A following open() uses this admission instead of asking again.
    // O(candidates); the first admitted call of a process opens the device.
    bool admit(std::uint64_t rings, std::uint64_t device_bytes, std::uint64_t host_bytes, std::string& reason);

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
    bool admitted_ = false;  // admit() said yes and open() has not used it yet
    std::unique_lock<std::mutex> hold_;  // the lane, held for the extraction (driver.cpp)
};

// ------------------------------------------------------------------ the merges' device work
//
// TWO PIECES OF THE MERGES on the nets' device lane (its integer program, the same device),
// each byte-identical to the CPU's by construction:
//   clusters -- the box clusters every merge and split boolean starts from (bridge/
//               exact_detail.hpp, cluster_boxes): each box labelled with the smallest box
//               index of its component of touching closed boxes, a label no schedule changes.
//               From 65,536 boxes (testing/gpu_checks.py merges measures it);
//   union    -- the union of a coalesced cluster of rectangles on a compressed grid (bridge/
//               manhattan_union.cpp): the device counts the boxes over every cell and lists
//               the grid vertices where the union's boundary turns; the host walks them into
//               rings and answers only where the CPU's union is canonical (one ring, or one
//               ring and one hole, no ring touching another or itself at a point). Measured no
//               faster (1.3 M rails 0.081 -> 0.081 s: a cluster's round trip costs what
//               Clipper2's union of it does).
// Both are exact, so both are TAKEN BY DEFAULT (the owner's migration rule, 01 Dec: an exact
// device path runs on the GPU even where it is not faster). They run where the nets' lane is
// ALREADY open in the process (an explicit device, or an automatic run once its nets lane has
// opened: no context is opened for them, so they cost no device context's host memory) and
// free: a merge never waits for the device.
enum class MergeWork { Clusters, Union };

// Whether DAVINCI_GPU_ROUTE names `work`: "clusters", "union", or "merges" for both. Read at
// each call. O(text).
bool merge_work_named(MergeWork work);

// Whether the nets' lane is open in this process and free this moment (a try-lock), so the
// merges' device work can run on it. O(1); never waits.
bool merge_lane_open();

// Whether a merge offers `work` to the device lane: where named (merge_work_named: then the
// path runs even without a device, for DAVINCI_LANE_UNION_HOST's host corners), else wherever
// the nets' lane is open (merge_lane_open), so a run without one does no host work for it.
// O(text).
bool merge_work_taken(MergeWork work);

// The clusters of `n` closed boxes (x0, y0, x1, y1 as int32, 4 per box, x0 <= x1, y0 <= y1),
// on the device: `labels[k]` = the smallest index of the component of touching boxes that
// holds box k (cluster_boxes' labels). False with `reason` (nothing written that counts) when
// the lane is not open or is busy, the boxes are past the device's budgets, or a launch fails;
// the caller then clusters on the CPU. O(n + grid entries + cell pairs) on the device.
bool merge_clusters(std::int64_t n, const std::int32_t* boxes, std::int32_t* labels, std::string& reason);

// The corners of the union of `n` boxes given on a compressed grid of nx x ny vertices (each
// box as vertex indices x0, y0, x1, y1 with x0 < x1 < nx and y0 < y1 < ny), on the device:
// every vertex (i, j) where one or three of its four cells are covered, written to `corners`
// as four int32 (i, j, cells, 0) -- cells: bit 0 the cell below-left, 1 below-right, 2
// above-left, 3 above-right -- in no particular order, and `pinches`, the vertices where two
// cells meet only diagonally.
// False with `reason` as merge_clusters. O(n + nx * ny) on the device.
bool merge_union_corners(std::int64_t n, const std::int32_t* boxes, std::int64_t nx, std::int64_t ny,
                         std::vector<std::int32_t>& corners, std::uint64_t& pinches, std::string& reason);

// Counts one coalesced cluster the union path answered (`answered`) or gave back to the CPU's
// union. O(1).
void count_merge_union(bool answered);

// DENSITY'S WINDOW SUMS on the nets' lane (port/p6/density_routed.hpp): `sums[i * out_cols + j]`
// = the sum, modulo 2^64, of the `window_rows` x `window_cols` cells of the `rows` x `cols`
// row-major grid `cells` from cell (i * step_rows, j * step_cols); out_rows = (rows -
// window_rows) / step_rows + 1, out_cols likewise. Integers only, so exact by construction (the
// caller proves no sum leaves int64). Like the merges' work it runs only where the nets' lane is
// open and free (merge_lane_open); false with `reason` (nothing written that counts) otherwise,
// past the device's budgets or when a launch fails. O(rows x cols) on the device.
bool density_window_sums(std::int64_t rows, std::int64_t cols, const std::int64_t* cells, std::int64_t window_rows,
                         std::int64_t window_cols, std::int64_t step_rows, std::int64_t step_cols, std::int64_t* sums,
                         std::string& reason);

// Process-wide counts, for the route's bookkeeping and the tests.
struct Counters {
    std::int64_t device_decided_calls = 0;  // calls with at least one device-decided subject
    std::int64_t net_decided_joins = 0;  // joins with a device-decided query or pair
    std::int64_t calls = 0;          // checks answered by the lane
    std::int64_t two_layer_calls = 0;  // of those, two-layer checks
    std::int64_t own_polygon_calls = 0;  // of those, own-polygon checks (width, notch)
    std::int64_t net_check_calls = 0;  // of those, net-constrained checks (props_eq / props_ne)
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
    std::int64_t tandem_calls = 0;   // checks answered in tandem (route 4)
    std::int64_t tandem_subjects = 0;  // of their subjects, the CPU pipeline's half, summed
    std::int64_t merge_cluster_calls = 0;  // box clusterings the device answered
    std::int64_t merge_cluster_boxes = 0;  // of those, the boxes, summed
    std::int64_t merge_union_calls = 0;    // coalesced clusters the union path answered
    std::int64_t merge_union_declined = 0; // coalesced clusters it gave back to the CPU's union
    std::int64_t relation_calls = 0;       // interacting selections the device answered
    std::int64_t relation_pairs = 0;       // of those, the meeting polygon pairs, summed
};
Counters counters();

// Count and warn once after releasing a rejected answer. O(message length).
void reject_answer(Op op, const std::string& operation, std::int64_t rows, std::int64_t unmatched);
// Install the interface's WARNING sink once, before calls; native callers use stderr.
using WarningHandler = void (*)(const std::string&);
void set_warning_handler(WarningHandler handler);


}  // namespace davinci::checks::lane
