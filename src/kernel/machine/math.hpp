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

// THE ENGINE'S ONE MATH INTERFACE, routed by machine.
//
// The array operations the engine's kernels and its batched (vectorised) forms reduce to,
// each with ONE meaning, offered by every BACKEND that can compute it exactly:
//
//   SortKeys            int64 keys ascending (the sweeps' first step)
//   ExclusiveScan       int64 running sums (offsets of every CSR the engine builds)
//   Reduce              int64 sum / min / max
//   SegmentedSum        y[r] = sum of x[column[k]] over row r's entries of a CSR incidence
//                       (per-net totals for the antenna and the net queries: N^T x)
//   ConnectedComponents the component of every vertex of an undirected graph, named by its
//                       smallest vertex (the nets once the touching pairs are known)
//   WindowSum2D         sums of an int64 grid over every window of a fixed size and step
//                       (density windows over per-tile areas)
//   OrientationSigns    the sign of (b - a) x (p - a) for many (segment, point) pairs, decided
//                       in 128-bit host arithmetic from int32 coordinates (bounded int64 device forms)
//   DenseGemm           C = A B in float64 -- EXACT only when every entry is an integer and
//                       max|a| * max|b| * k < 2^53 (gemm_is_exact proves it); otherwise it is
//                       not offered as exact work at all
//   ArgSort             the row indices ordered by one to eight int64 key columns, ties by row
//                       (a stable lexicographic index sort); the keys are read in place through
//                       strided views, so neither a packed key nor a payload is copied, and the
//                       order is uint32 (4 B per row) up to 2^32 rows, int64 past that
//
// EXACTNESS IS PART OF THE MEANING, the same on every backend: integer sums wrap modulo 2^64
// (computed as unsigned, so the order of additions cannot change a result), a component is
// named by its smallest vertex (not by whichever root a union-find happened to keep), and a
// float operation is offered only where integer-range reasoning proves it exact. A backend
// that cannot meet that for some input DECLINES (returns false with a reason) and the router
// runs the CPU backend instead; an inexact device may at most PREFILTER (never decide).
//
// A BACKEND computes exact array operations: host code, an isolated device runtime, or an
// optional host library (sparse graph, dense matrix) run in an isolated helper whose ceiling
// bounds the library's storage and whose worker count is the dispatch's grant
// (machine/library_backend.hpp). A device matrix library is used only through its
// caller-supplied scratch form, so its device storage is admitted before it runs. Driver and
// library state is never owned by the calling process.
//
// THE ROUTER holds the backends a run may use (from the machine profile and the resource
// budget) and, per operation, each backend's CALIBRATED cost (time = fixed + per_item x
// items, transfers included, measured at two sizes on synthetic data and checked bit for bit
// against the CPU backend). It runs each call on the backend with the least estimated time
// among those whose form was verified exact, and falls back to the CPU when a device
// declines. The same costs are what the planner sees (machine/forms.hpp).

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace davinci::machine {
struct MachineProfile;
struct ResourceBudget;
}  // namespace davinci::machine

namespace davinci::machine::math {

enum class Op : int {
    SortKeys = 0,
    ExclusiveScan = 1,
    Reduce = 2,
    SegmentedSum = 3,
    ConnectedComponents = 4,
    WindowSum2D = 5,
    OrientationSigns = 6,
    DenseGemm = 7,
    ArgSort = 8,
};
constexpr int kOpCount = 9;

// One ArgSort key column, read in place: row i's key is data[i * stride] (stride in elements,
// at least 1) -- e.g. the x of interleaved (x, y) rows is {rows, 2}, their y {rows + 1, 2}.
struct KeyColumn {
    const std::int64_t* data = nullptr;
    std::int64_t stride = 1;
};
constexpr int kMaxSortKeys = 8;

// "sort_keys", "exclusive_scan", ... (the names the cost records and the logs use).
const char* op_name(Op op);
// The op of a name; false when there is none.
bool op_from_name(const std::string& name, Op& op);

enum class ReduceKind : int { Sum = 0, Min = 1, Max = 2 };

// A window sum's shape: a grid of `rows` x `cols` int64 values (row-major) and windows of
// `window_rows` x `window_cols` placed every `step_rows` / `step_cols`. The result has
// out_rows() x out_cols() values, row-major.
struct WindowSpec {
    std::int64_t rows = 0, cols = 0;
    std::int64_t window_rows = 1, window_cols = 1;
    std::int64_t step_rows = 1, step_cols = 1;
    // Return the nonnegative number of valid window positions along rows.
    std::int64_t out_rows() const {
        return rows >= window_rows && window_rows > 0 && step_rows > 0 ? (rows - window_rows) / step_rows + 1 : 0;
    }
    // Return the nonnegative number of valid window positions along columns.
    std::int64_t out_cols() const {
        return cols >= window_cols && window_cols > 0 && step_cols > 0 ? (cols - window_cols) / step_cols + 1 : 0;
    }
};

// Who a backend is.
struct BackendInfo {
    std::string id;          // "cpu", "opencl:<platform-name>:<device-name>", "blas:libopenblas.so.0"
    std::string device_key;  // the physical device ("host" for the CPU and a host BLAS)
    std::string api;         // "host", "opencl", "blas", ...
    std::string library;     // the library it opened ("" for our own code)
    bool proprietary = false;  // backed by a library the engine may only load when present (never ships)
};

// Dispatch-local grant; use one scope on each calling thread before invoking a shared router.
// The executor owns the sum of simultaneous grants. Nested scopes restore their caller's grant.
class DispatchScope {
public:
    // Install a positive CPU share and the remaining shared host allocation allowance.
    explicit DispatchScope(int threads, std::int64_t host_remaining = 0)
        : previous_threads_(threads_), previous_host_(host_) {
        threads_ = threads > 0 ? threads : 1;
        host_ = host_remaining > 0 ? host_remaining : 0;
    }
    // Restore the enclosing dispatch without touching another calling thread.
    ~DispatchScope() { threads_ = previous_threads_; host_ = previous_host_; }
    // A grant scope belongs exclusively to its constructing thread.
    DispatchScope(const DispatchScope&) = delete;
    // Grant scopes cannot be reassigned between dispatches.
    DispatchScope& operator=(const DispatchScope&) = delete;
    // Zero means that the calling thread's runtime limit supplies the share.
    static int threads() { return threads_; }
    // Zero declines shared-device allocations until an explicit host grant is supplied.
    static std::int64_t host_remaining() { return host_; }
private:
    inline static thread_local int threads_ = 0;
    inline static thread_local std::int64_t host_ = 0;
    int previous_threads_;
    std::int64_t previous_host_;
};

// Shape inputs to the device peak estimator; counts refer to actual arrays, not just work.
struct MemoryShape {
    std::int64_t items = 0, rows = 0, cols = 0, depth = 0;
    std::int64_t entries = 0, values = 0, outputs = 0;
};
// Conservative simultaneous device bytes, including recursive temporaries; -1 means unsupported/overflow.
std::int64_t peak_device_bytes(Op op, const MemoryShape& shape);

// ONE BACKEND. Every operation returns true when it wrote the exact answer, false (with
// `why`) when it declines -- not offered, input past its limits, a device error -- in which
// case its outputs are unspecified and the caller computes the answer elsewhere. The
// default bodies decline; a backend overrides what it offers and says so in offers().
// Inputs are never modified (SortKeys sorts in place by definition).
class Backend {
public:
    // Release backend-owned resources; input and output arrays remain caller-owned.
    virtual ~Backend() = default;
    // Borrow immutable identity for the lifetime of this backend.
    virtual const BackendInfo& info() const = 0;
    // Whether this backend implements the operation, subject to per-call bounds.
    virtual bool offers(Op op) const = 0;

    // Set the physical device's cap; shared allocations also require a remaining host grant per call.
    virtual void memory_budget(std::int64_t, bool) {}

    // Sort n signed keys in place, or decline with a reason and unspecified output.
    virtual bool sort_keys(std::int64_t* keys, std::int64_t n, std::string& why);
    // out[i] = in[0] + ... + in[i - 1] (out[0] = 0), modulo 2^64. `out` may equal `in`.
    virtual bool exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n, std::string& why);
    // The sum (modulo 2^64), minimum or maximum of n values; n == 0 gives 0, INT64_MAX, INT64_MIN.
    virtual bool reduce(const std::int64_t* in, std::int64_t n, ReduceKind kind, std::int64_t& result,
                        std::string& why);
    // y[r] = sum over k in [row_start[r], row_start[r + 1]) of x[column[k]], modulo 2^64, for r < rows.
    // row_start is non-decreasing from 0; every column[k] indexes x.
    virtual bool segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                               const std::int64_t* x, std::int64_t* y, std::string& why);
    // labels[v] = the smallest vertex of v's component, for v < vertices, over the undirected
    // edges (pairs[2i], pairs[2i + 1]), i < edge_count; every endpoint is below `vertices`.
    virtual bool connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                                      std::uint32_t* labels, std::string& why);
    // sums[i][j] = the sum (modulo 2^64) of the window at (i * step_rows, j * step_cols).
    virtual bool window_sum_2d(const std::int64_t* grid, const WindowSpec& spec, std::int64_t* sums,
                               std::string& why);
    // signs[i] = sign((b - a) x (p - a)) for segment i = (ax, ay, bx, by) = segments[4i..4i+3]
    // and point i = (px, py) = points[2i..2i+1]: -1, 0 or 1. Full int32 inputs require
    // a 128-bit host determinant; the device form first proves its narrower int64 range.
    virtual bool orientation_signs(const std::int32_t* segments, const std::int32_t* points, std::int64_t n,
                                   std::int8_t* signs, std::string& why);
    // c = a b, row-major, a is m x k, b is k x n. Offered as exact work only for inputs
    // gemm_is_exact accepts; the router checks it before any backend is asked.
    virtual bool dense_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const double* a, const double* b,
                            double* c, std::string& why);
    // order[0..n) = 0..n-1 sorted by (keys[0][i], ..., keys[key_count - 1][i], i) ascending.
    // 1 <= key_count <= kMaxSortKeys; n <= UINT32_MAX for this form.
    virtual bool arg_sort(const KeyColumn* keys, int key_count, std::int64_t n, std::uint32_t* order,
                          std::string& why);
    // The same order as int64 indices, for any n.
    virtual bool arg_sort_wide(const KeyColumn* keys, int key_count, std::int64_t n, std::int64_t* order,
                               std::string& why);
};

// Whether a float64 product of these matrices is exact: every entry an integer of magnitude
// below 2^53 and max|a| * max|b| * k < 2^53 (so every partial sum is an exactly representable
// integer, whatever order a library adds in). O(entries).
bool gemm_is_exact(const double* a, std::int64_t a_count, const double* b, std::int64_t b_count, std::int64_t k);

// THE CPU BACKEND: our own code, OpenMP on `threads` threads, every operation. Always present.
std::unique_ptr<Backend> make_cpu_backend(int threads);

// AN OPENCL BACKEND for one device view ("opencl:<platform-name>:<device-name>"); nullptr with `why`
// when isolated setup fails or its host grant is insufficient. Set memory_budget before use.
// Calls require a DispatchScope host allowance for bounded result transport. `library_override` is the
// probe's "opencl=<path>" override, if any.
std::unique_ptr<Backend> make_opencl_backend(const std::string& view, const std::string& library_override,
                                             std::string& why);

// A CLBlast DenseGemm backend on one OpenCL device view (api "clblast", id "clblast:<view>"):
// isolated like the OpenCL backend; the library's scratch size is queried per call and
// A + B + C + scratch admitted against the device grant before any allocation, and the
// product runs on our own scratch buffer. nullptr with `why` when the library, its
// scratch-buffer entry points or double precision are missing.
std::unique_ptr<Backend> make_clblast_backend(const std::string& view, const std::string& library_override,
                                             std::string& why);

// A host dense-matrix library backend (api "blas", id "blas:<library>", DenseGemm only): the first
// of `libraries` that opens with a recognised product and worker-count control
// (math_blas.cpp); every call runs in an isolated helper on the dispatch's thread grant.
// nullptr with `why` when none does.
std::unique_ptr<Backend> make_blas_backend(const std::vector<std::string>& libraries, std::string& why);

// Optional host libraries (sparse graph, dense matrix) run as isolated helper backends:
// machine/library_backend.hpp.

// ------------------------------------------------------------------ costs and routing

// One backend's measured cost for one operation: seconds = fixed_s + per_item_s * items.
struct FormCost {
    Op op = Op::SortKeys;
    std::string backend;       // BackendInfo::id
    std::string device_key;
    bool measured = false;
    bool exact = false;        // its answers matched the CPU backend's bit for bit on the calibration inputs
    double fixed_s = 0.0;
    double per_item_s = 0.0;
    std::int64_t small_items = 0, large_items = 0;  // the two calibration sizes
    double small_s = 0.0, large_s = 0.0;            // their measured seconds
    std::string note;          // why not measured / not exact
};

// What make_router builds and calibrates.
struct RouterOptions {
    bool calibrate = true;           // measure the forms (else only the CPU backend is routed to)
    double scale = 1.0;              // finite (0,1]: workload ceiling relative to default sizes
    bool include_cpu_devices = false;  // OpenCL devices that run on the host's cores (tests)
    std::vector<std::string> blas_libraries = {"libopenblas.so.0", "libopenblas.so", "libblis.so.4",
                                               "libblas.so.3"};
    // The sparse-graph library candidates (SuiteSparse:GraphBLAS), tried in order; empty = none.
    std::vector<std::string> graphblas_libraries = {"libgraphblas.so.9", "libgraphblas.so.8", "libgraphblas.so.7",
                                                    "libgraphblas.so"};
    std::string opencl_library;      // an "opencl=<path>" override, if any
    // The costs' cache file ("" = none): read when it holds a measured cost for every
    // (backend, op) the run's backends offer, else written after calibrating. Keyed by the
    // caller (the machine fingerprint + the backend set), so a different machine or device
    // selection never reads another's costs.
    std::string cache_path;
};

// THE ROUTER: the backends of a run and their costs.
class Router {
public:
    // Own the supplied backends; the first must be the exact CPU reference.
    Router(std::vector<std::unique_ptr<Backend>> backends, std::vector<FormCost> costs);

    // The backend with the least estimated time for `op` on `items` items among those whose
    // form is calibrated exact (the CPU backend always qualifies).
    Backend& choose(Op op, std::int64_t items) const;
    // The estimated seconds of `op` on `items` items on `backend` (an uncalibrated device form
    // is +infinity; the CPU backend without a calibration has a nominal rate).
    double estimate(Op op, const std::string& backend, std::int64_t items) const;

    // The operations, routed: each runs on choose(), and on the CPU when that backend declines.
    // `ran_on` (optional) receives the id of the backend that answered.
    void sort_keys(std::int64_t* keys, std::int64_t n, std::string* ran_on = nullptr);
    // Compute exclusive prefixes; invalid shapes or exhausted fallbacks throw.
    void exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n, std::string* ran_on = nullptr);
    // Return a reduction; invalid shapes or exhausted fallbacks throw.
    std::int64_t reduce(const std::int64_t* in, std::int64_t n, ReduceKind kind, std::string* ran_on = nullptr);
    // Compute validated CSR row sums; backend failure throws.
    void segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                       const std::int64_t* x, std::int64_t* y, std::string* ran_on = nullptr);
    // Compute minimum component labels; unsupported label counts throw.
    void connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                              std::uint32_t* labels, std::string* ran_on = nullptr);
    // Compute window sums after checked grid dimensions; failures throw.
    void window_sum_2d(const std::int64_t* grid, const WindowSpec& spec, std::int64_t* sums,
                       std::string* ran_on = nullptr);
    // Compute exact signs after validating coordinate array extents; failures throw.
    void orientation_signs(const std::int32_t* segments, const std::int32_t* points, std::int64_t n,
                           std::int8_t* signs, std::string* ran_on = nullptr);
    // False for invalid/unrepresentable shapes or an unproven product (nothing written).
    bool dense_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const double* a, const double* b, double* c,
                    std::string* ran_on = nullptr);
    // A stable lexicographic index sort (see Backend::arg_sort); invalid key views or n past
    // UINT32_MAX throw.
    void arg_sort(const KeyColumn* keys, int key_count, std::int64_t n, std::uint32_t* order,
                  std::string* ran_on = nullptr);
    // The same with int64 indices, for any n.
    void arg_sort_wide(const KeyColumn* keys, int key_count, std::int64_t n, std::int64_t* order,
                       std::string* ran_on = nullptr);

    // Borrow immutable measured costs for the lifetime of this router.
    const std::vector<FormCost>& costs() const { return costs_; }
    // Return borrowed backend identities in routing order.
    std::vector<const BackendInfo*> backends() const;
    // Borrow the required CPU fallback; ownership stays with this router.
    Backend& cpu() const { return *backends_.front(); }
    // The backend whose BackendInfo::id is `id`, or nullptr. O(backends).
    Backend* find(const std::string& id) const;

    // PINNED forms (checks and tests): the operation on backend `id` alone, under the call grant
    // when the thread has none, with no CPU fallback; false with `why` when that backend is
    // absent or declines (outputs then unspecified). Shapes are validated as in the routed forms.
    bool segmented_sum_on(const std::string& id, const std::int64_t* row_start, std::int64_t rows,
                          const std::uint32_t* column, const std::int64_t* x, std::int64_t* y, std::string& why);
    // See segmented_sum_on.
    bool connected_components_on(const std::string& id, std::int64_t vertices, const std::uint32_t* pairs,
                                 std::int64_t edge_count, std::uint32_t* labels, std::string& why);
    // See segmented_sum_on; also false when gemm_is_exact refuses the inputs.
    bool dense_gemm_on(const std::string& id, std::int64_t m, std::int64_t n, std::int64_t k, const double* a,
                       const double* b, double* c, std::string& why);

    // The grant a call gets when its thread has no DispatchScope host allowance (0 = none, the
    // default: such a call is answered by backends that need no host allowance, i.e. the CPU).
    // Interface callers (the Python binding) that run one call at a time set it once.
    void set_call_grant(int threads, std::int64_t host_bytes) {
        call_threads_ = threads > 0 ? threads : 1;
        call_host_ = host_bytes > 0 ? host_bytes : 0;
    }
    // The configured fallback grant: threads and host bytes (0 = none). O(1).
    int call_threads() const { return call_threads_; }
    std::int64_t call_host() const { return call_host_; }

private:
    std::vector<std::unique_ptr<Backend>> backends_;  // the CPU backend first
    std::vector<FormCost> costs_;
    int call_threads_ = 1;
    std::int64_t call_host_ = 0;
};

// The run log's [MATH] lines: one per backend (made, or not made and why) and one per operation
// (the backend the router chooses at the calibration's large size, with the estimates that
// decided it, and every library / device form that is not eligible with its reason).
std::string router_log_lines(const Router& router);

// Builds the router of a run: the CPU backend on budget.threads threads; an OpenCL backend for
// every usable device of `budget` (none when the GPU is off); a BLAS backend when a library
// can be constrained. With `options.calibrate`, forms are measured at two bounded sizes
// and verified against the CPU reference. Insufficient headroom, refusal or a helper deadline
// leaves the form ineligible and records a diagnostic. The graph path remains opt-in.
std::unique_ptr<Router> make_router(const MachineProfile& profile, const ResourceBudget& budget,
                                    const RouterOptions& options);

// The costs as JSON (an array of objects), and back. parse_costs_json is false (with `error`)
// on text it cannot read.
std::string costs_json(const std::vector<FormCost>& costs);
// Parse measured costs transactionally; false plus a diagnostic rejects malformed records.
bool parse_costs_json(const std::string& text, std::vector<FormCost>& costs, std::string& error);

}  // namespace davinci::machine::math
