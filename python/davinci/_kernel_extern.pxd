# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# The C++ declarations of the kernel's binding modules, in one place so that every
# module of davinci._kernel cimports the same declarations.
from cpython.buffer cimport PyBUF_WRITABLE
from cpython.ref cimport PyObject, Py_XDECREF, Py_XINCREF
from cython cimport view
from cython.operator cimport dereference as deref
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free
from libc.string cimport memcpy
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move, pair
from libcpp.vector cimport vector
from cpython.buffer cimport PyBUF_FORMAT, PyBUF_ND, PyBUF_STRIDES, PyObject_CheckBuffer
from cython cimport boundscheck
from libc.stdint cimport uintptr_t
from cpython.buffer cimport PyBUF_ANY_CONTIGUOUS, PyBUF_C_CONTIGUOUS, PyBUF_F_CONTIGUOUS, PyBUF_STRIDES
from cpython.buffer cimport PyBUF_SIMPLE, PyBUF_STRIDES, PyObject_GetBuffer, PyBuffer_Release
from libc.stddef cimport ptrdiff_t
from cpython.pyport cimport PY_SSIZE_T_MAX
from libc.math cimport NAN
from libc.math cimport isnan
from libcpp.string cimport string as p2_string
from libcpp.algorithm cimport fill as p2_fill_numbers
from cython.operator cimport preincrement
from libcpp.map cimport map
from libcpp.utility cimport pair
from libc.stdint cimport INT64_MAX
from libcpp.map cimport map as cppmap
from libcpp.algorithm cimport count as _p5_count
from cpython.long cimport PyLong_AsLongLongAndOverflow
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM
from cpython.ref cimport Py_INCREF
from libc.math cimport isfinite
cimport cython
from cpython.version cimport PY_VERSION_HEX
from libcpp.string_view cimport string_view
from libcpp.memory cimport make_shared
from cpython.object cimport PyObject_Call
from cpython.object cimport PyObject, PyObject_IsTrue, PyObject_RichCompareBool, Py_EQ
from cpython.memoryview cimport PyMemoryView_GET_BUFFER
from libcpp.set cimport set as cpp_set
from libcpp.unordered_map cimport unordered_map as cpp_umap
from libcpp.unordered_set cimport unordered_set as cpp_uset
from cpython.sequence cimport PySequence_Fast_ITEMS
from cpython.method cimport PyMethod_Check
from cpython.number cimport PyIndex_Check
from libc.limits cimport INT_MAX, INT_MIN
from cpython.ref cimport Py_REFCNT
from davinci._kernel cimport CheckedView, ColumnKind, OwnerToken, PlacementSnapshot, TextColumn, TypedSpan
from davinci._kernel_enums cimport CReduceKind

# -- _kernel.pyx
cdef extern from "common/types.hpp" namespace "davinci::common":
    cdef cppclass CBBox "davinci::common::BBox":
        int64_t min_x
        int64_t min_y
        int64_t max_x
        int64_t max_y
        bint is_empty() const

cdef extern from "api/edge_set.hpp" namespace "davinci::api":
    cdef cppclass CEdgeSet "davinci::api::EdgeSet":
        size_t size() const
        unique_ptr[CEdgeSet] with_angle_range(double min_val, double max_val,
                                              bint absolute) except +
        unique_ptr[CEdgeSet] with_angle_value(double value,
                                              bint absolute) except +
        unique_ptr[CEdgeSet] without_angle_range(double min_val,
                                                 double max_val,
                                                 bint absolute) except +
        unique_ptr[CEdgeSet] without_angle_value(double value,
                                                 bint absolute) except +
        unique_ptr[CEdgeSet] with_angle_preset(int32_t preset) except +
        unique_ptr[CEdgeSet] without_angle_preset(int32_t preset) except +
        unique_ptr[CEdgeSet] join(CEdgeSet& other) except +
        unique_ptr[CEdgeSet] select_by_mask(const vector[uint8_t]& keep) except +
        void drop_polygon_ids() except +

cdef extern from "io/memory_cache.hpp" namespace "davinci::io":
    size_t c_memory_caches_open "davinci::io::memory_caches_open"()

cdef extern from "api/polygon_set.hpp" namespace "davinci::api":
    cdef cppclass CPolygonSet "davinci::api::PolygonSet":
        CPolygonSet(uint32_t layer_key)
        CBBox bbox() except +
        size_t path_count() except +
        double total_area_dbu2() except +
        unique_ptr[CPolygonSet] with_holes(int64_t min_count,
                                           int64_t max_count) except +
        unique_ptr[CPolygonSet] without_holes(int64_t min_count,
                                              int64_t max_count) except +
        unique_ptr[CPolygonSet] holes() except +
        unique_ptr[CPolygonSet] non_rectilinear() except +
        unique_ptr[CPolygonSet] with_area(double min_val,
                                          double max_val) except +
        unique_ptr[CPolygonSet] with_area_ratio(double min_val,
                                                double max_val) except +
        unique_ptr[CPolygonSet] without_area_ratio(double min_val,
                                                   double max_val) except +
        unique_ptr[CPolygonSet] with_bbox_aspect_ratio(double min_val,
                                                       double max_val) except +
        unique_ptr[CPolygonSet] without_bbox_aspect_ratio(
            double min_val, double max_val) except +
        unique_ptr[CEdgeSet] ongrid(int64_t gx_dbu, int64_t gy_dbu) except +
        unique_ptr[CPolygonSet] join(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] join_many(const vector[CPolygonSet*]& others,
                                          cppbool consume_inputs) except +
        bint is_merge_normalized() except +
        unique_ptr[CPolygonSet] boolean_or(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] boolean_and(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] boolean_not(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] boolean_xor(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] interacting(CPolygonSet& other,
                                            int64_t min_count,
                                            int64_t max_count) except +
        unique_ptr[CPolygonSet] interacting(CEdgeSet& other,
                                            int64_t min_count,
                                            int64_t max_count) except +
        unique_ptr[CPolygonSet] not_interacting(CPolygonSet& other,
                                                int64_t min_count,
                                                int64_t max_count) except +
        unique_ptr[CPolygonSet] not_interacting(CEdgeSet& other,
                                                int64_t min_count,
                                                int64_t max_count) except +
        unique_ptr[CPolygonSet] outside(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] not_outside(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] covering(CPolygonSet& other,
                                         int64_t min_count,
                                         int64_t max_count) except +
        unique_ptr[CPolygonSet] not_covering(CPolygonSet& other,
                                             int64_t min_count,
                                             int64_t max_count) except +
        unique_ptr[CEdgeSet] to_edges(int32_t mode) except +
        void ensure_merge_normalized() except +

cdef extern from "operations/corner_operation.hpp" namespace "davinci::operations":
    cdef cppclass CCornerOptions "davinci::operations::CornerOptions":
        double min_angle_deg
        double max_angle_deg
        bint absolute
        bint negative
        bint interior_angle_mode
        bint half_open_max

cdef extern from "bridge/rings.hpp" namespace "davinci::bridge":
    cdef cppclass CFlatBuildCounts "davinci::bridge::FlatBuildCounts":
        size_t polygons
        size_t points

    cdef cppclass CRingStream "davinci::bridge::RingStream":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes

    unique_ptr[CPolygonSet] polygon_set_from_rings(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, cppbool merge) except + nogil
    unique_ptr[CPolygonSet] polygon_set_from_spans(
        uint32_t layer_key, const int32_t* x, const int32_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CFlatBuildCounts* counts) except + nogil
    unique_ptr[CPolygonSet] polygon_set_from_spans(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CFlatBuildCounts* counts) except + nogil
    unique_ptr[CPolygonSet] polygon_set_from_merged_rings(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count,
        uint64_t vertex_count) except + nogil
    cppbool boolean_by_reach_from_spans(
        uint32_t layer_key, const int32_t* x, const int32_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CPolygonSet& partner, int32_t op,
        uint64_t most_reached, cppbool by_outline,
        unique_ptr[CPolygonSet]& rows,
        unique_ptr[CPolygonSet]& view, cppbool& unmerged) except + nogil
    cppbool boolean_by_reach_from_spans(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CPolygonSet& partner, int32_t op,
        uint64_t most_reached, cppbool by_outline,
        unique_ptr[CPolygonSet]& rows,
        unique_ptr[CPolygonSet]& view, cppbool& unmerged) except + nogil
    cppbool exact_area_dbu2(CPolygonSet& s, int64_t& area) except +
    int64_t ring_stream_team_count() nogil
    unique_ptr[CPolygonSet] merged_exact(CPolygonSet& s) except +
    unique_ptr[CPolygonSet] holes_exact(CPolygonSet& s) except + nogil
    void mark_subset_merged(CPolygonSet& subset, CPolygonSet& source) except +
    unique_ptr[CPolygonSet] boolean_exact(CPolygonSet& a, CPolygonSet& b,
                                          int32_t op) except +
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] boolean_exact_split(
        CPolygonSet& a, CPolygonSet& b, int32_t op) except + nogil
    void rings_from_polygon_set(CPolygonSet& s, CRingStream& out) except +
    bint vertex_keyhole_rings_from_polygon_set(CPolygonSet& s,
                                               CRingStream& out,
                                               uint64_t max_work) except +
    void hull_and_hole_rings_from_polygon_set(CPolygonSet& s,
                                              CRingStream& out) except +
    cppbool rings_exportable(CPolygonSet& s, CFlatBuildCounts* counts) except +
    unique_ptr[CPolygonSet] with_stranded_holes_placed(CPolygonSet& s) except +
    size_t polygon_count(CPolygonSet& s) except +
    size_t ring_vertex_count "davinci::bridge::vertex_count" (CPolygonSet& s) except +
    unique_ptr[CPolygonSet] select_polygons(CPolygonSet& s,
                                            const int64_t* rows,
                                            size_t row_count) except +
    cdef enum CBoxExtent "davinci::bridge::BoxExtent":
        pass
    vector[int64_t] polygon_rows_by_extent(
        CPolygonSet& s, CBoxExtent extent, cppbool has_lo, int64_t lo,
        cppbool has_hi, int64_t hi, cppbool hi_inclusive,
        cppbool negate) except + nogil
    vector[int64_t] subset_rows(CPolygonSet& whole,
                                CPolygonSet& subset) except +
    vector[int64_t] selection_rows(CPolygonSet& whole, CPolygonSet& subset,
                                   cppbool& found) except + nogil
    vector[int64_t] polygon_rows_near(CPolygonSet& s,
                                      CPolygonSet& partner) except +
    vector[int64_t] rows_in_reach(CPolygonSet& rows, CPolygonSet& partner,
                                  int64_t reach, int64_t most,
                                  cppbool whole_clusters,
                                  int64_t sloped_reach) except +
    unique_ptr[CPolygonSet] polygons_near_partner_edges(
        CPolygonSet& s, CPolygonSet& partner, int64_t reach,
        int64_t sloped_reach, int64_t most_vertices) except + nogil
    cppbool rows_sharing_area(CPolygonSet& rows, CPolygonSet& partner,
                              cppbool negate, vector[int64_t]& out) except + nogil
    cppbool rows_sharing_area_on_device(CPolygonSet& rows, CPolygonSet& partner, cppbool negate,
                                        int64_t lane_budget, int64_t lane_min_rings,
                                        int64_t lane_min_join_rings, int threads,
                                        vector[int64_t]& out) except + nogil
    vector[int64_t] subset_edge_rows(CEdgeSet& whole,
                                     CEdgeSet& subset) except +
    void edges_from_edge_set(CEdgeSet& s, cppbool reverse,
                             vector[int32_t]& out) except +
    unique_ptr[CEdgeSet] edge_set_from_rows(uint32_t layer_key,
                                            const int64_t* rows,
                                            size_t edge_count,
                                            cppbool reverse) except +
    pair[unique_ptr[CEdgeSet], unique_ptr[CEdgeSet]] corner_edge_pairs(
        CPolygonSet& s, const CCornerOptions& options) except +

cdef extern from "bridge/sizer.hpp" namespace "davinci::bridge":
    unique_ptr[CPolygonSet] sized_exact(CPolygonSet& s, int64_t dx,
                                        int64_t dy, int32_t mode,
                                        int32_t* refusal) except + nogil
    cppbool c_set_staged_shrink \
        "davinci::bridge::set_staged_shrink"(cppbool staged)
    uint64_t c_staged_shrinks_taken \
        "davinci::bridge::staged_shrinks_taken"()
    size_t c_set_shrink_batch \
        "davinci::bridge::set_shrink_batch"(size_t polygons)
    uint64_t c_batched_shrinks_taken \
        "davinci::bridge::batched_shrinks_taken"()
    cppbool c_set_tight_growth_reach \
        "davinci::bridge::set_tight_growth_reach"(cppbool tight)
    int32_t sized_rings_per_frame(
        uint32_t layer_key, const int32_t* x, const int32_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
        vector[CRingStream]& answers, vector[int64_t]& frames) except +
    int32_t sized_rings_per_frame(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
        vector[CRingStream]& answers, vector[int64_t]& frames) except +

cdef extern from "checks/distance_checks.hpp" namespace "davinci::checks":
    cdef enum CCompareOp "davinci::checks::CompareOp":
        pass

    cdef enum CFacingSide "davinci::checks::FacingSide":
        pass

    cdef enum CMetric "davinci::checks::Metric":
        pass

    cdef enum CZeroDistance "davinci::checks::ZeroDistance":
        pass

    cdef enum CNetMatch "davinci::checks::NetMatch":
        pass

    cdef cppclass CCheckOptions "davinci::checks::CheckOptions":
        CFacingSide subject_faces
        CFacingSide partner_faces
        int pool
        double rule_dbu
        double one_dbu
        cppbool different_polygons
        CMetric metric
        double angle_limit_deg
        CZeroDistance zero_distance
        int64_t min_proj_dbu
        int64_t max_proj_dbu
        cppbool with_shielding
        cppbool whole_edges
        unsigned int rect_modes
        cppbool negative
        cppbool return_source_ids
        cppbool different_properties
        cppbool polygon_shapes
        CNetMatch net_match
        int threads
        cppbool debug
        cppbool split_big_subjects
        cppbool near_edge_pools
        int64_t team_min_candidates
        int64_t lane_budget_bytes
        int64_t lane_min_edges

cdef extern from "checks/lane/lane.hpp" namespace "davinci::checks::lane":
    cdef cppclass CLaneCounters "davinci::checks::lane::Counters":
        int64_t calls
        int64_t two_layer_calls
        int64_t own_polygon_calls
        int64_t net_check_calls
        int64_t declined
        int64_t rejected_answers
        int64_t read_back_failures
        int64_t host_subjects
        int64_t device_markers
        int64_t ordered_records
        double build_seconds
        int64_t net_joins
        int64_t net_undecided
        int64_t net_host_queries
        int64_t tandem_calls
        int64_t tandem_subjects
        int64_t merge_cluster_calls
        int64_t merge_cluster_boxes
        int64_t merge_union_calls
        int64_t merge_union_declined
        int64_t relation_calls
        int64_t relation_pairs
    cdef enum CLaneOp "davinci::checks::lane::Op":
        c_space "davinci::checks::lane::Op::Space"
        c_nets "davinci::checks::lane::Op::Nets"
    cppbool c_lane_configure_ops "davinci::checks::lane::configure_ops" (
        cppbool allow_cpu_device, const string& selector, int threads, string& reason) except + nogil
    cppbool c_lane_prepare "davinci::checks::lane::prepare_run" (
        const string& selector, int threads, string& reason) except + nogil
    cppbool c_lane_ready_op "davinci::checks::lane::ready" (CLaneOp op) nogil
    cppbool c_lane_net_checks_taken "davinci::checks::lane::net_checks_taken" () except + nogil
    cppbool c_lane_two_layer_taken "davinci::checks::lane::two_layer_taken" () except + nogil
    string c_lane_device_op "davinci::checks::lane::device_description" (CLaneOp op) nogil
    string c_lane_choice "davinci::checks::lane::choice_report" () nogil
    cppbool c_lane_configure "davinci::checks::lane::configure" (
        cppbool allow_cpu_device, string& reason) nogil
    cppbool c_lane_ready "davinci::checks::lane::ready" () nogil
    string c_lane_device "davinci::checks::lane::device_description" () nogil
    void c_lane_warning_handler "davinci::checks::lane::set_warning_handler" (
        void (*handler)(const string&) noexcept)
    CLaneCounters c_lane_counters "davinci::checks::lane::counters" () nogil
    void c_lane_set_device_budget "davinci::checks::lane::set_device_budget" (uint64_t bytes) nogil
    uint64_t c_lane_device_budget "davinci::checks::lane::device_budget" () nogil
    void c_lane_set_forced_device "davinci::checks::lane::set_forced_device" (cppbool forced) nogil
    cppbool c_lane_forced_device "davinci::checks::lane::forced_device" () nogil
    int c_lane_device_slots "davinci::checks::lane::device_slots" () nogil

# The machine-capability probe and the resource budget (src/kernel/machine/): only
# the options cross; the records come back as JSON text (davinci.machine reads them).
cdef extern from "machine/machine_profile.hpp" namespace "davinci::machine":
    cdef cppclass CMachineProfile "davinci::machine::MachineProfile":
        pass
    cdef cppclass CProbeOptions "davinci::machine::ProbeOptions":
        cppbool accelerators
        cppbool calibrate
        cppbool calibrate_cpu_devices
        string cache_mode
        string cache_dir
        string engine_version
        vector[string] disabled_apis
        vector[string] library_overrides
        string fs_root
        int affinity_override
        int64_t calibration_bytes
    cdef cppclass CFileReadRate "davinci::machine::FileReadRate":
        int64_t file_bytes
        double resident_fraction
        cppbool cached
        int64_t bytes_read
        double mb_per_s
        double seconds
    CMachineProfile c_probe_machine "davinci::machine::probe_machine" (
        const CProbeOptions& options) nogil
    void c_refresh_live "davinci::machine::refresh_live" (
        CMachineProfile& profile, const CProbeOptions& options) nogil
    string c_profile_json "davinci::machine::to_json" (
        const CMachineProfile& profile) nogil
    cppbool c_profile_from_json "davinci::machine::from_json" (
        const string& text, CMachineProfile& profile, string& error) nogil
    string c_machine_log_line "davinci::machine::log_line" (
        const CMachineProfile& profile) nogil
    cppbool c_measure_file_read "davinci::machine::measure_file_read" (
        const string& path, int64_t nbytes, CFileReadRate& rate,
        string& error) nogil

cdef extern from "machine/resources.hpp" namespace "davinci::machine":
    cdef cppclass CResourceRequest "davinci::machine::ResourceRequest":
        int max_threads
        double max_memory_gb
        string gpu
        vector[string] gpu_devices
        double max_gpu_memory_gb
    cdef cppclass CResourceBudget "davinci::machine::ResourceBudget":
        pass
    CResourceBudget c_plan_resources "davinci::machine::plan_resources" (
        const CMachineProfile& profile, const CResourceRequest& request) nogil
    string c_budget_json "davinci::machine::to_json" (
        const CResourceBudget& budget) nogil
    string c_resource_log_lines "davinci::machine::resource_log_lines" (
        const CMachineProfile& profile, const CResourceBudget& budget) nogil
    cdef cppclass CRunFacts "davinci::machine::RunFacts":
        int threads
        int cores
        int64_t plan_bytes
        string gpu
        string gpu_route
        int64_t gpu_bytes
        int gpu_compute_units
        vector[string] npus
    cdef cppclass CRunPlan "davinci::machine::RunPlan":
        pass
    CRunPlan c_plan_run_of_facts "davinci::machine::plan_run" (const CRunFacts& facts, int tables) nogil
    CRunPlan c_plan_run "davinci::machine::plan_run" (
        const CMachineProfile& profile, const CResourceRequest& request, int tables) nogil
    string c_run_plan_json "davinci::machine::to_json" (const CRunPlan& plan) nogil

# The math interface's router and the planner's forms (machine/math.hpp, forms.hpp).
cdef extern from "machine/math.hpp" namespace "davinci::machine::math":
    cdef cppclass CFormCost "davinci::machine::math::FormCost":
        pass
    cdef cppclass CWindowSpec "davinci::machine::math::WindowSpec":
        int64_t rows, cols, window_rows, window_cols, step_rows, step_cols
        int64_t out_rows() const
        int64_t out_cols() const
    cdef cppclass CRouterOptions "davinci::machine::math::RouterOptions":
        cppbool calibrate
        double scale
        cppbool include_cpu_devices
        vector[string] blas_libraries
        vector[string] graphblas_libraries
        string opencl_library
        string cache_path
    cdef cppclass CKeyColumn "davinci::machine::math::KeyColumn":
        const int64_t* data
        int64_t stride
    cdef cppclass CRouter "davinci::machine::math::Router":
        void arg_sort(const CKeyColumn* keys, int key_count, int64_t n, uint32_t* order,
                      string* ran_on) except + nogil
        void arg_sort_wide(const CKeyColumn* keys, int key_count, int64_t n, int64_t* order,
                           string* ran_on) except + nogil
        void set_call_grant(int threads, int64_t host_bytes)
        cppbool segmented_sum_on(const string& id, const int64_t* row_start, int64_t rows,
                                 const uint32_t* column, const int64_t* x, int64_t* y,
                                 string& why) nogil
        cppbool connected_components_on(const string& id, int64_t vertices,
                                        const uint32_t* pairs, int64_t edge_count,
                                        uint32_t* labels, string& why) nogil
        cppbool dense_gemm_on(const string& id, int64_t m, int64_t n, int64_t k,
                              const double* a, const double* b, double* c,
                              string& why) nogil
        void sort_keys(int64_t* keys, int64_t n, string* ran_on) nogil
        void exclusive_scan(const int64_t* values, int64_t* out, int64_t n,
                            string* ran_on) nogil
        int64_t reduce(const int64_t* values, int64_t n, CReduceKind kind,
                       string* ran_on) except + nogil
        void segmented_sum(const int64_t* row_start, int64_t rows,
                           const uint32_t* column, const int64_t* x,
                           int64_t* y, string* ran_on) nogil
        void connected_components(int64_t vertices, const uint32_t* pairs,
                                  int64_t edge_count, uint32_t* labels,
                                  string* ran_on) nogil
        void window_sum_2d(const int64_t* grid, const CWindowSpec& spec,
                           int64_t* sums, string* ran_on) nogil
        void orientation_signs(const int32_t* segments, const int32_t* points,
                               int64_t n, int8_t* signs, string* ran_on) nogil
        cppbool dense_gemm(int64_t m, int64_t n, int64_t k, const double* a,
                           const double* b, double* c, string* ran_on) nogil
        const vector[CFormCost]& costs() const
    unique_ptr[CRouter] c_make_router "davinci::machine::math::make_router" (
        const CMachineProfile& profile, const CResourceBudget& budget,
        const CRouterOptions& options) nogil
    string c_costs_json "davinci::machine::math::costs_json" (
        const vector[CFormCost]& costs) nogil
    string c_router_log_lines "davinci::machine::math::router_log_lines" (
        const CRouter& router) nogil

cdef extern from "machine/column_ops.hpp" namespace "davinci::machine::math":
    CRouter* c_active_router "davinci::machine::math::active_router"() nogil
    CRouter* c_set_active_router "davinci::machine::math::set_active_router"(CRouter* router) nogil

cdef extern from "machine/npu.hpp" namespace "davinci::machine::npu":
    cdef cppclass CNpuRuntimeStatus "davinci::machine::npu::RuntimeStatus":
        pass
    vector[CNpuRuntimeStatus] c_npu_detect "davinci::machine::npu::detect" (
        const CMachineProfile& profile, const vector[string]& search_path) nogil
    string c_npu_json "davinci::machine::npu::to_json" (
        const vector[CNpuRuntimeStatus]& runtimes) nogil
    cppbool c_npu_fp16_exact "davinci::machine::npu::window_sum_exact_fp16" (
        const int64_t* grid, const CWindowSpec& spec) nogil
    cppbool c_npu_int8_exact "davinci::machine::npu::window_sum_exact_int8" (
        const int64_t* grid, const CWindowSpec& spec) nogil

cdef extern from "machine/forms.hpp" namespace "davinci::machine":
    cdef cppclass CLaneCalibration "davinci::machine::LaneCalibration":
        pass
    cdef cppclass CFormRegistry "davinci::machine::FormRegistry":
        string to_json() const
    CLaneCalibration c_calibrate_lane "davinci::machine::calibrate_lane" (
        int threads, double scale, cppbool allow_cpu_device) nogil
    CFormRegistry c_build_forms "davinci::machine::build_forms" (
        const CResourceBudget& budget, const CRouter& router,
        const CLaneCalibration& lane) nogil
    string c_lane_json "davinci::machine::to_json" (
        const CLaneCalibration& lane) nogil

cdef extern from "bridge/distance.hpp" namespace "davinci::bridge":
    cdef cppclass CPairColumns "davinci::bridge::PairColumns":
        void* release()
        int64_t rows()
        cppbool is_wide()

    void region_distance_pairs(CPolygonSet& subject, CPolygonSet* intruder,
                               CCompareOp op, const CCheckOptions& options,
                               cppbool wide_output,
                               CPairColumns& out,
                               const vector[int64_t]* subject_nets,
                               const vector[int64_t]* intruder_nets) except + nogil

    vector[int64_t] polygon_labels_from_rings(
        CPolygonSet& region, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        const int64_t* ring_labels) except + nogil

    void edge_set_distance_pairs(CEdgeSet& edges, CCompareOp op,
                                 const CCheckOptions& options,
                                 cppbool wide_output,
                                 CPairColumns& out) except + nogil

    void edge_sets_two_layer_pairs(CEdgeSet& subject, CEdgeSet& partner,
                                   CCompareOp op,
                                   const CCheckOptions& options,
                                   cppbool wide_output,
                                   CPairColumns& out) except + nogil

    cdef cppclass CKernelEdges "davinci::bridge::KernelEdges":
        int64_t count
        cppbool wide
        vector[int32_t] narrow_rows
        vector[int64_t] wide_rows
        vector[int32_t] polygon_ids

    void collect_kernel_edges(CPolygonSet& region,
                              CKernelEdges& out) except + nogil

cdef extern from "bridge/edge_clip.hpp" namespace "davinci::bridge":
    cdef enum CEdgeClipKeep "davinci::bridge::EdgeClipKeep":
        pass

    unique_ptr[CEdgeSet] clip_edges_to_region(CEdgeSet& edges,
                                              CPolygonSet& region,
                                              CEdgeClipKeep keep) except + nogil
    vector[uint64_t] edge_clip_stats "davinci::bridge::edge_clip_stats"(cppbool reset) except +

cdef extern from "bridge/edge_meet.hpp" namespace "davinci::bridge":
    unique_ptr[CEdgeSet] edges_meeting(CEdgeSet& subject, CEdgeSet& argument,
                                       cppbool keep_meeting) except + nogil
    unique_ptr[CEdgeSet] edges_meeting_region(CEdgeSet& subject,
                                              CPolygonSet& region,
                                              cppbool keep_meeting) except + nogil
    cdef enum CEdgeCover "davinci::bridge::EdgeCover":
        pass

    unique_ptr[CEdgeSet] edges_by_cover(CEdgeSet& subject, CEdgeSet& argument,
                                        CEdgeCover relation,
                                        cppbool keep_related) except + nogil

cdef extern from "bridge/edge_lines.hpp" namespace "davinci::bridge":
    size_t kMergeCheckBudgetBytes
    unique_ptr[CEdgeSet] merged_edge_set(CEdgeSet& edges,
                                         size_t check_budget_bytes) except + nogil

cdef extern from "bridge/edge_length.hpp" namespace "davinci::bridge":
    cdef cppclass CLengthWindow "davinci::bridge::LengthWindow":
        cppbool has_lo
        int64_t lo
        cppbool has_hi
        int64_t hi
        cppbool hi_inclusive
        cppbool negate
        cppbool points_live

    cppbool edge_rows_by_length(CEdgeSet& s, const CLengthWindow& window,
                                vector[int64_t]& rows) except + nogil

cdef extern from "bridge/window_area.hpp" namespace "davinci::bridge":
    cdef cppclass CWindowGrid "davinci::bridge::WindowGrid":
        int64_t ox
        int64_t oy
        int64_t nx
        int64_t ny
        int64_t sw
        int64_t sh
        int64_t px
        int64_t py

    cppbool window_twice_areas(CPolygonSet& s, const CWindowGrid& grid,
                               vector[int64_t]& twice_area) except + nogil

cdef extern from "bridge/pair_polygons.hpp" namespace "davinci::bridge":
    cppbool c_pair_polygons "davinci::bridge::pair_polygons"(
        const int64_t** cols, size_t count, int64_t e,
        vector[int64_t]& x, vector[int64_t]& y, vector[int64_t]& sizes,
        vector[uint8_t]& keep) except + nogil

cdef extern from "bridge/edge_boolean.hpp" namespace "davinci::bridge":
    cdef enum CEdgeBooleanKeep "davinci::bridge::EdgeBooleanKeep":
        pass

    unique_ptr[CEdgeSet] edge_sets_boolean(CEdgeSet& first, CEdgeSet& second,
                                           CEdgeBooleanKeep keep) except + nogil

cdef extern from "bridge/box_grid.hpp" namespace "davinci::bridge":
    size_t c_box_grid_limit "davinci::bridge::box_grid_limit"()
    size_t c_set_box_grid_limit "davinci::bridge::set_box_grid_limit"(size_t boxes)
    cppbool c_box_grid_wide_index "davinci::bridge::box_grid_wide_index"()
    cppbool c_set_box_grid_wide_index "davinci::bridge::set_box_grid_wide_index"(cppbool on)

cdef extern from "clipper2/clipper.engine.h" namespace "Clipper2Lib":
    cdef cppclass c_sweep_counts "Clipper2Lib::DavinciSweepCounts":
        uint64_t insert_steps
        uint64_t check_violations
        uint64_t maxima_pair_steps
        uint64_t owner_steps
        uint64_t prev_hot_steps
        uint64_t run_steps
    cppbool c_set_fast_sweep "Clipper2Lib::SetDavinciFastSweep"(cppbool enabled)
    cppbool c_set_sweep_checks "Clipper2Lib::SetDavinciSweepChecks"(cppbool enabled)
    cppbool c_set_sweep_counting "Clipper2Lib::SetDavinciSweepCounting"(cppbool enabled)
    c_sweep_counts c_sweep_counts_now "Clipper2Lib::GetDavinciSweepCounts"()

cdef extern from "bridge/exact.hpp" namespace "davinci::bridge":
    cppbool c_source_coverage "davinci::bridge::exact_source_coverage"(
        const int64_t* x, const int64_t* y, const int64_t* sizes, size_t rings,
        vector[int64_t]& out_x, vector[int64_t]& out_y,
        vector[int64_t]& out_sizes, vector[int64_t]& source) except + nogil
    void c_join_at_points "davinci::bridge::exact_join_at_points"(
        const int64_t* x, const int64_t* y, const int64_t* sizes, size_t rings,
        cppbool stitch, vector[int64_t]& out_x, vector[int64_t]& out_y,
        vector[int64_t]& out_sizes) except + nogil
    uint32_t c_set_coalesced_cluster_rings \
        "davinci::bridge::set_coalesced_cluster_rings"(uint32_t rings)
    uint32_t c_set_strip_merge_rings "davinci::bridge::set_strip_merge_rings"(
        uint32_t rings)
    uint64_t c_strip_merges_cut "davinci::bridge::strip_merges_cut_count"()
    uint64_t c_strip_merge_fallbacks \
        "davinci::bridge::strip_merge_fallbacks_count"()
    uint64_t c_strip_merge_fallback_rings \
        "davinci::bridge::strip_merge_fallback_rings_count"()
    cppbool c_set_strip_seam_fault "davinci::bridge::set_strip_seam_fault"(
        cppbool refuse)
    pair[uint32_t, uint32_t] c_set_band_merge_rings \
        "davinci::bridge::set_band_merge_rings"(uint32_t cluster_rings,
                                                uint32_t rings_per_band)
    pair[uint64_t, uint64_t] c_band_merge_counts \
        "davinci::bridge::band_merge_counts"()
    pair[uint64_t, uint64_t] c_merge_passthrough_counts \
        "davinci::bridge::merge_passthrough_counts"()
    cppbool c_set_merge_passthrough \
        "davinci::bridge::set_merge_passthrough"(cppbool enabled)
    uint64_t c_set_large_union_vertex_budget \
        "davinci::bridge::set_large_union_vertex_budget"(uint64_t vertices)
    uint32_t c_set_large_union_threads \
        "davinci::bridge::set_large_union_threads"(uint32_t threads)
    uint64_t c_set_heavy_task_vertex_budget \
        "davinci::bridge::set_heavy_task_vertex_budget"(uint64_t vertices)
    uint32_t c_set_heavy_task_threads \
        "davinci::bridge::set_heavy_task_threads"(uint32_t threads)
    pair[uint64_t, uint64_t] c_stray_hole_counts \
        "davinci::bridge::stray_hole_counts"()
    bint c_set_stray_hole_placement \
        "davinci::bridge::set_stray_hole_placement"(bint offered)
    bint c_set_flat_boolean_answers \
        "davinci::bridge::set_flat_boolean_answers"(bint enabled)
    pair[uint64_t, uint64_t] c_flat_boolean_answer_counts \
        "davinci::bridge::flat_boolean_answer_counts"()
    pair[uint64_t, uint64_t] c_boolean_task_counts \
        "davinci::bridge::boolean_task_counts"()
    pair[uint64_t, uint64_t] c_cluster_team_counts \
        "davinci::bridge::cluster_team_counts"()
    uint64_t c_cluster_cell_pair_tests_count \
        "davinci::bridge::cluster_cell_pair_tests_count"()

cdef extern from "bridge/piece_sort.hpp" namespace "davinci::bridge":
    void c_ring_pairs_sharing_area "davinci::bridge::ring_pairs_sharing_area"(
        const int64_t* ax, const int64_t* ay, const int64_t* a_sizes, size_t a_rings,
        const int64_t* bx, const int64_t* by, const int64_t* b_sizes, size_t b_rings,
        const int64_t* pair_a, const int64_t* pair_b, size_t pairs,
        uint8_t* out) except + nogil
    cppbool c_set_rightward_centre_ray \
        "davinci::bridge::set_rightward_centre_ray"(cppbool rightward)

cdef extern from "bridge/row_unique.hpp" namespace "davinci::bridge":
    size_t c_unique_sorted_rows4 "davinci::bridge::unique_sorted_rows4"(
        const int64_t* rows, size_t n, int64_t* out) except + nogil

cdef extern from "connectivity/net_components.hpp" namespace "davinci::connectivity":
    uint64_t c_prepare_team_regions "davinci::connectivity::prepare_team_regions_count"()

    cdef cppclass CRingSpan "davinci::connectivity::RingSpan":
        const void* x
        const void* y
        cppbool wide
        const int64_t* sizes
        size_t rings
        uint64_t vertices

    cdef cppclass CNetComponentStats "davinci::connectivity::NetComponentStats":
        uint64_t box_candidates
        uint64_t exact_tests
        uint64_t touching_pairs
        uint64_t indexed_rings
        uint64_t index_entries
        uint64_t peak_prepared_bytes
        uint64_t nets
        uint64_t device_joins
        double device_stack_seconds
        double device_join_seconds
        double host_join_seconds
        double prepare_seconds
        double join_seconds
        double unite_seconds

    cdef cppclass CNetLaneOptions "davinci::connectivity::NetLaneOptions":
        int64_t min_rings
        int64_t budget_bytes
        int64_t min_join_rings

    void c_net_components "davinci::connectivity::net_components"(
        const vector[CRingSpan]& layers,
        const vector[pair[uint32_t, uint32_t]]& pairs, int threads,
        int64_t* component, CNetComponentStats& stats,
        const CNetLaneOptions& lane) except + nogil

    uint64_t c_net_indexed_ring_vertices "davinci::connectivity::kIndexedRingVertices"

    cdef cppclass CLayerSummary "davinci::connectivity::LayerSummary":
        uint64_t rings
        uint64_t vertices
        uint64_t banded_edges

    ctypedef cppbool (*CNetAcquire)(void*, uint32_t, CRingSpan*) noexcept
    ctypedef void (*CNetRelease)(void*, uint32_t) noexcept

    cdef cppclass CLayerSource "davinci::connectivity::LayerSource":
        void* ctx
        const CLayerSummary* summaries
        size_t layers
        CNetAcquire acquire
        CNetRelease release

cdef extern from "connectivity/component_totals.hpp" namespace "davinci::connectivity":
    cdef cppclass CComponentRings "davinci::connectivity::ComponentRings":
        const int64_t* x
        const int64_t* y
        const int64_t* sizes
        const int64_t* comp
        size_t rings
        uint64_t vertices
        size_t components
        uint64_t band_vertices
        uint64_t batch_vertices
        const int32_t* x32
        const int32_t* y32
        const uint8_t* take

    int32_t c_component_totals "davinci::connectivity::component_totals_code"(
        const CComponentRings& rings, cppbool perimeter, int threads,
        int64_t* area, int64_t* boundary) except + nogil
    pair[uint64_t, uint64_t] c_component_totals_batches \
        "davinci::connectivity::component_totals_batches"(cppbool reset)
    void c_component_ring_split "davinci::connectivity::component_ring_split"(
        const CComponentRings& rings, int threads, uint8_t* sloped, uint8_t* near) except + nogil
    void c_merged_totals "davinci::connectivity::merged_totals"(
        const CComponentRings& rings, cppbool perimeter, int threads,
        int64_t* area, int64_t* boundary) except + nogil
    pair[uint64_t, uint64_t] c_merged_totals_batches \
        "davinci::connectivity::merged_totals_batches"(cppbool reset)
    void c_merged_totals_strips "davinci::connectivity::merged_totals_strips"(cppbool reset, uint64_t* out)

cdef extern from "omp.h":
    int omp_get_max_threads()
    void omp_set_num_threads(int)
    void omp_set_dynamic(int)

cdef extern from "malloc.h":
    int malloc_trim(size_t pad)

# -- _port_math_router.pxi
cdef extern from "<exception>" namespace "std":
    cdef cppclass _RouterExceptionPtr "std::exception_ptr":
        pass
    _RouterExceptionPtr current_exception() noexcept
    void rethrow_exception(_RouterExceptionPtr) except +

cdef extern from "machine/router_arrays.hpp" namespace "davinci::machine::math":
    cppbool router_allocation_failure(int64_t&, int64_t&, const char*&) noexcept

# -- _port_component_columns.pxi
cdef extern from "connectivity/component_columns.hpp" namespace "davinci::connectivity" nogil:
    cppclass NetCommandColumns "davinci::connectivity::ComponentColumns":
        Result coordinates(StreamColumn, StreamColumn, cppbool, cppbool) except +
        Result sizes(StreamColumn, int64_t, cppbool, cppbool) except +
        CRingSpan layer
    enum class NetMeasureMethod "davinci::connectivity::ComponentMethod":
        Sweep
        Split
        Merge
    cppclass NetMeasureCall "davinci::connectivity::ComponentMeasure":
        void prepare(CRingSpan, StreamColumn, int, NetMeasureMethod, cppbool) except +
        int32_t run(cppbool, int, uint64_t, uint64_t, const uint8_t*) except +
        const char* name() noexcept
        vector[int64_t] area, boundary
        vector[uint8_t] sloped, near
    cppclass NetCommandStack "davinci::connectivity::NetStack":
        void append(CRingSpan) except +
        TypedSpan label(const vector[pair[uint32_t, uint32_t]]&, int,
                        CNetLaneOptions, CNetComponentStats&) except +
        @staticmethod
        TypedSpan label_source(const CLayerSource&, const vector[pair[uint32_t, uint32_t]]&, int,
                               CNetLaneOptions, CNetComponentStats&) except +

# -- _port_edge_rows.pxi
cdef extern from "bridge/edge_rows.hpp" namespace "davinci::bridge" nogil:
    unique_ptr[CEdgeSet] edge_rows_i32 "davinci::bridge::edge_set_from_rows"(
        uint32_t, const int32_t*, size_t, cppbool) except +
    unique_ptr[CEdgeSet] edge_rows_i64 "davinci::bridge::edge_set_from_rows"(
        uint32_t, const int64_t*, size_t, cppbool) except +
    unique_ptr[CEdgeSet] checked_edge_selection "davinci::bridge::select_edge_rows"(
        CEdgeSet&, const int64_t*, size_t) except +

# -- _port_region_build.pxi
cdef extern from "port/stream/region_build.hpp" namespace "davinci::port::region_build" nogil:
    cppclass CRegionHandle "davinci::port::region_build::Region":
        CRegionHandle() noexcept
        CRegionHandle(unique_ptr[CPolygonSet], uint32_t, const CFlatBuildCounts*) except +
        uint32_t layer_key() noexcept
        const CFlatBuildCounts* build_counts() noexcept
        CPolygonSet* get() noexcept
        CPolygonSet& operator*() noexcept
        OwnerToken owner_token() except +

    cppclass CRegionColumns "davinci::port::region_build::Columns":
        const void* x
        const void* y
        const int64_t* sizes
        size_t rings
        size_t vertices
        cppbool narrow

        unique_ptr[CPolygonSet] from_rings(uint32_t, cppbool) except +
        unique_ptr[CPolygonSet] from_spans(uint32_t, cppbool, CFlatBuildCounts&) except +
        cppbool split(uint32_t, cppbool, CPolygonSet&, int32_t, uint64_t, cppbool,
                      unique_ptr[CPolygonSet]&, unique_ptr[CPolygonSet]&, cppbool&) except +

# -- _port_predicate_columns.pxi
cdef extern from "bridge/predicate_columns.hpp" namespace "davinci::bridge" nogil:
    cppclass CPredicateWords "davinci::bridge::PredicateWords":
        void assign(StreamColumn, cppbool) except +
        Result range(Field) noexcept
        Result sizes(int64_t) noexcept
        const int64_t* data() noexcept
        size_t size() noexcept

    cppbool predicate_crosses "davinci::bridge::checked_ring_crosses"(
        const CPredicateWords&, const CPredicateWords&) except +
    void predicate_check_side "davinci::bridge::check_ring_pair_side"(
        const CPredicateWords&, const CPredicateWords&, const CPredicateWords&, cppbool) except +

# -- _kernel.pyx
cdef extern from "hier/index.hpp" namespace "davinci::hier":
    # a shared, read-only placement table (std::shared_ptr; empty = none)
    cdef cppclass CSharedPlacements "davinci::hier::SharedPlacements":
        CSharedPlacements()

    cdef cppclass CRowsView "davinci::hier::RowsView":
        const void* x
        const void* y
        cppbool coords64
        const int64_t* sizes
        const int64_t* cell
        int64_t n

    cdef cppclass CHierarchyView "davinci::hier::HierarchyView":
        int64_t cell_count
        vector[int64_t] tops
        const int64_t* s_parent
        const int64_t* s_child
        const int64_t* s_code
        const int64_t* s_x
        const int64_t* s_y
        int64_t n_sref
        const int64_t* a_parent
        const int64_t* a_child
        const int64_t* a_code
        const int64_t* a_x
        const int64_t* a_y
        const int64_t* a_cols
        const int64_t* a_rows
        const int64_t* a_cx
        const int64_t* a_cy
        const int64_t* a_rx
        const int64_t* a_ry
        int64_t n_aref

cdef extern from "hier/two_layer.hpp" namespace "davinci::hier":
    cdef cppclass CTwoLayerStats "davinci::hier::TwoLayerStats":
        int64_t cells
        int64_t occurrences
        int64_t contexts
        int64_t empty_occurrences
        int64_t own_shapes
        int64_t band_shapes
        int64_t flat_shapes
        int64_t nodes
        int64_t lattices
        int64_t lattice_members
        int64_t lattice_keyed
        int64_t lattice_shared
        int64_t big_rows
        int64_t big_tiles
        int64_t crossing_local
        int64_t crossing_contexts
        int64_t crossing_occurrences
        int64_t twins_local
        int64_t twin_contexts
        int64_t twin_occurrences
        int64_t tie_contexts
        int64_t silent_occurrences
        int64_t held_enclosed
        int64_t held_not
        int64_t near_local
        int64_t space_duplicates
        double t_index
        double t_local
        double t_contexts
        double t_enclosed
        double t_not
        double t_emit
        double t_space

# -- _port_hier_columns.pxi
cdef extern from "hier/command_columns.hpp" namespace "davinci::hier::command" nogil:
    cppclass HColumn "davinci::hier::command::Column":
        void integers(StreamColumn, size_t, cppbool) except +
        void snapshot_words(int64_t) except +
        void boolean_numbers(StreamColumn, cppbool) except +
        void bytes(StreamColumn, cppbool, cppbool, cppbool) except +
        void reals(StreamColumn, cppbool) except +
        vector[double] take_reals(size_t) except +
        cppbool float_integers(StreamColumn, cppbool) except +
        const void* data
        const int64_t* words() noexcept
        cppbool tiles(int64_t, int64_t, int64_t) noexcept

    cppclass HCoordinates "davinci::hier::command::Coordinates":
        vector[int32_t] x32, y32
        vector[int64_t] x64, y64, sizes

    void h_corners "davinci::hier::command::corners"(
        uint32_t, const HColumn&, const HColumn&, cppbool, const HColumn&, size_t, size_t,
        const HColumn&, uint32_t, int64_t, vector[CRingStream]&, vector[int64_t]&) except +
    cppbool h_extend "davinci::hier::command::extend"(
        const HColumn&, const HColumn&, const HColumn&, const HColumn&, cppbool,
        int64_t, int64_t, int64_t, int64_t, int64_t, int, HCoordinates&) except +
    void h_tidy "davinci::hier::command::tidy"(
        const HColumn&, const HColumn&, cppbool, const HColumn&, int64_t,
        cppbool, cppbool, int, HCoordinates&) except +

cdef enum _HierKind:
    _h_exact
    _h_sizes
    _h_int64
    _h_counts
    _h_byte
    _h_real
    _h_mirror

cdef extern from "hier/command_columns.hpp" namespace "davinci::hier::command" nogil:
    CRowsView h_ring_view "davinci::hier::command::ring_view"(
        const HColumn&, const HColumn&, cppbool, const HColumn&, int64_t, int64_t) noexcept
    CHierarchyView h_hierarchy_view "davinci::hier::command::hierarchy_view"(
        int64_t, const HColumn&, int64_t, const int64_t* const*, int64_t, int64_t) except +

# -- _kernel.pyx
cdef extern from "hier/resolve.hpp" namespace "davinci::hier":
    cdef cppclass CResolvePlan64 "davinci::hier::ResolvePlan<int64_t>":
        int64_t n_cells
        int64_t top
        const int64_t* level
        const int64_t* e_parent
        const int64_t* e_child
        int64_t n_edges
        const uint8_t* vq
        const uint8_t* vm
        int64_t n_single
        const int64_t* s_parent
        const int64_t* s_ref_cell
        const int64_t* s_ref_ct
        const int64_t* s_dx
        const int64_t* s_dy
        int64_t n_array
        const int64_t* a_parent
        const int64_t* a_ref_cell
        const int64_t* a_ref_ct
        const int64_t* a_x
        const int64_t* a_y
        const int64_t* a_cols
        const int64_t* a_rows
        const int64_t* a_csx
        const int64_t* a_csy
        const int64_t* a_rsx
        const int64_t* a_rsy

    cdef cppclass CResolveRows64 "davinci::hier::ResolveRows<int64_t>":
        int64_t n
        const int64_t* x
        const int64_t* y
        const int64_t* sizes
        const int64_t* starts
        const int64_t* cell

    cdef cppclass CResolveAnswer64 "davinci::hier::ResolveAnswer<int64_t>":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes
        vector[int64_t] frame
        vector[int64_t] pid

    void c_resolve_rows64 "davinci::hier::resolve_rows<int64_t>"(
        const CResolvePlan64& plan, const CResolveRows64& rows,
        const int64_t* first, const int64_t* second, int64_t n_pairs,
        const int64_t* lattice, int64_t n_lattice, int threads,
        CResolveAnswer64& out) except + nogil

cdef extern from "hier/halo_map.hpp" namespace "davinci::hier":
    cppbool c_halo_map_columns "davinci::hier::halo_map_columns"(
        const CHierarchyView& h, const CRowsView& rows, int64_t top, int64_t halo,
        int threads, CSharedPlacements placements, vector[int64_t]& first,
        vector[int64_t]& second, vector[int64_t]& lattice, cppbool exact) except + nogil
    uint64_t c_exact_contact_segment_tests "davinci::hier::exact_contact_segment_tests"()

cdef extern from "hier/merge_audit.hpp" namespace "davinci::hier":
    CSharedPlacements build_placement_table "davinci::hier::PlacementTable::build"(
        const CHierarchyView& h) except + nogil

    cdef cppclass CHierBox "davinci::hier::Box":
        cppbool empty()
        int64_t x0
        int64_t y0
        int64_t x1
        int64_t y1

    cdef cppclass CHierIndex "davinci::hier::Index":
        pass

    cdef cppclass CMergeAuditStats "davinci::hier::MergeAuditStats":
        int64_t rows
        int64_t degenerate_rows
        int64_t plain_rows
        int64_t non_rect_rows
        int64_t reached_cells
        int64_t flat_rows
        int64_t item_pairs
        int64_t ties
        int64_t lattice_offsets
        int64_t twins
        int64_t crossings
        int64_t dirty_rows
        int64_t dirty_flat_rows
        double t_index
        double t_audit

    cdef cppclass CMergeAudit "davinci::hier::MergeAudit":
        CMergeAudit(const CHierarchyView& h, const CRowsView& rows,
                    int threads, CSharedPlacements placements) except + nogil
        cppbool isolated()
        cppbool refused()
        const vector[uint8_t]& row_dirty()
        const CMergeAuditStats& stats()
        const vector[CHierBox]& row_boxes()
        const vector[uint8_t]& row_kinds()
        const vector[int64_t]& row_area2()
        const vector[uint8_t]& axis_classes()
        const vector[int64_t]& multiplicity()
        CHierBox image_box() except +
        vector[int64_t] polygon_markers(const int64_t* rows, int64_t count, cppbool grid,
                                        int64_t gx, int64_t gy, double lo, double hi,
                                        cppbool negate) except + nogil
        vector[int64_t] polygon_vertex_counts(const int64_t* rows, int64_t count) except + nogil
        const vector[int32_t]& twin_groups()
        shared_ptr[const CHierIndex] index() except + nogil
        cppbool release_index()
        cppbool index_held()
        size_t index_bytes()
        vector[CHierBox] placed_rows_touching(const vector[CHierBox]& queries,
                                              const uint8_t* keep,
                                              int64_t cap) except + nogil

cdef extern from "hier/hier_merge.hpp" namespace "davinci::hier":
    cdef cppclass CHierMergeStats "davinci::hier::HierMergeStats":
        int64_t stored_rows
        int64_t merged_polygons
        int64_t merged_holes
        int64_t carrying_cells
        int64_t reached_cells
        int64_t item_pairs
        int64_t constellations
        int64_t memo_hits
        int64_t lattice_offsets
        int64_t dual_descents
        int64_t ties
        int64_t window_queries
        int64_t window_hits
        int64_t polygon_pairs
        int64_t touching_pairs
        int64_t marked_polygons
        int64_t largest_descent
        int64_t memo_constellations
        int64_t memo_windows
        int64_t memo_window_refs
        int64_t memo_bytes_held
        int64_t path_nodes
        int64_t pair_records
        int64_t hit_records
        int64_t lattice_records
        int64_t content_cells
        int64_t image_items
        int64_t clusters_unioned
        int64_t union_rings
        int64_t hier_shapes
        int64_t top_shapes
        int64_t placed_polygons
        int64_t top_pooled
        double t_merge
        double t_index
        double t_search
        double t_resolve
        double t_union

    # the view's mode, passed as its number (0 clusters, 1 every polygon
    # resident, 2 the top pool)
    ctypedef int CFlatViewMode "davinci::hier::FlatViewMode"

    cdef cppclass CHierMerge "davinci::hier::HierMerge":
        CHierMerge(const CHierarchyView& h, const CRowsView& rows,
                   uint32_t layer_key, int threads,
                   CSharedPlacements placements, int64_t memo_bytes) except + nogil
        const CHierMergeStats& stats()
        const vector[int64_t]& hull_x()
        const vector[int64_t]& hull_y()
        const vector[int64_t]& hull_sizes()
        const vector[int64_t]& hull_cell()
        const vector[int64_t]& hole_x()
        const vector[int64_t]& hole_y()
        const vector[int64_t]& hole_sizes()
        const vector[int64_t]& hole_owner()
        vector[uint8_t] marks() except + nogil
        void flat_view(vector[int64_t]& x, vector[int64_t]& y,
                       vector[int64_t]& sizes,
                       CFlatViewMode mode) except + nogil
        unique_ptr[CPolygonSet] flat_region() except + nogil

cdef extern from "hier/bent_merge.hpp" namespace "davinci::hier":
    cdef cppclass CBentPlacements "davinci::hier::BentPlacements":
        const int64_t* parent
        const int64_t* child
        const double* angle
        const double* magnification
        const uint8_t* mirror
        const int64_t* dx
        const int64_t* dy
        const int64_t* instance
        int64_t count

    cdef cppclass CBentRows "davinci::hier::BentRows":
        const int64_t* x
        const int64_t* y
        const int64_t* sizes
        const int64_t* cell
        int64_t rings

    cdef cppclass CBentMergeStats "davinci::hier::BentMergeStats":
        int64_t cells
        int64_t items
        int64_t passed
        int64_t formed
        int64_t lifted
        int64_t pairs_tested
        int64_t contacts
        int64_t shape_pairs
        int64_t roots
        int64_t candidates
        int64_t edge_pairs
        int64_t edge_visits

    void c_bent_merge "davinci::hier::bent_merge"(
        const CBentRows& rows, const CBentPlacements& placements, int64_t cell_count, uint32_t layer_key,
        CRingStream& out, vector[int64_t]& out_cell, CBentMergeStats& stats) except + nogil

cdef extern from "hier/image_relation.hpp" namespace "davinci::hier":
    cdef cppclass CEdgeGrid "davinci::hier::EdgeGrid":
        CEdgeGrid(const CRowsView& rings, int threads, cppbool wound,
                  cppbool union_of_rings) except + nogil
        cppbool union_form()
    cdef cppclass CRowQueries "davinci::hier::RowQueries":
        const int64_t* off
        const int64_t* boxes
    vector[uint8_t] relate_images(const CHierIndex& index, const uint8_t* keep,
                                  const CEdgeGrid& region, int threads,
                                  cppbool closed,
                                  const CRowQueries* queries,
                                  cppbool contexts) except + nogil
    cppbool c_set_image_contexts "davinci::hier::set_image_contexts"(cppbool on)
    void c_image_context_counts "davinci::hier::image_context_counts"(int64_t* out)

cdef extern from "api/relation_lane.hpp" namespace "davinci::api":
    unique_ptr[CPolygonSet] c_interacting_on_device "davinci::api::interacting_on_device"(
        CPolygonSet& mine, CPolygonSet& other, int64_t min_count, int64_t max_count, cppbool negate,
        int64_t lane_budget, int64_t lane_min_rings, int64_t lane_min_join_rings, int threads) except +

cdef extern from "filtering/polygon_relation.hpp" namespace "davinci::filtering":
    cppbool c_set_streamed_interacting "davinci::filtering::set_streamed_interacting"(cppbool on)
    int64_t c_streamed_interacting_count "davinci::filtering::streamed_interacting_count"()
    int64_t c_streamed_interacting_abandoned "davinci::filtering::streamed_interacting_abandoned_count"()

# -- _port_hier_operand.pxi
cdef extern from "hier/operand.hpp" nogil:
    cppclass HTwoLayerPass "davinci::hier::operand::TwoLayerPass":
        int64_t reach() noexcept
        cppbool exact() noexcept
        CTwoLayerStats stats() except +
        void distance(cppbool, cppbool, double, CMetric, double, CZeroDistance, cppbool, cppbool,
                      int64_t, int64_t, int64_t, int64_t, unsigned int, cppbool,
                      pair[vector[int64_t], vector[int64_t]]&) except +
        void subtract(CRingStream&) except +
        int64_t not_rows() except +

    shared_ptr[HTwoLayerPass] h_open_pass "std::make_shared<davinci::hier::operand::TwoLayerPass>"(
        const CHierarchyView&, const CRowsView&, const CRowsView&, int64_t, cppbool, int,
        cppbool, cppbool, cppbool) except +

# -- _kernel.pyx
cdef extern from "hier/lift_clip.hpp" namespace "davinci::hier":
    cdef cppclass CLiftAnswer "davinci::hier::LiftAnswer":
        CRingStream and_rings
        CRingStream not_rings
        vector[int64_t] and_cell
        vector[int64_t] not_cell

    void c_lift_clip "davinci::hier::lift_clip"(
        const CHierarchyView& h, const CRowsView& subject, const CRowsView& intruder,
        int64_t top, cppbool want_and, cppbool want_not, uint32_t layer_key, int threads,
        CSharedPlacements placements, CLiftAnswer& out) except + nogil

# -- _port_audit.pxi
cdef extern from "port/stream/result_column.hpp" namespace "davinci::port::stream" nogil:
    TypedSpan take_result[T](vector[T]&) except +

cdef extern from "hier/audit_columns.hpp" namespace "davinci::hier::audit" nogil:
    cppclass AuditInputs "davinci::hier::audit::Inputs":
        vector[CheckedView] pins
        void take(HColumn&) except +
    shared_ptr[CMergeAudit] open_audit "davinci::hier::audit::open"(
        AuditInputs&, const CHierarchyView&, const CRowsView&, int, CSharedPlacements) except +
    enum class AuditField "davinci::hier::audit::Field":
        Dirty
        Boxes
        Kinds
        Area2
        Axes
        Multiplicity
        Twins
    TypedSpan audit_column "davinci::hier::audit::column"(const shared_ptr[CMergeAudit]&, AuditField) except +
    TypedSpan narrow_coordinates(vector[int64_t]&, cppbool&) except +

cdef extern from "hier/audit_columns.hpp" namespace "davinci::hier::audit" nogil:
    TypedSpan take_boxes(vector[CHierBox]&) except +
    cppclass AuditQueries "davinci::hier::audit::Queries":
        void prepare(const CMergeAudit&, P8Column, P8Column) except +
        vector[uint8_t] relate(CMergeAudit&, const CEdgeGrid&, const uint8_t*, int, cppbool, cppbool) except +
        shared_ptr[P8Buffer] ordered(const vector[uint8_t]&) except +

cdef extern from "port/p8/columns.hpp" namespace "davinci::port::p8":
    int audit_i64 "davinci::port::p8::I64"

# -- _kernel.pyx
cdef extern from "bridge/strange.hpp" namespace "davinci::bridge":
    cdef cppclass CStrangePolygons "davinci::bridge::StrangePolygons":
        CRingStream rings
        vector[int64_t] variants
    CStrangePolygons c_strange_polygon_check "davinci::bridge::strange_polygon_check"(
        const int64_t* x, const int64_t* y, const int64_t* sizes,
        size_t count, const int64_t* variants) except + nogil
    vector[uint64_t] c_strange_polygon_stats "davinci::bridge::strange_polygon_stats"(
        cppbool reset) except +

cdef extern from "checks/rect_filter.hpp" namespace "davinci::checks":
    cdef cppclass CRectColumns "davinci::checks::RectColumns":
        const int64_t* x1
        const int64_t* y1
        const int64_t* x2
        const int64_t* y2
    vector[uint8_t] c_rect_keep "davinci::checks::rect_keep_columns" (
        CRectColumns first, int64_t markers, CRectColumns wide, int64_t edges,
        const int64_t* owner, const int64_t* layer, unsigned int modes,
        const int64_t* rows, const int64_t* edge_frames,
        const int64_t* marker_frames) except + nogil

# -- _port_owner.pxi
cdef extern from "<numeric>" nogil:
    uint64_t _sum_sizes "std::accumulate"(const uint32_t*, const uint32_t*, uint64_t)

# -- _port_stream.pxi
cdef extern from "port/stream/admission.hpp" namespace "davinci::port::stream" nogil:
    cppclass StridedColumn:
        const unsigned char* data
        ptrdiff_t stride
        int64_t count

    cppclass SizeColumn:
        const int64_t* data
        int64_t count

    enum class Field:
        x
        y
        sizes

    enum class Failure:
        none
        coordinate
        negative_size
        large_size
        total

    cppclass Result:
        Failure failure
        Field field
        uint64_t low
        uint64_t high

    Result check_range(StridedColumn, Field, cppbool, cppbool)
    Result check_sizes(SizeColumn, int64_t)
    cppbool tiles(SizeColumn, int64_t, int64_t)
    void mirror_flags(StridedColumn, int, cppbool, cppbool, uint8_t*)

# -- _port_stream_columns.pxi
cdef extern from "port/stream/columns.hpp" namespace "davinci::port::stream" nogil:
    cppclass StreamColumn:
        const unsigned char* data
        int64_t count
        ptrdiff_t stride
        size_t width
        cppbool is_unsigned
        cppbool swapped
        cppbool writable
        Result range(Field) noexcept
        void copy_to(size_t, void*) noexcept

    cppclass StreamBuffer:
        void assign(StreamColumn, size_t) except +
        const void* data() noexcept
        Result sizes(int64_t, int64_t) noexcept

    void stream_fill64 "davinci::port::stream::fill64"(vector[int64_t]&, StreamColumn) except +
    void stream_copy64 "davinci::port::stream::copy64"(const vector[int64_t]&, int64_t*) noexcept
    void stream_release64 "davinci::port::stream::release64"(vector[int64_t]&) noexcept

# -- _port_numeric_props.pxi
cdef extern from "port/p8/numeric_props.hpp" namespace "davinci::port::p8":
    cdef cppclass CPropertyStore "davinci::port::p8::NumericProps":
        CPropertyStore() except +
        vector[vector[double]] numbers
        vector[vector[string]] text
        vector[vector[uint8_t]] present
        void reset(int64_t) except +
        bint empty()
        bint has_text()
        bint columns_exportable() except +
        bint first_named_column_is_text() except +
        bint textual(size_t) except +
        int64_t find(const string&) except +
        vector[string] keys() except +
        vector[pair[string, size_t]] items() except +
        void release_names()
        size_t ensure(const string&) except +
        void reserve_slot() except +
        size_t append_slot() except +
        void replace(size_t, vector[double]&, vector[string]&, vector[uint8_t]&, cppbool) except +
        void drop(const string&) except +
        void erase_slot(size_t) except +
        void check_borrowed_columns(vector[uint8_t]&, size_t) except +
        void export_numbers(size_t, double*, size_t) except +
        void copy_to(CPropertyStore&) except +
        void gather(P8Column, cppbool, CPropertyStore&) except +
        bint concatenate(const CPropertyStore&, CPropertyStore&, string&) except +
        void concat_column(int64_t, const CPropertyStore&, int64_t, CPropertyStore&, size_t, cppbool) except +
        void validate_groups(const int64_t*, size_t, int64_t) except +
        void group_max(const int64_t*, size_t, int64_t, CPropertyStore&) except +
        void reduce_column(size_t, const int64_t*, CPropertyStore&, size_t) except +

    void prepare_numbers(const double*, const uint8_t*, size_t, vector[double]&) except +
    void broadcast_number(double, const uint8_t*, size_t, vector[double]&) except +

cdef extern from "port/p8/numeric_props_python.hpp" namespace "davinci::port::p8":
    void encode_property(object, cppbool, cppbool, const uint8_t*, size_t,
                         vector[string]&, vector[uint8_t]&) except +
    void import_property_words(object, size_t, vector[string]&, vector[uint8_t]&) except +
    void export_property_text(const CPropertyStore&, size_t, object, cppbool) except +
    object export_properties(const CPropertyStore&, int, object, object, object) except +
    void reduce_keyed_numbers(const CPropertyStore&, dict, object, const int64_t*, size_t,
                              CPropertyStore&, size_t) except +

cdef enum:
    PROPERTY_KINDS = 0
    PROPERTY_COLUMNS = 1
    PROPERTY_LISTS = 2

# -- _native_payloads.pxi
cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass CP4Coord "davinci::port::p5::ColumnView":
        CP4Coord()
        CP4Coord(const int32_t*, size_t)
        CP4Coord(const int64_t*, size_t)
        size_t size()

cdef extern from "port/p4/pair_rows.hpp" namespace "davinci::port::p4":
    cdef cppclass CP4PairView "davinci::port::p4::PairView":
        CP4Coord columns[8]
        vector[int64_t] packed() except + nogil

# -- _port_p4_pair_rows.pxi
cdef extern from "port/p4/pair_payload.hpp" namespace "davinci::port::p4":
    cdef cppclass CP4PairPayload "davinci::port::p4::PairPayload":
        CP4PairView view()
        void export_column(size_t, int32_t*)
        void export_column(size_t, int64_t*)
        const vector[vector[int64_t]]* wide_columns(vector[vector[int64_t]]&) except + nogil
        void adopt(CP4PairColumns&, vector[uint8_t]&) except +
        const void* packed_data() const
        void import_column(size_t, CP4Coord, size_t, cppbool) except +
        void import_symmetry(const uint8_t*, size_t, size_t) except +
        cppbool has_symmetric() const
        const uint8_t* symmetry_data() const
        void export_symmetry(uint8_t*) noexcept nogil
        void copy_from(const CP4PairPayload&) except +
        void join(const CP4PairPayload&, const CP4PairPayload&) except + nogil

# -- _port_geom.pxi
cdef extern from "port/geom/geometry_columns.hpp" namespace "davinci::port::geom" nogil:
    cppbool fits_i32(const int64_t*, size_t) noexcept
    void copy_i32(const int64_t*, size_t, int32_t*) noexcept
    cppbool copy_u32(const int64_t*, size_t, uint32_t*) noexcept
    void copy_bytes(const int64_t*, size_t, uint8_t*, cppbool) noexcept
    cppbool indices_below(const uint32_t*, size_t, int64_t) noexcept
    void mark_rows(const int64_t*, size_t, vector[uint8_t]&) except +
    cdef cppclass FrameLengths:
        size_t vertices, rings
    FrameLengths frame_lengths(const vector[CRingStream]&) noexcept
    void gather_frames(vector[CRingStream]&, const vector[int64_t]&, int64_t*, int64_t*, int64_t*, int64_t*) noexcept
    void import_boxes(const int64_t*, size_t, vector[CHierBox]&) except +
    void export_boxes(const vector[CHierBox]&, int64_t*) noexcept
    shared_ptr[P8Buffer] gather_column(const int64_t*, int64_t, const int64_t*, int64_t) except +
    shared_ptr[P8Buffer] query_flags(const vector[uint8_t]&, const P8Buffer&) except +
    void point_windows(int64_t*, int64_t*, size_t) noexcept
    int64_t implicit_count(const int64_t*, size_t) except +
    void implicit_positions(const int64_t*, size_t, const int64_t*, size_t, const int64_t*, size_t, int64_t*) except +
    void copy_strided[In, Out](const In*, ptrdiff_t, size_t, vector[Out]&) except +

cdef extern from "<algorithm>" namespace "std":
    void fill_n(uint32_t*, size_t, uint32_t) noexcept

# -- _port_p1.pxi
cdef extern from "<span>" nogil:
    cppclass P1RealSpan "std::span<const double>":
        P1RealSpan() noexcept
        P1RealSpan(const double*, size_t) noexcept
    cppclass P1WordSpan "std::span<const int64_t>":
        P1WordSpan() noexcept
        P1WordSpan(const int64_t*, size_t) noexcept

cdef extern from "port/p1/generators.hpp" namespace "davinci::port::p1":
    cdef cppclass P1TableView "davinci::port::p1::TableView":
        pass
    cdef cppclass P1InputTable "davinci::port::p1::InputTable":
        P1TableView columns() noexcept nogil
        void resize(size_t) except +
        void set(size_t, StreamColumn, const CheckedView*) except + nogil
        void zeros(size_t) except +
    TypedSpan p1_result_column "davinci::port::p1::result_column"(vector[int64_t]&, int) except + nogil
    vector[TypedSpan] p1_result_columns "davinci::port::p1::result_columns"(
        vector[vector[int64_t]]&, int, int) except + nogil
    unique_ptr[CPolygonSet] p1_region "davinci::port::p1::region"(
        uint32_t, P1TableView, cppbool, cppbool, cppbool) except + nogil
    TypedSpan p1_vertices "davinci::port::p1::vertices"(P1TableView, cppbool) except + nogil
    vector[vector[int64_t]] p1_stored_columns "davinci::port::p1::stored_columns"(
        P1InputTable&, cppbool) except + nogil
    cppbool p1_isolated "davinci::port::p1::isolated"(
        const CRingSpan*, const CRingSpan&, P1WordSpan, P1WordSpan, P1WordSpan, int) except + nogil
    cdef cppclass P1IsolatedStream "davinci::port::p1::IsolatedStream":
        void coordinate(StreamColumn, cppbool, cppbool) except + nogil
        CRingSpan finish(StreamColumn) except + nogil
    cdef cppclass P1VariantSelection "davinci::port::p1::VariantSelection":
        vector[uint8_t] orthogonal, quarter
        vector[int64_t] nonorthogonal
        vector[double] a, b, c, d
    P1VariantSelection p1_variant_selection "davinci::port::p1::variant_selection"(
        const vector[double]&, const vector[double]&, const vector[int64_t]&) except + nogil
    vector[vector[int64_t]] p1_rings "davinci::port::p1::generate_rings"(
        P1InputTable&, int, const vector[int64_t]&,
        const vector[double]&) except + nogil
    vector[vector[int64_t]] p1_edges "davinci::port::p1::generate_edges"(
        P1InputTable&, int, const vector[int64_t]&,
        const vector[double]&) except + nogil
    vector[vector[int64_t]] p1_pairs "davinci::port::p1::pairs"(
        P1TableView, const vector[int64_t]&, int) except + nogil
    vector[vector[int64_t]] p1_gather "davinci::port::p1::gather"(
        P1TableView, const vector[int64_t]&) except + nogil
    vector[int64_t] p1_parity "davinci::port::p1::parity"(
        const CHierarchyView&, const vector[int64_t]&) except + nogil
    cppbool p1_regular "davinci::port::p1::regular"(
        P1RealSpan, P1RealSpan) except + nogil
    cppbool p1_unmagnified "davinci::port::p1::unmagnified"(P1RealSpan) except + nogil
    cppbool p1_quarter_turns "davinci::port::p1::quarter_turns"(P1RealSpan) except + nogil
    cppbool p1_any_mirrored "davinci::port::p1::any_mirrored"(P1WordSpan) except + nogil
    cppbool p1_simple_rings "davinci::port::p1::simple_rings"(
        P1TableView) except + nogil
    vector[vector[int64_t]] p1_corner_frames "davinci::port::p1::corner_frames"(
        uint32_t, P1TableView, const vector[int64_t]&,
        const vector[int64_t]&, const vector[double]&) except + nogil
    int64_t p1_corner_frame_tidy_call_count "davinci::port::p1::corner_frame_tidy_call_count"() nogil
    vector[vector[int64_t]] p1_generator_frames "davinci::port::p1::generator_frames"(
        uint32_t, P1TableView, const vector[int64_t]&,
        const vector[int64_t]&, int, const vector[int64_t]&) except + nogil
    cppbool p1_generator_commutes "davinci::port::p1::generator_commutes"(
        P1TableView, const vector[double]&,
        const vector[double]&, int, const vector[int64_t]&,
        const vector[double]&) except + nogil
    vector[vector[int64_t]] p1_select "davinci::port::p1::select"(
        P1TableView, const vector[int64_t]&) except + nogil
    vector[vector[int64_t]] p1_metadata "davinci::port::p1::metadata"(
        const vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p1_curved "davinci::port::p1::curved"(
        CPolygonSet&, uint32_t, int, const vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p1_curved_columns "davinci::port::p1::curved_columns"(
        uint32_t, P1TableView, int, const vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p1_hulls "davinci::port::p1::hulls"(
        CPolygonSet&) except + nogil

cdef extern from "port/p1/generators.hpp" namespace "davinci::port::p1":
    int64_t p1_extend_edge_count "davinci::port::p1::extend_edge_count"(cppbool, cppbool) nogil

# -- _port_p2.pxi
cdef extern from "port/p2/owned_column.hpp" namespace "davinci::port::p2" nogil:
    TypedSpan p2_allocate_ids "davinci::port::p2::allocate_column<uint32_t>"(size_t, uint32_t*&) except +
    TypedSpan p2_allocate_words "davinci::port::p2::allocate_column<int64_t>"(size_t, int64_t*&) except +
    TypedSpan p2_take_column "davinci::port::p2::take_column"[T](vector[T]&, bint readonly) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    vector[p2_string] p2_split_contract "davinci::port::p2::split_contract"(
        const p2_string&, const p2_string&) except +
    unique_ptr[CPolygonSet] p2_polygons "davinci::port::p2::polygons"(
        CPolygonSet&, CPolygonSet&, const p2_string&, int64_t, int64_t) except +
    unique_ptr[CEdgeSet] p2_edges "davinci::port::p2::edges"(
        CEdgeSet&, CEdgeSet&, const p2_string&) except +
    unique_ptr[CPolygonSet] p2_merge "davinci::port::p2::merge"(
        CPolygonSet&, int64_t) except +
    vector[int64_t] p2_identity "davinci::port::p2::identity"(
        CPolygonSet&, CPolygonSet&, cppbool) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_polygon_edges "davinci::port::p2::polygon_edge_relation"(
        CPolygonSet&, CEdgeSet&, const p2_string&, int64_t, int64_t) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    cdef cppclass p2_groups "davinci::port::p2::ContributorGroups":
        vector[int64_t] start
        vector[int32_t] rows

cdef extern from "port/p2/row_columns.hpp" namespace "davinci::port::p2" nogil:
    cdef cppclass P2RowSpan "davinci::port::p2::RowSpan":
        P2RowSpan() noexcept
        P2RowSpan(const int64_t*, size_t) noexcept
        const int64_t* data() noexcept
        size_t size() noexcept
    bint p2_join_indices "davinci::port::p2::join_indices"(
        P2RowSpan, P2RowSpan, int64_t*) noexcept
    void p2_check_windows "davinci::port::p2::check_windows"(P2RowSpan, P2RowSpan, int64_t) except +
    void p2_edge_columns "davinci::port::p2::edge_columns"(
        P2RowSpan, P2RowSpan, P2RowSpan, P2RowSpan, int64_t*) noexcept
    void p2_compose_rows "davinci::port::p2::compose_rows"(P2RowSpan, P2RowSpan, int64_t*) except +
    void p2_join_column "davinci::port::p2::join_column"(P2RowSpan, P2RowSpan, bint, int64_t*) noexcept
    void p2_pack_edges "davinci::port::p2::pack_edges"(
        const int64_t*, P2RowSpan, int64_t, int64_t*, int64_t*, int64_t*, int64_t*) except +
    void p2_unpack_edges "davinci::port::p2::unpack_edges"(P2RowSpan, P2RowSpan, int64_t, int64_t*) except +
    cdef cppclass P2RingWindow "davinci::port::p2::RingWindow":
        pass
    int64_t p2_window_offsets "davinci::port::p2::window_offsets"(
        P2RowSpan, P2RowSpan, int64_t, vector[P2RingWindow]&) except +
    void p2_gather_windows "davinci::port::p2::gather_windows"(
        P2RowSpan, P2RowSpan, const vector[P2RingWindow]&, int64_t*, int64_t*) noexcept
    vector[int64_t] p2_membership "davinci::port::p2::membership_positions"(P2RowSpan, P2RowSpan, bint) except +
    vector[int64_t] p2_first_members "davinci::port::p2::first_members"(
        const vector[int64_t]&, const vector[int32_t]&) except +
    void p2_region_columns "davinci::port::p2::region_columns"(P2RowSpan, uint32_t, int64_t*, uint32_t*) except +

cdef extern from "port/p8/columns.hpp" namespace "davinci::port::p8" nogil:
    void p2_sequence "davinci::port::p8::sequence"(int64_t*, int64_t) noexcept

cdef extern from "port/p2/reduction.hpp" namespace "davinci::port::p2" nogil:
    cppclass P2GroupCounts "davinci::port::p2::GroupCounts":
        uint64_t operator[](size_t) noexcept
    P2GroupCounts p2_group_counts "davinci::port::p2::merge_group_work"(cppbool) except +
    uint64_t p2_walk_count "davinci::port::p2::contributor_walks"(cppbool) noexcept
    unique_ptr[CPolygonSet] p2_merge_groups "davinci::port::p2::merge_groups"(CPolygonSet&, p2_groups&) except +
    p2_groups p2_walk "davinci::port::p2::walk_contributors"(CPolygonSet&, CPolygonSet&, cppbool) except +
    void export_group_rows(const p2_groups&, int32_t*) noexcept
    void export_property_numbers(P8Column, double*) except +
    void p2_reduce_store "davinci::port::p2::reduce_properties"(
        const CPropertyStore&, const p2_groups&, CPropertyStore&) except +
    void p2_reduce_slot "davinci::port::p2::reduce_property"(
        const CPropertyStore&, size_t, cppbool, const p2_groups&, CPropertyStore&, size_t) except +
    vector[int64_t] ring_hole_counts(P2RowSpan, P2RowSpan, P2RowSpan) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_raw_sized "davinci::port::p2::raw_sized"(
        CPolygonSet&, int64_t, int64_t, int32_t) except +
    unique_ptr[CPolygonSet] p2_raw_holes "davinci::port::p2::raw_holes"(CPolygonSet&) except +
    int64_t p2_raw_sized_frame_answer_count "davinci::port::p2::raw_sized_frame_answer_count"()
    pair[int64_t, int64_t] p2_coverage_work "davinci::port::p2::coverage_work"()
    int64_t p2_source_boolean_calls "davinci::port::p2::source_boolean_engine_call_count"()

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CEdgeSet] p2_edge_relation "davinci::port::p2::edge_relation"(
        CEdgeSet&, CEdgeSet&, const p2_string&, int64_t, int64_t) except +
    unique_ptr[CEdgeSet] p2_edge_relation "davinci::port::p2::edge_relation"(
        CEdgeSet&, CPolygonSet&, const p2_string&, int64_t, int64_t) except +

cdef extern from "port/ring_measures.hpp" namespace "davinci::port" nogil:
    int64_t ring_hole_loop_work "davinci::port::hole_loop_work"()

# -- _port_p2_expression.pxi
cdef extern from "port/p2/expression.hpp" namespace "davinci::port::p2" nogil:
    cppclass P2ExpressionNode "davinci::port::p2::ExpressionNode":
        p2_string op
        p2_string text
        double number
        int64_t column
        vector[int64_t] inputs
    cppclass P2ExpressionColumn "davinci::port::p2::ExpressionColumn":
        P2ExpressionColumn() except +
    cppclass P2ExpressionProgram "davinci::port::p2::ExpressionProgram":
        vector[P2ExpressionColumn] columns
        void property(const CPropertyStore&, size_t) except +
        void properties(const CPropertyStore&) except +
        void argument(size_t, P2ExpressionColumn*) except +
        int64_t reference(int64_t) except +
        int64_t lower(P2ExpressionNode&) except +
        vector[int64_t] run(CPolygonSet&, int64_t, cppbool) except +
        pair[vector[int64_t], vector[int64_t]] partition(CPolygonSet&, int64_t) except +
    void p2_variable_numbers "davinci::port::p2::variable_numbers"(
        P2ExpressionColumn&, P8Column, size_t, cppbool) except +
    size_t p2_variable_unicode "davinci::port::p2::variable_unicode"(
        P2ExpressionColumn&, const char*, ptrdiff_t, size_t, size_t, cppbool) except +
    void p2_image_columns "davinci::port::p2::image_columns"(
        vector[P2ExpressionColumn]&, size_t, P3RowView) except +
    pair[int64_t, int64_t] p2_expression_work "davinci::port::p2::expression_work"()

cdef extern from "port/p2/expression_input.hpp":
    void p2_variable_objects "davinci::port::p2::variable_objects"(
        P2ExpressionColumn&, object, object, object, size_t, cppbool, cppbool) except +

# -- _port_p2.pxi
cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_sized "davinci::port::p2::sized"(
        CPolygonSet&, int64_t, int64_t, int32_t) except +

# -- _port_p2_frames.pxi
cdef extern from "port/p2/frame_sizing.hpp" namespace "davinci::port::p2" nogil:
    cppclass P2FrameSizing "davinci::port::p2::FrameSizing":
        vector[CRingStream] answers
        vector[int64_t] frames
        uint64_t fallbacks_before, fallen_rings_before
        int32_t refusal
    cppclass P2FrameStream "davinci::port::p2::FrameStream":
        TypedSpan x, y, sizes, frames
    P2FrameSizing p2_size_frames "davinci::port::p2::sized_per_frame"(
        uint32_t, StreamColumn, StreamColumn, StreamColumn, StreamColumn, cppbool,
        int64_t, int64_t, int32_t) except +
    P2FrameStream p2_gather_frames "davinci::port::p2::gather_sized_frames"(
        vector[CRingStream]&, const vector[int64_t]&, cppbool) except +

# -- _port_p2.pxi
cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_source_boolean "davinci::port::p2::source_boolean"(
        CPolygonSet&, CPolygonSet&, const p2_string&, cppbool) except +
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] p2_source_andnot "davinci::port::p2::source_andnot"(
        CPolygonSet&, CPolygonSet&) except +
    vector[int64_t] p2_edge_windows "davinci::port::p2::edge_windows"(CEdgeSet&) except +

cdef extern from "port/p2/row_projection.hpp" namespace "davinci::port::p2" nogil:
    cppclass P2PlacementColumns "davinci::port::p2::PlacementColumns":
        TypedSpan x, y, starts, sizes, owners
    P2PlacementColumns p2_pack_placement "davinci::port::p2::pack_placement_edges"(
        const int64_t*, P2RowSpan, int64_t) except +
    cppclass P2WindowColumns "davinci::port::p2::WindowColumns":
        TypedSpan x, y, sizes
    P2WindowColumns p2_packed_windows "davinci::port::p2::packed_windows"(
        P2RowSpan, P2RowSpan, P2RowSpan, P2RowSpan) except +
    P2WindowColumns p2_narrow_windows "davinci::port::p2::packed_narrow_windows"(
        const int32_t*, const int32_t*, size_t, P2RowSpan, P2RowSpan) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    vector[int64_t] p2_selected_rows "davinci::port::p2::selected_rows"(
        CPolygonSet&, CPolygonSet&) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CEdgeSet] p2_clip "davinci::port::p2::clip"(
        CEdgeSet&, CPolygonSet&, const p2_string&) except +
    unique_ptr[CEdgeSet] p2_clip_material "davinci::port::p2::clip"(
        CEdgeSet&, CPolygonSet&, const p2_string&, CPolygonSet*) except +

cdef extern from "bridge/edge_clip.hpp" namespace "davinci::bridge" nogil:
    cdef cppclass CPreparedEdgeClip "davinci::bridge::PreparedEdgeClip":
        unique_ptr[CEdgeSet] run(CPolygonSet&) except +
    cdef cppclass CClipCutters "davinci::bridge::ClipCutters":
        size_t bytes()
    unique_ptr[CClipCutters] p2_clip_cutters "davinci::bridge::clip_cutters"(
        CPolygonSet&, const CRingSpan&) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CEdgeSet] p2_clip_ring_cutters "davinci::port::p2::clip_ring_cutters"(
        CEdgeSet&, const CRingSpan&, const p2_string&, CPolygonSet&) except +
    unique_ptr[CPreparedEdgeClip] p2_prepare_clip_ring_cutters "davinci::port::p2::prepare_clip_ring_cutters"(
        CEdgeSet&, const CRingSpan&, const p2_string&, CPolygonSet&, bint, bint) except +
    unique_ptr[CPreparedEdgeClip] p2_prepare_clip_held_cutters "davinci::port::p2::prepare_clip_held_cutters"(
        CEdgeSet&, const CClipCutters&, const p2_string&, bint) except +

cdef extern from "<algorithm>" nogil:
    const int64_t* p2_min_word "std::min_element"(const int64_t*, const int64_t*) noexcept

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    bint p2_regular_sizing "davinci::port::p2::regular_sizing"(
        const double*, const double*, size_t, bint) noexcept

cdef extern from "port/p8/columns.hpp" namespace "davinci::port::p8" nogil:
    cppclass P2NumericView "davinci::port::p8::Column":
        const void* data
        int64_t size, stride
        int type
    cppclass P2NumericBuffer "davinci::port::p8::Buffer":
        void* data()
    shared_ptr[P2NumericBuffer] p2_convert_numeric "davinci::port::p8::convert"(
        P2NumericView, int, P2NumericView, bint) except +

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    int64_t p2_single_cell "davinci::port::p2::single_cell"(
        const int64_t*, size_t, const int64_t*, size_t, const int64_t*, size_t,
        const int64_t*, const int64_t*, size_t, int64_t) except +

cdef extern from "port/p2/clip_columns.hpp" namespace "davinci::port::p2" nogil:
    void p2_projection_columns "davinci::port::p2::projection_columns"(
        CPolygonSet&, int64_t, CRingStream&, vector[int64_t]&, vector[uint32_t]&) except +
    bint p2_checked_sloped "davinci::port::p2::rows_sloped"(const CRingSpan&, size_t) except +

cdef extern from "bridge/rings.hpp" namespace "davinci::bridge" nogil:
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] p2_original_boolean "davinci::bridge::boolean_original_split"(
        CPolygonSet&, CPolygonSet&, int32_t) except +
    bint p2_has_sloped_edge "davinci::bridge::has_sloped_edge"(CPolygonSet&) except +
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] p2_contour_boolean "davinci::bridge::boolean_contour_split"(
        CPolygonSet&, CPolygonSet&, CPolygonSet&, CPolygonSet&, int32_t) except +

cdef extern from "port/p2/labelled_merge.hpp" namespace "davinci::port::p2" nogil:
    cdef cppclass P2LabelledMerge "davinci::port::p2::LabelledMerge":
        vector[int64_t] x, y, sizes, frame, label
        int32_t refusal

cdef extern from "port/p2/clip_columns.hpp" namespace "davinci::port::p2" nogil:
    P2LabelledMerge p2_labelled_columns "davinci::port::p2::labelled_merge"(
        uint32_t, const CRingSpan&, P2RowSpan, P2RowSpan, P2RowSpan, int, bint) except +
    bint p2_resolved_coord "davinci::port::p2::take_resolved_coordinate"(
        vector[int64_t]&, bint, TypedSpan&) except +

cdef extern from "port/p2/clip_columns.hpp" namespace "davinci::port::p2" nogil:
    cppclass P2Generated "davinci::port::p2::GeneratedColumns":
        TypedSpan x, y, sizes, counts, variants, offsets
    P2Generated p2_finish_labels "davinci::port::p2::finish_labelled_rows"(
        const TypedSpan&, const TypedSpan&, const TypedSpan&, P2RowSpan, const TypedSpan&, bint, int) except +

cdef extern from "api/polygon_set.hpp" namespace "davinci::api" nogil:
    uint64_t p2_merge_normalize_unions "davinci::api::merge_normalize_unions"()
    uint64_t p2_merge_normalize_union_paths "davinci::api::merge_normalize_union_paths"()

# -- _port_p3_columns.pxi
cdef extern from "port/p3/column_owner.hpp" namespace "davinci::port::p3" nogil:
    cppclass P3RowView "davinci::port::p3::RowView":
        P3RowView() noexcept
        size_t size() noexcept

    cppclass P3InputColumn "davinci::port::p3::InputColumn":
        void bind(StreamColumn, cppbool) except +
        cppbool bind_numeric(const CheckedView&, cppbool, cppbool) except +
        void sequence(size_t) except +
        void bind(vector[int64_t]&) except +
        const int64_t* words() except +
        P3RowView rows

    TypedSpan p3_take_column "davinci::port::p3::take_column"(vector[int64_t]&) except +
    TypedSpan p3_take_flags "davinci::port::p3::take_flags"(vector[uint8_t]&) except +
    TypedSpan projection_buffer(size_t, cppbool) except +

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3" nogil:
    void validate_select_index(P3RowView, int64_t) except +
    TypedSpan variant_constant(size_t, int64_t) except +
    void marker_pairs(P3RowView, P3RowView, cppbool, CP4PairColumns&, vector[uint8_t]&) except +

# -- _port_p3.pxi
cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    cdef cppclass P3Window "davinci::port::p3::Window":
        string lo
        string hi
        cppbool inclusive
        cppbool negate
    vector[int64_t] p3_filter "davinci::port::p3::filter"(CPolygonSet&, const string&, const P3Window&) except + nogil
    string p3_total "davinci::port::p3::total"(CPolygonSet&, const string&) except + nogil
    string p3_cell_frame_total "davinci::port::p3::cell_frame_total"(
        CPolygonSet&, P3RowView, P3RowView, P3RowView,
        const string&) except + nogil
    vector[int64_t] p3_relation "davinci::port::p3::relation"(CPolygonSet&, CPolygonSet&, const string&, int64_t, int64_t, cppbool, P3RowView, P3RowView, cppbool) except + nogil
    vector[int64_t] p3_relation_reference "davinci::port::p3::relation_reference"(CPolygonSet&, CPolygonSet&, const string&, int64_t, int64_t, cppbool, P3RowView, P3RowView, cppbool) except + nogil
    vector[int64_t] p3_relation_with_lane "davinci::port::p3::relation_with_lane"(CPolygonSet&, CPolygonSet&, const string&, int64_t, int64_t, cppbool, P3RowView, P3RowView, cppbool, int64_t, int64_t, int64_t) except + nogil
    vector[int64_t] p3_combine "davinci::port::p3::combine"(P3RowView, const vector[P3RowView]&, int) except + nogil
    vector[int64_t] p3_complement "davinci::port::p3::complement"(int64_t, P3RowView) except + nogil
    vector[int64_t] p3_checked "davinci::port::p3::checked_rows"(int64_t, P3RowView) except + nogil
    vector[int64_t] p3_agreed "davinci::port::p3::agreed_rows"(int64_t, P3RowView, P3RowView) except + nogil
    vector[int64_t] constant_column(int64_t, int64_t) except + nogil
    vector[int64_t] p3_occurrence_ids "davinci::port::p3::occurrence_ids"(P3RowView, int64_t) except + nogil
    vector[int64_t] p3_indexed_owners "davinci::port::p3::indexed_owners"(P3RowView, P3RowView, P3RowView, cppbool) except + nogil
    int64_t count_placements(P3RowView, P3RowView, P3RowView) except + nogil
    vector[int64_t] gather_values(P3RowView, P3RowView) except + nogil
    TypedSpan take_as(vector[int64_t]&, ColumnKind) except + nogil
    void export_gather(P3RowView, P3RowView, ColumnKind, void*) except + nogil
    TypedSpan gather_as(P3RowView, P3RowView, ColumnKind) except + nogil
    pair[vector[int64_t], vector[int64_t]] point_metadata(size_t) except + nogil
    CRingStream p3_label_boxes "davinci::port::p3::label_boxes"(P3RowView, P3RowView, int64_t) except + nogil
    void label_boxes32(P3RowView, P3RowView, int64_t, TypedSpan&, TypedSpan&, TypedSpan&) except + nogil
    cdef cppclass P3CornerBound "davinci::port::p3::CornerBound":
        cppbool upper
        int constant
        int64_t p
        int64_t q
    cdef cppclass P3CornerRows "davinci::port::p3::CornerRows":
        vector[int64_t] first
        vector[int64_t] second
    vector[int64_t] p3_grid "davinci::port::p3::grid_points"(CPolygonSet&, int64_t, int64_t, cppbool) except + nogil
    P3CornerRows p3_corners "davinci::port::p3::corners"(CPolygonSet&, const P3CornerBound&, const P3CornerBound&, cppbool, cppbool) except + nogil
    P3CornerRows p3_merged_corners "davinci::port::p3::merged_corners"(CPolygonSet&, double, double, cppbool) except + nogil
    vector[int64_t] p3_audited_filter "davinci::port::p3::audited_filter"(const CMergeAudit&, P3RowView, P3RowView, const string&, const P3Window&) except + nogil
    vector[int64_t] p3_audited_ratio "davinci::port::p3::audited_ratio"(const CMergeAudit&, P3RowView, cppbool, double, double, cppbool, cppbool, cppbool) except + nogil
    cppbool p3_audited_lengths_any "davinci::port::p3::audited_lengths_any"(const CMergeAudit&, P3RowView, const P3Window&) except + nogil
    vector[uint8_t] p3_window_mask "davinci::port::p3::window_mask"(P3RowView, const P3Window&) except + nogil
    vector[uint8_t] p3_square_rings "davinci::port::p3::square_rings"(P3RowView, P3RowView, P3RowView) except + nogil
    cppbool p3_grids_aligned "davinci::port::p3::grids_aligned"(const vector[P3RowView]&, int64_t, int64_t) except + nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_keyhole_export_count "davinci::port::p3::p3_keyhole_exports"()

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    vector[int64_t] p3_matching "davinci::port::p3::matching"(const vector[string]&, const string&, cppbool, cppbool, cppbool) except + nogil

cdef extern from "port/p3/label_encoding.hpp" namespace "davinci::port::p3":
    void normalize_read_labels(const vector[string]&, vector[string]&) except +

cdef extern from "port/p3/label_python.hpp" namespace "davinci::port::p3":
    object import_label_strings(object, vector[string]&) except +

cdef extern from "../core/hierarchy/read_export.hpp" namespace "davinci::hierarchy":
    object export_read_strings(const vector[string]&)

cdef extern from "port/p3/expression.hpp" namespace "davinci::port::p3":
    cdef cppclass P3ExprNode "davinci::port::p3::ExprNode":
        string kind
        string text
        double number
        vector[int] children
    cdef cppclass P3Properties "davinci::port::p3::ExpressionProperties":
        void prepare(const CPropertyStore&) except +
        void bind(const CPropertyStore&, size_t, string) except +
        string bind_native(const CPropertyStore&) except +
        vector[int64_t] evaluate(CPolygonSet&, const vector[P3ExprNode]&, int, double,
                                 const CPropertyStore&, size_t) except +

    cdef cppclass P3PayloadMap "davinci::port::p3::PayloadMap":
        vector[int64_t] groups, labels
        void locate(CPolygonSet&, CPolygonSet&, cppbool) except + nogil
        void properties(const CPropertyStore&, int64_t, CPropertyStore&) except +
        P3RowView net_indices() noexcept

    int64_t implicit_size(P3InputColumn&, P3InputColumn&) except + nogil
    vector[int64_t] implicit_rows(P3InputColumn&, P3InputColumn&, P3InputColumn&) except + nogil

cdef extern from "port/p3/expression.hpp" namespace "davinci::port::p3":
    int64_t p3_expression_runs "davinci::port::p3::expression_runs"(cppbool, cppbool) nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    vector[int64_t] p3_pair_length "davinci::port::p3::pair_length"(const CP4PairView&, const P3Window&, cppbool) except + nogil
    int64_t p3_pair_angle_limit "davinci::port::p3::pair_angle_limit"(const CP4PairView&) except + nogil
    vector[int64_t] p3_pair_angle "davinci::port::p3::pair_angle"(const CP4PairView&, int64_t, int64_t, int64_t, int64_t, cppbool, cppbool, cppbool, cppbool, cppbool, cppbool) except + nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    unique_ptr[CEdgeSet] p3_edges_edges "davinci::port::p3::edge_relation"(CEdgeSet&, CEdgeSet&, int, int64_t, int64_t, cppbool) except + nogil
    unique_ptr[CEdgeSet] p3_edges_polygons "davinci::port::p3::edge_region_relation"(CEdgeSet&, CPolygonSet&, int, int64_t, int64_t, cppbool) except + nogil
    vector[int64_t] p3_polygons_edges "davinci::port::p3::region_edge_relation"(CPolygonSet&, CEdgeSet&, int64_t, int64_t, cppbool) except + nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_edge_angle_limit "davinci::port::p3::edge_angle_limit"(CEdgeSet&) except + nogil
    vector[int64_t] p3_edge_angle "davinci::port::p3::edge_angle"(CEdgeSet&, int64_t, int64_t, int64_t, int64_t, cppbool, cppbool, cppbool, int) except + nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    pair[string, cppbool] p3_raw_area "davinci::port::p3::raw_area"(P3RowView, P3RowView, P3RowView, P3RowView, int, cppbool) except + nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    cdef cppclass P3WeightPlan "davinci::port::p3::WeightPlan":
        P3RowView cell, level, mult, sp, sr, ap, ar, ac, an
        void bind_magnitudes(const void*, int64_t, int64_t, int) noexcept
        int64_t top
    pair[string, string] p3_weighted_totals "davinci::port::p3::weighted_totals"(CPolygonSet&, P3RowView, const P3WeightPlan&) except + nogil
    pair[string, string] p3_image_totals "davinci::port::p3::image_totals"(CPolygonSet&) except + nogil

cdef extern from "filtering/polygon_relation.hpp" namespace "davinci::filtering":
    int64_t p3_relation_work_count "davinci::filtering::polygon_relation_work_count"() nogil
    int64_t p3_relation_dense_query_count "davinci::filtering::polygon_relation_dense_query_count"() nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_inside_exact_pair_count "davinci::port::p3::inside_exact_pair_count"() nogil
    int64_t p3_inside_cut_flag_build_count "davinci::port::p3::inside_cut_flag_build_count"() nogil
    int64_t p3_inside_area_answer_count "davinci::port::p3::inside_area_answer_count"() nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    int64_t p3_relation_whole_answer_count "davinci::port::p3::relation_whole_answer_count"() nogil

cdef extern from "port/p3/filters.hpp" namespace "davinci::port::p3":
    pair[vector[int64_t], vector[int64_t]] p3_deep_inside_copies "davinci::port::p3::deep_inside_copies"(
        P3RowView, P3RowView, P3RowView, P3RowView, P3RowView,
        int64_t, cppbool) except + nogil

# -- _port_expr.pxi
cdef extern from "port/commands/evaluation.hpp" namespace "davinci::port::commands::evaluation":
    cdef cppclass ExprSyntax "davinci::port::commands::evaluation::Syntax":
        string tag
        string text
        double number
        vector[int] children
        cppbool shape_root
        int64_t source
    cdef cppclass ExprVariable "davinci::port::commands::evaluation::Variable":
        cppbool textual
        double number
        string text
        int64_t source
    cdef cppclass ExprLowered "davinci::port::commands::evaluation::Lowered":
        int status
        string message
        vector[P3ExprNode] code
        vector[int64_t] sources
        int root
        int64_t unencodable
    ctypedef int (*ExprLookup)(void*, const string&, ExprVariable&) noexcept
    ExprLowered expr_lower "davinci::port::commands::evaluation::lower"(
        const vector[ExprSyntax]&, int, ExprLookup, void*) except +
    int expr_measure_slot "davinci::port::commands::evaluation::measure_slot"(const string&) except +
    vector[int64_t] expr_predicate_rows "davinci::port::commands::evaluation::predicate_rows"(
        const uint8_t*, int64_t, const uint8_t*, int64_t) except + nogil
    pair[vector[int64_t], vector[int64_t]] expr_split_rows "davinci::port::commands::evaluation::split_rows"(
        const uint8_t*, int64_t, const uint8_t*, int64_t) except + nogil

# -- _port_p4.pxi
cdef extern from "bridge/distance.hpp" namespace "davinci::bridge":
    cdef cppclass CP4PairColumns "davinci::bridge::PairColumns":
        CP4PairColumns()
        void allocate(int64_t, cppbool) except +
        void* data()
        void* release()
        int64_t rows()
    void p4_net_pairs "davinci::bridge::region_distance_pairs"(
        CPolygonSet&, CPolygonSet*, CCompareOp, const CP4Options&, cppbool,
        CP4PairColumns&, const vector[int64_t]*, const vector[int64_t]*,
        vector[int64_t]*) except + nogil

cdef extern from "port/p4/distance.hpp" namespace "davinci::port::p4":
    vector[int64_t] p4_deep_edge_rows "davinci::port::p4::deep_edge_rows"(
        const P4ProjectionPlan&, CP4Coord, CP4Coord,
        CP4Coord, CP4Coord, const vector[int64_t]&,
        const vector[int64_t]&, const vector[double]&, const vector[double]&,
        const vector[int64_t]&, const vector[int64_t]&, uint64_t) except + nogil
    cdef cppclass CP4NetRings "davinci::port::p4::NetRings":
        vector[int64_t] x, y, sizes, labels
        vector[int32_t] x32, y32
    vector[int64_t] p4_local_net_scope "davinci::port::p4::local_net_scope"(
        P4Both, const vector[int64_t]&, P4Both) except + nogil
    cppbool p4_row_net_frames "davinci::port::p4::row_net_frames"(
        const P4ProjectionPlan&, P4Both, const vector[int64_t]&,
        P4Both, const vector[int64_t]&, const vector[int64_t]&,
        vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p4_merge_net_rings "davinci::port::p4::merge_net_rings"(
        uint32_t, CP4Coord, CP4Coord, const vector[int64_t]&,
        const vector[int64_t]&, vector[int64_t]&) except + nogil
    int64_t p4_net_merge_calls "davinci::port::p4::net_merge_calls"()
    int64_t p4_projection_frame_count "davinci::port::p4::projection_frame_count"()
    CP4NetRings p4_local_net_rings "davinci::port::p4::local_net_rings"(
        const P4ProjectionPlan&, CP4Coord, CP4Coord,
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[double]&, const vector[double]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        uint64_t, cppbool, int64_t, int64_t, cppbool) except + nogil
    vector[int64_t] p4_expression "davinci::port::p4::expression"(
        CPolygonSet&, CPolygonSet*, CP4Options, int64_t, int64_t,
        cppbool, cppbool, cppbool, const vector[int64_t]&, const vector[int64_t]&) except + nogil
    vector[int64_t] p4_edge_expression "davinci::port::p4::edge_expression"(
        CEdgeSet&, CEdgeSet*, CP4Options, int64_t, int64_t, cppbool, cppbool) except + nogil
    cppbool p4_top_net_labels "davinci::port::p4::top_net_labels"(
        const vector[int64_t]&, const vector[int64_t]&, int64_t) except + nogil
    cppbool p4_singleton_net_labels "davinci::port::p4::singleton_net_labels"(
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&) except + nogil

cdef extern from "checks/distance_checks.hpp" namespace "davinci::checks":
    cdef cppclass CP4Options "davinci::checks::CheckOptions":
        CP4Options()
        CFacingSide subject_faces
        CFacingSide partner_faces
        int pool
        double rule_dbu
        cppbool different_polygons
        CMetric metric
        double angle_limit_deg
        CZeroDistance zero_distance
        int64_t min_proj_dbu
        int64_t max_proj_dbu
        cppbool with_shielding
        cppbool whole_edges
        unsigned int rect_modes
        CNetMatch net_match
        int64_t lane_budget_bytes

# -- _port_p4_nets.pxi
cdef extern from "port/p4/net_columns.hpp" namespace "davinci::port::p4" nogil:
    void p4_snapshot "davinci::port::p4::snapshot"[T](vector[T]&, const T*, size_t) except +
    vector[shared_ptr[P8Buffer]] p4_expression_columns "davinci::port::p4::expression_columns"(
        const vector[int64_t]&, int, cppbool) except +
    cdef cppclass P4ProjectionPlan "davinci::port::p4::ProjectionPlan":
        pass
    cdef cppclass P4ProjectionFields "davinci::port::p4::ProjectionFields":
        void bind(size_t, const int64_t*, size_t) except +
        P4ProjectionPlan plan(int64_t, int64_t, int64_t, int64_t) except +
    cdef cppclass P4Both "davinci::port::p4::BothOperands":
        P4Both(const vector[int64_t]&, const vector[int64_t]&) noexcept

# -- _port_p4.pxi
cdef extern from "port/p4/pair_rows.hpp" namespace "davinci::port::p4":
    unique_ptr[CEdgeSet] p4_pair_edges "davinci::port::p4::pair_edges"(
        uint32_t, const CP4PairView&) except + nogil
    cppbool p4_pair_rings "davinci::port::p4::pair_rings"(
        const CP4PairView&, int64_t, CRingStream&) except + nogil
    cppbool p4_rings_fit "davinci::port::p4::rings_fit"(
        const CRingStream&, int64_t, int64_t) nogil
    void p4_narrow_ring "davinci::port::p4::narrow_ring"(
        vector[int64_t]&, vector[int32_t]&) except + nogil

# -- _port_p4_filter.pxi
cdef extern from "port/p4/pair_rows.hpp" namespace "davinci::port::p4" nogil:
    CP4PairView packed_pair_view(const int64_t*, size_t) noexcept
    vector[int64_t] p4_pair_distances "davinci::port::p4::distance_rows"(
        const CP4PairView&, int64_t, int64_t, cppbool) except +
    void p4_gather_pairs "davinci::port::p4::select_pairs"(
        const CP4PairView&, const uint8_t*, size_t, cppbool, cppbool,
        const vector[int64_t]&, cppbool, CP4PairColumns&, vector[uint8_t]&) except +

# -- _port_p4.pxi
cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    cdef cppclass CP4Column "davinci::port::p4::Column":
        CP4Column()
        vector[double] numbers
        vector[string] strings
        vector[uint8_t] present
        cppbool text
        void number(double) except +
        void utf8(const char*, size_t) except +
        void string(const string&) except +
        void missing() except +
        size_t size()
    cdef cppclass CP4Program "davinci::port::p4::Program":
        CP4Program() except +
        CP4Program(int64_t) except +
        CP4Program(int64_t, cppbool) except +
        int add(const string&, const string&, const string&, const vector[int]&, const CP4Column&) except +
        void local(const string&, const CP4Column&) except +
        void input(const string&, CP4Column) except +
        CP4Column run(int) except + nogil
        map[string, CP4Column] written
        map[string, CP4Column] locals
        vector[uint8_t] skipped

cdef extern from "port/p4/measures.hpp" namespace "davinci::port::p4":
    vector[double] p4_measure "davinci::port::p4::measure"(
        CP4Coord, CP4Coord, CP4Coord, CP4Coord, int64_t, const string&, int64_t) except + nogil

cdef extern from "port/p4/distance.hpp" namespace "davinci::port::p4":
    vector[int64_t] p4_edge_windows "davinci::port::p4::edge_windows"(CPolygonSet&, int64_t, int64_t) except + nogil
    vector[int64_t] p4_edge_windows_rows "davinci::port::p4::edge_windows_rows"(CP4Coord, int64_t) except + nogil
    vector[int64_t] p4_edge_set_windows "davinci::port::p4::edge_set_windows"(CEdgeSet&, int64_t) except + nogil
    vector[int64_t] p4_ring_boxes "davinci::port::p4::ring_boxes"(CP4Coord, CP4Coord, CP4Coord, int64_t) except + nogil
    unique_ptr[CPolygonSet] p4_grown_boxes "davinci::port::p4::grown_boxes"(CPolygonSet&, int64_t) except + nogil
    vector[uint8_t] p4_symmetry "davinci::port::p4::symmetry"(int64_t, cppbool) except + nogil

cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    cppbool p4_kept_rows "davinci::port::p4::kept_rows"(const uint8_t*, int64_t, vector[int64_t]&) except + nogil

cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    CP4Column p4_select_column "davinci::port::p4::select_column"(const CP4Column&, const vector[int64_t]&) except + nogil
    void p4_gather_bytes "davinci::port::p4::gather_bytes"(const uint8_t*, int64_t, int64_t, const vector[int64_t]&, uint8_t*) except + nogil
    void p4_gather_strided_bytes "davinci::port::p4::gather_bytes"(const uint8_t*, int64_t, int64_t, int64_t, const vector[int64_t]&, uint8_t*) except + nogil

# -- _port_p5.pxi
cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5GraphResult "davinci::port::p5::GraphResult":
        vector[int64_t] indptr, indices, labels, ptr, members, top_cell, top_level
        int64_t groups
    cdef cppclass P5Rings "davinci::port::p5::Rings":
        vector[int64_t] x, y, sizes, ids
    cdef cppclass P5SparseGraph "davinci::port::p5::SparseGraph":
        vector[int64_t] ptr, indices, data
    vector[int64_t] p5_pairs_ptr "davinci::port::p5::pairs_ptr"(
        P5View, P5View, int64_t) except + nogil
    void p5_group_csr "davinci::port::p5::group_csr"(
        P5View, int64_t, vector[int64_t]&, vector[int64_t]&) except + nogil
    vector[int64_t] p5_segment "davinci::port::p5::segment"(
        P5View, P5View, cppbool, int64_t) except + nogil
    void p5_dominators "davinci::port::p5::dominators"(
        P5View, P5View, P5View,
        int64_t, vector[int64_t]&, vector[int64_t]&) except + nogil
    vector[int64_t] p5_lca "davinci::port::p5::lca"(
        P5View, P5View, P5View,
        P5View) except + nogil
    vector[int64_t] p5_group_dominators "davinci::port::p5::group_dominators"(
        P5View, P5View, P5View,
        P5View) except + nogil
    vector[int64_t] p5_combine_dominators "davinci::port::p5::combine_dominators"(
        P5View, P5View, int64_t,
        P5View, P5View) except + nogil
    P5GraphResult p5_interaction_groups "davinci::port::p5::interaction_groups"(
        P5View, P5View, int64_t,
        P5View, P5View, int64_t,
        P5View, P5View, P5View,
        cppbool, cppbool, cppbool, int) except + nogil
    P5SparseGraph p5_sparse_graph "davinci::port::p5::sparse_graph"(
        P5View, P5View, int64_t) except + nogil
    vector[int64_t] p5_graph_depth "davinci::port::p5::graph_depth"(
        P5View, P5View, int64_t,
        P5View) except + nogil
    vector[int64_t] p5_ring_starts "davinci::port::p5::ring_starts"(
        P5View) except + nogil
    P5Rings p5_take_rings "davinci::port::p5::take_rings"(
        P5View, P5View, P5View,
        P5View, int) except + nogil
    vector[int64_t] p5_ring_areas "davinci::port::p5::ring_areas"(
        P5View, P5View, P5View, int) except + nogil
    vector[int64_t] p5_rows_and_forks "davinci::port::p5::rows_and_forks"(
        P5View, P5View, int64_t,
        cppbool, vector[uint8_t]&) except + nogil
    vector[int64_t] p5_first_ring_order "davinci::port::p5::first_ring_order"(
        P5View, P5View, int64_t) except + nogil

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5View "davinci::port::p5::ColumnView":
        P5View()
        P5View(const int64_t*, size_t)
        P5View(const int32_t*, size_t)
        P5View(const uint8_t*, size_t)
        size_t size() nogil
        vector[int64_t] widened() except +
        int64_t operator[](size_t) nogil

cdef extern from "port/p5/graph_columns.hpp" namespace "davinci::port::p5" nogil:
    cppclass CopyCounts:
        uint64_t into, out_of, widened
    cppclass GraphInput:
        P5View view
        P8Column contiguous
        void bind(StreamColumn, cppbool, cppbool) except +
        void bind(const CheckedView&, cppbool) except +
        void snapshot() except +
    int64_t p5_components "davinci::port::p5::components"(
        P5View, P5View, int64_t, int64_t, cppbool, cppbool, int, int64_t*) except +
    shared_ptr[P5SparseGraph] hold_graph(P5SparseGraph) except +
    TypedSpan graph_span(const shared_ptr[P5SparseGraph]&, vector[int64_t]&) except +
    TypedSpan alias_column(const shared_ptr[void]&, void*, size_t, ColumnKind, cppbool) except +
    TypedSpan p5_constant_column "davinci::port::p5::constant_column"(int64_t, size_t) except +
    TypedSpan copied_column(StreamColumn, int) except +
    TypedSpan component_labels(size_t, int64_t*&) except +
    CopyCounts copy_counts(cppbool)
    void count_input_bytes(size_t)
    void count_output_bytes(size_t)
    vector[int64_t] copy_column(P5View) except +
    TypedSpan take_column(vector[int64_t]&) except +
    TypedSpan take_flags(vector[uint8_t]&) except +
    TypedSpan take_mask(vector[int64_t]&) except +
    void export_mask(const vector[int64_t]&, uint8_t*)
    void export_integer(const vector[int64_t]&, void*, size_t, cppbool) except +

cdef extern from "port/p5/antenna.hpp" namespace "davinci::port::p5":
    cdef cppclass NetGroups:
        void begin_group() except +
        void append(P5View) except +
        vector[int64_t] remap(int64_t, int) except + nogil
    cdef cppclass P5Fraction "davinci::port::p5::Fraction":
        string numerator, denominator
        double value
    cdef cppclass P5Operand "davinci::port::p5::Operand":
        vector[int64_t] area, perimeter
        P5Fraction af, pf
    cdef cppclass P5Diode "davinci::port::p5::Diode":
        vector[int64_t] area
        P5Fraction factor
    cdef cppclass P5ValueColumn "davinci::port::p5::ValueColumn":
        string name
        vector[double] values
        vector[string] text
        vector[int64_t] present
        cppbool textual
    vector[int64_t] p5_antenna_verdict "davinci::port::p5::antenna_verdict"(
        const P5Fraction&, const P5Operand&, const P5Operand&,
        const vector[P5Diode]&, int64_t, int) except + nogil
    vector[P5ValueColumn] p5_antenna_values "davinci::port::p5::antenna_values"(
        const P5Fraction&, const P5Operand&, const P5Operand&,
        const vector[P5Diode]&, int64_t, P5View, cppbool) except + nogil

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5ExtensionResult "davinci::port::p5::ExtensionResult":
        vector[int64_t] labels, remap
        int64_t groups
    P5ExtensionResult p5_extend_components "davinci::port::p5::extend_components"(
        P5View, P5View, int64_t,
        P5View, P5View, P5View,
        P5View, int) except + nogil
    vector[int64_t] p5_sparse_rows "davinci::port::p5::sparse_rows"(const P5SparseGraph&) except + nogil
    vector[int64_t] p5_sparse_dense "davinci::port::p5::sparse_dense"(const P5SparseGraph&, int64_t) except + nogil
    P5SparseGraph p5_sparse_compare "davinci::port::p5::sparse_compare"(
        const P5SparseGraph&, const P5SparseGraph&) except + nogil

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5NetGeometry "davinci::port::p5::NetGeometry":
        P5Rings rings
        vector[int64_t] net, area, boundary
    P5NetGeometry p5_net_geometry "davinci::port::p5::net_geometry"(
        P5View, P5View, P5View,
        P5View, int64_t, cppbool, cppbool, int) except + nogil
    P5NetGeometry p5_net_geometry_of "davinci::port::p5::net_geometry_of"(
        P5View, P5View, P5View,
        P5View, int64_t, P5View, cppbool, cppbool, int) except + nogil
    vector[int64_t] p5_gather "davinci::port::p5::gather"(
        P5View, P5View) except + nogil
    vector[int64_t] p5_net_remap "davinci::port::p5::net_remap"(
        int64_t, const vector[vector[int64_t]]&, int) except + nogil
    vector[int64_t] p5_nonzero "davinci::port::p5::nonzero"(P5View) except + nogil
    vector[int64_t] p5_ring_order "davinci::port::p5::ring_order"(
        P5View, P5View, P5View,
        P5View) except + nogil

cdef extern from "port/p5/expression.hpp" namespace "davinci::port::p5":
    cdef cppclass P5Expr "davinci::port::p5::Expr":
        string kind, text
        double number
        P5Expr& append() except +
    cdef cppclass P5Value "davinci::port::p5::Value":
        vector[double] numbers
        vector[string] strings
        cppbool textual, object_kind
        vector[int64_t] string_mask
    cdef cppclass P5NetMeasure "davinci::port::p5::NetMeasure":
        string name
        vector[int64_t] area, boundary
    cdef cppclass P5ExpressionResult "davinci::port::p5::ExpressionResult":
        cppmap[string, P5Value] written
        vector[int64_t] skipped
    P5ExpressionResult p5_evaluate_nets "davinci::port::p5::evaluate_nets"(
        const P5Expr&, P5View, P5View,
        P5View, const vector[P5NetMeasure]&, int64_t,
        const cppmap[string, P5Value]&) except + nogil
    void property_text(const vector[string]&, P5View, P5View, vector[string]&, vector[uint8_t]&) except +
    void check_property_rows(P5View, size_t) except +
    void property_numbers(const double*, P5View, P5View, double*) noexcept nogil
    void import_variable(P8Column, P5Value&) except + nogil
    void gather_property_numbers(P8Column, P5View, P5View, double*) except + nogil
    cppbool prepare_written(const P5Value&, vector[double]&, vector[string]&, vector[uint8_t]&) except +
    vector[int64_t] p5_lookup_keys "davinci::port::p5::lookup_keys"(
        P5View, P5View) except + nogil
    cppbool p5_same_rings "davinci::port::p5::same_rings"(
        P5View, P5View, P5View,
        P5View, P5View, P5View) except + nogil

cdef extern from "port/p5/expression_python.hpp" namespace "davinci::port::p5":
    cppbool integer_sequence(object, TypedSpan&) except +
    vector[string] import_names(object) except +
    object export_names(const vector[string]&)
    void export_expression_objects(const P5Value&, object, cppbool) except +
    void gather_property_objects(object, P5View, P5View, object) except +

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5NamedColumn "davinci::port::p5::NamedColumn":
        void borrow_names(const vector[string]&) noexcept
        vector[int64_t] labels
    cdef cppclass P5NameRule "davinci::port::p5::NameRule":
        string cell
        cppbool has_cell
        vector[string] names
    vector[int64_t] p5_name_remap "davinci::port::p5::name_remap"(
        int64_t, const vector[P5NamedColumn]&, const vector[P5NameRule]&,
        const vector[P5NameRule]&, const string&, int) except + nogil
    P5Rings p5_text_markers "davinci::port::p5::text_markers"(
        P5View, P5View) except + nogil
    vector[string] p5_take_texts "davinci::port::p5::take_texts"(
        const vector[string]&, P5View) except + nogil
    vector[int64_t] p5_keep_rows "davinci::port::p5::keep_rows"(P5View) except + nogil
    vector[int64_t] p5_carry_totals "davinci::port::p5::carry_totals"(
        P5View, P5View, int64_t) except + nogil

cdef extern from "port/p5/interactions.hpp" namespace "davinci::port::p5":
    cdef cppclass P5InteractionMap "davinci::port::p5::InteractionMap":
        vector[int64_t] first, second, ptr, mirror, dx, dy
        vector[double] angle, mag
        vector[int64_t] lp, lq, la, lc, lr, lcell
        cppbool refused
    P5InteractionMap p5_interaction_map "davinci::port::p5::interaction_map"(
        const CHierarchyView&, const CRowsView&, int64_t, int64_t, int,
        CSharedPlacements, P5View) except + nogil
    P5InteractionMap p5_retained_interaction_map "davinci::port::p5::retained_interaction_map"(
        const CResolvePlan64&, const CRowsView&, P5View,
        P5View, const vector[double]&, const vector[double]&,
        P5View, int64_t, int, P5View, cppbool) except + nogil
    cppbool p5_unit_magnification "davinci::port::p5::unit_magnification"(
        const double*, size_t) noexcept nogil
    vector[int64_t] p5_raise_groups "davinci::port::p5::raise_groups"(
        P5View, P5View, P5View,
        P5View, P5View, P5View,
        P5View) except + nogil
    cdef cppclass P5GroupGeometry "davinci::port::p5::GroupGeometry":
        P5Rings rings
        vector[int64_t] group, variant
        cppbool refused
    P5GroupGeometry p5_merge_groups "davinci::port::p5::merge_groups"(
        P5View, P5View, P5View,
        P5View, P5View, P5View,
        P5View, P5View, cppbool, int64_t, int, cppbool) except + nogil
    int64_t p5_group_union_calls "davinci::port::p5::group_union_calls"()

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cppbool p5_all_equal "davinci::port::p5::all_equal"(P5View, int64_t) except + nogil

cdef extern from "port/p5/stack_columns.hpp" namespace "davinci::port::p5" nogil:
    cppclass P5Words "davinci::port::p5::WordSpan":
        P5Words()
        P5Words(const int64_t*, size_t)
    cppbool first_key_positions(const vector[int64_t]&, vector[int64_t]&) except +
    cppbool local_endpoints(const vector[int64_t]&, const vector[int64_t]&, vector[int64_t]&) except +
    cppbool bounds_counts(P8Column, vector[int64_t]&) except +
    cppbool p5_in_range "davinci::port::p5::in_range"(P5Words, int64_t, int64_t)
    void p5_net_sizes "davinci::port::p5::net_sizes"(P5Words, int64_t) except +
    pair[uint64_t, uint64_t] p5_ring_count "davinci::port::p5::ring_count"(const vector[int64_t]&)
    cppbool p5_layer_ends "davinci::port::p5::layer_ends"(const vector[int64_t]&, int64_t, vector[int64_t]&) except +
    int64_t p5_weighted_count "davinci::port::p5::weighted_count"(P5Words, P5Words, P5Words) except +
    void p5_projection_starts "davinci::port::p5::projection_starts"(P5Words, int64_t*) except +
    void p5_concat_columns "davinci::port::p5::concat_columns"(
        const vector[P8Column]&, cppbool, vector[int64_t]&, vector[uint8_t]&) except +
    vector[int64_t] p5_torn_layers "davinci::port::p5::torn_layers"(P8Column, P8Column, size_t) except +
    vector[int64_t] p5_torn_source_layers "davinci::port::p5::torn_source_layers"(
        P8Column, const vector[int64_t]&, const vector[uint8_t]&) except +
    cppbool p5_stack_rows "davinci::port::p5::stack_rows"(
        P5View, P5View, int64_t, cppbool, vector[int64_t]&, vector[uint8_t]&) except +

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    cdef cppclass P5StackEdge "davinci::port::p5::StackEdge":
        int64_t a, b
        P5View first, second
    cdef cppclass P5StackLabels "davinci::port::p5::StackLabels":
        vector[vector[int64_t]] labels
        int64_t groups
    P5StackLabels p5_stack_components "davinci::port::p5::stack_components"(
        P5View, const vector[P5StackEdge]&, int) except + nogil

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    size_t p5_unique_count "davinci::port::p5::unique_count"(P5View) except + nogil

cdef extern from "port/p5/interactions.hpp" namespace "davinci::port::p5":
    cdef cppclass P5GroupLift "davinci::port::p5::GroupLift":
        P5Rings rings
        vector[int64_t] pid
    P5GroupLift p5_lift_groups "davinci::port::p5::lift_groups"(
        const CResolvePlan64&, P5View, P5View,
        P5View, P5View, P5View,
        const vector[double]&, const vector[double]&, P5View,
        P5View, P5View, P5View,
        cppbool, cppbool, int) except + nogil

cdef extern from "port/p5/run_context.hpp" namespace "davinci::port::p5":
    cdef cppclass NativeRunContext "davinci::port::p5::RunContext":
        int threads, coordinate_bits
        double memory_gb
        cppbool accelerated
        void configure(int, int, const string&, cppbool, double) except +
        const char* device()
        int width(const string&) except +
    NativeRunContext& native_run_context "davinci::port::p5::run_context"()

    cdef cppclass NativeThreadResources "davinci::port::p5::ThreadResources":
        int machine_cores, usable_cores, idle_cores, reserve_cores, default_threads
    NativeThreadResources native_thread_resources "davinci::port::p5::thread_resources"() except +
    NativeThreadResources native_plan_threads "davinci::port::p5::plan_threads"(int, int, int, int) except +
    int native_parse_cpu_quota "davinci::port::p5::parse_cpu_quota"(const string&) except +

cdef extern from "port/p5/graph.hpp" namespace "davinci::port::p5":
    uint64_t p5_ring_starts_read "davinci::port::p5::ring_starts_read"() nogil

# -- _port_p6.pxi
cdef extern from "port/p6/density.hpp" namespace "davinci::port::p6":
    cdef cppclass CP6DensityOptions "davinci::port::p6::DensityOptions":
        int64_t sw, sh, px, py, ox, oy, nx, ny
        cppbool origin, count, ignore, inverse, raw
        int bits
        string lo, hi
    cdef cppclass CP6DensityResult "davinci::port::p6::DensityResult":
        unique_ptr[CPolygonSet] windows
        vector[int64_t] numerator, denominator
    CP6DensityResult p6_density "davinci::port::p6::density"(
        CPolygonSet&, CPolygonSet*, const CP6DensityOptions&,
        CPolygonSet*, CPolygonSet*) except + nogil
    vector[TypedSpan] take_box_columns(vector[int64_t]&) except +
    size_t note_width(const vector[string]&) noexcept nogil
    void write_note_grid(const vector[string]&, size_t, uint32_t*) noexcept nogil
    vector[uint64_t] p6_stats "davinci::port::p6::stats"(cppbool) except +

cdef extern from "port/p6/density_routed.hpp" namespace "davinci::port::p6":
    vector[uint64_t] p6_routed_stats "davinci::port::p6::routed_stats"(cppbool) except +

cdef extern from "port/p6/fill.hpp" namespace "davinci::port::p6":
    cdef cppclass CP6FillOptions "davinci::port::p6::FillOptions":
        int64_t x0, y0, x1, y1, mx, my, rx, ry, cx, cy, ox, oy
        int64_t bx0, by0, bx1, by1
        cppbool fixed, multi, left, initial_box
        int bits
    cdef cppclass CP6FillResult "davinci::port::p6::FillResult":
        unique_ptr[CPolygonSet] placed, remaining
    CP6FillResult p6_fill "davinci::port::p6::fill"(
        CPolygonSet&, CPolygonSet*, const CP6FillOptions&, CPolygonSet*) except + nogil
    vector[uint64_t] p6_fill_stats "davinci::port::p6::fill_stats"(cppbool) except +

cdef extern from "port/p6/notes.hpp" namespace "davinci::port::p6":
    string p6_fixed3 "davinci::port::p6::fixed3"(const string&, const string&) except + nogil
    vector[int64_t] p6_boxes "davinci::port::p6::polygon_boxes"(
        CP4Coord, CP4Coord, CP4Coord, CP4Coord, int64_t) except + nogil
    vector[string] p6_local_notes "davinci::port::p6::local_notes"(
        const double*, const double*, const double*, const double*, const double*,
        const int64_t*, const int64_t*, const int64_t*, const int64_t*,
        int64_t, int64_t) except + nogil
    vector[string] p6_global_notes "davinci::port::p6::global_notes"(
        double, double, double, double, double, double, double, double, cppbool) except + nogil

# -- _port_p7.pxi
cdef extern from "port/p7/cache_budget.hpp" namespace "davinci::port::p7":
    pair[uint64_t, uint64_t] p7_region_bytes "davinci::port::p7::region_bytes"(uint64_t, uint64_t)
    cdef cppclass P7CacheBudget "davinci::port::p7::CacheBudget":
        uint64_t bytes()
        bint charge(uint64_t)
        bint discharge(uint64_t)
        bint keep_if_fits(uint64_t, uint64_t)
    cdef cppclass P7CacheOrder "davinci::port::p7::CacheOrder":
        P7CacheOrder()
        P7CacheOrder(size_t)
        bint newest(size_t&)
        bint oldest(size_t&)
        bint oldest_over(const P7CacheBudget&, uint64_t, size_t&)

cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7Split "davinci::port::p7::Split":
        vector[int64_t] stored
        vector[int64_t] flat
        cppbool refused
    cdef cppclass P7Rings "davinci::port::p7::Rings":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes
        vector[int64_t] cell
        vector[int64_t] owner
    cdef cppclass P7Tiles "davinci::port::p7::Tiles":
        vector[int64_t] offsets
        vector[int64_t] ids
    cdef cppclass CP7Rows "davinci::port::p7::Rows":
        CP7Rows(shared_ptr[CMergeAudit], const int64_t*, int64_t) except +
        vector[int64_t] clean(bint) except +
        vector[int64_t] present(const int64_t*, int64_t) except +
        vector[uint8_t] mask(const int64_t*, int64_t) except +
        vector[int64_t] measures(const int64_t*, int64_t) except +
        int64_t images(const int64_t*, int64_t) except +
        bint has_images(const int64_t*, int64_t) except +
        bint rectangles(const int64_t*, int64_t) except +
        vector[uint8_t] squares(const int64_t*, int64_t, bint) except +
        vector[uint8_t] window(const int64_t*, int64_t, int, bint, int64_t,
                               bint, int64_t, bint, bint, cppbool&) except +
        P7Split decide(const int64_t*, int64_t, const uint8_t*, int64_t,
                       int, bint, double) except +
        vector[uint8_t] join_flags(const int64_t*, int64_t, const uint8_t*, int64_t) except +
        vector[uint8_t] join_flags(const int64_t*, int64_t, const vector[const uint8_t*]&) except +
        bint lengths_kept(const int64_t*, int64_t, bint, int64_t, bint, int64_t, bint, bint) except +
        vector[int64_t] shrink_survivors(const int64_t*, int64_t, int64_t, int64_t) except +
        int64_t max_span(const int64_t*, int64_t) except +
    vector[int32_t] p7_c_narrow "davinci::port::p7::narrow"(const vector[int64_t]&) except +
    vector[int32_t] p7_narrow_column "davinci::port::p7::narrow"(const int64_t*, int64_t) except +
    int64_t p7_c_narrow_teams "davinci::port::p7::narrow_teams"()
    vector[int64_t] p7_c_starts "davinci::port::p7::starts"(const int64_t*, int64_t) except +
    vector[int64_t] p7_c_take "davinci::port::p7::take"(const int64_t*, int64_t, const int64_t*, int64_t) except +
    vector[int64_t] p7_c_choose "davinci::port::p7::choose"(const int64_t*, int64_t, const uint8_t*, bint) except +
    int64_t p7_c_count "davinci::port::p7::row_count"(const int64_t*, int64_t, const int64_t*, int64_t) except +
    vector[int64_t] p7_c_boxes "davinci::port::p7::ring_boxes"(const int64_t*, const int64_t*, int64_t,
                                                             const int64_t*, int64_t) except +
    vector[int64_t] p7_c_cover "davinci::port::p7::cover_boxes"(const int64_t*, const int64_t*, int64_t,
                                                             const int64_t*, int64_t) except +
    vector[int64_t] p7_c_rings "davinci::port::p7::box_rings"(const int64_t*, int64_t) except +
    P7Tiles p7_c_tiles "davinci::port::p7::boxes_by_tile"(const int64_t*, int64_t, const int64_t*, int64_t,
                                                        const int64_t*, int64_t, int64_t) except +
    vector[int64_t] p7_c_reached "davinci::port::p7::reached_cells"(const int64_t*, int64_t, const int64_t*,
                                                                 int64_t, int64_t, int64_t, int64_t) except +
    P7Rings p7_c_gather "davinci::port::p7::gather"(const int64_t*, const int64_t*, int64_t,
                                                  const int64_t*, const int64_t*, const int64_t*,
                                                  const int64_t*, int64_t, const int64_t*, int64_t, vector[int64_t]*) except +

cdef extern from "port/stream/result_column.hpp" namespace "davinci::port::stream":
    TypedSpan take_mask(vector[uint8_t]&) except +

cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7":
    pair[TypedSpan, TypedSpan] p7_halves "davinci::port::p7::halves"(vector[int64_t]&) except +
    pair[TypedSpan, TypedSpan] p7_halves "davinci::port::p7::halves"(vector[uint8_t]&) except +

cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7Variants "davinci::port::p7::Variants":
        vector[int64_t] cell
        vector[int64_t] code
        vector[int64_t] ident
        vector[int64_t] nvid
        vector[uint8_t] ortho
        vector[uint8_t] identity
        vector[uint8_t] exact
        vector[uint8_t] quarter
        vector[uint8_t] mirror
        vector[double] angle
        vector[double] mag
        vector[uint8_t] nonmirror
    P7Variants p7_c_variants "davinci::port::p7::variants"(const int64_t*, const double*, const double*,
                                                          const uint8_t*, int64_t, int64_t) except +
    void p7_c_level_check "davinci::port::p7::level_check"(const int64_t*, int64_t, int64_t,
                                                          const int64_t*, const int64_t*, int64_t, int64_t) except +

cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    vector[uint8_t] p7_c_window "davinci::port::p7::window_mask"(const int64_t*, int64_t, bint, int64_t,
                                                               bint, int64_t, bint, bint) except +
    bint p7_c_equal "davinci::port::p7::all_equal"(const int64_t*, int64_t, int64_t) except +
    vector[int64_t] p7_c_edges "davinci::port::p7::edge_variants"(const int64_t*, int64_t, const int64_t*,
                                                                 int64_t, const int64_t*, int64_t, bint) except +
    int64_t p7_c_median "davinci::port::p7::median_box_area"(const int64_t*, const int64_t*, int64_t,
                                                            const int64_t*, const int64_t*, int64_t) except +

cdef extern from "port/p7/rows.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7Stream "davinci::port::p7::Stream":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes
    cdef cppclass CP7Zone "davinci::port::p7::Zone":
        CP7Zone(const int64_t*, int64_t, int64_t, int64_t) except +
        vector[uint8_t] meets(const int64_t*, int64_t) except +
        P7Stream select(const int64_t*, const int64_t*, int64_t, const int64_t*,
                        int64_t, const CP7Zone*) except +
    vector[int64_t] p7_c_classify "davinci::port::p7::classified_boxes"(
        const int64_t*, const int64_t*, int64_t, const int64_t*, int64_t, bint, int64_t, int64_t) except +
    vector[int64_t] p7_c_unique "davinci::port::p7::unique_records"(
        const vector[const int64_t*]&, int64_t) except +
    vector[int64_t] p7_c_pack "davinci::port::p7::pack_columns"(
        const vector[const int64_t*]&, int64_t) except +
    vector[int64_t] p7_c_concat "davinci::port::p7::concatenate"(
        const vector[const int64_t*]&, const vector[int64_t]&) except +
    vector[int64_t] p7_c_union "davinci::port::p7::union_rows"(
        const int64_t*, int64_t, const int64_t*, int64_t) except +
    cdef cppclass P7PairTables "davinci::port::p7::PairTables":
        vector[int64_t] first
        vector[int64_t] second
    P7PairTables p7_c_owned_pairs "davinci::port::p7::owned_pairs"(
        const int64_t*, const int64_t*, int64_t, const int64_t*) except +
    vector[int64_t] p7_c_pair_result "davinci::port::p7::pair_result"(
        const int64_t*, const int64_t*, int64_t) except +
    vector[int64_t] p7_c_near_boxes "davinci::port::p7::near_boxes"(
        const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t) except +
    int64_t p7_c_owned_count "davinci::port::p7::owned_box_count"(
        const int64_t*, int64_t, const int64_t*) except +
    vector[int64_t] p7_c_grown "davinci::port::p7::grown_boxes"(
        const int64_t*, int64_t, int64_t) except +

cdef extern from "port/p7/cover.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7TableView "davinci::port::p7::TableView":
        const int64_t* x
        const int64_t* y
        const int64_t* first
        const int64_t* sizes
        const int64_t* cell
        const int64_t* owner
        int64_t vertices
        int64_t rows
    vector[int64_t] p7_c_constant "davinci::port::p7::constant"(int64_t, int64_t) except +
    cppclass P7TableColumns "davinci::port::p7::TableColumns":
        void bind(const void* const*, const int64_t*) except +
        P7TableView read(vector[StreamBuffer]&) except +
    cdef cppclass P7CellResolution "davinci::port::p7::CellResolution":
        P7Rings pieces
        vector[int64_t] flat
        cppbool has_pieces
    cdef cppclass CP7CellCuts "davinci::port::p7::CellCuts":
        CP7CellCuts(uint32_t, const P7TableView&, const int64_t*, int64_t,
                    const P7TableView&, bint) except +
        P7Rings queries
        vector[int64_t] of_row
        vector[int64_t] covered() except +
        P7CellResolution resolve(const uint8_t*, int64_t) except +
        int64_t count()
    vector[uint8_t] p7_c_relation_union "davinci::port::p7::relation_union"(
        const vector[const uint8_t*]&, int64_t) except +
    vector[uint8_t] p7_c_covered_bits "davinci::port::p7::covered_bits"(
        const uint8_t*, int64_t, const int64_t*, int64_t) except +
    bint p7_c_needs_wide "davinci::port::p7::stream_needs_wide"(
        const int64_t*, const int64_t*, int64_t, bint) except +
    bint p7_c_outside "davinci::port::p7::all_outside"(
        const uint8_t*, int64_t, const int64_t*, int64_t) except +
    vector[uint8_t] p7_c_bytes "davinci::port::p7::byte_column"(int64_t, uint8_t) except +
    vector[int64_t] p7_c_bit_rows "davinci::port::p7::bit_rows"(const uint8_t*, int64_t, uint8_t) except +
    bint p7_c_contained "davinci::port::p7::boxes_contained"(
        const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*) except +
    vector[int64_t] p7_c_areas "davinci::port::p7::signed_areas"(const P7TableView&) except +
    bint p7_c_has_area "davinci::port::p7::has_placed_area"(
        const P7TableView&, const int64_t*, int64_t) except +
    bint p7_c_flat_share "davinci::port::p7::flat_share_exceeded"(
        const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t, double) except +

cdef extern from "port/p7/command_columns.hpp" namespace "davinci::port::p7" nogil:
    cppclass P7RingColumns "davinci::port::p7::RingColumns":
        TypedSpan x, y, sizes, first, cell, owner
    P7RingColumns p7_take_ring_columns "davinci::port::p7::take_ring_columns"(P7Rings&, cppbool) except +

cdef extern from "port/p7/tiles.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7TilePairs "davinci::port::p7::TilePairs":
        P7PairTables pairs
        int64_t tiles
    cdef cppclass P7TileBatch "davinci::port::p7::TileBatch":
        vector[int64_t] bounds
        vector[int64_t] boxes
        vector[int64_t] near
    cdef cppclass CP7TileCursor "davinci::port::p7::TileCursor":
        CP7TileCursor(CMergeAudit&, const uint8_t*, int64_t, int64_t,
                      const int64_t*, int64_t, bint, int64_t, int64_t,
                      bint, int64_t, int64_t, int64_t) except +
        bint next(P7TileBatch&) except +
        vector[int64_t] gather() except +
        int64_t count() except +
        P7TilePairs check(CPolygonSet&, uint32_t, const CCheckOptions&, bint,
                          int64_t, int64_t, int64_t, bint, CPolygonSet*) except +

cdef extern from "port/p7/frames.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7FrameResult "davinci::port::p7::FrameResult":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] first
        vector[int64_t] sizes
        vector[int64_t] owner
        vector[uint8_t] hole
        bint changed

cdef extern from "port/p7/command_columns.hpp" namespace "davinci::port::p7" nogil:
    cppclass P7FrameColumns "davinci::port::p7::FrameColumns":
        void bind(const void* const*, const int64_t*, cppbool, cppbool) except +
        cppbool wide
    P7FrameResult p7_c_merge_frames "davinci::port::p7::merge_columns"(
        const P7FrameColumns&, const int64_t*, const int64_t*, int64_t, int64_t, int64_t) except +
    P7FrameResult p7_c_resolve_frames "davinci::port::p7::resolve_columns"(
        const P7FrameColumns&, const uint8_t*, int64_t, const int64_t*, int64_t, int64_t, int64_t) except +
    vector[uint8_t] p7_c_ccw "davinci::port::p7::orient_columns"(const P7FrameColumns&) except +
    TypedSpan p7_frame_owners "davinci::port::p7::frame_owners"(const vector[int64_t]&) except +
    void p7_export_frame_owners "davinci::port::p7::export_frame_owners"(const vector[int64_t]&, uint32_t*) noexcept

cdef extern from "port/p7/join.hpp" namespace "davinci::port::p7" nogil:
    cdef cppclass P7JoinCarrier "davinci::port::p7::JoinCarrier":
        unique_ptr[CPolygonSet] rows
        unique_ptr[CPolygonSet] merged
        int64_t images
        int64_t operands
    cdef cppclass CP7NearJoin "davinci::port::p7::NearJoin":
        CP7NearJoin(CMergeAudit&, const uint8_t*, int64_t, int64_t, CPolygonSet&, uint32_t,
                     int64_t, int64_t, int64_t, bint, int64_t, int64_t, int64_t) except +
        void add(const int64_t*, const int64_t*, int64_t, const int64_t*, int64_t) except +
        int prepare() except +
        P7JoinCarrier finish() except +

cdef extern from "port/p7/cover.hpp" namespace "davinci::port::p7" nogil:
    bint p7_c_coordinates_fit "davinci::port::p7::coordinates_fit"(
        const int64_t*, const int64_t*, int64_t, int64_t, int64_t) except +

cdef extern from "port/p7/command_columns.hpp" namespace "davinci::port::p7" nogil:
    cppclass P7SignedParts "davinci::port::p7::SignedRegions":
        void bind(vector[CRegionHandle], vector[int64_t]) except +
        string area() except +
        cppbool windows(const CWindowGrid&, vector[int64_t]&) except +

# -- _port_p8.pxi
cdef extern from "port/p8/columns.hpp" namespace "davinci::port::p8" nogil:
    cdef cppclass P8Column "davinci::port::p8::Column":
        const void* data
        int64_t size
        int64_t stride
        int type
        int64_t integer(int64_t) except +
    cdef cppclass P8Buffer "davinci::port::p8::Buffer":
        int64_t size
        int type
        int64_t integer(int64_t) except +
        void* data()
    TypedSpan buffer_span(const shared_ptr[P8Buffer]&) except +
    P8Column admitted_column(const CheckedView&) except +
    P8Column false_column(int64_t) noexcept
    P8Column buffer_column(const P8Buffer&) noexcept
    shared_ptr[P8Buffer] native_byte_order(P8Column) except +
    shared_ptr[P8Buffer] p8_convert "davinci::port::p8::convert"(P8Column, int, P8Column, bint) except +
    int64_t p8_convert_team_count "davinci::port::p8::convert_teams"()
    shared_ptr[P8Buffer] p8_sequence "davinci::port::p8::sequence"(int64_t, int, int64_t, bint) except +
    shared_ptr[P8Buffer] p8_offsets "davinci::port::p8::offsets"(P8Column) except +
    int64_t p8_reduce "davinci::port::p8::reduction"(P8Column, bint) except +
    bint p8_fits "davinci::port::p8::fits"(P8Column, int) except +
    vector[shared_ptr[P8Buffer]] p8_facts "davinci::port::p8::polygon_facts"(P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_gather "davinci::port::p8::gather_rings"(P8Column, P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_boxes "davinci::port::p8::local_boxes"(P8Column, P8Column, P8Column, P8Column, int64_t) except +
    vector[shared_ptr[P8Buffer]] p8_graph_cols "davinci::port::p8::graph_columns"(P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_graph "davinci::port::p8::graph_info"(P8Column, P8Column, int64_t, P8Column) except +
    shared_ptr[P8Buffer] p8_scope "davinci::port::p8::scoped_rows"(P8Column, P8Column, P8Column) except +

    vector[shared_ptr[P8Buffer]] p8_matrix "davinci::port::p8::matrix_info"(P8Column, P8Column, P8Column, P8Column, int64_t) except +
    shared_ptr[P8Buffer] p8_rows "davinci::port::p8::checked_rows"(P8Column, int64_t) except +
    shared_ptr[P8Buffer] p8_tops "davinci::port::p8::top_rows"(P8Column, int64_t) except +

    int64_t p8_max "davinci::port::p8::maximum"(P8Column) except +
    shared_ptr[P8Buffer] p8_names "davinci::port::p8::name_rows"(const vector[string]&, const string&) except +
    vector[shared_ptr[P8Buffer]] split_packed_pairs(const CP4PairPayload&, int64_t, int, const P8Column*, int, bint) except +
    vector[shared_ptr[P8Buffer]] p8_split "davinci::port::p8::split_pairs"(const vector[P8Column]&, P8Column, P8Column, int) except +
    vector[shared_ptr[P8Buffer]] p8_transform "davinci::port::p8::transform_points"(P8Column, P8Column, double, double, bint, int64_t, int64_t) except +
    shared_ptr[P8Buffer] p8_round "davinci::port::p8::rounded_column"(P8Column, int, bint, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] p8_box_ring "davinci::port::p8::box_ring"(const vector[int64_t]&, int) except +
    bint p8_equal "davinci::port::p8::equal_columns"(P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_numpy_take "davinci::port::p8::numpy_take"(P8Column, P8Column, int) except +
    int first_box_outside(const vector[shared_ptr[P8Buffer]]&, int64_t) except +
    bint inside_label_window(P8Column, int64_t) except +
    bint p8_invariant "davinci::port::p8::invariant"(P8Column, P8Column, bint, bint, bint) except +
    vector[shared_ptr[P8Buffer]] p8_point_boxes "davinci::port::p8::point_boxes"(P8Column, P8Column, int64_t, int64_t, int64_t, int64_t) except +
    shared_ptr[P8Buffer] p8_missing "davinci::port::p8::missing_column"(int64_t) except +
    vector[shared_ptr[P8Buffer]] p8_implicit "davinci::port::p8::implicit_edges"(P8Column, P8Column, P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_zip "davinci::port::p8::zip_points"(P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_dense "davinci::port::p8::dense_entries"(const vector[P8Column]&, P8Column, P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_reverse "davinci::port::p8::reverse_rings"(P8Column, P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_area_weights "davinci::port::p8::area_weights"(const vector[P8Column]&, int64_t, int64_t) except +
    vector[int64_t] p8_union_boxes "davinci::port::p8::union_boxes"(const vector[vector[int64_t]]&) except +
    vector[shared_ptr[P8Buffer]] p8_cell_seed "davinci::port::p8::cell_box_seed"(const vector[P8Column]&, const vector[P8Column]&) except +
    cdef cppclass P8ProbeWrite "davinci::port::p8::ProbeWrite":
        int64_t nanoseconds
        int error
    P8ProbeWrite p8_write_probe "davinci::port::p8::write_probe"(int, int64_t, int64_t) except +

cdef extern from "port/p8/name_input.hpp" namespace "davinci::port::p8":
    vector[string] encoded_names(object) except +

cdef extern from "port/p8/payload_columns.hpp" namespace "davinci::port::p8" nogil:
    void append_numbers(vector[double]&, size_t, const vector[double]*) except +
    void append_text(vector[string]&, vector[uint8_t]&, size_t,
                     const vector[string]*, const vector[uint8_t]*) except +
    void check_groups(const int64_t*, size_t, int64_t) except +
    void max_numbers(const vector[double]&, const int64_t*, size_t, size_t, vector[double]&) except +
    void max_text(const vector[string]&, const vector[uint8_t]&, const int64_t*, size_t, size_t,
                  vector[string]&, vector[uint8_t]&) except +
    vector[int64_t] first_contributors(const vector[int64_t]&, const vector[int64_t]&) except +
    void import_numbers(P8Column, vector[double]&) except +
    vector[shared_ptr[P8Buffer]] tagged_store(
        const vector[string]&, const vector[size_t]&, const vector[int]&, const vector[vector[double]]&,
        const vector[vector[string]]&, const vector[vector[uint8_t]]&, int64_t, P8Column, bint) except +
    void masked_numbers(const double*, const uint8_t*, vector[double]&)
    size_t next_invalid_text(const vector[string]&, size_t)
    bint valid_text(const vector[string]&)

cdef extern from "port/p8/notes.hpp" namespace "davinci::port::p8" nogil:
    void p8_gather_props "davinci::port::p8::gather_properties"(const vector[vector[double]]&, const vector[vector[string]]&, const vector[vector[uint8_t]]&, int64_t, P8Column, vector[vector[double]]&, vector[vector[string]]&, vector[vector[uint8_t]]&, bint) except +
    string p8_escape_note "davinci::port::p8::escape_note_text"(const string&) except +
    vector[shared_ptr[P8Buffer]] p8_pack_rows "davinci::port::p8::pack_note_rows"(const vector[vector[string]]&, P8Column, bint) except +
    shared_ptr[P8Buffer] p8_note_buffer "davinci::port::p8::note_buffer"(P8Column, int, const vector[int64_t]&, const vector[int64_t]&, int64_t, bint) except +
    vector[shared_ptr[P8Buffer]] p8_pack "davinci::port::p8::pack_encoded"(const vector[string]&, P8Column, P8Column, bint) except +
    vector[string] p8_strings "davinci::port::p8::select_strings"(const vector[string]&, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_plain_notes "davinci::port::p8::plain_notes"(const vector[string]&, const vector[uint8_t]&, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] p8_tagged "davinci::port::p8::tagged_notes"(const vector[string]&, const vector[P8Column]&, const vector[vector[string]]&, const vector[vector[uint8_t]]&, const vector[int]&, int64_t, P8Column, bint) except +

cdef extern from "port/p8/calibration.hpp" namespace "davinci::port::p8" nogil:
    vector[string] p8_calibration_widths "davinci::port::p8::calibration_widths"(const string&) except +
    vector[vector[size_t]] p8_calibration_orders "davinci::port::p8::calibration_orders"(size_t) except +
    string p8_calibration_median "davinci::port::p8::calibration_median"(const vector[string]&) except +
    string p8_calibration_select "davinci::port::p8::calibration_select"(
        const vector[string]&, const vector[string]&, const string&, bint, const string&, const string&) except +
    ctypedef int (*P8FormatProbe)(void*, int64_t, int64_t, int64_t*, uint64_t*) noexcept
    cdef cppclass P8FormatMeasurements "davinci::port::p8::FormatMeasurements":
        vector[int64_t] widths
        vector[vector[int64_t]] samples
        vector[int64_t] medians
        uint64_t bytes
        bint ok
    P8FormatMeasurements p8_calibration_measure "davinci::port::p8::calibration_measure"(
        const vector[int64_t]&, int64_t, P8FormatProbe, void*) except +

cdef extern from "port/p8/preparation.hpp" namespace "davinci::port::p8" nogil:
    vector[string] calibration_integers(P8Column) except +
    vector[int64_t] calibration_candidates(P8Column) except +
    string select_measurements(const P8FormatMeasurements&, bint, const string&, const string&) except +

cdef extern from "port/p8/calibration.hpp" namespace "davinci::port::p8" nogil:
    string p8_calibration_availability "davinci::port::p8::calibration_availability"(const vector[string]&) except +
    string p8_calibration_cap "davinci::port::p8::calibration_cap"(const string&, const string&, const string&) except +
    string p8_calibration_required "davinci::port::p8::calibration_required"(const string&, const string&) except +
    string p8_calibration_rate "davinci::port::p8::calibration_rate"(const string&, const string&, const string&) except +

cdef extern from "port/p8/builders.hpp" namespace "davinci::port::p8" nogil:
    string p8_length_dbu "davinci::port::p8::length_dbu"(const string&, const string&) except +
    vector[shared_ptr[P8Buffer]] p8_attributed_rows "davinci::port::p8::attributed_rows"(P8Column, P8Column, int64_t, bint) except +
    vector[shared_ptr[P8Buffer]] p8_generated_rows "davinci::port::p8::generated_rows"(P8Column, P8Column, P8Column, P8Column, P8Column, int) except +

cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    void p8_expression_kind "davinci::port::p4::value_kind"(CP4Column&, bint, bint, bint)
    bint p8_expression_scalar "davinci::port::p4::scalar_value"(const CP4Column&)
    bint p8_expression_boolean "davinci::port::p4::boolean_value"(const CP4Column&)

cdef extern from "port/p8/preparation.hpp" namespace "davinci::port::p8" nogil:
    CP4Column expression_numbers(P8Column) except +
    TypedSpan expression_truth_span(const CP4Column&, int64_t) except +
    void export_expression_bools(const CP4Column&, uint8_t*) noexcept
    int bind_expression_input(CP4Program&, const string&, const CP4Column&) except +

cdef extern from "port/p8/expression_python.hpp" namespace "davinci::port::p8":
    CP4Column import_expression_objects(object, size_t, bint, bint) except +
    object expression_text_item(const CP4Column&, size_t) except +
    void export_expression_text(const CP4Column&, object) except +

cdef extern from "port/p8/preparation.hpp" namespace "davinci::port::p8" nogil:
    vector[shared_ptr[P8Buffer]] p8_selection "davinci::port::p8::selection_rows"(P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_members "davinci::port::p8::array_members"(const vector[P8Column]&) except +
    vector[shared_ptr[P8Buffer]] p8_bent "davinci::port::p8::bent_placements"(const vector[P8Column]&, const vector[P8Column]&, const vector[P8Column]&, int64_t) except +
    shared_ptr[P8Buffer] p8_edge_windows "davinci::port::p8::edge_windows"(P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_split_masks "davinci::port::p8::split_masks"(P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_split_combine "davinci::port::p8::split_combine"(P8Column, P8Column, P8Column) except +
    shared_ptr[P8Buffer] p8_wanted_rows "davinci::port::p8::wanted_rows"(P8Column, P8Column) except +
    vector[shared_ptr[P8Buffer]] p8_queries "davinci::port::p8::prepare_queries"(P8Column, P8Column, P8Column) except +
    string p8_placed_points "davinci::port::p8::placed_points"(P8Column, P8Column, P8Column) except +

# -- _port_generate.pxi
cdef extern from "port/commands/generate.hpp" namespace "davinci::port::commands" nogil:
    int64_t gen_top_variant "davinci::port::commands::top_variant"(P8Column, int64_t) except +
    vector[shared_ptr[P8Buffer]] gen_attributed "davinci::port::commands::attributed_columns"(
        P8Column, P8Column, P8Column, int64_t, bint, bint, bint) except +
    vector[shared_ptr[P8Buffer]] gen_owner "davinci::port::commands::owner_columns"(
        P8Column, P8Column, bint, bint) except +

cdef extern from "port/commands/generate.hpp" namespace "davinci::port::commands" nogil:
    vector[shared_ptr[P8Buffer]] gen_drawn "davinci::port::commands::drawn_edges"(
        P8Column, P8Column, P8Column, P8Column, bint) except +

# -- _port_resources.pxi
cdef extern from "port/runtime/resources.hpp" namespace "davinci::port::runtime":
    const int64_t c_heap_trim_floor "davinci::port::runtime::heap_trim_floor"
    const double c_heap_min_command_s "davinci::port::runtime::heap_min_command_s"

    cdef cppclass CHeapStatistics "davinci::port::runtime::HeapStatistics":
        uint64_t trims
        uint64_t released
        double seconds

    cdef cppclass CHeapTrim "davinci::port::runtime::HeapTrim":
        cppbool ran
        int64_t resident
        uint64_t released
        double seconds

    cdef cppclass CHeapResources "davinci::port::runtime::HeapResources":
        CHeapResources() except +
        void use_samples(vector[int64_t], int64_t) except +
        int64_t resident_bytes(const string&) except +
        uint64_t growth(int64_t)
        CHeapTrim trim(const string&, int64_t) except +
        CHeapTrim release(const string&, long double) except +
        CHeapTrim after_command(const string&, double) except +
        CHeapStatistics stats()
        int64_t baseline()
        size_t reads()
        size_t trim_calls()
        cppbool sampled()

    cdef cppclass CHostFreeReading "davinci::port::runtime::HostFreeReading":
        int64_t bytes
        cppbool extended
        cppbool has_current
        string current
        string ceiling

    ctypedef int (*CResourceCgroupDecoder "davinci::port::runtime::CgroupDecoder")(
        const string&, string&, cppbool) except -1
    CHostFreeReading c_resource_host_free "davinci::port::runtime::resource_host_free"(
        const string&, CResourceCgroupDecoder) except +*
    int64_t c_resource_wide_allowance "davinci::port::runtime::resource_wide_allowance"(
        const string&, const string&, int64_t) except +

cdef extern from "port/runtime/resources.hpp" namespace "davinci::port::runtime":
    cdef cppclass CProfileCache "davinci::port::runtime::ProfileCache":
        void lock() except + nogil
        void unlock() noexcept nogil
        Py_ssize_t lookup_key(const string&) const
        size_t intern_key(const string&) except +
        vector[string] keys_in_order() except +
        shared_ptr[CMachineProfile] find(size_t) const
        void publish(size_t, shared_ptr[CMachineProfile]) except +
    shared_ptr[CMachineProfile] run_probe(const shared_ptr[CMachineProfile]&, const CProbeOptions&,
                                          string&, string&) except + nogil
    int profile_threads(const CMachineProfile&)
    int64_t profile_bytes(const CMachineProfile&)
    const string& profile_cache_path(const CMachineProfile&)
    int budget_threads(const CResourceBudget&)
    int64_t budget_bytes(const CResourceBudget&)
    cppbool budget_gpu(const CResourceBudget&)
    vector[size_t] usable_positions(const CResourceBudget&) except +

cdef extern from "machine/resources.hpp":
    string profile_section_json "davinci::machine::profile_section_json" (
        const CMachineProfile&, const string&) except +
    string budget_section_json "davinci::machine::budget_section_json" (
        const CResourceBudget&, const string&) except +
    CResourceBudget owned_plan_resources "davinci::machine::plan_resources" (
        const CMachineProfile&, const CResourceRequest&) except + nogil

cdef extern from "machine/math.hpp":
    unique_ptr[CRouter] owned_make_router "davinci::machine::math::make_router" (
        const CMachineProfile&, const CResourceBudget&, const CRouterOptions&) except + nogil

cdef extern from *:
    """
    #include <algorithm>
    #include <vector>
    static PyObject* gather_device_snapshot(PyObject* devices, const std::vector<std::size_t>& positions) {
        PyObject* selected = PyList_New(static_cast<Py_ssize_t>(positions.size()));
        if (!selected) return nullptr;
        Py_ssize_t index = 0;
        const bool complete = std::all_of(positions.begin(), positions.end(), [&](std::size_t source) {
            PyObject* row = PyList_GetItem(devices, static_cast<Py_ssize_t>(source));
            if (!row) return false;
            Py_INCREF(row);
            PyList_SET_ITEM(selected, index++, row);
            return true;
        });
        if (!complete) { Py_DECREF(selected); return nullptr; }
        return selected;
    }
    """
    object gather_device_snapshot(object, const vector[size_t]&)

cdef extern from "port/runtime/resources.hpp" namespace "davinci::port::runtime":
    cdef cppclass CMemoryReading "davinci::port::runtime::MemoryReading":
        int64_t bytes
        int64_t page_size
        cppbool missing
        string text

    CMemoryReading memory_box(const string&, CResourceCgroupDecoder) except +*
    CMemoryReading resident_reading(const string&, cppbool) except +
    int64_t cap_memory(int64_t, double)
    double ceiling_bytes(double)
    uint64_t remaining_bytes(double, int64_t)
    string wide_remaining(const string&, const string&) except +
    string wide_page_bytes(string, uint64_t) except +
    string forms_cache_key(const CResourceBudget&, const string&, const string&) except +
    int remove_forms_cache(const string&)

# -- _port_storage.pxi
cdef extern from "port/owners/store_payload.hpp" namespace "davinci::port::owners":
    cppclass OriginFlag:
        cppbool value
        cppbool dynamic

cdef extern from "port/owners/store_payload.hpp" namespace "davinci::port::owners":
    enum class RowSource:
        Polygon
        Edge
        Pair
        Text
        Unknown

    RowSource row_source(string_view) noexcept

    cppclass StoreColumn:
        StoreColumn() noexcept
        const void* data
        ptrdiff_t count
        ptrdiff_t width
        ptrdiff_t stride
        cppbool writable
        cppbool private_header
        void bind(const CheckedView&)
        void inherit(const StoreColumn&)
        string format
        void own(shared_ptr[void])
        void own_p8 "own"(shared_ptr[P8Buffer])

    enum class Stream:
        X
        Y
        Sizes
        Offsets
        Variants

    enum class TableKind:
        Polygon
        Edge
        Pair
        Text

    cppclass StoredTable:
        StoredTable(size_t) except +
        void set(size_t, const shared_ptr[StoreColumn]&) except +

    cppclass StoreIdentity:
        void set_number(size_t, int64_t)
        int64_t get_number(size_t) const
        void set_source(RowSource)
        RowSource get_source() const

    cppclass StoredPayload:
        StoreIdentity identity
        OriginFlag original
        uintptr_t x_width_domain
        void set_stream(Stream, const shared_ptr[StoreColumn]&)
        void set_table(TableKind, const shared_ptr[StoredTable]&)
        ptrdiff_t row_count() const
        cppbool deep_rows
        cppbool edge_resolved
        cppbool in_cells

    cppclass Reservation:
        int64_t count
        cppbool described
        cppbool needs_build() const
        @staticmethod
        cppbool forwards(string_view)

cdef extern from *:
    """
    static std::shared_ptr<void> store_exporter_pin(PyObject* exporter) {
        Py_INCREF(exporter);
        return std::shared_ptr<void>(exporter, [](void* p) {
            PyGILState_STATE state = PyGILState_Ensure();
            Py_DECREF(static_cast<PyObject*>(p));
            PyGILState_Release(state);
        });
    }
    """
    shared_ptr[void] store_exporter_pin(object exporter) except +

cdef extern from "port/owners/store.hpp" namespace "davinci::port::owners":
    ctypedef shared_ptr[void] StorageHandle "davinci::port::owners::Handle"
    cppclass Description:
        int64_t layer
        int64_t datatype
        int64_t count
        unsigned kind
        cppbool has_count
        StorageHandle arguments

    cppclass ReadCursor:
        pass

    cppclass NativeLayerStore "davinci::port::owners::LayerStore":
        NativeLayerStore() except +
        int64_t issue() except +
        cppbool admit(int64_t, cppbool) except +
        void publish(int64_t, const StorageHandle&, const shared_ptr[StoredPayload]&) except +
        shared_ptr[StoredPayload] payload(int64_t) except +
        void set_truth(int (*)(const StorageHandle&) except -1)
        void set_keep_alive(void*, StorageHandle (*)(void*))
        void key(int64_t, const string&, const string&, const StorageHandle&, int64_t) except +
        int64_t reserve(const StorageHandle&) except +
        void describe(int64_t, const shared_ptr[Description]&) except +
        shared_ptr[Description] description(int64_t) except +
        StorageHandle take_builder(int64_t) except +
        StorageHandle record(int64_t) except +
        StorageHandle key_metadata(const string&, const string&) except +
        vector[StorageHandle] originals(const string&) except +
        StorageHandle original_x(uintptr_t, uintptr_t, cppbool, int (*)(const StorageHandle&, uintptr_t) except -1) except +*
        ReadCursor cursor() except +
        StorageHandle next_key(ReadCursor&, int64_t&) except +
        cppbool keys_empty() except +
        uint64_t key_revision() except +
        void drop_id(int64_t) except +
        vector[StorageHandle] candidates(const string&, int64_t) except +
        void drop(const string&, const string&) except +
        void drop_generated(int64_t) except +
        void count(int64_t, int64_t) except +
        void count_external(const string&, int64_t) except +
        int64_t claims_external(const string&) except +
        void set_wait_hooks(void* (*)() noexcept, void (*)(void*) noexcept)
        cppbool is_reserved(int64_t) except +
        cppbool is_live(int64_t) except +
        int64_t claims(int64_t) except +
        size_t backlog() except +
        void clear() except +
        size_t size() except +
        size_t built_size() except +
        int64_t next_id() except +

cdef extern from *:
    """
    static void* storage_leave_gil() noexcept { return PyEval_SaveThread(); }
    static void storage_enter_gil(void* thread) noexcept {
        PyEval_RestoreThread(static_cast<PyThreadState*>(thread));
    }
    static std::shared_ptr<void> storage_keep_alive(void* object) {
        Py_INCREF(static_cast<PyObject*>(object));
        return {object, [](void* pin) { Py_DECREF(static_cast<PyObject*>(pin)); }};
    }
    static std::shared_ptr<void> storage_handle(PyObject* token, void (*release)(void*)) {
        Py_INCREF(token);
        return std::shared_ptr<void>(token, release);
    }
    """
    void* storage_leave_gil() noexcept
    void storage_enter_gil(void*) noexcept
    StorageHandle storage_keep_alive(void*)
    StorageHandle storage_handle(object, void (*)(void*) noexcept) except +

# -- _port_device.pxi
cdef extern from "port/runtime/device_policy.hpp" namespace "davinci::port::runtime":
    cdef enum class DistanceOffer:
        BelowThreshold
        HostFallback
        CheckLane

    ctypedef int (*LanePredicate)(object) except -1
    ctypedef object (*LaneSubmit)(object, object, object, object, cppbool)
    ctypedef object (*LanePairsSubmit)(object, object, object, object, object, cppbool)

    int _lane_admit_pairs "davinci::port::runtime::LanePolicy::admit_pairs"(
        cppbool, object, object, LanePredicate, LanePredicate) except -1
    object _lane_submit "davinci::port::runtime::LanePolicy::submit"(
        cppbool, cppbool&, LaneSubmit, object, object, object, object, cppbool) except +
    object _lane_submit_pairs "davinci::port::runtime::LanePolicy::submit"(
        cppbool, cppbool&, LanePairsSubmit, object, object, object, object, object, cppbool) except +

    cdef cppclass CLanePolicy "davinci::port::runtime::LanePolicy":
        cppbool begin_setup() noexcept
        @staticmethod
        size_t operand_edges(CPolygonSet&, CPolygonSet*) except +
        @staticmethod
        DistanceOffer distance_offer(CPolygonSet&, CPolygonSet*, int64_t, int) except +
        @staticmethod
        int64_t request_minimum(int64_t, int64_t, cppbool) noexcept
        @staticmethod
        int64_t budget_bytes(int64_t) noexcept

cdef extern from "port/runtime/device_policy.hpp" namespace "davinci::port::runtime":
    cdef cppclass CCommandCounts "davinci::port::runtime::CommandCounts":
        size_t record(const string&, cppbool) except +
        void undo_insert(const string&)
        uint64_t get(size_t) const
        void clear() noexcept
        uint64_t lookup(const string&) const
        uint64_t total() const

cdef extern from "Python.h":
    int Py_UNICODE_ISDECIMAL(unsigned int)

cdef extern from "port/runtime/device_policy.hpp" namespace "davinci::port::runtime":
    ctypedef int (*CLaneDecimalPredicate "davinci::port::runtime::DecimalPredicate")(unsigned) noexcept

    cdef cppclass CLaneWord "davinci::port::runtime::LaneWord":
        string text
        cppbool probe

    CLaneWord lane_selector_word(string, cppbool, CLaneDecimalPredicate) except +
    vector[string] lane_probe_keys(const CResourceBudget&) except +
    string lane_probe_selector(const CResourceBudget&) except +

cdef extern from "port/runtime/device_policy.hpp" namespace "davinci::port::runtime":
    ctypedef object (*RouteMethod)(object, object, object)
    object _host_scope_call "davinci::port::runtime::RouteHostGuard::call"(
        RouteMethod, object, object, object) except +

# -- _port_diagnostics.pxi
cdef extern from "port/runtime/statistics.hpp" namespace "davinci::port::runtime":
    cppclass CDiagnosticSlot "davinci::port::runtime::ReasonSlot":
        size_t index
        cppbool local

    cppclass CDiagnosticReasons "davinci::port::runtime::OperandReasons":
        size_t assign(uintptr_t, uintptr_t) except +
        size_t forget(uintptr_t, uintptr_t) noexcept
        CDiagnosticSlot resolve(const CDiagnosticReasons*, uintptr_t) noexcept

    cppclass CDiagnosticStats "davinci::port::runtime::CommandStatistics":
        CDiagnosticStats() noexcept
        cppbool sync_process() noexcept
        void count_event() noexcept
        cppbool add_bytes(int64_t) noexcept
        void add_seconds(double) noexcept
        uint64_t events() noexcept
        int64_t bytes() noexcept
        double seconds() noexcept

    ctypedef int (*DiagnosticTruth)(PyObject*) except -1
    ctypedef int (*DiagnosticEqual)(PyObject*, PyObject*) except -1
    PyObject* diagnostic_start_reason "davinci::port::runtime::CommandStatistics::start_reason"(
        PyObject*, PyObject*, PyObject*, PyObject*, DiagnosticTruth, DiagnosticEqual) except NULL

    double diagnostic_clock() noexcept

cdef extern from "port/runtime/statistics.hpp" namespace "davinci::port::runtime":
    ctypedef int (*CCommandSettingsSync "davinci::port::runtime::DiagnosticSync")() except -1
    cppclass CDiagnosticScope "davinci::port::runtime::CommandScope":
        cppbool active() noexcept
        double enter(CCommandSettingsSync) except -1
        cppbool leave() noexcept
        size_t find(const string&) noexcept
        void append(const string&) except +
        void drop_index() noexcept

    cppclass CDiagnosticCost "davinci::port::runtime::FlatCost":
        uint64_t rows, points, bytes

    CDiagnosticCost diagnostic_region_cost(const CRegionHandle&) except +
    cppbool diagnostic_host_bytes(int64_t, int64_t, int64_t, int64_t&) noexcept
    cppbool diagnostic_region_bytes(int64_t, int64_t, int64_t&) noexcept

# -- _port_sp01.pxi
cdef extern from "port/p8/columns.hpp" namespace "davinci::port::p8":
    enum:
        I32, I64, U64, F64

cdef extern from "port/arrays/table.hpp" namespace "davinci::port::arrays":
    void bind_buffer(StoreColumn&, const shared_ptr[P8Buffer]&) except +
    P8Column stored_view(const StoreColumn&) noexcept
    cppclass EdgeField:
        cppbool same_rows
        int type
    enum class EdgeIssue:
        Valid
        Length
        PolygonId
        Coordinates
    EdgeIssue edge_schema(const EdgeField*) noexcept
    cppclass BoxScalar:
        int type
        int64_t integer
        uint64_t positive
        double real
    cppclass BoxRow:
        cppbool present
        BoxScalar corners[4]
    cppbool bbox_at(const StoredTable&, int64_t, BoxRow&) except +
    cppbool bbox_at(const P8Column*, int64_t, BoxRow&) except +

# -- _port_sp03.pxi
cdef extern from "port/arrays/labels.hpp" namespace "davinci::port::arrays":
    cppclass Sp03TextTable "davinci::port::arrays::TextTable":
        void bind(const vector[string]&) noexcept
        void select(P8Column) except +
        size_t size() noexcept
        vector[int64_t] matching(const string&, cppbool) except + nogil
        object export_strings()
    vector[int64_t] sp03_export_rows "davinci::port::arrays::matching_export"(
        object, object, object, cppbool, cppbool) except +

# -- _port_sp04.pxi
cdef extern from "port/arrays/label_boxes.hpp" namespace "davinci::port::arrays" nogil:
    cppclass Sp04Boxes "davinci::port::arrays::CheckedLabelBoxes":
        void build(P8Column, P8Column, int64_t, int64_t, int64_t, int64_t) except +
        void tidy(cppbool, HCoordinates&) except +
        vector[shared_ptr[P8Buffer]] corners

# -- _port_read.pxi
cdef extern from "port/layout/read.hpp" namespace "davinci::port::layout" nogil:
    enum class ReadAction:
        ReturnLayer
        TransformPolygons
        RefuseLabels
    ReadAction read_action(cppbool, cppbool, int64_t) noexcept

    cppclass LayoutRead:
        LayoutRead(TypedSpan, TypedSpan, int64_t, int64_t) except +
        TypedSpan candidates() except +
        void choose(const TypedSpan&) except +
        vector[shared_ptr[P8Buffer]] scoped_polygons(P8Column, P8Column, P8Column, P8Column, P8Column) except +
        void prepare_cell_graph() except +
        P5SparseGraph take_cell_graph() noexcept
        int64_t cell_count, cycle_count, first_stuck
        cppbool flat
        shared_ptr[P8Buffer] depth, reach

# -- _port_sp13.pxi
cdef extern from "port/connectivity/session.hpp" namespace "davinci::port::connectivity":
    cppclass DefaultSessions:
        shared_ptr[void] default_for_layout(uintptr_t) except +
        shared_ptr[void] default_for_layout(const OwnerToken&) except +

cdef extern from "port/nets/connectivity.hpp":
    cppclass ConnectivitySession "davinci::port::nets::ConnectivityState":
        shared_ptr[vector[P5NameRule]] rules(cppbool) noexcept
        void publish(shared_ptr[DefaultSessions], uintptr_t, shared_ptr[void]) except +
        void publish(shared_ptr[DefaultSessions], const OwnerToken&, shared_ptr[void]) except +
        int64_t find(uintptr_t)
        void register_layer(uintptr_t, uintptr_t, int64_t) except +
        void connect(int64_t, int64_t, cppbool) except +
        const cpp_set[pair[int64_t, int64_t]]& pairs(cppbool)
        const cpp_umap[uintptr_t, int64_t]& index()
        void clear()
        void invalidate(shared_ptr[Extraction]) noexcept
        @staticmethod
        cppbool has_nets(const void*) noexcept

cdef extern from "port/connectivity/session.hpp" namespace "davinci::port::connectivity":
    cppclass Extraction:
        shared_ptr[vector[TypedSpan]] labels
        int64_t count
        cpp_uset[int64_t] torn
        shared_ptr[void] cached(int64_t, unsigned) except +
        void remember(int64_t, unsigned, shared_ptr[void]) except +
        vector[shared_ptr[void]] values() except +

    TypedSpan label_slice(const CheckedView&, const int64_t*, size_t) except +
    TypedSpan geometry_column(shared_ptr[void], int64_t*, size_t) except +
    vector[pair[int64_t, int64_t]] stack_pairs(const cpp_set[pair[int64_t, int64_t]]&, int64_t) except +
    cppbool includes_pairs(const vector[pair[int64_t, int64_t]]&, const vector[pair[int64_t, int64_t]]&)

# -- _port_connect.pxi
cdef extern from "port/nets/connectivity.hpp" namespace "davinci::port::nets":
    enum class ConnectBase "davinci::port::nets::ConnectivityState::Base":
        None_ "davinci::port::nets::ConnectivityState::Base::None"
        Previous
        Current

    enum class ConnectCompose "davinci::port::nets::ConnectivityState::Compose":
        Keep
        Gather

    cppclass ConnectState "davinci::port::nets::ConnectivityState":
        @staticmethod
        cppbool joins(cppbool, cppbool) noexcept
        @staticmethod
        ConnectCompose compose(cppbool) noexcept
        @staticmethod
        ConnectBase extension_base(cppbool, cppbool, cppbool) noexcept
        @staticmethod
        cppbool same_prefix(PyObject* const*, size_t, PyObject* const*, size_t) noexcept
        @staticmethod
        cppbool any_deep(const uint8_t*, size_t) noexcept
        @staticmethod
        TypedSpan row_indices(int64_t) except + nogil
        @staticmethod
        vector[pair[uint32_t, uint32_t]] links(const vector[pair[int64_t, int64_t]]&, size_t) except +
        @staticmethod
        vector[TypedSpan] partition(const TypedSpan&, const vector[int64_t]&) except +
        @staticmethod
        TypedSpan copy_labels(const TypedSpan&, int64_t, int64_t) except +

# -- _port_placement.pxi
cdef extern from "port/layout/placement_view.hpp" namespace "davinci::port::layout" nogil:
    cppclass PlacementView:
        PlacementView(PlacementSnapshot, bint) except +
        PlacementSnapshot source
        vector[TypedSpan] matrix
        vector[shared_ptr[P8Buffer]] single, lattice
    CheckedView placement_admit "davinci::port::layout::admit"(const TypedSpan&) except +
    TypedSpan foreign_span(P8Column, shared_ptr[void], bint) except +
    vector[shared_ptr[P8Buffer]] placement_matrix "davinci::port::layout::variant_matrix"(
        P8Column, P8Column, P8Column, P8Column, int64_t) except +
    bint placement_identical "davinci::port::layout::identity_frames"(
        P8Column, const P8Buffer&, P8Column) except +

cdef extern from "port/layout/placement_view.hpp" namespace "davinci::port::layout":
    TypedSpan ring_column(const TypedSpan&, int, const TypedSpan*, bint) except +
    vector[TypedSpan] resolved_frames(const vector[TypedSpan]&, const TypedSpan&,
                                      const TypedSpan&, int64_t, int64_t) except +

# -- _port_distance_frames.pxi
cdef extern from "hier/distance_frames.hpp" namespace "davinci::hier::check_frames" nogil:
    void frame_copy_width "davinci::hier::check_frames::copy_width"(
        const int64_t*, size_t, int32_t*, size_t) except +
    void frame_export_field "davinci::hier::check_frames::export_field"[T](const vector[T]&, T*) noexcept
    int frame_size_patch "davinci::hier::check_frames::size_patch"(
        CPolygonSet&, int64_t, int64_t, int, uint32_t,
        CRingStream&, vector[uint32_t]&) except +

cdef extern from "hier/regular_frames.hpp" namespace "davinci::hier":
    void c_regular_frames "davinci::hier::resolve_regular_frames"(
        const CResolvePlan64&, const CResolveRows64&, uint64_t,
        const int64_t*, const int64_t*, int64_t, const double*, const double*,
        const uint8_t*, int64_t, int, CResolveAnswer64&) except + nogil

cdef extern from "hier/regular_frames.hpp" namespace "davinci::hier":
    cdef cppclass CRegularSelection "davinci::hier::RegularSelection":
        bint regular
        vector[int64_t] singles, arrays, parent, child
        vector[uint8_t] quarter, mirrors, used
        vector[double] angles, magnifications
    CRegularSelection c_retained_regular "davinci::hier::retained_regular_plan"(
        const CResolvePlan64&, const int64_t*, int64_t, const int64_t*, int64_t,
        const int64_t*, int64_t, const double*, const double*, const uint8_t*) except + nogil

cdef extern from "hier/distance_frames.hpp" namespace "davinci::hier":
    cdef cppclass CFrameCheckRows "davinci::hier::FrameCheckRows":
        pass
    vector[int64_t] c_regular_check "davinci::hier::regular_check_pairs"(
        const CResolvePlan64&, const CFrameCheckRows&, const CFrameCheckRows&,
        const int64_t*, int64_t, const double*, const double*, const uint8_t*,
        uint32_t, int64_t, const CCheckOptions&, bint, uint64_t) except + nogil
    void c_retained_halo "davinci::hier::retained_halo_pairs"(
        const CResolvePlan64&, const CFrameCheckRows&, const int64_t*, int64_t,
        int64_t, bint, vector[int64_t]&, vector[int64_t]&, vector[int64_t]&) except + nogil
    vector[int64_t] frame_join_views "davinci::hier::join_frame_pairs"(
        const CP4PairView&, const CP4PairView&, bint, uint64_t) except + nogil

cdef extern from "hier/distance_frames.hpp" namespace "davinci::hier::check_frames" nogil:
    CFrameCheckRows frame_row_view "davinci::hier::check_frames::frame_check_rows"(
        const int64_t*, const int64_t*, const int64_t*, const int64_t*, const int64_t*, int64_t, int64_t) noexcept
    void frame_pair_columns "davinci::hier::check_frames::pair_columns"(
        const vector[int64_t]&, cppbool, CP4PairColumns&) except +
    TypedSpan frame_retained_field "davinci::hier::check_frames::retained_field"(
        const int64_t*, size_t, const vector[int64_t]&, ColumnKind) except +

# -- _port_resolve.pxi
cdef extern from "port/hier/frame_resolver.hpp" namespace "davinci::port::hier" nogil:
    cppclass FrameResolver:
        void record(const CBentMergeStats&) noexcept
        uint64_t count(size_t) noexcept
        @staticmethod
        cppbool enough_copies(int64_t, int64_t, int64_t) noexcept
        @staticmethod
        cppbool other_first(int64_t, int64_t, int64_t, int64_t) noexcept
        @staticmethod
        cppbool all_exact(const vector[uint8_t]&) noexcept
        @staticmethod
        vector[uint32_t] unsigned_counts(const int64_t*, int64_t) except +
        @staticmethod
        vector[uint32_t] cell_variants(const int64_t*, int64_t, const int64_t*, int64_t) except +
        @staticmethod
        cppbool identity_cells(const int64_t*, const P8Buffer&, P8Column) except +

# -- _port_layer.pxi
ctypedef int (*LayerReleaseProbe)(void*) except -1

cdef extern from "port/owners/layer.hpp" namespace "davinci::port::owners" nogil:
    cppclass RowWindow:
        cppbool ascending
        int64_t first, last

    enum class LayerRelease "davinci::port::owners::LayerState::Release":
        Defer
        Keep
        DropReference
        DropOwner

    cppclass LayerState:
        @staticmethod
        LayerRelease forget(cppbool, void*, LayerReleaseProbe, LayerReleaseProbe) except <LayerRelease>-1
        @staticmethod
        vector[shared_ptr[P8Buffer]] rectangle(const vector[int64_t]&, int) except +
        @staticmethod
        shared_ptr[P8Buffer] promote(P8Column, const P8Column*, cppbool) except +
        @staticmethod
        vector[shared_ptr[P8Buffer]] projected_pairs(const CP4PairPayload&, P8Column, int) except +
        @staticmethod
        vector[int64_t] vertex_rows(const int64_t*, int64_t, int64_t, cppbool, int64_t) except +
        @staticmethod
        cppbool held_table(const P8Column*, size_t, cppbool) noexcept
        cppbool pending_merge() noexcept
        void pending_merge(cppbool) noexcept
        void default_flags() noexcept
        cppbool has(unsigned) noexcept
        void clear(unsigned) noexcept
        void set(unsigned, int64_t) noexcept
        int64_t get(unsigned) noexcept
        @staticmethod
        TypedSpan borrow(const shared_ptr[StoreColumn]&) except +
        @staticmethod
        vector[shared_ptr[P8Buffer]] copy_vertices(P8Column, P8Column, P8Column, int) except +
        @staticmethod
        vector[shared_ptr[P8Buffer]] metadata(P8Column) except +
        @staticmethod
        RowWindow host_window(P8Column) except +
        @staticmethod
        vector[shared_ptr[P8Buffer]] flat_columns(P8Column) except +
        @staticmethod
        vector[shared_ptr[P8Buffer]] selected_facts(P8Column, P8Column, P8Column, P8Column) except +

# -- _port_report_input.pxi
cdef extern from "port/report/input.hpp" namespace "davinci::port::report" nogil:
    bint owns_generated(const StoredPayload&) noexcept
    bint flat_generated_rows(const StoredPayload&) noexcept
    void check_ids(P8Column, int64_t) except +
    vector[shared_ptr[P8Buffer]] pair_columns(const CP4PairPayload&, int64_t, int, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] ordered_endpoints(P8Column, P8Column, P8Column) except +

# -- _port_sp10.pxi
cdef extern from "port/report/calibration.hpp" namespace "davinci::port::report" nogil:
    cppclass SP10File "davinci::port::report::FileIdentity":
        uint64_t device, inode
        int64_t size, seconds, nanos
        int error
    SP10File sp10_stat "davinci::port::report::file_identity"(const string&, int, bint)
    vector[int] sp10_affinity "davinci::port::report::affinity"(int&) except +
    cppclass SP10Identity "davinci::port::report::KeyIdentity":
        uint64_t device
        SP10File core, module
        vector[int] cpus
        string repr(const string&, const string&, int, const string&, const string&, const string&) except +
    cppclass SP10Key "davinci::port::report::CacheKey":
        string directory, digest
        string path() except +
    cppclass SP11Storage "davinci::port::report::StorageProbe":
        uint64_t device
        int64_t bytes, write_ns, sync_ns
        string rate, reason, cleanup_path
        int error, cleanup_error
    cppclass SP10Record "davinci::port::report::CalibrationRecord":
        string disk_json, width_hex
        int64_t width, cap, available, items
        string user_hex, runtime_hex
        shared_ptr[void] user_setting
        SP11Storage storage
        P8FormatMeasurements formatted
    ctypedef int (*SP10Decode)(void*, const string&, const string&, string&) noexcept
    cppclass SP10Cache "davinci::port::report::CalibrationCache":
        SP10Cache() noexcept
        shared_ptr[SP10Record] cached(const SP10Key&, bint, SP10Decode, void*, cppbool&) except +
        void write_cache(const SP10Key&, const string&) except +
        void clear_cache(const string&) except +
        void clear_memory() except +
    bint sp10_private "davinci::port::report::private_cache_file"(unsigned, unsigned, unsigned)
    bint sp10_valid_width "davinci::port::report::valid_width"(const string&, const string&)

# -- _port_sp11.pxi
cdef extern from "port/report/calibration.hpp" namespace "davinci::port::report" nogil:
    ctypedef int (*SP11Sync "davinci::port::report::SyncFile")(void*, int, string&) noexcept
    ctypedef int (*SP11Probe "davinci::port::p8::FormatProbe")(void*, int64_t, int64_t, int64_t*, uint64_t*) noexcept
    string sp11_free "davinci::port::report::free_bytes"(const string&, int, bint, int&) except +
    int sp11_available "davinci::port::report::process_cpu_availability"(int, int, int) except +
    SP11Storage sp11_write_probe "davinci::port::report::write_probe"(int, int64_t, int64_t, SP11Sync, void*) except +
    SP11Storage sp11_destination "davinci::port::report::measure_destination"(
        const string&, uint64_t, const string&, const string&, bint, SP11Sync, void*, int&) except +
    P8FormatMeasurements sp11_formatter "davinci::port::report::measure_formatter"(
        const vector[int64_t]&, int64_t, SP11Probe, void*) except +
    ctypedef int (*SP11Admit)(void*, int64_t&) noexcept
    cppclass SP11Request "davinci::port::report::CalibrationRequest":
        SP10Key key
        string parent, user_hex, user_json, runtime_hex, runtime_decimal
        shared_ptr[void] user_setting
        bint bytes_parent
        int available
        SP11Sync sync
        void* sync_context
    cppclass SP11Decision "davinci::port::report::Decision":
        shared_ptr[SP10Record] record
        bint hit
        int parent_error
    SP11Decision sp11_calibrate "davinci::port::report::calibrate"(
        SP10Cache&, const SP11Request&, SP10Decode, void*, SP11Admit, void*, SP11Probe, void*) except +
    TypedSpan sp11_width_span "davinci::port::report::width_span"(const shared_ptr[SP10Record]&, int64_t) except +

# -- _port_route.pxi
cdef extern from "port/commands/operand.hpp" namespace "davinci::port::commands":
    enum class RouteKind "davinci::port::commands::OperandKind":
        Other
        Polygon
        PolygonRef
        Edge
        EdgeRef

    enum class RouteProbe "davinci::port::commands::OperandProbe":
        Flat
        Top
        CoreLayout
        NativeFlatten
        DeepEdges
        Hollow
        DeepEdgeRows
        FreshPair
        Cover
        BuiltPair
        SourceRead
        PolygonSource
        RawSource
        CheckedCarrier
        AdoptedRead
        Indexed

    enum class RouteRelease "davinci::port::commands::OperandRelease":
        Error
        Read
        Reference
        Owner
        Product

    enum class RouteFlat "davinci::port::commands::FlatRead":
        Error
        Stored
        Project
        Compose
        Refuse

    enum class RouteCount "davinci::port::commands::CommandOperand::CountField":
        Absent
        Index
        Sizes

    enum class RouteView "davinci::port::commands::ViewState":
        Pending
        Merged
        Rows
        Source

    enum class RouteOrigin "davinci::port::commands::RowOrigin":
        Error
        Hollow
        StoredEdges
        View

    enum class RouteViewOwner "davinci::port::commands::ViewOwner":
        New
        Cached
        Delegate

    enum class RouteLift "davinci::port::commands::LiftRead":
        Error
        Skip
        Fresh
        Built

    enum class RouteJoin "davinci::port::commands::JoinHandle":
        Built
        Concatenate
        Forgotten

    enum class RouteJoinForget "davinci::port::commands::JoinForget":
        Route
        Release

    enum class RoutePlan "davinci::port::commands::OwnerPlan":
        Held
        Polygon
        Edge

    enum class RouteNets "davinci::port::commands::NetRows":
        Cover
        Same
        Parts

    enum class RoutePairs "davinci::port::commands::PairRows":
        Markers
        Columns

    enum class RouteShape "davinci::port::commands::OwnerShape":
        PolygonColumns
        EdgeColumns
        EdgeRows

    ctypedef int (*RouteQuery "davinci::port::commands::Probe")(void*, RouteProbe) except -1
    cppclass RouteOperand "davinci::port::commands::CommandOperand":
        @staticmethod
        TypedSpan selection(vector[int64_t]&, cppbool&) except + nogil
        @staticmethod
        TypedSpan ring_sizes(CPolygonSet&) except + nogil
        @staticmethod
        cppbool fits_table(P8Column, int64_t, int64_t, int) except + nogil
        @staticmethod
        vector[shared_ptr[P8Buffer]] endpoints(const vector[int32_t]&, int) except + nogil
        @staticmethod
        unique_ptr[CPolygonSet] reached_part(const CRegionColumns&, uint32_t, CPolygonSet&, uint64_t,
                                             cppbool, cppbool&, CFlatBuildCounts&) except + nogil
        @staticmethod
        RouteRelease release(void*, RouteQuery) except <RouteRelease>-1
        @staticmethod
        uint64_t reach_limit(uint64_t, uint64_t) noexcept
        @staticmethod
        int pending_read(void*, RouteQuery) except -1
        @staticmethod
        cppbool near_partner(int64_t, int64_t) noexcept
        @staticmethod
        cppbool small_beside(int64_t, int64_t, int64_t, int64_t) noexcept
        @staticmethod
        RouteFlat flat_read(RouteKind, void*, RouteQuery) except <RouteFlat>-1
        @staticmethod
        RouteCount count_field(RouteKind) noexcept
        @staticmethod
        vector[TypedSpan] rings(CPolygonSet&) except +
        @staticmethod
        cppbool polygon(RouteKind) noexcept
        @staticmethod
        int flat_edges(RouteKind, void*, RouteQuery) except -1
        @staticmethod
        RouteLift lift(cppbool, void*, RouteQuery) except <RouteLift>-1
        @staticmethod
        RouteOrigin row_origin(cppbool, void*, RouteQuery) except <RouteOrigin>-1
        @staticmethod
        RouteViewOwner view_owner(cppbool, cppbool, cppbool) noexcept
        @staticmethod
        RouteView view(cppbool, cppbool, cppbool) noexcept
        @staticmethod
        int join_order(CPolygonSet&, CPolygonSet&, double) except +
        @staticmethod
        cppbool stitchable(CPolygonSet&, unique_ptr[CPolygonSet]&) except + nogil
        @staticmethod
        unique_ptr[CPolygonSet] merge_rows(CPolygonSet&, uint32_t, CFlatBuildCounts&, size_t&) except + nogil
        @staticmethod
        vector[int64_t] grown_cover(const int64_t*, const int64_t*, size_t, const int64_t*, size_t) except + nogil
        @staticmethod
        RouteJoin joined_handle(cppbool, cppbool) noexcept
        @staticmethod
        cppbool joined_pending(cppbool, cppbool) noexcept
        @staticmethod
        RouteJoinForget joined_forget(cppbool, cppbool) noexcept
        @staticmethod
        unique_ptr[CPolygonSet] concatenate(CPolygonSet&, const vector[CPolygonSet*]&) except +
        @staticmethod
        RoutePlan owner_plan(cppbool, cppbool) noexcept
        @staticmethod
        RouteShape owner_shape(cppbool, cppbool) noexcept
        @staticmethod
        RouteNets net_rows(cppbool, cppbool, cppbool) noexcept
        @staticmethod
        RoutePairs pair_rows(cppbool) noexcept
        @staticmethod
        cppbool stream_answers(int64_t) noexcept
        @staticmethod
        cppbool near_cover(CPolygonSet&, int64_t, int64_t, vector[int64_t]&) except + nogil

cdef extern from "port/owners/layer.hpp":
    LayerState route_hollow_state "davinci::port::owners::LayerState::hollow"(int64_t, int64_t) noexcept
    unsigned route_split_field "davinci::port::owners::LayerState::split_field"() noexcept
    unsigned route_outline_field "davinci::port::owners::LayerState::outline_field"() noexcept

# -- _port_hierarchy.pxi
cdef extern from "port/hier/read_view.hpp" namespace "davinci::port::hier" nogil:
    enum class HierReadGate "davinci::port::hier::ReadView::Gate":
        Hierarchy
        Small
        LowReuse
    enum class HierSizeRoute "davinci::port::hier::SizeRoute":
        Empty
        Whole
        Survivors
    cppclass HierSizeSelection "davinci::port::hier::SizeSelection":
        HierSizeRoute route
        TypedSpan rows
    cppclass HierWholeCount "davinci::port::hier::WholeCount":
        cppbool whole
        int64_t images
    cppclass HierTilePlan "davinci::port::hier::TilePlan":
        cppbool rectangles
        cppbool fits
        int64_t reach
        int64_t halo
        int64_t sloped
    enum class HierTake "davinci::port::hier::ReadView::Take":
        Hierarchy
        Small
        LowReuse
        ForcedFlat
        ForcedHier
        Selector
    cppclass HierRouteRequest "davinci::port::hier::RouteRequest":
        string mode
        string seed
        cppbool priced
    cppclass HierReadView "davinci::port::hier::ReadView":
        void bind(const CP7Rows&, size_t, cppbool) except +
        const TypedSpan& clean() noexcept
        cppbool has_dirty() noexcept
        cppbool abutting() noexcept
        int64_t images(const CP7Rows&) except +
        int64_t flat_partials
        @staticmethod
        vector[uint8_t] relate(CMergeAudit&, CRingStream&, const uint8_t*, size_t, int, cppbool) except +
        @staticmethod
        TypedSpan relation_rows(const uint8_t*, size_t, const int64_t*, size_t, cppbool) except +
        @staticmethod
        pair[TypedSpan, TypedSpan] split_join(const int64_t*, int64_t, const uint8_t*, const uint8_t*) except +
        @staticmethod
        HierSizeSelection sized(const CP7Rows&, const int64_t*, int64_t, int64_t, int64_t) except +
        @staticmethod
        HierWholeCount whole_count(const CMergeAudit&, const CP7Rows&, const int64_t*, int64_t) except +
        @staticmethod
        HierTilePlan tile_plan(const CP7Rows&, const int64_t*, int64_t, int64_t, cppbool) except +
        @staticmethod
        cppbool reaches_past(CMergeAudit&, const CP7Rows&, const int64_t*, int64_t, const int64_t*,
                             int64_t, int64_t, int64_t) except +
        @staticmethod
        HierTake take(const string&, int64_t, int64_t, int64_t, int64_t) except +
        @staticmethod
        cppbool all_through(const int64_t*, int64_t, const int64_t*, int64_t, int64_t) except +
        @staticmethod
        HierRouteRequest route_request(const string&) except +
        @staticmethod
        int64_t route_key(int64_t, int64_t) noexcept
        @staticmethod
        int narrow_axes(int, double, cppbool, cppbool, cppbool) noexcept
        @staticmethod
        cppbool keeps_zero_holes(int64_t, int64_t, cppbool, cppbool, cppbool) noexcept
        @staticmethod
        HierReadGate constants(int64_t, int64_t, int64_t, int64_t) noexcept
        @staticmethod
        cppbool too_much_flat(const CMergeAudit&, int64_t, double) noexcept

cdef extern from "port/hier/read_view.hpp" namespace "davinci::port::hier":
    cppclass HierReadLinkIndex "davinci::port::hier::ReadLinks":
        void remember(uintptr_t, uintptr_t, shared_ptr[void], cppbool) except +
        shared_ptr[void] find(uintptr_t, cppbool) noexcept
        void forget(uintptr_t, uintptr_t) noexcept
        void clear() noexcept
        size_t size() noexcept

cdef extern from "port/hier/read_view.hpp" namespace "davinci::port::hier":
    enum class HierReadFact "davinci::port::hier::ReadFact":
        Polygon
        Plain
        Layout
        Live
        OriginalRows
    enum class HierBooleanStep "davinci::port::hier::BooleanStep":
        Stored
        Lift
        Cover
    enum class HierStoredAnswer "davinci::port::hier::StoredAnswer":
        Partial
        Refuse
        Subtract
        Intersect
    int hier_probe_read "davinci::port::hier::deep_read"(
        void*, int (*)(void*, HierReadFact) except -1) except -1
    int hier_route_boolean "davinci::port::hier::read_boolean"(
        cppbool, cppbool, void*, int (*)(void*, HierBooleanStep) except -1) except -1
    HierStoredAnswer hier_stored_step "davinci::port::hier::stored_answer"(
        cppbool, cppbool, cppbool) noexcept
    vector[TypedSpan] hier_untied_fields "davinci::port::hier::untied_fields"(
        const vector[const int64_t*]&, int64_t) except + nogil
    P7PairTables hier_edge_tables "davinci::port::hier::edge_tables"(const CP4PairView&) except + nogil

# -- _port_cache.pxi
cdef extern from "port/owners/read_cache.hpp" namespace "davinci::port::owners":
    cdef cppclass CacheSlot "davinci::port::owners::CacheSlot":
        uint64_t key
        uint64_t serial
        bint lent
    cdef cppclass CacheBook "davinci::port::owners::RecencyBook":
        uint64_t assign(uint64_t, bint)
        bint find(uint64_t, CacheSlot&)
        bint current(uint64_t, uint64_t)
        bint oldest(CacheSlot&)
        bint touch(uint64_t)
        bint erase(uint64_t)
        void clear()
        size_t size()
        vector[CacheSlot] slots()
    cdef cppclass CacheWalk "davinci::port::owners::RecencyWalk":
        CacheWalk()
        CacheWalk(const CacheBook&, bint)
        bint next(CacheSlot&)

# -- _port_flat.pxi
cdef extern from "port/layout/flat_view.hpp" namespace "davinci::port::layout" nogil:
    vector[shared_ptr[P8Buffer]] flat_owned_buffers "davinci::port::layout::own_columns"(
        const vector[P8Column]&) except +
    void flat_check_gather "davinci::port::layout::check_cell_gather"(P8Column, P8Column) except +
    int64_t flat_weighted_sum "davinci::port::layout::weighted_count"(P8Column, P8Column, P8Column) except +

# -- _port_netstack.pxi
cdef extern from "port/nets/stack.hpp" namespace "davinci::port::nets" nogil:
    shared_ptr[P8Buffer] netstack_widen_int64 "davinci::port::nets::widen_int64"(P8Column) except +
    shared_ptr[P8Buffer] netstack_narrow_uint32 "davinci::port::nets::narrow_uint32"(P8Column) except +
    cppclass NetStackRows "davinci::port::nets::StackRows":
        vector[vector[int64_t]] stored
        vector[uint8_t] use_labels
        vector[uint8_t] torn
    NetStackRows netstack_rows_all "davinci::port::nets::stack_rows_all"(
        const vector[P5View]&, const vector[P5View]&, const vector[uint8_t]&,
        const vector[int64_t]&, const vector[uint8_t]&) except +
    vector[int64_t] netstack_first_ring_rank "davinci::port::nets::first_ring_rank"(
        P5View, P5View, int64_t) except +
    vector[vector[int64_t]] netstack_carry_totals_all "davinci::port::nets::carry_totals_all"(
        const vector[P5View]&, P5View, int64_t) except +
    vector[vector[int64_t]] netstack_gather_all "davinci::port::nets::gather_all"(
        P5View, const vector[P5View]&) except +
    cppclass NetRelabelled "davinci::port::nets::Relabelled":
        vector[vector[int64_t]] columns
        vector[uint8_t] use_labels
        vector[uint8_t] torn_layer
        vector[uint8_t] torn
    NetRelabelled netstack_relabel_all "davinci::port::nets::relabel_all"(
        P5View, const vector[P5View]&, const vector[P5View]&, const vector[uint8_t]&,
        const vector[uint8_t]&, const vector[int64_t]&, const vector[uint8_t]&) except +

# -- _port_pairs.pxi
cdef extern from "port/commands/distance.hpp" namespace "davinci::port::commands" nogil:
    unique_ptr[CPolygonSet] dist_near_partner "davinci::port::commands::near_partner"(
        CPolygonSet&, CPolygonSet&, int64_t, int64_t, int64_t) except +
    enum class DistReached "davinci::port::commands::ReachedRows":
        Many
        Most
        Some

    DistReached dist_reached_rows "davinci::port::commands::reached_rows"(
        CPolygonSet&, CPolygonSet&, int64_t, int64_t, int64_t, cppbool, vector[int64_t]&) except +
    P7PairTables dist_appended_pair_rows "davinci::port::commands::appended_pair_rows"(
        const int64_t*, int64_t, const int64_t*, int64_t, const CP4PairView&) except +
    P7PairTables dist_owned_pair_rows "davinci::port::commands::owned_pair_rows"(
        const CP4PairView&, const int64_t*) except +

# -- _port_boolean.pxi
cdef extern from "port/commands/boolean.hpp" namespace "davinci::port::commands":
    enum class BoolTake "davinci::port::commands::BooleanTake":
        Mine
        Theirs
        Compute
        Unknown

    cppclass BoolPieces "davinci::port::commands::BooleanPieces":
        unique_ptr[CPolygonSet] pieces
        unique_ptr[CPolygonSet] merged

    enum class PartedGate "davinci::port::commands::PartedGate":
        Declined
        MineWhole
        TheirsWhole

    enum class PartedOverlap "davinci::port::commands::PartedOverlap":
        TooNear
        Unexportable
        Disjoint
        Overlap

    cppclass BoolCommand "davinci::port::commands::BooleanCommand":
        @staticmethod
        BoolTake answer(CPolygonSet&, CPolygonSet&, int32_t, BoolPieces&) except + nogil
        @staticmethod
        PartedGate parted_gate(CPolygonSet&, CPolygonSet&, cppbool, int64_t, int64_t&) except + nogil
        @staticmethod
        PartedOverlap parted_overlap(CPolygonSet&, CPolygonSet&, double, int64_t, unique_ptr[CPolygonSet]&) except + nogil

# -- _port_select.pxi
cdef extern from "port/commands/selection.hpp" namespace "davinci::port::commands" nogil:
    vector[shared_ptr[P8Buffer]] sel_ring_boundary "davinci::port::commands::ring_boundary_edges"(
        P8Column, P8Column, P8Column, bint) except +
    vector[shared_ptr[P8Buffer]] sel_uniform_counts "davinci::port::commands::uniform_vertex_counts"(
        P8Column, P8Column, int64_t) except +

cdef extern from "port/commands/selection.hpp" namespace "davinci::port::commands" nogil:
    P7Split sel_decide_meets "davinci::port::commands::decide_meets"(
        const CP7Rows&, const int64_t*, int64_t, const uint8_t*, int64_t, bint, double) except +
