#pragma once

#include <cstdint>

struct CudaStageTimings {
    float h2d_ms = 0.0f;
    float cand_ms = 0.0f;
    float baf_render_ms = 0.0f;
    float d2h_ms = 0.0f;
    float sync_ms = 0.0f;
    float total_ms = 0.0f;
    bool optimized_path = true;
};

struct CudaEventStats {
    uint32_t candidate_events = 0;  // Before refractory filter (|diff| >= C)
    uint32_t candidate_on = 0;
    uint32_t candidate_off = 0;
    uint32_t raw_events = 0;        // After refractory filter, before BAF
    uint32_t filtered_events = 0;   // After BAF
    uint32_t on_events = 0;
    uint32_t off_events = 0;
    uint32_t spatial_supported = 0; // Supported by same-frame spatial neighbors
    uint32_t temporal_supported = 0;// Supported by prior-frame temporal neighbors
    int32_t min_x = 0;
    int32_t min_y = 0;
    int32_t max_x = -1;
    int32_t max_y = -1;
    CudaStageTimings timings{};
};

// View mode constants shared between CPU and CUDA backends
constexpr int VIEW_EVENT_FRAME = 0;
constexpr int VIEW_TIME_SURFACE = 1;
constexpr int VIEW_COLOR_OVERLAY = 2;

// Unified BAF filtering modes shared between CPU and CUDA backends
constexpr int BAF_MODE_FIXED = 0;        // Fixed temporal window (default 25ms) + spatial
constexpr int BAF_MODE_ADAPTIVE = 1;     // Adaptive temporal window from frame dt + spatial
constexpr int BAF_MODE_SPATIAL_3X3 = 2;  // Same-frame 3x3 spatial support only
constexpr int BAF_MODE_SPATIAL_5X5 = 3;  // Same-frame 5x5 spatial support only
constexpr int BAF_MODE_OFF = 4;          // BAF disabled (all post-refractory events pass)

class CudaEventProcessor {
public:
    CudaEventProcessor(int width, int height);
    ~CudaEventProcessor();

    CudaEventProcessor(const CudaEventProcessor&) = delete;
    CudaEventProcessor& operator=(const CudaEventProcessor&) = delete;

    bool is_valid() const { return valid_; }
    void reset();
    void set_profiling(bool enabled) { profile_enabled_ = enabled; }
    bool is_optimized_path() const { return opt_level_ > 0; }
    int opt_level() const { return opt_level_; }

    // Process one grayscale frame (plus optional BGR color frame for overlay mode)
    // and write BGR visualization into out_bgr (width * height * 3 bytes).
    // Uses double-buffered historical timestamps and two-stage deterministic kernels.
    CudaEventStats process(const uint8_t* gray,
                           const uint8_t* color_bgr,
                           double ts_ms,
                           float c_pos,
                           float c_neg,
                           double baf_window_ms,
                           double refractory_ms,
                           bool enable_baf,
                           int view_mode,
                           double tau_ms,
                           uint8_t* out_bgr,
                           int8_t* polarity,
                           int baf_mode = BAF_MODE_FIXED,
                           int baf_kernel_size = 3);

private:
    int w_ = 0;
    int h_ = 0;
    bool valid_ = false;
    bool initialized_ = false;
    bool profile_enabled_ = false;
    int opt_level_ = 2;               // 0=baseline, 1=block_reduce+pinned_copy, 2=block_reduce+zero_host_memcpy_mapped_meta

    void* stream_ = nullptr;          // cudaStream_t
    void* ev_start_ = nullptr;        // cudaEvent_t
    void* ev_h2d_ = nullptr;
    void* ev_cand_ = nullptr;
    void* ev_baf_ = nullptr;
    void* ev_d2h_ = nullptr;

    uint8_t* h_gray_pinned_ = nullptr;
    int8_t* h_pol_pinned_ = nullptr;
    uint8_t* h_out_bgr_pinned_ = nullptr;
    int32_t* h_meta_pinned_ = nullptr; // [9 counters + 4 bbox]

    uint8_t* d_gray_ = nullptr;
    uint8_t* d_color_ = nullptr;
    uint8_t* d_out_bgr_ = nullptr;
    float* d_ref_log_ = nullptr;
    double* d_last_ts_prev_ = nullptr;
    double* d_last_ts_curr_ = nullptr;
    double* d_last_ev_ts_ = nullptr;
    int8_t* d_last_pol_ = nullptr;
    int8_t* d_cand_pol_ = nullptr;
    int8_t* d_emit_pol_ = nullptr;
    uint32_t* d_counters_ = nullptr;  // [raw, filt, on, off, cand, cand_on, cand_off, spat, temp]
    int32_t* d_bbox_ = nullptr;       // [min_x, min_y, max_x, max_y]
    int32_t* d_meta_ = nullptr;       // Combined [9 counters + 4 bbox] for single async transfer
};
