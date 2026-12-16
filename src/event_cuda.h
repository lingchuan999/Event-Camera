#pragma once

#include <cstdint>

struct CudaEventStats {
    uint32_t candidate_events = 0;  // Before refractory filter (|diff| >= C)
    uint32_t candidate_on = 0;
    uint32_t candidate_off = 0;
    uint32_t raw_events = 0;        // After refractory filter, before BAF
    uint32_t filtered_events = 0;   // After BAF
    uint32_t on_events = 0;
    uint32_t off_events = 0;
    int32_t min_x = 0;
    int32_t min_y = 0;
    int32_t max_x = -1;
    int32_t max_y = -1;
};

// View mode constants shared between CPU and CUDA backends
constexpr int VIEW_EVENT_FRAME = 0;
constexpr int VIEW_TIME_SURFACE = 1;
constexpr int VIEW_COLOR_OVERLAY = 2;

class CudaEventProcessor {
public:
    CudaEventProcessor(int width, int height);
    ~CudaEventProcessor();

    CudaEventProcessor(const CudaEventProcessor&) = delete;
    CudaEventProcessor& operator=(const CudaEventProcessor&) = delete;

    bool is_valid() const { return valid_; }

    // Process one grayscale frame (plus optional BGR color frame for overlay mode)
    // and write BGR visualization into out_bgr (width * height * 3 bytes).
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
                           uint8_t* out_bgr, int8_t* polarity);

private:
    int w_ = 0;
    int h_ = 0;
    bool valid_ = false;
    bool initialized_ = false;

    uint8_t* d_gray_ = nullptr;
    uint8_t* d_color_ = nullptr;
    uint8_t* d_out_bgr_ = nullptr;
    float* d_ref_log_ = nullptr;
    double* d_last_ts_ = nullptr;
    double* d_last_ev_ts_ = nullptr;
    int8_t* d_last_pol_ = nullptr;
    uint32_t* d_counters_ = nullptr;  // [raw, filtered, on, off, cand, cand_on, cand_off]
    int32_t* d_bbox_ = nullptr;       // [min_x, min_y, max_x, max_y]
};
