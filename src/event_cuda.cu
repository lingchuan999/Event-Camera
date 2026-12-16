#include "event_cuda.h"

#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdio>

namespace {

__global__ void init_ref_kernel(const uint8_t* gray, float* ref_log, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ref_log[idx] = logf(static_cast<float>(gray[idx]) + 1.0f);
    }
}

__global__ void dvs_event_kernel(
    uint8_t* gray,
    const uint8_t* color_bgr,
    float* ref_log,
    double* last_ts,
    double* last_ev_ts,
    int8_t* last_pol,
    uint8_t* out_bgr,
    uint32_t* counters,
    int32_t* bbox,
    int w,
    int h,
    double ts_ms,
    float c_pos,
    float c_neg,
    double baf_window_ms,
    double refractory_ms,
    int enable_baf,
    int view_mode,
    double tau_ms) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    int bgr_idx = idx * 3;

    int8_t emitted_pol = 0;

    if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1) {
        float cur_log = logf(static_cast<float>(gray[idx]) + 1.0f);
        float diff = cur_log - ref_log[idx];

        int8_t pol = 0;
        if (diff >= c_pos) pol = 1;
        else if (diff <= -c_neg) pol = -1;

        if (pol != 0) {
            atomicAdd(&counters[4], 1u);
            if (pol > 0) atomicAdd(&counters[5], 1u);
            else atomicAdd(&counters[6], 1u);
        }

        if (pol != 0 && (ts_ms - last_ev_ts[idx] >= refractory_ms)) {
            atomicAdd(&counters[0], 1u);
            ref_log[idx] = cur_log;

            bool supported = true;
            if (enable_baf) {
                supported =
                    (ts_ms - last_ts[(y - 1) * w + (x - 1)] <= baf_window_ms) ||
                    (ts_ms - last_ts[(y - 1) * w + x]       <= baf_window_ms) ||
                    (ts_ms - last_ts[(y - 1) * w + (x + 1)] <= baf_window_ms) ||
                    (ts_ms - last_ts[y * w + (x - 1)]       <= baf_window_ms) ||
                    (ts_ms - last_ts[y * w + (x + 1)]       <= baf_window_ms) ||
                    (ts_ms - last_ts[(y + 1) * w + (x - 1)] <= baf_window_ms) ||
                    (ts_ms - last_ts[(y + 1) * w + x]       <= baf_window_ms) ||
                    (ts_ms - last_ts[(y + 1) * w + (x + 1)] <= baf_window_ms);
            }
            last_ts[idx] = ts_ms;

            if (supported) {
                last_ev_ts[idx] = ts_ms;
                last_pol[idx] = pol;
                emitted_pol = pol;
                atomicAdd(&counters[1], 1u);
                if (pol > 0) atomicAdd(&counters[2], 1u);
                else atomicAdd(&counters[3], 1u);

                atomicMin(&bbox[0], x);
                atomicMin(&bbox[1], y);
                atomicMax(&bbox[2], x);
                atomicMax(&bbox[3], y);
            }
        }
    }

    // Render visualization
    if (view_mode == VIEW_EVENT_FRAME) {
        if (emitted_pol > 0) {
            out_bgr[bgr_idx + 0] = 255;
            out_bgr[bgr_idx + 1] = 175;
            out_bgr[bgr_idx + 2] = 40;
        } else if (emitted_pol < 0) {
            out_bgr[bgr_idx + 0] = 60;
            out_bgr[bgr_idx + 1] = 70;
            out_bgr[bgr_idx + 2] = 255;
        } else {
            out_bgr[bgr_idx + 0] = 18;
            out_bgr[bgr_idx + 1] = 18;
            out_bgr[bgr_idx + 2] = 18;
        }
    } else if (view_mode == VIEW_TIME_SURFACE) {
        double dt = ts_ms - last_ev_ts[idx];
        int8_t lp = last_pol[idx];
        if (lp != 0 && dt >= 0.0 && dt < tau_ms * 4.0) {
            float decay = expf(static_cast<float>(-dt / tau_ms));
            if (lp > 0) {
                out_bgr[bgr_idx + 0] = static_cast<uint8_t>(18 + 237 * decay);
                out_bgr[bgr_idx + 1] = static_cast<uint8_t>(18 + 190 * decay);
                out_bgr[bgr_idx + 2] = static_cast<uint8_t>(18 + 30 * decay);
            } else {
                out_bgr[bgr_idx + 0] = static_cast<uint8_t>(18 + 40 * decay);
                out_bgr[bgr_idx + 1] = static_cast<uint8_t>(18 + 65 * decay);
                out_bgr[bgr_idx + 2] = static_cast<uint8_t>(18 + 237 * decay);
            }
        } else {
            out_bgr[bgr_idx + 0] = 14;
            out_bgr[bgr_idx + 1] = 14;
            out_bgr[bgr_idx + 2] = 18;
        }
    } else {
        // VIEW_COLOR_OVERLAY
        uint8_t b = color_bgr ? color_bgr[bgr_idx + 0] : gray[idx];
        uint8_t g = color_bgr ? color_bgr[bgr_idx + 1] : gray[idx];
        uint8_t r = color_bgr ? color_bgr[bgr_idx + 2] : gray[idx];
        if (emitted_pol > 0) {
            out_bgr[bgr_idx + 0] = static_cast<uint8_t>((b + 255 * 2) / 3);
            out_bgr[bgr_idx + 1] = static_cast<uint8_t>((g + 185 * 2) / 3);
            out_bgr[bgr_idx + 2] = static_cast<uint8_t>((r + 40 * 2) / 3);
        } else if (emitted_pol < 0) {
            out_bgr[bgr_idx + 0] = static_cast<uint8_t>((b + 60 * 2) / 3);
            out_bgr[bgr_idx + 1] = static_cast<uint8_t>((g + 70 * 2) / 3);
            out_bgr[bgr_idx + 2] = static_cast<uint8_t>((r + 255 * 2) / 3);
        } else {
            out_bgr[bgr_idx + 0] = static_cast<uint8_t>(b * 0.72f);
            out_bgr[bgr_idx + 1] = static_cast<uint8_t>(g * 0.72f);
            out_bgr[bgr_idx + 2] = static_cast<uint8_t>(r * 0.72f);
        }
    }
    // Each lane has already consumed its own gray pixel. Reuse this buffer
    // for the current polarity, independently of the selected visualization.
    gray[idx] = static_cast<uint8_t>(emitted_pol);
}

}  // namespace

CudaEventProcessor::CudaEventProcessor(int width, int height)
    : w_(width), h_(height) {
    size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
    if (cudaMalloc(&d_gray_, n) != cudaSuccess ||
        cudaMalloc(&d_color_, n * 3) != cudaSuccess ||
        cudaMalloc(&d_out_bgr_, n * 3) != cudaSuccess ||
        cudaMalloc(&d_ref_log_, n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_last_ts_, n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_last_ev_ts_, n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_last_pol_, n * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_counters_, 7 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_bbox_, 4 * sizeof(int32_t)) != cudaSuccess) {
        std::fprintf(stderr, "[WARN] CUDA allocation failed, falling back to CPU\n");
        valid_ = false;
        return;
    }
    cudaMemset(d_last_ts_, 0, n * sizeof(double));
    cudaMemset(d_last_ev_ts_, 0, n * sizeof(double));
    cudaMemset(d_last_pol_, 0, n * sizeof(int8_t));
    valid_ = true;
}

CudaEventProcessor::~CudaEventProcessor() {
    if (d_gray_) cudaFree(d_gray_);
    if (d_color_) cudaFree(d_color_);
    if (d_out_bgr_) cudaFree(d_out_bgr_);
    if (d_ref_log_) cudaFree(d_ref_log_);
    if (d_last_ts_) cudaFree(d_last_ts_);
    if (d_last_ev_ts_) cudaFree(d_last_ev_ts_);
    if (d_last_pol_) cudaFree(d_last_pol_);
    if (d_counters_) cudaFree(d_counters_);
    if (d_bbox_) cudaFree(d_bbox_);
}

CudaEventStats CudaEventProcessor::process(
    const uint8_t* gray,
    const uint8_t* color_bgr,
    double ts_ms,
    float c_pos,
    float c_neg,
    double baf_window_ms,
    double refractory_ms,
    bool enable_baf,
    int view_mode,
    double tau_ms,
    uint8_t* out_bgr, int8_t* polarity) {

    CudaEventStats st{};
    if (!valid_) return st;

    size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
    cudaMemcpy(d_gray_, gray, n, cudaMemcpyHostToDevice);
    if (view_mode == VIEW_COLOR_OVERLAY && color_bgr) {
        cudaMemcpy(d_color_, color_bgr, n * 3, cudaMemcpyHostToDevice);
    }

    if (!initialized_) {
        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);
        init_ref_kernel<<<blocks, threads>>>(d_gray_, d_ref_log_, static_cast<int>(n));
        cudaDeviceSynchronize();
        std::fill_n(out_bgr, n*3, 18);
        std::fill_n(polarity, n, 0);
        initialized_ = true;
        return st;
    }

    uint32_t zero_cnt[7] = {0, 0, 0, 0, 0, 0, 0};
    int32_t init_bbox[4] = {w_, h_, -1, -1};
    cudaMemcpy(d_counters_, zero_cnt, sizeof(zero_cnt), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bbox_, init_bbox, sizeof(init_bbox), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((w_ + block.x - 1) / block.x, (h_ + block.y - 1) / block.y);
    dvs_event_kernel<<<grid, block>>>(
        d_gray_,
        (view_mode == VIEW_COLOR_OVERLAY && color_bgr) ? d_color_ : nullptr,
        d_ref_log_,
        d_last_ts_,
        d_last_ev_ts_,
        d_last_pol_,
        d_out_bgr_,
        d_counters_,
        d_bbox_,
        w_, h_,
        ts_ms, c_pos, c_neg,
        baf_window_ms, refractory_ms,
        enable_baf ? 1 : 0,
        view_mode, tau_ms);

    cudaMemcpy(polarity, d_gray_, n, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_bgr, d_out_bgr_, n * 3, cudaMemcpyDeviceToHost);
    uint32_t h_cnt[7] = {0, 0, 0, 0, 0, 0, 0};
    int32_t h_bbox[4] = {0, 0, -1, -1};
    cudaMemcpy(h_cnt, d_counters_, sizeof(h_cnt), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bbox, d_bbox_, sizeof(h_bbox), cudaMemcpyDeviceToHost);

    st.raw_events = h_cnt[0];
    st.filtered_events = h_cnt[1];
    st.on_events = h_cnt[2];
    st.off_events = h_cnt[3];
    st.candidate_events = h_cnt[4];
    st.candidate_on = h_cnt[5];
    st.candidate_off = h_cnt[6];
    st.min_x = h_bbox[0];
    st.min_y = h_bbox[1];
    st.max_x = h_bbox[2];
    st.max_y = h_bbox[3];
    return st;
}
