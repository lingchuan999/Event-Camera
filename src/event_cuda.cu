#include "event_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr double kInvalidTsMs = -1e9;

__global__ void init_state_kernel(double* last_ts_prev,
                                  double* last_ts_curr,
                                  double* last_ev_ts,
                                  int8_t* last_pol,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        last_ts_prev[idx] = kInvalidTsMs;
        last_ts_curr[idx] = kInvalidTsMs;
        last_ev_ts[idx] = kInvalidTsMs;
        last_pol[idx] = 0;
    }
}

__global__ void init_ref_kernel(const uint8_t* gray, float* ref_log, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        ref_log[idx] = logf(static_cast<float>(gray[idx]) + 1.0f);
    }
}

// ============================================================================
// Baseline (Phase 2) kernels: direct global atomics
// ============================================================================
__global__ void dvs_stage1_candidate_kernel(
    const uint8_t* gray,
    float* ref_log,
    const double* last_ev_ts,
    int8_t* cand_pol,
    uint32_t* counters,
    int w,
    int h,
    double ts_ms,
    float c_pos,
    float c_neg,
    double refractory_ms) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    int8_t out_cand = 0;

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

            if (ts_ms - last_ev_ts[idx] >= refractory_ms) {
                atomicAdd(&counters[0], 1u);
                ref_log[idx] = cur_log;
                out_cand = pol;
            }
        }
    }
    cand_pol[idx] = out_cand;
}

__global__ void dvs_stage2_filter_render_kernel(
    const uint8_t* gray,
    const uint8_t* color_bgr,
    const int8_t* cand_pol,
    const double* last_ts_prev,
    double* last_ts_curr,
    double* last_ev_ts,
    int8_t* last_pol,
    int8_t* emit_pol,
    uint8_t* out_bgr,
    uint32_t* counters,
    int32_t* bbox,
    int w,
    int h,
    double ts_ms,
    double baf_window_ms,
    int baf_mode,
    int radius,
    int view_mode,
    double tau_ms) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    int bgr_idx = idx * 3;
    int8_t pol = cand_pol[idx];
    int8_t emitted_pol = 0;

    last_ts_curr[idx] = (pol != 0) ? ts_ms : last_ts_prev[idx];

    if (pol != 0) {
        bool supported = false;
        bool spatial_ok = false;
        bool temporal_ok = false;

        if (baf_mode == BAF_MODE_OFF) {
            supported = true;
        } else {
            bool check_temporal = (baf_mode == BAF_MODE_FIXED || baf_mode == BAF_MODE_ADAPTIVE);
            int y0 = max(0, y - radius);
            int y1 = min(h - 1, y + radius);
            int x0 = max(0, x - radius);
            int x1 = min(w - 1, x + radius);

            for (int ny = y0; ny <= y1; ++ny) {
                int row = ny * w;
                for (int nx = x0; nx <= x1; ++nx) {
                    if (nx == x && ny == y) continue;
                    int nidx = row + nx;
                    if (cand_pol[nidx] != 0) {
                        spatial_ok = true;
                    }
                    if (check_temporal) {
                        double nts = last_ts_prev[nidx];
                        if (nts > -1e8 && (ts_ms - nts <= baf_window_ms)) {
                            temporal_ok = true;
                        }
                    }
                }
            }
            supported = check_temporal ? (spatial_ok || temporal_ok) : spatial_ok;
        }

        if (supported) {
            last_ev_ts[idx] = ts_ms;
            last_pol[idx] = pol;
            emitted_pol = pol;
            atomicAdd(&counters[1], 1u);
            if (pol > 0) atomicAdd(&counters[2], 1u);
            else atomicAdd(&counters[3], 1u);
            if (spatial_ok) atomicAdd(&counters[7], 1u);
            if (temporal_ok) atomicAdd(&counters[8], 1u);

            atomicMin(&bbox[0], x);
            atomicMin(&bbox[1], y);
            atomicMax(&bbox[2], x);
            atomicMax(&bbox[3], y);
        }
    }

    emit_pol[idx] = emitted_pol;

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
}

// ============================================================================
// Phase 3 Optimized kernels: block-level shared-memory reduction (256x fewer
// global atomics) + merged meta buffer + identical bit-exact filtering semantics.
// ============================================================================
__global__ void dvs_stage1_candidate_opt_kernel(
    const uint8_t* __restrict__ gray,
    float* __restrict__ ref_log,
    const double* __restrict__ last_ev_ts,
    int8_t* __restrict__ cand_pol,
    int32_t* __restrict__ meta,
    int w,
    int h,
    double ts_ms,
    float c_pos,
    float c_neg,
    double refractory_ms) {

    __shared__ uint32_t s_cnt[4];  // [raw, cand, cand_on, cand_off]
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 4) s_cnt[tid] = 0;
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) {
        int idx = y * w + x;
        int8_t out_cand = 0;

        if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1) {
            float cur_log = logf(static_cast<float>(gray[idx]) + 1.0f);
            float diff = cur_log - ref_log[idx];

            int8_t pol = 0;
            if (diff >= c_pos) pol = 1;
            else if (diff <= -c_neg) pol = -1;

            if (pol != 0) {
                atomicAdd(&s_cnt[1], 1u);
                if (pol > 0) atomicAdd(&s_cnt[2], 1u);
                else atomicAdd(&s_cnt[3], 1u);

                if (ts_ms - last_ev_ts[idx] >= refractory_ms) {
                    atomicAdd(&s_cnt[0], 1u);
                    ref_log[idx] = cur_log;
                    out_cand = pol;
                }
            }
        }
        cand_pol[idx] = out_cand;
    }

    __syncthreads();
    if (tid == 0) {
        if (s_cnt[0]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[0]), s_cnt[0]);
        if (s_cnt[1]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[4]), s_cnt[1]);
        if (s_cnt[2]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[5]), s_cnt[2]);
        if (s_cnt[3]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[6]), s_cnt[3]);
    }
}

__global__ void dvs_stage2_filter_render_opt_kernel(
    const uint8_t* __restrict__ gray,
    const uint8_t* __restrict__ color_bgr,
    const int8_t* __restrict__ cand_pol,
    const double* __restrict__ last_ts_prev,
    double* __restrict__ last_ts_curr,
    double* __restrict__ last_ev_ts,
    int8_t* __restrict__ last_pol,
    int8_t* __restrict__ emit_pol,
    uint8_t* __restrict__ out_bgr,
    int32_t* __restrict__ meta,
    int w,
    int h,
    double ts_ms,
    double baf_window_ms,
    int baf_mode,
    int radius,
    int view_mode,
    double tau_ms) {

    __shared__ uint32_t s_cnt[5];  // [filt, on, off, spat, temp]
    __shared__ int32_t s_bbox[4];  // [min_x, min_y, max_x, max_y]
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 5) s_cnt[tid] = 0;
    if (tid == 0) {
        s_bbox[0] = w;
        s_bbox[1] = h;
        s_bbox[2] = -1;
        s_bbox[3] = -1;
    }
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) {
        int idx = y * w + x;
        int bgr_idx = idx * 3;
        int8_t pol = cand_pol[idx];
        int8_t emitted_pol = 0;

        last_ts_curr[idx] = (pol != 0) ? ts_ms : last_ts_prev[idx];

        if (pol != 0) {
            bool supported = false;
            bool spatial_ok = false;
            bool temporal_ok = false;

            if (baf_mode == BAF_MODE_OFF) {
                supported = true;
            } else {
                bool check_temporal = (baf_mode == BAF_MODE_FIXED || baf_mode == BAF_MODE_ADAPTIVE);
                int y0 = max(0, y - radius);
                int y1 = min(h - 1, y + radius);
                int x0 = max(0, x - radius);
                int x1 = min(w - 1, x + radius);

                for (int ny = y0; ny <= y1; ++ny) {
                    int row = ny * w;
                    for (int nx = x0; nx <= x1; ++nx) {
                        if (nx == x && ny == y) continue;
                        int nidx = row + nx;
                        if (cand_pol[nidx] != 0) {
                            spatial_ok = true;
                        }
                        if (check_temporal) {
                            double nts = last_ts_prev[nidx];
                            if (nts > -1e8 && (ts_ms - nts <= baf_window_ms)) {
                                temporal_ok = true;
                            }
                        }
                    }
                }
                supported = check_temporal ? (spatial_ok || temporal_ok) : spatial_ok;
            }

            if (supported) {
                last_ev_ts[idx] = ts_ms;
                last_pol[idx] = pol;
                emitted_pol = pol;
                atomicAdd(&s_cnt[0], 1u);
                if (pol > 0) atomicAdd(&s_cnt[1], 1u);
                else atomicAdd(&s_cnt[2], 1u);
                if (spatial_ok) atomicAdd(&s_cnt[3], 1u);
                if (temporal_ok) atomicAdd(&s_cnt[4], 1u);

                atomicMin(&s_bbox[0], x);
                atomicMin(&s_bbox[1], y);
                atomicMax(&s_bbox[2], x);
                atomicMax(&s_bbox[3], y);
            }
        }

        emit_pol[idx] = emitted_pol;

        if (out_bgr) {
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
        }
    }

    __syncthreads();
    if (tid == 0 && s_cnt[0] > 0) {
        atomicAdd(reinterpret_cast<uint32_t*>(&meta[1]), s_cnt[0]);
        if (s_cnt[1]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[2]), s_cnt[1]);
        if (s_cnt[2]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[3]), s_cnt[2]);
        if (s_cnt[3]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[7]), s_cnt[3]);
        if (s_cnt[4]) atomicAdd(reinterpret_cast<uint32_t*>(&meta[8]), s_cnt[4]);
        atomicMin(&meta[9], s_bbox[0]);
        atomicMin(&meta[10], s_bbox[1]);
        atomicMax(&meta[11], s_bbox[2]);
        atomicMax(&meta[12], s_bbox[3]);
    }
}

}  // namespace

CudaEventProcessor::CudaEventProcessor(int width, int height)
    : w_(width), h_(height) {
    const char* env_opt = std::getenv("EVENT_CUDA_OPT");
    if (env_opt) {
        if (std::strcmp(env_opt, "0") == 0) opt_level_ = 0;
        else if (std::strcmp(env_opt, "1") == 0) opt_level_ = 1;
        else opt_level_ = 2;
    }

    size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
    if (cudaMalloc(&d_gray_, n) != cudaSuccess ||
        cudaMalloc(&d_color_, n * 3) != cudaSuccess ||
        cudaMalloc(&d_out_bgr_, n * 3) != cudaSuccess ||
        cudaMalloc(&d_ref_log_, n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_last_ts_prev_, n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_last_ts_curr_, n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_last_ev_ts_, n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_last_pol_, n * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_cand_pol_, n * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_emit_pol_, n * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&d_counters_, 9 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_bbox_, 4 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_meta_, 13 * sizeof(int32_t)) != cudaSuccess) {
        std::fprintf(stderr, "[WARN] CUDA allocation failed, falling back to CPU\n");
        valid_ = false;
        return;
    }

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess) {
        stream_ = st;
    }
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr, e4 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);
    cudaEventCreate(&e3);
    cudaEventCreate(&e4);
    ev_start_ = e0;
    ev_h2d_ = e1;
    ev_cand_ = e2;
    ev_baf_ = e3;
    ev_d2h_ = e4;

    cudaHostAlloc(&h_gray_pinned_, n, cudaHostAllocDefault);
    cudaHostAlloc(&h_pol_pinned_, n, cudaHostAllocDefault);
    cudaHostAlloc(&h_out_bgr_pinned_, n * 3, cudaHostAllocDefault);
    cudaHostAlloc(&h_meta_pinned_, 13 * sizeof(int32_t), cudaHostAllocMapped);

    valid_ = true;
    reset();
}

CudaEventProcessor::~CudaEventProcessor() {
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    if (ev_start_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_start_));
    if (ev_h2d_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_h2d_));
    if (ev_cand_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_cand_));
    if (ev_baf_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_baf_));
    if (ev_d2h_) cudaEventDestroy(static_cast<cudaEvent_t>(ev_d2h_));
    if (h_gray_pinned_) cudaFreeHost(h_gray_pinned_);
    if (h_pol_pinned_) cudaFreeHost(h_pol_pinned_);
    if (h_out_bgr_pinned_) cudaFreeHost(h_out_bgr_pinned_);
    if (h_meta_pinned_) cudaFreeHost(h_meta_pinned_);
    if (d_gray_) cudaFree(d_gray_);
    if (d_color_) cudaFree(d_color_);
    if (d_out_bgr_) cudaFree(d_out_bgr_);
    if (d_ref_log_) cudaFree(d_ref_log_);
    if (d_last_ts_prev_) cudaFree(d_last_ts_prev_);
    if (d_last_ts_curr_) cudaFree(d_last_ts_curr_);
    if (d_last_ev_ts_) cudaFree(d_last_ev_ts_);
    if (d_last_pol_) cudaFree(d_last_pol_);
    if (d_cand_pol_) cudaFree(d_cand_pol_);
    if (d_emit_pol_) cudaFree(d_emit_pol_);
    if (d_counters_) cudaFree(d_counters_);
    if (d_bbox_) cudaFree(d_bbox_);
    if (d_meta_) cudaFree(d_meta_);
}

void CudaEventProcessor::reset() {
    if (!valid_) return;
    size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    cudaStream_t s = static_cast<cudaStream_t>(stream_);
    init_state_kernel<<<blocks, threads, 0, s>>>(d_last_ts_prev_, d_last_ts_curr_, d_last_ev_ts_, d_last_pol_, static_cast<int>(n));
    cudaStreamSynchronize(s);
    initialized_ = false;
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
    uint8_t* out_bgr,
    int8_t* polarity,
    int baf_mode,
    int baf_kernel_size) {

    CudaEventStats st{};
    st.timings.optimized_path = (opt_level_ > 0);
    if (!valid_) return st;

    auto t_wall0 = std::chrono::steady_clock::now();
    size_t n = static_cast<size_t>(w_) * static_cast<size_t>(h_);
    cudaStream_t s = (opt_level_ > 0) ? static_cast<cudaStream_t>(stream_) : nullptr;
    auto e0 = static_cast<cudaEvent_t>(ev_start_);
    auto e1 = static_cast<cudaEvent_t>(ev_h2d_);
    auto e2 = static_cast<cudaEvent_t>(ev_cand_);
    auto e3 = static_cast<cudaEvent_t>(ev_baf_);
    auto e4 = static_cast<cudaEvent_t>(ev_d2h_);

    if (!initialized_) {
        cudaMemcpyAsync(d_gray_, gray, n, cudaMemcpyHostToDevice, s);
        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);
        init_ref_kernel<<<blocks, threads, 0, s>>>(d_gray_, d_ref_log_, static_cast<int>(n));
        cudaStreamSynchronize(s);
        if (out_bgr) std::fill_n(out_bgr, n * 3, 18);
        if (polarity) std::fill_n(polarity, n, 0);
        initialized_ = true;
        return st;
    }

    int eff_mode = enable_baf ? baf_mode : BAF_MODE_OFF;
    int radius = (eff_mode == BAF_MODE_SPATIAL_5X5 || baf_kernel_size >= 5) ? 2 : 1;
    dim3 block(16, 16);
    dim3 grid((w_ + block.x - 1) / block.x, (h_ + block.y - 1) / block.y);

    if (profile_enabled_) cudaEventRecord(e0, s);

    if (opt_level_ >= 2 && h_meta_pinned_) {
        // Phase 3.5 OPT=2: Keep d_meta_ in L2-cached device memory (avoid slow uncached mapped atomics)
        // while eliminating the 3 redundant CPU std::memcpy calls via direct async stream transfers.
        for (int i = 0; i < 9; ++i) h_meta_pinned_[i] = 0;
        h_meta_pinned_[9] = w_;
        h_meta_pinned_[10] = h_;
        h_meta_pinned_[11] = -1;
        h_meta_pinned_[12] = -1;

        cudaMemcpyAsync(d_gray_, gray, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_meta_, h_meta_pinned_, 13 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        if (view_mode == VIEW_COLOR_OVERLAY && color_bgr) {
            cudaMemcpyAsync(d_color_, color_bgr, n * 3, cudaMemcpyHostToDevice, s);
        }
        if (profile_enabled_) cudaEventRecord(e1, s);

        dvs_stage1_candidate_opt_kernel<<<grid, block, 0, s>>>(
            d_gray_, d_ref_log_, d_last_ev_ts_, d_cand_pol_, d_meta_,
            w_, h_, ts_ms, c_pos, c_neg, refractory_ms);
        if (profile_enabled_) cudaEventRecord(e2, s);

        dvs_stage2_filter_render_opt_kernel<<<grid, block, 0, s>>>(
            d_gray_,
            (view_mode == VIEW_COLOR_OVERLAY && color_bgr) ? d_color_ : nullptr,
            d_cand_pol_,
            d_last_ts_prev_,
            d_last_ts_curr_,
            d_last_ev_ts_,
            d_last_pol_,
            d_emit_pol_,
            out_bgr ? d_out_bgr_ : nullptr,
            d_meta_,
            w_, h_,
            ts_ms, baf_window_ms,
            eff_mode, radius,
            view_mode, tau_ms);
        if (profile_enabled_) cudaEventRecord(e3, s);

        std::swap(d_last_ts_prev_, d_last_ts_curr_);

        if (polarity) {
            cudaMemcpyAsync(polarity, d_emit_pol_, n, cudaMemcpyDeviceToHost, s);
        }
        if (out_bgr) {
            cudaMemcpyAsync(out_bgr, d_out_bgr_, n * 3, cudaMemcpyDeviceToHost, s);
        }
        cudaMemcpyAsync(h_meta_pinned_, d_meta_, 13 * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        if (profile_enabled_) cudaEventRecord(e4, s);

        auto t_sync0 = std::chrono::steady_clock::now();
        cudaStreamSynchronize(s);
        auto t_sync1 = std::chrono::steady_clock::now();

        st.raw_events = static_cast<uint32_t>(h_meta_pinned_[0]);
        st.filtered_events = static_cast<uint32_t>(h_meta_pinned_[1]);
        st.on_events = static_cast<uint32_t>(h_meta_pinned_[2]);
        st.off_events = static_cast<uint32_t>(h_meta_pinned_[3]);
        st.candidate_events = static_cast<uint32_t>(h_meta_pinned_[4]);
        st.candidate_on = static_cast<uint32_t>(h_meta_pinned_[5]);
        st.candidate_off = static_cast<uint32_t>(h_meta_pinned_[6]);
        st.spatial_supported = static_cast<uint32_t>(h_meta_pinned_[7]);
        st.temporal_supported = static_cast<uint32_t>(h_meta_pinned_[8]);
        st.min_x = h_meta_pinned_[9];
        st.min_y = h_meta_pinned_[10];
        st.max_x = h_meta_pinned_[11];
        st.max_y = h_meta_pinned_[12];

        if (profile_enabled_) {
            cudaEventElapsedTime(&st.timings.h2d_ms, e0, e1);
            cudaEventElapsedTime(&st.timings.cand_ms, e1, e2);
            cudaEventElapsedTime(&st.timings.baf_render_ms, e2, e3);
            cudaEventElapsedTime(&st.timings.d2h_ms, e3, e4);
            st.timings.sync_ms = std::chrono::duration<float, std::milli>(t_sync1 - t_sync0).count();
        }
    } else if (opt_level_ == 1 && h_gray_pinned_ && h_meta_pinned_) {
        // Optimized path: pinned async H2D + single merged meta buffer + block shared-memory reduction
        std::memcpy(h_gray_pinned_, gray, n);
        for (int i = 0; i < 9; ++i) h_meta_pinned_[i] = 0;
        h_meta_pinned_[9] = w_;
        h_meta_pinned_[10] = h_;
        h_meta_pinned_[11] = -1;
        h_meta_pinned_[12] = -1;

        cudaMemcpyAsync(d_gray_, h_gray_pinned_, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_meta_, h_meta_pinned_, 13 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        if (view_mode == VIEW_COLOR_OVERLAY && color_bgr) {
            cudaMemcpyAsync(d_color_, color_bgr, n * 3, cudaMemcpyHostToDevice, s);
        }
        if (profile_enabled_) cudaEventRecord(e1, s);

        dvs_stage1_candidate_opt_kernel<<<grid, block, 0, s>>>(
            d_gray_, d_ref_log_, d_last_ev_ts_, d_cand_pol_, d_meta_,
            w_, h_, ts_ms, c_pos, c_neg, refractory_ms);
        if (profile_enabled_) cudaEventRecord(e2, s);

        dvs_stage2_filter_render_opt_kernel<<<grid, block, 0, s>>>(
            d_gray_,
            (view_mode == VIEW_COLOR_OVERLAY && color_bgr) ? d_color_ : nullptr,
            d_cand_pol_,
            d_last_ts_prev_,
            d_last_ts_curr_,
            d_last_ev_ts_,
            d_last_pol_,
            d_emit_pol_,
            out_bgr ? d_out_bgr_ : nullptr,
            d_meta_,
            w_, h_,
            ts_ms, baf_window_ms,
            eff_mode, radius,
            view_mode, tau_ms);
        if (profile_enabled_) cudaEventRecord(e3, s);

        std::swap(d_last_ts_prev_, d_last_ts_curr_);

        if (polarity) {
            cudaMemcpyAsync(h_pol_pinned_, d_emit_pol_, n, cudaMemcpyDeviceToHost, s);
        }
        if (out_bgr) {
            cudaMemcpyAsync(h_out_bgr_pinned_, d_out_bgr_, n * 3, cudaMemcpyDeviceToHost, s);
        }
        cudaMemcpyAsync(h_meta_pinned_, d_meta_, 13 * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        if (profile_enabled_) cudaEventRecord(e4, s);

        auto t_sync0 = std::chrono::steady_clock::now();
        cudaStreamSynchronize(s);
        auto t_sync1 = std::chrono::steady_clock::now();

        if (polarity) std::memcpy(polarity, h_pol_pinned_, n);
        if (out_bgr) std::memcpy(out_bgr, h_out_bgr_pinned_, n * 3);

        st.raw_events = static_cast<uint32_t>(h_meta_pinned_[0]);
        st.filtered_events = static_cast<uint32_t>(h_meta_pinned_[1]);
        st.on_events = static_cast<uint32_t>(h_meta_pinned_[2]);
        st.off_events = static_cast<uint32_t>(h_meta_pinned_[3]);
        st.candidate_events = static_cast<uint32_t>(h_meta_pinned_[4]);
        st.candidate_on = static_cast<uint32_t>(h_meta_pinned_[5]);
        st.candidate_off = static_cast<uint32_t>(h_meta_pinned_[6]);
        st.spatial_supported = static_cast<uint32_t>(h_meta_pinned_[7]);
        st.temporal_supported = static_cast<uint32_t>(h_meta_pinned_[8]);
        st.min_x = h_meta_pinned_[9];
        st.min_y = h_meta_pinned_[10];
        st.max_x = h_meta_pinned_[11];
        st.max_y = h_meta_pinned_[12];

        if (profile_enabled_) {
            cudaEventElapsedTime(&st.timings.h2d_ms, e0, e1);
            cudaEventElapsedTime(&st.timings.cand_ms, e1, e2);
            cudaEventElapsedTime(&st.timings.baf_render_ms, e2, e3);
            cudaEventElapsedTime(&st.timings.d2h_ms, e3, e4);
            st.timings.sync_ms = std::chrono::duration<float, std::milli>(t_sync1 - t_sync0).count();
        }
    } else {
        // Baseline path (EVENT_CUDA_OPT=0): pageable sync copies + direct global atomics
        uint32_t zero_cnt[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int32_t init_bbox[4] = {w_, h_, -1, -1};
        cudaMemcpy(d_gray_, gray, n, cudaMemcpyHostToDevice);
        if (view_mode == VIEW_COLOR_OVERLAY && color_bgr) {
            cudaMemcpy(d_color_, color_bgr, n * 3, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(d_counters_, zero_cnt, sizeof(zero_cnt), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bbox_, init_bbox, sizeof(init_bbox), cudaMemcpyHostToDevice);
        if (profile_enabled_) cudaEventRecord(e1, nullptr);

        dvs_stage1_candidate_kernel<<<grid, block>>>(
            d_gray_, d_ref_log_, d_last_ev_ts_, d_cand_pol_, d_counters_,
            w_, h_, ts_ms, c_pos, c_neg, refractory_ms);
        if (profile_enabled_) cudaEventRecord(e2, nullptr);

        dvs_stage2_filter_render_kernel<<<grid, block>>>(
            d_gray_,
            (view_mode == VIEW_COLOR_OVERLAY && color_bgr) ? d_color_ : nullptr,
            d_cand_pol_,
            d_last_ts_prev_,
            d_last_ts_curr_,
            d_last_ev_ts_,
            d_last_pol_,
            d_emit_pol_,
            d_out_bgr_,
            d_counters_,
            d_bbox_,
            w_, h_,
            ts_ms, baf_window_ms,
            eff_mode, radius,
            view_mode, tau_ms);
        if (profile_enabled_) cudaEventRecord(e3, nullptr);

        std::swap(d_last_ts_prev_, d_last_ts_curr_);

        auto t_sync0 = std::chrono::steady_clock::now();
        if (polarity) cudaMemcpy(polarity, d_emit_pol_, n, cudaMemcpyDeviceToHost);
        if (out_bgr) cudaMemcpy(out_bgr, d_out_bgr_, n * 3, cudaMemcpyDeviceToHost);
        uint32_t h_cnt[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int32_t h_bbox[4] = {0, 0, -1, -1};
        cudaMemcpy(h_cnt, d_counters_, sizeof(h_cnt), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bbox, d_bbox_, sizeof(h_bbox), cudaMemcpyDeviceToHost);
        if (profile_enabled_) cudaEventRecord(e4, nullptr);
        cudaDeviceSynchronize();
        auto t_sync1 = std::chrono::steady_clock::now();

        st.raw_events = h_cnt[0];
        st.filtered_events = h_cnt[1];
        st.on_events = h_cnt[2];
        st.off_events = h_cnt[3];
        st.candidate_events = h_cnt[4];
        st.candidate_on = h_cnt[5];
        st.candidate_off = h_cnt[6];
        st.spatial_supported = h_cnt[7];
        st.temporal_supported = h_cnt[8];
        st.min_x = h_bbox[0];
        st.min_y = h_bbox[1];
        st.max_x = h_bbox[2];
        st.max_y = h_bbox[3];

        if (profile_enabled_) {
            cudaEventElapsedTime(&st.timings.h2d_ms, e0, e1);
            cudaEventElapsedTime(&st.timings.cand_ms, e1, e2);
            cudaEventElapsedTime(&st.timings.baf_render_ms, e2, e3);
            cudaEventElapsedTime(&st.timings.d2h_ms, e3, e4);
            st.timings.sync_ms = std::chrono::duration<float, std::milli>(t_sync1 - t_sync0).count();
        }
    }

    auto t_wall1 = std::chrono::steady_clock::now();
    st.timings.total_ms = std::chrono::duration<float, std::milli>(t_wall1 - t_wall0).count();
    return st;
}
