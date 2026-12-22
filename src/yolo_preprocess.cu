#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void yolo_letterbox_preprocess_kernel(
    const uint8_t* __restrict__ src_bgr,
    int src_w,
    int src_h,
    float* __restrict__ dst_nchw,
    int dst_w,
    int dst_h,
    int new_w,
    int new_h,
    int pad_x,
    int pad_y) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    const int plane = dst_w * dst_h;
    const int out_idx = y * dst_w + x;

    float r = 114.0f / 255.0f;
    float g = 114.0f / 255.0f;
    float b = 114.0f / 255.0f;

    int rx = x - pad_x;
    int ry = y - pad_y;
    if (rx >= 0 && rx < new_w && ry >= 0 && ry < new_h) {
        // Bilinear sampling matching OpenCV resize coordinate mapping
        float sx = (rx + 0.5f) * (static_cast<float>(src_w) / static_cast<float>(new_w)) - 0.5f;
        float sy = (ry + 0.5f) * (static_cast<float>(src_h) / static_cast<float>(new_h)) - 0.5f;
        int x0 = max(0, min(src_w - 1, static_cast<int>(floorf(sx))));
        int y0 = max(0, min(src_h - 1, static_cast<int>(floorf(sy))));
        int x1 = min(src_w - 1, x0 + 1);
        int y1 = min(src_h - 1, y0 + 1);
        float wx = fmaxf(0.0f, fminf(1.0f, sx - x0));
        float wy = fmaxf(0.0f, fminf(1.0f, sy - y0));

        const uint8_t* p00 = src_bgr + (y0 * src_w + x0) * 3;
        const uint8_t* p01 = src_bgr + (y0 * src_w + x1) * 3;
        const uint8_t* p10 = src_bgr + (y1 * src_w + x0) * 3;
        const uint8_t* p11 = src_bgr + (y1 * src_w + x1) * 3;

        float w00 = (1.0f - wx) * (1.0f - wy);
        float w01 = wx * (1.0f - wy);
        float w10 = (1.0f - wx) * wy;
        float w11 = wx * wy;

        constexpr float inv255 = 1.0f / 255.0f;
        b = (p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11) * inv255;
        g = (p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11) * inv255;
        r = (p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11) * inv255;
    }

    dst_nchw[0 * plane + out_idx] = r;
    dst_nchw[1 * plane + out_idx] = g;
    dst_nchw[2 * plane + out_idx] = b;
}

}  // namespace

extern "C" void launch_yolo_preprocess_cuda(
    const uint8_t* d_src_bgr,
    int src_w,
    int src_h,
    float* d_dst_nchw,
    int dst_w,
    int dst_h,
    int new_w,
    int new_h,
    int pad_x,
    int pad_y,
    cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
    yolo_letterbox_preprocess_kernel<<<grid, block, 0, stream>>>(
        d_src_bgr, src_w, src_h, d_dst_nchw, dst_w, dst_h, new_w, new_h, pad_x, pad_y);
}
