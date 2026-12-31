#include "trt_detector.h"

#ifdef USE_TRT

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace {

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << "\n";
        }
    }
};

static const char* kCocoNames[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
};

}  // namespace

#ifdef USE_CUDA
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
    cudaStream_t stream);
#endif

struct TrtYoloDetector::Impl {
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;

    std::string input_name;
    std::string output_name;
    int input_w = 640;
    int input_h = 640;
    int out_dim1 = 84;
    int out_dim2 = 8400;
    bool transposed_output = false;  // true if [1, 8400, 84], false if [1, 84, 8400]

    float* d_input = nullptr;
    float* d_output = nullptr;
    float* h_input = nullptr;
    float* h_output = nullptr;
    uint8_t* d_src_bgr = nullptr;
    size_t d_src_cap = 0;
    size_t in_elems = 0;
    size_t out_elems = 0;
    bool use_cuda_pre = true;
    bool loaded = false;

    ~Impl() {
        if (d_input) cudaFree(d_input);
        if (d_output) cudaFree(d_output);
        if (d_src_bgr) cudaFree(d_src_bgr);
        if (h_input) cudaFreeHost(h_input);
        if (h_output) cudaFreeHost(h_output);
        if (stream) cudaStreamDestroy(stream);
    }
};

TrtYoloDetector::TrtYoloDetector() : impl_(new Impl()) {}
TrtYoloDetector::~TrtYoloDetector() { delete impl_; }

bool TrtYoloDetector::is_loaded() const {
    return impl_ && impl_->loaded;
}

void TrtYoloDetector::set_cuda_preprocess(bool enable) {
    if (impl_) impl_->use_cuda_pre = enable;
}

bool TrtYoloDetector::cuda_preprocess_enabled() const {
    return impl_ && impl_->use_cuda_pre;
}

bool TrtYoloDetector::load_engine(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[WARN] Cannot open TensorRT engine: " << engine_path << "\n";
        return false;
    }
    size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<char> plan(size);
    if (!file.read(plan.data(), static_cast<std::streamsize>(size))) {
        std::cerr << "[WARN] Failed to read TensorRT engine: " << engine_path << "\n";
        return false;
    }

    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
    if (!impl_->runtime) return false;

    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(plan.data(), size));
    if (!impl_->engine) return false;

    impl_->context.reset(impl_->engine->createExecutionContext());
    if (!impl_->context) return false;

    int nb = impl_->engine->getNbIOTensors();
    for (int i = 0; i < nb; ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        auto mode = impl_->engine->getTensorIOMode(name);
        auto dims = impl_->engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            impl_->input_name = name;
            if (dims.nbDims == 4) {
                impl_->input_h = (dims.d[2] > 0) ? dims.d[2] : 640;
                impl_->input_w = (dims.d[3] > 0) ? dims.d[3] : 640;
            }
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && impl_->output_name.empty()) {
            impl_->output_name = name;
            if (dims.nbDims == 3) {
                impl_->out_dim1 = dims.d[1];
                impl_->out_dim2 = dims.d[2];
                impl_->transposed_output = (impl_->out_dim1 > impl_->out_dim2);
            }
        }
    }

    if (impl_->input_name.empty() || impl_->output_name.empty()) {
        std::cerr << "[WARN] Could not identify TRT input/output tensors\n";
        return false;
    }

    impl_->in_elems = static_cast<size_t>(3) * impl_->input_h * impl_->input_w;
    impl_->out_elems = static_cast<size_t>(impl_->out_dim1) * impl_->out_dim2;

    if (cudaHostAlloc(&impl_->h_input, impl_->in_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&impl_->h_output, impl_->out_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&impl_->d_input, impl_->in_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&impl_->d_output, impl_->out_elems * sizeof(float)) != cudaSuccess ||
        cudaStreamCreate(&impl_->stream) != cudaSuccess) {
        std::cerr << "[WARN] CUDA malloc/stream creation failed for TRT detector\n";
        return false;
    }

    impl_->context->setTensorAddress(impl_->input_name.c_str(), impl_->d_input);
    impl_->context->setTensorAddress(impl_->output_name.c_str(), impl_->d_output);
    impl_->loaded = true;

    std::cout << "[INFO] Loaded TensorRT 10 engine: " << engine_path
              << " (in=" << impl_->input_name << " " << impl_->input_w << "x" << impl_->input_h
              << ", out=" << impl_->output_name << " [" << impl_->out_dim1 << "x" << impl_->out_dim2 << "])\n";
    return true;
}

std::vector<Detection> TrtYoloDetector::detect(const cv::Mat& bgr,
                                               float conf_thresh,
                                               float nms_thresh,
                                               double* infer_ms,
                                               DetectTimings* timings,
                                               std::vector<Detection>* raw_out,
                                               float raw_conf_floor) {
    std::vector<Detection> results;
    if (!impl_->loaded || bgr.empty()) return results;

    auto t0 = std::chrono::steady_clock::now();

    // Letterbox resize keeping aspect ratio
    const int src_w = bgr.cols;
    const int src_h = bgr.rows;
    const int dst_w = impl_->input_w;
    const int dst_h = impl_->input_h;

    float scale = std::min(static_cast<float>(dst_w) / src_w,
                           static_cast<float>(dst_h) / src_h);
    int new_w = static_cast<int>(std::round(src_w * scale));
    int new_h = static_cast<int>(std::round(src_h * scale));
    int pad_x = (dst_w - new_w) / 2;
    int pad_y = (dst_h - new_h) / 2;

#ifdef USE_CUDA
    if (impl_->use_cuda_pre) {
        size_t src_bytes = static_cast<size_t>(src_w) * src_h * 3;
        if (src_bytes > impl_->d_src_cap) {
            if (impl_->d_src_bgr) cudaFree(impl_->d_src_bgr);
            if (cudaMalloc(&impl_->d_src_bgr, src_bytes) == cudaSuccess) {
                impl_->d_src_cap = src_bytes;
            } else {
                impl_->d_src_bgr = nullptr;
                impl_->d_src_cap = 0;
            }
        }
    }
    if (impl_->use_cuda_pre && impl_->d_src_bgr && bgr.isContinuous()) {
        size_t src_bytes = static_cast<size_t>(src_w) * src_h * 3;
        cudaMemcpyAsync(impl_->d_src_bgr, bgr.data, src_bytes,
                        cudaMemcpyHostToDevice, impl_->stream);
        launch_yolo_preprocess_cuda(impl_->d_src_bgr, src_w, src_h,
                                    impl_->d_input, dst_w, dst_h,
                                    new_w, new_h, pad_x, pad_y, impl_->stream);
        cudaStreamSynchronize(impl_->stream);
        auto t_pre_end = std::chrono::steady_clock::now();

        impl_->context->enqueueV3(impl_->stream);
        cudaMemcpyAsync(impl_->h_output, impl_->d_output,
                        impl_->out_elems * sizeof(float),
                        cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);

        auto t_inf_end = std::chrono::steady_clock::now();
        if (timings) {
            timings->preprocess_ms = std::chrono::duration<double, std::milli>(t_pre_end - t0).count();
            timings->infer_ms = std::chrono::duration<double, std::milli>(t_inf_end - t_pre_end).count();
        }
    } else
#endif
    {
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(new_w, new_h));
        cv::Mat canvas(dst_h, dst_w, CV_8UC3, cv::Scalar(114, 114, 114));
        resized.copyTo(canvas(cv::Rect(pad_x, pad_y, new_w, new_h)));

        // HWC BGR uint8 -> NCHW RGB float32 [0, 1]
        const int plane = dst_w * dst_h;
        float* r_ptr = impl_->h_input;
        float* g_ptr = r_ptr + plane;
        float* b_ptr = g_ptr + plane;
        constexpr float inv255 = 1.0f / 255.0f;

        for (int y = 0; y < dst_h; ++y) {
            const cv::Vec3b* row = canvas.ptr<cv::Vec3b>(y);
            int base = y * dst_w;
            for (int x = 0; x < dst_w; ++x) {
                b_ptr[base + x] = row[x][0] * inv255;
                g_ptr[base + x] = row[x][1] * inv255;
                r_ptr[base + x] = row[x][2] * inv255;
            }
        }

        auto t_pre_end = std::chrono::steady_clock::now();

        cudaMemcpyAsync(impl_->d_input, impl_->h_input,
                        impl_->in_elems * sizeof(float),
                        cudaMemcpyHostToDevice, impl_->stream);
        impl_->context->enqueueV3(impl_->stream);
        cudaMemcpyAsync(impl_->h_output, impl_->d_output,
                        impl_->out_elems * sizeof(float),
                        cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);

        auto t_inf_end = std::chrono::steady_clock::now();
        if (timings) {
            timings->preprocess_ms = std::chrono::duration<double, std::milli>(t_pre_end - t0).count();
            timings->infer_ms = std::chrono::duration<double, std::milli>(t_inf_end - t_pre_end).count();
        }
    }
    auto t_post_start = std::chrono::steady_clock::now();

    // Decode YOLOv8/11 output:
    //   - detection: [1, 84, 8400] (4 box + 80 classes)
    //   - pose:      [1, 56, 8400] (4 box + 1 person conf + 17*3 keypoints)
    const int num_attrs = impl_->transposed_output ? impl_->out_dim2 : impl_->out_dim1;
    const int num_boxes = impl_->transposed_output ? impl_->out_dim1 : impl_->out_dim2;
    const bool is_pose = (num_attrs == 56);
    const int num_classes = is_pose ? 1 : (num_attrs - 4);
    const float* out = impl_->h_output;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;
    std::vector<int> box_indices;
    boxes.reserve(64);
    scores.reserve(64);
    class_ids.reserve(64);
    box_indices.reserve(64);

    for (int i = 0; i < num_boxes; ++i) {
        float best_score = 0.0f;
        int best_cls = -1;
        if (is_pose) {
            best_score = impl_->transposed_output
                             ? out[i * num_attrs + 4]
                             : out[4 * num_boxes + i];
            best_cls = 0;  // "person"
        } else {
            for (int c = 0; c < num_classes; ++c) {
                float s = impl_->transposed_output
                              ? out[i * num_attrs + (4 + c)]
                              : out[(4 + c) * num_boxes + i];
                if (s > best_score) {
                    best_score = s;
                    best_cls = c;
                }
            }
        }
        float min_keep = raw_out ? std::min(conf_thresh, raw_conf_floor) : conf_thresh;
        if (best_score < min_keep) continue;

        float cx = impl_->transposed_output ? out[i * num_attrs + 0] : out[0 * num_boxes + i];
        float cy = impl_->transposed_output ? out[i * num_attrs + 1] : out[1 * num_boxes + i];
        float bw = impl_->transposed_output ? out[i * num_attrs + 2] : out[2 * num_boxes + i];
        float bh = impl_->transposed_output ? out[i * num_attrs + 3] : out[3 * num_boxes + i];

        float x1 = (cx - bw * 0.5f - pad_x) / scale;
        float y1 = (cy - bh * 0.5f - pad_y) / scale;
        float x2 = (cx + bw * 0.5f - pad_x) / scale;
        float y2 = (cy + bh * 0.5f - pad_y) / scale;

        int ix1 = std::clamp(static_cast<int>(x1), 0, src_w - 1);
        int iy1 = std::clamp(static_cast<int>(y1), 0, src_h - 1);
        int ix2 = std::clamp(static_cast<int>(x2), 0, src_w - 1);
        int iy2 = std::clamp(static_cast<int>(y2), 0, src_h - 1);
        if (ix2 <= ix1 || iy2 <= iy1) continue;

        if (raw_out) {
            Detection rd;
            rd.class_id = best_cls;
            rd.label = (best_cls >= 0 && best_cls < 80) ? kCocoNames[best_cls] : "obj";
            rd.confidence = best_score;
            rd.box = cv::Rect(ix1, iy1, ix2 - ix1, iy2 - iy1);
            raw_out->push_back(rd);
        }
        if (best_score < conf_thresh) continue;

        boxes.emplace_back(ix1, iy1, ix2 - ix1, iy2 - iy1);
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
        box_indices.push_back(i);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, conf_thresh, nms_thresh, keep);

    for (int idx : keep) {
        Detection d;
        d.class_id = class_ids[idx];
        d.label = (d.class_id >= 0 && d.class_id < 80) ? kCocoNames[d.class_id] : "obj";
        d.confidence = scores[idx];
        d.box = boxes[idx];
        if (is_pose) {
            const int bi = box_indices[idx];
            d.keypoints.resize(17);
            for (int k = 0; k < 17; ++k) {
                const int base = 5 + k * 3;
                float raw_kx = impl_->transposed_output
                                   ? out[bi * num_attrs + base]
                                   : out[base * num_boxes + bi];
                float raw_ky = impl_->transposed_output
                                   ? out[bi * num_attrs + base + 1]
                                   : out[(base + 1) * num_boxes + bi];
                float raw_kc = impl_->transposed_output
                                   ? out[bi * num_attrs + base + 2]
                                   : out[(base + 2) * num_boxes + bi];
                d.keypoints[k].x = std::clamp((raw_kx - pad_x) / scale, 0.0f, static_cast<float>(src_w - 1));
                d.keypoints[k].y = std::clamp((raw_ky - pad_y) / scale, 0.0f, static_cast<float>(src_h - 1));
                d.keypoints[k].conf = raw_kc;
            }
        }
        results.push_back(std::move(d));
    }

    auto t1 = std::chrono::steady_clock::now();
    double total = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (infer_ms) {
        *infer_ms = total;
    }
    if (timings) {
        timings->postprocess_ms = std::chrono::duration<double, std::milli>(t1 - t_post_start).count();
        timings->total_ms = total;
    }
    return results;
}

#else

struct TrtYoloDetector::Impl {};
TrtYoloDetector::TrtYoloDetector() : impl_(nullptr) {}
TrtYoloDetector::~TrtYoloDetector() {}
bool TrtYoloDetector::load_engine(const std::string&) { return false; }
bool TrtYoloDetector::is_loaded() const { return false; }
void TrtYoloDetector::set_cuda_preprocess(bool) {}
bool TrtYoloDetector::cuda_preprocess_enabled() const { return false; }
std::vector<Detection> TrtYoloDetector::detect(const cv::Mat&, float, float, double*, DetectTimings*, std::vector<Detection>*, float) { return {}; }

#endif
