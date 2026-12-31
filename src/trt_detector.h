#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float conf = 0.0f;
};

struct Detection {
    int class_id = -1;
    std::string label;
    float confidence = 0.0f;
    cv::Rect box;
    int track_id = 0;
    bool is_predicted = false;
    std::vector<Keypoint> keypoints;  // 17 COCO keypoints when produced by YOLO11n-pose
};

struct DetectTimings {
    double preprocess_ms = 0.0;
    double infer_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

class TrtYoloDetector {
public:
    TrtYoloDetector();
    ~TrtYoloDetector();

    TrtYoloDetector(const TrtYoloDetector&) = delete;
    TrtYoloDetector& operator=(const TrtYoloDetector&) = delete;

    bool load_engine(const std::string& engine_path);
    bool is_loaded() const;
    void set_cuda_preprocess(bool enable);
    bool cuda_preprocess_enabled() const;

    // Run FP16 TensorRT 10 inference on a BGR image and return NMS-filtered boxes.
    // infer_ms receives the total detect() latency in milliseconds.
    // timings optionally receives per-stage breakdown (preprocess, TRT enqueueV3, postprocess/NMS).
    std::vector<Detection> detect(const cv::Mat& bgr,
                                  float conf_thresh,
                                  float nms_thresh,
                                  double* infer_ms = nullptr,
                                  DetectTimings* timings = nullptr,
                                  std::vector<Detection>* raw_out = nullptr,
                                  float raw_conf_floor = 0.01f);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};
