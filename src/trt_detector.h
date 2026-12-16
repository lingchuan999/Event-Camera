#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

struct Detection {
    int class_id = -1;
    std::string label;
    float confidence = 0.0f;
    cv::Rect box;
    int track_id = 0;
};

class TrtYoloDetector {
public:
    TrtYoloDetector();
    ~TrtYoloDetector();

    TrtYoloDetector(const TrtYoloDetector&) = delete;
    TrtYoloDetector& operator=(const TrtYoloDetector&) = delete;

    bool load_engine(const std::string& engine_path);
    bool is_loaded() const;

    // Run FP16 TensorRT 10 inference on a BGR image and return NMS-filtered boxes.
    // infer_ms receives the pure inference + postprocess latency in milliseconds.
    std::vector<Detection> detect(const cv::Mat& bgr,
                                  float conf_thresh,
                                  float nms_thresh,
                                  double* infer_ms = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};
