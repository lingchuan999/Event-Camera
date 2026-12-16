#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <opencv2/opencv.hpp>

// Keep the camera draining while the detector runs. Count every overwritten
// sample explicitly and automatically attempt V4L2 reconnect on USB disconnect.
class LiveCapture {
    cv::VideoCapture& cap_;
    std::string device_;
    int width_ = 1280;
    int height_ = 720;
    int fps_ = 60;
    std::mutex mutex_;
    std::condition_variable ready_;
    cv::Mat latest_;
    bool failed_ = false;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> read_{0}, overwritten_{0}, reconnects_{0};
    std::thread thread_;

    bool try_reconnect() {
        if (device_.empty()) return false;
        for (int attempt = 1; attempt <= 10 && !stopping_; ++attempt) {
            std::cerr << "[WARN] Camera read failed, attempting reconnect " << attempt << "/10...\n";
            cap_.release();
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            bool ok = false;
            if (!device_.empty() && std::all_of(device_.begin(), device_.end(), ::isdigit)) {
                ok = cap_.open(std::stoi(device_), cv::CAP_V4L2);
            } else {
                ok = cap_.open(device_, cv::CAP_V4L2);
            }
            if (ok && cap_.isOpened()) {
                cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
                cap_.set(cv::CAP_PROP_FRAME_WIDTH, width_);
                cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height_);
                cap_.set(cv::CAP_PROP_FPS, fps_);
                ++reconnects_;
                std::cerr << "[INFO] Camera reconnected successfully.\n";
                return true;
            }
        }
        return false;
    }

    void loop() {
        try {
            while (!stopping_) {
                cv::Mat image;
                if (!cap_.read(image) || image.empty()) {
                    if (!try_reconnect()) break;
                    continue;
                }
                std::lock_guard<std::mutex> lock(mutex_);
                ++read_;
                if (!latest_.empty()) ++overwritten_;
                latest_ = std::move(image);
                ready_.notify_one();
            }
        } catch (const cv::Exception& e) {
            std::cerr << e.what() << std::endl;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        failed_ = true;
        ready_.notify_one();
    }

public:
    explicit LiveCapture(cv::VideoCapture& cap,
                         std::string device = "",
                         int width = 1280,
                         int height = 720,
                         int fps = 60)
        : cap_(cap),
          device_(std::move(device)),
          width_(width),
          height_(height),
          fps_(fps),
          thread_(&LiveCapture::loop, this) {}

    ~LiveCapture() {
        stopping_ = true;
        if (thread_.joinable()) thread_.join();
    }

    uint64_t frames() const { return read_; }
    uint64_t skipped() const { return overwritten_; }
    uint64_t reconnects() const { return reconnects_; }

    bool next(cv::Mat& frame) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_for(lock, std::chrono::seconds(6), [&] { return failed_ || !latest_.empty(); });
        if (latest_.empty()) return false;
        frame = std::move(latest_);
        return true;
    }
};
