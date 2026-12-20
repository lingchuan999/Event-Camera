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
    std::atomic<uint64_t> reconnect_attempts_{0};
    std::atomic<bool> online_{false};
    std::thread thread_;

    // One reconnect attempt. Attempts and successes are counted separately: a
    // reopened device is not "online" until it actually delivers a new frame.
    bool reconnect_once() {
        ++reconnect_attempts_;
        std::cerr << "[WARN] Camera read failed, reconnect attempt "
                  << reconnect_attempts_.load() << "\n";
        try { cap_.release(); } catch (const cv::Exception&) {}
        for (int i = 0; i < 5 && !stopping_; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (stopping_ || device_.empty()) return false;
        bool ok = false;
        try {
            if (std::all_of(device_.begin(), device_.end(), ::isdigit)) {
                ok = cap_.open(std::stoi(device_), cv::CAP_V4L2);
            } else {
                ok = cap_.open(device_, cv::CAP_V4L2);
            }
            if (ok && cap_.isOpened()) {
                cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
                cap_.set(cv::CAP_PROP_FRAME_WIDTH, width_);
                cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height_);
                cap_.set(cv::CAP_PROP_FPS, fps_);
            } else {
                ok = false;
            }
        } catch (const cv::Exception&) {
            ok = false;
        }
        if (ok) {
            ++reconnects_;
            std::cerr << "[INFO] Camera reconnected successfully.\n";
        }
        return ok;
    }

    void loop() {
        try {
            while (!stopping_) {
                cv::Mat image;
                bool ok = false;
                try {
                    ok = cap_.read(image) && !image.empty();
                } catch (const cv::Exception& e) {
                    std::cerr << e.what() << std::endl;
                    ok = false;
                }
                if (!ok) {
                    online_ = false;
                    if (stopping_) break;
                    reconnect_once();
                    continue;
                }
                online_ = true;
                std::lock_guard<std::mutex> lock(mutex_);
                ++read_;
                if (!latest_.empty()) ++overwritten_;
                latest_ = std::move(image);
                ready_.notify_all();
            }
        } catch (const cv::Exception& e) {
            std::cerr << e.what() << std::endl;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            failed_ = true;
            online_ = false;
            ready_.notify_all();
        }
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
    uint64_t reconnect_attempts() const { return reconnect_attempts_; }
    bool online() const { return online_.load(); }

    // Wait up to timeout_ms for a NEW decoded frame. Returning false means "no
    // new frame in this window": the caller publishes the offline state and
    // serves the last valid snapshot as stale, never a fabricated new frame.
    bool next(cv::Mat& frame, uint64_t& source_seq, int timeout_ms = 500) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                        [&] { return failed_ || !latest_.empty(); });
        if (latest_.empty()) return false;
        // The producer replaces latest_ and increments read_ under this same lock.
        source_seq = read_.load();
        frame = std::move(latest_);
        return true;
    }
};
