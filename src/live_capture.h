#pragma once
#include <atomic>
#include <iostream>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <opencv2/opencv.hpp>

// Keep the camera draining while the detector runs. Count every overwritten
// sample explicitly. This does not account for drops inside the USB driver.
class LiveCapture {
    cv::VideoCapture& cap_;
    std::mutex mutex_;
    std::condition_variable ready_;
    cv::Mat latest_;
    bool failed_=false;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> read_{0}, overwritten_{0};
    std::thread thread_;

    void loop() {
        try {
            while (!stopping_) {
                cv::Mat image;
                if (!cap_.read(image) || image.empty()) break;
                std::lock_guard<std::mutex> lock(mutex_);
                ++read_;
                if (!latest_.empty()) ++overwritten_;
                latest_=std::move(image);
                ready_.notify_one();
            }
        } catch (const cv::Exception& e) { std::cerr << e.what() << std::endl; }
        std::lock_guard<std::mutex> lock(mutex_);
        failed_=true;
        ready_.notify_one();
    }
public:
    explicit LiveCapture(cv::VideoCapture& cap):cap_(cap),thread_(&LiveCapture::loop,this){}
    ~LiveCapture() { stopping_=true; thread_.join(); }
    uint64_t frames() const { return read_; }
    uint64_t skipped() const { return overwritten_; }
    bool next(cv::Mat& frame) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_for(lock,std::chrono::seconds(3),[&]{return failed_ || !latest_.empty();});
        if (latest_.empty()) return false;
        frame=std::move(latest_);
        return true;
    }
};
