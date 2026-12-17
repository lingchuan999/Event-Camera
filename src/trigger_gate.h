#pragma once
#include <algorithm>
#include <map>
#include "trt_detector.h"

class TriggerGate {
    struct Episode {
        double matched = -1e9, fired = -1e9;
        bool notified = false;
    };
    std::map<int,Episode> episodes_;
    cv::Mat previous_, delta_;
    double last_fire_ = -1e9;
public:
    std::vector<int> ids;
    void reset_scene_keep_cooldown() {
        episodes_.clear();
        previous_.release();
        ids.clear();
    }
    // Batch simultaneous targets into one inference. Pending tracks remain
    // eligible at the next global slot if still moving.
    bool update(double now, double activity, double threshold, double cooldown,
                const cv::Mat& gray, const std::vector<Detection>& detections,
                const std::vector<std::string>& targets, float high = 0,
                cv::Rect2d quiet_zone = {}) {
        ids.clear();
        for (auto it=episodes_.begin(); it!=episodes_.end();) {
            auto& e=it->second;
            if (now-e.matched >= 1.) e.notified=false;
            if (now-e.matched > cooldown+2) it=episodes_.erase(it);
            else ++it;
        }
        if (activity >= threshold && previous_.size() == gray.size() && !detections.empty()) {
            cv::absdiff(gray, previous_, delta_);
            cv::threshold(delta_, delta_, 10, 255, cv::THRESH_BINARY);
            if (cv::countNonZero(delta_) < 0.70 * gray.total()) {
                for (const auto& d : detections) {
                    if (!targets.empty() &&
                        std::find(targets.begin(), targets.end(), d.label) == targets.end()) continue;
                    auto box = d.box & cv::Rect(0, 0, gray.cols, gray.rows);
                    if (box.empty()) continue;
                    cv::Point2d center((box.x+box.width*.5)/gray.cols, (box.y+box.height*.5)/gray.rows);
                    double min_motion=quiet_zone.contains(center) ? .05 : .01;
                    if (cv::countNonZero(delta_(box)) < min_motion*box.area()) continue;
                    auto& e=episodes_[d.track_id];
                    e.matched=now;
                    if (d.confidence < high || e.notified || now-e.fired < cooldown ||
                        now-last_fire_ < cooldown) continue;
                    e.fired=now;
                    e.notified=true;
                    ids.push_back(d.track_id);
                }
            }
        }
        gray.copyTo(previous_);
        if (!ids.empty()) last_fire_=now;
        return !ids.empty();
    }
};
