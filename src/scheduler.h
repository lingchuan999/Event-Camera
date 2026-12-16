#pragma once

#include "trt_detector.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

enum class SchedState {
    STATIC_EMPTY = 0,
    STABLE_TARGETS = 1,
    NORMAL_MOTION = 2,
    FAST_MOTION = 3,
    MULTI_CROSSING = 4,
    TARGET_LOST = 5,
    GLOBAL_LIGHT_CHANGE = 6,
};

inline const char* sched_state_name(SchedState s) {
    switch (s) {
        case SchedState::STATIC_EMPTY: return "STATIC_EMPTY";
        case SchedState::STABLE_TARGETS: return "STABLE_TARGETS";
        case SchedState::NORMAL_MOTION: return "NORMAL_MOTION";
        case SchedState::FAST_MOTION: return "FAST_MOTION";
        case SchedState::MULTI_CROSSING: return "MULTI_CROSSING";
        case SchedState::TARGET_LOST: return "TARGET_LOST";
        case SchedState::GLOBAL_LIGHT_CHANGE: return "GLOBAL_LIGHT_CHANGE";
    }
    return "UNKNOWN";
}

struct SchedulerSignals {
    double activity_pct = 0.0;        // Full-frame filtered event activity (%)
    double roi_event_density = 0.0;   // Max event density (%) inside active target ROIs
    int target_count = 0;             // Current active tracks
    double max_speed_px_s = 0.0;      // Max Kalman estimated speed (px/s)
    float min_conf = 1.0f;            // Minimum detection confidence among active tracks
    double track_stability = 1.0;     // Fraction of confirmed tracks (hits >= 3)
    double time_since_infer_s = 0.0;  // Elapsed seconds since last real YOLO inference
    double frame_dt_s = 0.0333;       // Real inter-frame interval in seconds
    double global_change_pct = 0.0;   // Pixel intensity jump ratio (0..100%)
    bool has_crossing = false;        // True if any two tracks overlap / cross closely
    bool target_lost = false;         // True if a confirmed track was recently lost
};

// Multi-dimensional event-driven adaptive visual detection scheduler with hysteresis.
class AdaptiveScheduler {
public:
    struct Config {
        int static_interval = 12;      // Static / empty scene: every 10-15 frames
        int stable_interval = 4;       // Stable / low-activity targets: every 3-5 frames
        int normal_interval = 2;       // Normal moving targets: every 2-3 frames
        int hysteresis_frames = 3;     // Consecutive frames required before downgrading rate
        int lost_recovery_frames = 2;  // Temporary full-rate frames after target loss
        double fast_speed_norm = 0.85; // Normalized speed (frame-widths per second) for FAST_MOTION
        double stable_speed_norm = 0.08;
        double active_event_pct = 2.0;
        double roi_active_pct = 4.0;
        double light_flash_pct = 70.0;
        double max_infer_gap_s = 0.10; // Time-bounded max detection gap (100ms default)
        float low_conf_thresh = 0.22f;
    };

    AdaptiveScheduler() = default;
    explicit AdaptiveScheduler(const Config& cfg) : cfg_(cfg) {}

    void reset() {
        state_ = SchedState::STATIC_EMPTY;
        frames_since_infer_ = 0;
        downgrade_streak_ = 0;
        lost_recovery_left_ = 0;
    }

    void set_max_interval(int max_iv) {
        cfg_.static_interval = std::clamp(max_iv, 2, 30);
    }

    void set_max_infer_gap_s(double gap_s) {
        cfg_.max_infer_gap_s = std::clamp(gap_s, 0.01, 2.0);
    }

    double max_infer_gap_s() const { return cfg_.max_infer_gap_s; }

    int max_interval() const { return cfg_.static_interval; }
    SchedState state() const { return state_; }

    // Decide whether to run YOLO on the current frame.
    bool should_detect(const SchedulerSignals& sig, uint64_t frame_idx) {
        if (frame_idx <= 1) {
            state_ = SchedState::NORMAL_MOTION;
            frames_since_infer_ = 0;
            return true;
        }

        if (sig.target_lost) {
            lost_recovery_left_ = cfg_.lost_recovery_frames;
        }

        SchedState desired = classify(sig);

        // Hysteresis: upgrade (higher detection frequency / lower interval) immediately,
        // downgrade (lower detection frequency / higher interval) only after sustained streak.
        int cur_iv = interval_for(state_);
        int des_iv = interval_for(desired);

        if (desired == SchedState::GLOBAL_LIGHT_CHANGE) {
            state_ = desired;
            downgrade_streak_ = 0;
        } else if (des_iv <= cur_iv) {
            state_ = desired;
            downgrade_streak_ = 0;
        } else {
            ++downgrade_streak_;
            if (downgrade_streak_ >= cfg_.hysteresis_frames) {
                state_ = desired;
                downgrade_streak_ = 0;
            }
        }

        if (lost_recovery_left_ > 0) --lost_recovery_left_;

        ++frames_since_infer_;
        int target_iv = interval_for(state_);
        bool run = (frames_since_infer_ >= target_iv);

        // Enforce maximum wall/source time gap when targets or active motion are present
        if (!run && (sig.target_count > 0 || sig.activity_pct >= 0.40) &&
            (sig.time_since_infer_s + 1e-4 >= cfg_.max_infer_gap_s)) {
            run = true;
        }

        if (run) {
            frames_since_infer_ = 0;
        }
        return run;
    }

private:
    SchedState classify(const SchedulerSignals& sig) const {
        if (sig.global_change_pct >= cfg_.light_flash_pct) {
            return SchedState::GLOBAL_LIGHT_CHANGE;
        }
        if (sig.target_count <= 2 && (lost_recovery_left_ > 0 || sig.target_lost)) {
            return SchedState::TARGET_LOST;
        }
        if (sig.target_count > 1 && sig.target_count <= 6 && sig.has_crossing) {
            return SchedState::MULTI_CROSSING;
        }
        // Normalize speed by a reference width of 1280px (sig.max_speed_px_s already passed as norm or px/s)
        double norm_speed = sig.max_speed_px_s / 1280.0;
        if (sig.target_count > 0 &&
            (norm_speed >= cfg_.fast_speed_norm || sig.min_conf < cfg_.low_conf_thresh)) {
            return SchedState::FAST_MOTION;
        }
        if (sig.target_count == 0) {
            if (sig.activity_pct >= cfg_.active_event_pct) {
                return SchedState::NORMAL_MOTION;
            }
            if (sig.activity_pct >= 0.40) {
                return SchedState::STABLE_TARGETS;
            }
            return SchedState::STATIC_EMPTY;
        }
        // Targets exist: low activity -> every 4 frames; normal -> every 2 frames
        if (sig.activity_pct < 1.20 &&
            (norm_speed <= cfg_.stable_speed_norm || sig.target_count <= 2)) {
            return SchedState::STABLE_TARGETS;
        }
        return SchedState::NORMAL_MOTION;
    }

    int interval_for(SchedState s) const {
        switch (s) {
            case SchedState::STATIC_EMPTY: return cfg_.static_interval;
            case SchedState::GLOBAL_LIGHT_CHANGE: return cfg_.static_interval;
            case SchedState::STABLE_TARGETS: return cfg_.stable_interval;
            case SchedState::NORMAL_MOTION: return cfg_.normal_interval;
            case SchedState::FAST_MOTION: return 1;
            case SchedState::MULTI_CROSSING: return 1;
            case SchedState::TARGET_LOST: return 1;
        }
        return 1;
    }

    Config cfg_{};
    SchedState state_ = SchedState::STATIC_EMPTY;
    int frames_since_infer_ = 0;
    int downgrade_streak_ = 0;
    int lost_recovery_left_ = 0;
};
