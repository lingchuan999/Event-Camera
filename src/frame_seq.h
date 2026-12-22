#pragma once
#include <cstdint>

// Phase 5.1-A3 / C922 source sequence policy.
//
// The camera's decoded frame sequence is the truth for "is this a NEW frame?".
// Nothing here is allowed to invent a sequence number from wall-clock time,
// the number of published preview frames or a browser counter:
//
//   * seq == 0              -> invalid; never counts as a new frame
//   * seq <= last_seq       -> duplicate / old frame; not new
//   * seq >  last_seq       -> new frame (gaps are legal: frames may be skipped)
//   * no new frame within the freeze timeout -> offline; the last sequence is
//     kept so the first frame after recovery still has to advance it.
//
// Reconnect attempts and successful recoveries are counted separately. A
// recovery only becomes "online" when a genuinely new sequence arrives.
class FrameSequenceGate {
public:
    explicit FrameSequenceGate(double freeze_timeout_s = 1.5)
        : freeze_timeout_s_(freeze_timeout_s) {}

    bool accept(uint64_t seq, double now_s) {
        if (seq == 0) {
            ++invalid_;
            return false;
        }
        if (have_last_ && seq <= last_seq_) {
            ++duplicates_;
            return false;
        }
        last_seq_ = seq;
        have_last_ = true;
        ++valid_frames_;
        was_offline_ = !online_;
        if (!online_) {
            if (ever_offline_) ++recoveries_;
            online_ = true;
        }
        last_valid_s_ = now_s;
        return true;
    }

    // Called on every poll so a silent source is detected even when no frame
    // arrives at all.
    void tick(double now_s) {
        if (online_ && have_last_ && (now_s - last_valid_s_) > freeze_timeout_s_) {
            online_ = false;
            ever_offline_ = true;
        }
    }

    void note_reconnect_attempt() { ++reconnect_attempts_; }
    void note_reconnect_success() { ++reconnect_successes_; }
    void mark_offline() {
        if (online_) ever_offline_ = true;
        online_ = false;
    }

    bool online() const { return online_; }
    bool has_last() const { return have_last_; }
    uint64_t last_seq() const { return last_seq_; }
    uint64_t valid_frames() const { return valid_frames_; }
    uint64_t duplicates() const { return duplicates_; }
    uint64_t invalid() const { return invalid_; }
    uint64_t reconnect_attempts() const { return reconnect_attempts_; }
    uint64_t reconnect_successes() const { return reconnect_successes_; }
    uint64_t recoveries() const { return recoveries_; }
    bool recovered_on_last_accept() const { return was_offline_; }
    double freeze_timeout_s() const { return freeze_timeout_s_; }

private:
    double freeze_timeout_s_;
    uint64_t last_seq_ = 0;
    bool have_last_ = false;
    bool online_ = false;
    bool ever_offline_ = false;
    bool was_offline_ = false;
    double last_valid_s_ = 0.0;
    uint64_t valid_frames_ = 0;
    uint64_t duplicates_ = 0;
    uint64_t invalid_ = 0;
    uint64_t reconnect_attempts_ = 0;
    uint64_t reconnect_successes_ = 0;
    uint64_t recoveries_ = 0;
};
