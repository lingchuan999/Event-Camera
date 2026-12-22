#pragma once
// Phase 5.0: RTSP network camera source with stream-loss detection and bounded
// exponential-backoff reconnect.
//
// Design notes
//   * One pull, many viewers: the source decodes a single RTSP stream and keeps only
//     the latest frame (drop-oldest), so downstream AI and web preview never queue.
//   * Unattended outdoor cameras must self-heal, so reconnect is unlimited by default
//     but the backoff is bounded (1 s -> 30 s) to avoid reconnect storms.
//   * Credentials never reach a log, a process argument or an HTTP response: any
//     userinfo in the RTSP URL is redacted before logging.
//   * Stream state transitions are appended to logs/stream_events.jsonl using the
//     schema in INTERFACE.md section 4.2 (ts_unix for wall clock, ts_mono for durations).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <condition_variable>
#include <sstream>
#include <string>
#include <thread>

#include <opencv2/opencv.hpp>

namespace netcam {

enum class StreamState { Starting, Online, Reconnecting, Offline };

inline const char* state_name(StreamState s) {
    switch (s) {
        case StreamState::Starting: return "starting";
        case StreamState::Online: return "online";
        case StreamState::Reconnecting: return "reconnecting";
        case StreamState::Offline: return "offline";
    }
    return "offline";
}

// Strip userinfo so a camera password can never be logged or echoed back.
inline std::string redact_url(const std::string& url) {
    const auto scheme = url.find("://");
    const auto at = url.find('@');
    if (at == std::string::npos) return url;
    if (scheme != std::string::npos && at < scheme + 3) return url;
    const std::string head = (scheme == std::string::npos) ? std::string() : url.substr(0, scheme + 3);
    return head + "***@" + url.substr(at + 1);
}

inline std::string json_escape(const std::string& in) {
    std::ostringstream out;
    for (char c : in) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(static_cast<unsigned char>(c)) << std::dec;
                } else {
                    out << c;
                }
        }
    }
    return out.str();
}

class EventLog {
public:
    explicit EventLog(std::string path) : path_(std::move(path)) {}

    void emit(const std::string& event, const std::string& extra_fields = "") {
        if (path_.empty()) return;
        std::lock_guard<std::mutex> lock(mu_);
        std::ofstream out(path_, std::ios::app);
        if (!out.is_open()) return;
        out << std::fixed << std::setprecision(6)
            << "{\"ts_unix\":" << unix_now() << ",\"ts_mono\":" << mono_now()
            << ",\"event\":\"" << json_escape(event) << "\"";
        if (!extra_fields.empty()) out << "," << extra_fields;
        out << "}\n";
    }

    static double unix_now() {
        return std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static double mono_now() {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

private:
    std::string path_;
    std::mutex mu_;
};

struct Options {
    std::string url;
    std::string transport = "tcp";     // tcp | udp
    int timeout_ms = 2000;             // ffmpeg socket timeout; bounds a blocking read
    double offline_threshold_s = 3.0;  // no new frame for this long -> offline (must be < 5 s)
    double backoff_start_s = 1.0;
    double backoff_max_s = 30.0;
    int max_attempts = 0;              // 0 = unlimited (unattended camera must self-heal)
    std::string events_path;           // logs/stream_events.jsonl
    int width_hint = 0;
    int height_hint = 0;
};

class RtspSource {
public:
    explicit RtspSource(Options opts)
        : opts_(std::move(opts)),
          log_(opts_.events_path),
          offline_threshold_(std::max(0.5, opts_.offline_threshold_s)),
          backoff_start_(std::max(0.1, opts_.backoff_start_s)),
          backoff_max_(std::max(backoff_start_, opts_.backoff_max_s)),
          thread_(&RtspSource::loop, this),
          watchdog_thread_(&RtspSource::watchdog, this) {}

    ~RtspSource() { stop(); }

    void stop() {
        if (stopping_.exchange(true)) return;
        ready_.notify_all();
        if (thread_.joinable()) thread_.join();
        if (watchdog_thread_.joinable()) watchdog_thread_.join();
    }

    // Returns true only when a NEW decoded frame is available. A false return means
    // "nothing new yet" (offline, reconnecting or simply no frame in the wait window);
    // callers must keep serving the last valid frame rather than tearing down.
    bool next(cv::Mat& frame, int wait_ms = 200) {
        std::unique_lock<std::mutex> lock(mu_);
        const uint64_t seen = consumed_seq_;
        ready_.wait_for(lock, std::chrono::milliseconds(wait_ms),
                        [&] { return stopping_ || seq_ != seen; });
        if (stopping_ || seq_ == seen || latest_.empty()) return false;
        frame = latest_;
        consumed_seq_ = seq_;
        return true;
    }

    // Last decoded frame regardless of freshness; used to keep serving a picture while offline.
    bool last_frame(cv::Mat& frame) {
        std::lock_guard<std::mutex> lock(mu_);
        if (latest_.empty()) return false;
        frame = latest_;
        return true;
    }

    StreamState state() const { return state_.load(); }
    uint64_t frame_seq() const { return seq_.load(); }
    uint64_t reconnect_attempts() const { return attempts_.load(); }
    uint64_t reconnect_successes() const { return successes_.load(); }
    double last_frame_unix() const { return last_frame_unix_.load(); }
    double last_frame_mono() const { return last_frame_mono_.load(); }
    double stream_uptime_mono() const { return uptime_mono_.load(); }
    int width() const { return width_.load(); }
    int height() const { return height_.load(); }
    double source_fps() const { return source_fps_.load(); }
    uint64_t decode_fails() const { return decode_fails_.load(); }
    const std::string& protocol() const { return protocol_; }

private:
    double backoff_for(int attempt) const {
        const double raw = backoff_start_ * std::pow(2.0, std::max(0, attempt - 1));
        return std::min(raw, backoff_max_);
    }

    bool open_capture() {
        // ffmpeg reads these options at open time; they bound an otherwise indefinite read
        // so a silently dead camera is detected instead of hanging the reader thread.
        std::string options = "rtsp_transport;" + opts_.transport +
                              "|stimeout;" + std::to_string(std::max(100, opts_.timeout_ms) * 1000);
        ::setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", options.c_str(), 1);
        cap_.release();
        if (!cap_.open(opts_.url, cv::CAP_FFMPEG)) return false;
        if (!cap_.isOpened()) return false;
        width_.store(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)));
        height_.store(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)));
        source_fps_.store(cap_.get(cv::CAP_PROP_FPS));
        protocol_ = "rtsp/" + opts_.transport;
        return true;
    }

    void set_state(StreamState next) { state_.store(next); }

    void mark_offline(const std::string& reason) {
        if (state_.load() == StreamState::Offline) return;
        set_state(StreamState::Offline);
        if (offline_logged_.exchange(true)) return;  // one offline event per outage
        std::ostringstream f;
        f << std::fixed << std::setprecision(6)
          << "\"reason\":\"" << json_escape(reason) << "\""
          << ",\"last_frame_seq\":" << seq_.load()
          << ",\"since_last_frame_mono\":"
          << (mono_now() - last_frame_mono_.load());
        log_.emit("stream_offline", f.str());
    }

    // A camera can stop delivering frames without closing the RTSP session, so the
    // reader thread alone cannot detect every stall. The watchdog marks the stream
    // offline once no new frame has arrived for offline_threshold_s.
    //
    // It deliberately does NOT touch the VideoCapture: the reader thread may be inside
    // cap_.read(), and releasing the capture from another thread would be a data race.
    // The ffmpeg socket timeout already bounds that read, so the reader notices the
    // failure on its own and takes the reconnect path. The watchdog only publishes the
    // offline state early enough for the gateway to meet the 5-second requirement.
    void watchdog() {
        while (!stopping_) {
            std::unique_lock<std::mutex> lock(mu_);
            if (ready_.wait_for(lock, std::chrono::milliseconds(250),
                                [&] { return stopping_.load(); })) {
                return;
            }
            lock.unlock();
            if (state_.load() != StreamState::Online) continue;
            const double last = last_frame_mono_.load();
            if (last <= 0.0) continue;
            if (mono_now() - last >= offline_threshold_) {
                mark_offline("no_new_frames");
            }
        }
    }

    void loop() {
        log_.emit("stream_starting",
                  "\"source\":\"" + json_escape(redact_url(opts_.url)) + "\",\"transport\":\"" +
                      json_escape(opts_.transport) + "\"");
        // `failures` counts consecutive failed connect attempts in the current outage.
        // The first connect at startup is not a reconnect, so no backoff and no
        // reconnect_attempt event is emitted for it.
        int failures = 0;
        bool ever_online = false;
        double offline_since_mono = 0.0;

        while (!stopping_) {
            if (!cap_.isOpened()) {
                if (failures > 0) {
                    // Already in an outage: keep the state offline so a viewer is never
                    // told the stream is fine while reconnecting, then wait out the backoff.
                    set_state(StreamState::Offline);
                    const int attempt = failures + 1;
                    const double delay = backoff_for(failures);
                    std::ostringstream f;
                    f << std::fixed << std::setprecision(6)
                      << "\"attempt\":" << attempt
                      << ",\"backoff_mono\":" << delay
                      << ",\"max_attempts\":" << opts_.max_attempts;
                    log_.emit("reconnect_attempt", f.str());
                    if (!sleep_interruptible(delay)) return;
                    if (opts_.max_attempts > 0 && attempt > opts_.max_attempts) {
                        std::ostringstream g;
                        g << "\"attempt\":" << (attempt - 1) << ",\"total_downtime_mono\":"
                          << std::fixed << std::setprecision(6)
                          << (offline_since_mono > 0.0 ? mono_now() - offline_since_mono : 0.0);
                        log_.emit("reconnect_gave_up", g.str());
                        if (!sleep_interruptible(backoff_max_)) return;
                        failures = 0;
                        continue;
                    }
                } else if (!ever_online) {
                    set_state(StreamState::Starting);
                }
                attempts_.fetch_add(1);
                if (!open_capture()) {
                    ++failures;
                    std::ostringstream f;
                    f << "\"attempt\":" << failures << ",\"error\":\"open_failed\"";
                    log_.emit("reconnect_failed", f.str());
                    if (offline_since_mono == 0.0) offline_since_mono = mono_now();
                    mark_offline("open_failed");
                    continue;
                }
                const uint64_t seq_before = seq_.load();
                set_state(StreamState::Online);
                offline_logged_.store(false);
                if (ever_online) {
                    std::ostringstream f;
                    f << std::fixed << std::setprecision(6)
                      // The attempt that just succeeded is one past the recorded failures,
                      // matching the last reconnect_attempt event.
                      << "\"attempt\":" << (failures + 1)
                      << ",\"downtime_mono\":"
                      << (offline_since_mono > 0.0 ? mono_now() - offline_since_mono : 0.0)
                      << ",\"frame_seq_resume\":" << seq_before;
                    log_.emit("reconnect_success", f.str());
                    successes_.fetch_add(1);
                } else {
                    log_.emit("stream_online", "\"frame_seq\":" + std::to_string(seq_before));
                }
                failures = 0;
                offline_since_mono = 0.0;
                online_since_mono_ = 0.0;
                ever_online = true;
            }

            cv::Mat frame;
            const bool ok = cap_.read(frame) && !frame.empty();
            if (!ok) {
                decode_fails_.fetch_add(1);
                if (offline_since_mono == 0.0) offline_since_mono = mono_now();
                mark_offline("read_failed");
                cap_.release();
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                latest_ = frame;
                seq_.fetch_add(1);
            }
            ready_.notify_all();
            const double now_mono = mono_now();
            last_frame_unix_.store(unix_now());
            last_frame_mono_.store(now_mono);
            if (state_.load() != StreamState::Online) {
                // First frame after a stall: the connection was already re-established by
                // the branch above, so this only clears a watchdog-triggered offline mark.
                set_state(StreamState::Online);
                offline_logged_.store(false);
            }
            if (online_since_mono_ == 0.0) online_since_mono_ = now_mono;
            uptime_mono_.store(now_mono - online_since_mono_);
            offline_since_mono = 0.0;
        }
        log_.emit("stream_stopped");
    }

    bool sleep_interruptible(double seconds) {
        std::unique_lock<std::mutex> lock(mu_);
        return !ready_.wait_for(lock, std::chrono::duration<double>(seconds),
                                [&] { return stopping_.load(); });
    }

    static double unix_now() { return EventLog::unix_now(); }
    static double mono_now() { return EventLog::mono_now(); }

    Options opts_;
    EventLog log_;
    cv::VideoCapture cap_;
    double offline_threshold_;
    double backoff_start_;
    double backoff_max_;
    std::string protocol_ = "rtsp";

    std::mutex mu_;
    std::condition_variable ready_;
    cv::Mat latest_;
    // Read by the pipeline thread, the watchdog and HTTP handlers, written by the
    // reader thread, so it must be atomic rather than a plain counter.
    std::atomic<uint64_t> seq_{0};
    uint64_t consumed_seq_ = 0;

    std::atomic<bool> stopping_{false};
    std::atomic<bool> offline_logged_{false};
    std::atomic<StreamState> state_{StreamState::Starting};
    std::atomic<uint64_t> attempts_{0};
    std::atomic<uint64_t> successes_{0};
    std::atomic<uint64_t> decode_fails_{0};
    std::atomic<double> last_frame_unix_{0.0};
    std::atomic<double> last_frame_mono_{0.0};
    std::atomic<double> uptime_mono_{0.0};
    std::atomic<int> width_{0};
    std::atomic<int> height_{0};
    std::atomic<double> source_fps_{0.0};
    double online_since_mono_ = 0.0;
    std::thread thread_;
    std::thread watchdog_thread_;
};

}  // namespace netcam
