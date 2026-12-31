// EventCamera (Milestone 1): Dual-Modal Color RGB + DVS Event Frontend
// Features:
//   - Color RGB + Grayscale dual-modal pipeline (Synthetic / Laptop TCP / OV9782 USB / Video)
//   - CUDA 12.6 GPU-accelerated & CPU fallback DVS log-diff + refractory + 8-neighbor BAF
//   - 3 visualization modes: Event Frame, Time Surface, Color Overlay
//   - Motion ROI bounding box + Event-Activity Cooldown Trigger Gate (hook for M2/M3)
//   - Built-in Interactive Web Monitoring Console (http://192.168.55.1:8080/)

#include <arpa/inet.h>
#include <cerrno>
#include <condition_variable>
#include <set>
#include <netinet/in.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#ifdef USE_CUDA
#include "event_cuda.h"
#else
constexpr int VIEW_EVENT_FRAME = 0;
constexpr int VIEW_TIME_SURFACE = 1;
constexpr int VIEW_COLOR_OVERLAY = 2;
constexpr int BAF_MODE_FIXED = 0;
constexpr int BAF_MODE_ADAPTIVE = 1;
constexpr int BAF_MODE_SPATIAL_3X3 = 2;
constexpr int BAF_MODE_SPATIAL_5X5 = 3;
constexpr int BAF_MODE_OFF = 4;
#endif

#include "trigger_gate.h"
#include "tracker.h"
#include "scheduler.h"
#include "live_capture.h"
#include "frame_seq.h"
#include "object_ipc.h"
#include "rtsp_source.h"
#include <cstdlib>

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running = false;
}

// Phase 5.1-A4: helpers for the memory-only held-object candidate stream.
// Crops are encoded in memory (never written as standalone image files) and
// measured at their native pixel size: nothing is upscaled.
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string base64_encode(const unsigned char* data, size_t len) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < len) {
        unsigned v = (static_cast<unsigned>(data[i]) << 16) |
                     (static_cast<unsigned>(data[i + 1]) << 8) |
                     static_cast<unsigned>(data[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back(tbl[v & 63]);
        i += 3;
    }
    if (i < len) {
        unsigned v = static_cast<unsigned>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<unsigned>(data[i + 1]) << 8;
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? tbl[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

static std::string jpeg_b64(const cv::Mat& bgr, int quality) {
    if (bgr.empty()) return "";
    std::vector<uchar> buf;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, quality};
    if (!cv::imencode(".jpg", bgr, buf, params) || buf.empty()) return "";
    return base64_encode(buf.data(), buf.size());
}

static double image_sharpness_bgr(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.rows < 3 || bgr.cols < 3) return 0.0;
    cv::Mat gray, lap;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    // Same 4-neighbour Laplacian as the Python evidence store; variance on luma.
    cv::Laplacian(gray, lap, CV_32F, 1);
    cv::Scalar mean, sd;
    cv::meanStdDev(lap, mean, sd);
    double v = sd[0] * sd[0];
    return std::isfinite(v) ? v : 0.0;
}

static double mean_saturation_bgr(const cv::Mat& bgr) {
    if (bgr.empty()) return 1.0;
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> ch;
    cv::split(hsv, ch);
    return static_cast<double>(cv::mean(ch[1])[0]) / 255.0;
}

static double mean_brightness_bgr(const cv::Mat& bgr) {
    if (bgr.empty()) return 0.0;
    cv::Scalar m = cv::mean(bgr);
    return (m[0] + m[1] + m[2]) / 3.0;
}

struct RuntimeParams {
    std::mutex mu;
    float threshold = 0.20f;
    bool enable_baf = true;
    int baf_mode = BAF_MODE_ADAPTIVE;
    int baf_kernel_size = 3;
    double baf_window_ms = 25.0;
    double refractory_ms = 2.0;
    bool adaptive_baf = true;
    int view_mode = VIEW_EVENT_FRAME;
    double tau_ms = 120.0;
    double trigger_pct = 2.0;      // Event activity % to trigger gate
    double cooldown_sec = 3.0;     // Cooldown between semantic analysis triggers
    bool use_cuda = true;
    bool enable_trt = true;
    float det_conf = 0.35f;
    float nms_thresh = 0.45f;
    int max_detection_interval = 12;
    int preview_quality = 80;
    int preview_max_width = 1280;
    bool need_event_reset = false;
    cv::Rect2d quiet_zone{};
    std::chrono::steady_clock::time_point quiet_until{};
};

struct TelemetrySnapshot {
    std::mutex mu;
    std::chrono::steady_clock::time_point last_frame{};
    double fps = 0.0, capture_fps = 0.0, encoded_fps = 0.0;
    uint64_t skipped = 0;
    int preview_clients = 0;
    double mevs = 0.0;
    double activity_pct = 0.0;
    double eff_baf_window_ms = 25.0;
    uint64_t raw_events = 0;
    uint64_t filtered_events = 0;
    uint64_t on_events = 0;
    uint64_t off_events = 0;
    bool triggered = false;
    uint64_t trigger_count = 0;
    uint64_t loop_count = 0;
    uint64_t decode_fails = 0;
    uint64_t preview_published = 0;
    uint64_t preview_overwrites = 0;
    uint64_t trigger_overwrites = 0;
    std::string backend = "CPU";
    std::string sched_state = "STATIC_EMPTY";
    int width = 0;
    int height = 0;
    bool trt_loaded = false;
    double det_ms = 0.0;
    int det_count = 0;
    std::string det_mode = "OFF";
    std::string det_summary = "none";
    // Phase 5.0 network source state (see INTERFACE.md sections 3.2 / 4.1)
    std::string source_kind = "none";
    std::string source_protocol = "";
    std::string stream_state = "starting";
    double source_fps = 0.0;
    uint64_t reconnect_attempts = 0;
    uint64_t reconnect_successes = 0;
    double stream_uptime_mono = 0.0;
    double last_source_frame_unix = 0.0;
    double last_source_frame_mono = 0.0;
    uint64_t source_frame_seq = 0;
    bool ai_online = false;
};

const std::string runtime = std::getenv("EVENT_RUNTIME") ? std::getenv("EVENT_RUNTIME") : "/tmp/event_camera";
const std::string archive = std::getenv("EVENT_LOGS") ? std::getenv("EVENT_LOGS") :
    std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/EventCamera/logs";
const std::string api_token = std::getenv("EVENT_API_TOKEN") ? std::getenv("EVENT_API_TOKEN") : "";

struct Config {
    std::string source = "synth";
    std::string img_dir;
    std::string engine_path = "models/yolov8n_fp16.engine";
    std::string engine_hi_path;           // optional second engine for mixed-resolution E experiments
    int hi_every = 0;                     // >0: every N-th full detection uses engine_hi_path
    std::string pose_engine_path;         // optional YOLO11n-pose FP16 engine for stick-figure limb/body tracking
    int pose_every = 2;                   // run pose every N-th detection frame when a person is visible
    std::string runtime_dir = runtime;
    std::string pace = "unlimited";       // unlimited | source
    std::string pace_mode = "deadline";   // deadline | relative
    double pace_lead_ms = 0.0;            // early wake before absolute deadline (diagnostic)
    std::string pace_trace_csv;           // per-frame target/wake/read/process/output monotonic trace
    std::string schedule = "adaptive";    // always | event | adaptive
    std::string tracker_mode = "kalman";  // legacy | kalman
    std::string baf_mode = "adaptive";    // fixed | adaptive | spatial3x3 | spatial5x5 | off
    std::string trace_csv;
    std::string dump_dets;
    std::string dump_raw_dets;
    std::string dump_filtered_dets;
    std::string dump_polarity;
    int width = 640;
    int height = 400;
    int fps = 120;
    double source_fps = 30.0;
    double baf_window_ms = 25.0;
    double refractory_ms = 2.0;
    int baf_kernel_size = 3;
    float low_conf = 0.12f;
    double max_pred_age = 0.35;
    double max_gap_ms = 100.0;
    std::string cuda_profile_csv;
    int port = 8080;
    std::string bind_addr = "127.0.0.1";   // Phase 5.0: loopback only; the gateway is the sole entry point
    int tcp_port = 9000;
    // Phase 5.0 RTSP network camera source
    std::string rtsp_transport = "tcp";
    int rtsp_timeout_ms = 2000;
    double rtsp_offline_threshold_s = 3.0;
    double rtsp_backoff_start_s = 1.0;
    double rtsp_backoff_max_s = 30.0;
    int rtsp_max_attempts = 0;             // 0 = unlimited; unattended cameras must self-heal
    std::vector<std::string> targets;
    int benchmark_frames = 0;
    int max_frames = 0;
    int warmup_frames = 0;
    bool side_by_side = true;
    bool export_triggers = true;
    bool cuda_preprocess = true;
    bool async_preview = true;
    bool roi_zoom = false;
    int roi_max_per_frame = -1; // -1: legacy default (2 if roi_zoom else 0); explicit 0/1/2 overrides
    int roi_interval = 1;       // run ROI every N full inferences (>=1)
    bool loop_playback = false;
    bool loop_reset_state = true;
    double duration_sec = 0.0;
    // Phase 5.1-A4-R1 held-object candidate export (memory-only IPC consumed by
    // vlm_worker --object-tracking). Off by default: when disabled there is no
    // extra encoding and no candidate stream at all.
    std::string camera_id = "cam0";
    bool object_export = false;
    int object_export_interval_ms = 200;
    int object_crop_max = 480;
    std::string object_ipc;  // abstract Unix socket name; empty -> derive from port
};

struct EventStats {
    uint64_t candidate_events = 0;
    uint64_t candidate_on = 0;
    uint64_t candidate_off = 0;
    uint64_t raw_events = 0;
    uint64_t filtered_events = 0;
    uint64_t on_events = 0;
    uint64_t off_events = 0;
    uint64_t spatial_supported = 0;
    uint64_t temporal_supported = 0;
    cv::Rect motion_roi;
};

// Length-prefixed Color JPEG-over-TCP receiver (for laptop /dev/video0)
class TcpJpegReceiver {
public:
    explicit TcpJpegReceiver(int port) : port_(port) {}
    ~TcpJpegReceiver() { stop(); }

    bool start() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int opt = 1;
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port_));
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
            ::listen(listen_fd_, 2) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        return true;
    }

    void stop() {
        if (client_fd_ >= 0) {
            ::shutdown(client_fd_, SHUT_RDWR);
            ::close(client_fd_);
            client_fd_ = -1;
        }
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
    }

    bool read_bgr(cv::Mat& bgr) {
        while (g_running) {
            if (client_fd_ < 0) {
                std::cout << "[INFO] Waiting for TCP camera sender on port " << port_ << "...\n";
                while (g_running && client_fd_ < 0) {
                    fd_set fds;
                    FD_ZERO(&fds);
                    FD_SET(listen_fd_, &fds);
                    timeval tv{0, 200000};
                    int r = ::select(listen_fd_ + 1, &fds, nullptr, nullptr, &tv);
                    if (r <= 0) continue;
                    sockaddr_in cli{};
                    socklen_t len = sizeof(cli);
                    client_fd_ = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
                }
                if (!g_running || client_fd_ < 0) return false;
                timeval timeout{3,0};
                setsockopt(client_fd_,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
                std::cout << "[INFO] TCP camera sender connected.\n";
            }

            uint32_t net_len = 0;
            if (!recv_all(client_fd_, &net_len, sizeof(net_len))) {
                close_client();
                continue;
            }
            uint32_t frame_len = ntohl(net_len);
            if (frame_len == 0 || frame_len > 10 * 1024 * 1024) {
                close_client();
                continue;
            }
            buf_.resize(frame_len);
            if (!recv_all(client_fd_, buf_.data(), frame_len)) {
                close_client();
                continue;
            }
            bgr = cv::imdecode(buf_, cv::IMREAD_COLOR);
            if (!bgr.empty()) return true;
        }
        return false;
    }

private:
    static bool recv_all(int fd, void* dst, size_t len) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (len > 0 && g_running) {
            ssize_t n = ::recv(fd, p, len, 0);
            if (n <= 0) return false;
            p += n;
            len -= static_cast<size_t>(n);
        }
        return len == 0;
    }

    void close_client() {
        if (client_fd_ >= 0) {
            ::close(client_fd_);
            client_fd_ = -1;
            std::cout << "[INFO] TCP camera sender disconnected.\n";
        }
    }

    int port_;
    int listen_fd_ = -1;
    int client_fd_ = -1;
    std::vector<uchar> buf_;
};

// Phase 5.0-R4 layered video distribution: raw (native HD), sd (half scale) and
// live (detection overlay + event view). Each tier is encoded on demand, once per
// snapshot, and shared by every viewer subscribed to that tier.
enum StreamTier { TIER_RAW = 0, TIER_SD = 1, TIER_LIVE = 2, TIER_COUNT = 3 };

struct TierPending {
    cv::Mat bgr;
    cv::Mat polarity;
    std::string meta;
    uint64_t source_seq = 0;
    bool live_side = false;
    int polar_cols = 0;
    int polar_rows = 0;
};

struct TierSnapshot {
    bool valid = false;
    std::vector<uchar> jpeg;
    cv::Mat polarity;
    std::string meta;
    std::string layout;
    std::string x_shape;
    uint64_t source_seq = 0;
    uint64_t publish_seq = 0;
    double publish_unix = 0.0;
    double publish_mono = 0.0;
    int width = 0;
    int height = 0;
};

// Interactive HTTP Monitoring Console + MJPEG Streamer + JSON API
class WebConsoleServer : public std::enable_shared_from_this<WebConsoleServer> {
public:
    WebConsoleServer(int port, RuntimeParams& params, TelemetrySnapshot& telemetry,
                     std::string bind_addr = "127.0.0.1")
        : port_(port), params_(params), telemetry_(telemetry), bind_addr_(std::move(bind_addr)) {}
    ~WebConsoleServer() { stop(); }

    bool start() {
        server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd_ < 0) return false;

        int opt = 1;
        setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        // Phase 5.0 (fixes L9): the vision backend must not be reachable from the network.
        // INADDR_ANY would expose the console, MJPEG stream, snapshots and clips directly,
        // bypassing the gateway's authentication. Only the gateway may reach this socket.
        if (bind_addr_.empty() || bind_addr_ == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, bind_addr_.c_str(), &addr.sin_addr) != 1) {
            std::cerr << "[ERROR] Invalid --bind address: " << bind_addr_ << "\n";
            ::close(server_fd_);
            server_fd_ = -1;
            return false;
        }
        addr.sin_port = htons(static_cast<uint16_t>(port_));

        if (::bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
            ::listen(server_fd_, 16) < 0) {
            ::close(server_fd_);
            server_fd_ = -1;
            return false;
        }

        running_ = true;
        accept_thread_ = std::thread(&WebConsoleServer::accept_loop, this);
        for (int t = 0; t < TIER_COUNT; ++t) {
            tier_threads_[t] = std::thread(&WebConsoleServer::tier_loop, this, t);
        }
        return true;
    }

    void stop() {
        running_ = false;
        for (int t = 0; t < TIER_COUNT; ++t) tier_cv_[t].notify_all();
        for (int t = 0; t < TIER_COUNT; ++t) {
            if (tier_threads_[t].joinable()) tier_threads_[t].join();
        }
        if (server_fd_ >= 0) {
            ::shutdown(server_fd_, SHUT_RDWR);
        }
        if (accept_thread_.joinable()) accept_thread_.join();
        std::unique_lock<std::mutex> lock(clients_mu_);
        for (int fd:clients_) ::shutdown(fd,SHUT_RDWR);
        finished_.wait(lock,[this]{return clients_.empty();});
        if (server_fd_>=0) {
            ::close(server_fd_);
            server_fd_=-1;
        }
    }

    int active_stream_clients() const { return stream_clients_.load(); }
    double encoded_fps() const { return encoded_fps_.load(); }
    uint64_t preview_published() const { return preview_published_.load(); }
    uint64_t preview_overwrites() const { return preview_overwrites_.load(); }

    bool tier_active(int t) const {
        return running_.load() && t >= 0 && t < TIER_COUNT && tier_subs_[t].load() > 0;
    }
    int tier_subscribers(int t) const { return tier_subs_[t].load(); }

    // Async capacity=1 Drop-Oldest per-tier submission. Encoding only runs while that
    // tier has at least one subscriber, so an unwatched tier costs no JPEG work.
    void submit_tier(int t, const cv::Mat& bgr, const cv::Mat& polarity,
                     const std::string& meta, uint64_t source_seq, bool live_side,
                     int polar_cols, int polar_rows, bool async_mode = true) {
        if (t < 0 || t >= TIER_COUNT || !tier_active(t) || bgr.empty()) return;
        if (!async_mode) {
            TierPending p;
            bgr.copyTo(p.bgr);
            if (t == TIER_LIVE && !polarity.empty()) polarity.copyTo(p.polarity);
            p.meta = meta; p.source_seq = source_seq; p.live_side = live_side;
            p.polar_cols = polar_cols; p.polar_rows = polar_rows;
            encode_tier(t, std::move(p));
            return;
        }
        {
            std::lock_guard<std::mutex> lk(tier_mu_[t]);
            if (tier_has_pending_[t]) ++tier_overwrites_[t];
            bgr.copyTo(tier_pending_[t].bgr);
            if (t == TIER_LIVE && !polarity.empty()) polarity.copyTo(tier_pending_[t].polarity);
            tier_pending_[t].meta = meta;
            tier_pending_[t].source_seq = source_seq;
            tier_pending_[t].live_side = live_side;
            tier_pending_[t].polar_cols = polar_cols;
            tier_pending_[t].polar_rows = polar_rows;
            tier_has_pending_[t] = true;
        }
        tier_cv_[t].notify_one();
    }

private:
    static const char* tier_name_of(int t) {
        return t == TIER_RAW ? "raw" : (t == TIER_SD ? "sd" : "live");
    }

    void tier_unsubscribe(int t) {
        int left = tier_subs_[t].fetch_sub(1) - 1;
        if (left <= 0) {
            // No viewers left: drop any queued frame so memory is released immediately.
            std::lock_guard<std::mutex> lk(tier_mu_[t]);
            tier_has_pending_[t] = false;
            tier_pending_[t] = TierPending();
        }
    }

    void encode_tier(int t, TierPending&& p) {
        if (p.bgr.empty()) return;
        int quality = 80, max_w = 1280;
        {
            std::lock_guard<std::mutex> lk(params_.mu);
            quality = std::clamp(params_.preview_quality, 40, 95);
            max_w = std::clamp(params_.preview_max_width, 320, 1920);
        }
        cv::Mat scaled, out;
        std::string layout;
        const int src_w = p.bgr.cols, src_h = p.bgr.rows;
        if (t == TIER_RAW) {
            // Native clean source frame: full geometry, full field of view, no overlay
            // and no artificial upscaling (below-720p input keeps its real size).
            cv::Mat(p.bgr).copyTo(out);
            layout = "single;source=" + std::to_string(out.cols) + "x" + std::to_string(out.rows);
        } else if (t == TIER_SD) {
            int w = std::max(2, (src_w + 1) / 2);
            int h = std::max(2, (src_h + 1) / 2);
            cv::resize(p.bgr, out, cv::Size(w, h), 0, 0, cv::INTER_AREA);
            layout = "single;scale=0.5;source=" + std::to_string(src_w) + "x" +
                     std::to_string(src_h) + ";out=" + std::to_string(out.cols) + "x" +
                     std::to_string(out.rows);
        } else {
            const cv::Mat* src = &p.bgr;
            if (p.bgr.cols > max_w) {
                int out_h = std::max(2, (int)((long long)p.bgr.rows * max_w / p.bgr.cols));
                cv::resize(p.bgr, scaled, cv::Size(max_w, out_h), 0, 0, cv::INTER_AREA);
                src = &scaled;
            }
            cv::Mat(*src).copyTo(out);
            if (p.live_side) {
                int cw = out.cols / 2, ew = out.cols - cw;
                layout = "side_by_side;color=" + std::to_string(cw) + "x" + std::to_string(out.rows) +
                         ";event=" + std::to_string(ew) + "x" + std::to_string(out.rows) +
                         ";total=" + std::to_string(out.cols) + "x" + std::to_string(out.rows);
            } else {
                layout = "single;event=" + std::to_string(out.cols) + "x" + std::to_string(out.rows);
            }
        }
        std::vector<uchar> buf;
        std::vector<int> enc_params = {cv::IMWRITE_JPEG_QUALITY, quality};
        if (!cv::imencode(".jpg", out, buf, enc_params)) return;
        const double pub_unix = netcam::EventLog::unix_now();
        const double pub_mono = netcam::EventLog::mono_now();
        {
            std::lock_guard<std::mutex> lk(snap_mu_[t]);
            TierSnapshot& s = tier_snap_[t];
            s.jpeg.swap(buf);
            if (t == TIER_LIVE) {
                if (!p.polarity.empty()) p.polarity.copyTo(s.polarity);
                else s.polarity.release();
            } else {
                s.polarity.release();
            }
            s.meta = p.meta;
            s.layout = layout;
            s.source_seq = p.source_seq;
            s.publish_seq += 1;
            s.publish_unix = pub_unix;
            s.publish_mono = pub_mono;
            s.width = out.cols;
            s.height = out.rows;
            s.x_shape = std::to_string(p.polar_cols) + "," + std::to_string(p.polar_rows) +
                        "," + std::to_string(s.publish_seq);
            s.valid = true;
        }
        ++tier_encoded_[t];
        if (t == TIER_LIVE) {
            ++preview_published_;
        }
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - tier_fps_t0_[t]).count();
        if (dt >= 1.0) {
            tier_fps_[t].store((double)(tier_encoded_[t].load() - tier_fps_base_[t]) / dt);
            tier_fps_base_[t] = tier_encoded_[t].load();
            tier_fps_t0_[t] = now;
            if (t == TIER_LIVE) encoded_fps_.store(tier_fps_[t].load());
        }
    }

    void tier_loop(int t) {
        tier_fps_t0_[t] = std::chrono::steady_clock::now();
        while (running_ && g_running) {
            TierPending p;
            {
                std::unique_lock<std::mutex> lk(tier_mu_[t]);
                tier_cv_[t].wait_for(lk, std::chrono::milliseconds(100), [&] {
                    return !running_ || !g_running || tier_has_pending_[t];
                });
                if (!running_ || !g_running) break;
                if (!tier_has_pending_[t]) continue;
                p = std::move(tier_pending_[t]);
                tier_pending_[t] = TierPending();
                tier_has_pending_[t] = false;
            }
            if (p.bgr.empty()) continue;
            if (tier_subs_[t].load() <= 0) continue;  // last viewer left while queued
            encode_tier(t, std::move(p));
        }
    }
    void accept_loop() {
        while (running_ && g_running) {
            fd_set fds;
            FD_ZERO(&fds);
            FD_SET(server_fd_, &fds);
            timeval tv{0, 200000};
            if (::select(server_fd_ + 1, &fds, nullptr, nullptr, &tv) <= 0) continue;
            sockaddr_in cli{};
            socklen_t len = sizeof(cli);
            int fd = ::accept(server_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
            if (fd < 0) continue;
            {
                std::lock_guard<std::mutex> lk(clients_mu_);
                if (clients_.size()>=32) {
                    ::close(fd);
                    continue;
                }
                clients_.insert(fd);
            }
            std::thread([self=shared_from_this(),fd] {
                try {
                    self->serve_client(fd);
                } catch (const std::exception& e) {
                    std::cerr << "[HTTP] " << e.what() << std::endl;
                }
                std::lock_guard<std::mutex> lk(self->clients_mu_);
                self->clients_.erase(fd);
                ::close(fd);
                self->finished_.notify_one();
            }).detach();
        }
    }

    static std::string get_query_param(const std::string& path, const std::string& key) {
        std::string needle = key + "=";
        size_t pos = path.find(needle);
        if (pos == std::string::npos) return "";
        pos += needle.size();
        size_t end = path.find('&', pos);
        return (end == std::string::npos) ? path.substr(pos) : path.substr(pos, end - pos);
    }

    static bool is_authorized(const std::string& req_str, const std::string& /*path*/) {
        if (api_token.empty()) return true;
        // Phase 3.5 P2: Strictly require Authorization: Bearer header; reject URL query tokens
        std::string needle = "Authorization: Bearer " + api_token;
        return req_str.find(needle) != std::string::npos;
    }

    static std::string redact_token(std::string path) {
        size_t pos = path.find("token=");
        if (pos != std::string::npos) {
            size_t end = path.find('&', pos);
            if (end == std::string::npos) path.replace(pos + 6, std::string::npos, "***");
            else path.replace(pos + 6, end - (pos + 6), "***");
        }
        return path;
    }

    void audit_config_change(const std::string& path) {
        std::ofstream af(runtime + "/config_audit.log", std::ios::app);
        if (af.is_open()) {
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            af << ms << " " << redact_token(path) << "\n";
        }
    }

    void apply_config_query(const std::string& path) {
        std::lock_guard<std::mutex> lk(params_.mu);
        try {
            if (get_query_param(path,"reset_zone")=="1")
                params_.quiet_until={};
            auto x=get_query_param(path,"zone_x");
            auto y=get_query_param(path,"zone_y");
            if (!x.empty() && !y.empty()) {
                double cx=std::stod(x),cy=std::stod(y);
                if (cx>=0 && cx<=1 && cy>=0 && cy<=1) {
                    params_.quiet_zone={cx-.10,cy-.10,.20,.20};
                    params_.quiet_until=std::chrono::steady_clock::now()+std::chrono::seconds(60);
                }
            }
            if (auto v = get_query_param(path, "threshold"); !v.empty()) {
                params_.threshold = std::clamp(std::stof(v), 0.05f, 0.80f);
                params_.need_event_reset = true;
            }
            if (auto v = get_query_param(path, "refractory_ms"); !v.empty()) {
                params_.refractory_ms = std::clamp(std::stod(v), 0.0, 100.0);
                params_.need_event_reset = true;
            }
            if (auto v = get_query_param(path, "baf_window_ms"); !v.empty()) {
                params_.baf_window_ms = std::clamp(std::stod(v), 1.0, 200.0);
            }
            if (auto v = get_query_param(path, "baf_kernel_size"); !v.empty()) {
                params_.baf_kernel_size = (std::stoi(v) >= 5) ? 5 : 3;
            }
            if (auto v = get_query_param(path, "adaptive_baf"); !v.empty()) {
                params_.adaptive_baf = (std::stoi(v) != 0);
                params_.baf_mode = params_.adaptive_baf ? BAF_MODE_ADAPTIVE : BAF_MODE_FIXED;
            }
            if (auto v = get_query_param(path, "tau_ms"); !v.empty()) {
                params_.tau_ms = std::clamp(std::stod(v), 20.0, 500.0);
            }
            if (auto v = get_query_param(path, "cooldown_sec"); !v.empty()) {
                params_.cooldown_sec = std::clamp(std::stod(v), 0.5, 60.0);
            }
            if (auto v = get_query_param(path, "nms_threshold"); !v.empty()) {
                params_.nms_thresh = std::clamp(std::stof(v), 0.10f, 0.90f);
            }
            if (auto v = get_query_param(path, "max_detection_interval"); !v.empty()) {
                params_.max_detection_interval = std::clamp(std::stoi(v), 1, 30);
            }
            if (auto v = get_query_param(path, "preview_quality"); !v.empty()) {
                params_.preview_quality = std::clamp(std::stoi(v), 40, 95);
            }
            if (auto v = get_query_param(path, "preview_width"); !v.empty()) {
                params_.preview_max_width = std::clamp(std::stoi(v), 320, 1920);
            }
            if (auto v = get_query_param(path, "baf"); !v.empty()) {
                params_.enable_baf = (std::stoi(v) != 0);
            }
            if (auto v = get_query_param(path, "view"); !v.empty()) {
                params_.view_mode = std::clamp(std::stoi(v), 0, 2);
            }
            if (auto v = get_query_param(path, "trigger_pct"); !v.empty()) {
                params_.trigger_pct = std::clamp(std::stod(v), 0.2, 30.0);
            }
            if (auto v = get_query_param(path, "cuda"); !v.empty()) {
                params_.use_cuda = (std::stoi(v) != 0);
            }
            if (auto v = get_query_param(path, "trt"); !v.empty()) {
                params_.enable_trt = (std::stoi(v) != 0);
            }
            if (auto v = get_query_param(path, "conf"); !v.empty()) {
                params_.det_conf = std::clamp(std::stof(v), 0.10f, 0.90f);
            }
            audit_config_change(path);
        } catch (...) {
        }
    }

    std::string build_stats_json() {
        TelemetrySnapshot t_copy;
        {
            std::lock_guard<std::mutex> lk(telemetry_.mu);
            t_copy.fps = telemetry_.fps;
            t_copy.last_frame = telemetry_.last_frame;
            t_copy.capture_fps = telemetry_.capture_fps;
            t_copy.skipped = telemetry_.skipped;
            t_copy.mevs = telemetry_.mevs;
            t_copy.activity_pct = telemetry_.activity_pct;
            t_copy.raw_events = telemetry_.raw_events;
            t_copy.filtered_events = telemetry_.filtered_events;
            t_copy.on_events = telemetry_.on_events;
            t_copy.off_events = telemetry_.off_events;
            t_copy.triggered = telemetry_.triggered;
            t_copy.trigger_count = telemetry_.trigger_count;
            t_copy.loop_count = telemetry_.loop_count;
            t_copy.decode_fails = telemetry_.decode_fails;
            t_copy.preview_published = telemetry_.preview_published;
            t_copy.preview_overwrites = telemetry_.preview_overwrites;
            t_copy.trigger_overwrites = telemetry_.trigger_overwrites;
            t_copy.backend = telemetry_.backend;
            t_copy.width = telemetry_.width;
            t_copy.height = telemetry_.height;
            t_copy.trt_loaded = telemetry_.trt_loaded;
            t_copy.det_ms = telemetry_.det_ms;
            t_copy.det_count = telemetry_.det_count;
            t_copy.det_mode = telemetry_.det_mode;
            t_copy.det_summary = telemetry_.det_summary;
            t_copy.source_kind = telemetry_.source_kind;
            t_copy.source_protocol = telemetry_.source_protocol;
            t_copy.stream_state = telemetry_.stream_state;
            t_copy.source_fps = telemetry_.source_fps;
            t_copy.reconnect_attempts = telemetry_.reconnect_attempts;
            t_copy.reconnect_successes = telemetry_.reconnect_successes;
            t_copy.stream_uptime_mono = telemetry_.stream_uptime_mono;
            t_copy.last_source_frame_unix = telemetry_.last_source_frame_unix;
            t_copy.last_source_frame_mono = telemetry_.last_source_frame_mono;
            t_copy.source_frame_seq = telemetry_.source_frame_seq;
            t_copy.ai_online = telemetry_.ai_online;
        }
        // Web playback rate and attached stream clients belong to this console server,
        // not to the pipeline telemetry. The gateway needs both so camera input, AI
        // processing and web playback can be reported as three separate rates.
        const int stream_clients = stream_clients_.load();
        const double live_fps = tier_fps_[TIER_LIVE].load();
        const bool live_watched = tier_subs_[TIER_LIVE].load() > 0;
        double web_fps = live_fps;
        if (!live_watched) {
            web_fps = std::max(tier_fps_[TIER_RAW].load(), tier_fps_[TIER_SD].load());
        }
        const int sub_raw = tier_subs_[TIER_RAW].load();
        const int sub_sd = tier_subs_[TIER_SD].load();
        const int sub_live = tier_subs_[TIER_LIVE].load();
        if (std::chrono::steady_clock::now()-t_copy.last_frame>std::chrono::seconds(2)) {
            t_copy.fps=0;
            t_copy.activity_pct=t_copy.mevs=0;
            t_copy.det_count=0;
            t_copy.triggered=false;
        }
        int quiet_seconds;
        float th, det_conf;
        bool baf, cuda, trt;
        int view;
        double trig_pct;
        {
            std::lock_guard<std::mutex> lk(params_.mu);
            quiet_seconds=std::max(0,static_cast<int>(std::ceil(std::chrono::duration<double>(
                    params_.quiet_until-std::chrono::steady_clock::now()).count())));
            th = params_.threshold;
            baf = params_.enable_baf;
            view = params_.view_mode;
            trig_pct = params_.trigger_pct;
            cuda = params_.use_cuda;
            trt = params_.enable_trt;
            det_conf = params_.det_conf;
        }
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(2)
           << "{"
           << "\"fps\":" << t_copy.fps << ","
           << "\"quiet_seconds\":" << quiet_seconds << ","
           << "\"capture_fps\":" << t_copy.capture_fps << ","
           << "\"skipped\":" << t_copy.skipped << ","
           << "\"mevs\":" << t_copy.mevs << ","
           << "\"activity_pct\":" << t_copy.activity_pct << ","
           << "\"raw_events\":" << t_copy.raw_events << ","
           << "\"filtered_events\":" << t_copy.filtered_events << ","
           << "\"on_events\":" << t_copy.on_events << ","
           << "\"off_events\":" << t_copy.off_events << ","
           << "\"triggered\":" << (t_copy.triggered ? "true" : "false") << ","
           << "\"trigger_count\":" << t_copy.trigger_count << ","
           << "\"loop_count\":" << t_copy.loop_count << ","
           << "\"decode_fails\":" << t_copy.decode_fails << ","
           << "\"preview_published\":" << t_copy.preview_published << ","
           << "\"preview_overwrites\":" << t_copy.preview_overwrites << ","
           << "\"trigger_overwrites\":" << t_copy.trigger_overwrites << ","
           << "\"backend\":\"" << t_copy.backend << "\","
           << "\"width\":" << t_copy.width << ","
           << "\"height\":" << t_copy.height << ","
           << "\"trt_loaded\":" << (t_copy.trt_loaded ? "true" : "false") << ","
           << "\"det_ms\":" << t_copy.det_ms << ","
           << "\"det_count\":" << t_copy.det_count << ","
           << "\"det_mode\":\"" << t_copy.det_mode << "\","
           << "\"det_summary\":\"" << t_copy.det_summary << "\","
           << "\"threshold\":" << th << ","
           << "\"baf\":" << (baf ? 1 : 0) << ","
           << "\"view\":" << view << ","
           << "\"trigger_pct\":" << trig_pct << ","
           << "\"cuda\":" << (cuda ? 1 : 0) << ","
           << "\"trt\":" << (trt ? 1 : 0) << ","
           << "\"det_conf\":" << det_conf
           // Phase 5.0 network source state (INTERFACE.md section 3.2)
           << ",\"source_kind\":\"" << t_copy.source_kind << "\""
           << ",\"source_protocol\":\"" << t_copy.source_protocol << "\""
           << ",\"stream_state\":\"" << t_copy.stream_state << "\""
           << ",\"source_fps\":" << t_copy.source_fps
           << ",\"reconnect_attempts\":" << t_copy.reconnect_attempts
           << ",\"reconnect_successes\":" << t_copy.reconnect_successes
           << ",\"stream_uptime_mono\":" << std::setprecision(6) << t_copy.stream_uptime_mono
           << ",\"last_source_frame_unix\":" << std::setprecision(6) << t_copy.last_source_frame_unix
           << ",\"last_source_frame_mono\":" << std::setprecision(6) << t_copy.last_source_frame_mono
           << ",\"source_frame_seq\":" << t_copy.source_frame_seq
           << ",\"ai_online\":" << (t_copy.ai_online ? "true" : "false")
           << ",\"encoded_fps\":" << web_fps
           << ",\"stream_clients\":" << stream_clients
           // Phase 5.0-R4 per-tier distribution telemetry
           << ",\"tier_subscribers\":{\"raw\":" << sub_raw
           << ",\"sd\":" << sub_sd << ",\"live\":" << sub_live << "}"
           << ",\"tier_encoded\":{\"raw\":" << tier_encoded_[TIER_RAW].load()
           << ",\"sd\":" << tier_encoded_[TIER_SD].load()
           << ",\"live\":" << tier_encoded_[TIER_LIVE].load() << "}"
           << ",\"tier_overwrites\":{\"raw\":" << tier_overwrites_[TIER_RAW].load()
           << ",\"sd\":" << tier_overwrites_[TIER_SD].load()
           << ",\"live\":" << tier_overwrites_[TIER_LIVE].load() << "}"
           << ",\"tier_fps\":{\"raw\":" << tier_fps_[TIER_RAW].load()
           << ",\"sd\":" << tier_fps_[TIER_SD].load()
           << ",\"live\":" << tier_fps_[TIER_LIVE].load() << "}"
           << "}";
        return ss.str();
    }

    static std::string build_dashboard_html() {
        return
#include "dashboard.inc"
        ;
    }

    static bool send_all(int fd, const void* data, size_t size) {
        auto p=static_cast<const char*>(data);
        while (size) {
            auto n=::send(fd,p,size,MSG_NOSIGNAL);
            if (n<=0) return false;
            size-=n;
            p+=n;
        }
        return true;
    }

    void serve_client(int fd) {
        timeval limit{5,0};
        setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&limit,sizeof(limit));
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&limit,sizeof(limit));
        // Read a complete HTTP request: headers may arrive in one TCP segment and the body in
        // another (POST /api/config with Content-Length). A single recv() could miss the body,
        // silently skipping config changes and config_audit.log writes.
        std::string req_str;
        req_str.reserve(2048);
        size_t hdr_end = std::string::npos;
        size_t content_length = 0;
        while (req_str.size() < 16384) {
            char buf[1024];
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) {
                break;
            }
            req_str.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req_str.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    // Parse Content-Length (case-insensitive) from the header block
                    size_t pos = 0;
                    while (pos < hdr_end) {
                        size_t eol = req_str.find("\r\n", pos);
                        if (eol == std::string::npos || eol > hdr_end) eol = hdr_end;
                        size_t colon = req_str.find(':', pos);
                        if (colon != std::string::npos && colon < eol) {
                            std::string key = req_str.substr(pos, colon - pos);
                            for (char& c : key) {
                                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                            }
                            if (key == "content-length") {
                                try {
                                    content_length = static_cast<size_t>(std::stoul(req_str.substr(colon + 1, eol - colon - 1)));
                                } catch (...) {
                                    content_length = 0;
                                }
                            }
                        }
                        if (eol >= hdr_end) break;
                        pos = eol + 2;
                    }
                }
            }
            if (hdr_end != std::string::npos) {
                const size_t have_body = req_str.size() - (hdr_end + 4);
                if (have_body >= content_length) break;
            }
        }
        if (req_str.empty()) {
            return;
        }

        // Extract HTTP method and path
        std::string method = "GET";
        std::string path = "/";
        size_t sp1 = req_str.find(' ');
        if (sp1 != std::string::npos) {
            method = req_str.substr(0, sp1);
            size_t sp2 = req_str.find(' ', sp1 + 1);
            if (sp2 != std::string::npos) {
                path = req_str.substr(sp1 + 1, sp2 - sp1 - 1);
            }
        }

        if (path == "/health") {
            std::string body = "{\"status\":\"ok\",\"preview_clients\":" +
                std::to_string(stream_clients_.load()) + "}";
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/api/config", 0) == 0) {
            if (!is_authorized(req_str, path)) {
                std::string unauth = "HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n{\"error\":\"unauthorized\"}";
                send_all(fd, unauth.data(), unauth.size());
                return;
            }
            bool is_reset = (path.rfind("/api/config/reset", 0) == 0);
            bool has_query = (path.find('?') != std::string::npos);
            // Extract POST body if present
            std::string body_params;
            size_t hdr_end = req_str.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                body_params = req_str.substr(hdr_end + 4);
            }
            bool is_write = is_reset || has_query || !body_params.empty();
            if (!api_token.empty() && is_write && method != "POST") {
                std::string mna = "HTTP/1.1 405 Method Not Allowed\r\nAllow: POST\r\nConnection: close\r\n\r\n{\"error\":\"use POST for config writes\"}";
                send_all(fd, mna.data(), mna.size());
                return;
            }
            if (is_reset) {
                std::lock_guard<std::mutex> lk(params_.mu);
                params_.threshold = 0.20f;
                params_.refractory_ms = 2.0;
                params_.baf_window_ms = 25.0;
                params_.baf_kernel_size = 3;
                params_.adaptive_baf = true;
                params_.baf_mode = BAF_MODE_ADAPTIVE;
                params_.tau_ms = 120.0;
                params_.trigger_pct = 2.0;
                params_.cooldown_sec = 3.0;
                params_.det_conf = 0.35f;
                params_.nms_thresh = 0.45f;
                params_.max_detection_interval = 12;
                params_.preview_quality = 80;
                params_.preview_max_width = 1280;
                params_.need_event_reset = true;
                audit_config_change("/api/config/reset");
            } else if (is_write) {
                std::string effective = path;
                if (!body_params.empty()) {
                    effective = "/api/config?" + body_params;
                }
                apply_config_query(effective);
            }
            std::string body = build_stats_json();
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/api/stats", 0) == 0) {
            std::string body = build_stats_json();
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/api/alerts", 0) == 0) {
            std::string body = "[]";
            std::ifstream f(runtime + "/alerts.json");
            if (f.is_open()) {
                std::ostringstream ss;
                ss << f.rdbuf();
                if (!ss.str().empty()) body = ss.str();
            }
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/api/object_tracks", 0) == 0) {
            // Phase 5.1-A4: current tracked held-object snapshot published by the
            // worker (object_tracks.json). Empty list until the feature is enabled.
            std::string body =
                "{\"updated_mono_ms\":0,\"vlm_available\":false,\"tracks\":[],\"stats\":{}}";
            std::ifstream f(runtime + "/object_tracks.json");
            if (f.is_open()) {
                std::ostringstream ss;
                ss << f.rdbuf();
                if (!ss.str().empty()) body = ss.str();
            }
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/api/object_events", 0) == 0) {
            // Confirmed/changed held-object events emitted by the review service.
            // Only the most recent events are served; the page de-duplicates by key
            // and never re-announces events that pre-date its first poll.
            std::ifstream f(runtime + "/object_events.jsonl");
            std::vector<std::string> lines;
            if (f.is_open()) {
                std::string line;
                while (std::getline(f, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                    if (line.size() >= 2 && line.front() == '{' && line.back() == '}') {
                        lines.push_back(line);
                        if (lines.size() > 100) lines.erase(lines.begin());
                    }
                }
            }
            std::string body = "[";
            for (size_t i = 0; i < lines.size(); ++i) {
                if (i) body += ",";
                body += lines[i];
            }
            body += "]";
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n" + body;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/api/object_select", 0) == 0) {
            if (!is_authorized(req_str, path)) {
                std::string unauth = "HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n{\"error\":\"unauthorized\"}";
                send_all(fd, unauth.data(), unauth.size());
                return;
            }
            if (method != "POST") {
                std::string mna = "HTTP/1.1 405 Method Not Allowed\r\nAllow: POST\r\nConnection: close\r\n\r\n{\"error\":\"use POST\"}";
                send_all(fd, mna.data(), mna.size());
                return;
            }
            size_t he = req_str.find("\r\n\r\n");
            std::string body = (he == std::string::npos) ? "" : req_str.substr(he + 4);
            bool ok = false;
            if (!body.empty() && body.size() <= 4096) {
                // Atomic replace: the worker unlinks the file after consuming it.
                const std::string tmp = runtime + "/object_select.tmp";
                const std::string dst = runtime + "/object_select.json";
                std::ofstream of(tmp, std::ios::trunc | std::ios::binary);
                if (of.is_open()) {
                    of << body;
                    of.flush();
                    ok = of.good();
                    of.close();
                    if (ok && ::rename(tmp.c_str(), dst.c_str()) != 0) {
                        ::unlink(tmp.c_str());
                        ok = false;
                    }
                }
            }
            std::string resp = std::string("HTTP/1.1 ") + (ok ? "200 OK" : "400 Bad Request") +
                "\r\nContent-Type: application/json; charset=utf-8\r\nConnection: close\r\n\r\n" +
                (ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"invalid selection body\"}");
            send_all(fd, resp.data(), resp.size());
            return;
        }

        if (path.rfind("/clips/",0)==0) {
            auto name=path.substr(7);
            auto dot=name.rfind('.');
            auto ext=dot==std::string::npos ? "" : name.substr(dot);
            if ((ext==".mjpg" || ext==".csv") && name.rfind("trig_",0)==0 &&
                name.substr(5,dot-5).find_first_not_of("0123456789_")==std::string::npos) {
                std::ifstream file(archive+"/clips/"+name,std::ios::binary);
                if (file) {
                    std::string header="HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n";
                    send_all(fd,header.data(),header.size());
                    char buf[32768];
                    while (file.read(buf,sizeof buf) || file.gcount())
                        if (!send_all(fd,buf,file.gcount())) break;
                    return;
                }
            }
            std::string missing="HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n";
            send_all(fd,missing.data(),missing.size());
            return;
        }
        if (path.rfind("/snapshots/", 0) == 0) {
            std::string fname = path.substr(std::string("/snapshots/").size());
            if (fname.find("..") == std::string::npos && fname.find('/') == std::string::npos) {
                std::ifstream f(archive + "/snapshots/" + fname, std::ios::binary);
                if (f.is_open()) {
                    std::ostringstream ss;
                    ss << f.rdbuf();
                    std::string img = ss.str();
                    std::ostringstream hdr;
                    hdr << "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n"
                        << "Content-Length: " << img.size() << "\r\nConnection: close\r\n\r\n";
                    std::string h = hdr.str();
                    send_all(fd, h.data(), h.size());
                    send_all(fd, img.data(), img.size());
                    return;
                }
            }
            const std::string not_found = "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n";
            send_all(fd, not_found.data(), not_found.size());
            return;
        }

        // Local recorder only. Normal browser streams use the layered MJPEG tiers:
        //   /stream/raw  -> native full-frame clean colour (HD raw)
        //   /stream/sd   -> half-scale full-frame colour (bandwidth-saving preview)
        //   /stream/live -> detection overlay + event view composite (legacy /stream)
        //   /evidence    -> loopback recorder only, live + appended polarity bytes
        bool evidence = (path == "/evidence");
        int tier = -1;
        {
            std::string base_path = path.substr(0, path.find('?'));
            if (evidence) tier = TIER_LIVE;
            else if (base_path == "/stream/raw") tier = TIER_RAW;
            else if (base_path == "/stream/sd") tier = TIER_SD;
            else if (base_path == "/stream/live" || base_path == "/stream") tier = TIER_LIVE;
        }
        if (evidence) {
            sockaddr_in peer{};
            socklen_t len=sizeof(peer);
            if (::getpeername(fd,reinterpret_cast<sockaddr*>(&peer),&len)!=0 ||
                ntohl(peer.sin_addr.s_addr)!=INADDR_LOOPBACK) {
                return;
            }
        }
        if (tier < 0) {
            if (path.rfind("/stream", 0) == 0) {
                const std::string nf = "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n";
                send_all(fd, nf.data(), nf.size());
                return;
            }
            std::string html = build_dashboard_html();
            std::string resp =
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                "Connection: close\r\n\r\n" + html;
            send_all(fd, resp.data(), resp.size());
            return;
        }

        const std::string header =
            "HTTP/1.1 200 OK\r\n"
            "Cache-Control: no-cache\r\n"
            "Pragma: no-cache\r\n"
            "Connection: close\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        if (!send_all(fd,header.data(),header.size())) {
            return;
        }

        struct StreamGuard {
            std::atomic<int>& c;
            explicit StreamGuard(std::atomic<int>& x) : c(x) { ++c; }
            ~StreamGuard() { --c; }
        } guard(stream_clients_);
        struct SubGuard {
            WebConsoleServer* srv; int t;
            SubGuard(WebConsoleServer* s_, int t_) : srv(s_), t(t_) { ++srv->tier_subs_[t]; }
            ~SubGuard() { srv->tier_unsubscribe(t); }
        } sub_guard(this, tier);

        uint64_t last_pub_seq = 0;
        // Phase 5.0: when the camera stops delivering frames the connection stays alive
        // and re-sends the last valid snapshot with X-Frame-Fresh: 0, so a viewer sees
        // "offline + last valid frame time" instead of a silent freeze.
        auto last_send = std::chrono::steady_clock::now();
        const auto resend_interval = std::chrono::milliseconds(1000);
        while (running_ && g_running) {
            std::string meta, layout, x_shape;
            std::vector<uchar> jpg;
            cv::Mat polar;
            bool is_fresh = false;
            bool have = false;
            uint64_t source_seq = 0, pub_seq = 0;
            int out_w = 0, out_h = 0;
            double publish_unix = 0.0, publish_mono = 0.0;
            {
                std::lock_guard<std::mutex> lk(snap_mu_[tier]);
                const TierSnapshot& snap = tier_snap_[tier];
                if (snap.valid && snap.publish_seq != last_pub_seq) {
                    jpg = snap.jpeg;
                    meta = snap.meta; layout = snap.layout; x_shape = snap.x_shape;
                    source_seq = snap.source_seq; pub_seq = snap.publish_seq;
                    publish_unix = snap.publish_unix; publish_mono = snap.publish_mono;
                    out_w = snap.width; out_h = snap.height;
                    is_fresh = true; have = true;
                    if (evidence) snap.polarity.copyTo(polar);
                } else if (snap.valid &&
                           std::chrono::steady_clock::now() - last_send >= resend_interval) {
                    jpg = snap.jpeg;
                    meta = snap.meta; layout = snap.layout; x_shape = snap.x_shape;
                    source_seq = snap.source_seq; pub_seq = snap.publish_seq;
                    publish_unix = snap.publish_unix; publish_mono = snap.publish_mono;
                    out_w = snap.width; out_h = snap.height;
                    is_fresh = false; have = true;
                    if (evidence) snap.polarity.copyTo(polar);
                }
            }
            if (!have) {
                char ch;
                ssize_t rc=::recv(fd,&ch,1,MSG_PEEK | MSG_DONTWAIT);
                if (rc==0 || (rc<0 && errno!=EAGAIN && errno!=EWOULDBLOCK && errno!=EINTR)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            // A snapshot older than 1 s is a legacy/repeated picture, not a fresh frame.
            if (is_fresh && (netcam::EventLog::mono_now() - publish_mono) > 1.0) {
                is_fresh = false;
            }
            std::string source_state = "online";
            std::string ai_state = "offline";
            {
                std::lock_guard<std::mutex> lk(telemetry_.mu);
                source_state = telemetry_.stream_state;
                ai_state = telemetry_.ai_online ? "online" : "offline";
            }
            std::ostringstream part;
            part << "--frame\r\n"
                 << "Content-Type: image/jpeg\r\n"
                 << "X-Event: " << meta << "\r\n"
                 << "X-Shape: " << x_shape << "\r\n"
                 // INTERFACE.md section 3.3 frame headers. X-Frame-Seq is the DECODED
                 // source frame sequence: it must not advance while the source is offline.
                 << "X-Frame-Seq: " << source_seq << "\r\n"
                 << "X-Preview-Seq: " << pub_seq << "\r\n"
                 << "X-Frame-Unix: " << std::fixed << std::setprecision(6) << publish_unix << "\r\n"
                 << "X-Frame-Mono: " << std::fixed << std::setprecision(6) << publish_mono << "\r\n"
                 << "X-Source-State: " << source_state << "\r\n"
                 << "X-AI-State: " << ai_state << "\r\n"
                 << "X-Frame-Fresh: " << (is_fresh ? "1" : "0") << "\r\n"
                 // Phase 5.0-R4: tier, real output size and sub-view layout come from the
                 // same published snapshot as the JPEG, seq and timestamps above.
                 << "X-Stream-Tier: " << tier_name_of(tier) << "\r\n"
                 << "X-Frame-Width: " << out_w << "\r\n"
                 << "X-Frame-Height: " << out_h << "\r\n"
                 << "X-Layout: " << layout << "\r\n"
                 << "Content-Length: " << (jpg.size() + (evidence ? polar.total() : 0)) << "\r\n\r\n";
            std::string p = part.str();
            if (!send_all(fd,p.data(),p.size())) break;
            if (!send_all(fd,jpg.data(),jpg.size())) break;
            if (evidence && !send_all(fd,polar.data,polar.total())) break;
            if (::send(fd, "\r\n", 2, MSG_NOSIGNAL) <= 0) break;
            last_pub_seq = pub_seq;
            last_send = std::chrono::steady_clock::now();
        }
    }

    int port_;
    RuntimeParams& params_;
    TelemetrySnapshot& telemetry_;
    std::string bind_addr_;
    int server_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<int> stream_clients_{0};
    std::atomic<double> encoded_fps_{0.0};
    std::atomic<uint64_t> preview_published_{0};
    std::atomic<uint64_t> preview_overwrites_{0};
    std::thread accept_thread_;
    std::thread tier_threads_[TIER_COUNT];
    std::mutex tier_mu_[TIER_COUNT];
    std::condition_variable tier_cv_[TIER_COUNT];
    TierPending tier_pending_[TIER_COUNT];
    bool tier_has_pending_[TIER_COUNT] = {false, false, false};
    std::mutex snap_mu_[TIER_COUNT];
    TierSnapshot tier_snap_[TIER_COUNT];
    std::atomic<int> tier_subs_[TIER_COUNT] = {0, 0, 0};
    std::atomic<uint64_t> tier_encoded_[TIER_COUNT] = {0, 0, 0};
    std::atomic<uint64_t> tier_overwrites_[TIER_COUNT] = {0, 0, 0};
    std::atomic<double> tier_fps_[TIER_COUNT] = {0.0, 0.0, 0.0};
    uint64_t tier_fps_base_[TIER_COUNT] = {0, 0, 0};
    std::chrono::steady_clock::time_point tier_fps_t0_[TIER_COUNT];
    std::mutex clients_mu_;
    std::condition_variable finished_;
    std::set<int> clients_;
};

// CPU DVS Event Simulator + Double-Buffered Deterministic BAF + Time Surface + Color Overlay
class CpuEventSimulator {
public:
    CpuEventSimulator(int width, int height) : w_(width), h_(height) {
        ref_log_ = cv::Mat::zeros(h_, w_, CV_32F);
        last_ts_prev_ = cv::Mat(h_, w_, CV_64F, cv::Scalar(-1e9));
        last_ts_curr_ = cv::Mat(h_, w_, CV_64F, cv::Scalar(-1e9));
        last_event_ts_ = cv::Mat(h_, w_, CV_64F, cv::Scalar(-1e9));
        last_pol_ = cv::Mat::zeros(h_, w_, CV_8SC1);
        cand_pol_ = cv::Mat::zeros(h_, w_, CV_8SC1);
    }

    void reset() {
        last_ts_prev_.setTo(cv::Scalar(-1e9));
        last_ts_curr_.setTo(cv::Scalar(-1e9));
        last_event_ts_.setTo(cv::Scalar(-1e9));
        last_pol_.setTo(0);
        cand_pol_.setTo(0);
        initialized_ = false;
    }

    EventStats process(const cv::Mat& gray,
                       const cv::Mat& color_bgr,
                       double ts_ms,
                       float c_pos,
                       float c_neg,
                       double baf_window_ms,
                       double refractory_ms,
                       bool enable_baf,
                       int view_mode,
                       double tau_ms,
                       cv::Mat& out_bgr,
                       cv::Mat& polarity,
                       int baf_mode = BAF_MODE_FIXED,
                       int baf_kernel_size = 3) {
        EventStats st{};
        out_bgr.create(h_, w_, CV_8UC3);

        if (!initialized_) {
            polarity.setTo(0);
            out_bgr.setTo(cv::Scalar(18, 18, 18));
            for (int y = 0; y < h_; ++y) {
                const uint8_t* src = gray.ptr<uint8_t>(y);
                float* ref = ref_log_.ptr<float>(y);
                for (int x = 0; x < w_; ++x) {
                    ref[x] = std::log(static_cast<float>(src[x]) + 1.0f);
                }
            }
            initialized_ = true;
            return st;
        }

        // Stage 1: Per-pixel candidate generation & refractory check (immutable last_ts_prev_)
        cand_pol_.setTo(0);
        for (int y = 1; y < h_ - 1; ++y) {
            const uint8_t* src = gray.ptr<uint8_t>(y);
            float* ref = ref_log_.ptr<float>(y);
            const double* ev_ts = last_event_ts_.ptr<double>(y);
            int8_t* cpol = cand_pol_.ptr<int8_t>(y);
            for (int x = 1; x < w_ - 1; ++x) {
                float cur_log = std::log(static_cast<float>(src[x]) + 1.0f);
                float diff = cur_log - ref[x];
                int8_t pol = 0;
                if (diff >= c_pos) pol = 1;
                else if (diff <= -c_neg) pol = -1;

                if (pol != 0) {
                    ++st.candidate_events;
                    if (pol > 0) ++st.candidate_on;
                    else ++st.candidate_off;

                    if (ts_ms - ev_ts[x] >= refractory_ms) {
                        ++st.raw_events;
                        ref[x] = cur_log;
                        cpol[x] = pol;
                    }
                }
            }
        }

        // Stage 2 + 3: Race-free neighborhood check reading immutable cand_pol_ & last_ts_prev_
        int eff_mode = enable_baf ? baf_mode : BAF_MODE_OFF;
        int radius = (eff_mode == BAF_MODE_SPATIAL_5X5 || baf_kernel_size >= 5) ? 2 : 1;
        bool check_temporal = (eff_mode == BAF_MODE_FIXED || eff_mode == BAF_MODE_ADAPTIVE);

        int min_x = w_, min_y = h_, max_x = -1, max_y = -1;

        for (int y = 0; y < h_; ++y) {
            const uint8_t* src = gray.ptr<uint8_t>(y);
            const cv::Vec3b* col = color_bgr.empty() ? nullptr : color_bgr.ptr<cv::Vec3b>(y);
            const int8_t* cpol_row = cand_pol_.ptr<int8_t>(y);
            const double* ts_prev_row = last_ts_prev_.ptr<double>(y);
            double* ts_curr_row = last_ts_curr_.ptr<double>(y);
            double* ev_ts = last_event_ts_.ptr<double>(y);
            int8_t* pol_row = last_pol_.ptr<int8_t>(y);
            int8_t* emit_row = polarity.ptr<int8_t>(y);
            cv::Vec3b* out = out_bgr.ptr<cv::Vec3b>(y);

            for (int x = 0; x < w_; ++x) {
                int8_t pol = cpol_row[x];
                int8_t emitted = 0;
                ts_curr_row[x] = (pol != 0) ? ts_ms : ts_prev_row[x];

                if (pol != 0) {
                    bool supported = false;
                    bool spatial_ok = false;
                    bool temporal_ok = false;

                    if (eff_mode == BAF_MODE_OFF) {
                        supported = true;
                    } else {
                        int y0 = std::max(0, y - radius);
                        int y1 = std::min(h_ - 1, y + radius);
                        int x0 = std::max(0, x - radius);
                        int x1 = std::min(w_ - 1, x + radius);
                        for (int ny = y0; ny <= y1; ++ny) {
                            const int8_t* nc = cand_pol_.ptr<int8_t>(ny);
                            const double* nt = last_ts_prev_.ptr<double>(ny);
                            for (int nx = x0; nx <= x1; ++nx) {
                                if (nx == x && ny == y) continue;
                                if (nc[nx] != 0) spatial_ok = true;
                                if (check_temporal && nt[nx] > -1e8 && (ts_ms - nt[nx] <= baf_window_ms)) {
                                    temporal_ok = true;
                                }
                            }
                        }
                        supported = check_temporal ? (spatial_ok || temporal_ok) : spatial_ok;
                    }

                    if (supported) {
                        ev_ts[x] = ts_ms;
                        pol_row[x] = pol;
                        emitted = pol;
                        ++st.filtered_events;
                        if (pol > 0) ++st.on_events;
                        else ++st.off_events;
                        if (spatial_ok) ++st.spatial_supported;
                        if (temporal_ok) ++st.temporal_supported;
                        if (x < min_x) min_x = x;
                        if (y < min_y) min_y = y;
                        if (x > max_x) max_x = x;
                        if (y > max_y) max_y = y;
                    }
                }

                emit_row[x] = emitted;
                if (view_mode == VIEW_EVENT_FRAME) {
                    if (emitted > 0) out[x] = cv::Vec3b(255, 175, 40);
                    else if (emitted < 0) out[x] = cv::Vec3b(60, 70, 255);
                    else out[x] = cv::Vec3b(18, 18, 18);
                } else if (view_mode == VIEW_TIME_SURFACE) {
                    double dt = ts_ms - ev_ts[x];
                    int8_t lp = pol_row[x];
                    if (lp != 0 && dt >= 0.0 && dt < tau_ms * 4.0) {
                        float decay = std::exp(static_cast<float>(-dt / tau_ms));
                        if (lp > 0) {
                            out[x] = cv::Vec3b(
                                static_cast<uint8_t>(18 + 237 * decay),
                                static_cast<uint8_t>(18 + 190 * decay),
                                static_cast<uint8_t>(18 + 30 * decay));
                        } else {
                            out[x] = cv::Vec3b(
                                static_cast<uint8_t>(18 + 40 * decay),
                                static_cast<uint8_t>(18 + 65 * decay),
                                static_cast<uint8_t>(18 + 237 * decay));
                        }
                    } else {
                        out[x] = cv::Vec3b(14, 14, 18);
                    }
                } else {
                    cv::Vec3b c = col ? col[x] : cv::Vec3b(src[x], src[x], src[x]);
                    if (emitted > 0) {
                        out[x] = cv::Vec3b((c[0] + 510) / 3, (c[1] + 370) / 3, (c[2] + 80) / 3);
                    } else if (emitted < 0) {
                        out[x] = cv::Vec3b((c[0] + 120) / 3, (c[1] + 140) / 3, (c[2] + 510) / 3);
                    } else {
                        out[x] = cv::Vec3b(c[0] * 72 / 100, c[1] * 72 / 100, c[2] * 72 / 100);
                    }
                }
            }
        }

        cv::swap(last_ts_prev_, last_ts_curr_);

        if (max_x > min_x && max_y > min_y) {
            st.motion_roi = cv::Rect(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1);
        }
        return st;
    }

private:
    int w_, h_;
    bool initialized_ = false;
    cv::Mat ref_log_, last_ts_prev_, last_ts_curr_, last_event_ts_, last_pol_, cand_pol_;
};

// Colorful synthetic high-speed scene for camera-less dual-modal testing
void render_synthetic_color_frame(cv::Mat& bgr, int frame_idx) {
    bgr.setTo(cv::Scalar(32, 28, 24));
    const int w = bgr.cols;
    const int h = bgr.rows;
    const double t = frame_idx * 0.04;

    int cx1 = static_cast<int>(w * 0.5 + std::cos(t * 2.2) * w * 0.30);
    int cy1 = static_cast<int>(h * 0.5 + std::sin(t * 2.2) * h * 0.30);
    cv::circle(bgr, cv::Point(cx1, cy1), 28, cv::Scalar(70, 210, 250), -1, cv::LINE_AA);

    double angle = t * 3.0;
    cv::Point p1(static_cast<int>(w * 0.5 - std::cos(angle) * 110),
                 static_cast<int>(h * 0.5 - std::sin(angle) * 110));
    cv::Point p2(static_cast<int>(w * 0.5 + std::cos(angle) * 110),
                 static_cast<int>(h * 0.5 + std::sin(angle) * 110));
    cv::line(bgr, p1, p2, cv::Scalar(235, 190, 90), 10, cv::LINE_AA);

    int rx = (frame_idx * 7) % (w - 40);
    cv::rectangle(bgr, cv::Rect(rx, 25, 36, 55), cv::Scalar(110, 230, 120), -1);
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --source <synth|tcp|0|/dev/video0|video.mp4|rtsp://host/path>  Input source (default: synth)\n"
        << "  --img-dir <dir>      Sequential image directory playback (MOT17/KITTI/synthetic)\n"
        << "  --source-fps <float> Timestamp step FPS for --img-dir (default: 30.0)\n"
        << "  --pace <mode>        Playback pacing: unlimited|source (default: unlimited)\n"
        << "  --pace-mode <mode>   deadline|relative (default: deadline = absolute grid)\n"
        << "  --pace-lead-ms <ms>  Early wake before absolute deadline (diagnostic, default: 0)\n"
        << "  --pace-trace-csv <p> Write per-frame deadline/wake/read/process/output trace\n"
        << "  --engine-hi <path>   Optional high-resolution engine for every --hi-every-th detection\n"
        << "  --hi-every <N>       Mixed-resolution period (0 disables, default: 0)\n"
        << "  --schedule <mode>    Visual detection schedule: event|always (default: event)\n"
        << "  --trace-csv <path>   Write per-frame telemetry CSV\n"
        << "  --dump-dets <path>   Write per-frame detections/tracks CSV\n"
        << "  --warmup <N>         Warmup N frames then reset state before recording\n"
        << "  --max-frames <N>     Stop after N recorded frames (0 = all)\n"
        << "  --refractory <ms>    Refractory period in ms (default: 2.0)\n"
        << "  --baf-window <ms>    BAF correlation window in ms (default: 25.0)\n"
        << "  --width <int>        Frame width (default: 640)\n"
        << "  --height <int>       Frame height (default: 400)\n"
        << "  --fps <int>          Target capture FPS (default: 120)\n"
        << "  --threshold <float>  Contrast threshold C (default: 0.20)\n"
        << "  --trigger-pct <f>    Event activity % threshold for semantic analysis gate (default: 2.0)\n"
        << "  --targets <labels>   Comma-separated YOLO labels (default: all classes)\n"
        << "  --no-export          Disable multimodal semantic analysis trigger export\n"
        << "  --no-baf             Disable Background Activity Filter\n"
        << "  --cpu                Force CPU backend (default: CUDA if compiled)\n"
        << "  --cuda               Prefer CUDA GPU backend\n"
        << "  --engine <path>      TensorRT 10 YOLOv8 FP16 engine (default: models/yolov8n_fp16.engine)\n"
        << "  --no-trt             Disable TensorRT detection\n"
        << "  --conf <float>       Detection confidence threshold (default: 0.35)\n"
        << "  --port <int>         Web console HTTP port, 0 to disable (default: 8080)\n"
        << "  --bind <addr>        Web console bind address (default: 127.0.0.1; loopback only)\n"
        << "  --rtsp-transport <t> RTSP transport: tcp|udp (default: tcp)\n"
        << "  --rtsp-timeout-ms <n> RTSP socket timeout in ms (default: 2000)\n"
        << "  --offline-threshold <s> Mark stream offline after N seconds without a new frame (default: 3.0)\n"
        << "  --reconnect-backoff <s> Initial reconnect backoff in seconds (default: 1.0)\n"
        << "  --reconnect-backoff-max <s> Maximum reconnect backoff in seconds (default: 30.0)\n"
        << "  --reconnect-max-attempts <n> 0 = unlimited retries (default: 0)\n"
        << "  --tcp-port <int>     TCP receiver port when --source tcp (default: 9000)\n"
        << "  --benchmark <N>      Run N frames headlessly and print throughput\n"
        << "  --camera-id <id>     Camera identifier written to object candidate rows (default: cam0)\n"
        << "  --object-export-interval-ms <n>  Held-object candidate export period (default: 200)\n"
        << "  --object-export      Enable the memory-only held-object candidate IPC stream (default: off)\n"
        << "  --object-ipc <name>  Abstract Unix socket name for candidate rows (default: eventcam-object-<port>)\n"
        << "  --no-object-export   Disable the held-object candidate stream (default)\n";
}

bool parse_args(int argc, char** argv, Config& cfg, RuntimeParams& rp) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--source") cfg.source = next_val(a);
        else if (a == "--img-dir") cfg.img_dir = next_val(a);
        else if (a == "--source-fps") cfg.source_fps = std::stod(next_val(a));
        else if (a == "--pace") cfg.pace = next_val(a);
        else if (a == "--pace-mode") cfg.pace_mode = next_val(a);
        else if (a == "--pace-lead-ms") cfg.pace_lead_ms = std::max(0.0, std::stod(next_val(a)));
        else if (a == "--pace-trace-csv") cfg.pace_trace_csv = next_val(a);
        else if (a == "--engine-hi") cfg.engine_hi_path = next_val(a);
        else if (a == "--hi-every") cfg.hi_every = std::max(0, std::stoi(next_val(a)));
        else if (a == "--schedule") cfg.schedule = next_val(a);
        else if (a == "--tracker-mode") cfg.tracker_mode = next_val(a);
        else if (a == "--baf-mode") cfg.baf_mode = next_val(a);
        else if (a == "--baf-kernel") { cfg.baf_kernel_size = std::stoi(next_val(a)); rp.baf_kernel_size = cfg.baf_kernel_size; }
        else if (a == "--cuda-pre") cfg.cuda_preprocess = (std::stoi(next_val(a)) != 0);
        else if (a == "--sync-preview") cfg.async_preview = false;
        else if (a == "--trace-csv") cfg.trace_csv = next_val(a);
        else if (a == "--dump-dets") cfg.dump_dets = next_val(a);
        else if (a == "--dump-raw-dets") cfg.dump_raw_dets = next_val(a);
        else if (a == "--dump-filtered-dets") cfg.dump_filtered_dets = next_val(a);
        else if (a == "--dump-polarity") cfg.dump_polarity = next_val(a);
        else if (a == "--nms-thresh") rp.nms_thresh = std::clamp(std::stof(next_val(a)), 0.10f, 0.90f);
        else if (a == "--low-conf") cfg.low_conf = std::clamp(std::stof(next_val(a)), 0.01f, 0.50f);
        else if (a == "--max-pred-age") cfg.max_pred_age = std::clamp(std::stod(next_val(a)), 0.05, 2.0);
        else if (a == "--max-gap-ms") cfg.max_gap_ms = std::clamp(std::stod(next_val(a)), 10.0, 2000.0);
        else if (a == "--cuda-profile-csv") cfg.cuda_profile_csv = next_val(a);
        else if (a == "--max-interval") rp.max_detection_interval = std::clamp(std::stoi(next_val(a)), 1, 30);
        else if (a == "--roi-zoom") cfg.roi_zoom = (std::stoi(next_val(a)) != 0);
        else if (a == "--roi-max-per-frame") cfg.roi_max_per_frame = std::clamp(std::stoi(next_val(a)), 0, 4);
        else if (a == "--roi-interval") cfg.roi_interval = std::max(1, std::stoi(next_val(a)));
        else if (a == "--loop") cfg.loop_playback = true;
        else if (a == "--loop-reset-state") cfg.loop_reset_state = (std::stoi(next_val(a)) != 0);
        else if (a == "--duration-sec") cfg.duration_sec = std::max(0.0, std::stod(next_val(a)));
        else if (a == "--warmup") cfg.warmup_frames = std::stoi(next_val(a));
        else if (a == "--max-frames") cfg.max_frames = std::stoi(next_val(a));
        else if (a == "--refractory") { cfg.refractory_ms = std::stod(next_val(a)); rp.refractory_ms = cfg.refractory_ms; }
        else if (a == "--baf-window") { cfg.baf_window_ms = std::stod(next_val(a)); rp.baf_window_ms = cfg.baf_window_ms; }
        else if (a == "--width") cfg.width = std::stoi(next_val(a));
        else if (a == "--height") cfg.height = std::stoi(next_val(a));
        else if (a == "--fps") cfg.fps = std::stoi(next_val(a));
        else if (a == "--threshold") rp.threshold = std::stof(next_val(a));
        else if (a == "--trigger-pct") rp.trigger_pct = std::stod(next_val(a));
        else if (a == "--targets") {
            std::istringstream labels(next_val(a));
            std::string label;
            while (std::getline(labels, label, ',')) {
                auto first = label.find_first_not_of(" ");
                if (first != std::string::npos)
                    cfg.targets.push_back(label.substr(first, label.find_last_not_of(" ") - first + 1));
            }
            if (cfg.targets.empty()) {
                std::cerr << "--targets requires a YOLO label\n";
                std::exit(1);
            }
        }
        else if (a == "--no-export") cfg.export_triggers=false;
        else if (a == "--camera-id") cfg.camera_id = next_val(a);
        else if (a == "--object-export-interval-ms") cfg.object_export_interval_ms = std::clamp(std::stoi(next_val(a)), 50, 2000);
        else if (a == "--object-export") cfg.object_export = true;
        else if (a == "--object-ipc") cfg.object_ipc = next_val(a);
        else if (a == "--no-object-export") cfg.object_export = false;
        else if (a == "--no-baf") rp.enable_baf = false;
        else if (a == "--cpu") rp.use_cuda = false;
        else if (a == "--cuda") rp.use_cuda = true;
        else if (a == "--engine") cfg.engine_path = next_val(a);
        else if (a == "--pose-engine") cfg.pose_engine_path = next_val(a);
        else if (a == "--pose-every") cfg.pose_every = std::clamp(std::stoi(next_val(a)), 1, 30);
        else if (a == "--no-trt") rp.enable_trt = false;
        else if (a == "--conf") rp.det_conf = std::stof(next_val(a));
        else if (a == "--port") cfg.port = std::stoi(next_val(a));
        else if (a == "--bind") cfg.bind_addr = next_val(a);
        else if (a == "--rtsp-transport") {
            cfg.rtsp_transport = next_val(a);
            if (cfg.rtsp_transport != "tcp" && cfg.rtsp_transport != "udp") {
                std::cerr << "--rtsp-transport must be tcp or udp\n";
                std::exit(1);
            }
        }
        else if (a == "--rtsp-timeout-ms") cfg.rtsp_timeout_ms = std::clamp(std::stoi(next_val(a)), 100, 30000);
        else if (a == "--offline-threshold") cfg.rtsp_offline_threshold_s = std::clamp(std::stod(next_val(a)), 0.5, 4.5);
        else if (a == "--reconnect-backoff") cfg.rtsp_backoff_start_s = std::clamp(std::stod(next_val(a)), 0.1, 30.0);
        else if (a == "--reconnect-backoff-max") cfg.rtsp_backoff_max_s = std::clamp(std::stod(next_val(a)), 0.1, 300.0);
        else if (a == "--reconnect-max-attempts") cfg.rtsp_max_attempts = std::max(0, std::stoi(next_val(a)));
        else if (a == "--tcp-port") cfg.tcp_port = std::stoi(next_val(a));
        else if (a == "--benchmark") cfg.benchmark_frames = std::stoi(next_val(a));
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return false;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    RuntimeParams rp;
    TelemetrySnapshot telemetry;
    if (!parse_args(argc, argv, cfg, rp)) return 0;

    std::cout << std::unitbuf;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    ::mkdir(cfg.runtime_dir.c_str(), 0755);
    ::mkdir((cfg.runtime_dir + "/triggers").c_str(), 0755);

    cv::VideoCapture cap;
    std::unique_ptr<LiveCapture> live;
    std::unique_ptr<netcam::RtspSource> rtsp;
    bool camera=false;
    std::unique_ptr<TcpJpegReceiver> tcp_rx;
    bool use_img_dir = !cfg.img_dir.empty();
    bool use_synth = (!use_img_dir && cfg.source == "synth");
    bool use_tcp = (!use_img_dir && cfg.source == "tcp");
    bool use_rtsp = (!use_img_dir && !use_synth && !use_tcp &&
                     (cfg.source.rfind("rtsp://", 0) == 0 || cfg.source.rfind("rtsps://", 0) == 0));
    std::vector<std::string> img_files;
    size_t img_cursor = 0;

    if (use_img_dir) {
        namespace fs = std::filesystem;
        if (!fs::is_directory(cfg.img_dir)) {
            std::cerr << "[ERROR] Image directory not found: " << cfg.img_dir << "\n";
            return 1;
        }
        for (const auto& entry : fs::directory_iterator(cfg.img_dir)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                img_files.push_back(entry.path().string());
            }
        }
        std::sort(img_files.begin(), img_files.end());
        if (img_files.empty()) {
            std::cerr << "[ERROR] No image files found in: " << cfg.img_dir << "\n";
            return 1;
        }
        cv::Mat probe = cv::imread(img_files.front(), cv::IMREAD_COLOR);
        if (probe.empty()) {
            std::cerr << "[ERROR] Failed to decode first image: " << img_files.front() << "\n";
            return 1;
        }
        cfg.width = probe.cols;
        cfg.height = probe.rows;
        std::cout << "[INFO] Loaded image sequence: " << cfg.img_dir
                  << " (" << img_files.size() << " frames, " << cfg.width << "x" << cfg.height
                  << " @ " << cfg.source_fps << " fps, pace=" << cfg.pace
                  << ", schedule=" << cfg.schedule << ")\n";
    } else if (use_tcp) {
        tcp_rx = std::make_unique<TcpJpegReceiver>(cfg.tcp_port);
        if (!tcp_rx->start()) {
            std::cerr << "[ERROR] Failed to bind TCP port " << cfg.tcp_port << "\n";
            return 1;
        }
        std::cout << "[INFO] Listening for Color JPEG stream on TCP port " << cfg.tcp_port << "\n";
    } else if (use_rtsp) {
        // Phase 5.0: an outdoor camera may be powered off or unreachable when the service
        // starts, so startup must NOT fail. The source keeps retrying with bounded backoff
        // and the console reports the stream state, which is what an unattended deployment
        // needs. Credentials are redacted before logging.
        netcam::Options ropts;
        ropts.url = cfg.source;
        ropts.transport = cfg.rtsp_transport;
        ropts.timeout_ms = cfg.rtsp_timeout_ms;
        ropts.offline_threshold_s = cfg.rtsp_offline_threshold_s;
        ropts.backoff_start_s = cfg.rtsp_backoff_start_s;
        ropts.backoff_max_s = cfg.rtsp_backoff_max_s;
        ropts.max_attempts = cfg.rtsp_max_attempts;
        ropts.events_path = archive + "/stream_events.jsonl";
        rtsp = std::make_unique<netcam::RtspSource>(ropts);
        std::cout << "[INFO] RTSP source starting: " << netcam::redact_url(cfg.source)
                  << " (" << cfg.rtsp_transport << ", offline threshold "
                  << cfg.rtsp_offline_threshold_s << "s, backoff "
                  << cfg.rtsp_backoff_start_s << "-" << cfg.rtsp_backoff_max_s << "s)\n";
    } else if (!use_synth) {
        bool is_index = !cfg.source.empty() &&
                        std::all_of(cfg.source.begin(), cfg.source.end(), ::isdigit);
        bool is_v4l2_dev = cfg.source.rfind("/dev/video", 0) == 0;
        if (is_index) cap.open(std::stoi(cfg.source), cv::CAP_V4L2);
        else if (is_v4l2_dev) cap.open(cfg.source, cv::CAP_V4L2);
        else cap.open(cfg.source);

        if (!cap.isOpened()) {
            std::cerr << "[ERROR] Failed to open source: " << cfg.source << "\n";
            return 1;
        }
        if (is_index || cfg.source.rfind("/dev/video", 0) == 0) {
            camera=true;
            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            cap.set(cv::CAP_PROP_FRAME_WIDTH, cfg.width);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
            cap.set(cv::CAP_PROP_FPS, cfg.fps);
        }
        cfg.width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        cfg.height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        std::cout << "[INFO] Opened capture " << cfg.source << " at "
                  << cfg.width << "x" << cfg.height
                  << " @ " << cap.get(cv::CAP_PROP_FPS) << " fps\n";
    } else {
        std::cout << "[INFO] Using colorful synthetic high-speed scene ("
                  << cfg.width << "x" << cfg.height << ")\n";
    }

    std::shared_ptr<WebConsoleServer> server;
    if (cfg.port > 0 && cfg.benchmark_frames == 0) {
        server = std::make_shared<WebConsoleServer>(cfg.port, rp, telemetry, cfg.bind_addr);
        if (server->start()) {
            std::cout << "[INFO] Monitoring Console ready at http://" << cfg.bind_addr << ":"
                      << cfg.port << "/ (loopback-only; reach it through the gateway)\n";
        } else {
            std::cerr << "[WARN] Failed to bind HTTP port " << cfg.port << "\n";
            return 1;
        }
    }

    std::unique_ptr<CpuEventSimulator> cpu_sim;
#ifdef USE_CUDA
    std::unique_ptr<CudaEventProcessor> cuda_sim;
#endif
    TrtYoloDetector trt_det;
    trt_det.set_cuda_preprocess(cfg.cuda_preprocess);
    if (rp.enable_trt && !cfg.engine_path.empty()) {
        if (!trt_det.load_engine(cfg.engine_path)) {
            std::cerr << "[ERROR] Failed to load TensorRT engine: " << cfg.engine_path << "\n";
            return 1;
        }
    }
    TrtYoloDetector trt_hi;
    if (cfg.hi_every > 0) {
        if (!rp.enable_trt || cfg.engine_hi_path.empty()) {
            std::cerr << "[ERROR] --hi-every requires --engine-hi and enabled TRT\n";
            return 1;
        }
        trt_hi.set_cuda_preprocess(cfg.cuda_preprocess);
        if (!trt_hi.load_engine(cfg.engine_hi_path)) {
            std::cerr << "[ERROR] Failed to load high-resolution engine: " << cfg.engine_hi_path << "\n";
            return 1;
        }
    }
    TrtYoloDetector trt_pose;
    if (rp.enable_trt && !cfg.pose_engine_path.empty()) {
        trt_pose.set_cuda_preprocess(cfg.cuda_preprocess);
        if (!trt_pose.load_engine(cfg.pose_engine_path)) {
            std::cerr << "[WARN] Failed to load pose engine (falling back to bbox): "
                      << cfg.pose_engine_path << "\n";
        } else {
            std::cerr << "[POSE] Loaded YOLO11n-pose TensorRT engine: "
                      << cfg.pose_engine_path << " (every=" << cfg.pose_every << ")\n";
        }
    }
    struct TrackedPose {
        std::vector<Keypoint> kps;
        cv::Rect ref_box;
        double last_ts_ms = 0.0;
    };
    std::unordered_map<int, TrackedPose> tracked_poses;
    uint64_t pose_infer_seq = 0;

    // Apply CLI baf_mode to RuntimeParams
    if (cfg.baf_mode == "fixed") { rp.baf_mode = BAF_MODE_FIXED; rp.adaptive_baf = false; }
    else if (cfg.baf_mode == "adaptive") { rp.baf_mode = BAF_MODE_ADAPTIVE; rp.adaptive_baf = true; }
    else if (cfg.baf_mode == "spatial3x3") { rp.baf_mode = BAF_MODE_SPATIAL_3X3; rp.baf_kernel_size = 3; rp.adaptive_baf = false; }
    else if (cfg.baf_mode == "spatial5x5") { rp.baf_mode = BAF_MODE_SPATIAL_5X5; rp.baf_kernel_size = 5; rp.adaptive_baf = false; }
    else if (cfg.baf_mode == "off") { rp.baf_mode = BAF_MODE_OFF; rp.enable_baf = false; }

    cv::Mat color_bgr(cfg.height, cfg.width, CV_8UC3), gray, prev_gray, event_bgr, combined, polarity;
    std::vector<Detection> last_dets;
    double last_det_ms = 0.0;
    // Phase 5.1-A2 / D1: continuous camera-cadence person-track stream export.
    // The semantic trigger path is cooled down (3s) and therefore cannot drive the
    // temporal fall judge; this independent stream keeps a per-person timeline at
    // >=100ms cadence so the judge never depends on the VLM round-trip.
    double last_track_export_ms = -1e9;
    double last_object_export_ms = -1e9;
    cv::Mat prev_obj_gray;
    // Phase 5.1-A4-R1: image-bearing rows travel only through bounded in-memory
    // IPC. If the socket cannot be created, image export stays off and says so;
    // there is no fallback to a file on disk.
    ObjectCandidateSink object_sink;
    bool object_export_ready = false;
    std::string object_ipc_name = cfg.object_ipc;
    if (object_ipc_name.empty()) object_ipc_name = "eventcam-object-" + std::to_string(cfg.port);
    if (cfg.object_export && cfg.export_triggers && !cfg.benchmark_frames) {
        if (object_sink.open(object_ipc_name)) {
            object_export_ready = true;
            std::cerr << "[OBJECT] memory-only candidate IPC listening (abstract socket "
                      << object_ipc_name << ")\n";
        } else {
            std::cerr << "[OBJECT] image export disabled: " << object_sink.error() << "\n";
        }
    }
    std::string det_mode = trt_det.is_loaded() ? "CRUISE" : "OFF";

    if (camera) live=std::make_unique<LiveCapture>(cap, cfg.source, cfg.width, cfg.height, cfg.fps);
    auto t_start = std::chrono::steady_clock::now();
    auto t_last_log = t_start;
    TriggerGate gate;
    Tracker tracker;
    // Phase 5.1-A3 / C922: source-sequence truth for the USB source.
    FrameSequenceGate live_gate(1.5);
    AdaptiveScheduler scheduler;
    std::deque<std::pair<double,cv::Mat>> history;
    const auto session = std::chrono::system_clock::now().time_since_epoch().count();
    auto fps_start=t_start;
    uint64_t fps_base=0, event_base=0;
    double recent_mevs=0;
    double current_fps=0;
    auto t_trigger_badge_until = t_start - std::chrono::seconds(1);

    std::ofstream trace_out;
    std::ofstream cuda_prof_out;
    if (!cfg.cuda_profile_csv.empty()) {
        cuda_prof_out.open(cfg.cuda_profile_csv);
        if (cuda_prof_out.is_open()) {
            cuda_prof_out << "frame_idx,opt_path,h2d_ms,cand_ms,baf_render_ms,d2h_ms,sync_ms,total_ms,raw_events,filtered_events\n";
        }
    }
    if (!cfg.trace_csv.empty()) {
        trace_out.open(cfg.trace_csv);
        if (!trace_out.is_open()) {
            std::cerr << "[ERROR] Cannot open trace CSV: " << cfg.trace_csv << "\n";
            return 1;
        }
        trace_out << "frame_idx,ts_ms,candidate_events,candidate_on,candidate_off,"
                     "raw_events,filtered_events,on_events,off_events,activity_pct,"
                     "event_ms,det_action,det_total_ms,det_pre_ms,det_infer_ms,det_post_ms,"
                     "track_ms,frame_total_ms,det_count,triggered,eff_baf_window_ms,baf_mode,baf_kernel,"
                     "wall_ts_ms,loop_idx,is_loop_boundary,preview_published,preview_overwrites,trigger_overwrites,decode_fails,roi_infers,hi_infers,hi_det_ms\n";
    }
    std::ofstream pace_out;
    if (!cfg.pace_trace_csv.empty()) {
        pace_out.open(cfg.pace_trace_csv);
        if (!pace_out.is_open()) {
            std::cerr << "[ERROR] Cannot open pace trace CSV: " << cfg.pace_trace_csv << "\n";
            return 1;
        }
        pace_out << "frame_idx,target_ms,wake_ms,read_ms,proc_start_ms,proc_end_ms,output_ms,event_ms,is_loop_boundary\n";
    }
    std::ofstream dets_out;
    if (!cfg.dump_dets.empty()) {
        dets_out.open(cfg.dump_dets);
        if (!dets_out.is_open()) {
            std::cerr << "[ERROR] Cannot open dets CSV: " << cfg.dump_dets << "\n";
            return 1;
        }
        dets_out << "frame_idx,ts_ms,track_id,class_id,label,conf,x,y,w,h,is_new_infer,is_predicted,is_cached\n";
    }
    std::ofstream raw_dets_out;
    if (!cfg.dump_raw_dets.empty()) {
        raw_dets_out.open(cfg.dump_raw_dets);
        raw_dets_out << "frame_idx,ts_ms,track_id,class_id,label,conf,x,y,w,h,is_new_infer,is_predicted,is_cached\n";
    }
    std::ofstream filt_dets_out;
    if (!cfg.dump_filtered_dets.empty()) {
        filt_dets_out.open(cfg.dump_filtered_dets);
        filt_dets_out << "frame_idx,ts_ms,track_id,class_id,label,conf,x,y,w,h,is_new_infer,is_predicted,is_cached\n";
    }

    // Optional warmup phase before resetting all state for clean measurement
    if (cfg.warmup_frames > 0 && (use_img_dir || use_synth)) {
        std::cout << "[INFO] Warming up for " << cfg.warmup_frames << " frames...\n";
        for (int wi = 0; wi < cfg.warmup_frames && g_running; ++wi) {
            if (use_img_dir) {
                color_bgr = cv::imread(img_files[wi % img_files.size()], cv::IMREAD_COLOR);
            } else {
                render_synthetic_color_frame(color_bgr, wi);
            }
            if (color_bgr.empty()) continue;
            if (rp.enable_trt && trt_det.is_loaded()) {
                trt_det.detect(color_bgr, std::min(.12f, rp.det_conf), .45f);
            }
        }
        std::cout << "[INFO] Warmup done, starting clean run.\n";
    }

    std::ofstream pol_out;
    if (!cfg.dump_polarity.empty()) {
        pol_out.open(cfg.dump_polarity, std::ios::binary);
    }

    // Phase 5.0: AI liveness. The VLM worker refreshes vlm_heartbeat.json every ~2 s on
    // its own thread; a missing or stale file means the AI module is offline. Video must
    // keep playing in that case, and the console must say so explicitly.
    const std::string heartbeat_path = runtime + "/vlm_heartbeat.json";
    const bool ai_enabled = cfg.export_triggers;
    auto ai_heartbeat_fresh = [&]() -> bool {
        if (!ai_enabled) return false;
        struct stat st{};
        if (::stat(heartbeat_path.c_str(), &st) != 0) return false;
        const auto now_sys = std::chrono::system_clock::now();
        const auto mtime = std::chrono::system_clock::from_time_t(st.st_mtime);
        const double age_s = std::chrono::duration<double>(now_sys - mtime).count();
        // Heartbeat period is 2 s; allow 3 missed beats before declaring the AI offline.
        return age_s >= 0.0 && age_s <= 8.0;
    };
    double prev_ts_ms = -1.0;
    double last_infer_ts_s = 0.0;
    uint64_t total_frames = 0;
    uint64_t total_candidate = 0;
    uint64_t total_raw = 0;
    uint64_t total_filtered = 0;
    uint64_t trigger_count = 0;
    uint64_t loop_count = 0;
    uint64_t decode_fails = 0;
    uint64_t trigger_overwrites = 0;
    std::string active_backend = "CPU";
    t_start = std::chrono::steady_clock::now();
    t_last_log = t_start;
    fps_start = t_start;

    // 1-frame asynchronous lookahead prefetch for --img-dir to overlap CPU JPEG decode
    // with GPU inference (matches LiveCapture async decode architecture; zero algorithm change).
    std::future<cv::Mat> prefetch_fut;
    size_t prefetch_idx = 0;
    bool prefetch_active = false;
    auto launch_prefetch = [&](size_t idx) {
        if (use_img_dir && !img_files.empty() && idx < img_files.size()) {
            const std::string path = img_files[idx];
            prefetch_idx = idx;
            prefetch_fut = std::async(std::launch::async, [path]() {
                return cv::imread(path, cv::IMREAD_COLOR);
            });
            prefetch_active = true;
        }
    };
    if (use_img_dir && !img_files.empty()) {
        launch_prefetch(0);
    }

    while (g_running) {
        auto frame_t0 = std::chrono::steady_clock::now();
        const double pace_target_ms = (use_img_dir && cfg.pace == "source" && cfg.source_fps > 0.0)
            ? static_cast<double>(total_frames) * (1000.0 / cfg.source_fps) : -1.0;
        const double pace_wake_ms = std::chrono::duration<double, std::milli>(frame_t0 - t_start).count();
        double pace_read_ms = pace_wake_ms;
        double pace_proc_start_ms = pace_wake_ms;
        if (cfg.duration_sec > 0.0 &&
            std::chrono::duration<double>(frame_t0 - t_start).count() >= cfg.duration_sec) {
            break;
        }
        uint64_t camera_seq = 0;
        bool is_loop_boundary = false;
        if (use_img_dir) {
            if (img_cursor >= img_files.size()) {
                if (!cfg.loop_playback) break;
                img_cursor = 0;
                ++loop_count;
                is_loop_boundary = true;
                if (cfg.loop_reset_state) {
                    if (cpu_sim) cpu_sim->reset();
#ifdef USE_CUDA
                    if (cuda_sim) cuda_sim->reset();
#endif
                    tracker.clear();
                    last_dets.clear();
                    gate.reset_scene_keep_cooldown();
                    history.clear();
                    prev_gray.release();
                }
            }
            size_t cur_idx = img_cursor++;
            if (prefetch_active && prefetch_idx == cur_idx) {
                color_bgr = prefetch_fut.get();
                prefetch_active = false;
            } else {
                if (prefetch_active) { (void)prefetch_fut.get(); prefetch_active = false; }
                color_bgr = cv::imread(img_files[cur_idx], cv::IMREAD_COLOR);
            }
            size_t next_idx = img_cursor;
            if (next_idx >= img_files.size() && cfg.loop_playback) next_idx = 0;
            if (next_idx < img_files.size()) launch_prefetch(next_idx);
            if (color_bgr.empty()) {
                ++decode_fails;
                continue;
            }
        } else if (use_synth) {
            render_synthetic_color_frame(color_bgr, static_cast<int>(total_frames));
        } else if (use_tcp) {
            if (!tcp_rx->read_bgr(color_bgr)) break;
        } else if (rtsp) {
            if (!rtsp->next(color_bgr)) {
                // No NEW decoded frame. The camera may be offline or reconnecting; an
                // unattended deployment must keep running and keep serving the last valid
                // frame, so publish the current stream state and go back to waiting.
                {
                    std::lock_guard<std::mutex> lk(telemetry.mu);
                    telemetry.source_kind = "rtsp";
                    telemetry.source_protocol = rtsp->protocol();
                    telemetry.stream_state = netcam::state_name(rtsp->state());
                    telemetry.source_fps = rtsp->source_fps();
                    telemetry.reconnect_attempts = rtsp->reconnect_attempts();
                    telemetry.reconnect_successes = rtsp->reconnect_successes();
                    telemetry.stream_uptime_mono = rtsp->stream_uptime_mono();
                    telemetry.last_source_frame_unix = rtsp->last_frame_unix();
                    telemetry.last_source_frame_mono = rtsp->last_frame_mono();
                    telemetry.source_frame_seq = rtsp->frame_seq();
                }
                if (cfg.benchmark_frames > 0) break;
                continue;
            }
        } else if (live) {
            if (!live->next(color_bgr, camera_seq)) {
                // No NEW decoded frame in this wait window. Never fabricate one:
                // publish the offline/reconnecting state and keep serving the last
                // valid snapshot as stale until the camera delivers a new sequence.
                double now_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                live_gate.tick(now_s);
                {
                    std::lock_guard<std::mutex> lk(telemetry.mu);
                    telemetry.source_kind = "usb";
                    telemetry.source_protocol = "v4l2";
                    telemetry.stream_state = live_gate.online() ? "reconnecting" : "offline";
                    telemetry.reconnect_attempts = live->reconnect_attempts();
                    telemetry.reconnect_successes = live->reconnects();
                    telemetry.source_fps = 0.0;
                    telemetry.capture_fps = 0.0;
                    telemetry.source_frame_seq = live_gate.last_seq();
                }
                if (cfg.benchmark_frames > 0) break;
                if (cfg.duration_sec > 0.0 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= cfg.duration_sec) {
                    break;
                }
                continue;
            }
            double now_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            if (!live_gate.accept(camera_seq, now_s)) {
                // All-zero or repeated sequence: not a new frame.
                continue;
            }
        } else {
            if (!cap.read(color_bgr) || color_bgr.empty()) {
                if (cfg.benchmark_frames > 0) break;
                cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                continue;
            }
            if (color_bgr.channels() == 1) {
                cv::cvtColor(color_bgr, color_bgr, cv::COLOR_GRAY2BGR);
            }
        }

        if (!color_bgr.isContinuous()) color_bgr = color_bgr.clone();
        cv::cvtColor(color_bgr, gray, cv::COLOR_BGR2GRAY);
        if (!gray.isContinuous()) gray = gray.clone();
        {
            auto pace_t = std::chrono::steady_clock::now();
            pace_read_ms = std::chrono::duration<double, std::milli>(pace_t - t_start).count();
            pace_proc_start_ms = pace_read_ms;
        }

        if (!cpu_sim || gray.cols != cfg.width || gray.rows != cfg.height) {
            tracker.clear();
            last_dets.clear();
            gate=TriggerGate{};
            history.clear();
            cfg.width = gray.cols;
            cfg.height = gray.rows;
            cpu_sim = std::make_unique<CpuEventSimulator>(cfg.width, cfg.height);
#ifdef USE_CUDA
            cuda_sim = std::make_unique<CudaEventProcessor>(cfg.width, cfg.height);
            if (!cfg.cuda_profile_csv.empty()) cuda_sim->set_profiling(true);
#endif
            polarity.create(cfg.height,cfg.width,CV_8SC1);
            event_bgr.create(cfg.height, cfg.width, CV_8UC3);
            std::cout << "[INFO] Initialized Dual-Modal Event Frontend for "
                      << cfg.width << "x" << cfg.height << "\n";
        }

        float th, det_conf, nms_th;
        cv::Rect2d quiet;
        bool baf, want_cuda, want_trt, need_reset = false;
        int view_mode, baf_mode, baf_ksize, max_det_iv;
        double tau_ms, trig_pct, cooldown_sec, baf_win_base, refrac_ms;
        {
            std::lock_guard<std::mutex> lk(rp.mu);
            if (std::chrono::steady_clock::now() < rp.quiet_until) quiet=rp.quiet_zone;
            th = rp.threshold;
            baf = rp.enable_baf;
            baf_mode = rp.baf_mode;
            baf_ksize = rp.baf_kernel_size;
            baf_win_base = rp.baf_window_ms;
            refrac_ms = rp.refractory_ms;
            view_mode = rp.view_mode;
            tau_ms = rp.tau_ms;
            trig_pct = rp.trigger_pct;
            cooldown_sec = rp.cooldown_sec;
            want_cuda = rp.use_cuda;
            want_trt = rp.enable_trt;
            det_conf = rp.det_conf;
            nms_th = rp.nms_thresh;
            max_det_iv = rp.max_detection_interval;
            need_reset = rp.need_event_reset;
            rp.need_event_reset = false;
        }
        scheduler.set_max_interval(max_det_iv);
        scheduler.set_max_infer_gap_s(cfg.max_gap_ms / 1000.0);
        if (need_reset) {
            if (cpu_sim) cpu_sim->reset();
#ifdef USE_CUDA
            if (cuda_sim) cuda_sim->reset();
#endif
        }

        auto now = std::chrono::steady_clock::now();
        double ts_ms = use_img_dir
            ? (static_cast<double>(total_frames) * (1000.0 / std::max(1.0, cfg.source_fps)))
            : std::chrono::duration<double, std::milli>(now - t_start).count();

        double frame_dt_ms = (prev_ts_ms >= 0.0)
            ? std::max(0.5, ts_ms - prev_ts_ms)
            : (1000.0 / std::max(1.0, use_img_dir ? cfg.source_fps : static_cast<double>(cfg.fps)));
        prev_ts_ms = ts_ms;

        // Unified adaptive BAF temporal window for all sources (CPU & CUDA, offline, USB, TCP, synth)
        double eff_baf_window = (baf_mode == BAF_MODE_ADAPTIVE)
            ? std::max(baf_win_base, 1.25 * frame_dt_ms)
            : baf_win_base;

        auto ev_t0 = std::chrono::steady_clock::now();
        EventStats st{};
#ifdef USE_CUDA
        if (want_cuda && cuda_sim && cuda_sim->is_valid()) {
            active_backend = "CUDA 12.6";
            CudaEventStats cst = cuda_sim->process(
                gray.data, color_bgr.data, ts_ms,
                th, th, eff_baf_window, refrac_ms,
                baf, view_mode, tau_ms, event_bgr.data, polarity.ptr<int8_t>(),
                baf_mode, baf_ksize);
            st.candidate_events = cst.candidate_events;
            st.candidate_on = cst.candidate_on;
            st.candidate_off = cst.candidate_off;
            st.raw_events = cst.raw_events;
            st.filtered_events = cst.filtered_events;
            st.on_events = cst.on_events;
            st.off_events = cst.off_events;
            st.spatial_supported = cst.spatial_supported;
            st.temporal_supported = cst.temporal_supported;
            if (cst.max_x > cst.min_x && cst.max_y > cst.min_y) {
                st.motion_roi = cv::Rect(cst.min_x, cst.min_y,
                                         cst.max_x - cst.min_x + 1,
                                         cst.max_y - cst.min_y + 1);
            }
            if (cuda_prof_out.is_open() && total_frames > 0) {
                cuda_prof_out << total_frames << ","
                              << (cst.timings.optimized_path ? 1 : 0) << ","
                              << std::fixed << std::setprecision(4)
                              << cst.timings.h2d_ms << ","
                              << cst.timings.cand_ms << ","
                              << cst.timings.baf_render_ms << ","
                              << cst.timings.d2h_ms << ","
                              << cst.timings.sync_ms << ","
                              << cst.timings.total_ms << ","
                              << cst.raw_events << ","
                              << cst.filtered_events << "\n";
            }
        } else
#endif
        {
            (void)want_cuda;
            active_backend = "CPU";
            st = cpu_sim->process(
                gray, color_bgr, ts_ms,
                th, th, eff_baf_window, refrac_ms,
                baf, view_mode, tau_ms, event_bgr, polarity,
                baf_mode, baf_ksize);
        }
        auto ev_t1 = std::chrono::steady_clock::now();
        double event_ms = std::chrono::duration<double, std::milli>(ev_t1 - ev_t0).count();

        if (pol_out.is_open()) {
            pol_out.write(reinterpret_cast<const char*>(polarity.data), polarity.total());
        }

        // Compute global intensity change % for lighting-flash detection
        double global_change_pct = 0.0;
        if (!prev_gray.empty() && prev_gray.size() == gray.size()) {
            cv::Mat gdiff;
            cv::absdiff(gray, prev_gray, gdiff);
            cv::threshold(gdiff, gdiff, 15, 255, cv::THRESH_BINARY);
            global_change_pct = 100.0 * cv::countNonZero(gdiff) / std::max<size_t>(1, gray.total());
        }
        gray.copyTo(prev_gray);

        ++total_frames;
        total_candidate += st.candidate_events;
        total_raw += st.raw_events;
        total_filtered += st.filtered_events;

        double total_pixels = static_cast<double>(cfg.width) * cfg.height;
        double activity_pct = (total_pixels > 0.0) ? (100.0 * st.filtered_events / total_pixels) : 0.0;

        // Compute max ROI event density across active tracked targets
        double roi_event_density = 0.0;
        if (!last_dets.empty() && st.filtered_events > 0) {
            cv::Rect img_rect(0, 0, cfg.width, cfg.height);
            for (const auto& d : last_dets) {
                cv::Rect r = d.box & img_rect;
                if (r.area() < 16) continue;
                int ev_cnt = cv::countNonZero(polarity(r));
                roi_event_density = std::max(roi_event_density, 100.0 * ev_cnt / static_cast<double>(r.area()));
            }
        }

        // Visual Detection Module Scheduling (always | event [phase1] | adaptive [phase2])
        std::string det_action = "OFF";
        DetectTimings dtim{};
        double track_ms = 0.0;
        bool is_new_infer = false;
        int frame_roi_infers = 0;
        int frame_hi_infer = 0;
        double frame_hi_ms = 0.0;
        double now_s = ts_ms / 1000.0;

        if (want_trt && trt_det.is_loaded()) {
            bool run_det = false;
            if (cfg.schedule == "always" || cfg.benchmark_frames > 0) {
                run_det = true;
                det_action = "ALWAYS";
                det_mode = "ACTIVE (Full)";
            } else if (cfg.schedule == "event") {
                bool motion_active = (activity_pct >= std::min(0.40, trig_pct));
                if (motion_active) {
                    run_det = true;
                    det_action = "MOTION";
                    det_mode = "ACTIVE (Full)";
                } else if (total_frames % 10 == 1) {
                    run_det = true;
                    det_action = "CRUISE";
                    det_mode = "CRUISE (1/10)";
                } else {
                    det_action = "CACHE";
                    det_mode = "CRUISE (Cached)";
                }
            } else {
                // Phase 2 Adaptive Multi-Dimensional Scheduler
                SchedulerSignals sig;
                sig.activity_pct = activity_pct;
                sig.roi_event_density = roi_event_density;
                sig.target_count = tracker.confirmed_count();
                sig.max_speed_px_s = tracker.max_speed();
                sig.min_conf = tracker.min_confidence();
                sig.track_stability = tracker.stability_ratio();
                sig.time_since_infer_s = std::max(0.0, now_s - last_infer_ts_s);
                sig.frame_dt_s = frame_dt_ms / 1000.0;
                sig.global_change_pct = global_change_pct;
                sig.has_crossing = tracker.has_crossing();
                sig.target_lost = tracker.consume_lost_flag();
                run_det = scheduler.should_detect(sig, total_frames);
                if (run_det) {
                    det_action = (scheduler.state() == SchedState::STATIC_EMPTY ||
                                  scheduler.state() == SchedState::GLOBAL_LIGHT_CHANGE)
                                     ? "CRUISE"
                                     : "MOTION";
                    det_mode = std::string("ADAPT:") + sched_state_name(scheduler.state());
                } else {
                    det_action = "CACHE";
                    det_mode = std::string("PRED:") + sched_state_name(scheduler.state());
                }
            }

            std::vector<Detection> raw_cands;
            std::vector<Detection> filt_dets;
            if (run_det) {
                is_new_infer = true;
                last_infer_ts_s = now_s;
                float low_thr = std::min(cfg.low_conf, det_conf);
                // A2-1: Connected-component local motion ROI zoom with explicit 0/1/2 cap & interval
                static uint64_t full_infer_seq = 0;
                ++full_infer_seq;
                const bool use_hi_engine = trt_hi.is_loaded() && cfg.hi_every > 0 &&
                    (full_infer_seq % static_cast<uint64_t>(cfg.hi_every) == 0);
                if (use_hi_engine) {
                    dtim = DetectTimings{};
                    double h_ms = 0.0;
                    filt_dets = trt_hi.detect(color_bgr, low_thr, nms_th, &h_ms, &dtim,
                                              raw_dets_out.is_open() ? &raw_cands : nullptr, 0.01f);
                    last_det_ms = h_ms;
                    frame_hi_infer = 1;
                    frame_hi_ms = h_ms;
                } else {
                    filt_dets = trt_det.detect(color_bgr, low_thr, nms_th, &last_det_ms, &dtim,
                                               raw_dets_out.is_open() ? &raw_cands : nullptr, 0.01f);
                }
                const int eff_roi_cap = (cfg.roi_max_per_frame >= 0) ? cfg.roi_max_per_frame : (cfg.roi_zoom ? 2 : 0);
                if (eff_roi_cap > 0 && (full_infer_seq % static_cast<uint64_t>(cfg.roi_interval) == 1 % static_cast<uint64_t>(cfg.roi_interval)) &&
                    color_bgr.cols > 640 && st.filtered_events > 200) {
                    const int ds = 8;
                    int dw = std::max(16, color_bgr.cols / ds);
                    int dh = std::max(16, color_bgr.rows / ds);
                    cv::Mat ev_bin, ev_small, labels, stats, centroids;
                    cv::compare(cv::abs(polarity), 0, ev_bin, cv::CMP_GT);
                    cv::resize(ev_bin, ev_small, cv::Size(dw, dh), 0, 0, cv::INTER_AREA);
                    cv::threshold(ev_small, ev_small, 12, 255, cv::THRESH_BINARY);
                    cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
                    cv::dilate(ev_small, ev_small, k3);
                    int ncomp = cv::connectedComponentsWithStats(ev_small, labels, stats, centroids, 8, CV_32S);
                    struct RoiCand { cv::Rect box; int score; };
                    std::vector<RoiCand> cands;
                    double img_area = static_cast<double>(color_bgr.cols) * color_bgr.rows;
                    for (int ci = 1; ci < ncomp; ++ci) {
                        int area_s = stats.at<int>(ci, cv::CC_STAT_AREA);
                        if (area_s < 12) continue;
                        int x = stats.at<int>(ci, cv::CC_STAT_LEFT) * ds;
                        int y = stats.at<int>(ci, cv::CC_STAT_TOP) * ds;
                        int w = stats.at<int>(ci, cv::CC_STAT_WIDTH) * ds;
                        int h = stats.at<int>(ci, cv::CC_STAT_HEIGHT) * ds;
                        int pad_w = std::max(48, w / 6);
                        int pad_h = std::max(48, h / 6);
                        cv::Rect r(x - pad_w, y - pad_h, w + 2 * pad_w, h + 2 * pad_h);
                        r &= cv::Rect(0, 0, color_bgr.cols, color_bgr.rows);
                        if (r.width < 128 || r.height < 128) continue;
                        if (r.area() > 0.45 * img_area) continue;
                        cands.push_back({r, area_s});
                    }
                    std::sort(cands.begin(), cands.end(), [](const RoiCand& a, const RoiCand& b) { return a.score > b.score; });
                    std::vector<cv::Rect> picked;
                    for (const auto& rc : cands) {
                        bool overlap = false;
                        for (const auto& pr : picked) {
                            double inter = (pr & rc.box).area();
                            double uni = pr.area() + rc.box.area() - inter;
                            if (uni > 0.0 && inter / uni >= 0.30) { overlap = true; break; }
                        }
                        if (overlap) continue;
                        picked.push_back(rc.box);
                        if (static_cast<int>(picked.size()) >= eff_roi_cap) break;
                    }
                    for (const auto& crop : picked) {
                        DetectTimings rtim{};
                        double r_ms = 0.0;
                        auto roi_dets = trt_det.detect(color_bgr(crop).clone(), low_thr, nms_th, &r_ms, &rtim);
                        ++frame_roi_infers;
                        dtim.preprocess_ms += rtim.preprocess_ms;
                        dtim.infer_ms += rtim.infer_ms;
                        dtim.postprocess_ms += rtim.postprocess_ms;
                        dtim.total_ms += rtim.total_ms;
                        last_det_ms += r_ms;
                        for (auto& rd : roi_dets) {
                            rd.box.x += crop.x;
                            rd.box.y += crop.y;
                            bool dup = false;
                            for (const auto& fd : filt_dets) {
                                if (fd.class_id != rd.class_id) continue;
                                double inter = (fd.box & rd.box).area();
                                double uni = fd.box.area() + rd.box.area() - inter;
                                if (uni > 0.0 && inter / uni >= nms_th) { dup = true; break; }
                            }
                            if (!dup) filt_dets.push_back(rd);
                        }
                    }
                }
                if (raw_dets_out.is_open()) {
                    for (const auto& d : raw_cands) {
                        raw_dets_out << total_frames << "," << std::fixed << std::setprecision(3) << ts_ms
                                     << ",0," << d.class_id << "," << d.label << ","
                                     << std::setprecision(4) << d.confidence << ","
                                     << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height
                                     << ",1,0,0\n";
                    }
                }
                if (filt_dets_out.is_open()) {
                    for (const auto& d : filt_dets) {
                        filt_dets_out << total_frames << "," << std::fixed << std::setprecision(9) << ts_ms
                                      << ",0," << d.class_id << "," << d.label << ","
                                      << std::setprecision(9) << d.confidence << ","
                                      << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height
                                      << ",1,0,0\n";
                    }
                }
                // Run YOLO11n-pose ONLY inside run_det (in lockstep with adaptive
                // detection, never blocking display-only frames), so live video
                // stays smooth and keypoints stay synchronized with person boxes.
                if (trt_pose.is_loaded() && !cfg.benchmark_frames) {
                    bool has_person_det = false;
                    for (const auto& d : filt_dets) {
                        if (d.label == "person") { has_person_det = true; break; }
                    }
                    if (has_person_det && (++pose_infer_seq % static_cast<uint64_t>(std::max(1, cfg.pose_every)) == 0)) {
                        auto pose_dets = trt_pose.detect(color_bgr, det_conf, nms_th);
                        for (auto& d : filt_dets) {
                            if (d.label != "person") continue;
                            float best_iou = 0.15f;
                            const Detection* best_pose = nullptr;
                            for (const auto& pd : pose_dets) {
                                if (pd.keypoints.size() != 17) continue;
                                double inter = (d.box & pd.box).area();
                                double uni = d.box.area() + pd.box.area() - inter;
                                float ov = (uni > 0.0) ? static_cast<float>(inter / uni) : 0.0f;
                                if (ov > best_iou) { best_iou = ov; best_pose = &pd; }
                            }
                            if (best_pose) {
                                d.keypoints = best_pose->keypoints;
                            }
                        }
                    }
                }
                auto tr_t0 = std::chrono::steady_clock::now();
                last_dets = tracker.update(now_s, std::move(filt_dets), det_conf, color_bgr);
                track_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_t0).count();
            } else if (cfg.tracker_mode == "kalman") {
                auto tr_t0 = std::chrono::steady_clock::now();
                last_dets = tracker.predict_only(now_s, cv::Size(cfg.width, cfg.height), cfg.max_pred_age);
                track_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_t0).count();
            }
        } else {
            det_action = "OFF";
            det_mode = "OFF";
            last_dets.clear();
            last_det_ms = 0.0;
        }

        std::string det_summary = "none";
        if (!last_dets.empty()) {
            std::ostringstream ds;
            int shown = 0;
            for (const auto& d : last_dets) {
                if (shown > 0) ds << ", ";
                ds << "#" << d.track_id << " " << d.label << "(" << std::fixed << std::setprecision(2) << d.confidence << ")";
                if (++shown >= 3) break;
            }
            det_summary = ds.str();
        }

        // Phase 5.1-A2: continuous person trajectory export.
        //
        // The temporal fall judge must NOT depend on the semantic trigger
        // cadence. The semantic gate has a 3 s cooldown, so a judge that only
        // ever saw trigger samples could never accumulate evidence across it.
        // This stream carries every confirmed person track with a timestamp
        // on the camera clock, so the judge runs at the camera cadence and
        // keeps working when the semantic path never fires, times out or
        // drops frames.
        //
        // Only confirmed ("person") tracks are exported: a phone box or a
        // predicted track must never reach the fall judge.
        if (cfg.export_triggers && !cfg.benchmark_frames &&
            ts_ms - last_track_export_ms >= 100) {
            last_track_export_ms = ts_ms;
            std::ostringstream tj;
            // ``mono_ms`` is the same steady_clock epoch the trigger JSON uses,
            // so track observations and trigger observations share one timeline.
            double track_mono_ms = std::chrono::duration<double, std::milli>(now.time_since_epoch()).count();
            tj << "{\"ts_ms\":" << std::fixed << std::setprecision(2) << ts_ms
               << ",\"mono_ms\":" << track_mono_ms
               << ",\"session_id\":\"" << session << "\""
               << ",\"frame_w\":" << cfg.width
               << ",\"frame_h\":" << cfg.height
               << ",\"tracks\":[";
            bool first_track = true;
            for (const auto& d : last_dets) {
                if (d.is_predicted || d.label != "person") continue;
                if (!tracker.has(d.track_id)) continue;
                const auto& t = tracker.get(d.track_id);
                if (t.hits < 3) continue;
                const cv::Rect b = d.box & cv::Rect(0, 0, cfg.width, cfg.height);
                if (b.empty()) continue;
                if (!first_track) tj << ",";
                first_track = false;
                tj << "{\"id\":" << d.track_id
                   << ",\"cx\":" << (b.x+0.5*b.width)/cfg.width
                   << ",\"cy\":" << (b.y+0.5*b.height)/cfg.height
                   << ",\"w\":" << b.width/(double)cfg.width
                   << ",\"h\":" << b.height/(double)cfg.height
                   << ",\"vx\":" << std::fixed << std::setprecision(2) << t.velocity.x
                   << ",\"vy\":" << t.velocity.y;
                auto pit = tracked_poses.find(d.track_id);
                if (pit != tracked_poses.end() && pit->second.kps.size() == 17 &&
                    ts_ms - pit->second.last_ts_ms <= 600.0) {
                    tj << ",\"kps\":[";
                    for (size_t k = 0; k < 17; ++k) {
                        if (k) tj << ",";
                        const auto& kp = pit->second.kps[k];
                        tj << "[" << std::setprecision(4) << (kp.x / cfg.width)
                           << "," << (kp.y / cfg.height)
                           << "," << std::setprecision(2) << kp.conf << "]";
                    }
                    tj << "]";
                }
                tj << "}";
            }
            tj << "]}\n";
            std::ofstream tf(cfg.runtime_dir + "/person_tracks.jsonl", std::ios::app);
            if (tf.is_open()) tf << tj.str();
        }

        // Phase 5.1-A4: held-object candidate stream.
        //
        // Every export tick writes one JSON row with objective per-candidate
        // evidence: native-pixel colour crop (base64 JPEG, memory only), a
        // downscaled context view, Laplacian sharpness, saturation and the
        // person boxes used for hand attribution. The Python tracker decides
        // identity/generation and the VLM only reviews the category.
        // Candidate sources: confirmed detector boxes (label kept as a hint,
        // never as ground truth), hand-neighbourhood motion blobs (person ROI
        // local motion) and other new motion regions (stable area candidates).
        // Fixed background never enters the stream because motion is required.
        if (cfg.export_triggers && !cfg.benchmark_frames && object_export_ready) {
            // Only encode when a consumer is connected: with object tracking off
            // (or the worker down) there is no crop encoding cost at all.
            object_sink.poll_accept();
            if (object_sink.connected() &&
                ts_ms - last_object_export_ms >= cfg.object_export_interval_ms) {
                last_object_export_ms = ts_ms;
                const cv::Rect img_rect(0, 0, cfg.width, cfg.height);
                const double frame_area = static_cast<double>(cfg.width) * cfg.height;

                std::vector<cv::Rect> person_px;
                std::ostringstream pj;
                pj << "[";
                bool first_person = true;
                for (const auto& d : last_dets) {
                    if (d.is_predicted || d.label != "person") continue;
                    if (!tracker.has(d.track_id)) continue;
                    const auto& t = tracker.get(d.track_id);
                    if (t.hits < 3) continue;
                    const cv::Rect b = d.box & img_rect;
                    if (b.empty()) continue;
                    person_px.push_back(b);
                    if (!first_person) pj << ",";
                    first_person = false;
                    pj << "{\"id\":" << d.track_id
                       << ",\"label\":\"person\""
                       << ",\"cx\":" << (b.x + 0.5 * b.width) / cfg.width
                       << ",\"cy\":" << (b.y + 0.5 * b.height) / cfg.height
                       << ",\"w\":" << b.width / static_cast<double>(cfg.width)
                       << ",\"h\":" << b.height / static_cast<double>(cfg.height)
                       << ",\"vx\":" << t.velocity.x / std::max(1, cfg.width)
                       << ",\"vy\":" << t.velocity.y / std::max(1, cfg.height)
                       << "}";
                }
                pj << "]";

                struct OCand {
                    cv::Rect box;
                    std::string source;
                    std::string hint;
                    std::string occluded_reason;
                    bool reflection = false;
                    double sharpness = 0.0;
                    double saturation = 1.0;
                    double score = 0.0;
                    int priority = 0;
                    int det_track_id = -1;
                };
                std::vector<OCand> cands;

                // 1) Confirmed detector boxes (any non-person class; hint only).
                for (const auto& d : last_dets) {
                    if (d.is_predicted || d.label == "person") continue;
                    if (!tracker.has(d.track_id)) continue;
                    const auto& t = tracker.get(d.track_id);
                    if (t.hits < 3) continue;
                    const cv::Rect b = d.box & img_rect;
                    if (b.width < 8 || b.height < 8) continue;
                    if (b.area() > 0.35 * frame_area) continue;
                    OCand c;
                    c.box = b;
                    c.source = "detector";
                    c.hint = d.label;
                    c.score = d.confidence;
                    c.priority = 3;
                    c.det_track_id = d.track_id;
                    const double clipped = 1.0 - static_cast<double>(b.area()) /
                        std::max(1, d.box.area());
                    if (clipped > 0.2) c.occluded_reason = "occluded_partial";
                    cands.push_back(c);
                }

                // 2) Local motion blobs in the hand neighbourhood / new stable regions.
                if (!prev_obj_gray.empty() && prev_obj_gray.size() == gray.size()) {
                    cv::Mat diff, bin, small;
                    cv::absdiff(gray, prev_obj_gray, diff);
                    cv::threshold(diff, bin, 18, 255, cv::THRESH_BINARY);
                    const int ds = 8;
                    const int dw = std::max(8, cfg.width / ds);
                    const int dh = std::max(8, cfg.height / ds);
                    cv::resize(bin, small, cv::Size(dw, dh), 0, 0, cv::INTER_AREA);
                    cv::threshold(small, small, 16, 255, cv::THRESH_BINARY);
                    cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
                    cv::dilate(small, small, k3);
                    cv::Mat labels, stats, centroids;
                    int ncomp = cv::connectedComponentsWithStats(small, labels, stats, centroids, 8, CV_32S);
                    for (int ci = 1; ci < ncomp; ++ci) {
                        int area_s = stats.at<int>(ci, cv::CC_STAT_AREA);
                        if (area_s < 3) continue;
                        int mx = stats.at<int>(ci, cv::CC_STAT_LEFT) * ds;
                        int my = stats.at<int>(ci, cv::CC_STAT_TOP) * ds;
                        int mw = stats.at<int>(ci, cv::CC_STAT_WIDTH) * ds;
                        int mh = stats.at<int>(ci, cv::CC_STAT_HEIGHT) * ds;
                        cv::Rect r = cv::Rect(mx, my, mw, mh) & img_rect;
                        if (r.width < 12 || r.height < 12) continue;
                        const double frac = r.area() / frame_area;
                        if (frac < 0.0005 || frac > 0.18) continue;
                        // Hand-held blobs sit next to / inside a person box.
                        bool near_person = false;
                        for (const cv::Rect& pb : person_px) {
                            const cv::Rect expanded = pb + cv::Size(pb.width / 4, pb.height / 4) -
                                                      cv::Point(pb.width / 8, pb.height / 8);
                            const cv::Rect ov = r & expanded;
                            if (ov.area() >= 0.25 * r.area()) { near_person = true; break; }
                        }
                        OCand c;
                        c.box = r;
                        c.source = near_person ? "hand_motion" : "motion_region";
                        c.score = frac * 1000.0;
                        c.priority = near_person ? 2 : 1;
                        if (r.x <= 1 || r.y <= 1 ||
                            r.x + r.width >= cfg.width - 1 || r.y + r.height >= cfg.height - 1) {
                            c.occluded_reason = "occluded_partial";
                        }
                        cands.push_back(c);
                    }
                }

                // 3) De-duplicate overlapping boxes and cap the row size.
                std::stable_sort(cands.begin(), cands.end(), [](const OCand& a, const OCand& b) {
                    if (a.priority != b.priority) return a.priority > b.priority;
                    return a.score > b.score;
                });
                std::vector<OCand> kept;
                for (const auto& c : cands) {
                    bool dup = false;
                    for (const auto& k : kept) {
                        const cv::Rect inter = c.box & k.box;
                        const double uni = c.box.area() + k.box.area() - inter.area();
                        if (uni > 0.0 && inter.area() / uni >= 0.35) { dup = true; break; }
                    }
                    if (dup) continue;
                    kept.push_back(c);
                    if (kept.size() >= 6) break;
                }

                // 4) Encode native crops and one row-level context view (memory only).
                cv::Mat context_small;
                cv::resize(color_bgr, context_small, cv::Size(320, 180), 0, 0, cv::INTER_AREA);
                const std::string context_b64 = jpeg_b64(context_small, 80);
                std::ostringstream cj;
                cj << "[";
                int emitted = 0;
                for (auto& c : kept) {
                    cv::Rect crop_rect(c.box.x - std::max(6, c.box.width / 4),
                                       c.box.y - std::max(6, c.box.height / 4),
                                       c.box.width + 2 * std::max(6, c.box.width / 4),
                                       c.box.height + 2 * std::max(6, c.box.height / 4));
                    crop_rect &= img_rect;
                    if (crop_rect.width > cfg.object_crop_max || crop_rect.height > cfg.object_crop_max) {
                        const int cw = std::min(crop_rect.width, cfg.object_crop_max);
                        const int ch = std::min(crop_rect.height, cfg.object_crop_max);
                        const int ccx = crop_rect.x + crop_rect.width / 2;
                        const int ccy = crop_rect.y + crop_rect.height / 2;
                        crop_rect = cv::Rect(ccx - cw / 2, ccy - ch / 2, cw, ch) & img_rect;
                    }
                    if (crop_rect.width < 12 || crop_rect.height < 12) continue;
                    // Native-resolution crop: original colour pixels, no resize/upscale.
                    cv::Mat crop = color_bgr(crop_rect).clone();
                    // Quality flags are measured on the ORIGINAL target box only
                    // (clipped to the frame); the padded background is context and
                    // must not inflate area/sharpness or trigger reflection.
                    const cv::Rect target_rect = c.box & img_rect;
                    if (target_rect.width > 0 && target_rect.height > 0) {
                        const cv::Mat target_patch = color_bgr(target_rect);
                        c.sharpness = image_sharpness_bgr(target_patch);
                        c.saturation = mean_saturation_bgr(target_patch);
                        const double brightness = mean_brightness_bgr(target_patch);
                        // A washed-out, very bright target is treated as a reflection
                        // flag (the Python filter decides whether to reject it).
                        c.reflection = (brightness > 232.0 && c.saturation < 0.10);
                    } else {
                        c.sharpness = 0.0;
                        c.saturation = 0.0;
                        c.reflection = false;
                    }
                    const std::string crop_b64 = jpeg_b64(crop, 90);
                    if (crop_b64.empty()) continue;
                    if (emitted++) cj << ",";
                    cj << std::fixed << std::setprecision(2)
                       << "{\"source\":\"" << c.source << "\""
                       << ",\"box\":{\"x\":" << c.box.x << ",\"y\":" << c.box.y
                       << ",\"w\":" << c.box.width << ",\"h\":" << c.box.height << "}"
                       << ",\"crop_rect\":{\"x\":" << crop_rect.x
                       << ",\"y\":" << crop_rect.y
                       << ",\"w\":" << crop_rect.width
                       << ",\"h\":" << crop_rect.height << "}"
                       << ",\"frame_w\":" << cfg.width
                       << ",\"frame_h\":" << cfg.height
                       << ",\"det_track_id\":" << c.det_track_id
                       << ",\"label_hint\":\"" << json_escape(c.hint) << "\""
                       << ",\"occluded\":" << (c.occluded_reason.empty() ? "false" : "true")
                       << ",\"occluded_reason\":\"" << json_escape(c.occluded_reason) << "\""
                       << ",\"background\":false"
                       << ",\"reflection\":" << (c.reflection ? "true" : "false")
                       << ",\"sharpness\":" << c.sharpness
                       << ",\"mean_saturation\":" << c.saturation
                       << ",\"crop_b64\":\"" << crop_b64 << "\"";
                    cj << "}";
                }
                cj << "]";

                // Empty-candidate heartbeats are always sent while a consumer is
                // connected so the worker can retire tracks that left the frame
                // without waiting for the next object to appear.
                const double mono_ms = std::chrono::duration<double, std::milli>(
                    now.time_since_epoch()).count();
                std::ostringstream oj;
                oj << std::fixed << std::setprecision(3)
                   << "{\"ts_ms\":" << ts_ms
                   << ",\"mono_ms\":" << mono_ms
                   << ",\"camera_id\":\"" << json_escape(cfg.camera_id) << "\""
                   << ",\"session_id\":\"" << session << "\""
                   << ",\"frame_w\":" << cfg.width
                   << ",\"frame_h\":" << cfg.height
                   << ",\"stream_state\":\"online\""
                   << ",\"candidates\":" << cj.str()
                   << ",\"persons\":" << pj.str();
                if (!context_b64.empty()) {
                    oj << ",\"context_b64\":\"" << context_b64 << "\"";
                }
                oj << "}";
                object_sink.send_row(oj.str());
            }
            // Advance the previous-frame grayscale for local motion (every frame, so the
            // diff interval stays one frame even when the export tick is 200 ms).
            gray.copyTo(prev_obj_gray);
        }

        // P0-2: Retain past views spaced by 450 ms (~1.35-1.8 s window) so the
        // 2 past tiles in the VLM mosaic cover a full human action (~1.2 s)
        // instead of only ~0.2-0.4 s.
        if (cfg.export_triggers && !cfg.benchmark_frames && (history.empty() || ts_ms-history.back().first >= 450)) {
            cv::Mat small;
            cv::resize(color_bgr,small,{224,160});
            history.emplace_back(ts_ms,small);
            if (history.size()>4) history.pop_front();
        }
        while (!history.empty() && ts_ms-history.front().first>2200) history.pop_front();
        // Triple-gate trigger check (Activity % + Semantic detections + Cooldown)
        std::vector<Detection> confirmed;
        for (const auto& d : last_dets) {
            if (!d.is_predicted && tracker.has(d.track_id) && tracker.get(d.track_id).hits >= 3) {
                confirmed.push_back(d);
            }
        }
        bool frame_triggered = false;
        double gate_wall_sec = std::chrono::duration<double>(now - t_start).count();
        if (gate.update(gate_wall_sec, activity_pct, trig_pct, cooldown_sec,
                        gray, confirmed, cfg.targets, det_conf, quiet)) {
            frame_triggered = true;
            t_trigger_badge_until = now + std::chrono::milliseconds(1500);
            ++trigger_count;
            if (cfg.benchmark_frames == 0 && cfg.export_triggers) {
                std::cout << std::fixed << std::setprecision(2)
                          << "[TRIGGER #" << trigger_count << "] activity=" << activity_pct
                          << "% dets=[" << det_summary << "] ROI=["
                          << st.motion_roi.x << "," << st.motion_roi.y << ","
                          << st.motion_roi.width << "x" << st.motion_roi.height << "]\n";

                const auto& primary=tracker.get(gate.ids.front()).det.box;
                std::ostringstream motion;
                for (int id : gate.ids) {
                    const auto& t=tracker.get(id);
                    motion << "#" << id << " " << t.det.label << " dx="
                           << cvRound(t.velocity.x) << " dy=" << cvRound(t.velocity.y) << " px/s; ";
                }
                // Optional per-track normalised geometry for the Phase 5.1-A1
                // temporal judge. Absence is handled by the Python side.
                // The label travels with the box so the Python side can tell
                // a person apart from a "cell phone" box, and the frame size
                // travels with the trigger so the aspect ratio can be computed
                // on real pixels instead of on normalised units.
                std::ostringstream boxes_json;
                boxes_json << "[";
                int box_count=0;
                for (int id : gate.ids) {
                    const auto& t=tracker.get(id);
                    const auto& b=t.det.box;
                    if (box_count++) boxes_json << ",";
                    boxes_json << "{\"id\":" << id
                               << ",\"label\":\"" << t.det.label << "\""
                               << ",\"cx\":" << std::setprecision(4) << (b.x+0.5*b.width)/cfg.width
                               << ",\"cy\":" << (b.y+0.5*b.height)/cfg.height
                               << ",\"w\":" << b.width/(double)cfg.width
                               << ",\"h\":" << b.height/(double)cfg.height << "}";
                }
                boxes_json << "]";
                // Phase 5.1-A2: a real hand crop taken from the ORIGINAL colour
                // frame (not the event view, not an annotated preview). The
                // crop is pasted into the bottom-right tile of the mosaic, so
                // the VLM really sees the pixels it is asked to judge.
                //
                // The crop is only valid when a hand-held object candidate was
                // detected. When there is no candidate the tile keeps the
                // event view and ``hand_crop.valid`` is false, so the prompt
                // must not claim a crop exists.
                bool hand_crop_valid = false;
                cv::Rect hand_crop_rect;
                int hand_crop_track = -1;
                int hand_crop_person = -1;
                {
                    // Look for a confirmed small hand-held object inside or
                    // next to a confirmed person box.
                    int person_id = -1;
                    cv::Rect person_box;
                    for (int id : gate.ids) {
                        const auto& t = tracker.get(id);
                        if (t.det.label == "person") {
                            person_id = id;
                            hand_crop_person = id;
                            person_box = t.det.box;
                            break;
                        }
                    }
                    int obj_id = -1;
                    cv::Rect obj_box;
                    float obj_conf = 0.f;
                    // Phase 5.1-A3: never pick an object when no confirmed
                    // person exists. A phone lying on a table is not a hand
                    // crop and must not be claimed as one.
                    if (person_id >= 0)
                    for (const auto& d : last_dets) {
                        if (d.is_predicted || !tracker.has(d.track_id)) continue;
                        const auto& t = tracker.get(d.track_id);
                        if (t.hits < 3) continue;
                        if (d.label != "cell phone" && d.label != "remote" &&
                            d.label != "mouse" && d.label != "keyboard" &&
                            d.label != "bottle" && d.label != "cup") continue;
                        if (d.confidence <= obj_conf) continue;
                        // P0-1: Measure overlap against the OBJECT's own area
                        // (not person_area!), so small hand-held items like a
                        // USB drive or phone inside the person box are kept.
                        if (person_id >= 0) {
                            const cv::Rect overlap = d.box & person_box;
                            const float obj_area = (float)std::max(1, d.box.area());
                            if (overlap.area() / obj_area < 0.25f) continue;
                        }
                        obj_id = d.track_id;
                        obj_box = d.box;
                        obj_conf = d.confidence;
                    }
                    if (obj_id >= 0 && !obj_box.empty()) {
                        // Pad the box so the hand itself is visible next to the
                        // object, then clamp to the frame.
                        const int pad_x = std::max(6, obj_box.width / 2);
                        const int pad_y = std::max(6, obj_box.height / 2);
                        cv::Rect rect(obj_box.x - pad_x, obj_box.y - pad_y,
                                      obj_box.width + 2 * pad_x, obj_box.height + 2 * pad_y);
                        rect &= cv::Rect(0, 0, cfg.width, cfg.height);
                        // A crop must carry enough real pixels to be useful.
                        if (rect.width >= 16 && rect.height >= 16) {
                            hand_crop_rect = rect;
                            hand_crop_track = obj_id;
                            hand_crop_valid = true;
                        }
                    }
                }
                // Two previous RGB frames, current RGB and its event view.
                // The bottom-right tile carries the real hand crop when one
                // exists; otherwise it keeps the event view.
                cv::Mat small_pair(320,448,CV_8UC3);
                int past=0;
                for (const auto& item:history) {
                    if (ts_ms-item.first<300 || past==2) break;
                    item.second.copyTo(small_pair(cv::Rect(past++*224,0,224,160)));
                }
                for (int i=past;i<2;++i)
                    cv::resize(color_bgr,small_pair(cv::Rect(i*224,0,224,160)),{224,160});
                cv::resize(color_bgr,small_pair(cv::Rect(0,160,224,160)),{224,160});
                if (hand_crop_valid) {
                    // Crop from the untouched colour frame: no overlay, no
                    // event-view pixels, no annotations.
                    cv::Mat crop = color_bgr(hand_crop_rect).clone();
                    cv::resize(crop, small_pair(cv::Rect(224,160,224,160)), {224,160},
                               0, 0, cv::INTER_CUBIC);
                } else {
                    cv::resize(event_bgr,small_pair(cv::Rect(224,160,224,160)),{224,160});
                }
                std::string img_name = "trig_" + std::to_string(session) + "_" +
                                       std::to_string(trigger_count) + ".jpg";
                std::string img_path = cfg.runtime_dir + "/triggers/" + img_name;
                if (!cv::imwrite(img_path, small_pair, {cv::IMWRITE_JPEG_QUALITY, 85})) {
                    std::cerr << "Snapshot write failed: " << img_path << std::endl;
                    continue;
                }

                std::string tmp_json = cfg.runtime_dir + "/pending_trigger.tmp";
                std::string final_json = cfg.runtime_dir + "/pending_trigger.json";
                std::string lock_path = cfg.runtime_dir + "/trigger.lock";
                std::string acct_path = cfg.runtime_dir + "/trigger_accounting.jsonl";
                const char* env_run = std::getenv("EVENT_RUN_ID");
                std::string run_id = (env_run && *env_run) ? std::string(env_run) : ("run_" + std::to_string(session));
                auto mono_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();

                // 1. Prepare complete temp file OUTSIDE cross-process lock
                bool tmp_ok = false;
                {
                    std::ofstream jf(tmp_json);
                    if (jf.is_open()) {
                        jf << std::fixed << std::setprecision(2)
                           << "{\"run_id\":\"" << run_id << "\""
                           << ",\"session_id\":\"" << session << "\""
                           << ",\"trigger_id\":" << trigger_count
                           << ",\"frame_idx\":" << total_frames
                           << ",\"activity_pct\":" << activity_pct
                           << ",\"dets\":\"" << motion.str() << "\""
                           << ",\"boxes\":" << boxes_json.str()
                           << ",\"center\":[" << (primary.x+.5*primary.width)/cfg.width
                           << "," << (primary.y+.5*primary.height)/cfg.height << "]"
                           << ",\"past_frames\":" << past
                           << ",\"trigger_ms\":" << mono_ms
                           << ",\"frame_w\":" << cfg.width
                           << ",\"frame_h\":" << cfg.height
                           << ",\"roi\":\"[" << st.motion_roi.x << "," << st.motion_roi.y
                           << "," << st.motion_roi.width << "x" << st.motion_roi.height << "]\""
                           << ",\"hand_crop\":{";
                        if (hand_crop_valid) {
                            jf << "\"valid\":true,\"source\":\"color_bgr\",\"track_id\":"
                               << hand_crop_track << ",\"rect\":[" << hand_crop_rect.x << ","
                               << hand_crop_rect.y << "," << hand_crop_rect.width << ","
                               << hand_crop_rect.height << "]";
                        } else {
                        if (hand_crop_person < 0) {
                            jf << "\"valid\":false,\"reason\":\"no_person_box\"";
                        } else {
                            jf << "\"valid\":false,\"reason\":\"no_hand_object_candidate\"";
                        }
                        }
                        jf << "}"
                           << ",\"image_path\":\"" << img_path << "\"}\n";
                        jf.flush();
                        tmp_ok = jf.good();
                    }
                }

                // 2. Critical section under flock(LOCK_EX): read real old trigger_id, rename, and log
                int lfd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
                if (lfd >= 0) ::flock(lfd, LOCK_EX);
                if (!tmp_ok) {
                    std::ofstream af(acct_path, std::ios::app);
                    if (af.is_open()) {
                        af << "{\"ts_mono_ms\":" << mono_ms << ",\"run_id\":\"" << run_id
                           << "\",\"trigger_id\":" << trigger_count << ",\"stage\":\"write_failed\",\"detail\":\"tmp_write_error\"}\n";
                    }
                } else {
                    uint64_t old_id = 0;
                    std::string old_run = run_id;
                    {
                        std::ifstream old_f(final_json);
                        if (old_f.is_open()) {
                            std::ostringstream oss;
                            oss << old_f.rdbuf();
                            std::string s = oss.str();
                            auto pos = s.find("\"trigger_id\":");
                            if (pos != std::string::npos) {
                                pos += 13;
                                while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
                                size_t end = pos;
                                while (end < s.size() && s[end] >= '0' && s[end] <= '9') ++end;
                                if (end > pos) old_id = std::stoull(s.substr(pos, end - pos));
                            }
                            auto rpos = s.find("\"run_id\":\"");
                            if (rpos != std::string::npos) {
                                rpos += 10;
                                auto rend = s.find('"', rpos);
                                if (rend != std::string::npos) old_run = s.substr(rpos, rend - rpos);
                            }
                        }
                    }
                    if (std::rename(tmp_json.c_str(), final_json.c_str()) == 0) {
                        std::ofstream af(acct_path, std::ios::app);
                        if (af.is_open()) {
                            if (old_id > 0) {
                                ++trigger_overwrites;
                                af << "{\"ts_mono_ms\":" << mono_ms << ",\"run_id\":\"" << old_run
                                   << "\",\"trigger_id\":" << old_id << ",\"replaced_by\":" << trigger_count
                                   << ",\"stage\":\"overwritten\"}\n";
                            }
                            af << "{\"ts_mono_ms\":" << mono_ms << ",\"run_id\":\"" << run_id
                               << "\",\"trigger_id\":" << trigger_count << ",\"frame_idx\":" << total_frames
                               << ",\"stage\":\"written\"}\n";
                        }
                    } else {
                        std::ofstream af(acct_path, std::ios::app);
                        if (af.is_open()) {
                            af << "{\"ts_mono_ms\":" << mono_ms << ",\"run_id\":\"" << run_id
                               << "\",\"trigger_id\":" << trigger_count << ",\"stage\":\"write_failed\",\"detail\":\"rename_failed\"}\n";
                        }
                    }
                }
                if (lfd >= 0) {
                    ::flock(lfd, LOCK_UN);
                    ::close(lfd);
                }
            }
        }
        bool trigger_active = (now <= t_trigger_badge_until);

        double total_dt = std::chrono::duration<double>(now - t_start).count();
        double avg_fps = (total_dt > 0.0) ? (total_frames / total_dt) : 0.0;


        {
            std::lock_guard<std::mutex> lk(telemetry.mu);
            double elapsed=std::chrono::duration<double>(now-fps_start).count();
            if (elapsed>=1.) {
                current_fps=(total_frames-fps_base)/elapsed;
                recent_mevs=(total_filtered-event_base)/elapsed/1e6;
                event_base=total_filtered;
                fps_start=now;
                fps_base=total_frames;
            }
            telemetry.last_frame=now;
            telemetry.fps = current_fps;
            if (live && total_dt>0) {
                telemetry.capture_fps=live->frames()/total_dt;
                telemetry.skipped=live->skipped();
                telemetry.source_kind = "usb";
                telemetry.source_protocol = "v4l2";
                telemetry.stream_state = live_gate.online() ? "online" : "offline";
                telemetry.source_fps = telemetry.capture_fps;
                telemetry.reconnect_attempts = live->reconnect_attempts();
                telemetry.reconnect_successes = live->reconnects();
                telemetry.source_frame_seq = live_gate.last_seq();
            }
            if (rtsp) {
                telemetry.source_kind = "rtsp";
                telemetry.source_protocol = rtsp->protocol();
                telemetry.stream_state = netcam::state_name(rtsp->state());
                telemetry.source_fps = rtsp->source_fps();
                telemetry.reconnect_attempts = rtsp->reconnect_attempts();
                telemetry.reconnect_successes = rtsp->reconnect_successes();
                telemetry.stream_uptime_mono = rtsp->stream_uptime_mono();
                telemetry.last_source_frame_unix = rtsp->last_frame_unix();
                telemetry.last_source_frame_mono = rtsp->last_frame_mono();
                telemetry.source_frame_seq = rtsp->frame_seq();
                // capture_fps is the CAMERA INPUT rate; it must stay separate from the
                // processing FPS and the web playback FPS (Phase 4.8 reporting rule).
                telemetry.capture_fps = rtsp->source_fps();
            } else if (use_synth) {
                telemetry.source_kind = "synth";
                telemetry.stream_state = "online";
            } else if (use_tcp) {
                telemetry.source_kind = "tcp";
                telemetry.stream_state = "online";
            } else if (use_img_dir) {
                telemetry.source_kind = "playback";
                telemetry.stream_state = "online";
            }
            telemetry.mevs = recent_mevs;
            telemetry.activity_pct = activity_pct;
            telemetry.raw_events = st.raw_events;
            telemetry.filtered_events = st.filtered_events;
            telemetry.on_events = st.on_events;
            telemetry.off_events = st.off_events;
            telemetry.triggered = trigger_active;
            telemetry.trigger_count = trigger_count;
            telemetry.loop_count = loop_count;
            telemetry.decode_fails = decode_fails;
            telemetry.preview_published = server ? server->preview_published() : 0;
            telemetry.preview_overwrites = server ? server->preview_overwrites() : 0;
            telemetry.trigger_overwrites = trigger_overwrites;
            telemetry.backend = active_backend;
            telemetry.width = cfg.width;
            telemetry.height = cfg.height;
            telemetry.trt_loaded = trt_det.is_loaded();
            telemetry.det_ms = last_det_ms;
            telemetry.det_count = static_cast<int>(last_dets.size());
            telemetry.det_mode = det_mode;
            telemetry.det_summary = det_summary;
            // Phase 5.0: report AI state truthfully. A stale or missing heartbeat means
            // the semantic-analysis worker is gone; video must keep playing regardless.
            telemetry.ai_online = ai_heartbeat_fresh();
        }

        if (server && (server->tier_active(TIER_RAW) || server->tier_active(TIER_SD) ||
                       server->tier_active(TIER_LIVE))) {
            const std::string cap_meta =
                std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                    now.time_since_epoch()).count()) + "," +
                std::to_string(st.on_events) + "," + std::to_string(st.off_events);
            uint64_t cap_source_seq = 0;
            {
                std::lock_guard<std::mutex> lk(telemetry.mu);
                cap_source_seq = telemetry.source_frame_seq;
            }
            // HD raw and SD preview use the clean camera frame BEFORE any overlay is drew
            // and before the event view is concatenated; colour_bgr is copied in submit.
            if (server->tier_active(TIER_RAW)) {
                server->submit_tier(TIER_RAW, color_bgr, cv::Mat(), cap_meta,
                                    cap_source_seq, false, cfg.width, cfg.height,
                                    cfg.async_preview);
            }
            if (server->tier_active(TIER_SD)) {
                server->submit_tier(TIER_SD, color_bgr, cv::Mat(), cap_meta,
                                    cap_source_seq, false, cfg.width, cfg.height,
                                    cfg.async_preview);
            }
            if (server->tier_active(TIER_LIVE)) {
                cv::Mat left_vis = color_bgr.clone();
                if (!quiet.empty()) {
                    cv::Rect area(cvRound(quiet.x*cfg.width),cvRound(quiet.y*cfg.height),
                                  cvRound(quiet.width*cfg.width),cvRound(quiet.height*cfg.height));
                    cv::rectangle(left_vis,area,cv::Scalar(0,170,255),2);
                }
                if (st.motion_roi.area() > 64 && activity_pct >= 0.3) {
                    cv::Scalar box_color = trigger_active ? cv::Scalar(40, 60, 255) : cv::Scalar(60, 220, 120);
                    cv::rectangle(left_vis, st.motion_roi, box_color, 1);
                }
                // Update tracked_poses from fresh pose keypoints attached during run_det
                // (zero GPU work on display-only frames -> smooth live playback).
                if (trt_pose.is_loaded() && !cfg.benchmark_frames) {
                    for (const auto& d : last_dets) {
                        if (d.is_predicted || d.label != "person" || !tracker.has(d.track_id)) continue;
                        if (d.keypoints.size() == 17) {
                            auto& tp = tracked_poses[d.track_id];
                            if (tp.kps.size() != 17 || ts_ms - tp.last_ts_ms > 350.0) {
                                tp.kps = d.keypoints;
                            } else {
                                // High alpha (0.88) keeps limbs tightly locked to fast motion.
                                constexpr float kAlpha = 0.88f;
                                for (size_t k = 0; k < 17; ++k) {
                                    const auto& nk = d.keypoints[k];
                                    if (nk.conf >= 0.30f) {
                                        if (tp.kps[k].conf >= 0.30f) {
                                            tp.kps[k].x = kAlpha * nk.x + (1.0f - kAlpha) * tp.kps[k].x;
                                            tp.kps[k].y = kAlpha * nk.y + (1.0f - kAlpha) * tp.kps[k].y;
                                        } else {
                                            tp.kps[k].x = nk.x;
                                            tp.kps[k].y = nk.y;
                                        }
                                        tp.kps[k].conf = nk.conf;
                                    } else {
                                        // Smooth 1-2 frame decay avoids leg flicker on motion blur
                                        // without leaving long-lived ghosts.
                                        tp.kps[k].conf *= 0.72f;
                                    }
                                }
                            }
                            tp.ref_box = d.box;
                            tp.last_ts_ms = ts_ms;
                        }
                    }
                    for (auto it = tracked_poses.begin(); it != tracked_poses.end(); ) {
                        if (ts_ms - it->second.last_ts_ms > 1200.0) it = tracked_poses.erase(it);
                        else ++it;
                    }
                }
                for (const auto& d : last_dets) {
                    if (!tracker.has(d.track_id)) continue;
                    cv::Scalar c = d.is_predicted ? cv::Scalar(180, 180, 180)
                        : ((d.label == "person") ? cv::Scalar(0, 180, 255) : cv::Scalar(255, 200, 50));
                    const auto& track=tracker.get(d.track_id);
                    bool drew_skeleton = false;
                    std::string pose_tag;
                    if (d.label == "person") {
                        auto pit = tracked_poses.find(d.track_id);
                        if (pit != tracked_poses.end() && pit->second.kps.size() == 17 &&
                            ts_ms - pit->second.last_ts_ms <= 350.0) {
                            // Rigid motion compensation: shift cached keypoints by
                            // current tracker box delta so the skeleton sticks to the
                            // body even on frames where detection/pose was skipped.
                            float shift_x = 0.0f, shift_y = 0.0f;
                            if (pit->second.ref_box.area() > 0 && d.box.area() > 0) {
                                shift_x = (d.box.x + 0.5f * d.box.width) - (pit->second.ref_box.x + 0.5f * pit->second.ref_box.width);
                                shift_y = (d.box.y + 0.5f * d.box.height) - (pit->second.ref_box.y + 0.5f * pit->second.ref_box.height);
                            }
                            std::vector<Keypoint> kps = pit->second.kps;
                            for (auto& kp : kps) {
                                kp.x = std::clamp(kp.x + shift_x, 0.0f, static_cast<float>(left_vis.cols - 1));
                                kp.y = std::clamp(kp.y + shift_y, 0.0f, static_cast<float>(left_vis.rows - 1));
                            }
                            // Require confident human torso structure (torso/shoulder >= 0.50,
                            // >= 4 body joints including shoulder + hip/both shoulders)
                            // so hanging clothes or furniture NEVER get skeleton lines.
                            // For legs (knees/ankles 13..16), allow >= 0.35 ONLY when
                            // hips are strongly confirmed (>= 0.55) AND the joint stays
                            // inside the padded person box (prevents stray lines).
                            constexpr float kTorsoConf = 0.50f;
                            constexpr float kLimbConf = 0.45f;
                            cv::Rect padded_box = d.box;
                            int pad_x = std::max(20, d.box.width / 6);
                            int pad_y = std::max(20, d.box.height / 6);
                            padded_box = cv::Rect(d.box.x - pad_x, d.box.y - pad_y,
                                                  d.box.width + 2 * pad_x, d.box.height + 2 * pad_y)
                                         & cv::Rect(0, 0, left_vis.cols, left_vis.rows);
                            auto in_person = [&](int idx) {
                                float x = kps[idx].x, y = kps[idx].y;
                                // Reject out-of-frame keypoints clamped to the image border
                                // (e.g. off-screen elbows/hips squashed onto y=719).
                                if (x <= 4.0f || x >= left_vis.cols - 5.0f ||
                                    y <= 4.0f || y >= left_vis.rows - 5.0f) return false;
                                return padded_box.contains(cv::Point(cvRound(x), cvRound(y)));
                            };
                            auto kp_ok = [&](int idx) {
                                if (!in_person(idx)) return false;
                                if (idx >= 7 && idx <= 10) {
                                    bool sh_strong = (kps[5].conf >= 0.50f || kps[6].conf >= 0.50f);
                                    return sh_strong ? (kps[idx].conf >= kLimbConf)
                                                     : (kps[idx].conf >= kTorsoConf);
                                }
                                if (idx >= 13 && idx <= 16) {
                                    bool hip_strong = (kps[11].conf >= 0.50f || kps[12].conf >= 0.50f);
                                    return hip_strong ? (kps[idx].conf >= kLimbConf)
                                                      : (kps[idx].conf >= kTorsoConf);
                                }
                                return kps[idx].conf >= kTorsoConf;
                            };
                            int valid_body_kps = 0;
                            for (size_t k = 5; k < 17; ++k) if (kp_ok(static_cast<int>(k))) ++valid_body_kps;
                            int valid_leg_kps = 0;
                            for (size_t k = 11; k < 17; ++k) if (kp_ok(static_cast<int>(k))) ++valid_leg_kps;
                            bool has_torso_anchor =
                                (kp_ok(5) || kp_ok(6)) &&
                                ((kp_ok(5) && kp_ok(6)) || kp_ok(11) || kp_ok(12));
                            // Support side-profile (only near-side shoulder + hip + 1 limb
                            // visible -> 3 body joints) as well as legs-only view, while
                            // still rejecting hanging clothes (0 shoulders, 0 hips, 0 legs).
                            bool has_leg_anchor =
                                (valid_leg_kps >= 3 && (kp_ok(11) || kp_ok(12)) && (kp_ok(13) || kp_ok(14))) ||
                                (kp_ok(13) && kp_ok(14) && (kp_ok(15) || kp_ok(16)));
                            if ((valid_body_kps >= 3 && has_torso_anchor) || has_leg_anchor) {
                                drew_skeleton = true;
                                auto kp_mid = [&](int a, int b, cv::Point2f& out) -> bool {
                                    if (kp_ok(a) && kp_ok(b)) {
                                        out = cv::Point2f(0.5f * (kps[a].x + kps[b].x), 0.5f * (kps[a].y + kps[b].y));
                                        return true;
                                    }
                                    if (kp_ok(a)) { out = cv::Point2f(kps[a].x, kps[a].y); return true; }
                                    if (kp_ok(b)) { out = cv::Point2f(kps[b].x, kps[b].y); return true; }
                                    return false;
                                };
                                cv::Point2f sh, hp, kn, an, hd;
                                bool has_sh = kp_mid(5, 6, sh);
                                bool has_hp = kp_mid(11, 12, hp);

                                // 1. Clean neck stick ONLY (no head circle, no face/glasses lines)
                                if (has_sh && kp_ok(0)) {
                                    // Stop at neck/chin (~45% from shoulder-mid toward nose) so nothing covers the face
                                    cv::Point2f neck_top(sh.x + 0.45f * (kps[0].x - sh.x),
                                                         sh.y + 0.45f * (kps[0].y - sh.y));
                                    cv::line(left_vis, cv::Point(cvRound(sh.x), cvRound(sh.y)),
                                             cv::Point(cvRound(neck_top.x), cvRound(neck_top.y)),
                                             cv::Scalar(0, 200, 255), 3, cv::LINE_AA);
                                }

                                // 2. Spine (shoulder-mid -> hip-mid) for crisp stick-figure torso
                                if (has_sh && has_hp) {
                                    cv::line(left_vis, cv::Point(cvRound(sh.x), cvRound(sh.y)),
                                             cv::Point(cvRound(hp.x), cvRound(hp.y)),
                                             cv::Scalar(0, 200, 255), 3, cv::LINE_AA);
                                    float dx = std::abs(sh.x - hp.x);
                                    float dy = hp.y - sh.y;
                                    float ang = std::atan2(dx, dy) * 57.2958f;
                                    bool wrist_low = false;
                                    if (kp_ok(9) || kp_ok(10)) {
                                        float wy = std::max(kp_ok(9) ? kps[9].y : 0.0f, kp_ok(10) ? kps[10].y : 0.0f);
                                        if (wy >= hp.y - 25.0f && wy >= sh.y + 20.0f) wrist_low = true;
                                    }
                                    if (ang >= 55.0f) {
                                        pose_tag = wrist_low ? "PLANK/YOGA" : "LYING";
                                    } else if (ang >= 35.0f) {
                                        pose_tag = "BEND";
                                    } else if (kp_mid(13, 14, kn) && kp_mid(15, 16, an)) {
                                        cv::Point2f v1 = hp - kn, v2 = an - kn;
                                        float denom = std::max(1e-3f, static_cast<float>(cv::norm(v1) * cv::norm(v2)));
                                        float knee_deg = std::acos(std::clamp((v1.x * v2.x + v1.y * v2.y) / denom, -1.0f, 1.0f)) * 57.2958f;
                                        pose_tag = (knee_deg < 125.0f) ? "SIT/SQUAT" : "STAND";
                                    } else {
                                        pose_tag = "STAND";
                                    }
                                } else if (has_sh && kp_ok(5) && kp_ok(6)) {
                                    // Desk/upper-body view (hips below frame): extend short torso spine downward
                                    float sh_w = static_cast<float>(cv::norm(cv::Point2f(kps[5].x - kps[6].x, kps[5].y - kps[6].y)));
                                    int torso_end_y = std::min(left_vis.rows - 1, cvRound(sh.y + 0.85f * sh_w));
                                    cv::line(left_vis, cv::Point(cvRound(sh.x), cvRound(sh.y)),
                                             cv::Point(cvRound(sh.x), torso_end_y),
                                             cv::Scalar(0, 200, 255), 3, cv::LINE_AA);
                                }

                                // 3. Body & limb bones ONLY (shoulders, hips, arms, legs — NO face lines)
                                static const int kBodyBones[][2] = {
                                    {5,6},{11,12},                         // shoulder bar & hip bar
                                    {5,7},{7,9},{6,8},{8,10},              // arms
                                    {11,13},{13,15},{12,14},{14,16}        // legs
                                };
                                const float max_bone_len = std::max(80.0f, 0.95f * static_cast<float>(std::max(d.box.width, d.box.height)));
                                for (size_t bi = 0; bi < 10; ++bi) {
                                    int ia = kBodyBones[bi][0], ib = kBodyBones[bi][1];
                                    if (!kp_ok(ia) || !kp_ok(ib)) continue;
                                    const auto& a = kps[ia];
                                    const auto& b = kps[ib];
                                    float blen = static_cast<float>(cv::norm(cv::Point2f(a.x - b.x, a.y - b.y)));
                                    if (blen > max_bone_len) continue;
                                    cv::Scalar bc = (bi < 2) ? cv::Scalar(0, 200, 255) :
                                                    (bi < 6) ? cv::Scalar(80, 255, 120) :
                                                               cv::Scalar(255, 110, 220);
                                    int thick = (bi < 2) ? 3 : 2;
                                    cv::line(left_vis, cv::Point(cvRound(a.x), cvRound(a.y)),
                                             cv::Point(cvRound(b.x), cvRound(b.y)), bc, thick, cv::LINE_AA);
                                }
                                // 4. Joint dots ONLY on validated body & limbs (indices 5..16)
                                for (size_t k = 5; k < 17; ++k) {
                                    if (!kp_ok(static_cast<int>(k))) continue;
                                    cv::Point pt(cvRound(kps[k].x), cvRound(kps[k].y));
                                    cv::circle(left_vis, pt, 5, cv::Scalar(20, 20, 20), -1, cv::LINE_AA);
                                    cv::circle(left_vis, pt, 3, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
                                }
                            }
                        }
                    }
                    if (!drew_skeleton) {
                        // Never draw messy zig-zag trail lines when pose engine is active,
                        // and hide low-confidence false-positive person boxes (e.g. clothes).
                        if (!trt_pose.is_loaded()) {
                            for (size_t i=1;i<track.trail.size();++i)
                                cv::line(left_vis,track.trail[i-1],track.trail[i],c,2,cv::LINE_AA);
                            cv::rectangle(left_vis, d.box, c, 2);
                        } else if (d.label != "person") {
                            cv::rectangle(left_vis, d.box, c, 2);
                        } else if (d.confidence >= 0.65f) {
                            cv::rectangle(left_vis, d.box, cv::Scalar(140, 140, 140), 1);
                        }
                    }
                    std::ostringstream lbl;
                    lbl << "#" << d.track_id << " " << cvRound(cv::norm(track.velocity)) << "px/s " << d.label;
                    if (!pose_tag.empty()) lbl << "[" << pose_tag << "]";
                    lbl << " " << std::fixed << std::setprecision(2) << d.confidence;
                    int ty = std::max(18, d.box.y - 6);
                    int width=cv::getTextSize(lbl.str(),cv::FONT_HERSHEY_SIMPLEX,.55,2,nullptr).width;
                    int tx=std::clamp(d.box.x,0,std::max(0,left_vis.cols-width-2));
                    cv::putText(left_vis, lbl.str(), cv::Point(tx, ty),
                                cv::FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv::LINE_AA);
                }
                if (trigger_active && cfg.export_triggers) {
                    cv::putText(left_vis, "TRIGGERED -> VLM GATE", cv::Point(12, 28),
                                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(50, 60, 255), 2, cv::LINE_AA);
                }
                if (cfg.side_by_side) {
                    cv::hconcat(left_vis, event_bgr, combined);
                } else {
                    combined = event_bgr;
                }
                server->submit_tier(TIER_LIVE, combined, polarity, cap_meta,
                                    cap_source_seq, cfg.side_by_side, polarity.cols,
                                    polarity.rows, cfg.async_preview);
            }
        }
        if (server && use_synth) {
            std::this_thread::sleep_until(now + std::chrono::microseconds(1000000/std::max(1,cfg.fps)));
        }

        auto frame_t1 = std::chrono::steady_clock::now();
        double frame_total_ms = std::chrono::duration<double, std::milli>(frame_t1 - frame_t0).count();
        double wall_ts_ms = std::chrono::duration<double, std::milli>(frame_t1 - t_start).count();

        if (trace_out.is_open()) {
            uint64_t p_pub = server ? server->preview_published() : 0;
            uint64_t p_ovw = server ? server->preview_overwrites() : 0;
            trace_out << total_frames << ","
                      << std::defaultfloat << std::setprecision(17) << ts_ms << ","
                      << std::fixed
                      << st.candidate_events << "," << st.candidate_on << "," << st.candidate_off << ","
                      << st.raw_events << "," << st.filtered_events << ","
                      << st.on_events << "," << st.off_events << ","
                      << std::setprecision(4) << activity_pct << ","
                      << std::setprecision(4) << event_ms << ","
                      << det_action << ","
                      << std::setprecision(4) << dtim.total_ms << ","
                      << dtim.preprocess_ms << "," << dtim.infer_ms << "," << dtim.postprocess_ms << ","
                      << track_ms << "," << frame_total_ms << ","
                      << last_dets.size() << "," << (frame_triggered ? 1 : 0) << ","
                      << std::setprecision(2) << eff_baf_window << "," << baf_mode << "," << baf_ksize << ","
                      << std::setprecision(3) << wall_ts_ms << ","
                      << loop_count << "," << (is_loop_boundary ? 1 : 0) << ","
                      << p_pub << "," << p_ovw << "," << trigger_overwrites << "," << decode_fails << "," << frame_roi_infers << ","
                      << frame_hi_infer << "," << std::setprecision(4) << frame_hi_ms << "\n";
        }
        if (pace_out.is_open()) {
            const double pace_proc_end_ms = std::chrono::duration<double, std::milli>(frame_t1 - t_start).count();
            pace_out << total_frames << "," << std::fixed << std::setprecision(4)
                     << pace_target_ms << "," << pace_wake_ms << "," << pace_read_ms << ","
                     << pace_proc_start_ms << "," << pace_proc_end_ms << "," << pace_proc_end_ms << ","
                     << event_ms << "," << (is_loop_boundary ? 1 : 0) << "\n";
        }
        if (dets_out.is_open()) {
            for (const auto& d : last_dets) {
                int is_pred = d.is_predicted ? 1 : 0;
                int is_cached = (!is_new_infer && !d.is_predicted) ? 1 : 0;
                dets_out << total_frames << "," << std::fixed << std::setprecision(3) << ts_ms << ","
                         << d.track_id << "," << d.class_id << ","
                         << d.label << "," << std::setprecision(4) << d.confidence << ","
                         << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height << ","
                         << (is_new_infer ? 1 : 0) << "," << is_pred << "," << is_cached << "\n";
            }
        }

        if (use_img_dir && cfg.pace == "source" && cfg.source_fps > 0.0) {
            const double period_us = 1000000.0 / cfg.source_fps;
            if (cfg.pace_mode == "relative") {
                auto target_time = std::chrono::steady_clock::now() + std::chrono::microseconds(
                    static_cast<int64_t>(std::llround(period_us)));
                std::this_thread::sleep_until(target_time);
            } else {
                const double lead_us = cfg.pace_lead_ms * 1000.0;
                auto target_time = t_start + std::chrono::microseconds(
                    static_cast<int64_t>(std::llround(static_cast<double>(total_frames) * period_us - lead_us)));
                std::this_thread::sleep_until(target_time);
            }
        }

        if (cfg.benchmark_frames > 0 &&
            static_cast<int>(total_frames) >= cfg.benchmark_frames) {
            break;
        }
        if (cfg.max_frames > 0 &&
            static_cast<int>(total_frames) >= cfg.max_frames) {
            break;
        }

        if (std::chrono::duration<double>(now - t_last_log).count() >= 2.0) {
            std::cout << std::fixed << std::setprecision(1)
                      << "[STATS][" << active_backend << "] FPS=" << avg_fps
                      << " | act=" << std::setprecision(2) << activity_pct << "%"
                      << " | baf_ev=" << st.filtered_events
                      << " (ON=" << st.on_events << ", OFF=" << st.off_events << ")\n";
            t_last_log = now;
        }
    }

    if (server) server->stop();
    auto t_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    if (elapsed > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "[SUMMARY][" << active_backend << "] Frames=" << total_frames
                  << " | Elapsed=" << elapsed << "s"
                  << " | AvgFPS=" << (total_frames / elapsed)
                  << " | AvgEvents/s=" << (total_filtered / elapsed / 1e6) << " MEv/s"
                  << " (raw=" << (total_raw / elapsed / 1e6) << " MEv/s)\n";
    }
    return 0;
}
