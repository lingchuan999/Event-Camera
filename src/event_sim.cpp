// EventCamera: Real-time DVS Event Simulator, BAF Denoiser & MJPEG Streamer
// Supports:
//   - Synthetic high-speed scene (--source synth) for testing without hardware
//   - Live USB/UVC high-FPS camera (--source 0, e.g. OV9281 120fps)
//   - Offline video file (--source path/to/video.mp4)

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running = false;
}

struct Config {
    std::string source = "synth";
    int width = 640;
    int height = 400;
    int fps = 120;
    float threshold_pos = 0.20f;   // Log-intensity contrast threshold C+
    float threshold_neg = 0.20f;   // Log-intensity contrast threshold C-
    double baf_window_ms = 25.0;   // Background Activity Filter correlation window
    double refractory_ms = 2.0;    // Per-pixel refractory period
    bool enable_baf = true;
    int port = 8080;
    int tcp_port = 9000;           // Port for --source tcp
    int benchmark_frames = 0;      // >0: run N frames headlessly and exit
    bool side_by_side = true;
};

// Length-prefixed JPEG-over-TCP receiver (for streaming from laptop /dev/video0)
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

    bool read_gray(cv::Mat& gray) {
        while (g_running) {
            if (client_fd_ < 0) {
                std::cout << "[INFO] Waiting for TCP camera sender on port " << port_ << "...\n";
                sockaddr_in cli{};
                socklen_t len = sizeof(cli);
                client_fd_ = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
                if (client_fd_ < 0) {
                    if (!g_running) return false;
                    continue;
                }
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
            gray = cv::imdecode(buf_, cv::IMREAD_GRAYSCALE);
            if (!gray.empty()) return true;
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

struct EventStats {
    uint64_t raw_events = 0;
    uint64_t filtered_events = 0;
    uint64_t on_events = 0;
    uint64_t off_events = 0;
};

// Lightweight thread-safe MJPEG HTTP streamer (single/multi-client)
class MjpegServer {
public:
    explicit MjpegServer(int port) : port_(port) {}
    ~MjpegServer() { stop(); }

    bool start() {
        server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd_ < 0) return false;

        int opt = 1;
        setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port_));

        if (::bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(server_fd_);
            server_fd_ = -1;
            return false;
        }
        if (::listen(server_fd_, 8) < 0) {
            ::close(server_fd_);
            server_fd_ = -1;
            return false;
        }

        running_ = true;
        accept_thread_ = std::thread(&MjpegServer::accept_loop, this);
        return true;
    }

    void stop() {
        running_ = false;
        if (server_fd_ >= 0) {
            ::shutdown(server_fd_, SHUT_RDWR);
            ::close(server_fd_);
            server_fd_ = -1;
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
    }

    void update_frame(const cv::Mat& bgr) {
        std::vector<uchar> buf;
        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 80};
        if (cv::imencode(".jpg", bgr, buf, params)) {
            std::lock_guard<std::mutex> lk(mu_);
            latest_jpeg_.swap(buf);
            ++frame_seq_;
        }
    }

private:
    void accept_loop() {
        while (running_ && g_running) {
            sockaddr_in cli{};
            socklen_t len = sizeof(cli);
            int fd = ::accept(server_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
            if (fd < 0) continue;
            std::thread(&MjpegServer::serve_client, this, fd).detach();
        }
    }

    void serve_client(int fd) {
        char req[1024];
        ssize_t n = ::recv(fd, req, sizeof(req) - 1, 0);
        if (n <= 0) {
            ::close(fd);
            return;
        }
        req[n] = '\0';
        std::string req_str(req);

        if (req_str.rfind("GET /stream", 0) != 0) {
            const std::string html =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/html; charset=utf-8\r\n"
                "Connection: close\r\n\r\n"
                "<!doctype html><html><head><title>EventCamera Live</title>"
                "<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:20px;}"
                "img{max-width:95vw;border:1px solid #444;border-radius:6px;}</style></head>"
                "<body><h2>Jetson Orin Nano — EventCamera Live Stream</h2>"
                "<p>Left: Grayscale Input | Right: DVS Event Frame (Blue=ON, Red=OFF)</p>"
                "<img src=\"/stream\" /></body></html>";
            (void)::send(fd, html.data(), html.size(), MSG_NOSIGNAL);
            ::close(fd);
            return;
        }

        const std::string header =
            "HTTP/1.1 200 OK\r\n"
            "Cache-Control: no-cache\r\n"
            "Pragma: no-cache\r\n"
            "Connection: close\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        if (::send(fd, header.data(), header.size(), MSG_NOSIGNAL) <= 0) {
            ::close(fd);
            return;
        }

        uint64_t last_seq = 0;
        while (running_ && g_running) {
            std::vector<uchar> jpg;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (frame_seq_ == last_seq || latest_jpeg_.empty()) {
                    // Wait briefly for next frame
                } else {
                    jpg = latest_jpeg_;
                    last_seq = frame_seq_;
                }
            }
            if (jpg.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            std::ostringstream part;
            part << "--frame\r\n"
                 << "Content-Type: image/jpeg\r\n"
                 << "Content-Length: " << jpg.size() << "\r\n\r\n";
            std::string p = part.str();
            if (::send(fd, p.data(), p.size(), MSG_NOSIGNAL) <= 0) break;
            if (::send(fd, jpg.data(), jpg.size(), MSG_NOSIGNAL) <= 0) break;
            if (::send(fd, "\r\n", 2, MSG_NOSIGNAL) <= 0) break;
        }
        ::close(fd);
    }

    int port_;
    int server_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    std::mutex mu_;
    std::vector<uchar> latest_jpeg_;
    uint64_t frame_seq_ = 0;
};

// DVS Logarithmic Frame-Difference Simulator + Background Activity Filter (BAF)
class EventSimulator {
public:
    EventSimulator(int width, int height, const Config& cfg)
        : w_(width), h_(height), cfg_(cfg) {
        ref_log_ = cv::Mat::zeros(h_, w_, CV_32F);
        last_ts_ = cv::Mat::zeros(h_, w_, CV_64F);
        last_event_ts_ = cv::Mat::zeros(h_, w_, CV_64F);
        log_lut_.resize(256);
        for (int i = 0; i < 256; ++i) {
            // Standard DVS log-intensity mapping with small floor to avoid log(0)
            log_lut_[i] = std::log(static_cast<float>(i) + 1.0f);
        }
    }

    EventStats process(const cv::Mat& gray, double ts_ms, cv::Mat& event_bgr) {
        EventStats st{};
        event_bgr.create(h_, w_, CV_8UC3);
        event_bgr.setTo(cv::Scalar(18, 18, 18));  // Dark neutral background

        if (!initialized_) {
            for (int y = 0; y < h_; ++y) {
                const uint8_t* src = gray.ptr<uint8_t>(y);
                float* ref = ref_log_.ptr<float>(y);
                for (int x = 0; x < w_; ++x) {
                    ref[x] = log_lut_[src[x]];
                }
            }
            initialized_ = true;
            return st;
        }

        const float c_pos = cfg_.threshold_pos;
        const float c_neg = cfg_.threshold_neg;
        const double baf_win = cfg_.baf_window_ms;
        const double refrac = cfg_.refractory_ms;
        const bool use_baf = cfg_.enable_baf;

        for (int y = 1; y < h_ - 1; ++y) {
            const uint8_t* src = gray.ptr<uint8_t>(y);
            float* ref = ref_log_.ptr<float>(y);
            double* ts_prev_row = last_ts_.ptr<double>(y - 1);
            double* ts_curr_row = last_ts_.ptr<double>(y);
            double* ts_next_row = last_ts_.ptr<double>(y + 1);
            double* ev_ts_row = last_event_ts_.ptr<double>(y);
            cv::Vec3b* out = event_bgr.ptr<cv::Vec3b>(y);

            for (int x = 1; x < w_ - 1; ++x) {
                const float cur_log = log_lut_[src[x]];
                const float diff = cur_log - ref[x];

                int8_t polarity = 0;
                if (diff >= c_pos) {
                    polarity = 1;
                } else if (diff <= -c_neg) {
                    polarity = -1;
                } else {
                    continue;
                }

                // Refractory period check
                if (ts_ms - ev_ts_row[x] < refrac) {
                    continue;
                }

                ++st.raw_events;

                // Update reference log intensity like DVS reset
                ref[x] = cur_log;

                // Background Activity Filter (8-neighbor spatio-temporal correlation)
                bool supported = true;
                if (use_baf) {
                    supported =
                        (ts_ms - ts_prev_row[x - 1] <= baf_win) ||
                        (ts_ms - ts_prev_row[x]     <= baf_win) ||
                        (ts_ms - ts_prev_row[x + 1] <= baf_win) ||
                        (ts_ms - ts_curr_row[x - 1] <= baf_win) ||
                        (ts_ms - ts_curr_row[x + 1] <= baf_win) ||
                        (ts_ms - ts_next_row[x - 1] <= baf_win) ||
                        (ts_ms - ts_next_row[x]     <= baf_win) ||
                        (ts_ms - ts_next_row[x + 1] <= baf_win);
                }

                // Record activity timestamp for future neighbor support
                ts_curr_row[x] = ts_ms;

                if (!supported) {
                    continue;
                }

                ev_ts_row[x] = ts_ms;
                ++st.filtered_events;
                if (polarity > 0) {
                    ++st.on_events;
                    out[x] = cv::Vec3b(255, 170, 40);  // BGR: bright cyan/blue for ON
                } else {
                    ++st.off_events;
                    out[x] = cv::Vec3b(60, 70, 255);   // BGR: bright red for OFF
                }
            }
        }
        return st;
    }

private:
    int w_, h_;
    Config cfg_;
    bool initialized_ = false;
    cv::Mat ref_log_;
    cv::Mat last_ts_;
    cv::Mat last_event_ts_;
    std::vector<float> log_lut_;
};

// Synthetic high-speed scene generator for camera-less testing
void render_synthetic_frame(cv::Mat& gray, int frame_idx) {
    gray.setTo(cv::Scalar(30));
    const int w = gray.cols;
    const int h = gray.rows;
    const double t = frame_idx * 0.04;

    // Fast orbiting bright disc
    int cx1 = static_cast<int>(w * 0.5 + std::cos(t * 2.2) * w * 0.30);
    int cy1 = static_cast<int>(h * 0.5 + std::sin(t * 2.2) * h * 0.30);
    cv::circle(gray, cv::Point(cx1, cy1), 28, cv::Scalar(235), -1, cv::LINE_AA);

    // Rotating high-contrast bar
    double angle = t * 3.0;
    cv::Point p1(static_cast<int>(w * 0.5 - std::cos(angle) * 110),
                 static_cast<int>(h * 0.5 - std::sin(angle) * 110));
    cv::Point p2(static_cast<int>(w * 0.5 + std::cos(angle) * 110),
                 static_cast<int>(h * 0.5 + std::sin(angle) * 110));
    cv::line(gray, p1, p2, cv::Scalar(210), 10, cv::LINE_AA);

    // Sweeping vertical edge
    int rx = (frame_idx * 7) % (w - 40);
    cv::rectangle(gray, cv::Rect(rx, 25, 36, 55), cv::Scalar(180), -1);
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --source <synth|tcp|0|/dev/video0|video.mp4>  Input source (default: synth)\n"
        << "  --tcp-port <int>    TCP receiver port when --source tcp (default: 9000)\n"
        << "  --width <int>       Frame width (default: 640)\n"
        << "  --height <int>      Frame height (default: 400)\n"
        << "  --fps <int>         Target capture FPS (default: 120)\n"
        << "  --threshold <float> Contrast threshold C (default: 0.20)\n"
        << "  --no-baf            Disable Background Activity Filter\n"
        << "  --port <int>        MJPEG HTTP stream port, 0 to disable (default: 8080)\n"
        << "  --benchmark <N>     Run N frames headlessly and print throughput\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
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
        else if (a == "--width") cfg.width = std::stoi(next_val(a));
        else if (a == "--height") cfg.height = std::stoi(next_val(a));
        else if (a == "--fps") cfg.fps = std::stoi(next_val(a));
        else if (a == "--threshold") {
            float c = std::stof(next_val(a));
            cfg.threshold_pos = c;
            cfg.threshold_neg = c;
        } else if (a == "--no-baf") cfg.enable_baf = false;
        else if (a == "--port") cfg.port = std::stoi(next_val(a));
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
    if (!parse_args(argc, argv, cfg)) return 0;

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    cv::VideoCapture cap;
    std::unique_ptr<TcpJpegReceiver> tcp_rx;
    bool use_synth = (cfg.source == "synth");
    bool use_tcp = (cfg.source == "tcp");

    if (use_tcp) {
        tcp_rx = std::make_unique<TcpJpegReceiver>(cfg.tcp_port);
        if (!tcp_rx->start()) {
            std::cerr << "[ERROR] Failed to bind TCP receiver port " << cfg.tcp_port << "\n";
            return 1;
        }
        std::cout << "[INFO] Listening for laptop camera JPEG stream on TCP port "
                  << cfg.tcp_port << "\n";
    } else if (!use_synth) {
        bool is_index = !cfg.source.empty() &&
                        std::all_of(cfg.source.begin(), cfg.source.end(), ::isdigit);
        if (is_index) {
            cap.open(std::stoi(cfg.source), cv::CAP_V4L2);
        } else {
            cap.open(cfg.source);
        }
        if (!cap.isOpened()) {
            std::cerr << "[ERROR] Failed to open source: " << cfg.source << "\n";
            return 1;
        }
        if (is_index || cfg.source.rfind("/dev/video", 0) == 0) {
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
        std::cout << "[INFO] Using synthetic high-speed scene ("
                  << cfg.width << "x" << cfg.height << ")\n";
    }

    std::unique_ptr<MjpegServer> server;
    if (cfg.port > 0 && cfg.benchmark_frames == 0) {
        server = std::make_unique<MjpegServer>(cfg.port);
        if (server->start()) {
            std::cout << "[INFO] Live stream available at http://192.168.55.1:"
                      << cfg.port << "/\n";
        } else {
            std::cerr << "[WARN] Failed to bind HTTP port " << cfg.port << "\n";
            server.reset();
        }
    }

    std::unique_ptr<EventSimulator> sim;
    cv::Mat raw, gray(cfg.height, cfg.width, CV_8UC1), event_bgr, combined;

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_log = t_start;
    uint64_t total_frames = 0;
    uint64_t total_filtered = 0;
    uint64_t total_raw = 0;

    while (g_running) {
        if (use_synth) {
            render_synthetic_frame(gray, static_cast<int>(total_frames));
        } else if (use_tcp) {
            if (!tcp_rx->read_gray(gray)) break;
        } else {
            if (!cap.read(raw) || raw.empty()) {
                if (cfg.benchmark_frames > 0) break;
                cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                continue;
            }
            if (raw.channels() == 3) {
                cv::cvtColor(raw, gray, cv::COLOR_BGR2GRAY);
            } else {
                gray = raw;
            }
        }

        if (!sim || gray.cols != cfg.width || gray.rows != cfg.height) {
            cfg.width = gray.cols;
            cfg.height = gray.rows;
            sim = std::make_unique<EventSimulator>(cfg.width, cfg.height, cfg);
            std::cout << "[INFO] Initialized EventSimulator for "
                      << cfg.width << "x" << cfg.height << "\n";
        }

        auto now = std::chrono::steady_clock::now();
        double ts_ms = std::chrono::duration<double, std::milli>(now - t_start).count();

        EventStats st = sim->process(gray, ts_ms, event_bgr);
        ++total_frames;
        total_raw += st.raw_events;
        total_filtered += st.filtered_events;

        if (server) {
            if (cfg.side_by_side) {
                cv::Mat gray_bgr;
                cv::cvtColor(gray, gray_bgr, cv::COLOR_GRAY2BGR);
                cv::hconcat(gray_bgr, event_bgr, combined);
            } else {
                combined = event_bgr;
            }
            server->update_frame(combined);
            if (use_synth) {
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
            }
        }

        if (cfg.benchmark_frames > 0 &&
            static_cast<int>(total_frames) >= cfg.benchmark_frames) {
            break;
        }

        double log_dt = std::chrono::duration<double>(now - t_last_log).count();
        if (log_dt >= 2.0) {
            double total_dt = std::chrono::duration<double>(now - t_start).count();
            std::cout << std::fixed << std::setprecision(1)
                      << "[STATS] FPS=" << (total_frames / total_dt)
                      << " | raw_ev=" << st.raw_events
                      << " | baf_ev=" << st.filtered_events
                      << " (ON=" << st.on_events << ", OFF=" << st.off_events << ")\n";
            t_last_log = now;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    if (elapsed > 0.0) {
        std::cout << std::fixed << std::setprecision(2)
                  << "[SUMMARY] Frames=" << total_frames
                  << " | Elapsed=" << elapsed << "s"
                  << " | AvgFPS=" << (total_frames / elapsed)
                  << " | AvgEvents/s=" << (total_filtered / elapsed / 1e6) << " MEv/s"
                  << " (raw=" << (total_raw / elapsed / 1e6) << " MEv/s)\n";
    }
    return 0;
}
