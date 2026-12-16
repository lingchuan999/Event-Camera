// Zero-dependency Linux V4L2 MJPG camera capture + TCP frame sender
// Captures hardware MJPG from /dev/video0 and streams length-prefixed frames
// to Jetson event_sim (--source tcp) over USB Ethernet (192.168.55.1:9000).

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running = false;
}

int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

bool send_all(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

struct MmapBuf {
    void* start = nullptr;
    size_t length = 0;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --device </dev/video0>  V4L2 camera device (default: /dev/video0)\n"
        << "  --host <ip>             Jetson IP (default: 192.168.55.1)\n"
        << "  --port <int>            Jetson TCP receiver port (default: 9000)\n"
        << "  --width <int>           Capture width (default: 640)\n"
        << "  --height <int>          Capture height (default: 480)\n"
        << "  --fps <int>             Capture FPS (default: 30)\n"
        << "  --probe                 Measure V4L2 MJPG only, without TCP (default 1200 frames)\n"
        << "  --max-frames <int>      Stop after N frames, 0=unlimited (default: 0)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string device = "/dev/video0";
    std::string host = "192.168.55.1";
    int port = 9000;
    uint32_t width = 640;
    uint32_t height = 480;
    uint32_t fps = 30;
    uint64_t max_frames = 0;
    bool probe = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--device") device = next_val(a);
        else if (a == "--probe") probe = true;
        else if (a == "--host") host = next_val(a);
        else if (a == "--port") port = std::stoi(next_val(a));
        else if (a == "--width") width = static_cast<uint32_t>(std::stoul(next_val(a)));
        else if (a == "--height") height = static_cast<uint32_t>(std::stoul(next_val(a)));
        else if (a == "--fps") fps = static_cast<uint32_t>(std::stoul(next_val(a)));
        else if (a == "--max-frames") max_frames = std::stoull(next_val(a));
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (probe && !max_frames) max_frames=1200;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    int vfd = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (vfd < 0) {
        std::cerr << "[ERROR] Cannot open " << device << ": " << std::strerror(errno) << "\n";
        return 1;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = width;
    fmt.fmt.pix.height = height;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(vfd, VIDIOC_S_FMT, &fmt) < 0) {
        std::cerr << "[ERROR] VIDIOC_S_FMT (MJPG) failed: " << std::strerror(errno) << "\n";
        ::close(vfd);
        return 1;
    }

    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG ||
        (probe && (fmt.fmt.pix.width != width || fmt.fmt.pix.height != height))) {
        std::cerr << "[ERROR] Device did not accept the requested MJPG format\n";
        ::close(vfd);
        return 1;
    }
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = fps;
    (void)xioctl(vfd, VIDIOC_S_PARM, &parm);

    std::cout << "[INFO] Opened " << device << " MJPG "
              << fmt.fmt.pix.width << "x" << fmt.fmt.pix.height << "\n";

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(vfd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        std::cerr << "[ERROR] VIDIOC_REQBUFS failed\n";
        ::close(vfd);
        return 1;
    }

    std::vector<MmapBuf> buffers(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(vfd, VIDIOC_QUERYBUF, &buf) < 0) {
            std::cerr << "[ERROR] VIDIOC_QUERYBUF failed\n";
            return 1;
        }
        buffers[i].length = buf.length;
        buffers[i].start = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, vfd, buf.m.offset);
        if (buffers[i].start == MAP_FAILED) {
            std::cerr << "[ERROR] mmap failed\n";
            return 1;
        }
        if (xioctl(vfd, VIDIOC_QBUF, &buf) < 0) {
            std::cerr << "[ERROR] VIDIOC_QBUF failed\n";
            return 1;
        }
    }

    int sfd = -1;
    if (!probe) {
        // Connect to Jetson TCP receiver
        sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) {
            std::cerr << "[ERROR] socket() failed\n";
            return 1;
        }
        int one = 1;
        setsockopt(sfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
            std::cerr << "[ERROR] Invalid host IP: " << host << "\n";
            return 1;
        }
        if (::connect(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::cerr << "[ERROR] Cannot connect to " << host << ":" << port
                      << " (" << std::strerror(errno) << ")\n";
            if (sfd >= 0) ::close(sfd);
            ::close(vfd);
            return 1;
        }
        std::cout << "[INFO] Connected to Jetson at " << host << ":" << port << "\n";
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(vfd, VIDIOC_STREAMON, &type) < 0) {
        std::cerr << "[ERROR] VIDIOC_STREAMON failed\n";
        if (sfd >= 0) ::close(sfd);
        ::close(vfd);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto t_log = t0;
    uint64_t sent_frames = 0, gaps = 0, invalid = 0;
    uint32_t previous = 0;
    auto first = t0, last = t0;
    int timeouts = 0;

    while (g_running) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(vfd, &fds);
        timeval tv{1, 0};
        int r = ::select(vfd + 1, &fds, nullptr, nullptr, &tv);
        if (r < 0 && errno==EINTR) continue;
        if (r < 0 || (r==0 && ++timeouts>=5)) break;
        if (r==0) continue;
        timeouts=0;

        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        if (xioctl(vfd, VIDIOC_DQBUF, &buf) < 0) {
            if (errno == EAGAIN) continue;
            break;
        }

        bool ok = true;
        last=std::chrono::steady_clock::now();
        if (!sent_frames) first=last;
        else if (buf.sequence!=previous+1u) gaps+=uint32_t(buf.sequence-previous-1u);
        previous=buf.sequence;
        if (!buf.bytesused || (buf.flags & V4L2_BUF_FLAG_ERROR)) ++invalid;
        if (!probe && buf.bytesused > 0) {
            uint32_t net_len = htonl(buf.bytesused);
            ok = send_all(sfd, &net_len, sizeof(net_len)) &&
                 send_all(sfd, buffers[buf.index].start, buf.bytesused);
        }

        if (xioctl(vfd, VIDIOC_QBUF, &buf) < 0) {
            ok = false;
        }
        if (!ok) {
            std::cerr << "[WARN] Connection to Jetson closed\n";
            break;
        }

        ++sent_frames;
        if (max_frames > 0 && sent_frames >= max_frames) break;

        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - t_log).count() >= 2.0) {
            double dt = std::chrono::duration<double>(now - t0).count();
            std::cout << std::fixed << std::setprecision(1)
                      << "[SENDER] Frames=" << sent_frames
                      << " | AvgFPS=" << (sent_frames / dt) << "\n";
            t_log = now;
        }
    }

    (void)xioctl(vfd, VIDIOC_STREAMOFF, &type);
    for (auto& b : buffers) {
        if (b.start && b.start != MAP_FAILED) ::munmap(b.start, b.length);
    }
    if (sfd >= 0) ::close(sfd);
    ::close(vfd);
    if (probe) {
        double seconds=std::chrono::duration<double>(last-first).count();
        double measured=seconds>0 ? (sent_frames-1)/seconds : 0;
        std::cout << "[PROBE] Frames=" << sent_frames << " FPS=" << measured
                  << " SequenceGaps=" << gaps << " Invalid=" << invalid << "\n";
        return sent_frames==max_frames && !gaps && !invalid && measured>=fps*.98 ? 0 : 2;
    }
    std::cout << "[SENDER] Stopped after " << sent_frames << " frames.\n";
    return 0;
}
