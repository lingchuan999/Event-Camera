// Phase 5.1-A4-R1: unit test for the bounded in-memory object candidate IPC.
// Builds without OpenCV: g++ -O2 -std=c++17 -pthread -Isrc tests/test_object_ipc.cpp
#include "object_ipc.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static bool abstract_connect(int& fd, const std::string& name) {
    fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    addr.sun_path[0] = '\0';
    std::memcpy(addr.sun_path + 1, name.data(), name.size());
    const socklen_t len = static_cast<socklen_t>(
        offsetof(struct sockaddr_un, sun_path) + 1 + name.size());
    return ::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), len) == 0;
}

static bool read_exact(int fd, void* buf, size_t len) {
    char* p = static_cast<char*>(buf);
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::recv(fd, p + off, len - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

static bool read_frame(int fd, std::string& out) {
    uint32_t n = 0;
    if (!read_exact(fd, &n, 4)) return false;
    n = ntohl(n);
    if (n > ObjectCandidateSink::kMaxPayload) return false;
    out.resize(n);
    return read_exact(fd, &out[0], n);
}

int main() {
    const std::string name = "ectest-ipc-" + std::to_string(::getpid());
    ObjectCandidateSink sink;
    assert(!sink.connected());
    assert(sink.open(name));
    assert(sink.is_open());
    // Abstract socket: no filesystem entry appears anywhere.
    struct stat st{};
    assert(::stat(("/" + name).c_str(), &st) != 0);
    assert(::stat(("./" + name).c_str(), &st) != 0);

    // No consumer: rows are dropped without blocking.
    assert(!sink.send_row("{\"candidates\":[]}"));
    assert(sink.dropped_total() >= 1);

    // Consumer receives complete length-prefixed frames in order.
    int fd = -1;
    assert(abstract_connect(fd, name));
    assert(sink.poll_accept());
    assert(sink.connected());
    const std::string p1 = "{\"row\":1,\"candidates\":[]}";
    const std::string p2 = "{\"row\":2,\"candidates\":[{\"source\":\"hand_motion\"}]}";
    assert(sink.send_row(p1));
    assert(sink.send_row(p2));
    std::string got;
    assert(read_frame(fd, got) && got == p1);
    assert(read_frame(fd, got) && got == p2);
    assert(sink.sent() == 2);

    // Oversize payload is rejected, never buffered.
    std::string huge(ObjectCandidateSink::kMaxPayload + 1, 'x');
    const uint64_t os_before = sink.dropped_oversize();
    assert(!sink.send_row(huge));
    assert(sink.dropped_oversize() == os_before + 1);

    // Peer disconnect: send fails, next row after reconnect works.
    ::close(fd);
    fd = -1;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    // A send on the closed peer is dropped and closes the client.
    bool closed = false;
    for (int i = 0; i < 5 && !closed; ++i) {
        if (!sink.send_row(p1)) closed = true;
    }
    assert(closed);
    assert(!sink.connected());
    int fd2 = -1;
    assert(abstract_connect(fd2, name));
    assert(sink.poll_accept());
    assert(sink.send_row(p2));
    assert(read_frame(fd2, got) && got == p2);

    // Slow consumer: do not read; large rows fill the socket buffer and the
    // sink drops + closes instead of buffering without bound.
    const std::string big(200 * 1024, 'y');
    bool dropped = false;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 64 && !dropped; ++i) {
        if (!sink.send_row(big)) dropped = true;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    assert(dropped);
    assert(ms < 2000);
    assert(sink.dropped_slow() + sink.dropped_disconnected() >= 1);
    ::close(fd2);

    // Closing the sink releases the abstract name.
    sink.close();
    int fd3 = -1;
    assert(!abstract_connect(fd3, name));
    if (fd3 >= 0) ::close(fd3);
    // Still no filesystem artifacts.
    assert(::stat(("/" + name).c_str(), &st) != 0);

    std::printf("test_object_ipc OK (sent=%llu, dropped=%llu, slow=%llu)\n",
                static_cast<unsigned long long>(sink.sent()),
                static_cast<unsigned long long>(sink.dropped_total()),
                static_cast<unsigned long long>(sink.dropped_slow()));
    return 0;
}
