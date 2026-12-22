#pragma once
// Phase 5.1-A4-R1: bounded, in-memory Unix-domain-socket IPC for held-object
// candidate rows. Nothing is written to the filesystem: the socket uses the
// Linux abstract namespace (leading NUL byte), so normal exit, crash, peer
// disconnect or --no-evidence cannot leave recoverable image data on disk.
//
// Framing: 4-byte big-endian length followed by one UTF-8 JSON row. The socket
// is non-blocking; a slow or disconnected consumer causes whole frames to be
// dropped (counted) and the client to be closed so memory stays bounded.

#include <arpa/inet.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

class ObjectCandidateSink {
public:
    static constexpr size_t kMaxPayload = 2 * 1024 * 1024;  // 2 MiB per row

    ObjectCandidateSink() = default;
    ~ObjectCandidateSink() { close(); }
    ObjectCandidateSink(const ObjectCandidateSink&) = delete;
    ObjectCandidateSink& operator=(const ObjectCandidateSink&) = delete;

    bool open(const std::string& name) {
        close();
        error_.clear();
        if (name.empty() || name.size() > 90) {
            error_ = "invalid ipc name";
            return false;
        }
        name_ = name;
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (listen_fd_ < 0) {
            error_ = std::string("socket: ") + std::strerror(errno);
            return false;
        }
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        // Abstract namespace: sun_path[0] == '\0', no directory entry is created.
        addr.sun_path[0] = '\0';
        std::memcpy(addr.sun_path + 1, name_.data(), name_.size());
        const socklen_t len = static_cast<socklen_t>(
            offsetof(struct sockaddr_un, sun_path) + 1 + name_.size());
        if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), len) != 0) {
            error_ = std::string("bind: ") + std::strerror(errno);
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        if (::listen(listen_fd_, 1) != 0) {
            error_ = std::string("listen: ") + std::strerror(errno);
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        ::fcntl(listen_fd_, F_SETFL, ::fcntl(listen_fd_, F_GETFL, 0) | O_NONBLOCK);
        return true;
    }

    bool is_open() const { return listen_fd_ >= 0; }
    const std::string& error() const { return error_; }
    const std::string& name() const { return name_; }

    // Accept at most one consumer, replacing a stale one.
    bool poll_accept() {
        if (listen_fd_ < 0) return client_fd_ >= 0;
        for (int i = 0; i < 4; ++i) {
            const int fd = ::accept4(listen_fd_, nullptr, nullptr,
                                     SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (fd < 0) break;
            if (client_fd_ >= 0) ::close(client_fd_);
            client_fd_ = fd;
            ++accepted_;
        }
        return client_fd_ >= 0;
    }

    bool connected() const { return client_fd_ >= 0; }

    // Send one complete row; never blocks. Returns false when the row was
    // dropped (no consumer, oversized, or slow consumer disconnected).
    bool send_row(const std::string& payload) {
        poll_accept();
        if (client_fd_ < 0) {
            ++dropped_no_client_;
            return false;
        }
        if (payload.empty() || payload.size() > kMaxPayload) {
            ++dropped_oversize_;
            return false;
        }
        std::string frame;
        frame.resize(4 + payload.size());
        const uint32_t n = htonl(static_cast<uint32_t>(payload.size()));
        std::memcpy(&frame[0], &n, 4);
        std::memcpy(&frame[4], payload.data(), payload.size());
        size_t off = 0;
        while (off < frame.size()) {
            const ssize_t w = ::send(client_fd_, frame.data() + off, frame.size() - off,
                                     MSG_NOSIGNAL | MSG_DONTWAIT);
            if (w > 0) {
                off += static_cast<size_t>(w);
                continue;
            }
            if (w < 0 && errno == EINTR) continue;
            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                // Consumer is not draining: drop the row and close the slow
                // client instead of buffering without bound.
                ++dropped_slow_;
                close_client();
                return false;
            }
            // EPIPE / ECONNRESET / other: peer went away.
            ++dropped_disconnected_;
            close_client();
            return false;
        }
        ++sent_;
        return true;
    }

    void close_client() {
        if (client_fd_ >= 0) {
            ::close(client_fd_);
            client_fd_ = -1;
        }
    }

    void close() {
        close_client();
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
    }

    uint64_t sent() const { return sent_; }
    uint64_t accepted() const { return accepted_; }
    uint64_t dropped_no_client() const { return dropped_no_client_; }
    uint64_t dropped_slow() const { return dropped_slow_; }
    uint64_t dropped_disconnected() const { return dropped_disconnected_; }
    uint64_t dropped_oversize() const { return dropped_oversize_; }
    uint64_t dropped_total() const {
        return dropped_no_client_ + dropped_slow_ + dropped_disconnected_ + dropped_oversize_;
    }

private:
    std::string name_;
    std::string error_;
    int listen_fd_ = -1;
    int client_fd_ = -1;
    uint64_t sent_ = 0;
    uint64_t accepted_ = 0;
    uint64_t dropped_no_client_ = 0;
    uint64_t dropped_slow_ = 0;
    uint64_t dropped_disconnected_ = 0;
    uint64_t dropped_oversize_ = 0;
};
