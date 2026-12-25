#pragma once

// the temporary file of llama_kv_tier: unbuffered, positioned, many requests in flight

#include "llama-kv-tier.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <malloc.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#endif

static constexpr size_t IO_ALIGN = 4096;

// page aligned host memory, for unbuffered file access
struct aligned_buf {
    uint8_t * data = nullptr;
    size_t    size = 0;

    aligned_buf() = default;
    aligned_buf(const aligned_buf &) = delete;
    aligned_buf & operator=(const aligned_buf &) = delete;
    ~aligned_buf() { reset(); }

    void reset() {
#ifdef _WIN32
        _aligned_free(data);
#else
        free(data);
#endif
        data = nullptr;
        size = 0;
    }

    void grow(size_t n) {
        if (n <= size) {
            return;
        }
        reset();
        n = GGML_PAD(n, IO_ALIGN);
#ifdef _WIN32
        data = (uint8_t *) _aligned_malloc(n, IO_ALIGN);
#else
        data = (uint8_t *) aligned_alloc(IO_ALIGN, n);
#endif
        if (data == nullptr) {
            throw std::runtime_error("kv tier: out of host memory");
        }
        size = n;
    }
};

// one temporary file with unbuffered, positioned access from a few threads. the file goes away with the process
struct llama_kv_tier::file_io {
    struct op {
        uint64_t  offs;
        uint8_t * buf;
        size_t    size;
        bool      write;
    };

    struct batch {
        std::vector<op> ops;
        size_t taken = 0;
        size_t done  = 0;
        std::vector<uint32_t> frames; // of a flush
    };

    static constexpr int    n_threads = 8;
    static constexpr size_t n_depth   = 32; // requests in flight per thread

    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<std::shared_ptr<batch>> queue;
    bool stop = false;

    std::shared_ptr<batch> flushing; // at most one write batch at a time

#ifdef _WIN32
    HANDLE fd = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif

    file_io(const std::string & dir, uint64_t size) {
        namespace fs = std::filesystem;
        const fs::path folder = fs::u8path(dir);
        fs::create_directories(folder);
        if (fs::space(folder).available < size) {
            throw std::runtime_error("kv tier: not enough free space in " + dir);
        }
        static std::atomic<uint32_t> n_files { 0 };
#ifdef _WIN32
        const fs::path path = folder / ("twarok-kv-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n_files++) + ".tmp");
        fd = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (fd == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("kv tier: cannot create a file in " + dir);
        }
        // sparse: a write far into the file does not fill the part before it with zeros
        OVERLAPPED ov = {};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        DWORD n = 0;
        const bool sparse = (DeviceIoControl(fd, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
            GetOverlappedResult(fd, &ov, &n, TRUE);
        CloseHandle(ov.hEvent);
        FILE_END_OF_FILE_INFO eof;
        eof.EndOfFile.QuadPart = (LONGLONG) size;
        if (!sparse || !SetFileInformationByHandle(fd, FileEndOfFileInfo, &eof, sizeof(eof))) {
            CloseHandle(fd);
            throw std::runtime_error("kv tier: the file system has no sparse files: " + dir);
        }
#else
        const std::string path = (folder / ("twarok-kv-" + std::to_string(getpid()) + "-" + std::to_string(n_files++) + ".tmp")).string();
        int flags = O_RDWR | O_CREAT | O_EXCL;
#ifdef O_DIRECT
        flags |= O_DIRECT;
#endif
        fd = open(path.c_str(), flags, 0600);
        if (fd == -1) {
            throw std::runtime_error("kv tier: cannot create a file in " + dir);
        }
        unlink(path.c_str());
        if (ftruncate(fd, (off_t) size) != 0) {
            close(fd);
            throw std::runtime_error("kv tier: cannot size the file in " + dir);
        }
#endif
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { work(); });
        }
    }

    ~file_io() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
#ifdef _WIN32
        CloseHandle(fd);
#else
        close(fd);
#endif
    }

    // the rest of a request from done on, a transfer can stop short
    bool run(const op & o, size_t done) const {
        while (done < o.size) {
#ifdef _WIN32
            struct event_holder { HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr); ~event_holder() { CloseHandle(h); } };
            thread_local event_holder event;
            OVERLAPPED ov = {};
            DWORD n = 0;
            if (!start(o, done, ov, event.h) || !GetOverlappedResult(fd, &ov, &n, TRUE) || n == 0) {
                return false;
            }
#else
            const ssize_t n = o.write ?
                pwrite(fd, o.buf + done, o.size - done, (off_t) (o.offs + done)) :
                pread (fd, o.buf + done, o.size - done, (off_t) (o.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            done += (size_t) n;
        }
        return true;
    }

#ifdef _WIN32
    bool start(const op & o, size_t done, OVERLAPPED & ov, HANDLE event) const {
        ov = {};
        ov.Offset     = (DWORD)  (o.offs + done);
        ov.OffsetHigh = (DWORD) ((o.offs + done) >> 32);
        ov.hEvent     = event;
        return (o.write ?
            WriteFile(fd, o.buf + done, (DWORD) (o.size - done), nullptr, &ov) :
            ReadFile (fd, o.buf + done, (DWORD) (o.size - done), nullptr, &ov)) || GetLastError() == ERROR_IO_PENDING;
    }
#endif

    bool run_many(const op * ops, size_t n) const {
        bool ok = true;
#ifdef _WIN32
        struct events_holder {
            HANDLE h[n_depth];
            events_holder()  { for (auto & e : h) { e = CreateEventW(nullptr, TRUE, FALSE, nullptr); } }
            ~events_holder() { for (auto & e : h) { CloseHandle(e); } }
        };
        thread_local events_holder events;
        OVERLAPPED ov[n_depth];
        bool started[n_depth];
        for (size_t i = 0; i < n; ++i) {
            started[i] = start(ops[i], 0, ov[i], events.h[i]);
        }
        // every request that started must end before its buffer can go away
        for (size_t i = 0; i < n; ++i) {
            DWORD done = 0;
            ok = started[i] && GetOverlappedResult(fd, &ov[i], &done, TRUE) && done > 0 && run(ops[i], done) && ok;
        }
#else
        for (size_t i = 0; i < n; ++i) {
            ok = run(ops[i], 0) && ok;
        }
#endif
        return ok;
    }

    // takes the ops of b until none is left. the lock is held on entry and on return
    void drain(batch & b, std::unique_lock<std::mutex> & lock) {
        while (b.taken < b.ops.size()) {
            const size_t n = std::min(n_depth, (b.ops.size() - b.taken + n_threads)/(n_threads + 1));
            const op * ops = b.ops.data() + b.taken;
            b.taken += n;
            lock.unlock();
            // going on with missing rows would give wrong answers without a sign of it
            if (!run_many(ops, n)) {
                GGML_ABORT("kv tier: a %s of the temporary file failed", ops->write ? "write" : "read");
            }
            lock.lock();
            b.done += n;
            if (b.done == b.ops.size()) {
                cv_done.notify_all();
            }
        }
    }

    void work() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || !queue.empty(); });
            if (stop) {
                return;
            }
            const std::shared_ptr<batch> b = queue.front();
            if (b->taken == b->ops.size()) {
                queue.pop_front();
                continue;
            }
            drain(*b, lock);
        }
    }

    void submit(std::shared_ptr<batch> b, bool front) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (front) {
                queue.push_front(std::move(b));
            } else {
                queue.push_back(std::move(b));
            }
        }
        cv_work.notify_all();
    }

    // the caller works along
    void run_all(std::vector<op> ops) {
        if (ops.empty()) {
            return;
        }
        auto b = std::make_shared<batch>();
        b->ops = std::move(ops);
        if (b->ops.size() > 1) {
            submit(b, true);
        }
        std::unique_lock<std::mutex> lock(mutex);
        drain(*b, lock);
        cv_done.wait(lock, [&] { return b->done == b->ops.size(); });
    }

    bool is_done(const batch & b, bool wait) {
        std::unique_lock<std::mutex> lock(mutex);
        if (wait) {
            cv_done.wait(lock, [&] { return b.done == b.ops.size(); });
        }
        return b.done == b.ops.size();
    }
};
