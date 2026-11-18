// Model-free test for llama_file direct I/O (--load-mode dio).
//
// Writes a temp file with an unaligned size, reads it through llama_file with
// use_direct_io = false and = true, and asserts identical bytes, sizes and
// positions at several aligned and unaligned offsets, including the tail that
// does not fill a whole sector. Also covers read_raw_unsafe on an aligned window
// (the model-loader upload path) and EOF handling.
//
// On Windows this compiles llama-mmap.cpp straight into the test because the
// shared build does not export llama_file.

#include "../src/llama-mmap.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#    include <process.h>
#else
#    include <unistd.h>
#endif

static int failures = 0;

#define CHECK(cond, ...)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            failures++;                                                               \
            fprintf(stderr, "FAIL %s:%d: %s\n  ", __FILE__, __LINE__, #cond);         \
            fprintf(stderr, __VA_ARGS__);                                             \
            fprintf(stderr, "\n");                                                    \
        }                                                                             \
    } while (0)

static std::string temp_path(const char * tag) {
#ifdef _WIN32
    char dir[MAX_PATH];
    DWORD n = GetTempPathA(MAX_PATH, dir);
    if (n == 0 || n >= MAX_PATH) {
        throw std::runtime_error("GetTempPathA failed");
    }
    return std::string(dir) + "llama-file-dio-" + tag + "-" + std::to_string(_getpid()) + ".bin";
#else
    const char * dir = getenv("TMPDIR");
    return std::string(dir ? dir : "/tmp") + "/llama-file-dio-" + tag + "-" + std::to_string(getpid()) + ".bin";
#endif
}

static std::vector<uint8_t> make_pattern(size_t n) {
    std::vector<uint8_t> v(n);
    uint32_t x = 0x9E3779B9u;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5; // xorshift32, deterministic
        v[i] = (uint8_t) (x ^ (uint32_t) i);
    }
    return v;
}

static void write_file(const std::string & path, const std::vector<uint8_t> & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("cannot create " + path);
    }
    if (fwrite(data.data(), 1, data.size(), f) != data.size()) {
        fclose(f);
        throw std::runtime_error("short write " + path);
    }
    fclose(f);
}

static void check_reads(const char * label, llama_file & f, const std::vector<uint8_t> & data, bool expect_dio) {
    const size_t sz = data.size();
    CHECK(f.size() == sz, "%s: size %zu != %zu", label, f.size(), sz);
    CHECK(f.read_alignment() >= 1, "%s: alignment %zu", label, f.read_alignment());
    if (f.has_direct_io()) {
        // a file that claims direct I/O must expose a real sector alignment; otherwise
        // the model loader aligns nothing and the unbuffered reads cannot work
        CHECK(f.read_alignment() > 1, "%s: has_direct_io() but read_alignment() == %zu", label, f.read_alignment());
        CHECK((f.read_alignment() & (f.read_alignment() - 1)) == 0, "%s: alignment %zu not a power of two", label, f.read_alignment());
    }
    if (expect_dio) {
        CHECK(f.has_direct_io(), "%s: use_direct_io requested but has_direct_io() is false", label);
    }

    const size_t offsets[] = { 0, 1, 3, 511, 512, 4095, 4096, 4097, 8191, sz / 2 + 7, sz - 1, sz - 1000, sz - 4096, sz - 4097 };
    const size_t lengths[] = { 1, 3, 4, 100, 511, 512, 4096, 4097, 10000, 65536 };
    for (size_t off : offsets) {
        if (off >= sz) {
            continue;
        }
        for (size_t len : lengths) {
            if (off + len > sz) {
                continue;
            }
            std::vector<uint8_t> buf(len, 0xCD);
            f.seek(off, SEEK_SET);
            CHECK(f.tell() == off, "%s: tell after seek(%zu) = %zu", label, off, f.tell());
            f.read_raw(buf.data(), len);
            CHECK(memcmp(buf.data(), data.data() + off, len) == 0, "%s: bytes differ at off=%zu len=%zu", label, off, len);
            CHECK(f.tell() == off + len, "%s: tell after read off=%zu len=%zu = %zu", label, off, len, f.tell());
        }
    }

    // read_u32 at an unaligned offset, then a following read continues from the right place
    {
        const size_t off = 4093;
        f.seek(off, SEEK_SET);
        uint32_t v = f.read_u32();
        uint32_t want;
        memcpy(&want, data.data() + off, 4);
        CHECK(v == want, "%s: read_u32 at %zu: %08x != %08x", label, off, v, want);
        uint8_t next[8];
        f.read_raw(next, sizeof(next));
        CHECK(memcmp(next, data.data() + off + 4, 8) == 0, "%s: read after read_u32 misplaced", label);
    }

    // SEEK_CUR and SEEK_END
    {
        f.seek(100, SEEK_SET);
        f.seek(28, SEEK_CUR);
        CHECK(f.tell() == 128, "%s: SEEK_CUR tell %zu", label, f.tell());
        f.seek(0, SEEK_END);
        CHECK(f.tell() == sz, "%s: SEEK_END tell %zu != %zu", label, f.tell(), sz);
    }

    // the unaligned tail: last partial sector, read exactly to EOF
    {
        const size_t off = sz - (sz % 4096 ? sz % 4096 : 4096);
        std::vector<uint8_t> buf(sz - off);
        f.seek(off, SEEK_SET);
        f.read_raw(buf.data(), buf.size());
        CHECK(memcmp(buf.data(), data.data() + off, buf.size()) == 0, "%s: tail bytes differ", label);
        CHECK(f.tell() == sz, "%s: tell at EOF %zu != %zu", label, f.tell(), sz);
    }

    // reading past EOF must throw, for both modes
    {
        f.seek(sz - 10, SEEK_SET);
        uint8_t buf[32];
        bool threw = false;
        try {
            f.read_raw(buf, sizeof(buf));
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "%s: read past EOF did not throw", label);
    }

    // the loader's upload path: aligned destination, aligned offset, aligned size, through read_raw_unsafe
    {
        const size_t al = f.read_alignment() > 1 ? f.read_alignment() : 4096;
        const size_t off = al * 2;
        const size_t len = al * 3;
        if (off + len <= sz) {
            std::vector<uint8_t> raw(len + al);
            uint8_t * dst = (uint8_t *) (((uintptr_t) raw.data() + al - 1) & ~(uintptr_t) (al - 1));
            f.seek(off, SEEK_SET);
            f.read_raw_unsafe(dst, len);
            CHECK(memcmp(dst, data.data() + off, len) == 0, "%s: read_raw_unsafe aligned window differs", label);
            CHECK(f.tell() == off + len, "%s: tell after read_raw_unsafe %zu", label, f.tell());
        }
    }

    // the loader's padded final read: an aligned window that runs past EOF is zero-filled (direct I/O only;
    // the buffered path keeps throwing, as before)
    if (f.has_direct_io()) {
        const size_t al = f.read_alignment();
        const size_t off = (sz / al) * al;          // start of the last, partial sector
        const size_t len = al * 2;                   // runs past EOF
        std::vector<uint8_t> raw(len + al, 0xAB);
        uint8_t * dst = (uint8_t *) (((uintptr_t) raw.data() + al - 1) & ~(uintptr_t) (al - 1));
        memset(dst, 0xAB, len);
        f.seek(off, SEEK_SET);
        f.read_raw_unsafe(dst, len);
        CHECK(memcmp(dst, data.data() + off, sz - off) == 0, "%s: unsafe past-EOF read: valid bytes differ", label);
        bool zeros = true;
        for (size_t i = sz - off; i < len; i++) {
            zeros = zeros && dst[i] == 0;
        }
        CHECK(zeros, "%s: unsafe past-EOF read: tail not zero-filled", label);
        CHECK(f.tell() == sz, "%s: tell after past-EOF unsafe read %zu != %zu", label, f.tell(), sz);
    }

    // one read larger than the staging buffer, starting unaligned: exercises the multi-chunk bounce loop with skip > 0
    if (sz > (size_t) LLAMA_DIRECT_IO_BUFFER_SIZE + 4096) {
        const size_t off = 3;
        const size_t len = (size_t) LLAMA_DIRECT_IO_BUFFER_SIZE + 4000;
        std::vector<uint8_t> buf(len, 0xCD);
        f.seek(off, SEEK_SET);
        f.read_raw(buf.data(), len);
        CHECK(memcmp(buf.data(), data.data() + off, len) == 0, "%s: multi-chunk unaligned read differs", label);
        CHECK(f.tell() == off + len, "%s: tell after multi-chunk read %zu", label, f.tell());
    }

    // direct I/O must still be active at the end: a silent mid-test fallback to buffered reads would hide bugs
    if (expect_dio) {
        CHECK(f.has_direct_io(), "%s: direct I/O was disabled during the test (fallback happened)", label);
    }
}

static void run_case(const char * tag, size_t size) {
    const std::string path = temp_path(tag);
    const std::vector<uint8_t> data = make_pattern(size);
    write_file(path, data);
    printf("case %s: %zu bytes at %s\n", tag, size, path.c_str());
    try {
        {
            llama_file buffered(path.c_str(), "rb", false);
            CHECK(!buffered.has_direct_io() || buffered.read_alignment() > 1, "%s: buffered file reports direct io with alignment 1", tag);
            check_reads("buffered", buffered, data, false);
        }
        {
            llama_file direct(path.c_str(), "rb", true);
            printf("  direct: has_direct_io=%d alignment=%zu\n", direct.has_direct_io() ? 1 : 0, direct.read_alignment());
#if defined(_WIN32) || defined(__linux__)
            check_reads("direct", direct, data, /*expect_dio*/ true);
#else
            check_reads("direct", direct, data, /*expect_dio*/ false);
#endif
        }
    } catch (const std::exception & e) {
        failures++;
        fprintf(stderr, "FAIL %s: exception: %s\n", tag, e.what());
    }
    remove(path.c_str());
}

int main() {
    // small: three sectors plus an unaligned tail
    run_case("small", 3 * 4096 + 1234);
    // crosses the direct-I/O staging buffer once, plus an unaligned tail
    run_case("large", (size_t) LLAMA_DIRECT_IO_BUFFER_SIZE + 4096 + 777);
    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("OK\n");
    return 0;
}
