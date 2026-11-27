#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// Check Linux MemAvailable (throttled every ~200 ms) so clean OS page cache stays usable
// when spare host RAM exists, and POSIX_FADV_DONTNEED engages only under memory pressure.
static bool should_evict_page_cache() {
#ifdef __linux__
    static std::atomic<int64_t> last_check_ms { 0 };
    static std::atomic<bool>    cached_evict  { false };

    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t prev_ms = last_check_ms.load(std::memory_order_relaxed);
    if (now_ms - prev_ms < 200) {
        return cached_evict.load(std::memory_order_relaxed);
    }

    size_t reserve_mib = 6144;
    if (const char * env = std::getenv("LLAMA_MOE_FADV_RESERVE_MIB")) {
        const long parsed = std::strtol(env, nullptr, 10);
        if (parsed >= 512 && parsed <= 131072) {
            reserve_mib = (size_t) parsed;
        }
    }

    bool evict = true;
    if (FILE * f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                evict = (kb / 1024ULL) < reserve_mib;
                break;
            }
        }
        std::fclose(f);
    }
    cached_evict.store(evict, std::memory_order_relaxed);
    last_check_ms.store(now_ms, std::memory_order_relaxed);
    return evict;
#else
    return true;
#endif
}

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        if (crf[key] < 1.0f) {
            return 0;
        }
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    // KS-CUDA VRAM prefetch: slots another layer's queued kernels still read (never victims while set)
    const std::vector<int32_t> * protect = nullptr;

    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s]) &&
                    (protect == nullptr || key_of[s] < 0 || std::find(protect->begin(), protect->end(), key_of[s]) == protect->end())) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool drop_low = false) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0 && drop_low) { // KS-CUDA host fetch: the n_c misses with the lowest CRF are not admitted
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            misses.erase(misses.begin(), misses.begin() + n_c);
        } else if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }

    // update CRF/LRU for a distinct list of experts and assign victim slots for any misses
    // caller guarantees experts.size() <= (size_t) n_slots
    bool touch_and_reserve(int32_t il, const std::vector<int32_t> & experts, int64_t clock_step,
            std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;
        if (experts.size() > (size_t) n_slots) {
            return false;
        }
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (int32_t e : experts) {
            GGML_ASSERT(e >= 0 && e < n_expert);
            if (seen[e] != seen_gen) {
                seen[e] = seen_gen;
                uniq.push_back(e);
            }
        }
        int32_t * slots = slot_map[il];
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += clock_step;
        return true;
    }
};

struct pread_job {
    int       fd;
    size_t    offset;
    uint8_t * dst;
    size_t    size;
};

struct pread_pool {
    static constexpr size_t max_chunk_bytes = 2ULL << 20; // 2 MiB chunks for optimal NVMe parallel pread

    std::vector<std::thread> workers;
    std::mutex               mtx;
    std::condition_variable  cv_work;
    std::condition_variable  cv_done;
    std::vector<pread_job>   jobs;
    size_t                   next_idx = 0;
    uint64_t                 epoch = 0;
    size_t                   active = 0;
    bool                     stopping = false;
    std::string              err_msg;

    ~pread_pool() {
        stop();
    }

    void start(size_t n_threads = 4) {
        if (!workers.empty()) {
            return;
        }
        stopping = false;
        for (size_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    void stop() {
        wait();
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
            cv_work.notify_all();
        }
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return active == 0; });
        if (!err_msg.empty()) {
            std::string msg = std::move(err_msg);
            err_msg.clear();
            throw std::runtime_error(msg);
        }
    }

    void submit_async(std::vector<pread_job> raw_jobs, bool dontneed) {
        if (raw_jobs.empty() || workers.empty()) {
            return;
        }
        std::vector<pread_job> split_jobs;
        split_jobs.reserve(raw_jobs.size());
        for (const auto & j : raw_jobs) {
            for (size_t off = 0; off < j.size; off += max_chunk_bytes) {
                split_jobs.push_back({ j.fd, j.offset + off, j.dst + off, std::min(max_chunk_bytes, j.size - off) });
            }
        }
        wait();
        std::unique_lock<std::mutex> lk(mtx);
        jobs          = std::move(split_jobs);
        jobs_dontneed = dontneed;
        next_idx      = 0;
        err_msg.clear();
        active   = workers.size();
        ++epoch;
        cv_work.notify_all();
    }

    void run(std::vector<pread_job> raw_jobs, bool dontneed = true) {
        wait();
        if (raw_jobs.empty()) {
            return;
        }
        std::vector<pread_job> split_jobs;
        split_jobs.reserve(raw_jobs.size());
        for (const auto & j : raw_jobs) {
            for (size_t off = 0; off < j.size; off += max_chunk_bytes) {
                split_jobs.push_back({ j.fd, j.offset + off, j.dst + off, std::min(max_chunk_bytes, j.size - off) });
            }
        }
        if (workers.empty()) {
            for (const auto & j : split_jobs) {
                execute_one(j, dontneed);
            }
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);
        jobs          = std::move(split_jobs);
        jobs_dontneed = dontneed;
        next_idx      = 0;
        err_msg.clear();
        active   = workers.size();
        ++epoch;
        cv_work.notify_all();
        cv_done.wait(lk, [&]() { return active == 0; });
        if (!err_msg.empty()) {
            std::string msg = std::move(err_msg);
            err_msg.clear();
            throw std::runtime_error(msg);
        }
    }

private:
    bool jobs_dontneed = false;

    static void execute_one(const pread_job & j, bool dontneed) {
#ifndef _WIN32
        size_t done = 0;
        while (done < j.size) {
            const ssize_t n = ::pread(j.fd, j.dst + done, j.size - done, (off_t) (j.offset + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(format("llama_moe_cache: pread failed (%s)", std::strerror(errno)));
            }
            if (n == 0) {
                throw std::runtime_error("llama_moe_cache: unexpected EOF during expert pread");
            }
            done += (size_t) n;
        }
        if (dontneed) {
            ::posix_fadvise(j.fd, (off_t) j.offset, (off_t) j.size, POSIX_FADV_DONTNEED);
        }
#else
        GGML_UNUSED(j);
        GGML_UNUSED(dontneed);
        throw std::runtime_error("llama_moe_cache: Tier-3 parallel pread requires POSIX");
#endif
    }

    void worker_loop() {
        uint64_t seen_epoch = 0;
        while (true) {
            bool local_dontneed = false;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]() { return stopping || epoch != seen_epoch; });
                if (stopping) {
                    return;
                }
                seen_epoch     = epoch;
                local_dontneed = jobs_dontneed;
            }
            while (true) {
                size_t idx = 0;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (next_idx >= jobs.size() || !err_msg.empty()) {
                        break;
                    }
                    idx = next_idx++;
                }
                try {
                    execute_one(jobs[idx], local_dontneed);
                } catch (const std::exception & e) {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (err_msg.empty()) {
                        err_msg = e.what();
                    }
                }
            }
            std::lock_guard<std::mutex> lk(mtx);
            if (--active == 0) {
                cv_done.notify_one();
            }
        }
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // pinned host staging ring for true async PCIe H2D DMA from Tier-2 RAM
        static constexpr size_t staging_count = 4;
        static constexpr size_t staging_chunk = 16ULL << 20;
        std::vector<ggml_backend_buffer_ptr> staging_bufs;
        std::vector<uint8_t *>               staging_ptrs;
        std::vector<ggml_backend_event_t>    staging_events;
        size_t                               staging_cursor = 0;
        size_t                               staging_offset = 0;
    };

    struct ram_buf_deleter {
        void operator()(uint8_t * p) const { std::free(p); }
    };
    using ram_buf_ptr = std::unique_ptr<uint8_t, ram_buf_deleter>;

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // Tier-2 bounded host RAM arena for experts
        int32_t n_ram_slots = 0;
        moe_cache_lru ram_lru;
        std::vector<std::vector<int32_t>> ram_slot_map;
        std::vector<ram_buf_ptr> ram_banks;
        std::vector<ggml_backend_buffer_ptr> ram_pinned_bufs;
        std::vector<uint8_t *> ram_bank_ptrs;
        bool ram_is_pinned = false;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        ggml_tensor * route_probe = nullptr;  // I32 [1, n_expert] in host memory (opt-in CACHE_ROUTE trigger)
        ggml_tensor * route_chosen = nullptr; // I32 [1, n_expert_used*max_route_batch] chosen experts for current layer
        bool routed_prepared = false;         // true after ROUTE_PROBE already ran planning & uploads for this layer
        bool routed_has_cpu  = false;
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<llama_tensor_file_loc> locs; // GGUF shard index & offset for parallel pread
        std::vector<int32_t> last_decode_ids;    // last unique experts routed during decode (prefetch hint)
        std::vector<int32_t> prefetched_experts; // experts queued via background lookahead prefetch
    };

    enum host_tensor_kind {
        KIND_SLOT_MAP = 0,
        KIND_SLOT_MAP_CPU = 1,
        KIND_ROUTE_PROBE = 2,
        KIND_ROUTE_CHOSEN = 3,
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        // KS: where a cache lookup spends its time, microseconds summed over all lookups
        int64_t us_wait   = 0; // waiting for the card to finish the previous split and hand over the routing
        int64_t us_plan   = 0; // choosing slots
        int64_t us_read   = 0; // pulling missed experts into RAM (page cache or disk)
        int64_t us_upload = 0; // copying missed experts to the card
        size_t  lookups   = 0;
    };

    // KS: pruning trial. LLAMA_MOE_KEEP_FILE names a text file with one line per layer, "layer id id ...".
    // Experts of a listed layer that are not on its line are never routed to while cache-aware routing
    // handles the batch, so their weights are never read. Layers without a line are untouched.
    // Returns nullptr when the layer is not restricted.
    static const std::vector<uint8_t> * keep_mask_for(int32_t il, int32_t n_exp) {
        static const std::vector<std::vector<uint8_t>> masks = [] () {
            std::vector<std::vector<uint8_t>> m;
            const char * path = std::getenv("LLAMA_MOE_KEEP_FILE");
            if (path == nullptr || path[0] == '\0') {
                return m;
            }
            FILE * f = std::fopen(path, "r");
            if (f == nullptr) {
                LLAMA_LOG_WARN("llama_moe_cache: cannot open the expert keep file %s; no pruning\n", path);
                return m;
            }
            std::vector<char> line(1 << 20);
            size_t n_layers = 0;
            size_t n_kept   = 0;
            while (std::fgets(line.data(), (int) line.size(), f) != nullptr) {
                char * cur = line.data();
                char * end = nullptr;
                const long layer = std::strtol(cur, &end, 10);
                if (end == cur || layer < 0 || layer > 4096) {
                    continue;
                }
                if ((size_t) layer >= m.size()) {
                    m.resize((size_t) layer + 1);
                }
                std::vector<uint8_t> & mask = m[(size_t) layer];
                cur = end;
                while (true) {
                    const long e = std::strtol(cur, &end, 10);
                    if (end == cur) {
                        break;
                    }
                    cur = end;
                    if (e >= 0 && e < 65536) {
                        if ((size_t) e >= mask.size()) {
                            mask.resize((size_t) e + 1, 0);
                        }
                        n_kept += mask[(size_t) e] == 0;
                        mask[(size_t) e] = 1;
                    }
                }
                n_layers += !mask.empty();
            }
            std::fclose(f);
            LLAMA_LOG_WARN("llama_moe_cache: expert keep file %s: %zu layers restricted, %zu experts kept\n", path, n_layers, n_kept);
            return m;
        }();
        if (il < 0 || (size_t) il >= masks.size() || masks[(size_t) il].empty()) {
            return nullptr;
        }
        GGML_UNUSED(n_exp);
        return &masks[(size_t) il];
    }

    static constexpr int64_t max_batch = 32;
    static constexpr int64_t max_route_batch = 32; // sizes the route_chosen buffer; never above max_batch

    // KS: largest batch (in tokens) that uses cache-aware routing. 8 keeps prompt batches on the model's
    // own choices; LLAMA_MOE_ROUTE_BATCH=32 also routes short prompt batches, where tokens then share
    // experts with the cache and with each other instead of each pulling its own set from disk.
    static int64_t route_batch_limit() {
        static const int64_t limit = [] () -> int64_t {
            const char * env = std::getenv("LLAMA_MOE_ROUTE_BATCH");
            if (env == nullptr || env[0] == '\0') {
                return 8;
            }
            return std::clamp<int64_t>(std::atoll(env), 1, max_route_batch);
        }();
        return limit;
    }

    int32_t n_expert_used;

    uint64_t stats_keep_violations = 0; // picks outside the keep file because the candidate window had too few allowed experts
    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, host_tensor_kind>> layer_of; // host tensor -> (layer, kind)

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    std::vector<moe_cache_lru::fill> ram_fills;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // Tier-2 RAM + Tier-3 parallel pread + lookahead prefetch + cache-aware routing state
    size_t      ram_size = 0;
    std::string heat_file_path;
    int32_t     prefetch_k = 2;
    int32_t     cache_route_j = 0;
    int32_t     cache_route_m = 0;
    bool        no_alloc_mode = false;
    std::vector<int> fds;
    pread_pool  pool;
    uint64_t    stats_ram_hits = 0;
    uint64_t    stats_ram_misses = 0;
    uint64_t    stats_pread_bytes = 0;
    uint64_t    stats_prefetch_issued = 0;
    uint64_t    stats_prefetch_hits = 0;
    uint64_t    stats_route_swaps = 0;
    uint64_t    stats_route_slots = 0;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;

    // KS-CUDA host fetch (LLAMA_MOE_GPU_FETCH=1): decode graphs read a device slot map per layer, an expert that is not
    // cached is -(e+1) there and the CUDA MMVQ kernels read it in place from pinned host memory, so a decode ubatch runs
    // without a host round trip per layer. Between ubatches the host replays the previous ubatch's selections through the
    // LRU and admits the most used misses (LLAMA_MOE_FETCH_SHARE, default 0.5) with copies on a second stream; a slot
    // being filled is published one ubatch later. Exact: every selected expert is read, from VRAM or from host memory.
    bool fetch_mode = false;
    int64_t fetch_max = 4;                          // largest decode ubatch that uses the fetch path (MMVQ batch limit)
    uint32_t fetch_admit_q = 32768;                 // admitted share of the misses, in 1/65536
    ggml_context_ptr ctx_fetch;
    ggml_backend_buffer_ptr buf_fetch;
    ggml_tensor * fmap_all = nullptr;               // I32 [n_expert, n_layer] on the device
    std::vector<ggml_tensor *> fmap;                // [n_layer] views [1, n_expert], nullptr if not cached
    int32_t * fmap_host = nullptr;                  // [n_layer*n_expert] in pinned host memory (one async upload per ubatch)
    int32_t * fetch_ids_pinned = nullptr;           // [n_layer*fetch_max*n_expert_used] pinned, the read-back selections
    ggml_backend_buffer_ptr buf_fetch_host;
    bool fmap_dirty = true;
    std::vector<ggml_tensor *> fetch_sel;           // [n_layer] selected experts of the current fetch graph
    std::vector<std::vector<int32_t>> fetch_ids;    // [n_layer] selections read back after the last fetch ubatch
    std::vector<size_t> fetch_ids_n;                // [n_layer] ints read back for the layer
    int64_t fetch_ntok = 0;
    bool fetch_have_ids = false;
    ggml_backend_t fetch_backend = nullptr;         // second stream for the admission copies
    ggml_backend_event_t fetch_event = nullptr;
    bool fetch_event_pending = false;
    std::vector<std::vector<uint8_t>> fetch_pend;   // [group][slot] copy in flight
    size_t fetch_stat_inplace = 0, fetch_stat_admit = 0, fetch_stat_bytes = 0, fetch_stat_ubatch = 0;

    // KS-CUDA VRAM prefetch (LLAMA_MOE_VRAM_PREFETCH=1): at layer l the graph also ranks the experts of layer l+1 with
    // layer l+1's router; the copy callback of layer l uploads the predicted misses on a second stream, ordered after
    // the work already queued, and the callback of layer l+1 makes the compute stream wait for them. Exact.
    bool pf_mode = false;
    int64_t pf_max = 4;
    std::vector<ggml_tensor *> pf_pred;             // [n_layer] predicted experts of layer il+1, computed in layer il
    std::vector<int32_t> pf_ids;
    ggml_backend_t pf_backend = nullptr;
    ggml_backend_event_t pf_event = nullptr, pf_after = nullptr;
    int32_t pf_pending = -1;                        // layer whose prefetch copies are in flight
    std::vector<std::vector<int32_t>> pf_last;      // [n_layer] experts prefetched for the layer (for the hit count)
    size_t pf_stat_issued = 0, pf_stat_used = 0, pf_stat_bytes = 0;
    // pageable (mmap) experts: copies from them block the calling thread (and may page in from disk), so a worker issues them
    bool pf_pinned = true;
    struct pf_copy { ggml_tensor * bank; const void * src; size_t off, size; };
    std::thread pf_thread;
    std::mutex pf_mtx;
    std::condition_variable pf_cv;
    std::vector<pf_copy> pf_job;
    bool pf_job_ready = false, pf_job_done = true, pf_quit = false;
    int64_t fetch_stat_us = 0;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t ram_size, const char * heat_file, int32_t prefetch_k, int32_t cache_route_j, int32_t cache_route_m) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            ram_size(ram_size), heat_file_path(heat_file ? heat_file : ""),
            prefetch_k(std::max<int32_t>(0, prefetch_k)),
            cache_route_j(std::max<int32_t>(0, cache_route_j)),
            cache_route_m(std::max<int32_t>(0, cache_route_m)),
            no_alloc_mode(no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            // KS: every bank is ONE tensor in ONE buffer, so it must also fit the backend's
            // largest single allocation. The Intel Arc Vulkan driver stops at a few GiB; past
            // that, the allocation fell back to a buffer the device cannot compute from and the
            // scheduler aborted at graph build ("pre-allocated tensor ... cannot run the
            // operation"). Cap the slots by the biggest bank instead of crashing.
            const size_t max_bank = ggml_backend_buft_get_max_size(d.buft);
            auto bank_fits = [&](int32_t n_slots) {
                for (const ggml_tensor * t : g.ref) {
                    // the bank also holds the zero slots of the CPU part and one spare slot
                    if (t->nb[2]*(size_t) (n_slots + n_zero + 1) > max_bank) {
                        return false;
                    }
                }
                return true;
            };
            bool capped = false;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                if (!bank_fits(g.n_slots + 1)) {
                    capped = true;
                    break;
                }
                g.n_slots++;
            }
            if (capped) {
                LLAMA_LOG_WARN("%s: %s: bank capped at %d slots (%.0f MiB) by the backend max buffer size of %.0f MiB, budget left unused\n",
                        __func__, ggml_backend_buft_name(d.buft), g.n_slots,
                        alloc_size(g, g.n_slots)/1024.0/1024.0, max_bank/1024.0/1024.0);
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*((n_zero > 0 ? 3 : 1) + (cache_route_j > 0 ? 2 : 0)); // slot maps, CPU map, and optional CACHE_ROUTE tensors
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, KIND_SLOT_MAP };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, KIND_SLOT_MAP_CPU };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
                if (cache_route_j > 0) {
                    l.route_probe = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.route_probe, "moe_cache.route_probe-%d", il);
                    layer_of[l.route_probe] = { il, KIND_ROUTE_PROBE };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.route_probe), alignment_host);
                    l.route_chosen = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, (int64_t) n_expert_used * max_route_batch);
                    ggml_format_name(l.route_chosen, "moe_cache.route_chosen-%d", il);
                    layer_of[l.route_chosen] = { il, KIND_ROUTE_CHOSEN };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.route_chosen), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                    if (layers[il].route_probe != nullptr) {
                        std::memset(layers[il].route_probe->data, 0, ggml_nbytes(layers[il].route_probe));
                    }
                    if (layers[il].route_chosen != nullptr) {
                        std::memset(layers[il].route_chosen->data, 0, ggml_nbytes(layers[il].route_chosen));
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        if (!no_alloc) {
            init_fetch();
            init_prefetch();
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc && ram_size > 0) {
            for (device & d : devices) {
                if (!d.buf) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
                if (props.caps.async && props.caps.host_buffer && props.caps.events && host_buft) {
                    bool ok = true;
                    for (size_t s = 0; s < device::staging_count; ++s) {
                        ggml_backend_buffer_t sb = ggml_backend_buft_alloc_buffer(host_buft, device::staging_chunk);
                        ggml_backend_event_t  ev = sb ? ggml_backend_event_new(dev) : nullptr;
                        if (!sb || !ev) {
                            if (sb) { ggml_backend_buffer_free(sb); }
                            if (ev) { ggml_backend_event_free(ev); }
                            ok = false;
                            break;
                        }
                        d.staging_bufs.emplace_back(sb);
                        d.staging_ptrs.push_back((uint8_t *) ggml_backend_buffer_get_base(sb));
                        d.staging_events.push_back(ev);
                    }
                    if (!ok) {
                        for (auto * ev : d.staging_events) { ggml_backend_event_free(ev); }
                        d.staging_events.clear();
                        d.staging_ptrs.clear();
                        d.staging_bufs.clear();
                    }
                }
            }
            init_tier2_ram(model);
        } else if (!heat_file_path.empty() && !no_alloc) {
            // KS: no Tier-2 RAM arena: the heat file still seeds the GPU cache
            load_heat_and_prewarm();
        }
    }

    static void staged_upload(device & d, ggml_tensor * dst_tensor, const uint8_t * host_src, size_t dst_offset, size_t len, bool src_is_pinned = false) {
        if (src_is_pinned || d.staging_bufs.empty()) {
            ggml_backend_tensor_set_async(d.backend, dst_tensor, host_src, dst_offset, len);
            return;
        }
        size_t sent = 0;
        while (sent < len) {
            const size_t rem_chunk = device::staging_chunk - d.staging_offset;
            if (rem_chunk == 0 || (len - sent <= device::staging_chunk && len - sent > rem_chunk)) {
                ggml_backend_event_record(d.staging_events[d.staging_cursor], d.backend);
                d.staging_cursor = (d.staging_cursor + 1) % d.staging_bufs.size();
                ggml_backend_event_synchronize(d.staging_events[d.staging_cursor]);
                d.staging_offset = 0;
            }
            const size_t avail = device::staging_chunk - d.staging_offset;
            const size_t chunk = std::min(len - sent, avail);
            uint8_t * dst_ptr  = d.staging_ptrs[d.staging_cursor] + d.staging_offset;
            std::memcpy(dst_ptr, host_src + sent, chunk);
            ggml_backend_tensor_set_async(d.backend, dst_tensor, dst_ptr, dst_offset + sent, chunk);
            d.staging_offset += chunk;
            sent += chunk;
        }
    }

    void init_tier2_ram(const llama_model & model) {
#ifdef _WIN32
        GGML_UNUSED(model);
        LLAMA_LOG_WARN("%s: --moe-ram-mib is currently POSIX-only; falling back to host mmap\n", __func__);
        return;
#else
        const auto & paths = model.file_paths();
        if (paths.empty()) {
            LLAMA_LOG_WARN("%s: no backing file paths recorded; Tier-2 RAM arena disabled\n", __func__);
            return;
        }
        fds.reserve(paths.size());
        for (const std::string & p : paths) {
            int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) {
                LLAMA_LOG_WARN("%s: cannot open %s read-only for Tier-3 pread (%s); Tier-2 RAM disabled\n",
                    __func__, p.c_str(), std::strerror(errno));
                for (int open_fd : fds) {
                    ::close(open_fd);
                }
                fds.clear();
                return;
            }
            fds.push_back(fd);
        }

        size_t total_host_bytes = 0;
        for (const group & g : groups) {
            if (g.n_slots > 0) {
                total_host_bytes += g.host_bytes;
            }
        }
        if (total_host_bytes == 0) {
            return;
        }

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0 || g.layers.empty() || g.ref.empty()) {
                continue;
            }
            bool locs_ok = true;
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.locs.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (!model.tensor_file_loc(l.experts[ip], l.locs[ip]) || l.locs[ip].file_idx >= fds.size()) {
                        locs_ok = false;
                        break;
                    }
                }
                if (!locs_ok) {
                    break;
                }
            }
            if (!locs_ok) {
                LLAMA_LOG_WARN("%s: group %zu missing tensor file offsets; Tier-2 RAM disabled for group\n", __func__, ig);
                continue;
            }

            size_t expert_bytes = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
            if (expert_bytes == 0) {
                continue;
            }
            const size_t  ram_budget = (size_t) ((double) ram_size * (double) g.host_bytes / (double) total_host_bytes);
            const int32_t max_slots  = (int32_t) g.layers.size() * (int32_t) g.ref[0]->ne[2];
            const int32_t n_ram      = (int32_t) std::min<size_t>((size_t) max_slots, ram_budget / expert_bytes);
            if (n_ram < n_expert_used) {
                LLAMA_LOG_WARN("%s: Tier-2 RAM budget too small for group %zu (%d slots < %d used)\n", __func__, ig, n_ram, n_expert_used);
                continue;
            }

            g.n_ram_slots = n_ram;
            g.ram_lru.init((int32_t) model.layers.size(), (int32_t) g.ref[0]->ne[2], g.n_ram_slots);
            g.ram_slot_map.resize(model.layers.size());
            const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
            for (int32_t il : g.layers) {
                g.ram_slot_map[il].assign(n_exp, g.ram_lru.empty);
                g.ram_lru.slot_map[il] = g.ram_slot_map[il].data();
            }
            g.ram_banks.reserve(g.ref.size());
            g.ram_bank_ptrs.reserve(g.ref.size());
            const char * pin_env = std::getenv("LLAMA_MOE_RAM_PIN");
            const bool try_pin = (pin_env && pin_env[0] == '1');
            bool pinned_ok = false;
            if (try_pin) {
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[g.id].backend);
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
                if (props.caps.async && props.caps.host_buffer && host_buft) {
                    pinned_ok = true;
                    g.ram_pinned_bufs.reserve(g.ref.size());
                    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                        const size_t bytes = (size_t) g.n_ram_slots * g.ref[ip]->nb[2];
                        ggml_backend_buffer_t pb = ggml_backend_buft_alloc_buffer(host_buft, bytes);
                        // the host buffer type hands back an ordinary pageable CPU buffer when the backend refuses to
                        // pin (for CUDA: the request exceeds the pinned-RAM budget, see GGML_CUDA_MAX_PINNED_MB).
                        // such a buffer is not pinned: uploading from it directly would be slower than the staging ring
                        const bool is_pinned = pb != nullptr && ggml_backend_buffer_get_type(pb) == host_buft;
                        if (!is_pinned) {
                            if (pb) {
                                ggml_backend_buffer_free(pb);
                            }
                            pinned_ok = false;
                            g.ram_pinned_bufs.clear();
                            g.ram_bank_ptrs.clear();
                            LLAMA_LOG_WARN("%s: Tier-2 RAM was NOT pinned: the backend refused a pinned allocation of %.2f MiB "
                                "(pinned-RAM budget or driver limit; for CUDA raise GGML_CUDA_MAX_PINNED_MB); "
                                "falling back to THP host RAM + packed staging\n",
                                __func__, bytes / 1024.0 / 1024.0);
                            break;
                        }
                        g.ram_pinned_bufs.emplace_back(pb);
                        g.ram_bank_ptrs.push_back((uint8_t *) ggml_backend_buffer_get_base(pb));
                    }
                }
            }
            g.ram_is_pinned = pinned_ok;
            if (!pinned_ok) {
                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                    const size_t bytes = (size_t) g.n_ram_slots * g.ref[ip]->nb[2];
                    void * raw_v = nullptr;
                    if (posix_memalign(&raw_v, 2ULL << 20, bytes) != 0 || !raw_v) {
                        raw_v = std::malloc(bytes);
                    }
                    if (!raw_v) {
                        throw std::runtime_error(format("llama_moe_cache: failed to allocate %.2f MiB for Tier-2 RAM bank", bytes / 1024.0 / 1024.0));
                    }
#ifdef MADV_HUGEPAGE
                    (void) ::madvise(raw_v, bytes, MADV_HUGEPAGE);
#endif
                    g.ram_banks.emplace_back((uint8_t *) raw_v, ram_buf_deleter{});
                    g.ram_bank_ptrs.push_back((uint8_t *) raw_v);
                }
            }
            LLAMA_LOG_INFO("%s: group %zu Tier-2 RAM arena = %.2f MiB (%d slots, %.1f%% of group experts, %s)\n",
                __func__, ig, (double) g.n_ram_slots * expert_bytes / 1024.0 / 1024.0,
                g.n_ram_slots, 100.0 * g.n_ram_slots / max_slots,
                g.ram_is_pinned ? "direct pinned DMA" : "THP + packed 64MiB staging");
        }

        const bool any_ram = std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.n_ram_slots > 0; });
        if (any_ram) {
            pool.start(4);
        }
        if (!heat_file_path.empty()) {
            load_heat_and_prewarm();
        }
#endif
    }

    void ensure_in_ram(group & g, int32_t il, const std::vector<int32_t> & experts, int64_t clock_step,
            std::vector<int32_t> & out_ram_slots) {
        pool.wait();
        layer & l_ref = layers[il];
        size_t n_ram_hit = 0;
        if (!l_ref.prefetched_experts.empty() && g.ram_lru.slot_map[il] != nullptr) {
            const int32_t * cur_ram = g.ram_lru.slot_map[il];
            for (int32_t e : experts) {
                if (e >= 0 && cur_ram[e] >= 0 && cur_ram[e] != g.ram_lru.empty &&
                    std::find(l_ref.prefetched_experts.begin(), l_ref.prefetched_experts.end(), e) != l_ref.prefetched_experts.end()) {
                    stats_prefetch_hits++;
                }
            }
            l_ref.prefetched_experts.clear();
        }
        if (!g.ram_lru.touch_and_reserve(il, experts, clock_step, ram_fills, n_ram_hit)) {
            GGML_ABORT("Tier-2 RAM arena too small for batch in layer %d", il);
        }
        stats_ram_hits   += n_ram_hit;
        stats_ram_misses += ram_fills.size();

        if (!ram_fills.empty()) {
            const layer & l = layers[il];
            std::vector<pread_job> jobs;
            jobs.reserve(ram_fills.size() * l.experts.size());
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const llama_tensor_file_loc & loc = l.locs[ip];
                const int    fd    = fds[loc.file_idx];
                const size_t esize = l.experts[ip]->nb[2];
                uint8_t *    slab  = g.ram_bank_ptrs[ip];
                for (size_t i = 0; i < ram_fills.size();) {
                    size_t run = 1;
                    while (i + run < ram_fills.size() &&
                           ram_fills[i + run].expert == ram_fills[i].expert + (int32_t) run &&
                           ram_fills[i + run].slot == ram_fills[i].slot + (int32_t) run) {
                        run++;
                    }
                    const size_t len = run * esize;
                    jobs.push_back({
                        fd,
                        loc.file_offset + (size_t) ram_fills[i].expert * esize,
                        slab + (size_t) ram_fills[i].slot * esize,
                        len
                    });
                    stats_pread_bytes += len;
                    i += run;
                }
            }
            pool.run(std::move(jobs), should_evict_page_cache());
        }

        out_ram_slots.resize(experts.size());
        const int32_t * slots = g.ram_lru.slot_map[il];
        for (size_t i = 0; i < experts.size(); ++i) {
            out_ram_slots[i] = slots[experts[i]];
        }
    }

    // Wait-free lookahead prefetch into Tier-2 RAM: reserves up to prefetch_k predicted
    // cold experts for layer il+1 on the graph thread, then overlaps pread with GPU/CPU work.
    void prefetch_next_layer(int32_t il, int64_t n_tokens) {
        if (prefetch_k <= 0 || n_tokens > 8 || il + 1 >= (int32_t) layers.size()) {
            return;
        }
        const int32_t il_next = il + 1;
        layer & l_next = layers[il_next];
        if (l_next.ig < 0 || l_next.ig != layers[il].ig || l_next.locs.empty()) {
            return;
        }
        group & g = groups[l_next.ig];
        if (g.n_ram_slots <= n_expert_used) {
            return;
        }
        const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
        const int32_t * vram_slots = g.lru.slot_map[il_next];
        const int32_t * ram_slots  = g.ram_lru.slot_map[il_next];
        if (vram_slots == nullptr || ram_slots == nullptr) {
            return;
        }

        std::vector<int32_t> cands;
        cands.reserve((size_t) prefetch_k);
        auto try_add = [&](int32_t e) {
            if ((int32_t) cands.size() >= prefetch_k || e < 0 || e >= n_exp) {
                return;
            }
            if (vram_slots[e] < g.n_slots) {
                return; // already hot in Tier-1 VRAM
            }
            if (ram_slots[e] >= 0 && ram_slots[e] != g.ram_lru.empty) {
                return; // already warm in Tier-2 RAM
            }
            if (std::find(cands.begin(), cands.end(), e) == cands.end()) {
                cands.push_back(e);
            }
        };

        for (int32_t e : l_next.last_decode_ids) {
            try_add(e);
        }
        if ((int32_t) cands.size() < prefetch_k) {
            int32_t top_e[4] = { -1, -1, -1, -1 };
            float   top_s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const int32_t take = std::min<int32_t>(prefetch_k - (int32_t) cands.size(), 4);
            for (int32_t e = 0; e < n_exp; ++e) {
                if (vram_slots[e] < g.n_slots || (ram_slots[e] >= 0 && ram_slots[e] != g.ram_lru.empty)) {
                    continue;
                }
                const float sc = g.ram_lru.crf[g.ram_lru.make_key(il_next, e)];
                if (sc <= 0.0f) {
                    continue;
                }
                for (int32_t j = 0; j < take; ++j) {
                    if (sc > top_s[j]) {
                        for (int32_t s = take - 1; s > j; --s) {
                            top_s[s] = top_s[s - 1];
                            top_e[s] = top_e[s - 1];
                        }
                        top_s[j] = sc;
                        top_e[j] = e;
                        break;
                    }
                }
            }
            for (int32_t j = 0; j < take; ++j) {
                if (top_e[j] >= 0) {
                    try_add(top_e[j]);
                }
            }
        }
        if (cands.empty()) {
            return;
        }

        pool.wait();
        size_t dummy_hit = 0;
        if (!g.ram_lru.touch_and_reserve(il_next, cands, 0, ram_fills, dummy_hit) || ram_fills.empty()) {
            return;
        }
        l_next.prefetched_experts.clear();
        std::vector<pread_job> jobs;
        jobs.reserve(ram_fills.size() * l_next.experts.size());
        for (const auto & rf : ram_fills) {
            l_next.prefetched_experts.push_back(rf.expert);
        }
        for (size_t ip = 0; ip < l_next.experts.size(); ++ip) {
            const llama_tensor_file_loc & loc = l_next.locs[ip];
            const int fd = fds[loc.file_idx];
            const size_t esize = l_next.experts[ip]->nb[2];
            uint8_t * slab = g.ram_bank_ptrs[ip];
            for (const auto & rf : ram_fills) {
                jobs.push_back({
                    fd,
                    loc.file_offset + (size_t) rf.expert * esize,
                    slab + (size_t) rf.slot * esize,
                    esize
                });
                stats_pread_bytes += esize;
            }
        }
        stats_prefetch_issued += ram_fills.size();
        pool.submit_async(std::move(jobs), should_evict_page_cache());
    }

    void load_heat_and_prewarm() {
        FILE * f = std::fopen(heat_file_path.c_str(), "rb");
        if (!f) {
            return;
        }
        char magic[4] = {};
        uint32_t n_grp = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "MHF1", 4) != 0 ||
            std::fread(&n_grp, sizeof(n_grp), 1, f) != 1 || n_grp != groups.size()) {
            std::fclose(f);
            return;
        }

        const int64_t t0 = ggml_time_us();
        size_t total_ram_warmed = 0;
        size_t total_vram_warmed = 0;
        size_t bytes_warmed = 0;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            uint32_t n_lay = 0;
            uint32_t n_exp = 0;
            if (std::fread(&n_lay, sizeof(n_lay), 1, f) != 1 ||
                std::fread(&n_exp, sizeof(n_exp), 1, f) != 1) {
                break;
            }
            if (n_lay == 0 || n_exp == 0 || (int32_t) n_exp != (int32_t) g.ref[0]->ne[2]) {
                break;
            }
            std::vector<float> saved((size_t) n_lay * n_exp, 0.0f);
            if (std::fread(saved.data(), sizeof(float), saved.size(), f) != saved.size()) {
                break;
            }
            if (g.n_ram_slots == 0) {
                // KS: no Tier-2 RAM arena. Restore the heat scores and fill the GPU cache with the hottest
                // experts straight from the host weights (page cache or disk), so the first requests after a
                // start do not pay for an empty cache.
                const size_t count = std::min<size_t>((size_t) n_lay, layers.size()) * (size_t) n_exp;
                if (g.lru.crf.size() < count || g.lru.last_use.size() < count || g.n_slots <= 0) {
                    continue;
                }
                bool host_ok = true;
                for (int32_t il : g.layers) {
                    for (const ggml_tensor * w : layers[il].experts) {
                        host_ok = host_ok && w->data != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer);
                    }
                }
                if (!host_ok) {
                    continue;
                }
                for (size_t k = 0; k < count; ++k) {
                    g.lru.crf[k]      = std::isfinite(saved[k]) && saved[k] > 0.0f ? saved[k] : 0.0f;
                    g.lru.last_use[k] = 0;
                }
                struct seed_item {
                    float       score;
                    int32_t     il;
                    int32_t     e;
                    int32_t     slot;
                    const void * addr;
                };
                std::vector<seed_item> seed;
                for (int32_t il : g.layers) {
                    for (int32_t e = 0; e < (int32_t) n_exp; ++e) {
                        const float sc = g.lru.crf[g.lru.make_key(il, e)];
                        if (sc > 0.0f) {
                            seed.push_back({ sc, il, e, -1, nullptr });
                        }
                    }
                }
                std::sort(seed.begin(), seed.end(), [](const seed_item & a, const seed_item & b) { return a.score > b.score; });
                seed.resize(std::min<size_t>(seed.size(), (size_t) g.n_slots));
                for (size_t slot = 0; slot < seed.size(); ++slot) {
                    seed_item & it = seed[slot];
                    const int32_t key = g.lru.make_key(it.il, it.e);
                    it.slot = (int32_t) slot;
                    it.addr = (const uint8_t *) layers[it.il].experts[0]->data + (size_t) it.e * layers[it.il].experts[0]->nb[2];
                    g.lru.slot_map[it.il][it.e] = (int32_t) slot;
                    g.lru.key_of[slot]          = key;
                    g.lru.n_filled++;
                    g.lru.move((int32_t) slot, g.lru.class_of(key));
                }
                // read in address order so a cold start streams the file instead of seeking
                std::sort(seed.begin(), seed.end(), [](const seed_item & a, const seed_item & b) { return a.addr < b.addr; });
                ggml_backend_t dev_backend = devices[g.id].backend;
                for (const seed_item & it : seed) {
                    const layer & l = layers[it.il];
                    for (size_t ip = 0; ip < g.banks.size() && ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        const size_t esize = w->nb[2];
                        ggml_backend_tensor_set_async(dev_backend, g.banks[ip],
                            (const uint8_t *) w->data + (size_t) it.e * esize, (size_t) it.slot * esize, esize);
                        bytes_warmed += esize;
                    }
                }
                ggml_backend_synchronize(dev_backend);
                total_vram_warmed += seed.size();
                continue;
            }
            const size_t copy_layers = std::min<size_t>((size_t) n_lay, layers.size());
            const size_t copy_count  = copy_layers * (size_t) n_exp;
            for (size_t k = 0; k < copy_count; ++k) {
                const float v = std::isfinite(saved[k]) && saved[k] > 0.0f ? saved[k] : 0.0f;
                g.ram_lru.crf[k]      = v;
                g.ram_lru.last_use[k] = 0;
                g.lru.crf[k]          = v;
                g.lru.last_use[k]     = 0;
            }

            struct warm_item {
                float   score;
                int32_t il;
                int32_t e;
                int32_t ram_slot;
                size_t  file_sort_key;
            };
            std::vector<warm_item> hot;
            hot.reserve((size_t) g.layers.size() * n_exp);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < (int32_t) n_exp; ++e) {
                    const float sc = g.ram_lru.crf[g.ram_lru.make_key(il, e)];
                    if (sc > 0.0f) {
                        hot.push_back({ sc, il, e, -1, 0 });
                    }
                }
            }
            if (hot.empty()) {
                continue;
            }
            std::sort(hot.begin(), hot.end(), [](const warm_item & a, const warm_item & b) {
                return a.score > b.score;
            });

            const size_t n_warm_ram = std::min<size_t>(hot.size(), (size_t) g.n_ram_slots);
            hot.resize(n_warm_ram);
            for (size_t s = 0; s < n_warm_ram; ++s) {
                const int32_t il  = hot[s].il;
                const int32_t e   = hot[s].e;
                const int32_t key = g.ram_lru.make_key(il, e);
                const llama_tensor_file_loc & loc = layers[il].locs[0];
                hot[s].ram_slot      = (int32_t) s;
                hot[s].file_sort_key = ((size_t) loc.file_idx << 48) ^ (loc.file_offset + (size_t) e * layers[il].experts[0]->nb[2]);
                g.ram_lru.slot_map[il][e] = (int32_t) s;
                g.ram_lru.key_of[s]       = key;
                g.ram_lru.n_filled++;
                g.ram_lru.move((int32_t) s, g.ram_lru.class_of(key));
            }

            // Sort I/O by file & offset so startup NVMe pre-warm streams sequentially across 4 workers
            std::vector<warm_item> io_order = hot;
            std::sort(io_order.begin(), io_order.end(), [](const warm_item & a, const warm_item & b) {
                return a.file_sort_key < b.file_sort_key;
            });

            std::vector<pread_job> jobs;
            jobs.reserve(n_warm_ram * g.ref.size());
            for (const auto & item : io_order) {
                const layer & l = layers[item.il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const llama_tensor_file_loc & loc = l.locs[ip];
                    const size_t esize = l.experts[ip]->nb[2];
                    jobs.push_back({
                        fds[loc.file_idx],
                        loc.file_offset + (size_t) item.e * esize,
                        g.ram_bank_ptrs[ip] + (size_t) item.ram_slot * esize,
                        esize
                    });
                    bytes_warmed += esize;
                }
            }
            pool.run(std::move(jobs), /*dontneed=*/ true);
            total_ram_warmed += n_warm_ram;

            // Pre-warm Tier-1 VRAM directly from Tier-2 RAM
            const size_t n_warm_vram = std::min<size_t>(n_warm_ram, (size_t) g.n_slots);
            device & dev_ref = devices[g.id];
            ggml_backend_t dev_backend = dev_ref.backend;
            for (size_t s = 0; s < n_warm_vram; ++s) {
                const int32_t il  = hot[s].il;
                const int32_t e   = hot[s].e;
                const int32_t key = g.lru.make_key(il, e);
                g.lru.slot_map[il][e] = (int32_t) s;
                g.lru.key_of[s]       = key;
                g.lru.n_filled++;
                g.lru.move((int32_t) s, g.lru.class_of(key));
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    const size_t esize = g.ref[ip]->nb[2];
                    staged_upload(
                        dev_ref, g.banks[ip],
                        g.ram_bank_ptrs[ip] + (size_t) hot[s].ram_slot * esize,
                        s * esize, esize);
                }
            }
            ggml_backend_synchronize(dev_backend);
            total_vram_warmed += n_warm_vram;
        }
        std::fclose(f);
        stats_pread_bytes += bytes_warmed;
        const double sec = (ggml_time_us() - t0) / 1e6;
        LLAMA_LOG_WARN("%s: pre-warmed %zu Tier-2 RAM slots and %zu GPU cache slots (%.2f MiB read) from the heat file in %.2f s\n",
            __func__, total_ram_warmed, total_vram_warmed, bytes_warmed / 1024.0 / 1024.0, sec);
    }

    void save_heat() const {
        if (no_alloc_mode || heat_file_path.empty()) {
            return;
        }
        const size_t total_activity = stats_small.hits + stats_small.misses +
                                      stats_large.hits + stats_large.misses +
                                      stats_ram_hits + stats_ram_misses;
        if (total_activity == 0) {
            return;
        }
        const std::string tmp = heat_file_path + ".tmp";
        FILE * f = std::fopen(tmp.c_str(), "wb");
        if (!f) {
            LLAMA_LOG_WARN("%s: cannot write heat file %s (%s)\n", __func__, tmp.c_str(), std::strerror(errno));
            return;
        }
        const uint32_t n_grp = (uint32_t) groups.size();
        bool ok = std::fwrite("MHF1", 1, 4, f) == 4 && std::fwrite(&n_grp, sizeof(n_grp), 1, f) == 1;
        for (const group & g : groups) {
            const uint32_t n_lay = (uint32_t) layers.size();
            const uint32_t n_exp = g.ref.empty() ? 0u : (uint32_t) g.ref[0]->ne[2];
            ok = ok && std::fwrite(&n_lay, sizeof(n_lay), 1, f) == 1 && std::fwrite(&n_exp, sizeof(n_exp), 1, f) == 1;
            if (!ok || n_exp == 0) {
                continue;
            }
            const size_t count = (size_t) n_lay * n_exp;
            std::vector<float> merged(count, 0.0f);
            for (size_t k = 0; k < count; ++k) {
                float a = k < g.lru.crf.size() ? g.lru.crf[k] : 0.0f;
                float b = k < g.ram_lru.crf.size() ? g.ram_lru.crf[k] : 0.0f;
                merged[k] = std::max(a, b);
            }
            ok = std::fwrite(merged.data(), sizeof(float), count, f) == count;
        }
        if (std::fclose(f) != 0) {
            ok = false;
        }
        if (ok && std::rename(tmp.c_str(), heat_file_path.c_str()) == 0) {
            LLAMA_LOG_INFO("%s: saved expert heat map to %s\n", __func__, heat_file_path.c_str());
        } else {
            std::remove(tmp.c_str());
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        free_fetch(); // KS-CUDA host fetch
        free_prefetch();
        try {
            save_heat();
        } catch (...) {
        }
        pool.stop();
        for (device & d : devices) {
            for (auto * ev : d.staging_events) {
                ggml_backend_event_synchronize(ev);
                ggml_backend_event_free(ev);
            }
            d.staging_events.clear();
            d.staging_ptrs.clear();
            d.staging_bufs.clear();
        }
        log_stats();
#ifndef _WIN32
        for (int fd : fds) {
            if (fd >= 0) {
                ::close(fd);
            }
        }
        fds.clear();
#endif
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    void init_prefetch() {
        const char * env = getenv("LLAMA_MOE_VRAM_PREFETCH");
        if (env == nullptr || atoi(env) == 0 || fetch_mode || devices.size() != 1 || !devices[0].buf) {
            return;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        pf_backend = ggml_backend_dev_init(dev, nullptr);
        pf_event   = pf_backend ? ggml_backend_event_new(dev) : nullptr;
        pf_after   = pf_backend ? ggml_backend_event_new(dev) : nullptr;
        if (!pf_backend || !pf_event || !pf_after) {
            LLAMA_LOG_WARN("%s: MoE VRAM prefetch off: no second stream\n", __func__);
            return;
        }
        bool pinned = true;
        for (const auto & [w, b] : bindings) {
            const char * bn = w->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)) : "";
            pinned = pinned && std::strstr(bn, "Host") != nullptr;
        }
        pf_pred.assign(layers.size(), nullptr);
        pf_last.assign(layers.size(), {});
        pf_pinned = pinned;
        if (!pinned) {
            pf_thread = std::thread([this] {
                std::unique_lock<std::mutex> lk(pf_mtx);
                for (;;) {
                    pf_cv.wait(lk, [this] { return pf_job_ready || pf_quit; });
                    if (pf_quit) {
                        return;
                    }
                    std::vector<pf_copy> job = std::move(pf_job);
                    pf_job_ready = false;
                    lk.unlock();
                    for (const pf_copy & c : job) {
                        ggml_backend_tensor_set_async(pf_backend, c.bank, c.src, c.off, c.size);
                    }
                    ggml_backend_event_record(pf_event, pf_backend);
                    lk.lock();
                    pf_job_done = true;
                    pf_cv.notify_all();
                }
            });
        }
        pf_mode = true;
        LLAMA_LOG_INFO("%s: MoE VRAM prefetch on: next-layer experts predicted by the next router, copied on a second stream%s\n",
            __func__, pinned ? "" : " (host experts are not pinned: load with --load-mode none for async copies)");
    }

    void free_prefetch() {
        if (pf_mode) {
            LLAMA_LOG_INFO("%s: MoE VRAM prefetch: %zu experts copied early (%.1f MiB), %zu of them used by their layer (%.1f%%)\n", __func__,
                pf_stat_issued, pf_stat_bytes/1024.0/1024.0, pf_stat_used, pf_stat_issued ? 100.0*pf_stat_used/pf_stat_issued : 0.0);
        }
        if (pf_thread.joinable()) {
            { std::lock_guard<std::mutex> lk(pf_mtx); pf_quit = true; }
            pf_cv.notify_all();
            pf_thread.join();
        }
        if (pf_backend) { ggml_backend_synchronize(pf_backend); }
        if (pf_event)   { ggml_backend_event_free(pf_event); pf_event = nullptr; }
        if (pf_after)   { ggml_backend_event_free(pf_after); pf_after = nullptr; }
        if (pf_backend) { ggml_backend_free(pf_backend); pf_backend = nullptr; }
        pf_mode = false;
    }

    bool prefetch_graph(int64_t n_tokens) const {
        return pf_mode && n_tokens > 0 && n_tokens <= pf_max;
    }

    void prefetch_note(int32_t il, ggml_tensor * pred) {
        if (pf_mode && il >= 0 && il < (int32_t) pf_pred.size()) {
            pf_pred[il] = pred;
        }
    }

    // called at the end of layer il's copy callback, after its own uploads were queued on the compute stream
    void prefetch_issue(ggml_backend_t backend, int32_t il, int64_t n_tokens) {
        const int32_t t = il + 1;
        if (pf_ids.empty() || t >= (int32_t) layers.size() || layers[t].ig < 0) {
            return;
        }
        layer & lt = layers[t];
        group & gt = groups[lt.ig];
        const int32_t * slots = gt.lru.slot_map[t];
        const int32_t n_exp = (int32_t) gt.ref[0]->ne[2];
        std::vector<int32_t> want;
        for (int32_t e : pf_ids) {
            if (e >= 0 && e < n_exp && slots[e] >= gt.n_slots && std::find(want.begin(), want.end(), e) == want.end()) {
                want.push_back(e);
            }
        }
        if (want.empty() || (int32_t) want.size() > gt.n_slots / 4) {
            return;
        }
        std::vector<moe_cache_lru::fill> fills, cpu_unused;
        size_t n_hit = 0;
        auto none = [](size_t) { return (size_t) 0; };
        // layer il's kernels are queued after this callback returns: its experts must not be overwritten by the early copies
        std::vector<int32_t> keep;
        if (layers[il].ig == lt.ig) {
            for (int32_t e : ids) {
                keep.push_back(gt.lru.make_key(il, e));
            }
        }
        gt.lru.protect = &keep;
        const bool planned = gt.lru.plan(t, want.data(), want.size(), 1, (int32_t) want.size(), 0, none, fills, cpu_unused, n_hit);
        gt.lru.protect = nullptr;
        if (!planned) {
            return;
        }
        if (fills.empty()) {
            return;
        }
        if (!pf_pinned) {                               // the previous job must be handed over before the next one
            std::unique_lock<std::mutex> lk(pf_mtx);
            pf_cv.wait(lk, [this] { return pf_job_done; });
        }
        // the copies overwrite victim slots: start them only after everything already queued on the compute stream
        ggml_backend_event_record(pf_after, backend);
        ggml_backend_event_wait(pf_backend, pf_after);
        std::vector<pf_copy> job;
        std::sort(fills.begin(), fills.end(), [](const auto & a, const auto & b) { return a.slot < b.slot; });
        for (size_t ip = 0; ip < lt.experts.size(); ++ip) {
            const ggml_tensor * w = lt.experts[ip];
            ggml_tensor * bank    = gt.banks[ip];
            const size_t esz      = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (pf_pinned) {
                    ggml_backend_tensor_set_async(pf_backend, bank, (const uint8_t *) w->data + fills[i].expert*esz, fills[i].slot*esz, n*esz);
                } else {
                    job.push_back({ bank, (const uint8_t *) w->data + fills[i].expert*esz, fills[i].slot*esz, n*esz });
                }
                pf_stat_bytes += n*esz;
                i += n;
            }
        }
        if (pf_pinned) {
            ggml_backend_event_record(pf_event, pf_backend);
        } else {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_job = std::move(job);
            pf_job_ready = true;
            pf_job_done = false;
            pf_cv.notify_all();
        }
        pf_pending = t;
        pf_last[t].clear();
        for (const auto & f : fills) { pf_last[t].push_back(f.expert); }
        pf_stat_issued += fills.size();
        (void) n_tokens;
    }

    // KS-CUDA host fetch setup, see fetch_mode
    void init_fetch() {
        const char * env = getenv("LLAMA_MOE_GPU_FETCH");
        if (env == nullptr || atoi(env) == 0) {
            return;
        }
        auto off = [&](const char * why) {
            LLAMA_LOG_WARN("%s: MoE GPU fetch off: %s\n", __func__, why);
            return;
        };
        if (devices.size() != 1 || !devices[0].buf) {
            return off("needs exactly one GPU with a cache");
        }
        device & d = devices[0];
        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        using set_host_t = bool (*)(const ggml_tensor *, const void *);
        auto set_host = reg ? (set_host_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_set_host") : nullptr;
        if (set_host == nullptr) {
            return off("the backend has no host fetch (CUDA only)");
        }
        if (const char * sh = getenv("LLAMA_MOE_FETCH_SHARE")) {
            fetch_admit_q = (uint32_t) std::lround(std::clamp((float) atof(sh), 0.0f, 1.0f)*65536.0f);
        }
        if (const char * mx = getenv("LLAMA_MOE_FETCH_MAX")) {
            fetch_max = std::clamp<int64_t>(atoll(mx), 1, 4);
        }
        // every host expert tensor behind a cache view must be in pinned, mapped host memory (load with --no-mmap)
        std::vector<const ggml_tensor *> registered;
        bool ok = true;
        for (const auto & [w, b] : bindings) {
            if (!set_host(b.cached, w->data)) {
                ok = false;
                break;
            }
            registered.push_back(b.cached);
        }
        if (!ok) {
            for (const ggml_tensor * t : registered) {
                set_host(t, nullptr);
            }
            return off("the host experts are not in pinned memory: load with --no-mmap and raise GGML_CUDA_MAX_PINNED_MB");
        }

        const int32_t n_layer = (int32_t) layers.size();
        int32_t n_exp = 0;
        for (const group & g : groups) {
            if (g.n_slots > 0) {
                n_exp = std::max<int32_t>(n_exp, (int32_t) g.ref[0]->ne[2]);
            }
        }
        ggml_init_params params = { (size_t) (n_layer + 1)*ggml_tensor_overhead(), nullptr, true };
        ctx_fetch.reset(ggml_init(params));
        fmap_all = ggml_new_tensor_2d(ctx_fetch.get(), GGML_TYPE_I32, n_exp, n_layer);
        ggml_set_name(fmap_all, "moe_cache.fetch_map");
        fmap.assign(n_layer, nullptr);
        for (int32_t il = 0; il < n_layer; ++il) {
            if (layers[il].ig >= 0) {
                fmap[il] = ggml_view_2d(ctx_fetch.get(), fmap_all, 1, n_exp, sizeof(int32_t), (size_t) il*n_exp*sizeof(int32_t));
                ggml_format_name(fmap[il], "moe_cache.fetch_map-%d", il);
            }
        }
        buf_fetch.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_fetch.get(), d.buft));
        if (!buf_fetch) {
            for (const ggml_tensor * t : registered) {
                set_host(t, nullptr);
            }
            fmap.clear();
            return off("could not allocate the device slot maps");
        }
        ggml_backend_buffer_set_usage(buf_fetch.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        {   // pinned staging: the maps go up and the selections come back with one async copy per layer, one sync per ubatch
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
            const size_t n_ids = (size_t) n_layer*fetch_max*n_expert_used;
            const size_t bytes = ((size_t) n_layer*n_exp + n_ids)*sizeof(int32_t) + 64;
            buf_fetch_host.reset(hbt ? ggml_backend_buft_alloc_buffer(hbt, bytes) : nullptr);
            if (!buf_fetch_host) {
                fmap.clear();
                return off("could not allocate pinned staging memory");
            }
            fmap_host = (int32_t *) ggml_backend_buffer_get_base(buf_fetch_host.get());
            fetch_ids_pinned = fmap_host + (size_t) n_layer*n_exp;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < n_exp; ++e) {
                fmap_host[(size_t) il*n_exp + e] = -(e + 1);
            }
        }
        fetch_sel.assign(n_layer, nullptr);
        fetch_ids.assign(n_layer, {});
        fetch_ids_n.assign(n_layer, 0);
        fetch_pend.assign(groups.size(), {});
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            fetch_pend[ig].assign(groups[ig].n_slots, 0);
        }
        fetch_backend = ggml_backend_dev_init(dev, nullptr);
        fetch_event   = fetch_backend ? ggml_backend_event_new(dev) : nullptr;
        if (fetch_backend == nullptr || fetch_event == nullptr) {
            LLAMA_LOG_WARN("%s: MoE GPU fetch: no second stream, misses are read in place and never admitted\n", __func__);
            fetch_admit_q = 0;
        }
        fetch_mode = true;
        fmap_dirty = true;
        LLAMA_LOG_INFO("%s: MoE GPU fetch on: decode ubatches of up to %lld tokens read missed experts in place from pinned host memory, %.0f%% of the misses admitted\n",
            __func__, (long long) fetch_max, 100.0*fetch_admit_q/65536.0);
    }

    void free_fetch() {
        if (fetch_mode && fetch_stat_ubatch > 0) {
            LLAMA_LOG_INFO("%s: MoE GPU fetch: %zu ubatches, %zu misses read in place, %zu admitted (%.1f MiB), host work %.3f ms per ubatch\n",
                __func__, fetch_stat_ubatch, fetch_stat_inplace, fetch_stat_admit, fetch_stat_bytes/1024.0/1024.0,
                fetch_stat_us/1000.0/fetch_stat_ubatch);
        }
        if (fetch_event) {
            ggml_backend_event_free(fetch_event);
            fetch_event = nullptr;
        }
        if (fetch_backend) {
            ggml_backend_synchronize(fetch_backend);
            ggml_backend_free(fetch_backend);
            fetch_backend = nullptr;
        }
        if (fetch_mode && !devices.empty()) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
            using set_host_t = bool (*)(const ggml_tensor *, const void *);
            auto set_host = reg ? (set_host_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_set_host") : nullptr;
            if (set_host) {
                for (const auto & [w, b] : bindings) {
                    set_host(b.cached, nullptr);
                }
            }
        }
        fetch_mode = false;
    }

    bool fetch_graph(int64_t n_tokens) const {
        return fetch_mode && n_tokens > 0 && n_tokens <= fetch_max;
    }

    void fetch_note(int32_t il, const ggml_tensor * slot_map, ggml_tensor * selected) {
        if (fetch_mode && il >= 0 && il < (int32_t) fmap.size() && fmap[il] != nullptr && slot_map == fmap[il]) {
            fetch_sel[il] = selected;
        }
    }

    // after a fetch ubatch: read the selections back (the ubatch is done when this returns)
    void fetch_end(int64_t n_tokens) {
        if (!fetch_graph(n_tokens)) {
            return;
        }
        ggml_backend_t be = devices[0].backend;
        bool any = false;
        size_t off = 0;
        const size_t cap = (size_t) fetch_sel.size()*fetch_max*n_expert_used;
        for (size_t il = 0; il < fetch_sel.size(); ++il) {
            ggml_tensor * t = fetch_sel[il];
            fetch_ids_n[il] = 0;
            if (t == nullptr || t->buffer == nullptr || t->ne[1] != n_tokens || off + (size_t) ggml_nelements(t) > cap) {
                continue;
            }
            ggml_backend_tensor_get_async(be, t, fetch_ids_pinned + off, 0, ggml_nbytes(t)); // same stream as the graph: ordered
            fetch_ids_n[il] = (size_t) ggml_nelements(t);
            off += fetch_ids_n[il];
            any = true;
        }
        ggml_backend_synchronize(be);                 // the one wait per ubatch (the graph's own end)
        off = 0;
        for (size_t il = 0; il < fetch_sel.size(); ++il) {
            fetch_ids[il].assign(fetch_ids_pinned + off, fetch_ids_pinned + off + fetch_ids_n[il]);
            off += fetch_ids_n[il];
        }
        fetch_have_ids = any;
        fetch_ntok = n_tokens;
    }

    // before a fetch ubatch: publish finished admissions, replay the last selections, admit misses, upload the maps
    void fetch_begin(int64_t n_tokens) {
        if (!fetch_graph(n_tokens)) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        if (fetch_event_pending) {
            ggml_backend_event_synchronize(fetch_event);
            fetch_event_pending = false;
            for (auto & p : fetch_pend) {
                std::fill(p.begin(), p.end(), 0);
            }
            fmap_dirty = true;
        }
        if (fetch_have_ids) {
            fetch_have_ids = false;
            bool issued = false;
            std::vector<moe_cache_lru::fill> fills, cpu_unused;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (g.n_slots == 0) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    const std::vector<int32_t> & ids = fetch_ids[il];
                    if (ids.empty()) {
                        continue;
                    }
                    layer & l = layers[il];
                    const int32_t n_used = (int32_t) (ids.size()/fetch_ntok);
                    // the misses not admitted stay in host memory, the most used ones are admitted
                    const uint32_t drop_q = 65536u - fetch_admit_q;
                    auto n_drop = [&](size_t n_miss) {
                        const uint64_t acc = (uint64_t) n_miss*drop_q + l.cpu_acc;
                        l.cpu_acc = acc & 0xffff;
                        return (size_t) (acc >> 16);
                    };
                    size_t n_hit = 0;
                    if (!g.lru.plan(il, ids.data(), ids.size(), fetch_ntok, n_used, 0, n_drop, fills, cpu_unused, n_hit, true)) {
                        continue;
                    }
                    std::sort(fills.begin(), fills.end(), [](const auto & a, const auto & b) { return a.slot < b.slot; });
                    stats_small.hits += n_hit;
                    const size_t n_miss = g.lru.uniq.size() - n_hit;
                    stats_small.misses += n_miss;
                    fetch_stat_inplace += n_miss;
                    fetch_stat_admit   += fills.size();
                    if (fills.empty()) {
                        continue;
                    }
                    fmap_dirty = true;
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        ggml_tensor * bank    = g.banks[ip];
                        const size_t esz      = w->nb[2];
                        for (size_t i = 0; i < fills.size();) {
                            size_t n = 1;
                            while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                                n++;
                            }
                            ggml_backend_tensor_set_async(fetch_backend ? fetch_backend : devices[0].backend, bank,
                                (const uint8_t *) w->data + fills[i].expert*esz, fills[i].slot*esz, n*esz);
                            fetch_stat_bytes += n*esz;
                            i += n;
                        }
                    }
                    for (const auto & f : fills) {
                        fetch_pend[ig][f.slot] = 1;
                    }
                    issued = true;
                }
            }
            if (issued) {
                if (fetch_backend && fetch_event) {
                    ggml_backend_event_record(fetch_event, fetch_backend);
                    fetch_event_pending = true;
                } else {
                    ggml_backend_synchronize(devices[0].backend); // no second stream: the copies are on the compute stream, done in order
                    for (auto & p : fetch_pend) {
                        std::fill(p.begin(), p.end(), 0);
                    }
                }
            }
        }
        if (fmap_dirty) {
            const int64_t n_exp = fmap_all->ne[0];
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.n_slots == 0) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    const int32_t * slots = g.lru.slot_map[il];
                    int32_t * row = fmap_host + (size_t) il*n_exp;
                    const int64_t ne = std::min<int64_t>(n_exp, layers[il].slot_map->ne[1]);
                    for (int64_t e = 0; e < ne; ++e) {
                        const int32_t s = slots[e];
                        row[e] = (s >= 0 && s < g.n_slots && !fetch_pend[ig][s]) ? s : -(int32_t) (e + 1);
                    }
                }
            }
            ggml_backend_tensor_set_async(devices[0].backend, fmap_all, fmap_host, 0, ggml_nbytes(fmap_all)); // ordered before the graph
            fmap_dirty = false;
        }
        fetch_stat_ubatch++;
        fetch_stat_us += ggml_time_us() - t0;
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (fetch_graph(n_tokens) && !cpu_part && il >= 0 && il < (int32_t) fmap.size() && fmap[il] != nullptr) {
            return fmap[il]; // KS-CUDA host fetch: the device slot map, no copy callback, no host round trip
        }
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        if (fetch_graph(n_tokens)) {
            return nullptr; // KS-CUDA host fetch: the GPU reads the misses in place
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int32_t route_cand_count(int32_t il, int64_t n_tokens, int32_t k, int32_t n_exp) const {
        if (cache_route_j <= 0 || cache_route_j >= k || n_tokens <= 0 || n_tokens > route_batch_limit()) {
            return 0;
        }
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return 0;
        }
        const layer & l = layers[il];
        if (l.route_probe == nullptr || l.route_chosen == nullptr || l.slot_map == nullptr) {
            return 0;
        }
        if (n_tokens * k > l.route_chosen->ne[1]) {
            return 0;
        }
        const int32_t m = cache_route_m > k ? std::min(cache_route_m, n_exp) : std::min(n_exp, 2 * k);
        return (m > k && get_slot_map(il, n_tokens, k, false) != nullptr) ? m : 0;
    }

    ggml_tensor * get_route_probe(int32_t il) const {
        return (il >= 0 && il < (int32_t) layers.size()) ? layers[il].route_probe : nullptr;
    }

    ggml_tensor * get_route_chosen(int32_t il) const {
        return (il >= 0 && il < (int32_t) layers.size()) ? layers[il].route_chosen : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool upload_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, int64_t first, int64_t count, size_t tail_padding) {
        if (count <= 0) {
            return false;
        }
        const auto it = bindings.find(src);
        if (it == bindings.end()) {
            return false;
        }
        const binding & b = it->second;
        group & g = groups[layers[b.il].ig];
        device & dev_ref = devices[g.id];
        if (backend != dev_ref.backend || g.n_ram_slots == 0) {
            return false;
        }

        const size_t expert_size = src->nb[2];
        const size_t chunk_cap = std::max<size_t>(1, (size_t) g.n_ram_slots / 2);
        std::vector<int32_t> chunk_experts;
        std::vector<int32_t> chunk_ram_slots;

        for (int64_t done = 0; done < count; ) {
            const size_t n = std::min<size_t>((size_t) (count - done), chunk_cap);
            chunk_experts.resize(n);
            for (size_t k = 0; k < n; ++k) {
                chunk_experts[k] = (int32_t) (first + done + (int64_t) k);
            }
            ensure_in_ram(g, b.il, chunk_experts, 1, chunk_ram_slots);
            const uint8_t * slab = g.ram_bank_ptrs[b.ip];
            for (size_t k = 0; k < n; ) {
                size_t run = 1;
                while (k + run < n && chunk_ram_slots[k + run] == chunk_ram_slots[k] + (int32_t) run) {
                    run++;
                }
                staged_upload(
                    dev_ref, dst,
                    slab + (size_t) chunk_ram_slots[k] * expert_size,
                    (size_t) (first + done + (int64_t) k) * expert_size,
                    run * expert_size);
                k += run;
            }
            done += (int64_t) n;
        }

        if (tail_padding > 0) {
            static const uint8_t zero_pad[512] = {};
            const size_t safe_pad = std::min<size_t>(tail_padding, sizeof(zero_pad));
            ggml_backend_tensor_set_async(backend, dst, zero_pad, (size_t) (first + count) * expert_size, safe_pad);
        }
        return true;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t          il   = it->second.first;
        const host_tensor_kind kind = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        if (kind == KIND_ROUTE_CHOSEN) {
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            return true;
        }

        const bool has_cpu = (kind == KIND_SLOT_MAP_CPU);

        // the get_rows that looks up the host tensor for the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // [row_width, n_tokens]

        const int32_t n_used   = (int32_t) sel->src[0]->ne[0];
        const int64_t n_tokens = sel->src[0]->ne[1];

        ids.resize(ggml_nelements(sel));
        const int64_t t_start = ggml_time_us();
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        pf_ids.clear();
        if (pf_mode && n_tokens <= pf_max && pf_pred[il] != nullptr && pf_pred[il]->buffer != nullptr && pf_pred[il]->ne[1] == n_tokens &&
                ggml_is_contiguous(pf_pred[il])) {
            pf_ids.resize(ggml_nelements(pf_pred[il]));
            ggml_backend_tensor_get_async(backend, pf_pred[il], pf_ids.data(), 0, ggml_nbytes(pf_pred[il]));
        }
        ggml_backend_synchronize(backend);
        if (pf_pending == il) {                        // this layer's early copies must land before its matmuls run
            if (!pf_pinned) {
                std::unique_lock<std::mutex> lk(pf_mtx);
                pf_cv.wait(lk, [this] { return pf_job_done; });
            }
            ggml_backend_event_wait(backend, pf_event);
            pf_pending = -1;
            for (int32_t e : pf_last[il]) {
                if (std::find(ids.begin(), ids.end(), e) != ids.end()) { pf_stat_used++; }
            }
            pf_last[il].clear();
        }
        const int64_t t_routed = ggml_time_us();

        // Colibri CACHE_ROUTE (arXiv:2412.00099): keep exact top-J experts, fill remaining K-J
        // slots preferring experts already resident in Tier-1 VRAM, then Tier-2 RAM, within top-M.
        if (kind == KIND_ROUTE_PROBE) {
            const int32_t M = n_used;
            const int32_t K = n_expert_used;
            const int32_t J = std::clamp(cache_route_j, 0, K);
            const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
            const int32_t * vram_slots = g.lru.slot_map[il];
            const int32_t * ram_slots  = g.n_ram_slots > 0 ? g.ram_lru.slot_map[il] : nullptr;
            int32_t * out_chosen = (int32_t *) l.route_chosen->data;

            // experts this batch already needs (every token's exact top-J, then each fill as it is chosen):
            // a later token that reuses one of them costs no extra upload
            const std::vector<uint8_t> * keep = keep_mask_for(il, n_exp);
            auto kept = [keep](int32_t e) {
                return keep == nullptr || ((size_t) e < keep->size() && (*keep)[(size_t) e] != 0);
            };
            std::vector<uint8_t> in_batch(n_exp, 0);
            if (n_tokens > 1) {
                for (int64_t t = 0; t < n_tokens; ++t) {
                    int32_t n_exact = 0;
                    for (int32_t r = 0; r < M && n_exact < J; ++r) {
                        const int32_t e = ids[t * M + r];
                        if (e >= 0 && e < n_exp && kept(e)) {
                            in_batch[e] = 1;
                            n_exact++;
                        }
                    }
                }
            }

            std::vector<uint8_t> taken(n_exp, 0);
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t * cand = ids.data() + t * M;
                int32_t * dst_row    = out_chosen + t * K;
                std::fill(taken.begin(), taken.end(), 0);
                // the J best candidates that pruning allows keep their place (all of the top J without a keep file)
                int32_t n_exact = 0;
                for (int32_t r = 0; r < M && n_exact < J; ++r) {
                    const int32_t e = cand[r];
                    if (e >= 0 && e < n_exp && kept(e)) {
                        dst_row[n_exact++] = e;
                        taken[e] = 1;
                    }
                }
                for (; n_exact < J; ++n_exact) { // fewer than J allowed candidates in the window: take the model's own
                    dst_row[n_exact] = cand[n_exact];
                    if (cand[n_exact] >= 0 && cand[n_exact] < n_exp) {
                        taken[cand[n_exact]] = 1;
                    }
                    stats_keep_violations++;
                }
                for (int32_t k_idx = J; k_idx < K; ++k_idx) {
                    int32_t pick = -1;
                    // 1) Tier-1 VRAM resident within top-M
                    for (int32_t r = J; r < M; ++r) {
                        const int32_t e = cand[r];
                        if (e >= 0 && e < n_exp && !taken[e] && kept(e) && (vram_slots[e] < g.n_slots || in_batch[e])) {
                            pick = e;
                            break;
                        }
                    }
                    // 2) Tier-2 RAM resident within top-M
                    if (pick < 0 && ram_slots != nullptr) {
                        for (int32_t r = J; r < M; ++r) {
                            const int32_t e = cand[r];
                            if (e >= 0 && e < n_exp && !taken[e] && kept(e) && ram_slots[e] >= 0 && ram_slots[e] != g.ram_lru.empty) {
                                pick = e;
                                break;
                            }
                        }
                    }
                    // 3) Fallback to highest-scoring remaining candidate in top-M (an allowed one first)
                    if (pick < 0) {
                        for (int32_t r = 0; r < M; ++r) {
                            const int32_t e = cand[r];
                            if (e >= 0 && e < n_exp && !taken[e] && kept(e)) {
                                pick = e;
                                break;
                            }
                        }
                    }
                    if (pick < 0) {
                        for (int32_t r = 0; r < M; ++r) {
                            const int32_t e = cand[r];
                            if (e >= 0 && e < n_exp && !taken[e]) {
                                pick = e;
                                stats_keep_violations++;
                                break;
                            }
                        }
                    }
                    if (pick < 0) {
                        pick = cand[k_idx];
                    }
                    dst_row[k_idx] = pick;
                    if (pick >= 0 && pick < n_exp) {
                        taken[pick] = 1;
                        in_batch[pick] = 1;
                    }
                    bool in_orig_topk = false;
                    for (int32_t r = 0; r < K; ++r) {
                        if (cand[r] == pick) {
                            in_orig_topk = true;
                            break;
                        }
                    }
                    if (!in_orig_topk) {
                        stats_route_swaps++;
                    }
                    stats_route_slots++;
                }
                stats_route_slots += J;
            }
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            return true;
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        trace_routing(il, ids);
        const int64_t t_planned = ggml_time_us();

        // Record recent experts for decode lookahead prefetch
        if (n_tokens <= 8) {
            l.last_decode_ids = g.lru.uniq;
        }

        // Prefetch mmap experts in parallel when bypassing Tier-2 RAM, AND always prefetch
        // CPU-offloaded misses so AVX kernels never stall on serial 4 KiB page faults.
        if ((!fills.empty() && g.n_ram_slots == 0) || !cpu.empty()) {
            llama_memory_ranges mr;
            const auto add_ranges = [&](const std::vector<moe_cache_lru::fill> & list) {
                for (const ggml_tensor * w : l.experts) {
                    if (!w->data || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) {
                        continue;
                    }
                    const size_t expert_size = w->nb[2];
                    for (size_t i = 0; i < list.size();) {
                        size_t n = 1;
                        while (i + n < list.size() && list[i + n].expert == list[i].expert + (int32_t) n) {
                            n++;
                        }
                        mr.push_back({ (const char *) w->data + list[i].expert*expert_size, n*expert_size });
                        i += n;
                    }
                }
            };
            if (!fills.empty() && g.n_ram_slots == 0) {
                add_ranges(fills);
            }
            if (!cpu.empty()) {
                add_ranges(cpu);
            }
            if (!mr.empty()) {
                llama_prefetch(std::move(mr));
            }
        }

        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts: from Tier-2 RAM (+ parallel pread) when enabled, else host mmap
        const int64_t t_read = ggml_time_us();
        size_t bytes = 0;
        if (!fills.empty() && g.n_ram_slots > 0) {
            const size_t chunk_cap = std::max<size_t>(1, (size_t) g.n_ram_slots / 2);
            std::vector<int32_t> chunk_experts;
            std::vector<int32_t> chunk_ram_slots;
            for (size_t c0 = 0; c0 < fills.size(); c0 += chunk_cap) {
                const size_t c1 = std::min(fills.size(), c0 + chunk_cap);
                chunk_experts.resize(c1 - c0);
                for (size_t i = 0; i < c1 - c0; ++i) {
                    chunk_experts[i] = fills[c0 + i].expert;
                }
                ensure_in_ram(g, il, chunk_experts, n_tokens, chunk_ram_slots);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    const size_t expert_size = l.experts[ip]->nb[2];
                    const uint8_t * slab = g.ram_bank_ptrs[ip];
                    for (size_t k = 0; k < chunk_experts.size(); ) {
                        size_t run = 1;
                        while (k + run < chunk_experts.size() &&
                               chunk_ram_slots[k + run] == chunk_ram_slots[k] + (int32_t) run &&
                               fills[c0 + k + run].slot == fills[c0 + k].slot + (int32_t) run) {
                            run++;
                        }
                        staged_upload(
                            devices[g.id], bank,
                            slab + (size_t) chunk_ram_slots[k] * expert_size,
                            (size_t) fills[c0 + k].slot * expert_size,
                            run * expert_size,
                            g.ram_is_pinned);
                        bytes += run * expert_size;
                        k += run;
                    }
                }
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                    bytes += n*expert_size;
                    i += n;
                }
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        st.us_wait   += t_routed - t_start;
        st.us_plan   += t_planned - t_routed;
        st.us_read   += t_read - t_planned;
        st.us_upload += ggml_time_us() - t_read;
        st.lookups   += 1;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        // Overlap next layer's predicted cold SSD reads while GPU/CPU run this layer
        prefetch_next_layer(il, n_tokens);

        if (pf_mode && n_tokens <= pf_max) {
            prefetch_issue(backend, il, n_tokens);   // KS-CUDA VRAM prefetch of layer il+1's predicted misses
        }

        return true;
    }

    // KS: LLAMA_MOE_TRACE=<path> appends one line per cache lookup:
    // "<layer> <n_ids> <id> <id> ..." in routing order (n_expert_used ids per token).
    // Enough to replay any cache policy offline against the real traffic.
    void trace_routing(int32_t il, const std::vector<int32_t> & ids) {
        static FILE * trace = [] () -> FILE * {
            const char * path = std::getenv("LLAMA_MOE_TRACE");
            if (path == nullptr || path[0] == '\0') {
                return nullptr;
            }
            FILE * f = std::fopen(path, "a");
            if (f == nullptr) {
                LLAMA_LOG_WARN("llama_moe_cache: cannot open LLAMA_MOE_TRACE file %s\n", path);
            } else {
                LLAMA_LOG_INFO("llama_moe_cache: routing trace -> %s\n", path);
            }
            return f;
        }();
        if (trace == nullptr) {
            return;
        }
        static std::mutex mtx;
        std::lock_guard<std::mutex> lock(mtx);
        std::fprintf(trace, "%d %zu", il, ids.size());
        for (int32_t id : ids) {
            std::fprintf(trace, " %d", id);
        }
        std::fputc('\n', trace);
    }

    void get_stats(llama_moe_cache_stats & out) const {
        out.small_hits         = stats_small.hits;
        out.small_misses       = stats_small.misses;
        out.small_upload_bytes = stats_small.bytes;
        out.large_hits         = stats_large.hits;
        out.large_misses       = stats_large.misses;
        out.large_upload_bytes = stats_large.bytes;
        out.copy_experts       = stats_copy.hits;
        out.copy_bytes         = stats_copy.bytes;
        out.ram_hits           = stats_ram_hits;
        out.ram_misses         = stats_ram_misses;
        out.pread_bytes        = stats_pread_bytes;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
            if (std::getenv("LLAMA_MOE_TIMING") != nullptr) {
                LLAMA_LOG_WARN("llama_moe_cache: timing %s: lookups = %zu, wait for card = %.1f s, plan = %.1f s, read = %.1f s, upload = %.1f s\n",
                    name, st.lookups, st.us_wait/1e6, st.us_plan/1e6, st.us_read/1e6, st.us_upload/1e6);
            }
        };
        if (std::getenv("LLAMA_MOE_KEEP_FILE") != nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: keep file: %llu routed picks fell outside it (window had too few allowed experts)\n",
                (unsigned long long) stats_keep_violations);
        }
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stats_ram_hits + stats_ram_misses > 0) {
            const uint64_t ram_total = stats_ram_hits + stats_ram_misses;
            LLAMA_LOG_INFO("llama_moe_cache: Tier-2 RAM: hits = %llu, misses = %llu, hit rate = %.2f%%, parallel pread = %.2f MiB\n",
                (unsigned long long) stats_ram_hits, (unsigned long long) stats_ram_misses,
                100.0 * stats_ram_hits / ram_total, stats_pread_bytes / 1024.0 / 1024.0);
        }
        if (stats_prefetch_issued > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: lookahead prefetch: issued = %llu, hits = %llu (%.1f%%)\n",
                (unsigned long long) stats_prefetch_issued,
                (unsigned long long) stats_prefetch_hits,
                100.0 * stats_prefetch_hits / stats_prefetch_issued);
        }
        if (stats_route_slots > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: CACHE_ROUTE (top-%d sacred, window M=%d): swapped = %llu / %llu slots (%.2f%%)\n",
                cache_route_j, cache_route_m > 0 ? cache_route_m : 2 * n_expert_used,
                (unsigned long long) stats_route_swaps,
                (unsigned long long) stats_route_slots,
                100.0 * stats_route_swaps / stats_route_slots);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, size_t ram_size, const char * heat_file, int32_t prefetch_k, int32_t cache_route_j, int32_t cache_route_m) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, ram_size, heat_file, prefetch_k, cache_route_j, cache_route_m)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used, cpu_part);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::prefetch_graph(int64_t n_tokens) const {
    return pimpl->prefetch_graph(n_tokens);
}

void llama_moe_cache::prefetch_note(int32_t il, ggml_tensor * pred) {
    pimpl->prefetch_note(il, pred);
}

// KS-CUDA host fetch
bool llama_moe_cache::fetch_graph(int64_t n_tokens) const {
    return pimpl->fetch_graph(n_tokens);
}

void llama_moe_cache::fetch_note(int32_t il, const ggml_tensor * slot_map, ggml_tensor * selected) {
    pimpl->fetch_note(il, slot_map, selected);
}

void llama_moe_cache::fetch_begin(int64_t n_tokens) {
    pimpl->fetch_begin(n_tokens);
}

void llama_moe_cache::fetch_end(int64_t n_tokens) {
    pimpl->fetch_end(n_tokens);
}

ggml_tensor * llama_moe_cache::get_cpu_map(int32_t il, int64_t n_tokens) const {
    return pimpl->get_cpu_map(il, n_tokens);
}

int32_t llama_moe_cache::route_cand_count(int32_t il, int64_t n_tokens, int32_t n_expert_used, int32_t n_expert) const {
    return pimpl->route_cand_count(il, n_tokens, n_expert_used, n_expert);
}

ggml_tensor * llama_moe_cache::get_route_probe(int32_t il) const {
    return pimpl->get_route_probe(il);
}

ggml_tensor * llama_moe_cache::get_route_chosen(int32_t il) const {
    return pimpl->get_route_chosen(il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t first, int64_t count, size_t tail_padding) {
    return pimpl->upload_experts(backend, w, dst, first, count, tail_padding);
}

void llama_moe_cache::get_stats(llama_moe_cache_stats & out) const {
    pimpl->get_stats(out);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
