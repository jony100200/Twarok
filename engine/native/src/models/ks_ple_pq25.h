#pragma once
// CPU decoder for packed dense PQ25 per-layer token embeddings.
// Fixed little-endian dictionary trailer and 25-byte rows.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

class ks_ple_pq25_decoder {
public:
    static constexpr size_t base_bytes     = 197128;
    static constexpr size_t residual_bytes = 65552;
    static constexpr size_t book_bytes     = base_bytes + residual_bytes;
    static constexpr size_t trailer_rows   = (book_bytes + 24) / 25;
    static constexpr size_t row_bytes      = 25;
    static constexpr size_t row_dim        = 128;

    explicit ks_ple_pq25_decoder(const uint8_t * book, size_t size) {
        const uint8_t residual_magic[] = {'K','S','R','1','6','2','0','1',0,4,4,0,128,0,0,0};
        if (!book || size != book_bytes || std::memcmp(book, "KSPQ2301", 8) != 0 ||
            std::memcmp(book + base_bytes, residual_magic, 16) != 0) {
            throw std::runtime_error("invalid PQ25 dictionary header");
        }
        size_t pos = 8;
        for (size_t h = 0; h < 16; ++h) {
            unsigned total = 0;
            for (size_t j = 0; j < 32; ++j) {
                if (pos >= base_bytes) {
                    throw std::runtime_error("truncated PQ25 group");
                }
                auto & g = groups[h * 32 + j];
                g.bits = book[pos++];
                if (g.bits != 5 && g.bits != 6) {
                    throw std::runtime_error("invalid PQ25 bit width");
                }
                total += g.bits;
                const size_t count = size_t(1) << g.bits;
                if (pos + 64 + count * 8 > base_bytes) {
                    throw std::runtime_error("truncated PQ25 dictionary");
                }
                for (size_t k = 0; k < 16; ++k) {
                    const auto * p = book + pos + k * 4;
                    const uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                                       (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
                    float f;
                    std::memcpy(&f, &u, 4);
                    if (!std::isfinite(f)) {
                        throw std::runtime_error("invalid PQ25 metric");
                    }
                }
                pos += 64;
                for (size_t k = 0; k < count * 4; ++k) {
                    const float f = half(book + pos);
                    pos += 2;
                    if (!std::isfinite(f)) {
                        throw std::runtime_error("invalid PQ25 center");
                    }
                    g.center[k] = f;
                }
            }
            if (total != 168) {
                throw std::runtime_error("invalid PQ25 head budget");
            }
        }
        if (pos != base_bytes) {
            throw std::runtime_error("invalid PQ25 dictionary suffix");
        }
        pos += 16;
        residual.resize(16 * 4 * 16 * 32);
        for (size_t k = 0; k < residual.size(); ++k) {
            const float f = half(book + pos);
            pos += 2;
            if (!std::isfinite(f) || (k % (16 * 32) < 32 && f != 0.0f)) {
                throw std::runtime_error("invalid PQ25 residual center");
            }
            residual[k] = f;
        }
        if (pos != size) {
            throw std::runtime_error("invalid PQ25 trailer");
        }
    }

    void decode(size_t head, const uint8_t * row, float * out) const {
        if (head >= 16 || !row || !out) {
            throw std::runtime_error("invalid PQ25 row");
        }
        const float scale = half(row);
        if (!std::isfinite(scale) || scale <= 0.0f) {
            throw std::runtime_error("invalid PQ25 scale");
        }
        const unsigned ids[] = {
            unsigned(row[23] & 15), unsigned(row[23] >> 4),
            unsigned(row[24] & 15), unsigned(row[24] >> 4),
        };
        size_t bit = 0;
        for (size_t j = 0; j < 32; ++j) {
            const auto & g = groups[head * 32 + j];
            const size_t i = 2 + bit / 8;
            const unsigned word = unsigned(row[i]) | (unsigned(row[i + 1]) << 8);
            const unsigned id = (word >> (bit % 8)) & ((1u << g.bits) - 1);
            bit += g.bits;
            const size_t off = ((head * 4 + j / 8) * 16 + ids[j / 8]) * 32 + (j % 8) * 4;
            for (size_t k = 0; k < 4; ++k) {
                // Explicit rounded products prevent FMA contraction even if
                // the engine is compiled with contraction enabled.
                volatile float a = scale * g.center[id * 4 + k];
                volatile float b = scale * residual[off + k];
                const float v = a + b;
                if (!std::isfinite(v)) {
                    throw std::runtime_error("nonfinite PQ25 row");
                }
                out[j * 4 + k] = v;
            }
        }
    }

private:
    struct group {
        unsigned bits = 0;
        std::array<float, 256> center{};
    };

    std::array<group, 16 * 32> groups{};
    std::vector<float> residual;

    static float half(const uint8_t * p) {
        const unsigned h = unsigned(p[0]) | (unsigned(p[1]) << 8);
        const unsigned e = (h >> 10) & 31;
        const unsigned m = h & 1023;
        uint32_t bits = (h & 0x8000u) << 16;
        if (e == 31) {
            bits |= 0x7f800000u | (m << 13);
        } else if (e) {
            bits |= ((e + 112) << 23) | (m << 13);
        } else if (m) {
            unsigned n = m;
            int exp = 113;
            while (!(n & 1024)) {
                n <<= 1;
                --exp;
            }
            bits |= (uint32_t(exp) << 23) | ((n & 1023) << 13);
        }
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
};
