#pragma once

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

// One additional stateless FFN pass at a middle trunk layer. Disabled by default.
struct ks_qwen4_ffn_refine {
    int32_t layer = -1;
    float scale = 0.0f;

    bool enabled() const { return layer >= 0; }

    static ks_qwen4_ffn_refine parse(const char * value, uint32_t layers) {
        if (value == nullptr || *value == '\0') {
            return {};
        }

        const std::string_view input(value);
        const auto separator = input.find(':');
        if (separator == std::string_view::npos) {
            throw std::invalid_argument("KS_QWEN4_FFN_REFINE expects layer:percent");
        }

        uint32_t layer_id = 0;
        uint32_t percent = 0;
        const char * begin = input.data();
        const char * middle = begin + separator;
        const char * end = begin + input.size();
        const auto a = std::from_chars(begin, middle, layer_id);
        const auto b = std::from_chars(middle + 1, end, percent);
        if (a.ec != std::errc{} || a.ptr != middle || b.ec != std::errc{} || b.ptr != end ||
                layers < 3 || layer_id == 0 || layer_id >= layers - 1 ||
                layer_id > INT32_MAX || percent == 0 || percent > 100) {
            throw std::invalid_argument("KS_QWEN4_FFN_REFINE requires a middle trunk layer and 1..100 percent");
        }

        return {static_cast<int32_t>(layer_id), static_cast<float>(percent) / 100.0f};
    }
};
