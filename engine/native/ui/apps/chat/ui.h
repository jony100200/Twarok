// KS Twarok headless UI stub (12-21). The upstream chat web UI is not imported into Twarok: KS serves through Ongon and runs
// llama-server with --no-webui. Same interface as upstream ui/apps/chat/ui.h.in with zero embedded assets.
#pragma once
#include <array>
#include <string>
struct llama_ui_asset {
    std::string           name;
    const unsigned char * data;
    std::size_t           size;
    std::string           etag;
    std::string           type;
};
const llama_ui_asset * llama_ui_find_asset(const std::string & name);
bool llama_ui_use_gzip();
const std::array<llama_ui_asset, 0> & llama_ui_get_assets();
