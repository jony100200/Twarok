# KS Twarok headless UI stub: provides the llama-ui library and llama-ui-assets target that tools/server expects, with no web assets
# and no download step (upstream fetches prebuilt UI assets from Hugging Face at build time).
add_library(llama-ui STATIC ui.cpp)
target_include_directories(llama-ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(llama-ui PUBLIC cxx_std_17)
add_custom_target(llama-ui-assets)
