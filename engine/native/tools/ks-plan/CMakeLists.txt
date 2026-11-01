set(TARGET llama-ks-plan)

add_executable(${TARGET} ks-plan.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
