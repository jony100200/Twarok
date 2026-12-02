# Acknowledgements

Thank you to the open-source projects, researchers and contributors whose work made Twarok possible.

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml, the engine everything here stands on. Twarok uses a pinned native fork; its exact source revision is recorded in the native source lock.
- Intel's oneAPI, Level Zero and Arc driver teams, and the Arc community benchmarks that set the bar.
- [Avalon](https://github.com/freriadoc/Avalon), [Strata](https://github.com/Niko1221/Strata) and [Project Maya](https://github.com/mw00/project-maya), for showing what one model, one card and one honest number can do.
- The model authors whose GGUFs were used for measurement.

- AirLLM and Evan Ovadia, Basalt, and FreeToken, for research and engineering ideas on batching, calibration and hardware measurement.
- OpenJev and Treg, for the ideas of bounded decision scoring and task-first capability discovery.

Twarok builds on a maintained llama.cpp/ggml native engine. The native source tree retains its original notices and provenance; see `engine/README.md` for the source inventory.
