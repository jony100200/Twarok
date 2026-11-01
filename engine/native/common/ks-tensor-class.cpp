#include "ks-tensor-class.h"

namespace ks {

const char * tensor_class_name(tensor_class c) {
    switch (c) {
        case tensor_class::dense_compute:        return "DENSE_COMPUTE";
        case tensor_class::routed_expert:        return "ROUTED_EXPERT";
        case tensor_class::lookup_table:         return "LOOKUP_TABLE";
        case tensor_class::kv_cache:              return "KV_CACHE";
        case tensor_class::recurrent_state:       return "RECURRENT_STATE";
        case tensor_class::vision_encoder:        return "VISION_ENCODER";
        case tensor_class::multimodal_projector:  return "MULTIMODAL_PROJECTOR";
        case tensor_class::text_encoder:          return "TEXT_ENCODER";
        case tensor_class::diffusion_block:       return "DIFFUSION_BLOCK";
        case tensor_class::vae:                    return "VAE";
        case tensor_class::video_decoder:          return "VIDEO_DECODER";
        case tensor_class::audio_component:        return "AUDIO_COMPONENT";
        case tensor_class::temp_workspace:         return "TEMP_WORKSPACE";
    }
    return "UNKNOWN";
}

tier default_preferred_tier(tensor_class c) {
    switch (c) {
        case tensor_class::lookup_table:
            return tier::nvme;
        case tensor_class::temp_workspace:
            return tier::pinned_ram;
        default:
            return tier::vram;
    }
}

int eviction_priority(tensor_class c) {
    switch (c) {
        case tensor_class::temp_workspace:         return 0;
        case tensor_class::lookup_table:            return 1;
        case tensor_class::routed_expert:           return 2;
        case tensor_class::vision_encoder:          return 3;
        case tensor_class::multimodal_projector:    return 3;
        case tensor_class::text_encoder:            return 3;
        case tensor_class::video_decoder:           return 3;
        case tensor_class::audio_component:         return 3;
        case tensor_class::vae:                      return 4;
        case tensor_class::diffusion_block:          return 5;
        case tensor_class::dense_compute:            return 5;
        case tensor_class::kv_cache:                 return 6;
        case tensor_class::recurrent_state:          return 7;
    }
    return 0;
}

} // namespace ks
