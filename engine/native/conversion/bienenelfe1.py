from __future__ import annotations

from .afmoe import AfmoeModel
from .base import ModelBase, gguf


@ModelBase.register("Bienenelfe1ForCausalLM", "Kolibri1ForCausalLM")
@ModelBase.example("Aleph-Alpha/Bienenelfe-1")
class Bienenelfe1Model(AfmoeModel):
    model_arch = gguf.MODEL_ARCH.BIENENELFE1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # AfmoeModel reads these keys, this config stores the same values under other names
        self.hparams["num_shared_experts"] = 1
        self.hparams["route_norm"] = bool(self.hparams.get("norm_topk_prob", False))
        self.hparams["intermediate_size"] = self.hparams["moe_intermediate_size"]

    def set_gguf_parameters(self):
        layer_types = self.hparams["layer_types"]
        if len(layer_types) != self.block_count:
            raise ValueError(f"layer_types has {len(layer_types)} entries, expected {self.block_count}")
        unknown = set(layer_types) - {"sliding_attention", "full_attention"}
        if unknown:
            raise ValueError(f"Unsupported Kolibri 1 layer_types: {sorted(unknown)}")
        sliding_window = self.hparams.get("sliding_window")
        if not sliding_window or sliding_window <= 0:
            raise ValueError(f"Kolibri 1 needs a positive sliding_window, got {sliding_window}")

        super().set_gguf_parameters()
        self.gguf_writer.add_expert_shared_feed_forward_length(self.hparams["shared_expert_intermediate_size"])
        self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in layer_types])
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
