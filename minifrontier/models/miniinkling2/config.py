"""Capacity-scaled Inkling 2 text decoder configuration."""

import math
from dataclasses import asdict, dataclass

from .vision import InklingVisionConfig


@dataclass
class MiniInkling2Config:
    vocab_size: int = 20000
    hidden_size: int = 256
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 32
    moe_intermediate_size: int = 128
    n_routed_experts: int = 16
    num_experts_per_tok: int = 2
    n_layers_per_attn_res_block: int = 3
    loop_gate_rank: int = 16
    loop_num_passes: int = 3
    loop_layer_index_start: int | None = None
    loop_layer_index_end: int | None = None
    layer_types: tuple[str, ...] | None = None
    sliding_window_size: int = 128
    max_position_embeddings: int = 2048
    conv_kernel_size: int = 4
    d_rel: int = 8
    rel_extent: int = 128
    qk_l2_clip_threshold: float | None = None
    rel_l2_clip_threshold: float = 8.0
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    final_logit_softcapping: float = 30.0
    rms_norm_eps: float = 1e-6
    route_scale: float | None = None
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    pad_token_id: int = 0
    eos_token_id: int = 2
    gradient_checkpointing: bool = False

    vision_config: InklingVisionConfig | None = None
    image_token_id: int | None = None

    def __post_init__(self):
        if isinstance(self.vision_config, dict):
            self.vision_config = InklingVisionConfig(**self.vision_config)
        if self.vision_config is not None and self.image_token_id is None:
            self.image_token_id = self.vocab_size - 1
        if self.loop_layer_index_start is None:
            self.loop_layer_index_start = self.num_hidden_layers // 4
        if self.loop_layer_index_end is None:
            self.loop_layer_index_end = self.num_hidden_layers - self.num_hidden_layers // 4
        if self.route_scale is None:
            self.route_scale = float(self.num_experts_per_tok)
        if self.qk_l2_clip_threshold is None:
            self.qk_l2_clip_threshold = 2 * math.sqrt(self.head_dim)
        if self.layer_types is None:
            # Each production six-layer block ends with one global layer. Keep
            # a mixture of both operators even in a four-layer educational run.
            period = max(2, self.n_layers_per_attn_res_block)
            self.layer_types = tuple(
                "hybrid" if (i + 1) % period == 0 else "hybrid_sliding"
                for i in range(self.num_hidden_layers)
            )
        else:
            self.layer_types = tuple(self.layer_types)
        self.validate()

    def validate(self):
        if (
            min(
                self.hidden_size,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.vocab_size,
                self.loop_num_passes,
                self.loop_gate_rank,
                self.n_layers_per_attn_res_block,
                self.max_position_embeddings,
                self.sliding_window_size,
                self.conv_kernel_size,
                self.d_rel,
                self.rel_extent,
                self.moe_intermediate_size,
            )
            < 1
        ):
            raise ValueError("Inkling dimensions, block sizes and loop count must be positive")
        if self.vision_config is not None and (
            self.image_token_id is None
            or not 0 <= self.image_token_id < self.vocab_size
            or self.image_token_id in {self.pad_token_id, self.eos_token_id}
        ):
            raise ValueError("image token must have a distinct in-vocabulary ID")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must divide into groups of KV heads")
        if not 1 <= self.num_experts_per_tok <= self.n_routed_experts:
            raise ValueError("invalid expert count or top-k")
        start, end = self.loop_layer_index_start, self.loop_layer_index_end
        if start is None or end is None or not 0 < start < end < self.num_hidden_layers:
            raise ValueError("the prelude, loop core and coda must each contain layers")
        if any(i % self.n_layers_per_attn_res_block for i in (start, end)):
            raise ValueError("the loop core must start and end on block boundaries")
        if (
            self.layer_types is None
            or len(self.layer_types) != self.num_hidden_layers
            or not set(self.layer_types) <= {"hybrid", "hybrid_sliding"}
        ):
            raise ValueError("supply one hybrid or hybrid_sliding attention type per layer")
        if (
            not 0 <= self.pad_token_id < self.vocab_size
            or not 0 <= self.eos_token_id < self.vocab_size
        ):
            raise ValueError("special token ID outside vocabulary")

    def upstream_config(self):
        """Keyword arguments for Transformers Inkling2LoopTextConfig parity checks."""
        values = asdict(self)
        for field in ("gradient_checkpointing", "vision_config", "image_token_id"):
            values.pop(field)
        values.update(
            layer_types=list(self.layer_types or ()),
            unpadded_vocab_size=self.vocab_size,
            swa_head_dim=self.head_dim,
            swa_num_attention_heads=self.num_attention_heads,
            swa_num_key_value_heads=self.num_key_value_heads,
            tie_word_embeddings=False,
        )
        return values
