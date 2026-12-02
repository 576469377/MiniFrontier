"""Capacity-scaled Inkling 2 decoder, with weights shared across depth."""

from typing import cast

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from minifrontier.models.common import CausalLMOutput, insert_media_embeddings, validate_batch
from minifrontier.training.losses import causal_lm_loss

from . import layers as ops
from .cache import MiniInkling2Cache
from .config import MiniInkling2Config
from .vision import InklingVision


def _attention_layout(positions, valid, window, dtype):
    start = 0 if window is None else max(0, valid.size(1) - positions.numel() - window + 1)
    keys = torch.arange(start, valid.size(1), device=positions.device)
    distance = positions[:, None] - keys[None, :]
    visible = valid[:, None, None, start:] & (distance >= 0)
    if window is not None:
        visible = visible & (distance < window)
    mask = torch.zeros(visible.shape, device=visible.device, dtype=dtype)
    return mask.masked_fill_(~visible, torch.finfo(dtype).min), distance


class InklingTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = ops.Inkling2LoopNormedEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, config.rms_norm_eps
        )
        self.norm = ops.Inkling2LoopRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.final_input = ops.Inkling2LoopBlockAttentionResidual(config)
        self.message_input = ops.Inkling2LoopMessageAttentionResidual(config)
        classes = {
            (True, False): ops.Inkling2LoopSlidingDecoderLayer,
            (False, False): ops.Inkling2LoopFullDecoderLayer,
            (True, True): ops.Inkling2LoopSlidingLoopDecoderLayer,
            (False, True): ops.Inkling2LoopFullLoopDecoderLayer,
        }
        self.layers = nn.ModuleList(
            classes[
                typ == "hybrid_sliding",
                config.loop_layer_index_start <= i < config.loop_layer_index_end,
            ](config, i)
            for i, typ in enumerate(config.layer_types)
        )
        self.config = config

    def forward(self, embedded, valid, passes, cache=None):
        config = self.config
        previous = valid.size(1) - embedded.size(1)
        positions = torch.arange(previous, valid.size(1), device=embedded.device)
        layouts = {
            "full_attention": _attention_layout(positions, valid, None, embedded.dtype),
            "sliding_attention": _attention_layout(
                positions, valid, config.sliding_window_size, embedded.dtype
            ),
        }
        current_mask = valid[:, previous:]

        def run_layers(first, last, hidden, blocks, *, messages=None, offset=0):
            for idx in range(first, last):
                layer = self.layers[idx]
                mask, distance = layouts[cast(str, layer.attention_type)]
                args: tuple[torch.Tensor, ...] = (hidden, blocks)
                if messages is not None:
                    args += (self.message_input(*messages, idx - first),)
                if cache is not None and layer.attention_type == "sliding_attention":
                    cache._windows[idx + offset] = config.sliding_window_size
                kwargs = dict(
                    attention_mask=mask,
                    relative_distance=distance,
                    position_ids=positions.unsqueeze(0),
                    conv_mask=current_mask,
                    cache=cache,
                    cache_offset=offset,
                )
                if self.training and config.gradient_checkpointing:
                    new_hidden = checkpoint(layer, *args, use_reentrant=False, **kwargs)
                else:
                    new_hidden = layer(*args, **kwargs)
                if layer.is_block_boundary:
                    blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
                hidden = new_hidden
            return hidden, blocks

        start, end = config.loop_layer_index_start, config.loop_layer_index_end
        empty = embedded.new_empty(*embedded.shape[:-1], 0, embedded.shape[-1])
        prelude, initial_blocks = run_layers(0, start, embedded, empty)
        hidden, blocks = run_layers(start, end, prelude, initial_blocks)
        for pass_id in range(1, passes):
            messages = (blocks[..., initial_blocks.shape[-2] + 1 :, :], hidden)
            offset = len(self.layers) + (pass_id - 1) * (end - start) - start
            hidden, blocks = run_layers(
                start, end, prelude, initial_blocks, messages=messages, offset=offset
            )
        hidden, blocks = run_layers(end, len(self.layers), hidden, blocks)
        return self.norm(self.final_input(blocks, hidden)[0]).to(embedded.dtype)


class MiniInkling2ForCausalLM(nn.Module):
    source_revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    training_ready = True
    cache_implementation = "per-visit-kv-and-convolution"

    def __init__(self, config: MiniInkling2Config, *, training_phase="dense_pretrain"):
        super().__init__()
        self.config = config
        self.model = InklingTextModel(config)
        self.vision = (
            InklingVision(config.vision_config, config.hidden_size)
            if config.vision_config
            else None
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logit_softcap = ops.Inkling2LoopSoftcap(config.final_logit_softcapping)
        self.configure_training_phase(training_phase)
        self.apply(self._initialize)

    @torch.no_grad()
    def _initialize(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(module.weight, std=std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                module.weight[module.padding_idx].zero_()
        elif isinstance(module, ops.Inkling2LoopRelativePositionBias):
            nn.init.normal_(module.proj, std=std)
        elif isinstance(module, ops.Inkling2LoopExperts):
            nn.init.normal_(module.gate_up_proj, std=std)
            nn.init.normal_(module.down_proj, std=std)
        elif isinstance(module, ops.Inkling2LoopTopKRouter):
            nn.init.normal_(module.weight, std=std)
        elif isinstance(module, ops.Inkling2LoopMessageGate):
            # Initially each pass sees the prelude unchanged. Keep down_proj
            # random so both zero-initialized output projections receive gradients.
            nn.init.zeros_(module.forget_gate_proj.weight)
            nn.init.zeros_(module.message_gate_proj.weight)

    def configure_training_phase(self, phase):
        if phase not in ("dense_pretrain", "posttrain", "sft"):
            raise ValueError(f"unsupported MiniInkling2 stage: {phase}")
        self.training_phase = phase

    def new_cache(self):
        return MiniInkling2Cache()

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        *,
        inputs_embeds=None,
        return_logits=True,
        return_hidden=False,
        loop_passes=None,
        cache=None,
        media=None,
    ):
        if media and self.vision is None:
            raise ValueError("this text configuration does not accept media")
        labels = validate_batch(input_ids, self.config, attention_mask, labels)
        passes = self.config.loop_num_passes if loop_passes is None else loop_passes
        if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
            raise ValueError("loop_passes must be a positive integer")
        if cache is not None and (self.training or labels is not None):
            raise ValueError("incremental cache is for inference only")
        valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask.bool()
        )
        pending = None if cache is None else cache.stage(self, passes)
        if pending is not None and pending.length:
            if valid.shape[0] != pending.valid.shape[0] or valid.device != pending.valid.device:
                raise ValueError("cache batch or device changed")
            valid = torch.cat((pending.valid, valid), dim=1)
            if ((~valid[:, :-1]) & valid[:, 1:]).any():
                raise ValueError(
                    "cache append requires contiguous valid tokens followed by right padding"
                )
        if valid.size(1) > self.config.max_position_embeddings:
            raise ValueError("sequence exceeds configured context")
        embedded = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if embedded.shape != (*input_ids.shape, self.config.hidden_size):
            raise ValueError("inputs_embeds must match input_ids and hidden width")
        if self.vision is not None:
            embedded, image_mask = insert_media_embeddings(
                input_ids, embedded, media, self.vision, self.config.image_token_id
            )
            if labels is not None and labels[image_mask].ne(-100).any():
                raise ValueError("image placeholders must be excluded from the language loss")
        hidden = self.model(embedded, valid, passes, pending)
        logits = (
            self.logit_softcap(self.lm_head(hidden).float())
            if labels is not None or return_logits
            else None
        )
        loss = causal_lm_loss(logits, labels) if labels is not None and logits is not None else None
        if pending is not None:
            pending.length = valid.shape[1]
            pending.valid = valid.detach().clone()
            cache.commit(pending)
        return CausalLMOutput(
            logits=logits if return_logits else None,
            loss=loss,
            lm_loss=loss,
            hidden_states=hidden if return_hidden else None,
        )
