"""Native eager image encoder and projector adapted from Hugging Face Transformers.

Source and modifications are documented in SOURCES.md beside this module.
"""
# Copyright 2026 the HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class InklingVisionConfig:
    hidden_size: int = 96
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    patch_size: int = 8
    spatial_merge_size: int = 2
    posemb_grid_size: int = 8
    intermediate_size: int = 384
    projection_hidden_dim: int = 256
    projector_bias: bool = False
    layer_norm_eps: float = 1e-5
    layer_scale_init_value: float = 0.1
    rope_theta: float = 10000.0

    def __post_init__(self):
        if min(
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.patch_size,
            self.spatial_merge_size,
            self.posemb_grid_size,
            self.intermediate_size,
            self.projection_hidden_dim,
        ) < 1 or self.hidden_size % (4 * self.num_attention_heads):
            raise ValueError("vision dimensions must be positive and permit paired axial RoPE")


def rotate_pairwise(x):
    """Rotates each interleaved channel pair `(x1, x2)` to `(-x2, x1)`."""
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_pairwise(q) * sin)
    k_embed = (k * cos) + (rotate_pairwise(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, hidden, rotary):
        shape = (hidden.shape[0], self.num_heads, -1)
        q, k = apply_rotary_pos_emb_vision(
            self.q_proj(hidden).view(shape), self.k_proj(hidden).view(shape), *rotary
        )
        v = self.v_proj(hidden).view(shape)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        )
        return self.out_proj(attn.transpose(0, 1).reshape_as(hidden))


class VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden):
        return self.fc2(F.gelu(self.fc1(hidden)))


class VisionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = VisionAttention(config)
        self.mlp = VisionMLP(config)
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lambda_1 = nn.Parameter(config.layer_scale_init_value * torch.ones(config.hidden_size))
        self.lambda_2 = nn.Parameter(config.layer_scale_init_value * torch.ones(config.hidden_size))

    def forward(self, hidden, rotary):
        hidden = hidden + self.lambda_1 * self.self_attn(self.layernorm_before(hidden), rotary)
        return hidden + self.lambda_2 * self.mlp(self.layernorm_after(hidden))


class VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Linear(3 * config.patch_size**2, config.hidden_size, bias=False)
        self.position_embedding = nn.Embedding(config.posemb_grid_size**2, config.hidden_size)
        self.class_embedding = nn.Parameter(torch.empty(config.hidden_size))
        self.cls_position_embedding = nn.Parameter(torch.empty(config.hidden_size))
        nn.init.normal_(self.class_embedding, std=0.02)
        nn.init.normal_(self.cls_position_embedding, std=0.02)

    def forward(self, pixels, height, width):
        c = self.config
        merge, patch = c.spatial_merge_size, c.patch_size
        # Within each language-token tile the constituent ViT patches are row-major.
        patches = pixels.reshape(-1, merge, patch, merge, patch, 3).transpose(2, 3)
        vision = self.patch_embedding(patches.reshape(-1, patch**2 * 3))
        pos = self.position_embedding.weight.T.reshape(
            1, c.hidden_size, c.posemb_grid_size, c.posemb_grid_size
        )
        pos = F.interpolate(
            pos.float(), size=(height * merge, width * merge), mode="bilinear", align_corners=False
        )
        row, col = torch.meshgrid(
            torch.arange(height * merge, device=pixels.device),
            torch.arange(width * merge, device=pixels.device),
            indexing="ij",
        )
        coords = (
            torch.stack((row, col), -1)
            .reshape(height, merge, width, merge, 2)
            .transpose(1, 2)
            .reshape(-1, 2)
        )
        vision = vision + pos[0, :, coords[:, 0], coords[:, 1]].T.to(vision.dtype)
        cls = (self.class_embedding + self.cls_position_embedding).to(vision.dtype)
        return torch.cat((cls[None], vision)), F.pad(coords + 1, (0, 0, 1, 0))


class VisionMerger(nn.Module):
    def __init__(self, config, text_hidden_size):
        super().__init__()
        self.linear_1 = nn.Linear(
            config.spatial_merge_size**2 * config.hidden_size,
            config.projection_hidden_dim,
            bias=config.projector_bias,
        )
        self.linear_2 = nn.Linear(
            config.projection_hidden_dim, text_hidden_size, bias=config.projector_bias
        )

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(x)))


class InklingVision(nn.Module):
    """Run each image independently, as in upstream's non-packed eager attention."""

    def __init__(self, config, text_hidden_size):
        super().__init__()
        self.config = config
        self.embeddings = VisionEmbeddings(config)
        self.pre_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(VisionLayer(config) for _ in range(config.num_hidden_layers))
        self.merger = VisionMerger(config, text_hidden_size)

    def forward(self, pixels, grid_thw):
        if grid_thw.shape != (1, 3):
            raise ValueError("supply one image grid per media span")
        time, height, width = grid_thw[0].tolist()
        tile = self.config.patch_size * self.config.spatial_merge_size
        if (
            time != 1
            or min(height, width) < 1
            or tuple(pixels.shape) != (height * width, tile, tile, 3)
        ):
            raise ValueError("incompatible image tiles and language-token grid")
        pixels = pixels.to(self.embeddings.patch_embedding.weight)
        hidden, coords = self.embeddings(pixels, height, width)
        hidden = self.pre_layernorm(hidden)
        dim = self.config.hidden_size // self.config.num_attention_heads // 2
        inv = self.config.rope_theta ** (
            -torch.arange(0, dim, 2, device=pixels.device, dtype=torch.float32) / dim
        )
        angles = (coords.flip(-1).unsqueeze(-1) * inv).flatten(1).repeat_interleave(2, -1)
        rotary = angles.cos(), angles.sin()
        for layer in self.layers:
            hidden = layer(hidden, rotary)
        merged = hidden[1:].reshape(height * width, -1)
        return (self.merger(merged),)
