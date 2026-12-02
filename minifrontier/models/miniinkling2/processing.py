"""Prepare raster-ordered Inkling 2 image tiles with an optional local size budget."""

import math

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def process_image(image, *, patch_size=8, spatial_merge_size=2, max_features=None):
    tile = patch_size * spatial_merge_size
    if not isinstance(image, Image.Image) or tile < 1:
        raise ValueError("expected a PIL image and positive tile size")
    if max_features is not None:
        if max_features < 1:
            raise ValueError("image budget must be positive")
        # Scale down only when the padded token grid exceeds the explicit budget.
        while math.ceil(image.width / tile) * math.ceil(image.height / tile) > max_features:
            w, h = image.size
            ratio = min(0.95, math.sqrt(max_features / (math.ceil(w / tile) * math.ceil(h / tile))))
            image = image.resize(
                (max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.BICUBIC
            )
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = torch.from_numpy(np.array(image.convert("RGBA"))).to(torch.int32)
        y, x = torch.meshgrid(torch.arange(image.height), torch.arange(image.width), indexing="ij")
        background = torch.where((x // 8 + y // 8) % 2 == 0, 204, 153).unsqueeze(-1)
        alpha = rgba[..., 3:]
        rgb = (rgba[..., :3] * alpha + background * (255 - alpha) + 127) // 255
    else:
        rgb = torch.from_numpy(np.array(image.convert("RGB")))
    h, w = rgb.shape[:2]
    rows, cols = math.ceil(h / tile), math.ceil(w / tile)
    rgb = F.pad(rgb.float().permute(2, 0, 1), (0, cols * tile - w, 0, rows * tile - h), value=-1)
    normalized = (rgb / 255.0 - 0.5) / 0.5
    patches = (
        normalized.reshape(3, rows, tile, cols, tile)
        .permute(1, 3, 2, 4, 0)
        .reshape(-1, tile, tile, 3)
    )
    return {
        "patches": patches,
        "feature_count": rows * cols,
        "grid_thw": torch.tensor([[1, rows, cols]]),
    }


def prepare_image_prompt(
    model,
    tokenizer,
    prompt,
    image,
    *,
    max_new_tokens,
    max_image_features=None,
    protocol=None,
    image_placeholders=None,
    mode=None,
    effort=None,
):
    """Serialize one local checkpoint prompt, reserving context for the response.

    A raw document prefix is the default when the checkpoint has no bound
    visual prompt profile. A profile may select the repository's literal QA,
    legacy role tokens, or control-v1 chat encoding used by its training data.
    """
    from minifrontier.multimodal import LITERAL_VISUAL, VISUAL_CHAT, pretraining_tokens

    config = model.config
    if model.vision is None:
        raise ValueError(
            "this MiniInkling2 checkpoint is text-only; image input requires vision_config"
        )
    profile = getattr(model, "inference_media_profile", {})
    observed = profile.get("visual_prompt_counts", {})
    if protocol is None:
        if len(observed) > 1:
            raise ValueError("checkpoint has multiple visual templates; choose --visual-protocol")
        protocol = next(iter(observed), "raw-document")
    if protocol not in {"raw-document", "literal-qa", "legacy", "control-v1"}:
        raise ValueError(f"unknown MiniInkling2 visual protocol: {protocol}")
    if protocol != "control-v1" and (mode or effort):
        raise ValueError("mode and effort require the control-v1 visual template")

    marker = "<|image|>"
    marked = prompt.startswith(marker) if image_placeholders is None else image_placeholders
    if marked:
        if not prompt.startswith(marker) or prompt.count(marker) != 1:
            raise ValueError("MiniInkling2 accepts one image marker at the start of the prompt")
        prompt = prompt[len(marker) :]
    if protocol == "raw-document":
        # Tokenize the literal text separately, so user text cannot create a
        # second structural image span by spelling a special-token name.
        from minifrontier.data.text import message_tokens

        ids = [1, 7, *message_tokens(prompt, tokenizer)]
        start = 1
    else:
        encoding = LITERAL_VISUAL if protocol == "literal-qa" else VISUAL_CHAT
        record = {"visual_question": prompt, "media": [{}]}
        if protocol == "control-v1":
            record.update(mode=mode or "direct", effort=effort or "low")
        ids, _ = pretraining_tokens(record, tokenizer, encoding=encoding, generation_prompt=True)
        start = 1 if protocol == "literal-qa" else ids.index(4) + 1
    if ids[start] != 7:
        raise ValueError("visual template failed to produce its structural image marker")
    if config.image_token_id in ids[:start] or config.image_token_id in ids[start + 1 :]:
        raise ValueError(
            "image placeholder ID collides with the tokenized prompt; reserve a unique image token"
        )
    available = config.max_position_embeddings - max_new_tokens - (len(ids) - 1)
    cap = (
        max_image_features
        if max_image_features is not None
        else profile.get("image_max_features", 64)
    )
    if min(cap, available) < 1:
        raise ValueError("insufficient image-token budget after reserving prompt and response")
    with Image.open(image) as pil:
        span = process_image(
            pil,
            patch_size=config.vision_config.patch_size,
            spatial_merge_size=config.vision_config.spatial_merge_size,
            max_features=min(cap, available),
        )
    count = span["feature_count"]
    ids[start : start + 1] = [config.image_token_id] * count
    return ids, [dict(span, batch_index=0, start=start)], protocol
