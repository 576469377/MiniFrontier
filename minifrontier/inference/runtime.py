"""Shared checkpoint loading and generation for the registered model versions."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from minifrontier.data import chat_tokens, sha256
from minifrontier.inference.history import validate_history
from minifrontier.inference.media_profile import checkpoint_media_profile
from minifrontier.models.factory import build_model, configure_posttraining


@torch.no_grad()
def generate_ids(
    model,
    input_ids,
    *,
    max_new_tokens=64,
    temperature=0.8,
    top_p=0.9,
    vocab_size=None,
    eos_token_id=2,
    return_behavior=False,
    media=None,
    use_cache=True,
):
    if max_new_tokens < 1 or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("invalid generation settings")
    if return_behavior and (temperature != 1 or top_p != 1):
        raise ValueError("behavior traces currently require temperature=1 and top_p=1")
    from minifrontier.training.distributions import action_logits, forbidden_actions

    behavior, action_masks = [], []
    model.eval()
    limit = getattr(
        model.config, "max_position_embeddings", getattr(model.config, "max_seq_len", 0)
    )
    if input_ids.shape[1] + max_new_tokens > limit:
        raise ValueError(f"prompt plus response exceeds context length {limit}")
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    all_ids = input_ids
    cache: Any = None
    if use_cache and model.__class__.__name__ == "MiniInkling2ForCausalLM":
        from minifrontier.models.miniinkling2 import MiniInkling2Cache

        cache = MiniInkling2Cache()
    elif use_cache and model.__class__.__name__ == "MiniFrontier11ForCausalLM":
        from minifrontier.models.minifrontier11 import MiniFrontier11Cache

        cache = MiniFrontier11Cache()
    elif use_cache and model.__class__.__name__ == "MiniFrontier1ForCausalLM":
        from minifrontier.models.minifrontier1 import MiniFrontier1Cache

        cache = MiniFrontier1Cache()
    elif use_cache and model.__class__.__name__ == "MiniQwen4ForCausalLM":
        from minifrontier.models.miniqwen4 import MiniQwen4Cache

        cache = MiniQwen4Cache()
    elif use_cache and model.__class__.__name__ == "MiniKimiK3ForCausalLM":
        from minifrontier.models.minikimik3 import MiniKimiK3Cache

        cache = MiniKimiK3Cache()
    elif use_cache and model.__class__.__name__ == "MiniDeepSeekV4ForCausalLM":
        from minifrontier.models.minideepseekv4 import MiniDeepSeekV4Cache

        cache = MiniDeepSeekV4Cache()
    elif use_cache and model.__class__.__name__ == "MiniDeepSeekV41ForCausalLM":
        from minifrontier.models.minideepseekv41 import MiniDeepSeekV41Cache

        cache = MiniDeepSeekV41Cache()
    current = all_ids
    for _ in range(max_new_tokens):
        # On-policy behavior must use the caller's training precision. Forcing
        # BF16 here silently changed a FP32 policy's sampling distribution.
        precision = (
            contextlib.nullcontext()
            if return_behavior
            else torch.autocast(
                input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda
            )
        )
        with precision:
            extras = {"media": media} if media and (cache is None or cache.length == 0) else {}
            out = (
                model(current, cache=cache, **extras)
                if cache is not None
                else model(all_ids, **extras)
            )
        logits = action_logits(out.logits[:, -1], vocab_size, forbidden_actions(model))
        if temperature == 0:
            token = logits.argmax(-1, keepdim=True)
        else:
            sorted_logits, order = (logits / temperature).sort(descending=True)
            cumulative = sorted_logits.softmax(-1).cumsum(-1)
            remove = cumulative > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            probs = sorted_logits.masked_fill(remove, float("-inf")).softmax(-1)
            token = order.gather(-1, torch.multinomial(probs, 1))
        token = torch.where(finished[:, None], eos_token_id, token)
        if return_behavior:
            logp = logits.log_softmax(-1).gather(-1, token)[:, 0]
            behavior.append(logp.masked_fill(finished, 0))
            action_masks.append(~finished)
        finished |= token[:, 0] == eos_token_id
        all_ids = torch.cat((all_ids, token), dim=1)
        current = token
        if finished.all():
            break
    if return_behavior:
        return all_ids, torch.stack(behavior, 1), torch.stack(action_masks, 1)
    return all_ids


@torch.inference_mode(False)
@torch.no_grad()
def load_checkpoint(path, device="cpu"):
    # Reference caches use the version counters of loaded parameters.
    path = Path(path).resolve()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") == "mf1-export-v1":
        from minifrontier.inference.minifrontier1_export import load_export

        model, tokenizer, metadata = load_export(path, device)
        model.chat_template = metadata["chat_template"]
        return (
            model,
            tokenizer,
            {
                key: metadata[key]
                for key in ("model_name", "stage", "step", "phase", "chat_template")
            },
        )
    tokenizer_path = path.parent / "tokenizer.json"
    if sha256(tokenizer_path) != saved["tokenizer_sha256"]:
        raise ValueError("tokenizer does not match checkpoint")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = build_model(saved["model_name"], saved["config"], phase=saved["phase"])
    model.load_state_dict(saved["model"], strict=True)
    configure_posttraining(model)
    run = saved.get("run_spec", {})
    model.inference_media_profile = checkpoint_media_profile(saved, path)
    model.chat_template = saved.get(
        "chat_template",
        run.get("rollout", {}).get("chat_template", run.get("chat_template", "legacy")),
    )
    return (
        model.to(device).eval(),
        tokenizer,
        dict(
            {key: saved[key] for key in ("model_name", "stage", "step", "phase")},
            chat_template=model.chat_template,
        ),
    )


def respond(
    model,
    tokenizer,
    prompt=None,
    *,
    messages=None,
    chat=True,
    max_new_tokens=64,
    temperature=0.8,
    top_p=0.9,
    draft=None,
    draft_steps=3,
    mode=None,
    effort=None,
    images=None,
    max_image_features=None,
    image_placeholders=None,
    video_frames=None,
    timestamps=None,
    max_video_features=None,
    image_representation="standard",
    min_pixels=None,
    visual_protocol=None,
):
    if messages is not None:
        validate_history(prompt, messages, chat=chat, media=bool(images or video_frames))
    elif not isinstance(prompt, str):
        raise ValueError("provide prompt text or messages")
    inkling_image = (
        bool(images or video_frames) and type(model).__name__ == "MiniInkling2ForCausalLM"
    )
    if (
        chat
        and not inkling_image
        and mode is None
        and effort is None
        and getattr(model, "chat_template", "legacy") == "control-v1"
    ):
        mode, effort = "direct", "low"
    if not chat and (
        mode is not None or effort is not None or ((images or video_frames) and not inkling_image)
    ):
        raise ValueError("controlled/native-media generation currently uses the chat template")
    device = next(model.parameters()).device
    media = None
    mf1_chat = chat and getattr(model, "chat_template", None) == "mf1-control-v1"
    if mf1_chat:
        from minifrontier.inference.minifrontier1 import prepare_prompt

        if effort is not None:
            raise ValueError("MF1 uses direct or thinking mode without an effort slot")
        inputs, media = prepare_prompt(
            model,
            tokenizer,
            prompt,
            messages=messages,
            images=images,
            mode=mode or "direct",
            max_image_features=max_image_features,
            video_frames=video_frames,
            timestamps=timestamps,
            max_video_features=max_video_features,
            image_representation=image_representation,
        )
        ids = inputs[0].tolist()
        inputs = inputs.to(device)
        from minifrontier.multimodal import move

        media = move(media, device)
    elif inkling_image:
        from minifrontier.models.miniinkling2.processing import prepare_image_prompt

        if video_frames or len(images or []) != 1:
            raise ValueError("MiniInkling2 generation accepts one still image")
        if image_representation != "standard" or min_pixels is not None:
            raise ValueError(
                "MiniInkling2 uses native image tiles configured by --max-image-features"
            )
        if not chat and visual_protocol not in (None, "raw-document"):
            raise ValueError("MiniInkling2 completion uses the raw-document visual protocol")
        ids, media, selected_protocol = prepare_image_prompt(
            model,
            tokenizer,
            prompt,
            images[0],
            max_new_tokens=max_new_tokens,
            max_image_features=max_image_features,
            protocol=visual_protocol if chat else "raw-document",
            image_placeholders=image_placeholders,
            mode=mode,
            effort=effort,
        )
        if selected_protocol == "control-v1":
            mode, effort = mode or "direct", effort or "low"
        inputs = torch.tensor([ids], device=device)
    elif images or video_frames:
        from minifrontier.multimodal import LITERAL_VISUAL, VISUAL_CHAT, prepare_record

        model_type = type(model).__name__
        family = {
            "MiniKimiK3ForCausalLM": "minikimik3",
            "MiniQwen4ForCausalLM": "miniqwen4",
            "MiniDeepSeekV41ForCausalLM": "minideepseekv41",
            "MiniDeepSeekV4ForCausalLM": "minideepseekv4",
        }.get(model_type)
        if family is None:
            raise ValueError(
                f"native image generation is not supported by this entry point for {model_type}"
            )
        if (
            family in {"minideepseekv4", "minideepseekv41"}
            and getattr(model, "vision", None) is None
        ):
            raise ValueError(
                f"native image generation requires a trained vision tower for {model_type}"
            )
        profile = getattr(model, "inference_media_profile", {})
        observed = profile.get("visual_prompt_counts", {})
        if visual_protocol is None and len(observed) == 1:
            visual_protocol = next(iter(observed))
        if visual_protocol == "control-v1":
            mode, effort = mode or "direct", effort or "low"
        elif visual_protocol in {"literal-qa", "legacy", "raw-document"}:
            mode, effort = None, None
        encoding = LITERAL_VISUAL if visual_protocol == "literal-qa" else VISUAL_CHAT
        resources: list[dict[str, Any]] = [
            dict(path=str(Path(path).resolve())) for path in images or []
        ]
        if video_frames:
            from PIL import Image

            from minifrontier.data.media_hash import decoded_hashes

            hashes = []
            for path in video_frames:
                with Image.open(path) as frame:
                    hashes.append(decoded_hashes(frame)["rgb_sha256"])
            resources.append(
                dict(
                    kind="video",
                    frames=list(map(str, video_frames)),
                    frame_rgb_sha256=hashes,
                    timestamps=timestamps,
                )
            )
        # Plain questions are literal. Explicit markup can place images inside a turn.
        marked = (
            prompt.startswith("<|image|>") if image_placeholders is None else image_placeholders
        )
        if visual_protocol == "raw-document":
            record = dict(stage="pretrain", text=prompt, media=resources)
        elif not marked or visual_protocol == "literal-qa":
            record = dict(
                stage="sft", visual_question=prompt, mode=mode, effort=effort, media=resources
            )
        else:
            if "<|image|>" not in prompt:
                prompt = "<|image|>" * len(resources) + "\n" + prompt
            record = dict(
                stage="sft",
                mode=mode,
                effort=effort,
                turns=[dict(role="user", content=prompt)],
                media=resources,
            )
        requested_cap = max_video_features if video_frames and not images else max_image_features
        native = prepare_record(
            record,
            tokenizer,
            family,
            max_features=profile.get("image_max_features", 64)
            if requested_cap is None
            else requested_cap,
            min_pixels=profile.get("min_pixels") if min_pixels is None else min_pixels,
            pretrain_encoding=encoding,
            generation_prompt=True,
            patch_size=model.vision.config.patch_size if family == "minideepseekv41" else 14,
            model_vocab_size=model.config.vocab_size,
        ).to(device)
        inputs, media = native.input_ids, native.extras["media"]
        ids = inputs[0].tolist()
    else:
        if messages is not None and any("channel" in turn for turn in messages):
            raise ValueError("channel is an MF1 message field")
        if (
            messages is not None
            and mode is None
            and effort is None
            and any(turn.get("reasoning") for turn in messages)
        ):
            raise ValueError("reasoning history requires the control-v1 template")
        if chat:
            ids = chat_tokens(
                messages if messages is not None else [{"role": "user", "content": prompt}],
                tokenizer,
                generation_prompt=True,
                mode=mode,
                effort=effort,
            )[0]
        elif type(model).__name__ == "MiniInkling2ForCausalLM":
            from minifrontier.data.text import message_tokens

            ids = [1, *message_tokens(prompt, tokenizer)]
        else:
            ids = [1, *tokenizer.encode(prompt).ids]
        inputs = torch.tensor([ids], device=device)
    if draft is None:
        result = generate_ids(
            model,
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            vocab_size=tokenizer.get_vocab_size(),
            media=media,
        )
    else:
        from minifrontier.speculative import generate_speculative

        if temperature != 1 or top_p != 1:
            raise ValueError("the initial speculative sampler requires temperature=1 and top_p=1")
        result, _stats = generate_speculative(
            model,
            draft,
            inputs,
            max_new_tokens=max_new_tokens,
            draft_steps=draft_steps,
            vocab_size=tokenizer.get_vocab_size(),
            media=media,
        )
    response_ids = result[0, len(ids) :].tolist()
    if not mf1_chat and (mode is not None or effort is not None):
        from minifrontier.chat_controls import parse_action

        parsed = parse_action(response_ids, tokenizer)
        if parsed["kind"] == "final":
            return (
                f"<think>{parsed['reasoning']}</think>\n" if parsed["reasoning"] else ""
            ) + parsed["text"]
        return tokenizer.decode(response_ids, skip_special_tokens=False)
    return tokenizer.decode(response_ids, skip_special_tokens=True)
