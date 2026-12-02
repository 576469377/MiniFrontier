"""Architectural regression tests for the depth-shared Inkling 2 implementation."""

import pytest
import torch
from PIL import Image

from minifrontier.models.miniinkling2 import MiniInkling2Config, MiniInkling2ForCausalLM
from minifrontier.models.miniinkling2.processing import process_image


def tiny_config(**overrides):
    values = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 24,
        "n_layers_per_attn_res_block": 1,
        "loop_gate_rank": 8,
        "sliding_window_size": 4,
        "d_rel": 4,
        "rel_extent": 8,
        "max_position_embeddings": 16,
    }
    return MiniInkling2Config(**(values | overrides))


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_shared_layers_have_independent_incremental_states(passes):
    torch.manual_seed(13)
    model = MiniInkling2ForCausalLM(tiny_config()).eval()
    # The source training recipe initially shuts the message path. Exercise
    # nonzero gates so the visits actually differ during this cache check.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "message_gate_proj.weight" in name:
                parameter.normal_(std=0.04)
        ids = torch.randint(3, 64, (2, 13))
        reference = model(ids, loop_passes=passes).logits
        cache = model.new_cache()
        observed = torch.cat(
            [
                model(part, cache=cache, loop_passes=passes).logits
                for part in ids.split([5, 2, 5, 1], 1)
            ],
            1,
        )
        torch.testing.assert_close(observed, reference, atol=2e-6, rtol=2e-5)
        assert len(cache.kv) == 4 + 2 * (passes - 1)
        assert len(cache.conv) == 4 * len(cache.kv)
        assert cache.length == 13
        assert cache.kv[0][0].shape[2] == 3
        with pytest.raises(ValueError, match="loop count"):
            model(ids[:, :1], cache=cache, loop_passes=passes + 1)
        assert cache.length == 13


def test_training_gradients_and_future_token_isolation():
    torch.manual_seed(39)
    model = MiniInkling2ForCausalLM(tiny_config(gradient_checkpointing=True))
    ids = torch.randint(3, 64, (2, 8))
    mask = torch.tensor([[1] * 8, [1] * 5 + [0] * 3])
    labels = ids.masked_fill(~mask.bool(), -100)
    result = model(ids, labels=labels, attention_mask=mask)
    result.loss.backward()
    assert model.model.layers[1].q_message_gate.message_gate_proj.weight.grad.norm() > 0
    assert model.model.layers[1].mlp.experts.gate_up_proj.grad.norm() > 0
    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 64
    torch.testing.assert_close(
        model(changed, attention_mask=mask).logits[:, :5], result.logits[:, :5]
    )


def test_image_features_train_and_cache_on_prefill():
    torch.manual_seed(47)
    config = tiny_config(vision_config={"hidden_size": 32, "num_hidden_layers": 1, "patch_size": 4})
    model = MiniInkling2ForCausalLM(config)
    batch = process_image(Image.new("RGB", (13, 11), "red"), patch_size=4)
    span = {"batch_index": 0, "start": 1, **batch}
    ids = torch.tensor([[3] + [config.image_token_id] * batch["feature_count"] + [4, 5]])
    labels = ids.masked_fill(ids.eq(config.image_token_id), -100)
    out = model(ids, media=[span], labels=labels)
    out.loss.backward()
    assert model.vision.embeddings.patch_embedding.weight.grad.norm() > 0
    with pytest.raises(ValueError, match="missing"):
        model(ids)
    with pytest.raises(ValueError, match="language loss"):
        model(ids, media=[span], labels=ids)
    with torch.no_grad():
        model.eval()
        cache = model.new_cache()
        model(ids[:, :-1], media=[span], cache=cache)
        torch.testing.assert_close(
            model(ids[:, -1:], cache=cache).logits, out.logits[:, -1:], atol=2e-6, rtol=2e-5
        )


def test_huggingface_text_weights_logits_and_gradients():
    """Optional external parity check. Needs transformers>=5.24.1, no weights download."""
    transformers = pytest.importorskip("transformers", minversion="5.24.1")
    torch.manual_seed(22)
    config = tiny_config()
    upstream = transformers.Inkling2LoopTextConfig(**config.upstream_config())
    upstream._attn_implementation = "eager"
    reference = transformers.Inkling2LoopForCausalLM(upstream).eval()
    model = MiniInkling2ForCausalLM(config).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.tensor([[4, 5, 3, 16, 2, 26, 34, 1, 8]])
    expected = reference(ids, use_cache=False, labels=ids)
    actual = model(ids, labels=ids)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    local = dict(model.named_parameters())
    for name, weight in reference.named_parameters():
        if weight.grad is not None:
            torch.testing.assert_close(local[name].grad, weight.grad, atol=2e-6, rtol=2e-5)


def test_huggingface_pixel_tiles_and_vision_features():
    """Optional matched-weight check of RGB conversion, padding, positions and the vision encoder."""
    from dataclasses import asdict

    import numpy as np

    transformers = pytest.importorskip("transformers", minversion="5.24.1")
    pytest.importorskip("torchvision")
    torch.manual_seed(8)
    config = tiny_config(
        vision_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "patch_size": 4,
            "posemb_grid_size": 5,
            "projection_hidden_dim": 32,
        }
    )
    model = MiniInkling2ForCausalLM(config).eval()
    values = asdict(config.vision_config)
    theta = values.pop("rope_theta")
    upstream = transformers.Inkling2VisionConfig(
        **values,
        text_hidden_size=config.hidden_size,
        rope_parameters={"rope_type": "axial", "rope_theta": theta},
    )
    upstream._attn_implementation = "eager"
    reference = transformers.Inkling2VisionModel(upstream).eval()
    model.vision.load_state_dict(reference.state_dict(), strict=True)
    image = Image.fromarray(np.random.default_rng(12).integers(0, 256, (23, 17, 4), dtype=np.uint8))
    processor = transformers.Inkling2ImageProcessor(size={"height": 8, "width": 8})
    expected = processor(images=[image], return_tensors="pt")
    actual = process_image(image, patch_size=4)
    torch.testing.assert_close(actual["patches"], expected.pixel_values)
    torch.testing.assert_close(actual["grid_thw"], expected.image_grid_thw)
    with torch.no_grad():
        ours = model.vision(actual["patches"], actual["grid_thw"])[0]
        theirs = reference(**expected).pooler_output
    torch.testing.assert_close(ours, theirs, atol=2e-6, rtol=2e-5)


def test_checkpoint_image_generation_uses_serialized_template_and_budget(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from minifrontier.data.text import SPECIAL_TOKENS
    from minifrontier.inference.runtime import respond
    from minifrontier.models.miniinkling2.processing import prepare_image_prompt

    vocab = {
        word: index for index, word in enumerate([*SPECIAL_TOKENS, "<|image|>", "color", "<unk>"])
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([*SPECIAL_TOKENS, "<|image|>"])
    path = tmp_path / "color.png"
    Image.new("RGB", (17, 22), "red").save(path)
    model = MiniInkling2ForCausalLM(
        tiny_config(
            image_token_id=7,
            vision_config={
                "patch_size": 4,
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "projection_hidden_dim": 32,
            },
        )
    ).eval()
    ids, spans, protocol = prepare_image_prompt(model, tokenizer, "color", path, max_new_tokens=10)
    assert protocol == "raw-document"
    assert ids == [1, *([7] * spans[0]["feature_count"]), vocab["color"]]
    assert len(ids) + 10 <= model.config.max_position_embeddings
    model.inference_media_profile = {"visual_prompt_counts": {"legacy": 4}, "image_max_features": 2}
    ids, spans, protocol = prepare_image_prompt(model, tokenizer, "color", path, max_new_tokens=1)
    assert protocol == "legacy"
    assert ids == [1, 4, *([7] * spans[0]["feature_count"]), vocab["color"], 2, 5]
    assert spans[0]["feature_count"] <= 2
    assert isinstance(
        respond(model, tokenizer, "color", images=[path], max_new_tokens=2, temperature=0), str
    )
    assert isinstance(
        respond(
            model, tokenizer, "color", chat=False, images=[path], max_new_tokens=1, temperature=0
        ),
        str,
    )
    with pytest.raises(ValueError, match="budget"):
        respond(model, tokenizer, "color", images=[path], max_new_tokens=16)
    with pytest.raises(ValueError, match="text-only"):
        respond(
            MiniInkling2ForCausalLM(tiny_config()),
            tokenizer,
            "color",
            images=[path],
            max_new_tokens=1,
        )
