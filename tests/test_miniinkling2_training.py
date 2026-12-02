"""Offline CPU coverage for MiniInkling2's rolling training checkpoint."""

import json
import random

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from minifrontier.data.text import SPECIAL_TOKENS, sha256
from minifrontier.training import miniinkling2 as training


@pytest.fixture
def train_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIFRONTIER_MIN_FREE_GIB", "0")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    previous_threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_rng = random.getstate()
    previous_torch_rng = torch.get_rng_state()

    data = tmp_path / "data"
    data.mkdir()
    vocab = dict(zip([*SPECIAL_TOKENS, "cat", "runs", "sleeps"], range(10), strict=True))
    tok = Tokenizer(models.WordLevel(vocab=vocab))
    tok.save(str(data / "tokenizer.json"))
    records = {}
    for split, seed in (("train", 20), ("val", 21)):
        path = data / f"{split}.bin"
        words = np.random.default_rng(seed).integers(7, 10, size=128, dtype=np.int32)
        words.tofile(path)
        records[split] = {"file": path.name, "sha256": sha256(path)}
    manifest = {
        "tokenizer": {"sha256": sha256(data / "tokenizer.json")},
        "stages": {"pretrain": records},
    }
    (data / "manifest.json").write_text(json.dumps(manifest))
    config = {
        "vocab_size": tok.get_vocab_size(),
        "hidden_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 8,
        "n_layers_per_attn_res_block": 1,
        "loop_gate_rank": 4,
        "attention_dropout": 0.15,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    def run(name, steps, *, resume=False):
        args = [
            "--config",
            str(config_path),
            "--data",
            str(data),
            "--output",
            str(tmp_path / name),
            "--steps",
            str(steps),
            "--batch-size",
            "2",
            "--sequence-length",
            "8",
            "--validation-samples",
            "2",
            "--checkpoint-every",
            "1",
            "--device",
            "cpu",
        ]
        training.main([*args, "--resume"] if resume else args)

    torch.set_num_threads(1)
    try:
        yield run
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        random.setstate(previous_rng)
        torch.set_rng_state(previous_torch_rng)


def test_interrupted_rolling_checkpoint_matches_uninterrupted_run(tmp_path, train_run, monkeypatch):
    train_run("continuous", 3)
    save = training.atomic_save

    def interrupt_second_update(payload, path):
        if payload["step"] == 2:
            raise OSError("checkpoint publication interrupted")
        save(payload, path)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, "atomic_save", interrupt_second_update)
        with pytest.raises(OSError, match="publication interrupted"):
            train_run("resumed", 3)

    output = tmp_path / "resumed"
    latest = output / "latest.pt"
    assert torch.load(latest, weights_only=True)["step"] == 1
    assert json.loads((output / "status.json").read_text())["step"] == 1

    # A rebuilt manifest with identical token streams is safe to resume.
    manifest_path = tmp_path / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_path"] = "another-source-directory"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    train_run("resumed", 3, resume=True)

    resumed = torch.load(latest, weights_only=True)
    continuous = torch.load(tmp_path / "continuous" / "latest.pt", weights_only=True)
    assert resumed["optimizer"]["state"]
    assert resumed["step"] == 3 and resumed["cursor_offset"] == 6
    for key in ("model", "optimizer", "rng_by_rank", "cursor_offset", "step", "tokens", "history"):
        torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)
    assert sorted(output.glob("*.pt")) == [latest]
    assert json.loads((output / "status.json").read_text())["state"] == "complete"


@pytest.mark.parametrize("failure_point", ["_metrics", "atomic_save"])
def test_failure_before_first_checkpoint_can_retry(tmp_path, train_run, monkeypatch, failure_point):
    def fail(*args):
        raise OSError("interrupted before initial checkpoint")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training, failure_point, fail)
        with pytest.raises(OSError, match="initial checkpoint"):
            train_run("retry", 1)
    output = tmp_path / "retry"
    assert not (output / "latest.pt").exists()
    train_run("retry", 1)
    assert torch.load(output / "latest.pt", weights_only=True)["step"] == 1


def test_started_run_cannot_be_overwritten_even_if_checkpoint_is_missing(tmp_path, train_run):
    train_run("protected", 1)
    output = tmp_path / "protected"
    latest = output / "latest.pt"
    metadata = [(output / name).read_bytes() for name in ("run.json", "status.json")]
    digest = sha256(latest)
    with pytest.raises(ValueError, match="existing checkpoint"):
        train_run("protected", 2)
    assert sha256(latest) == digest

    latest.rename(output / "unavailable")
    with pytest.raises(ValueError, match="existing run"):
        train_run("protected", 2)
    assert not latest.exists()
    assert [(output / name).read_bytes() for name in ("run.json", "status.json")] == metadata
