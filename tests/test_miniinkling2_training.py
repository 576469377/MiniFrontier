"""Offline CPU coverage for MiniInkling2's rolling training checkpoint."""

import json
import random
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from minifrontier.data.text import SPECIAL_TOKENS, sha256
from minifrontier.training import miniinkling2 as training


def test_inkling_cli_reserve_is_scoped_to_single_process(tmp_path, monkeypatch):
    from minifrontier import storage
    from minifrontier.cli import main

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("MINIFRONTIER_MIN_FREE_GIB", raising=False)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * storage.GIB))
    monkeypatch.setattr(
        training, "main", lambda argv: storage.require_space(tmp_path, 2 * storage.GIB)
    )

    main(["inkling2", "train"])
    with pytest.raises(storage.StorageLimitError, match=r"50\.00 GiB reserve"):
        storage.require_space(tmp_path, 0)
    monkeypatch.setenv("MINIFRONTIER_MIN_FREE_GIB", "9")
    with pytest.raises(storage.StorageLimitError, match=r"9\.00 GiB reserve"):
        main(["inkling2", "train"])
    monkeypatch.delenv("MINIFRONTIER_MIN_FREE_GIB")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(storage.StorageLimitError, match=r"50\.00 GiB reserve"):
        main(["inkling2", "train"])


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

    def run(name, steps, *, resume=False, batch_size=2, accumulation_steps=1):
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
            str(batch_size),
            "--accumulation-steps",
            str(accumulation_steps),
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


def test_resume_across_batch_layout_preserves_cursor_and_token_weighted_updates(
    tmp_path, train_run, monkeypatch
):
    cfg = tmp_path / "config.json"
    config = json.loads(cfg.read_text())
    config["attention_dropout"] = 0
    cfg.write_text(json.dumps(config))
    original_batch = training._batch

    def variable_targets(*args):
        x, y = original_batch(*args)
        y[:, 1:4] = y[:, 1:4].masked_fill(x[:, 1:4] == 7, -100)
        return x, y

    monkeypatch.setattr(training, "_batch", variable_targets)
    train_run("full", 1)
    shutil.copytree(tmp_path / "full", tmp_path / "accumulated")
    path = tmp_path / "accumulated" / "latest.pt"
    parent = torch.load(path, weights_only=True)
    # An old two-rank checkpoint records world_size and per-rank batch_size,
    # without an explicit accumulation count. Both ranks shared this cursor.
    parent["run_spec"].update(world_size=2, batch_size=1)
    parent["run_spec"].pop("accumulation_steps")
    parent["rng_by_rank"] = parent["rng_by_rank"] * 2
    torch.save(parent, path)
    start = parent["cursor_offset"]
    by_rank = [training.BatchCursor(3, 42, rank, 2, 1, start) for rank in range(2)]
    single = training.BatchCursor(3, 42, 0, 1, 2, start)
    for _ in range(4):
        assert [ix for cursor in by_rank for ix in cursor.next()] == single.next()
    train_run("full", 2, resume=True)
    train_run("accumulated", 2, batch_size=1, accumulation_steps=2, resume=True)
    ref = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    accumulated = torch.load(path, weights_only=True)
    assert (accumulated["step"], accumulated["cursor_offset"], accumulated["tokens"]) == (
        ref["step"],
        ref["cursor_offset"],
        ref["tokens"],
    )
    assert accumulated["cursor_offset"] == 4
    assert accumulated["layout_history"][-1]["from"]["world_size"] == 2
    torch.testing.assert_close(ref["model"], accumulated["model"], rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(ref["optimizer"], accumulated["optimizer"], rtol=1e-4, atol=2e-7)
    with pytest.raises(ValueError, match="global number of sequences"):
        train_run("accumulated", 3, batch_size=1, resume=True)
