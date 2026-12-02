"""Train a MiniInkling2 text decoder on MiniFrontier's prepared corpus format."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel

from minifrontier.data.text import SPECIAL_TOKENS, StageDataset, sha256
from minifrontier.models.miniinkling2 import MiniInkling2Config, MiniInkling2ForCausalLM
from minifrontier.training.runtime import (
    BatchCursor,
    atomic_save,
    restore_rng,
    rng_state,
    validation_indices,
)
from minifrontier.training.train_draft import atomic_json


def _model_source_hash():
    from minifrontier.models import miniinkling2

    files = [*sorted(Path(miniinkling2.__file__).parent.glob("*.py")), Path(__file__)]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()


def _pretraining_content(manifest):
    # Only the flat stream format has precisely one int32 file per split.
    # Newline edits, source paths and JSON key order cannot alter those samples.
    splits = manifest["stages"]["pretrain"]
    if any(splits[split].get("format") for split in ("train", "val")):
        return None
    return {split: splits[split]["sha256"] for split in ("train", "val")}


def _copy_metadata(source, target):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, handle)
            handle.flush()
            os.fsync(handle.fileno())
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


def _batch(dataset, indices, device):
    rows = [dataset[i] for i in indices]
    return tuple(torch.stack(values).to(device) for values in zip(*rows, strict=True))


def _metrics(model, data, indices, args, device, distributed):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    with torch.inference_mode():
        for offset in range(0, len(indices), args.batch_size):
            x, y = _batch(data, indices[offset : offset + args.batch_size], device)
            count = (y[:, 1:] != -100).sum()
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"
            ):
                loss = model(x, attention_mask=x.ne(0), labels=y, return_logits=False).loss
            totals += torch.stack((loss.double() * count, count))
    if distributed:
        dist.all_reduce(totals)
    model.train()
    if not totals[1].item():
        raise ValueError("validation has no next-token targets")
    return (totals[0] / totals[1]).item()


def _train(args, rank, world, device, stack):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        lock = stack.enter_context((output / ".writer.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    latest = output / "latest.pt"
    if args.resume != latest.exists():
        raise ValueError(f"resume={args.resume} conflicts with existing checkpoint at {latest}")
    config = MiniInkling2Config(**json.loads(args.config.read_text()))
    if args.sequence_length > config.max_position_embeddings:
        raise ValueError("sequence length exceeds model context")
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    tokenizer_path = args.data / "tokenizer.json"
    tokenizer_hash = sha256(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if (
        tokenizer.get_vocab_size() != config.vocab_size
        or manifest["tokenizer"]["sha256"] != tokenizer_hash
    ):
        raise ValueError("prepared tokenizer must match model vocabulary and corpus manifest")
    if [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS] != list(range(len(SPECIAL_TOKENS))):
        raise ValueError(
            "training corpus must use the seven MiniFrontier control token IDs in order"
        )
    if config.pad_token_id != 0 or config.eos_token_id != 2:
        raise ValueError("model control token IDs differ from tokenizer")

    train, val = (
        StageDataset(args.data, "pretrain", split, args.sequence_length)
        for split in ("train", "val")
    )
    if min(len(train), len(val)) < 1:
        raise ValueError("each pretraining split must contain a full sample")
    options = {
        "data_sha256": sha256(manifest_path),
        "pretraining_files": _pretraining_content(manifest),
        "implementation_sha256": _model_source_hash(),
        "config": asdict(config),
        "tokenizer_sha256": tokenizer_hash,
        "seed": args.seed,
        "world_size": world,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "sequence_length": args.sequence_length,
        "precision": args.precision,
        "device_type": device.type,
        "validation_samples": args.validation_samples,
        "torch_version": str(torch.__version__),
    }
    descriptor = {
        "kind": "educational",
        "model_name": "miniinkling2",
        "stage": "pretrain",
        "target_steps": args.steps,
        "run_spec": options,
    }
    # Older releases wrote the descriptor before their first validation. A stale
    # descriptor may be retried only if this is the same uncommitted first run.
    run_path = output / "run.json"
    if not args.resume and run_path.exists():
        previous = json.loads(run_path.read_text())
        old_spec = dict(previous.get("run_spec", {}))
        if "config" in old_spec:
            old_spec["config"] = asdict(MiniInkling2Config(**old_spec["config"]))
        old_spec.setdefault("accumulation_steps", 1)
        checks = {k: v for k, v in options.items() if k != "implementation_sha256"}
        matches = all(old_spec.get(k) == v for k, v in checks.items() if k != "pretraining_files")
        if (
            (output / "status.json").exists()
            or previous.get("model_name") != descriptor["model_name"]
            or previous.get("kind") != descriptor["kind"]
            or previous.get("stage") != descriptor["stage"]
            or not matches
        ):
            raise ValueError("output belongs to an existing run without its checkpoint")
    val_indices = validation_indices(
        len(val), limit=args.validation_samples, seed=42, rank=rank, world_size=world
    )
    model = MiniInkling2ForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, foreach=False
    )
    step, tokens, cursor_offset, history = 0, 0, 0, []
    saved = None
    layout_history = []
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        # The recipe version covers model and training semantics. Record source drift
        # separately so unrelated packaging or formatting changes permit a resume.
        if saved.get("resume_format", 1) != 1:
            raise ValueError("unsupported MiniInkling2 resume recipe")
        recorded = dict(saved["run_spec"])
        # Decode saved configurations with today's additive optional defaults.
        recorded["config"] = asdict(MiniInkling2Config(**recorded["config"]))
        previous_source = recorded.pop("implementation_sha256")
        old_manifest_hash = recorded.pop("data_sha256")
        old_files = recorded.pop("pretraining_files", None)
        if old_manifest_hash != options["data_sha256"]:
            archived = output / "data-manifest.json"
            if old_files is None and archived.is_file() and sha256(archived) == old_manifest_hash:
                old_files = _pretraining_content(json.loads(archived.read_text()))
            if old_files is None or old_files != options["pretraining_files"]:
                raise ValueError("pretraining or validation content differs from the checkpoint")
        current = {
            key: value
            for key, value in options.items()
            if key not in {"implementation_sha256", "pretraining_files", "data_sha256"}
        }
        recorded.setdefault("accumulation_steps", 1)
        layout_keys = ("world_size", "batch_size", "accumulation_steps")
        old_layout = {k: recorded.pop(k) for k in layout_keys}
        new_layout = {k: current.pop(k) for k in layout_keys}
        layout_history = saved.get("layout_history", [])
        if old_layout != new_layout:
            if math.prod(old_layout.values()) != math.prod(new_layout.values()):
                raise ValueError("resume must preserve the global number of sequences per update")
            if config.attention_dropout:
                raise ValueError("changing batch layout requires zero attention dropout")
            layout_history = [
                *layout_history,
                {"step": saved["step"], "from": old_layout, "to": new_layout},
            ]
        if recorded != current or sha256(output / "tokenizer.json") != tokenizer_hash:
            raise ValueError(
                "resume requires the original model, trainer, data, tokenizer, device topology and optimizer options"
            )
        if rank == 0 and previous_source != options["implementation_sha256"]:
            print(
                json.dumps(
                    {
                        "event": "source_revision_changed",
                        "previous": previous_source,
                        "current": options["implementation_sha256"],
                    }
                ),
                flush=True,
            )
        step, tokens, cursor_offset, history = (
            saved["step"],
            saved["tokens"],
            saved["cursor_offset"],
            saved["history"],
        )
        if args.steps < step:
            raise ValueError("target steps precede the checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    trainer: torch.nn.Module
    if world > 1:
        trainer = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
    else:
        trainer = model
    if saved:
        restore_rng(saved["rng_by_rank"][rank % len(saved["rng_by_rank"])], device)
        del saved
    sequences_per_rank = args.batch_size * args.accumulation_steps
    cursor = BatchCursor(len(train), args.seed, rank, world, sequences_per_rank, cursor_offset)
    if rank == 0 and not args.resume:
        _copy_metadata(tokenizer_path, output / "tokenizer.json")
    if rank == 0 and not (output / "data-manifest.json").exists():
        _copy_metadata(manifest_path, output / "data-manifest.json")
    parameter_count = sum(p.numel() for p in model.parameters())

    def write_status(state):
        atomic_json(
            {
                "state": state,
                "step": step,
                "tokens": tokens,
                "target_steps": args.steps,
                "parameter_count": parameter_count,
                "checkpoint": latest.name,
                "rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
                "rank0_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
                if device.type == "cuda"
                else None,
                "history": history,
            },
            output / "status.json",
        )

    if layout_history:
        descriptor["layout_history"] = layout_history
    if rank == 0 and args.resume:
        atomic_json(descriptor, run_path)
        write_status("complete" if step == args.steps else "running")

    def save_checkpoint():
        state = rng_state(device)
        states: list[Any] = [state]
        if world > 1:
            states = [None] * world
            dist.all_gather_object(states, state)
        if rank == 0:
            payload = {
                "model_name": "miniinkling2",
                "config": asdict(config),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "phase": "dense_pretrain",
                "stage": "pretrain",
                "step": step,
                "tokens": tokens,
                "cursor_offset": cursor.offset,
                "rng_by_rank": states,
                "resume_format": 1,
                "layout_history": layout_history,
                "tokenizer_sha256": tokenizer_hash,
                "run_spec": options,
                "history": history,
            }
            atomic_save(payload, latest)
            if step == 0:
                atomic_json(descriptor, run_path)
            write_status("complete" if step == args.steps else "running")
        if world > 1:
            dist.barrier()

    if not args.resume:
        history.append(
            {
                "step": 0,
                "tokens": 0,
                "validation_nll": _metrics(model, val, val_indices, args, device, world > 1),
            }
        )
        save_checkpoint()
    while step < args.steps:
        x, y = _batch(train, cursor.next(), device)
        count = (y[:, 1:] != -100).sum()
        global_count = count.clone()
        if world > 1:
            dist.all_reduce(global_count)
        if not global_count.item():
            raise ValueError("batch has no next-token targets")
        optimizer.zero_grad(set_to_none=True)
        local_nll_sum = torch.zeros((), device=device)
        for xb, yb in zip(x.split(args.batch_size), y.split(args.batch_size), strict=True):
            micro_count = (yb[:, 1:] != -100).sum()
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"
            ):
                loss = trainer(xb, attention_mask=xb.ne(0), labels=yb, return_logits=False).loss
            # DDP averages each backward across ranks. Scale every contribution
            # by the real target count of this whole optimizer update.
            (loss * (micro_count * world / global_count)).backward()
            local_nll_sum += loss.detach() * micro_count
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        tokens += int(global_count.item())
        if step % args.checkpoint_every == 0 or step == args.steps:
            nll = _metrics(model, val, val_indices, args, device, world > 1)
            summary = {"step": step, "tokens": tokens, "validation_nll": nll}
            history.append(summary)
            save_checkpoint()
            if rank == 0:
                print(json.dumps(summary), flush=True)
        elif rank == 0 and step % 10 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "tokens": tokens,
                        "rank0_train_nll": (local_nll_sum / count.clamp_min(1)).item(),
                    }
                ),
                flush=True,
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="total optimizer updates including restored updates",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, help="sequences per microbatch on each rank"
    )
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=1,
        help="microbatches per rank per optimizer update",
    )
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--validation-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if (
        min(
            args.steps,
            args.batch_size,
            args.accumulation_steps,
            args.checkpoint_every,
            args.validation_samples,
        )
        < 1
        or args.sequence_length < 2
    ):
        parser.error("positive training/evaluation sizes and sequence length >= 2 are required")
    if (
        not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not math.isfinite(args.weight_decay)
        or args.weight_decay < 0
    ):
        parser.error(
            "learning rate must be finite and positive; weight decay must be finite and nonnegative"
        )
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    # CUBLAS and deterministic indexed reductions must agree across interrupted runs.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if cuda:
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed + rank)
    with ExitStack() as stack:
        if world > 1:
            dist.init_process_group("nccl" if cuda else "gloo")
            stack.callback(dist.destroy_process_group)
        _train(args, rank, world, device, stack)


if __name__ == "__main__":
    main()
