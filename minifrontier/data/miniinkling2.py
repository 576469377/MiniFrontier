"""Prepare text-only pretraining files from two JSONL splits or the archived MiniFrontier corpus."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from minifrontier.data.text import SPECIAL_TOKENS, download_prefix, fingerprint, sha256, split_for

EXAMPLE_REVISION = "312afb4f76391145c6902f765bb51691c09a12f5"


def public_rows(source):
    seen = set()
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            content = json.loads(line)["text"]
            key = fingerprint(content)
            if key not in seen:
                seen.add(key)
                yield split_for(key, 42), {"id": key, "text": content}


def canonical_rows(root, scale=1):
    """Select deterministic English and Chinese documents while retaining their archived splits."""
    quotas = {
        "train": {"en_edu": 3000 * scale, "zh_edu": 1000 * scale},
        "val": {"en_edu": 120, "zh_edu": 40},
    }
    total = sum(sum(split.values()) for split in quotas.values())
    found: Counter = Counter()
    uri = (root / "corpus.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute("SELECT id,task,source,split,text FROM samples ORDER BY id")
        for uid, task, source, split, content in rows:
            if found[split, task] >= quotas.get(split, {}).get(task, 0):
                continue
            yield split, {"id": uid, "source": source, "text": content[:8192]}
            found[split, task] += 1
            if sum(found.values()) == total:
                return
    raise ValueError("canonical corpus has too few documents for the published split")


def jsonl_rows(train, validation):
    seen: set[str] = set()
    for split, path in (("train", train), ("val", validation)):
        with path.open(encoding="utf-8") as stream:
            for idx, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError(f"{path}:{idx}: expected a nonempty text field")
                key = fingerprint(row["text"])
                if split == "train":
                    seen.add(key)
                elif key in seen:
                    raise ValueError(f"validation document {path}:{idx} also occurs in training")
                yield split, row


def prepare(args, dest):
    paths = {k: dest / f"pretrain.{k}.jsonl" for k in ("train", "val")}
    if args.corpus_root:
        docs = canonical_rows(args.corpus_root, args.corpus_scale)
        allowlist = json.loads((args.corpus_root / "source_allowlist.json").read_text())["sources"]
        provenance = {
            "source_manifest_sha256": sha256(args.corpus_root / "corpus-manifest.json"),
            "sources": {k: allowlist[k] for k in ("en_edu", "zh_edu")},
        }
    elif args.public_sample:
        source, provenance = download_prefix(dest, "pretrain", 4096, EXAMPLE_REVISION)
        docs = public_rows(source)
    else:
        docs = jsonl_rows(args.train_jsonl, args.val_jsonl)
        provenance = {"source_sha256": [sha256(args.train_jsonl), sha256(args.val_jsonl)]}
    counts: Counter = Counter()
    with (
        paths["train"].open("w", encoding="utf-8") as train,
        paths["val"].open("w", encoding="utf-8") as val,
    ):
        for split, doc in docs:
            (train if split == "train" else val).write(json.dumps(doc, ensure_ascii=False) + "\n")
            counts[split] += 1
    if not all(counts[k] for k in paths):
        raise ValueError("both splits need at least one document")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    with paths["train"].open(encoding="utf-8") as train:
        tok.train_from_iterator((json.loads(line)["text"] for line in train), trainer)
    tok.save(str(dest / "tokenizer.json"))
    tok.encode_special_tokens = True
    stages = {}
    for split, raw in paths.items():
        binary = dest / f"pretrain.{split}.bin"
        with raw.open(encoding="utf-8") as lines, binary.open("wb") as out:
            for line in lines:
                ids = tok.encode(json.loads(line)["text"]).ids
                np.asarray([1, *ids, 2], dtype=np.int32).tofile(out)
        stages[split] = {
            "file": binary.name,
            "sha256": sha256(binary),
            "raw_sha256": sha256(raw),
            "token_count": binary.stat().st_size // 4,
        }
    manifest = {
        **provenance,
        "documents": dict(counts),
        "sequence_length": args.sequence_length,
        "tokenizer": {
            "vocab_size": tok.get_vocab_size(),
            "sha256": sha256(dest / "tokenizer.json"),
        },
        "stages": {"pretrain": stages},
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--public-sample",
        action="store_true",
        help="use 4096 rows from a pinned public MiniMind corpus",
    )
    group.add_argument("--corpus-root", type=Path, help="archived canonical text corpus directory")
    group.add_argument("--train-jsonl", type=Path, help="UTF-8 JSONL with a text field per row")
    parser.add_argument(
        "--corpus-scale",
        type=int,
        default=1,
        help="Multiply the canonical 3,000 English and 1,000 Chinese training document quotas; keep the held-out split fixed",
    )
    parser.add_argument("--val-jsonl", type=Path, help="independent validation split")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args(argv)
    if args.corpus_scale < 1 or (args.corpus_scale != 1 and not args.corpus_root):
        parser.error("--corpus-scale requires a positive multiplier and canonical corpus input")
    if bool(args.train_jsonl) != bool(args.val_jsonl):
        parser.error("--train-jsonl and --val-jsonl must be supplied together")
    if args.vocab_size < 263 or args.sequence_length < 2:
        parser.error(
            "vocabulary must allow all bytes and control tokens; sequence length must be >= 2"
        )
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"use a new directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        dest = Path(scratch) / "data"
        dest.mkdir()
        manifest = prepare(args, dest)
        dest.rename(output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
