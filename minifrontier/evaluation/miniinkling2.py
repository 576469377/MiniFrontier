"""Evaluate MiniInkling2 on published external language benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.request import urlopen

import torch
from tokenizers import Tokenizer

from minifrontier.data import sha256

BLIMP_SOURCE = "https://github.com/alexwarstadt/blimp"
BLIMP_REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
BLIMP_TREE_SHA256 = "302592ff7f5f921bd95fd9fd1af96e22708a52368a6aa9e97b12b57091f764af"
AGREEMENT_TASKS = {"determiner_noun_agreement_1", "distractor_agreement_relative_clause"}


def cached_download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(url, timeout=90) as response:
                shutil.copyfileobj(response, stream)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def load_pairs(directory, suite):
    archive = directory / f"blimp-{BLIMP_REVISION}.tar.gz"
    cached_download(
        f"https://codeload.github.com/alexwarstadt/blimp/tar.gz/{BLIMP_REVISION}", archive
    )
    pairs: list[dict[str, Any]] = []
    hashes = {}
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            path = Path(member.name)
            if path.parent.as_posix() != f"blimp-{BLIMP_REVISION}/data" or path.suffix != ".jsonl":
                continue
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError(f"Expected benchmark data in {member.name}")
            with stream:
                payload = stream.read()
            hashes[path.name] = hashlib.sha256(payload).digest()
            if suite == "agreement" and path.stem not in AGREEMENT_TASKS:
                continue
            pairs.extend(json.loads(line) for line in payload.splitlines())
    identity = b"".join(name.encode() + b"\0" + digest for name, digest in sorted(hashes.items()))
    if hashlib.sha256(identity).hexdigest() != BLIMP_TREE_SHA256:
        raise ValueError(f"BLiMP files in {archive} differ from the pinned dataset")
    return pairs


def word_sequence(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def corpus_matches(sentences, paths, *, units=word_sequence):
    """Match consecutive normalized units within individual corpus JSONL documents."""
    if not paths:
        return []
    prefixes = defaultdict(list)
    for task, item_id, sentence in sentences:
        words = units(sentence)
        if not words:
            continue
        prefixes[tuple(words[:3])].append((words, task, item_id))
    prefix_lengths = sorted({len(prefix) for prefix in prefixes})
    audits = []
    for path in paths:
        matched = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                tokens = units(json.loads(line)["text"])
                for size in prefix_lengths:
                    for i in range(len(tokens) - size + 1):
                        key = tuple(tokens[i : i + size])
                        for words, task, pair in prefixes.get(key, ()):
                            if words == tokens[i : i + len(words)]:
                                matched.add((task, pair))
        audits.append(
            {"file": str(path), "sha256": sha256(path), "items_overlapping": sorted(matched)}
        )
    return audits


@torch.inference_mode()
def score_sentences(model, tokenizer, sentences, batch_size, device, loop_passes):
    """Sum causal log probabilities, starting with BOS, with no padding or EOS scored."""
    bos, pad = (tokenizer.token_to_id(key) for key in ("<|bos|>", "<|pad|>"))
    if bos is None or pad is None:
        raise ValueError("The training tokenizer must define <|bos|> and <|pad|>")
    encodings = tokenizer.encode_batch(sentences, add_special_tokens=False)
    token_ids = [[bos, *encoded.ids] for encoded in encodings]
    by_length = sorted(range(len(token_ids)), key=lambda i: len(token_ids[i]))
    scores = [0.0] * len(token_ids)
    for start in range(0, len(by_length), batch_size):
        indices = by_length[start : start + batch_size]
        encoded_batch = [torch.tensor(token_ids[i], dtype=torch.long) for i in indices]
        inputs = torch.nn.utils.rnn.pad_sequence(
            encoded_batch, batch_first=True, padding_value=pad
        ).to(device)
        labels = inputs[:, 1:]
        out = model(inputs[:, :-1], attention_mask=inputs[:, :-1].ne(pad), loop_passes=loop_passes)
        log_probs = out.logits.float().log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        values = log_probs.masked_fill(labels.eq(pad), 0).sum(-1, dtype=torch.float64).tolist()
        for i, value in zip(indices, values, strict=True):
            scores[i] = value
    return scores, [len(ids) - 1 for ids in token_ids]


def summarize(rows):
    correct = sum(row["good_logp"] > row["bad_logp"] for row in rows)
    ties = sum(row["good_logp"] == row["bad_logp"] for row in rows)
    shorter = sum(
        (row["good_tokens"] < row["bad_tokens"]) + 0.5 * (row["good_tokens"] == row["bad_tokens"])
        for row in rows
    )
    return {
        "pairs": len(rows),
        "correct": correct,
        "ties": ties,
        "accuracy": correct / len(rows),
        "shorter_tokenization_baseline": shorter / len(rows),
    }


def overlap_filtered_summary(rows, audits):
    if not audits:
        return None
    blocked = {tuple(pair) for audit in audits for pair in audit["items_overlapping"]}
    remaining = [row for row in rows if (row["task"], row["pair_id"]) not in blocked]
    return {
        "excluded": len(rows) - len(remaining),
        "remaining": summarize(remaining) if remaining else None,
    }


def blimp_report(args, model, tokenizer):
    pairs = load_pairs(args.data_dir, args.suite)
    audits = corpus_matches(
        ((r["UID"], r["pairID"], r[k]) for r in pairs for k in ("sentence_good", "sentence_bad")),
        args.check_corpus,
    )
    sentences = [row[key] for row in pairs for key in ("sentence_good", "sentence_bad")]
    scores, lengths = score_sentences(
        model, tokenizer, sentences, args.batch_size, args.device, args.loop_passes
    )
    results = [
        {
            "task": row["UID"],
            "pair_id": row["pairID"],
            "good_logp": scores[2 * i],
            "bad_logp": scores[2 * i + 1],
            "good_tokens": lengths[2 * i],
            "bad_tokens": lengths[2 * i + 1],
        }
        for i, row in enumerate(pairs)
    ]
    grouped = defaultdict(list)
    for result in results:
        grouped[result["task"]].append(result)
    summary = {uid: summarize(group) for uid, group in sorted(grouped.items())}
    return {
        "benchmark": "BLiMP (all 67 paradigms)"
        if args.suite == "blimp"
        else "BLiMP (two selected agreement paradigms)",
        "paradigm_count": len(grouped),
        "macro_accuracy": sum(entry["accuracy"] for entry in summary.values()) / len(summary),
        "source": BLIMP_SOURCE,
        "revision": BLIMP_REVISION,
        "license": "CC BY 4.0",
        "attribution": "Warstadt et al. (2020), https://doi.org/10.1162/tacl_a_00321",
        "source_tree_sha256": BLIMP_TREE_SHA256,
        "scoring": "Sum of content token log probabilities given BOS, no EOS. Strictly higher wins.",
        "random_choice_expected_accuracy": 0.5,
        "shorter_tokenization_baseline_rule": "Prefer fewer tokens, split ties equally",
        "corpus_overlap_check": audits,
        "summary": summary,
        "combined": summarize(results),
        "overlap_filtered": overlap_filtered_summary(results, audits),
        "pairs": results,
    }


def main(argv=None):
    from minifrontier.models.miniinkling2 import MiniInkling2Config, MiniInkling2ForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("blimp", "agreement", "wikitext", "sling"), default="blimp"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--initial-seed",
        type=int,
        help="Reconstruct initial weights using this seed and the checkpoint's architecture",
    )
    parser.add_argument("--data-dir", type=Path, help="Directory for the pinned benchmark download")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--loop-passes", type=int, help="Override the checkpoint loop count")
    parser.add_argument(
        "--check-corpus",
        type=Path,
        action="append",
        default=[],
        help="Check whole-sentence overlap against the text field in this corpus JSONL; repeatable.",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size and threads must be positive")
    if args.data_dir is None:
        args.data_dir = Path("outputs/miniinkling2-eval") / (
            "blimp" if args.suite == "agreement" else args.suite
        )
    torch.set_num_threads(args.threads)
    with args.checkpoint.open("rb") as source:
        checkpoint_digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        saved = torch.load(source, map_location="cpu", weights_only=True)
    if saved.get("model_name") != "miniinkling2":
        raise ValueError("Expected a MiniInkling2 checkpoint")
    tokenizer_digest = sha256(args.tokenizer)
    if saved.get("tokenizer_sha256") != tokenizer_digest:
        raise ValueError("Tokenizer does not match checkpoint")
    if args.initial_seed is not None:
        torch.manual_seed(args.initial_seed)
    model = MiniInkling2ForCausalLM(MiniInkling2Config(**saved["config"]))
    if args.initial_seed is None:
        model.load_state_dict(saved["model"], strict=True)
    model.to(args.device).eval()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.encode_special_tokens = True
    if args.suite == "wikitext":
        from minifrontier.evaluation.miniinkling2_wikitext import wikitext_report

        report = wikitext_report(args, model, tokenizer)
    elif args.suite == "sling":
        from minifrontier.evaluation.miniinkling2_sling import sling_report

        report = sling_report(args, model, tokenizer)
    else:
        report = blimp_report(args, model, tokenizer)
    report.update(
        {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": checkpoint_digest,
            "tokenizer_sha256": tokenizer_digest,
            "step": saved.get("step") if args.initial_seed is None else 0,
            "weight_source": "checkpoint" if args.initial_seed is None else "seeded_initialization",
            "initial_seed": args.initial_seed,
            "loop_passes": args.loop_passes
            if args.loop_passes is not None
            else model.config.loop_num_passes,
            "device": args.device,
            "torch_version": str(torch.__version__),
            "precision": "FP32",
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("benchmark", "combined")}, indent=2))


if __name__ == "__main__":
    main()
