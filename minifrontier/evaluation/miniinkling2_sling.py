"""A fixed, stratified sample of the 2022 SLING Mandarin minimal-pair benchmark."""

from __future__ import annotations

import hashlib
import json
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import mean

from minifrontier.evaluation.miniinkling2 import cached_download, corpus_matches, score_sentences

SOURCE = "https://github.com/Yixiao-Song/SLING_Data_Code"
REVISION = "824aaeaf5fc1065916f1b2316bb68a12cfc98c41"
TREE_SHA256 = "627eeab35ab140c89df5d28005da1aba500220ae74a57ed94cc9684bd28a572e"
PER_PARADIGM = 64


def sample_paradigm(task, rows):
    """Choose IDs before inspecting sentences, tokenization or model scores."""

    def rank(row):
        key = f"sling-2022-v1\0{task}\0{row['pair_ID']}"
        return hashlib.sha256(key.encode()).digest()

    return sorted(rows, key=rank)[:PER_PARADIGM]


def load_sample(directory):
    archive = directory / f"sling-{REVISION}.tar.gz"
    cached_download(
        f"https://codeload.github.com/Yixiao-Song/SLING_Data_Code/tar.gz/{REVISION}", archive
    )
    prefix = Path(f"SLING_Data_Code-{REVISION}") / "SLING_Data"
    hashes = {}
    sample = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = Path(member.name)
            if (
                not path.is_relative_to(prefix)
                or path.suffix != ".jsonl"
                or path.stem.endswith("_v2")
            ):
                continue
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f"Missing SLING file {path}")
            with stream:
                payload = stream.read()
            rel = path.relative_to(prefix)
            task = rel.with_suffix("").as_posix()
            phenomenon = rel.parts[0]
            if phenomenon == "Anaphor":
                phenomenon = "AnaphorNumber" if rel.parts[1] == "Plural" else "AnaphorGender"
            hashes[f"SLING_Data/{rel.as_posix()}"] = hashlib.sha256(payload).digest()
            rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
            for row in sample_paradigm(task, rows):
                sample.append((task, phenomenon, row))
    tree = b"".join(name.encode() + b"\0" + digest for name, digest in sorted(hashes.items()))
    if hashlib.sha256(tree).hexdigest() != TREE_SHA256:
        raise ValueError(f"SLING data in {archive} differs from the pinned benchmark")
    return sorted(sample, key=lambda x: (x[0], x[2]["pair_ID"]))


def chinese_characters(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [c for c in normalized if c.isalnum()]


def summarize_sling(rows):
    """The original causal-LM decision uses lower perplexity (higher mean token logp)."""
    correct = sum(row["good_mean_logp"] > row["bad_mean_logp"] for row in rows)
    ties = sum(row["good_mean_logp"] == row["bad_mean_logp"] for row in rows)
    return {"pairs": len(rows), "correct": correct, "ties": ties, "accuracy": correct / len(rows)}


def sling_breakdown(rows):
    by_task = defaultdict(list)
    by_phenomenon = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
        by_phenomenon[row["phenomenon"]].append(row)
    paradigms = {key: summarize_sling(group) for key, group in sorted(by_task.items())}
    phenomena = {}
    for key, group in sorted(by_phenomenon.items()):
        stats = summarize_sling(group)
        tasks = sorted({row["task"] for row in group})
        stats["macro_paradigm_accuracy"] = mean(paradigms[t]["accuracy"] for t in tasks)
        phenomena[key] = stats
    combined = summarize_sling(rows)
    combined["macro_phenomenon_accuracy"] = mean(
        group["macro_paradigm_accuracy"] for group in phenomena.values()
    )
    return combined, phenomena, paradigms


def sling_report(args, model, tokenizer):
    sample = load_sample(args.data_dir)
    sentences = [row[key] for _, _, row in sample for key in ("sentence_good", "sentence_bad")]
    scores, lengths = score_sentences(
        model, tokenizer, sentences, args.batch_size, args.device, args.loop_passes
    )
    audits = corpus_matches(
        (
            (task, row["pair_ID"], row[key])
            for task, _, row in sample
            for key in ("sentence_good", "sentence_bad")
        ),
        args.check_corpus,
        units=chinese_characters,
    )
    rows = []
    for i, (task, phenomenon, pair) in enumerate(sample):
        good, bad = 2 * i, 2 * i + 1
        row = {
            "task": task,
            "phenomenon": phenomenon,
            "pair_id": pair["pair_ID"],
            "good_mean_logp": scores[good] / lengths[good],
            "bad_mean_logp": scores[bad] / lengths[bad],
            "good_tokens": lengths[good],
            "bad_tokens": lengths[bad],
        }
        rows.append(row)
    combined, phenomena, paradigms = sling_breakdown(rows)
    blocked = {tuple(pair) for audit in audits for pair in audit["items_overlapping"]}
    clean = [r for r in rows if (r["task"], r["pair_id"]) not in blocked]
    selected_ids = "".join(f"{r['task']}\t{r['pair_id']}\n" for r in rows)
    return {
        "benchmark": "SLING 2022 (64 pairs per original paradigm)",
        "source": SOURCE,
        "revision": REVISION,
        "source_tree_sha256": TREE_SHA256,
        "license": "MIT in the authors' repository; sentence templates primarily derive from Chinese Treebank 9.0.",
        "attribution": "Song, Krishna, Bhatt and Iyyer (2022), https://aclanthology.org/2022.emnlp-main.305/",
        "selection": "Per canonical paradigm path without extension, take the 64 lowest SHA256('sling-2022-v1' + NUL + path + NUL + decimal pair_ID). Excludes two alternate _v2 files.",
        "selected_ids_sha256": hashlib.sha256(selected_ids.encode()).hexdigest(),
        "scoring": "From BOS, score all BPE content tokens including punctuation; omit EOS. Strictly higher mean token log probability wins. Primary metric is accuracy averaged equally over the nine phenomena.",
        "random_choice_expected_accuracy": 0.5,
        "corpus_overlap_scope": "Whole sentence as contiguous NFKC/casefold alphanumeric characters in one corpus document, either member of each pair.",
        "corpus_overlap_check": audits,
        "overlap_filtered": sling_breakdown(clean)[0] if audits and clean else None,
        "combined": combined,
        "by_phenomenon": phenomena,
        "by_paradigm": paradigms,
        "pairs": rows,
    }
