"""Fixed-context WikiText-2 raw test likelihood for MiniInkling2 checkpoints."""

import hashlib
import math

import torch

from minifrontier.data import sha256
from minifrontier.evaluation.miniinkling2 import cached_download, corpus_matches, word_sequence

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
FILE_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
SOURCE = "https://huggingface.co/datasets/Salesforce/wikitext"
CONTEXT = 128
STRIDE = 64


@torch.inference_mode()
def score_stream(
    model, sequence, *, device, batch_size, loop_passes, context=CONTEXT, stride=STRIDE
):
    """sequence[0] is BOS. Cover targets 1 through N once; preserve overlapping prefix context."""
    if not 1 <= stride <= context <= model.config.max_position_embeddings:
        raise ValueError("Expected a positive stride <= context <= model context size")
    sequence = torch.as_tensor(sequence, dtype=torch.long)
    target_count = len(sequence) - 1
    total_nll = 0.0
    scored = 0
    for batch_start in range(0, target_count, stride * batch_size):
        inputs, targets = [], []
        for start in range(
            batch_start, min(target_count, batch_start + stride * batch_size), stride
        ):
            end = min(start + stride, target_count)
            left = max(0, end - context)
            inputs.append(sequence[left:end])
            labels = sequence[left + 1 : end + 1].clone()
            labels[: start - left] = -100
            targets.append(labels)
        x = torch.nn.utils.rnn.pad_sequence(
            inputs, batch_first=True, padding_value=model.config.pad_token_id
        ).to(device)
        y = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=-100).to(
            device
        )
        out = model(x, attention_mask=x.ne(model.config.pad_token_id), loop_passes=loop_passes)
        losses = torch.nn.functional.cross_entropy(
            out.logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
        )
        total_nll += losses.double().sum().item()
        scored += int((y != -100).sum().item())
    if scored != target_count:
        raise RuntimeError(f"Scored {scored} of {target_count} content tokens")
    return total_nll, scored


def wikitext_report(args, model, tokenizer):
    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "WikiText parquet input requires the data extra: uv sync --extra data"
        ) from exc
    path = args.data_dir / "wikitext-2-raw-v1-test.parquet"
    cached_download(
        f"{SOURCE}/resolve/{REVISION}/wikitext-2-raw-v1/test-00000-of-00001.parquet", path
    )
    if sha256(path) != FILE_SHA256:
        raise ValueError(f"WikiText-2 test data differs from the pinned copy: {path}")
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    text = "\n\n".join(rows)
    byte_text = text.encode("utf-8")
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if tokenizer.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("WikiText BPB requires a lossless tokenizer")
    bos = tokenizer.token_to_id("<|bos|>")
    if bos is None:
        raise ValueError("Tokenizer is missing <|bos|>")
    nll, scored = score_stream(
        model,
        [bos, *ids],
        device=args.device,
        batch_size=args.batch_size,
        loop_passes=args.loop_passes,
    )
    paragraphs = [
        ("wikitext-2-raw-v1", str(i), row)
        for i, row in enumerate(rows)
        if len(word_sequence(row)) >= 8
    ]
    return {
        "benchmark": "WikiText-2 raw-v1 (complete official test split)",
        "source": SOURCE,
        "revision": REVISION,
        "license": "CC BY-SA 3.0 / GFDL",
        "attribution": "Merity et al. (2016), https://arxiv.org/abs/1609.07843, and Wikipedia contributors",
        "source_file_sha256": FILE_SHA256,
        "test_rows": len(rows),
        "test_text_sha256": hashlib.sha256(byte_text).hexdigest(),
        "serialization": "Join all text rows with two newlines, including empty rows. Prepend BOS, no EOS.",
        "context_tokens": CONTEXT,
        "stride_tokens": STRIDE,
        "corpus_overlap_check": corpus_matches(paragraphs, args.check_corpus),
        "overlap_scope": "Complete normalized test lines of eight or more words",
        "lines_checked": len(paragraphs),
        "combined": {
            "tokens": scored,
            "utf8_bytes": len(byte_text),
            "total_nll": nll,
            "nll_per_token": nll / scored,
            "perplexity": math.exp(nll / scored),
            "bits_per_utf8_byte": nll / (len(byte_text) * math.log(2)),
        },
    }
