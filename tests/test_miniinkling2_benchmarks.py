from types import SimpleNamespace

import pytest
import torch

from minifrontier.evaluation.miniinkling2 import corpus_matches
from minifrontier.evaluation.miniinkling2_wikitext import score_stream


def test_benchmark_overlap_finds_two_word_sentences_and_respects_document_boundaries(tmp_path):
    corpus = tmp_path / "train.jsonl"
    corpus.write_text('{"text":"It happened. Noah approached!"}\n{"text":"Nancy sold."}\n')
    sentences = [
        ("short", "0", "Noah approached."),
        ("long", "1", "Approached Nancy sold."),
        ("long", "2", "it happened NOAH APPROACHED"),
    ]
    audit = corpus_matches(sentences, [corpus])
    assert audit[0]["items_overlapping"] == [("long", "2"), ("short", "0")]


def test_wikitext_stride_scores_every_target_with_its_available_window():
    class CountingModel:
        config = SimpleNamespace(pad_token_id=0, max_position_embeddings=4)

        def __call__(self, x, **kwargs):
            predicted = torch.cumsum(x, dim=-1) % 8
            return SimpleNamespace(logits=torch.nn.functional.one_hot(predicted, 8).float())

    model = CountingModel()
    seq = [1, 1, 3, 5, 6, 6, 2, 4]
    expected = 0.0
    for i, target in enumerate(seq[1:]):
        window_end = min((i // 2 + 1) * 2, len(seq) - 1)
        left = max(0, window_end - 4)
        logits = model(torch.tensor([seq[left : i + 1]])).logits[:, -1]
        expected += torch.nn.functional.cross_entropy(logits, torch.tensor([target])).item()
    nll, count = score_stream(
        model, seq, device="cpu", loop_passes=None, batch_size=3, context=4, stride=2
    )
    assert count == len(seq) - 1
    assert nll == pytest.approx(expected)
