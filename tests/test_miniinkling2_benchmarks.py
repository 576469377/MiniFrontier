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


def test_sling_sample_is_independent_of_row_order_and_sentence_contents():
    from minifrontier.evaluation.miniinkling2_sling import sample_paradigm

    rows = [{"pair_ID": i, "sentence_good": str(i)} for i in range(1000)]
    first = [r["pair_ID"] for r in sample_paradigm("Aspect/temporal_guo", rows)]
    changed = [{"pair_ID": r["pair_ID"], "sentence_good": "changed"} for r in reversed(rows)]
    assert len(set(first)) == 64
    assert first == [r["pair_ID"] for r in sample_paradigm("Aspect/temporal_guo", changed)]


def test_sling_normalizes_token_logprobs_and_weights_phenomena_equally(monkeypatch):
    from minifrontier.evaluation import miniinkling2_sling as sling

    row = {"pair_ID": 0, "sentence_good": "我们去了。", "sentence_bad": "我们去。"}
    sample = [("A/a", "A", row), ("A/b", "A", row), ("B/c", "B", row)]
    monkeypatch.setattr(sling, "load_sample", lambda _: sample)
    # The first two good sentences have lower total likelihood but lower per-token PPL.
    monkeypatch.setattr(
        sling, "score_sentences", lambda *_: ([-6, -4, -6, -4, -6, -4], [3, 1, 3, 1, 1, 1])
    )
    args = SimpleNamespace(
        data_dir=None, batch_size=4, device="cpu", loop_passes=3, check_corpus=[]
    )
    result = sling.sling_report(args, None, None)
    assert result["combined"]["accuracy"] == pytest.approx(2 / 3)
    assert result["combined"]["macro_phenomenon_accuracy"] == 0.5


def test_sling_overlap_detects_unsegmented_chinese_without_crossing_documents(tmp_path):
    from minifrontier.evaluation.miniinkling2_sling import chinese_characters

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"text":"他说小猫\uff0c已经到家\uff01"}\n{"text":"客人明天走。"}\n', encoding="utf-8"
    )
    pairs = [("a", 1, "小猫已经到家。"), ("a", 2, "到家客人"), ("a", 3, "\uff1f\uff01")]
    assert corpus_matches(pairs, [corpus], units=chinese_characters)[0]["items_overlapping"] == [
        ("a", 1)
    ]
