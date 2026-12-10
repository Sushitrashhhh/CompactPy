import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from compactpy.bench import (  # noqa: E402
    Variant,
    compare,
    compare_text,
    generation_throughput,
    sliding_window_perplexity,
    streaming_perplexity,
    weights_mb,
)
from compactpy.models.kv import KIVICache, SinkWindowCache  # noqa: E402
from _tiny_model import TinyTokenizer, tiny_qwen3  # noqa: E402


def _full_forward_ppl(model, ids):
    with torch.no_grad():
        return math.exp(model(ids, labels=ids).loss.item())


def test_sliding_window_single_window_equals_full_forward():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 300))
    res = sliding_window_perplexity(model, ids, max_length=512, stride=512)
    assert res["perplexity"] == pytest.approx(_full_forward_ppl(model, ids), rel=1e-5)
    assert res["tokens_scored"] == 299


def test_sliding_window_scores_every_token_once():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 1000))
    res = sliding_window_perplexity(model, ids, max_length=256, stride=128)
    # HF method: first window scores max_length-1, later windows score their new tokens minus the label shift.
    assert res["tokens_scored"] < 1000 and res["tokens_scored"] > 900


def test_streaming_with_default_cache_equals_full_forward():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 120))
    res = streaming_perplexity(model, ids, chunk_size=1)
    assert res["perplexity"] == pytest.approx(_full_forward_ppl(model, ids), rel=1e-4)
    res_chunked = streaming_perplexity(model, ids, chunk_size=16)
    assert res_chunked["perplexity"] == pytest.approx(res["perplexity"], rel=1e-4)


def test_streaming_with_compressed_caches_runs():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 200))
    base = streaming_perplexity(model, ids, chunk_size=4)["perplexity"]
    kivi = streaming_perplexity(model, ids, cache_factory=lambda: KIVICache(nbits=8, residual_length=32),
                                chunk_size=4)["perplexity"]
    assert kivi == pytest.approx(base, rel=0.02)
    sink = streaming_perplexity(model, ids, cache_factory=lambda: SinkWindowCache(64), chunk_size=4)
    assert math.isfinite(sink["perplexity"])


def test_generation_throughput_reports_fields():
    model = tiny_qwen3()
    res = generation_throughput(model, TinyTokenizer(), "hello world", max_new_tokens=8, warmup=0, repeats=1)
    assert res["new_tokens"] == 8
    assert res["tokens_per_sec"] > 0
    assert res["kv_cache_mb"] > 0
    assert res["peak_allocated_mb"] is None  # CPU


def test_compare_table_and_deltas():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 150))
    result = compare(
        model,
        Variant("kivi-4bit", model, cache_factory=lambda: KIVICache(nbits=4, residual_length=32)),
        tokenizer=TinyTokenizer(), max_new_tokens=8, repeats=1, eval_ids=ids, streaming_chunk=8, verbose=False,
    )
    rows = result.rows
    assert [r["variant"] for r in rows] == ["original", "kivi-4bit"]
    assert rows[0]["ppl_delta"] == 0
    assert all(r["ppl_method"] == "streaming" for r in rows)
    assert "| variant |" in result.to_markdown()
    assert rows[0]["weights_mb"] == pytest.approx(weights_mb(model))


def test_compare_text_uses_token_counts():
    report = compare_text(["alpha beta gamma", "alpha beta gamma"], ["alpha beta gamma"])
    assert report["tokens_saved"] > 0
