"""Slow / GPU integration tests. Run on Colab with: RUN_SLOW=1 pytest -m "slow or gpu" -v

Target model fixed by the project: Qwen/Qwen3-0.6B, WikiText-2 (raw) test split.
Thresholds here are loose sanity checks, not quality claims; the numbers that
matter are printed by notebooks/compactpy_gpu_tests.ipynb.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from compactpy.models._deps import is_available  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
TEXT = (
    "Agent 1 ran the deployment script and it failed with exit code 137 because the container ran out of memory. "
    "Agent 2 checked the Kubernetes pod limits and found the memory limit was set to 512Mi. "
    "Agent 1 suggested increasing the limit to 2Gi and re-running the pipeline. "
    "Agent 3 noted that the same failure happened last week and was fixed by raising the limit. "
) * 3


@pytest.mark.slow
@pytest.mark.skipif(not is_available("llmlingua"), reason='needs pip install "compactpy[lingua]"')
def test_llmlingua2_reduces_tokens():
    from compactpy.compressors.lingua import LLMLINGUA2_SMALL, LLMLingua2Compressor

    comp = LLMLingua2Compressor(LLMLINGUA2_SMALL)
    compressed, report = comp.compress(TEXT, rate=0.4)
    assert 0 < report["compressed_tokens"] < report["original_tokens"]
    assert "137" in compressed or "512" in compressed  # digits usually survive


@pytest.fixture(scope="module")
def qwen():
    from compactpy.models import load_causal_lm

    return load_causal_lm(MODEL)


@pytest.mark.gpu
@pytest.mark.slow
def test_sdpa_backend_report_on_gpu():
    from compactpy.models.env import gpu_info, sdpa_backends

    backends = sdpa_backends()
    assert backends["efficient_attention"] or backends["flash_attention"]
    cc = gpu_info()["compute_capability"]
    if cc is not None and float(cc) < 8.0:
        assert not backends.get("flash_attention", False)  # FlashAttention SDPA backend is sm80+


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("factory_name", ["kivi2", "kivi4", "sink"])
def test_compressed_caches_on_qwen(qwen, factory_name):
    from compactpy.bench import generation_throughput
    from compactpy.models.kv import KIVICache, SinkWindowCache

    model, tok = qwen
    factories = {
        "kivi2": lambda: KIVICache(nbits=2),
        "kivi4": lambda: KIVICache(nbits=4),
        "sink": lambda: SinkWindowCache(window_length=256, num_sink_tokens=4),
    }
    prompt = TEXT * 4
    base = generation_throughput(model, tok, prompt, max_new_tokens=64, repeats=1)
    got = generation_throughput(model, tok, prompt, max_new_tokens=64, repeats=1, cache_factory=factories[factory_name])
    assert got["new_tokens"] == 64
    assert got["kv_cache_mb"] < base["kv_cache_mb"]


@pytest.mark.gpu
@pytest.mark.slow
def test_kivi4_streaming_perplexity_close_to_fp16(qwen):
    from compactpy.bench import load_wikitext2_ids, streaming_perplexity
    from compactpy.models.kv import KIVICache

    model, tok = qwen
    ids = load_wikitext2_ids(tok, max_tokens=1024)
    base = streaming_perplexity(model, ids, chunk_size=16)["perplexity"]
    kivi = streaming_perplexity(model, ids, cache_factory=lambda: KIVICache(nbits=4), chunk_size=16)["perplexity"]
    assert math.isfinite(base) and math.isfinite(kivi)
    assert kivi < base * 1.10


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not is_available("bitsandbytes"), reason='needs pip install "compactpy[quant]"')
@pytest.mark.parametrize("mode", ["int8", "nf4"])
def test_bitsandbytes_loading_shrinks_weights(qwen, mode):
    from compactpy.bench import weights_mb
    from compactpy.models import load_causal_lm

    base_model, tok = qwen
    model, _ = load_causal_lm(MODEL, quantization=mode)
    assert weights_mb(model) < weights_mb(base_model) * (0.7 if mode == "int8" else 0.5)
    inputs = tok("The capital of France is", return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    assert out.shape[1] > inputs["input_ids"].shape[1]
    del model
    torch.cuda.empty_cache()
