import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import DynamicCache  # noqa: E402

from compactpy.models import cache_kwarg, output_cache  # noqa: E402
from compactpy.models.kv import KIVICache, KIVILayer, SinkWindowCache  # noqa: E402
from compactpy.models.kv import quant  # noqa: E402
from _tiny_model import tiny_qwen3  # noqa: E402


# ---------------------------------------------------------------- quant primitives
@pytest.mark.parametrize("nbits", [2, 4, 8])
def test_pack_unpack_roundtrip(nbits):
    codes = torch.randint(0, 2 ** nbits, (3, 5, 64), dtype=torch.uint8)
    packed = quant.pack(codes, nbits)
    assert packed.shape[-1] == 64 * nbits // 8
    assert torch.equal(quant.unpack(packed, nbits), codes)


@pytest.mark.parametrize("nbits", [2, 4, 8])
def test_quantization_error_bounded_by_half_step(nbits):
    x = torch.randn(2, 4, 96, 64)
    packed, scale, zero = quant.quantize_last_dim(x, nbits, 32)
    x_hat = quant.dequantize_last_dim(packed, scale, zero, nbits, 32, torch.float32)
    step = scale.expand(*scale.shape[:-1], 32).reshape(x.shape)
    assert torch.all((x - x_hat).abs() <= step / 2 + 1e-5)


def test_keys_grouped_per_channel_values_per_token():
    k = torch.randn(1, 2, 64, 32)  # [B, H, T, D]
    _, k_scale, _ = quant.quantize_keys_per_channel(k, 2, 32)
    _, v_scale, _ = quant.quantize_values_per_token(k, 2, 32)
    # keys: one scale per (channel D=32, token-group T/G=2); values: one per (token T=64, channel-group D/G=1)
    assert k_scale.shape == (1, 2, 32, 2, 1)
    assert v_scale.shape == (1, 2, 64, 1, 1)


def test_per_channel_keys_isolate_outlier_channel():
    """KIVI's motivation: key outliers are channel-wise, so per-channel grouping contains them."""
    torch.manual_seed(0)
    k = torch.randn(1, 1, 128, 32)
    k[..., 5] *= 50.0  # one outlier channel
    pc = quant.dequantize_keys_per_channel(*quant.quantize_keys_per_channel(k, 2, 32), 2, 32, torch.float32)
    pt = quant.dequantize_values_per_token(*quant.quantize_values_per_token(k, 2, 32), 2, 32, torch.float32)
    normal = [c for c in range(32) if c != 5]
    err_pc = (pc - k)[..., normal].abs().mean()
    err_pt = (pt - k)[..., normal].abs().mean()
    assert err_pc < err_pt / 5


# ---------------------------------------------------------------- KIVI layer streaming rules
def test_kivi_layer_flush_schedule():
    layer = KIVILayer(nbits=2, group_size=32, residual_length=128)
    k = torch.randn(1, 2, 300, 32)
    v = torch.randn(1, 2, 300, 32)
    ko, vo = layer.update(k, v)
    assert ko.shape[-2] == vo.shape[-2] == 300
    # keys: floor(300/128)*128 = 256 quantized, 44 residual; values: last 128 residual, 172 quantized
    assert layer.quantized_tokens == (256, 172)
    assert layer.keys.shape[-2] == 44 and layer.values.shape[-2] == 128
    # 84 more single-token steps -> key residual reaches 128 and flushes once
    for _ in range(84):
        ko, vo = layer.update(torch.randn(1, 2, 1, 32), torch.randn(1, 2, 1, 32))
    assert layer.quantized_tokens == (384, 256)
    assert layer.keys.shape[-2] == 0 and layer.values.shape[-2] == 128
    assert ko.shape[-2] == vo.shape[-2] == layer.get_seq_length() == 384


def test_kivi_recent_tokens_exact_and_old_tokens_close():
    layer = KIVILayer(nbits=8, group_size=32, residual_length=32)
    k = torch.randn(1, 2, 100, 32)
    v = torch.randn(1, 2, 100, 32)
    ko, vo = layer.update(k, v)
    assert torch.equal(ko, k) and torch.equal(vo, v)  # first step returns the inputs untouched
    ko, vo = layer.update(torch.zeros(1, 2, 1, 32), torch.zeros(1, 2, 1, 32))
    assert torch.allclose(ko[:, :, :100], k, atol=0.05)
    assert torch.allclose(vo[:, :, :100], v, atol=0.05)
    assert torch.equal(vo[:, :, 100 - 31:100], v[:, :, -31:])  # value residual is full precision


def test_kivi_rejects_bad_config():
    with pytest.raises(ValueError):
        KIVILayer(nbits=3)
    with pytest.raises(ValueError):
        KIVILayer(group_size=32, residual_length=100)


# ---------------------------------------------------------------- end-to-end with a model
def _logits_with_cache(model, ids, cache, chunk):
    kw = cache_kwarg(model)
    outs = []
    with torch.no_grad():
        for s in range(0, ids.shape[1], chunk):
            out = model(ids[:, s:s + chunk], use_cache=True, **({kw: cache} if cache is not None else {}))
            cache = output_cache(out)
            outs.append(out.logits)
    return torch.cat(outs, dim=1), cache


def test_kivi_8bit_matches_dynamic_cache_closely():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 200))
    ref, _ = _logits_with_cache(model, ids, DynamicCache(config=model.config), chunk=8)
    got, cache = _logits_with_cache(model, ids, KIVICache(nbits=8, residual_length=32), chunk=8)
    assert (got - ref).abs().max() < 0.05
    assert cache.get_seq_length() == 200


def test_kivi_2bit_cache_is_smaller():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 512))
    _, dyn = _logits_with_cache(model, ids, DynamicCache(config=model.config), chunk=512)
    _, kivi = _logits_with_cache(model, ids, KIVICache(nbits=2), chunk=512)
    from compactpy.bench import tensor_bytes

    assert kivi.nbytes() < tensor_bytes(dyn) / 3


def test_kivi_works_with_generate():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 40))
    kw = cache_kwarg(model)
    out = model.generate(input_ids=ids, max_new_tokens=10, min_new_tokens=10, do_sample=False,
                         pad_token_id=0, **{kw: KIVICache(nbits=4, residual_length=32)})
    assert out.shape[1] == 50


def test_sink_window_without_eviction_equals_dynamic():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 60))
    ref, _ = _logits_with_cache(model, ids, DynamicCache(config=model.config), chunk=7)
    got, _ = _logits_with_cache(model, ids, SinkWindowCache(window_length=128, num_sink_tokens=4), chunk=7)
    assert torch.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("chunk", [1, 5])
def test_sink_window_matches_masked_reference(chunk):
    """With one layer, cached K/V depend only on their own token, so the evicting
    cache must equal a full forward pass whose padding mask hides exactly the
    evicted tokens (original positions kept, as in kvpress' StreamingLLMPress)."""
    model = tiny_qwen3(num_layers=1)
    window, sinks = 16, 4
    ids = torch.randint(1, 128, (1, 45))
    n_prefix = 40  # stream the first 40 tokens, then check the final chunk
    cache = SinkWindowCache(window_length=window, num_sink_tokens=sinks)
    _, cache = _logits_with_cache(model, ids[:, :n_prefix], cache, chunk=chunk)
    layer = cache.layers[0]
    q = ids.shape[1] - n_prefix
    visible_old = layer._visible_old(q)
    kw = cache_kwarg(model)
    with torch.no_grad():
        got = model(ids[:, n_prefix:], use_cache=True, **{kw: cache}).logits

    mask = torch.zeros(1, ids.shape[1], dtype=torch.long)
    mask[:, :sinks] = 1
    mask[:, n_prefix - (visible_old - sinks):] = 1
    with torch.no_grad():
        ref = model(ids, attention_mask=mask, position_ids=torch.arange(ids.shape[1])[None]).logits[:, n_prefix:]
    assert torch.allclose(got, ref, atol=1e-5)
    assert layer.keys.shape[-2] <= window


def test_sink_window_bounds_memory_during_generate():
    model = tiny_qwen3()
    ids = torch.randint(1, 128, (1, 20))
    kw = cache_kwarg(model)
    cache = SinkWindowCache(window_length=32, num_sink_tokens=4)
    out = model.generate(input_ids=ids, max_new_tokens=60, min_new_tokens=60, do_sample=False, pad_token_id=0,
                         **{kw: cache})
    assert out.shape[1] == 80
    assert all(layer.keys.shape[-2] <= 32 for layer in cache.layers)
    assert cache.get_seq_length() == 79  # last generated token is never fed back


def test_legacy_import_path():
    from compactpy.compressors import kv_cache

    assert kv_cache.KIVICache is KIVICache
