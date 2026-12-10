import pytest

torch = pytest.importorskip("torch")

from compactpy.models import env  # noqa: E402
from compactpy.models._deps import is_available  # noqa: E402


def test_gpu_info_keys():
    info = env.gpu_info()
    for key in ("torch", "cuda_available", "gpu", "compute_capability", "bf16_native"):
        assert key in info


def test_sdpa_math_backend_always_runs():
    backends = env.sdpa_backends(seq_len=64)
    assert backends["math"] is True


def test_recommended_dtype_on_this_machine():
    dtype = env.recommended_dtype()
    if not torch.cuda.is_available():
        assert dtype == torch.float32
    else:
        assert dtype in (torch.float16, torch.bfloat16)


def test_environment_report_is_text():
    assert "torch:" in env.environment_report()


@pytest.mark.skipif(is_available("bitsandbytes"), reason="checks the missing-extra error")
def test_bnb_config_without_bitsandbytes_names_the_extra():
    from compactpy.models.quant import bnb_config

    with pytest.raises(ImportError, match=r"compactpy\[quant\]"):
        bnb_config("int8")


@pytest.mark.skipif(not is_available("bitsandbytes"), reason="needs bitsandbytes")
def test_bnb_config_modes():
    from compactpy.models.quant import bnb_config

    cfg = bnb_config("int8")
    assert cfg.load_in_8bit and cfg.llm_int8_threshold == 6.0
    cfg = bnb_config("nf4")
    assert cfg.load_in_4bit and cfg.bnb_4bit_quant_type == "nf4"
    with pytest.raises(ValueError):
        bnb_config("int3")
