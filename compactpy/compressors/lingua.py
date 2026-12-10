"""LLMLingua-2 prompt compression (token classification), wrapped in CompactPy's compressor API.

LLMLingua-2 (Pan et al., ACL Findings 2024, https://arxiv.org/abs/2403.12968)
frames prompt compression as keep/drop classification of every token with a
BERT-sized encoder distilled from GPT-4 labels. The paper reports 2x-5x
compression, 3x-6x faster than earlier LLMLingua variants and 1.6x-2.9x lower
end-to-end latency. Unlike ``compactpy.models``, this *does* reduce the tokens
sent to a hosted API.

Backed by Microsoft's MIT-licensed ``llmlingua`` package
(``pip install "compactpy[lingua]"``). Note: its latest PyPI release (0.2.2)
dates from April 2024.
"""

from __future__ import annotations

from compactpy.token_utils import calculate_savings

LLMLINGUA2_LARGE = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
LLMLINGUA2_SMALL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"


class LLMLingua2Compressor:
    """Token-level prompt compressor.

    Args:
        model_name: an LLMLingua-2 checkpoint; ``LLMLINGUA2_SMALL`` (mBERT) is
            lighter, ``LLMLINGUA2_LARGE`` (XLM-RoBERTa-large) is the paper's main model.
        device_map: ``"cuda"`` or ``"cpu"``; defaults to CUDA when available.
    """

    def __init__(self, model_name: str = LLMLINGUA2_LARGE, device_map: str | None = None):
        try:
            from llmlingua import PromptCompressor
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError('LLMLingua-2 needs: pip install "compactpy[lingua]"') from exc
        if device_map is None:
            import torch

            device_map = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self._compressor = PromptCompressor(model_name=model_name, device_map=device_map, use_llmlingua2=True)

    def compress(self, texts: str | list[str], rate: float = 0.33, force_tokens: tuple[str, ...] = ("\n", "?"),
                 target_token: int = -1) -> tuple[str, dict]:
        """Keep roughly ``rate`` of the tokens (or ``target_token`` tokens if > 0).

        Returns ``(compressed_text, report)``; the report uses CompactPy's
        tiktoken counts (``calculate_savings``) plus LLMLingua's own fields.
        """
        context = [texts] if isinstance(texts, str) else list(texts)
        if not any(c.strip() for c in context):
            return "", calculate_savings("", "")
        result = self._compressor.compress_prompt(context, rate=rate, target_token=target_token,
                                                  force_tokens=list(force_tokens))
        compressed = result["compressed_prompt"]
        report = calculate_savings("\n".join(context), compressed)
        report["llmlingua"] = {k: v for k, v in result.items() if k != "compressed_prompt"}
        return compressed, report
