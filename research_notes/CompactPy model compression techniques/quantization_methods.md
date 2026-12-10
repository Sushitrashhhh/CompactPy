# Post-training quantization candidates for CompactPy: AWQ, LLM.int8(), GPTQ, KIVI (KV-cache)

Research date: 2026-12-09. The target is an optional torch subpackage working on Hugging Face `transformers` models in Google Colab, assumed to be a free-tier T4 (Turing, sm_75, 16 GB). Every claim has a URL. Corrections to the user's descriptions are marked **[CORRECTION]** or **[IMPRECISE]**.

## Q1. AWQ: the exact algorithm, current implementations, T4 support, measured numbers

### Takeaway
The user's AWQ description is mostly right: s = s_X^α with s_X the average per-channel activation magnitude, a 20-point grid over α in [0,1], the output-error objective, INT4 with group size 128, about 4x weight-memory reduction, and no backprop. It leaves out the weight-clipping step. The paper also never says "LayerNorm": it says 1/s is fused into "the previous operator." AutoAWQ has been archived since May 2025. llm-compressor (vLLM project) is its official successor, and GPTQModel also implements AWQ.

### Cited Findings
- **Scale definition:** s = s_X^α, where s_X is "the average magnitude of activation (per-channel)", collected from a calibration set. The user's `mean(|X|, dim=0)` is consistent with this, but the paper gives no exact formula. — [AWQ paper (arXiv 2306.00978)](https://arxiv.org/html/2306.00978)
- **α search:** a grid of 20 values over [0, 1]. α=0 means no scaling and α=1 is "the most aggressive scaling in our search space." The user is correct. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **Objective:** L(s) = ‖Q(W·diag(s))(diag(s)⁻¹·X) − WX‖, with s* = argmin L(s), computed per layer on cached calibration inputs X. The user is correct. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **[CORRECTION] Missing step, weight clipping:** "We further apply weight clipping to minimize the MSE error of quantization." The user's description leaves this out. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **[IMPRECISE] Folding 1/s:** the paper says the inverse scale "can usually be fused into the previous operator" and never names LayerNorm. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **Bits and groups:** weight-only grouped quantization. INT4 and INT3 are the main settings, with group size 128 "throughout the work, except otherwise specified." INT2 g64 appears only in the extreme low-bit results. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **No backprop:** AWQ "does not rely on any regression" and needs no backpropagation. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **Calibration data:** "a small calibration set from the Pile." The paper's main experiments give no sample or token count. In the OPT-6.7B data-efficiency study, AWQ works with 16 sequences where GPTQ uses 192. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **Memory:** "AWQ reduces the weight memory by four times" (about 4x lower memory footprint). This applies to weights only; activations and the KV cache are unchanged. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **Speed:** TinyChat is up to 3.9x (RTX 4090) and 3.5x (Jetson Orin) faster than HF FP16, and 3.2–3.3x faster on average across devices. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **Accuracy, WikiText-2 perplexity, INT4-g128 (FP16 / RTN / GPTQ / AWQ):** Llama-2-7B 5.47 / 5.73 / 5.69 / 5.60. Llama-2-13B 4.88 / 4.98 / 4.98 / 4.97. Llama-2-70B 3.32 / 3.46 / 3.42 / 3.41. — [AWQ paper, Table 4](https://arxiv.org/html/2306.00978)
- **Accuracy at INT3-g128 (RTN / GPTQ / AWQ):** Llama-2-7B 6.66 / 6.43 / 6.24. On OPT-6.7B, RTN gives 23.54 and AWQ 11.39, against 10.86 for FP16. — [AWQ paper](https://arxiv.org/html/2306.00978)
- **AutoAWQ is archived:** the repo "was archived by the owner on May 11, 2025," and the README says "AutoAWQ is officially deprecated and will no longer be maintained." It "has been adopted by the vLLM Project," with a pointer to llm-compressor; for Mac it points to mlx-lm. The last tested versions were Torch 2.6.0 and Transformers 4.51.3. It requires compute capability 7.5 ("Turing and later"), so T4 qualified, and CUDA 11.8 or later. — [AutoAWQ GitHub](https://github.com/casper-hansen/AutoAWQ)
- **The HF transformers AWQ docs (main) still say `pip install autoawq`**, with this warning: "AutoAWQ downgrades Transformers to version 4.47.1." Transformers loads checkpoints made by llm-awq and autoawq (`quant_method: "awq"`, `version: "gemm"`) and has optional fused modules and an ExLlamaV2 kernel. — [HF AWQ docs](https://huggingface.co/docs/transformers/main/en/quantization/awq.md)
- **Transformers cannot quantize with AWQ by itself:** "Some methods, such as AWQ, AutoRound, AQLM, compressed-tensors, and GGUF, can only be loaded from a checkpoint. You quantize the model with the method's own library first." — [HF quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)
- **HF benchmark for an AWQ 7B model:** Mistral-7B-OpenOrca-AWQ at batch size 1 uses about 4.0–4.5 GB of VRAM. Decoding runs at about 31–38 tok/s unfused and about 80–106 tok/s fused. The GPU is not named. — [HF AWQ docs](https://huggingface.co/docs/transformers/main/en/quantization/awq.md)
- **llm-compressor** supports simple PTQ, GPTQ, AWQ, SmoothQuant, AutoRound, and SpinQuant/QuIP rotations. Its output is the "`compressed-tensors` format, compatible with vLLM," and the API is `oneshot(model=..., recipe=...)`. The README does not state GPU requirements or T4 support. — [llm-compressor GitHub](https://github.com/vllm-project/llm-compressor)
- **GPTQModel** also implements AWQ, along with GPTQ, QQQ and many other methods. — [GPTQModel GitHub](https://github.com/ModelCloud/GPTQModel)

### Inferences
- In the usual Llama-style AWQ implementation, the scale for q/k/v and gate/up is folded into the preceding RMSNorm/LayerNorm weight, and the scale for o_proj and down_proj is folded into v_proj or up_proj. So "absorb into the preceding LayerNorm" is right for some layers but not all. This is inference; the paper only says "previous operator."
- AutoAWQ's last tested Transformers version was 4.51.3, while GPTQModel's dependency pins Transformers 5.23.x. Installing AutoAWQ into a current Colab environment will therefore likely conflict with Transformers 5.x. CompactPy should not depend on AutoAWQ.

### Gaps
- I did not verify whether llm-compressor's compressed-tensors W4A16 checkpoints run on T4 (sm_75) in Transformers or vLLM. The README is silent on hardware.
- I found no source for AWQ calibration time on T4 for 0.5–1.5B models.
- The HF AWQ docs page still references the archived autoawq and conflicts with the archive notice. I could not confirm whether current Transformers 5.x routes AWQ loading through another backend.

## Q2. LLM.int8(): the algorithm, whether bitsandbytes is still the path, T4 support, speed

### Takeaway
The user's description is essentially correct: a threshold of 6.0 on activation outliers, FP16 for outlier feature columns, row-wise INT8 for X and column-wise INT8 for W with absmax/127, INT8 matmul, then dequantize and add. "Zero degradation" was shown for 175B-scale models and should not be generalized to small models. bitsandbytes is still the maintained, Transformers-integrated implementation, and LLM.int8() officially supports T4 (Turing is the minimum). It is slower than FP16: about 15–23% for BLOOM-176B and worse for smaller models.

### Cited Findings
- **Abstract:** vector-wise quantization (separate normalization constants for each inner product) plus mixed-precision decomposition, where "emergent outlier feature dimensions" are multiplied in 16-bit while over 99.9% of values are multiplied in 8-bit. It "cut[s] the memory needed for inference by half" and shows no performance degradation up to 175B. — [LLM.int8() paper (arXiv 2208.07339)](https://arxiv.org/abs/2208.07339)
- **Steps:** (1) "extract the outliers (i.e. values that are larger than a certain threshold) by column" from the hidden states; (2) multiply outliers in FP16 and non-outliers in INT8; (3) dequantize and add. "Extracting all outliers with magnitude 6 or greater ... recovers full inference performance." It uses "row-wise quantization for the hidden state and column-wise quantization for the weight matrix," with absmax scaling to [-127, 127]. This matches the user's description. — [HF blog: bitsandbytes integration](https://huggingface.co/blog/hf-bitsandbytes-integration)
- **[IMPRECISE] "Zero degradation":** the evidence is lm-eval-harness on OPT-175B and BLOOM-176B, where differences were within standard error. — [HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration). The HF docs warn that "a lower threshold may be needed for more unstable models (small models or finetuning)." — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- **Threshold config:** `llm_int8_threshold` defaults to 6. Setting it to 0.0 "significantly speeds up inference at the potential cost of some accuracy loss." `llm_int8_skip_modules` (for example `["lm_head"]`) skips modules. — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- **Speed: slower than FP16.** "BLOOM-176B with LLM.int8() is about 15% to 23% slower than the fp16 version," with "larger slowdowns for smaller models, like T5-3B and T5-11B." After optimization, T5-3B went from 312 ms to 173 ms per token. — [HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration)
- **Memory:** 8-bit "halves the memory-usage." — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes). T5-11B drops from 42 GB in FP32 to 11 GB with the 8-bit modules. — [HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration)
- **Hardware:** LLM.int8() needs "NVIDIA Turing (RTX 20X0 series, T4) or newer." NF4/FP4 needs Pascal or newer. CUDA 11.8–13.0 is supported on Linux x86-64, aarch64 and Windows, as are Intel XPU, Gaudi and CPU backends. — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- **Usage and serialization:** quantize while loading with `BitsAndBytesConfig(load_in_8bit=True)`; no calibration is needed. 8-bit and 4-bit models can be saved or pushed to the Hub with recent versions. — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- **Fits a T4:** the HF docs say nested 4-bit quantization lets you fine-tune Llama-13B on a 16 GB T4. — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)

### Inferences
- For CompactPy, wrapping bitsandbytes through `BitsAndBytesConfig` is the obvious path for LLM.int8(). Re-implementing it from scratch gains nothing: the speed and memory benefit depends on bitsandbytes' INT8 tensor-core kernels, and a pure-PyTorch version would only simulate it.
- If the goal is memory rather than INT8 fidelity, 4-bit NF4 from the same library is usually the better T4 choice (4x versus 2x). This inference rests on the "reduces your memory-usage by 4x" line in the HF bitsandbytes docs.

### Gaps
- I found no recent (2025–2026) T4-specific tokens/s benchmark comparing LLM.int8() with FP16 for 0.5–1.5B models. The only measured slowdown figures are from the 2022 HF blog.
- I did not fetch the bitsandbytes GitHub release notes for the latest version number.

## Q3. GPTQ: the algorithm, implementations (AutoGPTQ versus GPTQModel), T4, and the cost of a reference implementation

### Takeaway
The user's GPTQ description is right on the core math. Three details need correcting. Dampening in the paper is 1% of the average diagonal, but the Transformers `GPTQConfig` default `damp_percent` is 0.1 (10%). Act-order is not in the paper; it was added later by implementations (`desc_act`, off by default in HF). The paper's calibration set is 128 random 2048-token C4 segments. AutoGPTQ is not supported by current Transformers; GPTQModel is the backend. GPTQModel's Marlin kernel needs Ampere, so on a T4 you rely on the other kernels.

### Cited Findings
- **Hessian and inverse:** H_F = 2·X_F·X_Fᵀ. Algorithm 1 uses H⁻¹ = (2XXᵀ + λI)⁻¹. — [GPTQ paper (arXiv 2210.17323)](https://arxiv.org/html/2210.17323)
- **Update rule:** δ_F = −(w_q − quant(w_q)) / [H_F⁻¹]_qq · (H_F⁻¹)_{:,q}. The user's row form `W[:, j+1:] -= (w_j − q_j)/[H⁻¹]_jj · H⁻¹[j, j+1:]` matches. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Fixed column order:** "any fixed order may perform well." Sharing one order across rows lets H⁻¹ be shared, which cuts runtime to O(max{d_row·d_col², d_col³}). — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Lazy batch updates:** "we apply the algorithm to B=128 columns at a time," with global updates once a block finishes. This confirms the user's block size of 128. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Cholesky reformulation:** the inverse-Hessian information is computed up front with a Cholesky decomposition, for numerical stability and speed. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Dampening:** "we always choose 1% of the average diagonal value." This matches the user's check. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **[CORRECTION] HF default differs from the paper:** `damp_percent` defaults to `0.1`, "Fraction of the average Hessian diagonal added for numerical stability." — [HF GPTQ docs](https://huggingface.co/docs/transformers/main/en/quantization/gptq.md)
- **[CORRECTION] Act-order is not in the paper:** the GPTQ paper does not mention ordering by descending Hessian diagonal. — [GPTQ paper](https://arxiv.org/html/2210.17323). In Transformers it is `desc_act` (default `False`), which "Quantizes columns in order of decreasing activation size (act-order). Can improve accuracy and slow down inference." — [HF GPTQ docs](https://huggingface.co/docs/transformers/main/en/quantization/gptq.md)
- **Calibration data:** "128 random 2048 token segments from the C4 dataset." — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Quantization time on one A100 80GB:** BLOOM-1.7B 2.9 min, BLOOM-3B 5.2 min, BLOOM-7.1B 10.0 min, OPT-13B 20.9 min, OPT-175B 4.2 h. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **WikiText-2 perplexity (FP16 / RTN-4bit / GPTQ-4bit / GPTQ-3bit):** OPT-1.3B 14.63 / 48.17 / 15.47 / 20.97. OPT-125M 27.65 / 37.28 / 31.12 / 53.85. BLOOM-560M 22.42 / 25.90 / 24.03 / 32.31. OPT-175B 8.34 / 10.54 / 8.37 / 8.68. GPTQ's gain over RTN is largest on small models, but small models still lose more in absolute terms. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Grouping:** g1024 improves perplexity by about 0.2 for about 0.02 extra bits; g128 improves it by roughly another 0.1 for about 0.15 extra bits. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Speed:** a 3-bit kernel at batch size 1 is about 3.25x faster than FP16 on A100 and about 4.5x on A6000. — [GPTQ paper](https://arxiv.org/html/2210.17323)
- **Transformers integration:** GPTQ runs "through Optimum and the GPT-QModel library" (`optimum>=1.24.0`, `gptqmodel>=1.4.3`). It supports 2, 3, 4 and 8 bits on CUDA, XPU and CPU. Defaults are `group_size=128` and `sym=True`. "Loading without GPT-QModel installed raises an ImportError. AutoGPTQ isn't supported." Example: `GPTQConfig(bits=4, dataset="c4", tokenizer=tok)` on `Qwen/Qwen3-0.6B`. Calibration "runs the model block by block." — [HF GPTQ docs](https://huggingface.co/docs/transformers/main/en/quantization/gptq.md)
- **GPTQModel status:** it is actively developed. PyPI shows version 7.14.0 with `requires_python >=3.11`, `torch>=2.15.0`, and `transformers<5.24,>=5.23.0`. — [PyPI gptqmodel JSON](https://pypi.org/pypi/gptqmodel/json). The README says `transformers>=5.26.0`, which conflicts with the PyPI pin, possibly because of an unreleased 7.15.0. — [GPTQModel GitHub](https://github.com/ModelCloud/GPTQModel)
- **GPTQModel on T4:** NVIDIA support is "Turing or newer, with backend-specific minimums," and "Marlin now requires NVIDIA Ampere or newer," so T4 cannot use Marlin. Torch and Triton kernels are listed. Compiled backends build on first use and need a compiler plus the CUDA toolkit. — [GPTQModel GitHub](https://github.com/ModelCloud/GPTQModel)
- **llm-compressor** also implements GPTQ, saving in the vLLM-oriented compressed-tensors format. — [llm-compressor GitHub](https://github.com/vllm-project/llm-compressor)

### Inferences
- **Reference implementation needs:**
  - a calibration loader (for example 128 × 2048-token C4 segments, fewer for small models);
  - layer-by-layer processing: capture the inputs to block 0, then for each transformer block register forward hooks on each `nn.Linear` to accumulate H = 2XXᵀ/n;
  - per Linear: dampen, Cholesky-invert, then run the column loop in blocks of B=128 with per-group scale and zero recomputation;
  - re-run the block on the quantized weights so the next block gets the right inputs;
  - INT4 packing (two nibbles per uint8, or eight per int32 as GPTQ checkpoints do) plus a dequant-on-the-fly Linear.

  All of this needs only torch ops (`torch.linalg.cholesky`, `cholesky_inverse`), so a pure-PyTorch reference is feasible. This is inference from the paper's algorithm description.
- **Timing on T4 (inference):** BLOOM-1.7B took 2.9 min on an A100 in the paper, and a T4 has much lower FP16 throughput and bandwidth. A 0.5–1.5B model would plausibly take minutes to roughly half an hour on T4. No measured source was found.
- **Speed and memory caveat:** a pure-PyTorch dequantize-then-matmul INT4 Linear saves VRAM but will likely be slower than FP16 at inference, because no fused kernel is involved. For real speedups CompactPy should wrap GPTQModel or Transformers' `GPTQConfig`. The from-scratch version is mainly educational or for fake-quant evaluation.
- **Colab dependency risk:** `torch>=2.15.0` and the narrow Transformers pin mean GPTQModel may require upgrading torch in Colab. I did not verify Colab's current preinstalled torch.

### Gaps
- No measured GPTQ or AWQ quantization time on T4 for 0.5–1.5B models was found.
- I did not check the archive status of the AutoGPTQ repo directly. HF only says "AutoGPTQ isn't supported."
- I did not verify Colab's current default torch or Transformers versions, or whether the free tier still defaults to T4.
- The PyPI and README Transformers pins for GPTQModel conflict (5.23.x versus >=5.26.0).

## Q4. KIVI KV-cache quantization and what HF transformers already ships

### Takeaway
The user's KIVI description is correct: keys per-channel, values per-token, 2- or 4-bit asymmetric, and a full-precision residual of recent tokens. The paper fixes the group size at 32 and the residual length R at 128 by default (32 in some experiments). Transformers already ships `QuantizedCache` (`cache_implementation="quantized"`) with quanto (the default), HQQ and fp8 backends. Its docstring says it is "similar to" KIVI, but it is not KIVI: K and V use the same quantization axis, and it dequantizes and re-quantizes the whole cache each time the residual fills. `QuantoQuantizedCache`/`HQQQuantizedCache` appear to be replaced by `QuantizedCache` plus per-backend layer classes. optimum-quanto, the default backend, is in maintenance mode.

### Cited Findings
- **KIVI algorithm:**
  - "key cache should be quantized per-channel" and "value cache should be quantized per-token."
  - Group size G = 32 for all experiments. Residual R = 128 by default, with R = 32 also reported.
  - 2-bit (KIVI-2) and 4-bit (KIVI-4).
  - Asymmetric: the zero-point is the group minimum and the scale is (max−min)/(2^B−1), with round-to-nearest.
  - Keys are grouped and quantized once the residual reaches R (R divisible by G). Values sit in a FIFO; once it reaches R, the oldest token is quantized per-token.
  - Prefill passes exact K/V to later layers but stores only the quantized cache.

  — [KIVI paper (arXiv 2402.02750)](https://arxiv.org/html/2402.02750)
- **KIVI efficiency (Llama-2-7B, A100 80GB):** "2.6× less peak memory (including model weight)," up to 4x larger batch, and 2.35–3.47x throughput. — [KIVI paper](https://arxiv.org/html/2402.02750)
- **KIVI accuracy, 16-bit versus KIVI-2:**
  - Llama-2-7B: CoQA 63.88 → 63.05, GSM8K 13.50 → 12.74.
  - Mistral-7B: GSM8K 38.36 → 36.01.
  - LongBench average for Llama-2-7B: 44.52 → 44.27.
  - "Up to 2% accuracy drop" for Llama and Mistral.
  - Falcon-7B (multi-query attention) needs KIVI-4.

  — [KIVI paper](https://arxiv.org/html/2402.02750)
- **What Transformers ships:**
  - `QuantizedCache` via `cache_implementation="quantized"` plus `cache_config`.
  - Backends: `quanto` (int2, int4; the default), `hqq` (int1, int2, int3, int4, int8), and `fp8` (`float8_e4m3fn`, per-tensor, which rejects `nbits`, `axis_key`, `axis_value`, `q_group_size` and `residual_length`).
  - Recommended axes are `axis_key=axis_value=1` for hqq and `0` for quanto.
  - Warning: "Quantizing the cache can harm latency if the context length is short and there is enough GPU memory."
  - The cache comparison table says the quantized cache has no sliding-layer support, no offloading and no `torch.compile`, and "Low" memory.

  — [HF KV cache docs](https://huggingface.co/docs/transformers/main/en/kv_cache)
- **Source defaults:** `QuantizedLayer` / `QuantoQuantizedLayer` / `HQQQuantizedLayer` take `(nbits=4, axis_key=0, axis_value=0, q_group_size=64, residual_length=128)`. The docstring says "similar to what is described in the" KIVI paper (2402.02750) but that quantization is done with the same `q_group_size` scheme for both K and V, unlike the paper. `update()` appends to an unquantized residual buffer. When the buffer would reach `residual_length`, it **dequantizes the stored cache, concatenates the residual and new states, re-quantizes everything,** and clears the residual. `CacheLayerMixin` abstract methods are `lazy_initialization`, `update`, `get_mask_sizes`, `get_seq_length` and `get_max_length`; `BaseQuantizedLayer` adds abstract `_quantize`/`_dequantize`. — [transformers cache_utils.py (main)](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/cache_utils.py)
- **[CORRECTION] HF is not KIVI:** "In the method we integrated in Transformers the key and values are both quantized per-token" (KIVI splits per-channel K and per-token V). The blog recommends residual length 128. Int4 gives "roughly an x2.5 memory saving." With Flash Attention on an 80 GB A100, the quantized cache "can support up to 128k tokens" versus 40k for FP16. — [HF blog: KV cache quantization](https://huggingface.co/blog/kv-cache-quantization)
- **Conflict on axis semantics:** the blog says per-token for both K and V, while the current source docstring describes per-channel grouping for both. Either way K and V share one scheme, which is unlike KIVI. — [HF blog](https://huggingface.co/blog/kv-cache-quantization); [cache_utils.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/cache_utils.py)
- **HF quality numbers:**
  - Int4 perplexity is "almost the same as the original fp16," and int2 degrades.
  - LongBench, quanto int4 versus FP16: TREC 63.0/63.0, SAMSum 41.3/41.12, TriviaQA 84.76/84.28.
  - Quanto int2 collapses (SAMSum 14.04).
  - Speed falls at larger batch sizes, and weight plus KV quantization together "can lead to a threefold decrease in speed."
  - There are "no optimized kernels in the quanto library."

  — [HF blog](https://huggingface.co/blog/kv-cache-quantization)
- **optimum-quanto is in maintenance mode:** "This project is currently in maintenance mode." It points to bitsandbytes and torchAO for active development, and only minor fixes are accepted. — [optimum-quanto GitHub](https://github.com/huggingface/optimum-quanto)
- **GPTQModel also offers runtime KV-cache compression** ("SealKV", "TurboQuant"). — [GPTQModel GitHub](https://github.com/ModelCloud/GPTQModel)

### Inferences
- **A faithful KIVI subclass is a real addition, not a duplicate.** A `QuantizedLayer` subclass with per-channel keys and per-token values, G=32, R=128, a streaming append that quantizes only the newly filled group instead of re-quantizing the whole cache, and asymmetric min/max int2/int4 packing into uint8 would differ meaningfully from what Transformers ships. Because the HF re-quantize-all approach compounds rounding error and costs O(cache) per flush, this is the natural concrete content for the empty `KVCacherPruner` placeholder. This is an inference from comparing the source and the paper.
- **The default backend is a risk.** Quanto is in maintenance mode, so a pure-torch quantize/dequantize (no external backend) or the HQQ backend is safer to depend on.
- **Relation to CompactPy's mission:** KV-cache quantization reduces memory per context token, about 2.5x at int4 per HF and 2.6x peak with weights per KIVI. That lets a *locally hosted* model hold longer RAG contexts or agent memory in the same VRAM, which is complementary to CompactPy's text-level token reduction. It does **nothing** for hosted API models (OpenAI, Anthropic and others), where CompactPy's prompt compression is the only lever. Weight quantization (AWQ, GPTQ, LLM.int8()) likewise applies only to local `transformers` models.

### Gaps
- I did not fetch the KIVI official GitHub (jy-yuan/KIVI) to check maintenance status, its CUDA kernels, or Turing compatibility.
- I did not verify whether `QuantoQuantizedCache`/`HQQQuantizedCache` still exist as deprecated aliases; the source fetch was truncated before the `Cache` subclasses.
- I found no measured KV-cache quantization numbers on T4 specifically.

## Q5. Overall recommendation inputs: wrap a library or build from scratch, and T4 viability

### Takeaway
On a free-tier T4 the low-friction, maintained paths are:
- bitsandbytes (LLM.int8() and NF4), which officially supports T4;
- Transformers `GPTQConfig` through GPTQModel, which works on Turing but not with the Marlin kernel, and pins recent torch and Transformers versions;
- Transformers' built-in `QuantizedCache`.

AutoAWQ is archived, so AWQ should come either from llm-compressor or GPTQModel, or from a small from-scratch reference. Pure-PyTorch reference implementations of AWQ, GPTQ and KIVI are reasonable for correctness and memory demonstrations, but without fused kernels they will not show speedups.

### Cited Findings
- LLM.int8() minimum hardware is Turing (T4). — [HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- AutoAWQ is archived and deprecated, with llm-compressor as successor; AutoAWQ needed CC 7.5 or later. — [AutoAWQ GitHub](https://github.com/casper-hansen/AutoAWQ)
- GPTQModel supports "Turing or newer," but Marlin needs Ampere or newer. — [GPTQModel GitHub](https://github.com/ModelCloud/GPTQModel)
- Transformers no longer supports AutoGPTQ; it requires GPT-QModel. — [HF GPTQ docs](https://huggingface.co/docs/transformers/main/en/quantization/gptq.md)
- The Transformers quantized KV cache needs no extra dependency with the `fp8` backend; quanto and hqq are optional backends. — [HF KV cache docs](https://huggingface.co/docs/transformers/main/en/kv_cache)
- Most quantize-on-load methods need no calibration; GPTQ "is the exception because it calibrates on a dataset while the model loads." — [HF quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)

### Inferences
- **Suggested split for an optional `compactpy[torch]` extra:**
  - (a) thin wrappers that build `BitsAndBytesConfig`, `GPTQConfig` and `cache_implementation="quantized"`;
  - (b) a from-scratch, pure-PyTorch `compactpy.quant` with RTN, AWQ scale search plus clipping, and GPTQ (Cholesky, B=128 lazy batches, groups of 128), using fake-quant for evaluation plus real uint8 nibble packing with a dequantize-on-forward Linear;
  - (c) a KIVI-faithful `QuantizedLayer` subclass filling the `KVCacherPruner` placeholder.
- **Scope the claims:** CompactPy's documentation should say weight quantization gives about 2x (INT8) or about 4x (INT4) **weight** memory reduction, not total VRAM, since activations and KV are unchanged. It should not claim "zero degradation" for small (0.5–1.5B) models, where the GPTQ and AWQ tables show measurable perplexity increases.
- **The user's "~4x VRAM reduction" for AWQ is imprecise:** the paper says 4x *weight* memory. Total VRAM savings are smaller because of FP16 embeddings and lm_head, activations and the KV cache. The HF AWQ 7B example uses about 4.0–4.5 GB, against roughly 14 GB for FP16 weights alone (that 14 GB figure is inferred from 7B × 2 bytes).

### Gaps
- No T4-specific end-to-end benchmark (tokens/s, VRAM) for any of the four methods on 0.5–1.5B models was found.
- Colab's current default GPU and preinstalled torch/Transformers versions were not verified, so compatibility with GPTQModel's `torch>=2.15.0` pin is unconfirmed.
