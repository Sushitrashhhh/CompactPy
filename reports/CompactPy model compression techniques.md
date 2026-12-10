# CompactPy should compress caches, not architectures

Of the techniques on the list, only a handful belong in CompactPy, and the one most worth building from scratch is **KIVI-style KV-cache quantization**. It fills the empty `KVCacherPruner` stub and adds something Hugging Face does not ship. The rest of the plan is a **measurement harness** (built from scratch), **LLM.int8()/NF4 through bitsandbytes** and **SDPA attention routing** (both thin wrappers over what transformers already does), and **encoder distillation** reframed as layer-reduction of CompactPy's own MiniLM model. The six architecture swaps (Reformer, Linformer, Mamba, RetNet, Hyena, Longformer-via-flex_attention) all change what the network computes. They need pretraining or multi-GPU distillation that a Colab session cannot afford. Movement Pruning and SparseGPT give **no memory or speed benefit on a T4**, because unstructured sparsity stays dense in PyTorch and 2:4 sparsity needs compute capability 8.0 or higher. Activation checkpointing is a training-only, one-line Hugging Face flag. Behind all of this sits a framing fact: **none of these model-level techniques reduces the tokens sent to a hosted LLM API**, which is CompactPy's core value. They only help when the user runs a local transformers model, so they belong in an optional `compactpy.models` subpackage and must not be marketed as API cost savings. Most of the user's descriptions of the mechanics are right in outline. Each section below lists the specific corrections, several of which would produce wrong code if left uncorrected. A housekeeping note: the request says "15 techniques" but names **17** (counting the benchmark harness, Longformer/flex_attention, activation checkpointing and KIVI). This report covers all 17.

## Only five of seventeen techniques serve a prompt-compression library

The surveyed ecosystem separates three layers, and no library spans them all. LLMLingua compresses prompt *text* with a small model and leaves the target LLM untouched ([microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)). NVIDIA's kvpress hooks attention inside a Hugging Face model at prefill and compresses the *context's KV cache*; the question is excluded, so one compressed context can be queried many times ([NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)). Weight compressors such as llm-compressor and torchao produce *smaller checkpoints* and do no prompt compression ([vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor); [pytorch/ao](https://github.com/pytorch/ao)). The research found **no precedent for one library doing both text-level prompt compression and weight quantization or pruning as first-class features**. That is not a prohibition, but it signals that CompactPy needs a clear internal boundary.

The boundary follows from the mission. KV-cache compression is "context compression at the model level": it lets a locally hosted model keep more RAG context or agent memory in the same VRAM, which complements CompactPy's token reduction. Weight compression (AWQ, GPTQ, LLM.int8(), SparseGPT, distillation) is a different product. It shrinks the model, not the prompt. Architecture swaps are model *choices*, not passes you apply to an existing checkpoint. These three distinctions are this report's synthesis of the notes, not a quoted source.

A premise in the request also needs correcting before any packaging decision. **CompactPy's core is not torch-free today.** It hard-depends on `sentence-transformers>=3.0.0` (local `pyproject.toml`), and the current sentence-transformers release requires `torch>=2.2` and `transformers>=5.0.0,<6.0.0` ([sentence-transformers pyproject](https://raw.githubusercontent.com/huggingface/sentence-transformers/main/pyproject.toml)). Building on Hugging Face transformers therefore adds **no new framework**. The new install weight comes only from packages like bitsandbytes, kvpress, gptqmodel and mamba-ssm, and that is what the optional extras should guard.

The table below gives the verdict for each technique. "Fit" means fit with CompactPy's mission; "T4" means the free Colab tier (Turing, sm_75). The sections after it give the evidence and corrections.

| # | Technique | User's mechanic | Fit | Free T4 | Paid tier (L4/A100/H100) | Decision |
|---|---|---|---|---|---|---|
| 1 | Reformer reversible blocks | Mostly right; x1, x2 are full-width copies, not halves | None (training-only memory) | Runs, no benefit | Same | **Skip** (educational at most) |
| 2 | Linformer | Missing 1/√d_k; k is tunable, not fixed at 256 | None (needs pretraining; encoder-only) | Runs, no pretrained use | Same | **Skip** |
| 3 | FlashAttention / SDPA dispatch | Online softmax right; **SDPA does not pick Flash on T4** | Low–medium (local scorers only) | Mem-efficient backend only | Flash-2 / cuDNN auto | **Wrap**: default `sdpa` plus a backend-report helper |
| 4 | Mamba S6 | B̄ = ΔB is Euler, not the paper's ZOH; Δ has a learned bias | Low | HF slow path works; mamba-ssm install fragile | Better | **Defer**; optional benchmark target via HF `MambaForCausalLM` |
| 5 | RetNet | D must be 0 for n < m; xPos rotation, GroupNorm and swish gate omitted | None | No HF class; fla kernels are Triton (CC 8.0+ officially) | fla works | **Skip** |
| 6 | Hyena | FFT conv must be zero-padded to 2L; operator is an order-N recurrence | None | Runs, no pretrained use | Same | **Skip** |
| 7 | Movement Pruning | STE trick gradient-correct; needs task fine-tuning | None | Trains, **zero speed/memory gain** | Same | **Skip** |
| 8 | DistilBERT | 5/2/1 and T = 2 are HF-script values; supervised term is MLM; layers [0,2,4,7,9,11] | Medium if reframed | Pretraining-scale infeasible | Infeasible | **Reframe**: wrap sentence-transformers layer-reduction distillation |
| 9 | AWQ | Right, but omits weight clipping; "4x" is weights only | Low (local models) | Reference feasible; AutoAWQ archived | llm-compressor | **Build reference** (phase 5) or skip |
| 10 | LLM.int8() | Right; "zero degradation" shown only at 175B; slower than FP16 | Low–medium | **Officially supported** | Supported | **Wrap** bitsandbytes |
| 11 | TinyBERT | Attention loss uses **pre-softmax** scores; needs data augmentation | Medium if reframed | Task stage only | Task stage only | **Fold into** #8's distillation module |
| 12 | GPTQ | Core math right; HF damp default 0.1 ≠ paper 1%; act-order not in paper | Low (local models) | Reference feasible; GPTQModel pins clash with Colab | Wrapper easier | **Build reference**; opt-in `GPTQConfig` wrapper |
| 13 | SparseGPT | User's saliency suspicion correct; 2:4 needs CC ≥ 8.0 | None | No benefit | 2:4 ecosystem withdrawn in 2026 | **Skip** |
| 14 | Efficiency benchmark harness | Sound idea; Tay et al. attribution wrong; metric methods need fixing | **High** | Yes | Yes | **Build from scratch** (first) |
| 15 | Longformer via flex_attention | abs()/OR mask is wrong for causal LMs; prototype API; T4 unreliable | Low | **Not reliable** | Works | **Skip flex**; use a StreamingLLM sink+window cache policy instead |
| 16 | Activation checkpointing | Mechanics right; "60–70% VRAM" unverified | None (training-only) | Yes | Yes | **Skip** (use HF flag if training is ever added) |
| 17 | KIVI KV-cache quantization | Correct; G = 32, R = 128 | **High** | Pure-torch path works | Same | **Build from scratch** (second) |

## A free T4 is a Turing card, and that removes half the menu

Every Colab decision turns on one number: the **T4's compute capability is 7.5**, while A100 is 8.0 and L4 is 8.9 ([NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus)). A whole class of kernels sets its floor at 8.0. PyTorch's SDPA source gates the FlashAttention backend to sm80–sm121 and cuDNN attention likewise, but accepts the **memory-efficient backend on sm50–sm121, so T4 gets mem-efficient attention and the math fallback only** ([pytorch sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)). The official flash-attn package supports Ampere, Ada and Hopper and sends Turing users to a separate, reduced "flash-attention-turing" repo ([Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)). Triton officially supports "Compute Capability 8.0+" ([triton-lang/triton](https://github.com/triton-lang/triton)). Semi-structured 2:4 sparsity needs cuSPARSELt, which requires CC 8.0 ([cuSPARSELt](https://docs.nvidia.com/cuda/cusparselt/getting_started.html)). And Unsloth gates FlexAttention off on pre-Ampere GPUs because "flex_attention Triton kernels require sm80+" ([unsloth PR #4302](https://github.com/unslothai/unsloth/pull/4302)). The sm80+ claim for FlexAttention comes from a community project; PyTorch's own 2.15 docs state no compute-capability floor ([PyTorch flex_attention docs](https://docs.pytorch.org/docs/2.15/nn.attention.flex_attention.html)).

What a free user actually receives is itself partly unverified. Google's FAQ names no GPU models. It says free-tier GPU access is "heavily restricted", types "vary over time", and free sessions last "at most 12 hours" ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). The claim that free means T4 and paid adds L4, A100 and H100 rests on **third-party 2026 guides** ([fastero.com](https://fastero.com/blog/google-colab-gpu)). Treat T4 as the design floor, not a guarantee.

Software versions on Colab create a second, less obvious constraint: **several wrapper libraries pin versions that clash with Colab's preinstalled stack**. Colab's GPU image freeze lists `torch==2.14.1+cu130`, `transformers==5.24.1`, `accelerate==1.16.0` and `torchao==0.10.0`, with **bitsandbytes and flash-attn absent** ([pip-freeze.gpu.txt](https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.gpu.txt)). The official runtime table says PyTorch 2.11.0 for runtime 2026.10, with Python 3.13 (3.12.13 on 2026.07 and 2026.04) ([Colab runtime FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)). The freeze's header says it may run ahead of production, so every notebook must print versions in its first cell. Against that stack:

- kvpress requires `transformers>=4.56.0,<5.3` ([kvpress pyproject](https://raw.githubusercontent.com/NVIDIA/kvpress/main/pyproject.toml)).
- GPTQModel 7.14.0 requires `torch>=2.15.0` and `transformers>=5.23.0,<5.24` ([PyPI gptqmodel](https://pypi.org/pypi/gptqmodel/json)).
- AutoAWQ is archived, and the HF docs warn that it "downgrades Transformers to version 4.47.1" ([AutoAWQ](https://github.com/casper-hansen/AutoAWQ); [HF AWQ docs](https://huggingface.co/docs/transformers/main/en/quantization/awq.md)).

Installing any of these on Colab would therefore likely reinstall torch or transformers. This is an inference from the version specifiers; it was not tested in a live session. The practical consequence shapes the whole plan: **wrap only what is built into transformers or installs cleanly, such as bitsandbytes, and write pure-PyTorch code where the alternative is a version-pinned third-party stack.**

CompactPy's `requires-python = ">=3.12"` works on every current Colab runtime (3.12 or 3.13). However, `setup.py` declares `python_requires=">=3.9"`, which contradicts `pyproject.toml` (local files). That should be fixed, or the redundant `setup.py` removed.

## Corrections and decisions, technique by technique

### Architecture swaps need retraining that no Colab tier can pay for

**Reformer reversible blocks.** The user's equations match the paper: y1 = x1 + F(x2), y2 = x2 + G(y1), inverted as x2 = y2 − G(y1), x1 = y1 − F(x2), with F as attention and G as the feed-forward layer ([Reformer](https://arxiv.org/abs/2001.04451)). Two corrections apply. First, Reformer **does not split X in half**: it gives "both x1 and x2 … size d_model", and channel splitting is the earlier RevNet design. Second, the memory claim holds only for depth. Reversibility removes the n_l factor, but activations remain O(b·l·d_model), FFN chunking is needed to remove the d_ff term, and the l² attention term remains unless LSH attention is also used ([Reformer](https://arxiv.org/abs/2001.04451)). The paper says reversibility "does change the model", and Hugging Face ships Reformer only as its own architecture with its own checkpoints ([HF Reformer docs](https://huggingface.co/docs/transformers/main/en/model_doc/reformer)). Because the savings are in backprop activations, a library that runs pretrained models for inference gains nothing. **Decision: skip.** If it is ever written as a teaching module, it must replay dropout RNG state during reconstruction, and fp16 reconstruction drift is a risk. Both cautions are engineering inference, not sourced.

**Linformer.** The paper's head is softmax(QW^Q(E·KW^K)ᵀ/√d_k)·F·VW^V ([Linformer](https://arxiv.org/abs/2006.04768)). The user **omitted the 1/√d_k scale**. Their E, F ∈ R^{k×N} is the dimensionally consistent reading even though the paper's text writes n×k. **k is a choice, not 256**: the paper reports near-parity at k = 128 for n = 512 and k = 256 for n = 1024, and its theory gives k = O(d/ε²). Every result comes from RoBERTa-style MLM pretraining from scratch on 64 V100s ([Linformer](https://arxiv.org/abs/2006.04768)). Because E mixes positions, every output sees every input. That makes Linformer unsuitable for causal decoding as written; this is an inference from the equation. In FlashAttention's Long Range Arena comparison, Linformer ran 2.5× faster than the baseline against FlashAttention's 2.4×, but its average accuracy was lower, 54.9 against 59.8 ([FlashAttention](https://arxiv.org/abs/2205.14135)). Exact attention made the approximation pointless. **Decision: skip.**

**FlashAttention / SDPA dispatch.** The online-softmax description is correct. FlashAttention keeps a running row-max and denominator and rescales earlier partial sums by exp(m_old − m_new). FlashAttention-2 postpones the final 1/ℓ normalisation to the end of the loop ([FlashAttention-2](https://arxiv.org/abs/2307.08691)). The correction is about hardware: **"SDPA dispatches to FlashAttention automatically" is false on a T4**, which uses the memory-efficient kernel ([sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)). All HF attention backends "perform the same computation", and SDPA is already the default `attn_implementation` ([HF attention backends](https://huggingface.co/docs/transformers/main/en/attention_interface)). Reimplementing FlashAttention would therefore be slower than the built-in kernel and unsupported on T4. Forcing `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` on a T4 would fail. **Decision: wrap.** Load every local model with `attn_implementation="sdpa"` and add a small `compactpy.models.env.report()` that prints the GPU, its compute capability and which SDPA backends succeed. The same code then gets FlashAttention-2 or cuDNN automatically on paid L4, A100 and H100 tiers.

**Mamba S6.** Two corrections. Δ is softplus(*Parameter* + Linear(x)), so it carries a learned bias and is broadcast across D channels. And **B̄ = ΔB is a first-order simplification**: the paper's zero-order-hold rule is B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB ([Mamba](https://arxiv.org/abs/2312.00752)). These symbols were reconstructed from garbled PDF text, and the research did not check which form the official CUDA kernel uses. O(1) state per token is correct, though HF's cache also holds a short causal-conv buffer ([HF Mamba docs](https://huggingface.co/docs/transformers/main/en/model_doc/mamba)).

Transformers ships `MambaForCausalLM` natively and runs without `mamba-ssm` on a slower pure-PyTorch path. The fast kernels compile for sm_75 ([mamba setup.py](https://github.com/state-spaces/mamba/blob/main/setup.py)), but Colab installs have broken before ([state-spaces/mamba #607](https://github.com/state-spaces/mamba/issues/607)). Converting an existing transformer costs far more than Colab offers: Mamba-in-the-Llama's 8B distillation took "eight days on 8xA100" ([arXiv:2408.15237](https://arxiv.org/abs/2408.15237)), and even LoLCATs linearisation needs about 6.5 A100-hours for 8B ([arXiv:2410.10254](https://arxiv.org/abs/2410.10254)). **Decision: defer.** At most, allow a pretrained `state-spaces/mamba-*-hf` checkpoint as a benchmark target or constant-memory scorer, with `mamba-ssm` as an optional extra. Its quality as a compression scorer is unverified.

**RetNet.** The parallel form needs **D_nm = 0 for n < m**: the paper says D "combines causal masking and exponential decay". Q and K also carry an xPos-style rotation Θ. The full block adds per-head γ, GroupNorm and a swish gate ([RetNet](https://arxiv.org/abs/2307.08621)). The recurrent form S_n = γS_{n−1} + K_nᵀV_n is correct as stated. RetNet models were trained from scratch on 100B tokens. No first-party HF class was found; the practical implementation is flash-linear-attention, whose Triton kernels show no Turing validation ([fla](https://github.com/fla-org/flash-linear-attention)). **Decision: skip.**

**Hyena.** The full operator is an order-N recurrence, z^{n+1} = x^n ⊙ (h^n ∗ z^n), so "x ⊙ v" describes one step (H3 is order 2). More importantly for code, a length-L `irfft(rfft(x)·rfft(h))` is **circular and leaks future tokens**. The paper's causal recipe is to zero-pad, so use n = 2L and truncate ([Hyena](https://arxiv.org/abs/2302.10866)). Its language-model results are pretraining runs. **Decision: skip.**

**Longformer via flex_attention.** The API description is right: `mask_mod(b, h, q_idx, kv_idx) -> bool`, then `create_block_mask`, which gives a fused kernel through `torch.compile` that skips masked blocks ([PyTorch FlexAttention blog](https://pytorch.org/blog/flexattention/)). It is still a **prototype in PyTorch 2.15** ([docs](https://docs.pytorch.org/docs/2.15/nn.attention.flex_attention.html)), and T4 support is doubtful (see above).

The mask itself is wrong for decoder LMs. `abs(q−kv) ≤ w OR kv in globals` is Longformer's *bidirectional encoder* pattern ([Longformer](https://arxiv.org/abs/2004.05150)). For a causal HF LM the official pattern **ANDs** the window with `q_idx >= kv_idx`, and global *queries* would see the future. "No O(N²) memory" holds for attention scores, but the BlockMask metadata is O((N/128)²) (about 60 MB at 1M tokens), and the KV cache still grows. Also, `create_block_mask` is "relatively expensive" and should be built once per forward pass ([FlexAttention blog](https://pytorch.org/blog/flexattention/)).

The decisive problem is quality. A sliding window on a pretrained full-attention model "fails when the text length surpasses the cache size" unless the first tokens are kept as **attention sinks**, and even then "the context window remains unchanged" ([StreamingLLM](https://arxiv.org/abs/2309.17453); [streaming-llm FAQ](https://github.com/mit-han-lab/streaming-llm)). **Decision: skip flex_attention as a feature.** Put the same idea into the KV cache as a sink-plus-recent-window eviction policy, which works with any attention backend. HF's own `SinkCache` was moved to the Hub and is reported broken on transformers 5.x ([sink_cache discussion](https://huggingface.co/transformers-community/sink_cache/discussions/1)), so there is a genuine gap to fill.

### Four quantizers: one wrapper, one conditional wrapper, two references

**LLM.int8().** The user's description matches the method: outlier columns with magnitude ≥ 6.0 stay in FP16, X is quantized row-wise and W column-wise with absmax/127, then an INT8 matmul, dequantize and add ([HF bitsandbytes blog](https://huggingface.co/blog/hf-bitsandbytes-integration)). Two claims need qualifying:

- **"Zero degradation" was shown on OPT-175B and BLOOM-176B.** HF's docs warn that "a lower threshold may be needed for more unstable models (small models …)" ([HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)).
- **It is slower than FP16:** 15–23% slower on BLOOM-176B, "with larger slowdowns for smaller models" ([HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration)).

It halves weight memory, needs no calibration, and **officially supports "Turing (RTX 20X0 series, T4) or newer"** ([HF bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)). A from-scratch version would only simulate the INT8 tensor-core kernels that produce the benefit. **Decision: wrap** `BitsAndBytesConfig(load_in_8bit=True)` and expose NF4 beside it. The docs say 4-bit reduces memory 4x, so NF4 is usually the better T4 choice when memory is the goal (an inference from that line). bitsandbytes is not preinstalled on Colab, so the extra must install it.

**GPTQ.** The core math is right: H = 2XXᵀ, the error-feedback update δ = −(w_q − quant(w_q))/[H⁻¹]_qq · H⁻¹_{:,q}, lazy batches of B = 128, and Cholesky precomputation ([GPTQ](https://arxiv.org/html/2210.17323)). Three corrections follow:

- **Dampening:** the paper's "1% of the average diagonal" differs from HF's `damp_percent=0.1` default.
- **Act-order is not in the paper.** It is an implementation addition (`desc_act`, off by default).
- **Calibration:** the paper used 128 random 2048-token C4 segments.

Sources: [HF GPTQ docs](https://huggingface.co/docs/transformers/main/en/quantization/gptq.md); [GPTQ](https://arxiv.org/html/2210.17323).

Small models lose most in absolute terms. OPT-125M goes from 27.65 to 31.12 WikiText-2 perplexity at 4-bit, while OPT-175B goes from 8.34 to 8.37 ([GPTQ](https://arxiv.org/html/2210.17323)). Transformers now routes GPTQ only through GPTQModel ("AutoGPTQ isn't supported"). GPTQModel works on Turing but not with Marlin, which "requires NVIDIA Ampere or newer" ([GPTQModel](https://github.com/ModelCloud/GPTQModel)), and its pins clash with Colab (see above).

**Decision:** build a pure-PyTorch reference GPTQ. It needs only `torch.linalg.cholesky` and forward hooks, plus nibble packing and a dequantize-on-forward Linear. Add an opt-in `GPTQConfig` wrapper that is used only when the environment resolves. The reference saves VRAM but will likely be slower than FP16 at inference without a fused kernel (inference). Document it as an evaluation and memory tool, not a speed-up.

**AWQ.** The user has the core right: s = s_X^α, a 20-point α grid over [0, 1], the output-error objective ‖Q(W·diag(s))(diag(s)⁻¹X) − WX‖, INT4 with group size 128, and no backprop ([AWQ](https://arxiv.org/html/2306.00978)). Three corrections:

- **The weight-clipping step is missing** ("We further apply weight clipping to minimize the MSE error").
- The paper folds 1/s into "the previous operator" and never says LayerNorm. Folding into the preceding norm is right for q/k/v and gate/up but not for o_proj or down_proj (inference).
- **"~4x VRAM" is really 4x *weight* memory.** HF's AWQ example for a 7B model uses about 4.0–4.5 GB ([HF AWQ docs](https://huggingface.co/docs/transformers/main/en/quantization/awq.md)).

Transformers cannot run AWQ quantization itself; AWQ checkpoints are load-only ([HF quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)). AutoAWQ "is officially deprecated", with llm-compressor as its successor ([AutoAWQ](https://github.com/casper-hansen/AutoAWQ)). llm-compressor's README is silent on T4 support. **Decision:** a pure-PyTorch AWQ (scale search plus clipping) can share the packing and calibration code with the GPTQ reference, at low priority.

**KIVI.** The user's description is correct: keys per-channel, values per-token, 2- or 4-bit asymmetric (zero-point at the group minimum, scale (max − min)/(2^B − 1)), and a full-precision residual window. The defaults are **group size 32 and residual R = 128**. KIVI-2 cost Llama-2-7B only 44.52 → 44.27 on the LongBench average, and gave **2.6x less peak memory including weights** on an A100 ([KIVI](https://arxiv.org/html/2402.02750)).

The key finding is that **Hugging Face's `QuantizedCache` is not KIVI**. It applies the same quantization scheme to K and V. When the residual fills, it "dequantizes the stored cache, concatenates … re-quantizes everything" ([cache_utils.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/cache_utils.py)). HF's blog says "the key and values are both quantized per-token" ([HF KV quantization blog](https://huggingface.co/blog/kv-cache-quantization)). The blog and current source disagree on the axis, but either way K and V share one scheme.

The default quanto backend is "in maintenance mode" ([optimum-quanto](https://github.com/huggingface/optimum-quanto)), and HF warns that cache quantization "can harm latency if the context length is short" ([HF KV cache docs](https://huggingface.co/docs/transformers/main/en/kv_cache)). **Decision: build from scratch** as a `QuantizedLayer` subclass in pure PyTorch. It would quantize per-channel K and per-token V with G = 32 and R = 128, quantize only each newly filled group rather than re-quantizing everything, and pack into uint8. That makes it CPU-testable and free of extra dependencies. It is the natural content for `compactpy/compressors/kv_cache.py`, which today is a `return cache` placeholder.

### Pruning yields nothing on a T4; distillation survives only at encoder scale

**Movement Pruning.** The STE is right. The paper's ∂L/∂S_ij = (∂L/∂a_i)·W_ij·x_j is exactly what `M + S − S.detach()` produces, though a custom autograd Function avoids floating-point non-exact masks (reasoning, not sourced). The method also has pieces the user left out: a cubic sparsity schedule with warm-up and cool-down, a separate "soft" variant with threshold and regularizer, and best results that need distillation from a fine-tuned teacher during **6–10 epochs of task fine-tuning** ([Movement Pruning](https://arxiv.org/abs/2005.07683)).

The output is unstructured sparsity. PyTorch's prune utility keeps `weight_orig` plus a mask, so it uses *more* memory until `prune.remove`, which leaves a dense tensor full of zeros ([PyTorch pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)). **Decision: skip.** The structured successor that does produce speed-ups (nn_pruning "filled") was seen only in search summaries and its maintenance status is unverified ([nn_pruning](https://github.com/huggingface/nn_pruning)).

**SparseGPT.** The user's suspicion is right. Eq. 3's saliency is **w²/[H⁻¹]_mm, not squared**. Algorithm 1 squares the diagonal only because H⁻¹ has been overwritten by its Cholesky factor by then ([SparseGPT](https://arxiv.org/abs/2301.00774)). This derivation should be checked against the reference source before anyone ships it. Small models suffer: OPT-125M goes from 27.66 to 36.85 perplexity at 50% sparsity.

GPU speed-ups exist only for 2:4 sparsity on "Ampere and newer". PyTorch's 2:4 tutorial requires CC 8.0+ and says "zeroing out parameters doesn't affect the latency / memory overhead … out of the box" ([PyTorch 2:4 tutorial](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html)). The production path also disappeared in 2026. vLLM removed Sparse24 support in March ([vLLM #36799](https://github.com/vllm-project/vllm/pull/36799)), and llm-compressor v0.15.0 removed `SparseGPTModifier` and `WandaPruningModifier` ([llm-compressor releases](https://github.com/vllm-project/llm-compressor/releases)). **Decision: skip.** Applying it to CompactPy's 22M-parameter MiniLM would likely hurt embedding quality for no gain (inference).

**DistilBERT.** Several of the user's details come from the HF training script rather than the paper. The **5.0/2.0/1.0 loss weights and T = 2** are HF example settings ([distillation README v4.41](https://github.com/huggingface/transformers/blob/v4.41.0/examples/research_projects/distillation/README.md)). The supervised term is **masked-LM loss, not task cross-entropy**. The copied layers are **[0, 2, 4, 7, 9, 11]**, not `[::2]` ([extract_distilbert.py](https://github.com/huggingface/transformers/blob/v4.41.0/examples/research_projects/distillation/scripts/extract_distilbert.py)). The original run took **8 V100s for about 90 hours** of pretraining-time distillation ([DistilBERT](https://arxiv.org/abs/1910.01108)), so it cannot be reproduced inside a 12-hour Colab session.

**TinyBERT.** The description is broadly right with three refinements. Attention distillation fits the **unnormalized (pre-softmax) scores**. The paper's mapping is g(m) = 3m for 4 layers. Task distillation relies heavily on data augmentation (20 augmented samples per example) ([TinyBERT](https://arxiv.org/abs/1909.10351)). The general stage, 3 epochs over 2.5B words, is infeasible on Colab. HF exposes post-softmax attention only, so pre-softmax scores need hooks (inference).

**Decision for both: reframe** as distilling CompactPy's own encoder. Sentence-transformers documents layer-reduction plus MSE distillation, noting "Option 2 usually works better". For stsb-roberta-base, 4 layers keep 84.92 STSb against 85.44 at about 2.3x speed on a V100 ([SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)). CompactPy's default all-MiniLM-L6-v2 is already a 6-layer, 384-dimension model ([model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)), so the gain from cutting to 3–4 layers is extrapolated and must be measured. A cheaper win comes first. The repo constructs `SentenceTransformer("all-MiniLM-L6-v2")` separately in five modules (`compressors/attention.py`, `compressors/semantic.py`, `ml/clustering.py`, `ml/ranker.py`, `retrieval.py`). A shared instance plausibly cuts encoder memory several-fold with no ML work; this is inference from the code, not measured.

### Training-time and measurement tools

**Activation checkpointing.** The mechanics are right. PyTorch now says `use_reentrant` "should be passed explicitly" and recommends `False` ([torch.utils.checkpoint](https://docs.pytorch.org/docs/2.15/checkpoint.html)). The compute overhead is supported: about 20% per HF ([HF perf docs](https://huggingface.co/docs/transformers/v4.38.0/perf_train_gpu_one)) and about 30% in Chen et al. ([arXiv:1604.06174](https://arxiv.org/abs/1604.06174)). The **"60–70% VRAM cut" is unverified**. It saves activations only, not weights, gradients or optimizer state. **Decision: skip as a feature.** If CompactPy ever fine-tunes, for example in the distillation module, call HF's `gradient_checkpointing_enable()`. The `gradient_checkpointing_kwargs={"use_reentrant": False}` spelling came from memory and was not re-verified.

**Efficiency benchmark harness.** This is the most valuable item, but it needs four corrections:

- **The Tay et al. attribution is wrong.** The survey defines efficiency as memory footprint or FLOPs, observes "there is not an easy way to compare these models side by side", and warns that better memory complexity "might not equate a faster or more efficient model in practice". It prescribes no metric set ([Efficient Transformers survey](https://arxiv.org/pdf/2009.06732v3)).
- **Peak VRAM** needs a reset before measuring. Report `max_memory_reserved()` alongside `max_memory_allocated()`, because `nvidia-smi` shows allocator-reserved memory ([PyTorch CUDA notes](https://docs.pytorch.org/docs/2.15/notes/cuda.html)).
- **Timing needs synchronisation**, either `torch.cuda.synchronize()` or CUDA events ([same](https://docs.pytorch.org/docs/2.15/notes/cuda.html)).
- **WikiText-2 perplexity must use the strided sliding-window method.** For GPT-2-large, disjoint chunks give 19.44 against 16.44 at stride 512 ([HF perplexity guide](https://huggingface.co/docs/transformers/perplexity)), and the metric is undefined for masked LMs. EleutherAI's `wikitext` task (rolling loglikelihood) is the standard cross-check ([lm-eval wikitext](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/README.md)).

Checkpoint size only makes sense when weights change. Perplexity delta does not measure compressed-*prompt* quality, which the LLMLingua papers evaluate with downstream accuracy on LongBench, MeetingBank and GSM8K ([LLMLingua-2](https://arxiv.org/abs/2403.12968)). **Decision: build from scratch with two tracks.** A text track covers token reduction plus downstream answer quality. A model track covers peak allocated and reserved VRAM, synchronized prefill and decode tokens/s, KV bytes, PPL delta and, only when weights change, checkpoint size.

## Build order: harness first, KV cache second, weights last

One technique outside the user's list deserves a slot. **LLMLingua-2** frames prompt compression as token classification with an XLM-RoBERTa-large or mBERT encoder. It is "3x-6x faster" than earlier compressors and cuts end-to-end latency 1.6–2.9x at 2–5x compression ([LLMLingua-2](https://arxiv.org/abs/2403.12968)). It ships as MIT-licensed `pip install llmlingua` ([LLMLingua repo](https://github.com/microsoft/LLMLingua)). It is the only "model-level" technique here that directly reduces API tokens. Its newest README item dates to December 2024, so maintenance risk is a fair concern (inference).

The proposed layout keeps the text core untouched and puts every torch-heavy path behind lazy guards. This follows the PyPA rule that a package "should remain usable without these optional dependencies installed" ([PyPA pyproject guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)), and the `is_*_available` gating pattern used by transformers ([transformers testing_utils](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/testing_utils.py)).

```
compactpy/
  compressors/kv_cache.py        # becomes a re-export of models.kv (keeps old import path)
  compressors/lingua.py          # LLMLingua-2 wrapper            [lingua]
  bench/                          # pure torch + stdlib; no extra deps beyond core
    __init__.py                  # compare(orig, compressed, track="text"|"model")
    memory.py  timing.py  perplexity.py  text_metrics.py  report.py
  models/                         # local Hugging Face models only
    _deps.py                     # require("bitsandbytes", extra="quant") -> clear ImportError
    env.py                       # GPU name, compute capability, SDPA backends that run
    loading.py                   # load_causal_lm(name, attn="sdpa", quant=None, kv=None)
    kv/kivi.py                   # KIVI QuantizedLayer/Cache (pure torch)
    kv/sink_window.py            # StreamingLLM sink + recent-window eviction
    kv/kvpress_adapter.py        # optional, isolated                [kvpress]
    quant/bnb.py                 # LLM.int8 / NF4 config builders    [quant]
    quant/packing.py rtn.py gptq.py awq.py   # reference PTQ (pure torch)
    quant/hf_gptq.py             # GPTQConfig wrapper                [gptq]
    distill/st_layer_reduction.py  # MiniLM layer-reduction (+ TinyBERT-style losses)
```

The extras would be `models` (accelerate; transformers is already transitive), `quant` (bitsandbytes), `gptq` (optimum, gptqmodel), `kvpress` (kvpress), `lingua` (llmlingua), `bench` (datasets, optionally lm-eval) and `test`. **kvpress and gptq must stay in isolated extras and must never appear in `all`**, because their transformers and torch pins would downgrade or upgrade the Colab stack and constrain every user. Version floors beyond those quoted in this report were not researched, so specify lower bounds only and record the Colab-tested versions in the notebook.

Testing should follow the split that transformers itself uses. Pytest supports `importorskip` and shared `skipif` markers "in one file" ([pytest skipping](https://docs.pytest.org/en/stable/how-to/skipping.html)), and transformers skips slow tests unless `RUN_SLOW` is set ([testing_utils](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/testing_utils.py)). Free GitHub runners have no GPU: hosted GPU runners exist but only for Team and Enterprise Cloud organisations ([GitHub GPU runners](https://github.blog/changelog/2024-07-08-github-actions-gpu-hosted-runners-are-now-generally-available); [GitHub runner docs](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)).

The CPU CI job should cover Python 3.12 and 3.13, since Colab ships both. Today's matrix is 3.12 only (local `.github/workflows/ci.yml`). The job would run:

- the existing suite;
- property tests for pure-torch math: KIVI quantize/dequantize error bounds per axis, residual flush behaviour and packing round-trips;
- GPTQ against round-to-nearest (RTN) reconstruction error on a random Linear;
- sliding-window perplexity on a tiny CPU model, whose exact model ID still needs to be chosen and verified.

GPU-marked and `slow` tests skip automatically in CI. A committed Colab notebook would then install from git with `pip install "compactpy[models,quant,bench] @ git+https://github.com/Sushitrashhhh/CompactPy.git@<ref>"` ([pip VCS](https://pip.pypa.io/en/stable/topics/vcs-support/)). It would print Python, torch, transformers and `nvidia-smi` versions first, run `pytest -m gpu`, then run the harness on a small model such as `Qwen/Qwen3-0.6B`, which the HF GPTQ docs use as their example ([HF GPTQ docs](https://huggingface.co/docs/transformers/main/en/quantization/gptq.md)). Results go to Drive as JSON, since free sessions can end without warning. The official VS Code Colab extension can run that local notebook on a Colab runtime. Local files are not on the runtime automatically and must be uploaded or mounted ([Colab VS Code blog](https://developers.googleblog.com/google-colab-is-coming-to-vs-code/); [colab-vscode guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)).

| Phase | Deliverable | Techniques covered | Why this order |
|---|---|---|---|
| 0 | Fix `setup.py` python_requires; share one SentenceTransformer; lazy imports; pytest markers; 3.12 + 3.13 CI | — | Cheap, unblocks everything, likely the largest memory win |
| 1 | `compactpy.bench` (both tracks) + `models.env` backend report + `load_causal_lm(attn="sdpa")` | #14, #3 | Nothing else can be claimed without measurement |
| 2 | KIVI cache + sink/window eviction replacing `KVCacherPruner` | #17, #15 (reframed) | Best mission fit; pure torch; CPU-testable |
| 3 | bitsandbytes LLM.int8/NF4 wrapper; LLMLingua-2 wrapper | #10 (+ LLMLingua-2) | Low effort, T4-supported |
| 4 | MiniLM layer-reduction distillation with optional TinyBERT-style losses | #8, #11 (reframed) | Speeds CompactPy's own encoder |
| 5 | Reference RTN/GPTQ/AWQ with packing; opt-in `GPTQConfig` | #12, #9 | Lowest mission fit, highest dependency risk |
| — | Not built | #1, #2, #4 (deferred), #5, #6, #7, #13, #16 | Retraining-bound or no T4 benefit |

## Open questions the user must decide

| Question | Why it matters | Default if undecided |
|---|---|---|
| Is CompactPy becoming a local-model toolkit, or staying API-first? | Weight quantization and distillation only pay off for local models; they dilute the API-cost story | Ship phases 0–3; gate 4–5 on this answer |
| Is the free T4 the hard floor, or can features require paid L4/A100? | Decides whether FlexAttention, FlashAttention-2, 2:4 and fla-based RetNet are worth any code | T4 floor; Ampere+ paths only as auto-detected fallbacks |
| Educational from-scratch code or production wrappers for GPTQ/AWQ? | References won't give speed-ups; wrappers fight Colab's version pins | Reference implementations, clearly labelled as such |
| Accept isolated extras that downgrade transformers (kvpress, gptqmodel)? | Installing them may break a user's existing Colab environment | Isolated extras with warnings, excluded from `all` |
| Make sentence-transformers itself optional for a truly light core? | A breaking change for current users; the "torch-free core" goal is currently false | Keep it core; revisit at 2.0 |
| Depend on `llmlingua` despite no news since Dec 2024? | Maintenance risk for the most mission-aligned feature | Wrap it behind `[lingua]`; pin the tested version |
| Which target models and datasets define "done"? | Benchmark claims need fixed models, tokenizers and strides | Qwen3-0.6B plus WikiText-2 (stride 512) and one LongBench task |
| Confirm the technique list (17 named vs "15") | Scope and effort estimates | Treat all 17 as in scope for evaluation |

Several facts still need verification before code depends on them:

- the exact Colab free-tier GPU and live runtime versions;
- whether bitsandbytes installs cleanly against Colab's torch 2.14/CUDA 13 build;
- whether llm-compressor's W4A16 checkpoints run on sm_75;
- the KIVI repo's own Turing support;
- whether `to_sparse_semi_structured` fails loudly on a T4;
- any measured T4 numbers at all. None were found for SDPA mem-efficient attention, KV quantization, GPTQ/AWQ calibration time or LLMLingua-2 latency.

## Conclusion

The request treats these 17 techniques as interchangeable compression tools, but they operate on three different objects: the prompt, the KV cache and the weights. Only the first two shrink "context", which is what CompactPy exists to do. That reframing turns a sprawling to-do list into a short one, and it shows the most valuable model-level contribution is something nobody upstream ships correctly. Hugging Face's quantized cache only approximates KIVI, its SinkCache has drifted out of core, and kvpress cannot be installed alongside Colab's transformers. A faithful, pure-PyTorch KIVI plus sink-window cache is therefore both the strongest fit and the least dependency-fragile item on the list.

The second lesson is about the platform, not the papers. On a Turing T4 the limiting factor is less algorithmic correctness than kernel availability and version pins: FlashAttention, Triton, 2:4 sparsity and FlexAttention all sit just above sm_75. The harness built in phase 1 is therefore what makes the rest honest. With no published T4 measurements for any of these techniques, every speed or memory claim CompactPy makes will have to come from its own Colab runs.
