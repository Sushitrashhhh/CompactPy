# Efficient attention and sequence layers (Reformer, Linformer, FlashAttention/SDPA, Mamba S6, RetNet, Hyena) as candidate additions to CompactPy

Research date: 2026-12-09. Paper math was checked against the arXiv PDFs, which were downloaded and converted with pdftotext. Some Greek symbols were lost in extraction. Where that happened, the equation was rebuilt from the surviving structure and the note says so. Hardware dispatch facts come from PyTorch `main` source code, not blog posts.

## Q1. Is the user's math for each technique correct? (verify or correct items 1-5)

### Takeaway
All six descriptions are broadly right, but each has at least one imprecision that matters for an implementation:
- Reformer duplicates the input into X1 and X2 at full width; it does not split it.
- Linformer's formula is missing the 1/sqrt(d_k) scale, and k is a tunable choice, not a fixed 256.
- In Mamba, B̄ = ΔB is a simplification of the zero-order-hold (ZOH) formula, and Δ includes a learned bias.
- RetNet's D matrix must be zero for n < m. It also uses an xPos-style rotation, per-head γ, GroupNorm and a swish gate.
- Hyena's FFT convolution must be zero-padded to stay causal, and the full operator is an order-N recurrence of gated convolutions.
- The FlashAttention online-softmax description is correct, but SDPA does **not** dispatch to FlashAttention on a T4 (see Q2).

### Cited Findings

**1. Reformer reversible block (Kitaev et al., ICLR 2020)**
- The paper's equations are y1 = x1 + F(x2), y2 = x2 + G(y1) (eq. 7), reversed as x2 = y2 − G(y1), x1 = y1 − F(x2) (eq. 8). The user's forward and inverse equations match. — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- In the Transformer instantiation, F is attention and G is the feed-forward layer: Y1 = X1 + Attention(X2), Y2 = X2 + FeedForward(Y1) (eq. 9). "Layer Normalization … is moved inside the residual blocks." — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- **Correction:** Reformer does not split X in half. The paper says it matches the normal Transformer "by having both x1 and x2 have size dmodel". (RevNet-style channel splitting is the original Gomez et al. 2017 design that Reformer cites.) — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- **Precision on the memory claim:** Reversibility removes only the n_l (number of layers) factor. The paper says the activations before each layer are already b·l·d_model, so the whole model needs at least b·l·d_model·n_l. Reversible layers remove the n_l term, and FFN chunking is needed separately to remove the d_ff term. In Table 3, the reversible Transformer's memory is max(b·l·d_ff, b·n_h·l²) without ×n_l. The l² attention term remains unless LSH attention is also used. — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- So "O(L layers) → O(1)" is correct only with respect to depth. Activation memory is still O(b·l·d) for one layer, plus the attention term.
- The paper says reversible residuals "does change the model but has a negligible effect on training in all configurations we experimented with". — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- LSH attention is the other half of Reformer. It uses shared-QK, hashes vectors into buckets with an argmax over random rotations, and goes from O(L²) to O(L log L). The paper calls LSH "a more major change that can influence the training dynamics". — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)

**2. Linformer (Wang et al., 2020)**
- The paper's eq. 7: head_i = softmax( Q W_i^Q (E_i K W_i^K)^T / sqrt(d_k) ) · F_i V W_i^V. The projections apply along the sequence dimension, after the K/V linear maps. — [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768)
- **Corrections:**
  - The user omitted the 1/sqrt(d_k) scale.
  - The paper text says E_i, F_i ∈ R^{n×k}, but to multiply an (n×d) K from the left they must be k×n. The user's R^{k×N} is the dimensionally consistent reading, and the paper's notation is internally inconsistent. Its Figure 2 shows the projection as "k × n".
  - Both statements are in [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768).
- **k is not fixed at 256.** The paper reports performance "nearly on par" with the Transformer "at k = 128 for n = 512 and k = 256 for n = 1024". Its theory gives k = O(d/ε²), independent of n. — [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768)
- Parameter-sharing options are headwise, key-value (E_i = F_i = E) and layerwise (one E for all layers and heads). Layerwise sharing "almost matches" the non-shared model's perplexity. For a 12-layer, 12-head model these give 24, 12 and 1 distinct projection matrices. — [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768)
- All experiments are masked-language-model pretraining (RoBERTa-style, BookCorpus + Wikipedia, 64 V100s, 250k updates) followed by finetuning. These are encoder-only, bidirectional setups, trained from scratch. — [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768)

**3. FlashAttention online softmax (Dao et al. 2022; Dao 2023)**
- FlashAttention computes exact attention block by block with online softmax. It keeps a running row-max m and a running denominator ℓ, and rescales earlier partial results by exp(m_old − m_new). The user's description is correct.
  - Reconstructed update rule: m_new = max(m_old, rowmax(S_j)), ℓ_new = e^{m_old − m_new}·ℓ_old + rowsum(e^{S_j − m_new}), O_new = diag(ℓ_new)^{-1}(diag(ℓ_old)·e^{m_old−m_new}·O_old + e^{S_j − m_new}V_j).
  - Sources: [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135); [FlashAttention-2, arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- FlashAttention-2 tweak: it does not rescale both terms by diag(ℓ)^{-1} at every step. It keeps an unnormalized Õ, rescales only by e^{m_old − m_new}, and scales by diag(ℓ_last)^{-1} "only at the every end of the loop". This reduces non-matmul FLOPs. — [FlashAttention-2, arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- PyTorch's SDPA documentation lists three implementations: "FlashAttention-2", "Memory-Efficient Attention" (xformers) and a C++ "math" implementation. All are enabled by default, and selection is automatic "based on the inputs". — [PyTorch 2.15 SDPA docs](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
- **Correction:** "dispatches to FlashAttention automatically" holds only on sm80–sm121 GPUs. On a T4 it does not (see Q2).

**4. Mamba S6 selective SSM (Gu & Dao 2023)**
- The paper's selection functions are s_B(x) = Linear_N(x), s_C(x) = Linear_N(x), s_Δ(x) = Broadcast_D(Linear_1(x)), with τ_Δ = softplus.
- Algorithm 2 sets Δ: (B,L,D) ← τ_Δ(Parameter + s_Δ(x)), and B, C have shape (B,L,N). — [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- **Correction:** Δ = softplus(**Parameter +** Linear(x)). It has a learned bias and is broadcast to all D channels; it is not a plain Linear.
- The HF config exposes this projection's rank as `time_step_rank` ("auto"), plus `time_step_min`, `time_step_max` and `time_step_floor`. — [HF Mamba docs](https://huggingface.co/docs/transformers/main/en/model_doc/mamba)
- **ZOH discretization** (paper eq. 4): Ā = exp(ΔA), B̄ = (ΔA)^{-1}(exp(ΔA) − I)·ΔB. — [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
  - The extracted text shows "exp(...) ... (...)^-1 (exp(...) − I) ·". The symbols were rebuilt from that structure.
  - **Correction:** The user's B̄ = ΔB is a first-order (Euler) simplification of the exact ZOH B̄. It is not the paper's stated formula.
- Recurrence: h_t = Ā h_{t−1} + B̄ x_t, y_t = C h_t (eq. 2). With selection, Ā, B̄ have shape (B,L,D,N) and are "Time-varying: recurrence (scan) only". The convolution mode is lost. — [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- A is a (D,N) parameter, i.e. diagonal and per-channel. The hidden state is per-channel with size N (16 in the efficiency benchmarks). — [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- O(1) inference memory with respect to sequence length is correct: the state is fixed-size. But HF's cache holds "both the State space model state matrices after the selective scan, and the Convolutional states". So the per-layer state is SSM state plus the short causal-conv buffer (conv_kernel=4 by default). — [HF Mamba docs](https://huggingface.co/docs/transformers/main/en/model_doc/mamba)
- The hardware-aware kernel loads (Δ, A, B, C) into SRAM, discretizes and scans there, and writes only (B,L,D) outputs. It recomputes intermediate states in the backward pass instead of storing them. — [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)

**5a. RetNet (Sun et al., 2023)**
- Parallel form (eq. 5): Q = (XW_Q) ⊙ Θ, K = (XW_K) ⊙ Θ̄, V = XW_V, Θ_n = e^{inθ}. D_nm = γ^{n−m} if n ≥ m, **0 if n < m**. Retention(X) = (QKᵀ ⊙ D)V. — [RetNet, arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
- **Corrections:**
  - D includes the causal zero for n < m; the paper says D "combines causal masking and exponential decay".
  - Q and K carry an xPos-style complex rotation Θ, which the user's description omits.
- Recurrent form (eq. 6): S_n = γS_{n−1} + K_nᵀV_n, Retention(X_n) = Q_nS_n. The user's description is correct. — [RetNet, arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
- There is also a chunkwise-recurrent form (eq. 7): parallel within a chunk, recurrent across chunks. The paper used it for training with chunk size 512. — [RetNet, arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
- Multi-scale retention:
  - γ = 1 − 2^{−5−arange(0,h)} per head (the paper's experiments instead used γ = 1 − e^{linspace(log 1/32, log 1/512, h)}).
  - Y = GroupNorm_h(Concat(heads)); MSR(X) = (swish(XW_G) ⊙ Y)W_O.
  - V heads are twice the width of Q/K, and the FFN width is 2d.
  - Source: [RetNet, arXiv:2307.08621](https://arxiv.org/abs/2307.08621)

**5b. Hyena (Poli et al., 2023)**
- The order-N Hyena operator (Definition 3.1) is a recurrence: z¹_t = v_t, z^{n+1}_t = x^n_t · (h^n ∗ z^n)_t for n = 1..N, y_t = z^{N+1}_t. Here (v, x¹..x^N) are projections of the input and h^n are learnable long filters. Cost is O(N L log² L). — [Hyena, arXiv:2302.10866](https://arxiv.org/abs/2302.10866)
- **Correction:** The user's "x ⊙ v" gating describes only one step of this recurrence. H3 corresponds to Hyena order 2, and GSS to order 1. — [Hyena, arXiv:2302.10866](https://arxiv.org/abs/2302.10866)
- The FFT convolution is y = iFFT(D_H · FFT(pad(u))), with zero-padding to turn circular convolution into linear convolution. The paper notes that for causality "all we need is to evaluate the filter at t = 0, …, L − 1 and zero-pad". — [Hyena, arXiv:2302.10866](https://arxiv.org/abs/2302.10866)
- **Correction:** Plain irfft(rfft(x)·rfft(h)) at length L is circular and leaks future tokens. Use n = 2L in rfft/irfft and truncate to L.
- Filters are implicit: h_t = Window(t)·FFN(PositionalEncoding(t)), with a decay window exp(−αt) (plus a bias) that varies α across channels. — [Hyena, arXiv:2302.10866](https://arxiv.org/abs/2302.10866)

### Inferences
- A correct Reformer reversible `torch.autograd.Function` must replay the forward RNG state (dropout) during reconstruction. In fp16, reconstruction drift (x2 = y2 − G(y1)) can accumulate across layers. Neither point was verified against a source in this session; treat them as engineering cautions.
- Because Linformer's E mixes positions, every output can see every input position. That makes it unsuitable for causal decoding as written, and E is tied to a fixed maximum n, so shorter inputs need padding. This follows from eq. 7. I found no explicit statement in the paper about autoregressive use.

### Gaps
- I did not verify whether the official `mamba-ssm` CUDA kernel uses exact ZOH B̄ or the Euler simplification ΔB. That would require reading `selective_scan` kernel source, which I did not fetch.
- The original Mamba block also has a D·x skip term and a SiLU-gated branch. These were not confirmed from the extracted text because of symbol loss.

## Q2. Which SDPA backends run on a T4 (sm_75), does FlashAttention-2 support Turing, and what do HF `attn_implementation="sdpa"` / `"flash_attention_2"` do?

### Takeaway
On a T4 (sm_75), current PyTorch SDPA can use only the **memory-efficient** (xformers/cutlass) backend and the **math** fallback:
- The flash backend is gated to sm80–sm121.
- The cuDNN backend is also gated to sm80–sm121.
- The official `flash-attn` FlashAttention-2/3/4 packages do not support Turing.

So on Colab's T4, `attn_implementation="sdpa"` is the right setting and silently uses mem-efficient attention, while `"flash_attention_2"` is not usable through the official package.

### Cited Findings
- **Flash backend gate:** PyTorch `sdp_utils.cpp` (main) has `check_sm_version<sm80, sm121>` and warns "Flash attention only supports gpu architectures in the range [sm80, sm121]". — [pytorch sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
- **Mem-efficient backend gate:** It accepts `check_sm_version<sm50, sm121>` and warns "Mem Efficient Attention only supports gpu architectures in the range [sm50, sm121]". **T4 (sm75) is supported.** — [pytorch sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
- **cuDNN backend gate:** It accepts `check_sm_version<sm80, sm121>` and warns "cuDNN MHA only supports gpu architectures in the range [sm80, sm121]". It also needs cuDNN ≥ 8.9.3 at runtime and is built against cuDNN ≥ 9.0. cuDNN is preferred first only on major-version 9 or 10 devices (Hopper/Blackwell) with cuDNN > 9.1.5. — [pytorch sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
- **Default priority:** flash → mem-efficient → math, with cuDNN moved to the front on sm90/sm100 when the cuDNN condition holds. — [pytorch sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
- **What the docs say about dispatch:**
  - If a fused kernel can't run, "a warning will be raised with the reasons why the fused implementation cannot run". `torch.nn.attention.sdpa_kernel()` enables or disables backends.
  - Memory-efficient attention "also supports GQA on NVIDIA CUDA".
  - The function is marked "beta and subject to change".
  - Source: [PyTorch 2.15 SDPA docs](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
- The PyTorch SDPA tutorial warns that, depending on compute capability, flash or memory-efficient may fail (search-result snippet). — [PyTorch SDPA tutorial](https://pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)
- **flash-attn package:**
  - FlashAttention-2 supports "Ampere, Ada, or Hopper GPUs (e.g., A100, RTX 3090, RTX 4090, H100)", fp16 (bf16 on Ampere+), head dim ≤ 256, CUDA ≥ 12.0, PyTorch ≥ 2.2. Linux is official; Windows "might work" from v2.3.2.
  - Turing (T4, RTX 2080) is pointed to "the separate flash-attention-turing repo", which covers "a core subset of FlashAttention features".
  - FlashAttention-3 needs H100/H800 with CUDA ≥ 12.3 and is beta. FlashAttention-4 (CuTeDSL) targets Hopper and Blackwell.
  - Source: [flash-attention README](https://github.com/Dao-AILab/flash-attention)
- **FlashAttention-1 on T4:**
  - FlashAttention 1.x added SM75 (T4) support in June 2022, according to an older PyPI page's roadmap (search snippet). — [flash-attn 0.2 on PyPI](https://pypi.org/project/flash-attn/0.2)
  - The FA1 paper benchmarks a T4 and notes "T4 SRAM is smaller than A100, so we need to make the block sizes smaller… we observe less speedup on T4". — [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- **Third-party Triton port:** `flash-attention-triton` describes itself as a Triton FlashAttention-2 port for "Turing+". It warns that some Triton versions reduce Turing performance to vanilla level (search snippet, not fetched). — [flash-attention-triton on PyPI](https://pypi.org/project/flash-attention-triton/)
- **Triton officially supports "NVIDIA GPUs (Compute Capability 8.0+)"**, which excludes the T4's 7.5. — [triton-lang/triton README](https://github.com/triton-lang/triton)
- **HF transformers attention backends:**
  - `attn_implementation` accepts `"eager"`, `"sdpa"`, `"flash_attention_2"`, `"flash_attention_3"`, `"flex_attention"`, paged variants (`"paged|sdpa"` etc.), and Hub kernels such as `"kernels-community/flash-attn2"`.
  - SDPA is the default ("Omit certain backbones … to use the default attention function (SDPA)").
  - `model.set_attn_implementation("sdpa")` switches backend at runtime.
  - "Requesting FlashAttention by name also falls back to the Hub kernel."
  - Source: [HF attention backends](https://huggingface.co/docs/transformers/main/en/attention_interface)
- **Custom attention in HF:**
  - Custom attention functions register via `AttentionInterface.register(name, fn)` with signature `(module, query, key, value, attention_mask, **kwargs) -> (attn_output, attn_weights)`. A matching `AttentionMaskInterface.register` is required.
  - Without that mask registration, "Transformers skips mask creation and passes attention_mask=None", which silently drops causal and padding constraints.
  - `flash_attention_2` consumes a 2D padding mask, not a 4D mask.
  - Source: [HF attention backends](https://huggingface.co/docs/transformers/main/en/attention_interface)
- **Colab:**
  - Colab's FAQ names no GPU models and guarantees none: "access to expensive resources like GPUs is heavily restricted" on the free tier. — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
  - Secondary sources (2024 guide plus search snippets) say the free tier gives an NVIDIA T4 with about 15–16 GB when available, and that L4/A100 are on paid tiers. — [McCormick, Colab GPUs Features & Pricing (2024)](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)

### Inferences
- An optional `compactpy[torch]` subpackage should load HF models with `attn_implementation="sdpa"`, the default, and not try to install `flash-attn` on Colab.
  - On a T4 this gives the mem-efficient kernel with O(N) extra memory instead of materialized O(N²) scores. On an A100/L4/H100 the same code automatically gets FlashAttention-2 or cuDNN. That is zero-maintenance portability.
  - Explicitly forcing `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` on a T4 would fail, because flash cannot run and the math fallback would be disabled. Do not hard-code it.
- `flex_attention` and any Triton-based kernel (fla, Mamba-2 SSD kernels) are below Triton's official CC 8.0 floor on a T4. They may run but are unsupported. Treat T4 as "SDPA mem-efficient + eager only."
- "Implement FlashAttention" is not a real feature for CompactPy. The value comes from routing through SDPA, which PyTorch and HF already do. A hand-written online-softmax kernel in Python or Triton would be slower than the built-in one and unsupported on T4.

### Gaps
- I did not find the current README of the `flash-attention-turing` repo, so its feature set (forward only? fp16 only?) and maintenance status are unverified.
- I found no official 2026 Google page confirming the free-tier GPU is still a T4; the T4 evidence is 2024 and secondary.
- I did not measure SDPA mem-efficient vs eager speedups on a T4; no benchmark source was found.

## Q3. Can each technique be retrofitted to an existing pretrained HF model without retraining? What does conversion cost?

### Takeaway
Only FlashAttention/SDPA is a true drop-in. It computes exact attention, so swapping the kernel changes nothing numerically beyond floating-point differences.
- **Reformer, Linformer, RetNet, Hyena and Mamba** all change the function the network computes. They need training from scratch or a distillation/linearization procedure.
- **Conversion recipes exist** (Mamba-in-the-Llama; LoLCATs). Their realistic costs range from about 6.5 A100-GPU-hours (LoLCATs, 8B, LoRA) to 4–8 days on 8 GPUs (Mamba-in-the-Llama). Neither is feasible on a free Colab T4.

### Cited Findings
- **SDPA/FlashAttention is exact:** all HF attention implementations "perform the same computation", and only "how" differs. — [HF attention backends](https://huggingface.co/docs/transformers/main/en/attention_interface)
- The SDPA docs warn "the output of this function may be different depending on what backend kernel is chosen" (numerics only). — [PyTorch 2.15 SDPA docs](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
- **Reformer:** reversible residuals "does change the model", and LSH "can influence the training dynamics". — [Reformer, arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- HF ships a Reformer model class (`ReformerConfig` with `attn_layers=('local','lsh',...)`, axial position embeddings, `num_hashes`, `is_decoder`). It is its own architecture with its own checkpoints, not a wrapper for other models. The docs warn it does "not work with torch.nn.DataParallel". — [HF Reformer docs](https://huggingface.co/docs/transformers/main/en/model_doc/reformer)
- **Linformer:** the E/F projections are new learned parameters, and all reported results pretrain with MLM from scratch, then finetune. — [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768)
- **RetNet:** models of 1.3B, 2.7B and 6.7B were trained "from scratch" on 100B tokens (The Pile, C4, The Stack). — [RetNet, arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
- **Hyena:** it is presented as a "drop-in replacement for attention" in the architectural sense. Its language-model results are pretraining runs ("reaching Transformer quality with a 20% reduction in training compute… at sequence length 2K"). — [Hyena, arXiv:2302.10866](https://arxiv.org/abs/2302.10866)
- **Mamba-in-the-Llama (Wang, Paliotta, May, Rush, Dao; v4 June 2025):**
  - It distills Transformers into hybrid Mamba/Mamba2 "by reusing the linear projection weights from attention layers". The best hybrid keeps "a quarter of the attention layers".
  - Training uses "only 20B tokens", with progressive distillation, then SFT, then DPO.
  - The Llama3.1-8B distillation "takes eight days on 8xA100 and four days on 8xH100". A 50%-attention variant takes "less than five days in 8x80G A100".
  - Results reported: 29.61 LC win rate on AlpacaEval 2 and 7.35 on MT-Bench. Code is at github.com/jxiw/MambaInLlama.
  - Source: [Mamba in the Llama, arXiv:2408.15237](https://arxiv.org/abs/2408.15237)
- **LoLCATs (Zhang et al., Stanford/Together; v3 March 2025):**
  - Two steps: (1) "attention transfer", training linear attentions to match softmax outputs with an MSE loss; (2) LoRA fine-tuning.
  - It uses "0.2% of past methods' model parameters and 0.4% of their training tokens", about 40M tokens.
  - For an 8B LLM on "one NVIDIA 40GB A100", attention transfer takes about 2 h and finetuning about 4.5 h, "6.5 total GPU hours".
  - It also linearized 70B (18 h on one 8×80GB H100 node) and 405B.
  - Prior methods needed "20–100B tokens to linearize 7B LLMs".
  - Source: [LoLCATs, arXiv:2410.10254](https://arxiv.org/abs/2410.10254)

### Inferences
- For CompactPy users on a free T4, the conversion cost (A100-class GPU-hours at minimum, with 8B teachers that don't fit a T4 for training) puts Linformer, RetNet, Hyena, Mamba conversion and Reformer retrofitting out of scope as end-user features. They would only make sense as pre-converted checkpoints that someone else trained.
- Reversible residuals help only during training (activation memory for backprop). For a library that runs pretrained models in inference to score or compress text, they bring no benefit. HF's built-in gradient checkpointing is the standard retrofit for training memory on pretrained models, but I did not verify that in this session.

### Gaps
- I did not find a maintained, general "retrofit Linformer/RetNet/Hyena onto arbitrary HF checkpoints" tool. I did not search exhaustively (e.g. lucidrains packages, StripedHyena/Evo checkpoints).
- MOHAWK (Mamba-2 distillation from Phi-1.5) is mentioned in the Mamba-in-the-Llama paper, but I did not research its cost.

## Q4. Does HF transformers natively support Mamba/Mamba2, and does `mamba-ssm`/`causal-conv1d` build on T4/Colab?

### Takeaway
Yes, transformers natively ships `MambaModel`/`MambaForCausalLM`, with `state-spaces/mamba-*-hf` checkpoints. It runs without `mamba-ssm` on a slower pure-PyTorch path. The fast kernels (`mamba-ssm`, `causal-conv1d`) explicitly compile for sm_75, so a T4 is a supported target. On Colab, though, installation is fragile and Linux-only, and prebuilt wheels may not match Colab's torch/CUDA. Mamba-2's fast path and fla's kernels depend on Triton, whose official floor is CC 8.0.

### Cited Findings
- **Native HF support:**
  - The docs show `AutoModelForCausalLM.from_pretrained("state-spaces/mamba-130m-hf")` and pipeline use. They say "The current implementation uses the original CUDA kernels… hosted in the mamba-ssm and causal_conv1d repositories. Make sure to install them if your hardware supports it!"
  - PEFT/LoRA fine-tuning is supported with `target_modules=["x_proj","embeddings","in_proj","out_proj"]`.
  - Source: [HF Mamba docs](https://huggingface.co/docs/transformers/main/en/model_doc/mamba)
- **HF fallback paths:**
  - `use_mambapy`: "If `True`, the mamba.py implementation is used. If `False`, the naive and slower implementation is used."
  - `use_associative_scan`: uses `torch._higher_order_ops.associative_scan`, "only active during torch.compile tracing and requires torch >= 2.9.0".
  - Source: [HF Mamba docs](https://huggingface.co/docs/transformers/main/en/model_doc/mamba)
- **mamba-ssm requirements:** "Linux", "Python 3.10+", "PyTorch 1.12+", "NVIDIA GPU", "CUDA 11.6+". "`--no-build-isolation` is required for CUDA builds."
  - By default `mamba-ssm` installs without compiling `selective_scan_cuda`; `pip install "mamba-ssm[causal-conv1d]" --no-build-isolation` adds the causal-conv1d extra.
  - ROCm is supported, with extra steps for ROCm 6.0. Windows is not mentioned.
  - The repo now includes Mamba-2 (`modules/mamba2.py`) and Mamba-3 (arXiv 2603.15569, 2026; install from source).
  - Source: [state-spaces/mamba README](https://github.com/state-spaces/mamba)
- **sm_75 is compiled:** both `mamba-ssm` and `causal-conv1d` setup.py add `arch=compute_75,code=sm_75` alongside sm_80/87/90 and newer.
  - They first try to download a prebuilt wheel matching `{cuda}{torch}{cxx11abi}{python}{platform}`, otherwise build locally (`MAMBA_FORCE_BUILD`). Building requires CUDA ≥ 11.6.
  - Sources: [mamba setup.py](https://github.com/state-spaces/mamba/blob/main/setup.py); [causal-conv1d setup.py](https://github.com/Dao-AILab/causal-conv1d/blob/main/setup.py)
- **Colab install trouble:**
  - A GitHub issue reports that `!pip install mamba_ssm` "fails to install on Google Colab" after previously working (search snippet via a mirror; not fetched). — [state-spaces/mamba issue #607](https://github.com/state-spaces/mamba/issues/607)
  - A 2024 Chinese guide says most import errors (`causal_conv1d_cuda`, `selective_scan_cuda`) come from version incompatibilities (search snippet). — [CSDN guide](https://blog.csdn.net/yyywxk/article/details/136071016)
- **Hub kernels:**
  - A `kernels-community/mamba-ssm` Hub kernel exists. A June 2026 discussion asks for a rebuild for CUDA 13/B300, which shows it is actively used and needs rebuilds per CUDA. — [kernels-community/mamba-ssm discussion #4](https://huggingface.co/kernels-community/mamba-ssm/discussions/4)
  - Transformers says Hub kernels "avoid packaging issues from mismatched PyTorch or CUDA versions". — [HF attention backends](https://huggingface.co/docs/transformers/main/en/attention_interface)
- **Mamba memory and throughput (paper, A100 80GB PCIe):**
  - "4-5× higher inference throughput than a Transformer of similar size", measured with prompt 2048 and 128 generated tokens against the HF transformers GPT-3-style baseline.
  - Training memory at 125M is "comparable" to a FlashAttention-2 Transformer (Table 15, sequence length 2048):

    | Batch size | Transformer (GB) | Mamba (GB) |
    |---|---|---|
    | 1 | 4.6 | 4.8 |
    | 2 | 5.2 | 5.8 |
    | 4 | 6.9 | 7.3 |
    | 8 | 11.5 | 12.3 |
    | 16 | 20.7 | 23.1 |
    | 32 | 34.5 | 38.2 |

    The table columns were reconstructed from garbled extraction; the values pair in this order.
  - The scan benchmark uses d=1024, N=16, BF16.
  - Source: [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- **flash-linear-attention (fla):**
  - Provides HF-compatible implementations of RetNet, GLA, DeltaNet, RWKV6/7, Mamba2, Mamba3 and many others. It does **not** list Hyena or the original Mamba-1 as a standalone model.
  - Claims "platform-agnostic… verified on NVIDIA, AMD, and Intel hardware", but benchmarks and CI use GB200/H100. No Turing/T4 statement appears.
  - Install is `pip install flash-linear-attention[cuda]`.
  - Source: [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)

### Inferences
- On a Colab T4, a CompactPy feature using HF Mamba checkpoints should work out of the box on the slow path. `mamba-ssm` would be an optional accelerator, never a hard dependency.
- T4 lacks native bf16. The paper benchmarks BF16 on A100, so expect fp16/fp32 on a T4 and much lower throughput than the paper's numbers. This is from general hardware knowledge, not verified in this session.
- RetNet has no first-party HF model class (none was seen in this research). Practical access is through fla's Triton kernels, which fall below Triton's official CC 8.0 support on a T4.

### Gaps
- I did not confirm whether prebuilt `mamba-ssm`/`causal-conv1d` wheels exist for Colab's current torch/CUDA/Python combination. That depends on the release-asset list, which I did not fetch.
- I did not verify the HF Mamba2 docs' kernel requirements or a T4 benchmark of HF Mamba's slow path.
- No source gave T4-specific Mamba throughput numbers.

## Q5. For a prompt/context-compression library like CompactPy, which of these produce practical value for end users?

### Takeaway
None of these techniques reduce the tokens CompactPy sends to a hosted LLM API, which is CompactPy's core value. They change how a model computes over tokens, not how many tokens there are.
- **Most useful:** SDPA routing, already the HF default. It matters only if CompactPy adds an optional local torch model (e.g. a small HF LM or encoder used to score token or sentence importance). It is free, exact, and works on a T4 through the mem-efficient backend.
- **Secondary option:** running a pretrained HF Mamba checkpoint as a constant-memory local scorer.
- **Not worth adding as features:** Reformer, Linformer, RetNet and Hyena, because they require training from scratch.

### Cited Findings
- All HF attention backends compute the same result and differ only in memory traffic. SDPA is the default and needs no install. — [HF attention backends](https://huggingface.co/docs/transformers/main/en/attention_interface)
- On sm_75, the memory-efficient backend is the only fused SDPA kernel available. Flash and cuDNN require sm80+. — [pytorch sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
- **Realistic published speed and memory numbers** (all from data-center GPUs, none from T4):
  - **FlashAttention-1:** 15% end-to-end BERT-large training speedup vs the MLPerf 1.1 record, 3× on GPT-2 (seq 1K), 2.4× on Long Range Arena, and up to 7.6× attention speedup on GPT-2. Memory is linear in sequence length. It shows smaller speedup on T4 because of smaller SRAM. — [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
  - **FlashAttention-2:** about 2× over FA1, 50–73% of theoretical max FLOPs/s on A100, and up to 225 TFLOPs/s per A100 end-to-end. — [FlashAttention-2, arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
  - **Linformer (16GB V100, layerwise sharing):** 1.5× faster inference and 1.7× larger maximum batch at n=512, k=128. At n=65536, speedups go up to 20× and memory savings up to 60× (Table 3 extremes). — [Linformer, arXiv:2006.04768](https://arxiv.org/abs/2006.04768)
  - **RetNet (6.7B/7B on A100-80GB, 8k sequence):** "decodes 8.4× faster and saves 70% of memory than Transformers with key-value caches". Training uses "25-50% memory" savings vs the standard Transformer and is "competitive" with FlashAttention, with RetNet in vanilla PyTorch. — [RetNet, arXiv:2307.08621](https://arxiv.org/abs/2307.08621)
  - **Hyena:** "twice as fast as highly optimized attention at sequence length 8K, and 100× faster at sequence length 64K". — [Hyena, arXiv:2302.10866](https://arxiv.org/abs/2302.10866)
  - **Mamba:** 4–5× inference throughput, with training memory comparable to an FA2 Transformer (see Q4). — [Mamba, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- In FA1's LRA table, Linformer's speedup was 2.5× and Reformer's 1.3×, vs FlashAttention's 2.4×. Their average accuracy (54.9 and 57.6) was below FlashAttention's 59.8. In this exact-vs-approximate comparison, approximate methods were not clearly faster and were less accurate. — [FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135)

### Inferences
- **Recommended additions, ranked by feasibility on a Colab T4:**
  1. **Do not reimplement FlashAttention.** In an optional `compactpy.torch` subpackage, load any local HF scorer with `attn_implementation="sdpa"` (default) and expose a diagnostic that reports which SDPA backend was chosen (e.g. try `sdpa_kernel` per backend and catch failures). This gives correct, portable speedups on T4 (mem-efficient) and A100+ (FA2/cuDNN).
  2. **Optional pretrained-Mamba support** through HF `MambaForCausalLM` for a constant-memory token/perplexity scorer over very long agent memories. Treat `mamba-ssm` as an optional extra. Quality as a compression scorer is unverified.
  3. **Educational or reference implementations** of the RetNet recurrence, a Hyena FFT long-conv and a Reformer reversible block, at most. These are useful as `nn.Module`s for users who train their own small compressors. They are not usable on pretrained HF LLMs without training.
- **Dependency risk:** Adding torch, even as an optional extra, plus `mamba-ssm` (Linux-only, CUDA build) conflicts with CompactPy's current lightweight dependency set (tiktoken, sentence-transformers, networkx, numpy). Note that sentence-transformers already pulls in torch transitively. That is general knowledge about the package, not verified in this session.
- **What to tell users:** an efficient-attention layer reduces GPU memory and latency of a local model. It does not reduce API token cost. Mixing the two in CompactPy's messaging would be misleading.

### Gaps
- No published benchmark was found of any of these layers inside a prompt-compression pipeline (e.g. LLMLingua-style scorers using Mamba or RetNet).
- No T4-specific measurements exist for SDPA mem-efficient, Mamba (slow or fast path) or fla kernels. A Colab benchmark would be needed before claiming speedups to users.
- Whether sentence-transformers models in CompactPy already use SDPA by default was not checked.
