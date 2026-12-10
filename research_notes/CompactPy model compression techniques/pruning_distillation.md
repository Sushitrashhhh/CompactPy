# Pruning and Knowledge Distillation for CompactPy: Movement Pruning, SparseGPT (50% and 2:4), Wanda, DistilBERT, TinyBERT

Scope note: researched 2026-12-09. The algorithm details for Movement Pruning, SparseGPT, DistilBERT and TinyBERT come from the arXiv PDFs. I extracted their text with `pdftotext` and read the method sections. Some math symbols were garbled in extraction, and those spots are flagged where they occur. Library and tool status reflects late 2026.

---

## Q1. Movement Pruning: the exact algorithm, and corrections to the user's description

### Takeaway
The user's description is essentially correct. The forward pass is W ⊙ Top_v(S). In the backward pass the straight-through estimator (STE) gives ∂L/∂S_ij = (∂L/∂a_i)·W_ij·x_j, and `M + S - S.detach()` gives exactly that gradient. However, the method is a fine-tuning-time method on a downstream task, and it produces unstructured sparsity, which gives no speed or memory benefit in dense PyTorch.

### Cited Findings
- **Mask.** Top_v(S)_ij = 1 if S_ij is in the top v%, else 0 (Eq. 1). In hard movement pruning, M = Top_v(S), and **both W and S are learned** during training. The forward pass is a_i = Σ_k W_ik·M_ik·x_k. — [Sanh, Wolf, Rush 2020, arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **The paper's STE.** "Since the gradient of Top_v is 0 everywhere it is defined, we follow Ramanujan et al. [2020], Mallya and Lazebnik [2018] and approximate its value with the straight-through estimator... In the backward pass, Top_v is ignored and the gradient goes 'straight-through' to S." Eq. 2: ∂L/∂S_ij = (∂L/∂a_i)·(∂a_i/∂S_ij) = (∂L/∂a_i)·W_ij·x_j. Scores therefore keep updating even for weights that are masked out. — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **Interpretation.** S accumulates "movement": S_ij^(T) = −α_S Σ_{t<T} (∂L/∂W_ij)^(t)·W_ij^(t) (Eq. 3). Weights that move away from zero gain score. Movement pruning is described as first-order, and magnitude pruning as zeroth-order. — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **Soft movement pruning.** It replaces v with a fixed global threshold τ, M = (S > τ). It adds a regularizer R(S) = λ_mvp Σ_ij f(S_ij) that pushes scores down over time, and λ_mvp indirectly controls the final sparsity. A footnote says the authors also tried Σ|S_ij|, which was "harder to tune while giving similar results." (The function symbol f was lost in my PDF text extraction. Check the paper's Eq./Table 1 for the exact function, which I believe is a sigmoid but could not confirm from the extracted text.) — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **Cubic sparsity schedule (Eq. 5, after Zhu & Gupta 2018).**
  - v(t) = v_i for t < t_i (warm-up).
  - v(t) = v_f + (v_i − v_f)·(1 − (t − t_i − t_f)/(NΔt))³ for t_i ≤ t < T − t_f.
  - v(t) = v_f otherwise.
  - t_f is the number of cool-down steps. "Adding a few steps of cool-down at the end of pruning empirically improves the performance especially in high sparsity regimes."
  - — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **It requires fine-tuning.** The experiments are task-specific pruning of BERT-base-uncased (about 84M encoder parameters) on SQuAD v1.1, MNLI and QQP. Embeddings are frozen, and training runs for the same number of updates, 6 to 10 epochs, across methods. — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **Results at 3% of encoder weights remaining (about 2.6M non-zero parameters).** On SQuAD, magnitude pruning reaches 54.5 F1, L0 reaches 73.3, movement pruning 76.3 and soft movement pruning 79.9. With distillation added, MvP at 10% on SQuAD goes from 81.7 to 84.3 F1. Soft MvP plus distillation "reaches 95% of BERT-base with only a fraction of the weights in the encoder (5% on SQuAD and MNLI)." — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **Magnitude vs. movement.** Fine-tuned weights stay close to their pre-trained values, so magnitude pruning effectively decides which weights to prune before fine-tuning even starts. Movement pruning decides based on task data. — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **Structured successor.** Hugging Face `nn_pruning` (Lagunas et al., "Block Pruning For Faster Transformers", EMNLP 2021) extends movement pruning to blocks. Its "hybrid filled" recipe prunes attention by blocks and FFN by rows/columns, then removes empty heads and rows/columns. The README reports BERT-base SQuAD v1 models such as −74% parameters at 2.44x speed with 87.71 F1, against an 88.5 baseline. This information came from a search-result summary of the repo README; I did not open the repo page myself. — [huggingface/nn_pruning](https://github.com/huggingface/nn_pruning); [arXiv:2109.04838](https://arxiv.org/abs/2109.04838)

### Inferences
- **The user's `M_ste = M + S - S.detach()` is gradient-equivalent to the paper's Eq. 2.** In the forward pass it evaluates to M. In the backward pass ∂M_ste/∂S = I, so ∂L/∂S = ∂L/∂M = (∂L/∂a_i)·W_ij·x_j, which is exactly Eq. 2.
- **Caveat on that trick:** in floating point, (M + S) − S may not reproduce M bit-exactly, so the forward mask is not guaranteed to be exactly 0 or 1. A custom `torch.autograd.Function`, whose forward returns the TopK mask and whose backward returns grad_output unchanged, avoids this. This is my reasoning, not a sourced claim.
- **What the user's description is missing:**
  1. v is defined as the top v% kept (Eq. 1), but the schedule language speaks of "sparsity level v". Implementations must fix one convention.
  2. Scores S need their own initialization and learning rate.
  3. Soft MvP uses a threshold τ and a regularizer, not TopK.
  4. The paper's best results combine pruning with distillation from a fine-tuned teacher.
- **Fit for CompactPy:** movement pruning needs labeled task data and a full fine-tuning run per task. It fits poorly with a library that wraps off-the-shelf embedding models. Its structured descendant, nn_pruning "filled", is the variant that produces real speed-ups.

### Gaps
- I did not verify whether `huggingface/nn_pruning` is still maintained or compatible with current `transformers` in late 2026. I only saw search-result summaries, which included an open issue.
- I did not fetch the original movement-pruning code in transformers `examples/research_projects/movement-pruning` (the "emmental" modules) to confirm its STE implementation.

---

## Q2. SparseGPT (and Wanda): the exact algorithm, and corrections

### Takeaway
The user's suspicion is right. The OBS saliency in SparseGPT's Eq. 3 is ε_m = w_m² / [H⁻¹]_mm, without the square in the denominator. Algorithm 1 writes w_c² / [H⁻¹]_cc² only because there H⁻¹ has already been overwritten by its Cholesky factor. SparseGPT is one-shot with no fine-tuning, but it degrades small models much more than large ones. Its 2:4 hardware speed-ups require Ampere or newer GPUs, not a T4.

### Cited Findings
- **OBS update and error (Eq. 3).** δ_m = −(w_m / [H⁻¹]_mm)·H⁻¹_{:,m} and ε_m = w_m² / [H⁻¹]_mm. — [Frantar & Alistarh 2023, arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Algorithm 1.**
  - Input: inverse Hessian H⁻¹ = (XXᵀ + λI)⁻¹.
  - Step "H⁻¹ ← Cholesky(H⁻¹)".
  - Every B_s columns, choose the mask as the weights with the largest w_c² / [H⁻¹]_cc², keeping (1 − p)%.
  - Error per column: E = W_{:,j} / [H⁻¹]_jj, then E ← (1 − M_{:,j})·E to freeze kept weights.
  - Lazily update the later columns, W ← W − E·H⁻¹, in blocks of B. Finally W ← W ⊙ M.
  - — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Adaptive mask selection.** The mask is chosen for B_s = 128 columns at a time using the OBS error with the diagonal of the Hessian sequence. This allows non-uniform sparsity per column. "For a single column j, the selection criterion becomes the magnitude, as [H⁻¹]_jj is constant across rows." — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **n:m semi-structured sparsity.** "Every consecutive m weights should contain exactly n zeros. Hence, we can simply choose blocksize B_s = m and then enforce the zeros-constraint in the mask selection for each row by picking the n weights which incur the lowest error as per Equation (3)." — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Relation to GPTQ.** SparseGPT is cast in GPTQ's column-wise greedy framework. It shares the Cholesky precomputation and lazy batched updates, and it can be merged with GPTQ quantization in one pass (Eq. 7). — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Setup and cost.** The implementation uses PyTorch with HF Transformers on a single A100 80GB. It "can fully sparsify the 175-billion-parameter models in approximately 4 hours" (the abstract says "under 4.5 hours"). Layers are processed sequentially to save memory, and all experiments are one-shot without fine-tuning. Calibration data is 128 segments of 2048 tokens from the first shard of C4. Code is at github.com/IST-DASLab/sparsegpt. — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Small models suffer more.** OPT perplexity at 50% unstructured sparsity, magnitude pruning vs. SparseGPT:

  | Model | Dense | Magnitude | SparseGPT |
  |---|---|---|---|
  | OPT-125M | 27.66 | 193 | 36.85 |
  | OPT-350M | 22.00 | 97.80 | 31.58 |
  | OPT-1.3B | 14.62 | 1.7e4 | 17.46 |

  For OPT-2.7B, dense is 12.47, 50% SparseGPT is 13.48 and 2:4 is 17.18. For OPT-175B, dense is 8.35, 50% is 8.21 and 2:4 is 8.74. The paper notes that larger models "are easier to sparsify." — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774) (WikiText2 perplexity tables)
- **Measured speed-ups.**
  - CPU, unstructured: DeepSparse on OPT-2.7B gives 1.57x, 1.82x and 2.16x at 40%, 50% and 60% sparsity.
  - GPU, 2:4: on OPT-175B layer shapes with 2048 tokens, CUTLASS vs. cuBLAS gives 1.54x to 1.79x per layer. The paper says "2:4 sparsity as supported by NVIDIA GPUs of generation Ampere and newer theoretically offers 2× acceleration."
  - — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774), Appendix E
- **Wanda.** Wanda prunes "weights with the smallest magnitudes multiplied by the corresponding input activations, on a per-output basis," and "requires no retraining or weight update." — [Sun et al. 2023, arXiv:2306.11695](https://arxiv.org/abs/2306.11695). The README describes the metric as "the product of weight magnitudes and input activation norms." It supports unstructured, 2:4 and 4:8 sparsity, and its code includes magnitude, wanda and sparsegpt methods for LLaMA, LLaMA-2 and OPT. — [locuslab/wanda](https://github.com/locuslab/wanda)
- **Wanda vs. SparseGPT on LLaMA-2 (WikiText perplexity, from the README):**

  | Setting | 7B | 13B | 70B |
  |---|---|---|---|
  | Dense | 5.12 | 4.57 | 3.12 |
  | 50% Wanda | 6.42 | 5.56 | 3.98 |
  | 50% SparseGPT | 6.51 | 5.63 | 3.98 |
  | 2:4 Wanda | 11.02 | 8.27 | 5.16 |
  | 2:4 SparseGPT | 10.17 | 8.32 | 5.40 |

  — [locuslab/wanda](https://github.com/locuslab/wanda)

### Inferences
- **On the saliency formula.** The squared denominator in Algorithm 1 is consistent with Eq. 3. After the Cholesky step, the matrix called "H⁻¹" holds the upper Cholesky factor of H⁻¹, and the square of its diagonal entry is the [H_{U_j}⁻¹]_jj for the shrinking index sets U_j that the paper's sequential scheme needs. So:
  - Writing w²/[H⁻¹]_jj² with the true inverse is wrong.
  - Writing w²/[H⁻¹]_jj with the true inverse is correct, but only for the first column.
  - Writing w²/diag(chol(H⁻¹))² is what the reference algorithm actually computes.

  This is my derivation from the standard GPTQ/OBS math. Check it against the `sparsegpt.py` source before shipping.
- **Feasibility on a T4.** The Hessian per linear layer is d_col × d_col in fp32. For OPT-1.3B's FC2, with d_col = 8192, that is about 268 MB, so SparseGPT or Wanda on 125M to 1.3B models fits on a 16 GB T4 with layer-by-layer processing. This is arithmetic from the shapes, not a measured result.
- **Not worth it for CompactPy's MiniLM.** Small models suffer sharply, as the OPT-125M numbers show. Applying SparseGPT or Wanda to a 22M-parameter MiniLM encoder is likely to hurt embedding quality with no speed or memory gain on a T4.

### Gaps
- I found no published SparseGPT or Wanda results on sentence-embedding encoders such as MiniLM, or on BERT-size encoders.
- I did not fetch the IST-DASLab/sparsegpt repo to check its maintenance status or supported model families in 2026.

---

## Q3. DistilBERT: corrections to the user's description

### Takeaway
The user mixes up the paper's facts with the Hugging Face script's choices. The 5.0/2.0/1.0 weights and T = 2 come from the HF `research_projects/distillation` example commands and defaults, not from the paper. The supervised term is masked-LM loss, not task cross-entropy. The student layers actually copied were [0, 2, 4, 7, 9, 11], not `teacher.layers[::2]`. Distillation happens at pre-training time on Wikipedia plus Toronto Books, using 8 V100s for about 90 hours.

### Cited Findings
- **Loss.** L_ce = Σ_i t_i·log(s_i), a cross-entropy against teacher soft targets, using a softmax temperature T on both teacher and student, with T = 1 at inference. "The final training objective is a linear combination of the distillation loss L_ce with the supervised training loss, in our case the masked language modeling loss L_mlm... We found it beneficial to add a cosine embedding loss (L_cos)" to align the directions of student and teacher hidden states. — [Sanh et al. 2019, arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- **Architecture and initialization.** "The token-type embeddings and the pooler are removed while the number of layers is reduced by a factor of 2." "We initialize the student from the teacher by taking one layer out of two." — [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- **The actual layer indices.** The HF extraction script copies teacher layers **[0, 2, 4, 7, 9, 11]**, plus word and position embeddings, the embedding LayerNorm, and the vocabulary projector (optionally the vocab transform). — [extract_distilbert.py (transformers v4.41.0)](https://github.com/huggingface/transformers/blob/v4.41.0/examples/research_projects/distillation/scripts/extract_distilbert.py)
- **Training regime.** Very large batches through gradient accumulation (up to 4K examples), dynamic masking, no next-sentence prediction. The corpus is English Wikipedia plus Toronto Book Corpus. "DistilBERT was trained on 8 16GB V100 GPUs for approximately 90 hours." The result is 40% smaller, 60% faster and 97% of BERT's language-understanding performance. — [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- **Ablation (GLUE macro-score change).**
  - Remove L_ce: −2.96
  - Remove L_cos: −1.46
  - Remove L_mlm: −0.31
  - Triple loss with random initialization: −3.69

  — [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- **Where the weights come from.** The HF README's single-GPU example uses `--alpha_ce 5.0 --alpha_mlm 2.0 --alpha_cos 1.0 --alpha_clm 0.0 --mlm`. Its 4-GPU example uses 0.33 for each. The README says the code was tested with Python 3.6+ and PyTorch 1.2.0. It reports DistilBERT GLUE dev macro-score 77.0 vs. 79.5 for BERT-base. — [distillation README (transformers v4.41.0)](https://github.com/huggingface/transformers/blob/v4.41.0/examples/research_projects/distillation/README.md)
- **The temperature default.** `train.py` defaults to temperature 2.0, but alpha_ce defaults to 0.5 and alpha_mlm and alpha_cos to 0.0, so 5/2/1 must be passed explicitly. This comes from a search snippet of a mirror of the v4.41 `train.py`, not the canonical repo. — [mirror of train.py](https://cdn05042023.gitlink.org.cn/dnrops/transformers/src/branch/v4.41-release/examples/research_projects/distillation/train.py). A maintainer-shared DistilRoBERTa config also uses T = 2.0 and alpha_ce/mlm/cos = 5.0/2.0/1.0, with cosine loss used and MSE not. — [HF forum: Reproducing DistilRoBERTa](https://discuss.huggingface.co/t/reproducing-distilroberta/5217)

### Inferences
- **KL vs. cross-entropy.** The user's `α·T²·KL(log_softmax(z_s/T) ‖ softmax(z_t/T))` is the HF implementation style. KL and the paper's soft cross-entropy differ only by the teacher entropy, which is constant with respect to the student, so their gradients are identical. The T² factor (Hinton et al.) is not stated in the DistilBERT paper text I read.
- **Task-specific use.** "β·CE" is correct only when DistilBERT-style distillation is reused for a task-specific student. In the original, that term is L_mlm.
- **Not feasible on Colab.** Reproducing DistilBERT pre-training distillation took about 720 V100-GPU-hours. It cannot be done inside a free Colab session, which runs at most 12 hours (see Q8).

### Gaps
- I did not confirm whether `examples/research_projects` still exists in `transformers` main in late 2026. I cited the v4.41.0 tag; it may have moved or been removed since.
- I did not find the numeric T in the DistilBERT paper text.

---

## Q4. TinyBERT: verifying the user's description

### Takeaway
The user's description is broadly correct. Three refinements matter:
1. Attention distillation uses the **unnormalized (pre-softmax) attention scores**, not attention probabilities.
2. The layer mapping in the paper is g(m) = 3m for a 4-layer student, with index 0 for embeddings and M+1 for the prediction layer.
3. Task-specific distillation depends heavily on **data augmentation**, and general distillation omits the prediction-layer loss.

### Cited Findings
- **Layer mapping.** n = g(m) maps student layer m to teacher layer g(m), with 0 = g(0) for embeddings and N+1 = g(M+1) for prediction. The objective is Σ_x Σ_{m=0}^{M+1} λ_m·L_layer(f_m^S(x), f_{g(m)}^T(x)). — [Jiao et al. 2020, arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Attention loss.** L_attn = (1/h) Σ_{i=1}^h MSE(A_i^S, A_i^T), with A_i ∈ R^{l×l}. "The (unnormalized) attention matrix A_i is used as the fitting target instead of its softmax output softmax(A_i), since our experiments show that the former setting has a faster convergence rate and better performances." — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Hidden-state loss.** L_hidn = MSE(H^S·W_h, H^T), where W_h ∈ R^{d′×d} is a learnable projection from student to teacher hidden size. — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Embedding loss.** L_embd = MSE(E^S·W_e, E^T). — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Prediction loss.** L_pred = CE(z^T/t, z^S/t), and "we find that t = 1 performs well." — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Combined per-layer loss.** L_layer = L_embd for m = 0, L_hidn + L_attn for 0 < m ≤ M, and L_pred for m = M+1 (Eq. 11). — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Two stages.**
  - **General distillation:** pre-trained, not fine-tuned BERT-base as teacher, English Wikipedia (2,500M words), sequence length 128, 3 epochs. No prediction-layer distillation in this stage.
  - **Task-specific distillation:** a fine-tuned BERT teacher. Intermediate-layer distillation runs for 20 epochs on augmented data (batch 32, learning rate 5e-5), then prediction-layer distillation for 3 epochs.
  - **Augmentation:** BERT-MLM word replacement for single-piece words and GloVe nearest neighbours for multi-piece words, with p_t = 0.4, N_a = 20, K = 15.
  - — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **Size and speed.** TinyBERT4 has M = 4, d′ = 312, d′_i = 1200 and 14.5M parameters, using g(m) = 3m. It is 7.5x smaller and 9.4x faster than BERT-base (speed measured on a K80), and reaches over 96.8% of BERT-base performance on GLUE. — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)

### Inferences
- A minimal faithful implementation needs three things:
  1. `output_attentions` that expose **pre-softmax** scores. Hugging Face `transformers` returns post-softmax attention probabilities, so this requires hooks or a patched attention module. This is my reading of the HF API, not something verified in this session.
  2. One W_h and W_e projection per mapped layer.
  3. Hidden states from `output_hidden_states=True`.
- The general-distillation stage, 3 epochs over 2.5B words, is far beyond a free Colab session. The task-specific stage on a small dataset is feasible.

### Gaps
- I did not verify current maintenance status or API compatibility for Huawei's TinyBERT code or for TextBrewer. I found no source on TextBrewer in this session.

---

## Q5. Which methods give real memory or speed reduction on a T4 (sm_75), and which are only "sparsity on paper"?

### Takeaway
On a Colab T4, **only distillation into a genuinely smaller dense architecture**, meaning fewer layers or a smaller hidden size, gives real memory and latency reduction with stock PyTorch. Structurally removing heads or FFN rows (nn_pruning "filled") also helps. **Unstructured sparsity (Movement Pruning, SparseGPT/Wanda at 50%) gives no saving** in dense PyTorch, and `torch.nn.utils.prune` actually increases memory until `prune.remove`. **2:4 semi-structured sparsity needs compute capability ≥ 8.0.** The T4 is 7.5, so 2:4 tensor-core acceleration is unavailable. The user's belief is correct.

### Cited Findings
- **T4 compute capability.** NVIDIA's list gives T4 = 7.5, A100 = 8.0, L4 = 8.9 and RTX 30xx = 8.6. — [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus)
- **T4 specs.** Turing architecture, 65 TFLOPS FP16 tensor, 8.1 TFLOPS FP32, 130 INT8 TOPS, 16 GB GDDR6, 320+ GB/s. The product page does not mention structured sparsity. — [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- **cuSPARSELt.** It requires a "GPU with minimum supported Compute Capability 8.0". — [cuSPARSELt Getting Started](https://docs.nvidia.com/cuda/cusparselt/getting_started.html)
- **PyTorch 2:4 tutorial.** It requires "A NVIDIA GPU with semi-structured sparsity support (Compute Capability 8.0+)" and PyTorch ≥ 2.1, and was tested on an A100 80GB. Reported speed-ups:
  - nn.Linear microbenchmark: 1.382x.
  - BERT SQuAD: 1.3x over fp16, and up to 2x with `torch.compile`. Some batch sizes are slower, e.g. 0.71x at bs = 4 without compile.

  The tutorial says "Zeroing out parameters doesn't affect the latency / memory overhead of our model out of the box." The compressed format stores "exactly half of the original parameters along with some compressed metadata." The page is titled "(beta)". — [PyTorch tutorial: Accelerating BERT with semi-structured (2:4) sparsity](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html)
- **PyTorch source.** `torch/sparse/semi_structured.py` (main) has **no compute-capability check** in Python. It only checks for CUDA, 2-D, contiguous tensors, supported dtypes and shape multiples:
  - CUTLASS fp16/bf16 needs at least 32×64 and multiples thereof.
  - cuSPARSELt fp16/bf16 needs 16×16, and it also supports int8 and fp8.

  The default backend is cuSPARSELt unless `_FORCE_CUTLASS = True`. There is no fallback for unsupported GPUs. — [pytorch/torch/sparse/semi_structured.py](https://github.com/pytorch/pytorch/blob/main/torch/sparse/semi_structured.py)
- **PyTorch tests.** The semi-structured test suite skips unless the device is SM8x ("semi-structured sparsity not supported on this library version"). This is from search snippets of mirrored test files. — [Debian mirror of test_sparse_semi_structured.py](https://sources.debian.org/src/pytorch/2.6.0%2Bdfsg-9/test/test_sparse_semi_structured.py)
- **`torch.nn.utils.prune`.** Pruning "replac[es] it with a new parameter called weight_orig", stores a `weight_mask` buffer, and recomputes `weight` as an attribute. `prune.remove` "makes it permanent... by reassigning the parameter weight... in its pruned version" as a dense tensor with zeros. The tutorial mentions no `to_sparse` conversion and no measured savings. — [PyTorch pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
- **SparseGPT's own speed-up evidence for unstructured sparsity** needed a specialized CPU engine (DeepSparse). Its GPU speed-ups were 2:4 only, on "Ampere and newer". — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Distilled dense models give real speed-ups.** DistilBERT is 60% faster (paper). TinyBERT4 is 9.4x faster on a K80, a pre-Ampere GPU. Sentence-transformers layer reduction gives about 1.7x at 6 layers and about 2.3x at 4 layers (V100). — [arXiv:1910.01108](https://arxiv.org/abs/1910.01108); [arXiv:1909.10351](https://arxiv.org/abs/1909.10351); [SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)

### Inferences
- **What happens if you call `to_sparse_semi_structured` on a T4.** Python will accept the tensor because there is no SM check, but the cuSPARSELt or CUTLASS kernel should fail at runtime on sm_75. I did not find a source quoting the exact error on a T4; this is an inference from the CC ≥ 8.0 requirement.
- **Why unstructured sparsity saves nothing in practice.** Storage stays dense fp16/fp32 with zeros. Converting to CSR/COO adds index arrays, and at 50% density I expect the index overhead to cancel the savings. This is my estimate; I did not verify PyTorch's default index dtype in this session. Real savings require compressed on-disk formats, such as bitmask formats in compressed-tensors, together with a sparse inference engine.
- **Ranking for a T4, best first:**
  1. A smaller distilled dense model.
  2. Structured pruning that removes whole heads or rows (nn_pruning filled).
  3. Quantization (int8/fp16, outside this note's scope).
  4. 2:4, which needs CC ≥ 8.0 and so does not work here.
  5. Unstructured sparsity, which gives no benefit without DeepSparse-like engines.

### Gaps
- I found no source showing the exact runtime error of `to_sparse_semi_structured` or `torch._cslt_sparse_mm` on a T4 (sm_75).
- I did not verify whether Colab's free tier still assigns T4s in late 2026. The Colab FAQ says GPU types "vary over time" and names no models (see Q8).

---

## Q6. Status of maintained implementations (late 2026)

### Takeaway
The production 2:4 ecosystem has largely been **withdrawn in 2026**:
- vLLM removed Sparse24 (2:4) model support and kernels in March 2026.
- llm-compressor v0.15.0 (Oct 2026) removed `SparseGPTModifier` and `WandaPruningModifier`.

For SparseGPT and Wanda, the research repos (IST-DASLab/sparsegpt, locuslab/wanda) are the remaining reference implementations. Mark any older guidance that recommends "llm-compressor SparseGPT, then vLLM 2:4" as **outdated**.

### Cited Findings
- **vLLM PR #36799**, "[Sparse24] [Deprecation] Remove Sparse24 CT integration and kernels", was merged on 2026-03-23. Loading such a model now raises "Sparse24 models are no longer supported by vLLM." The rationale was to "Reduce maintainer burden... removing support for Sparse24 models which are not widely used", plus binary size. A maintainer said no deprecation period was needed because "there are no downloads on the models." — [vllm-project/vllm#36799](https://github.com/vllm-project/vllm/pull/36799)
- **llm-compressor v0.15.0** (latest, 29 Oct) notes: "The following legacy components have been removed" — SparseGPTModifier, WandaPruningModifier, ConstantPruningModifier, MagnitudePruningModifier, the OBCQ shim and shared sparsity utilities. v0.15.0 adds REAP expert pruning (for MoE) and `QADModifier`, which "enables block-wise distillation after QuantizationModifier or GPTQModifier." — [llm-compressor releases](https://github.com/vllm-project/llm-compressor/releases)
- **Earlier context.** According to an arXiv paper surfaced via search, llm-compressor v0.11.0 removed Sparse24 quantization formats and sparse model compression, and vLLM removed Marlin 24 (PR #32688, merged 2026-01-28). I did not open that paper; the info came via a search summary. — [arXiv:2610.28947 "Is 2:4 Sparsity Still Worth It?"](https://arxiv.org/abs/2610.28947)
- **Reference implementations.**
  - SparseGPT: [github.com/IST-DASLab/sparsegpt](https://github.com/IST-DASLab/sparsegpt) (from the paper: [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)).
  - Wanda: [locuslab/wanda](https://github.com/locuslab/wanda), which includes magnitude, wanda and sparsegpt methods for unstructured, 2:4 and 4:8 on LLaMA, LLaMA-2 and OPT.
- **HF DistilBERT distillation scripts** live under `examples/research_projects/distillation` as of v4.41.0. They were "tested with Python3.6+" and PyTorch 1.2. — [README v4.41.0](https://github.com/huggingface/transformers/blob/v4.41.0/examples/research_projects/distillation/README.md)
- **Sentence-transformers** maintains the distillation examples `model_distillation.py` (with `EmbedDistillLoss`, which has an optional learnable projection), `model_distillation_layer_reduction.py` (MSELoss), `dimensionality_reduction.py` (PCA) and `model_quantization.py`. — [SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)

### Inferences
- For a CompactPy optional `[torch]` extra, depending on llm-compressor for pruning is no longer viable. A small vendored implementation of Wanda, about 50 lines and needing no Hessian, or of SparseGPT, a few hundred lines, would be the only option. Given Q5, it would deliver no T4 benefit anyway.
- Sentence-transformers' own distillation tooling is the best-maintained and most relevant path, and CompactPy already depends on that library.

### Gaps
- I could not verify TextBrewer's maintenance status or compatibility with current transformers; no source was fetched.
- I did not confirm nn_pruning's last release date or compatibility.
- I did not verify the current location of HF `research_projects` (it may have moved to a separate repo).

---

## Q7. Is distilling CompactPy's sentence-transformers model relevant and feasible?

### Takeaway
It is feasible and is the **most relevant** of the four techniques. The officially documented sentence-transformers approaches are:
- **Layer reduction plus MSE distillation**, which gives a dense, smaller and faster model.
- **PCA or embedding quantization**, which only shrinks the stored vectors.

However, CompactPy's default, `all-MiniLM-L6-v2`, is already a 6-layer, 384-dimensional distilled model, so returns from further distillation are limited. A cheaper first win comes from the repo itself (see Inferences): it loads `SentenceTransformer("all-MiniLM-L6-v2")` separately in five modules.

### Cited Findings
- **Two documented options.** Option 1, `model_distillation.py`, trains a small transformer such as TinyBERT or BERT-Small to imitate the teacher, using `EmbedDistillLoss` with an optional learnable projection, so the dimensions can differ. Option 2, `model_distillation_layer_reduction.py`, keeps a subset of teacher layers and trains with `MSELoss`. "Option 2 usually works better" because most weights come from the teacher. — [SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)
- **Layer-reduction trade-off** for `stsb-roberta-base` on STSbenchmark, measured on a V100:

  | Layers | STSb score | Speedup |
  |---|---|---|
  | 12 | 85.44 | 1x |
  | 8 | 85.54 | ~1.4x |
  | 6 | 85.23 | ~1.7x |
  | 4 | 84.92 | ~2.3x |
  | 3 | 84.39 | ~2.8x |
  | 2 | 83.32 | ~3.3x |
  | 1 | 80.86 | ~4.0x |

  — [SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)
- **PCA dimensionality reduction** (768 to 128 dimensions, 6x less storage) moves STSb from 85.44 to 84.96, and 32 dimensions gives 81.82. The docs note it does not improve inference runtime or memory, only storage, and recommend Embedding Quantization instead. — [SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)
- **Model quantization** is CPU-only per the docs ("not supported on GPUs by PyTorch"), with "40% smaller models" and 15% to 400% CPU speed-ups. — [SBERT distillation docs](https://sbert.net/examples/sentence_transformer/training/distillation/README.html)
- **all-MiniLM-L6-v2** maps text to a 384-dimensional vector. It is based on `nreimers/MiniLM-L6-H384-uncased`, truncates at 256 word pieces, and was trained on over 1B sentence pairs. ONNX and OpenVINO tags are present. — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **The repo loads the model five times.** CompactPy instantiates `SentenceTransformer(model_name)` with default `all-MiniLM-L6-v2` independently in:
  - `compactpy/compressors/attention.py:11`
  - `compactpy/compressors/semantic.py:12`
  - `compactpy/ml/clustering.py:11`
  - `compactpy/ml/ranker.py:11`
  - `compactpy/retrieval.py:86`

  — (repo inspection, not an internet source)

### Inferences
- **Realistic distillation target.** Take all-MiniLM-L6-v2 down to 3 or 4 layers using `model_distillation_layer_reduction.py` with MSELoss on unlabeled in-domain sentences, such as CompactPy's own memory/RAG chunks. By analogy to the roberta table, expect roughly 1.5x to 2x encoder speed-up at about a 1% STSb cost. That figure is extrapolated from a different base model and must be measured.
- **Distillation fits on a T4.** Teacher (22M parameters) and student fit easily in 16 GB, and MSE-to-teacher-embedding training over hundreds of thousands of sentences should take well under a free-session budget. This is an estimate; I found no sourced T4 timing.
- **Shared instance first.** Sharing one `SentenceTransformer` instance across the five call sites likely cuts the library's model memory by up to about 5x without any ML work. That is a bigger and safer win than pruning. It is an inference from the code, not measured.
- **Alternatives.** Matryoshka training or embedding quantization address vector size rather than encoder speed. The docs point to embedding quantization over PCA.

### Gaps
- I found no official distilled variant of all-MiniLM-L6-v2 below 6 layers, and no benchmark of layer-reduced MiniLM-L6.
- I found no T4 timing for sentence-transformers distillation runs.

---

## Q8. Minimal correct reference implementations and compute cost on Colab T4 (~100M to 1B models)

### Takeaway
- **One-shot pruning** (Wanda, SparseGPT) of 125M to 1.3B models is computationally feasible on a T4: layer-wise, 128 × 2048-token calibration, no training. It yields no T4 speed or memory benefit, and it degrades small models substantially.
- **Movement pruning** costs a full 6 to 10 epoch task fine-tune.
- **Pre-training-scale distillation** (DistilBERT: about 720 V100-hours; TinyBERT general: 3 epochs over 2.5B words) is infeasible on free Colab.
- **Task-specific or embedding-level distillation** is feasible.

### Cited Findings
- **Colab free tier.** Notebooks "can run for at most 12 hours, depending on availability and your usage patterns." "Colab resources are not guaranteed and not unlimited." "The types of GPUs and TPUs that are available in Colab vary over time." No specific GPU model is promised. — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- **SparseGPT cost.** About 4 hours (under 4.5) for 175B on one A100 80GB, layer-sequential. Calibration is 128 × 2048-token C4 segments. — [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- **Wanda** needs no weight update, only activation norms from calibration data plus weight magnitudes, with a per-output comparison group. — [arXiv:2306.11695](https://arxiv.org/abs/2306.11695); [locuslab/wanda](https://github.com/locuslab/wanda)
- **Movement pruning** fine-tunes BERT-base for 6 to 10 epochs on the task (my extracted text reads "8K, 393K, and 364K" training examples for SQuAD, MNLI and QQP; the SQuAD figure may have lost a digit in extraction, so check the PDF). — [arXiv:2005.07683](https://arxiv.org/abs/2005.07683)
- **DistilBERT** pre-training distillation used 8×16GB V100s for about 90 hours. — [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- **TinyBERT** general distillation is 3 epochs over English Wikipedia (2,500M words). Task-specific distillation is 20 + 3 epochs on augmented data (N_a = 20 augmented samples per example). — [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
- **T4 throughput** is 65 TFLOPS FP16 tensor and 8.1 TFLOPS FP32. — [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)

### Inferences
- **Minimal reference implementation sketches (correct per the sources above):**
  - **Wanda.** For each `nn.Linear`, register a forward hook that accumulates ‖X_j‖₂ over calibration tokens. Compute the score |W_ij|·‖X_j‖₂ and zero the lowest p% within each output row. For 2:4, keep the top 2 in each group of 4 consecutive input columns.
  - **SparseGPT.**
    1. Per layer, accumulate H = 2XXᵀ/n, then add λ·mean(diag H)·I. (The `2/n` scaling and percent dampening are GPTQ conventions; the paper only writes (XXᵀ + λI).)
    2. Compute H⁻¹ ← upper Cholesky of the inverse.
    3. Loop over column blocks: every B_s = 128 columns, select the mask using w²/diag(U)²; set err = w/U_jj; zero the mask positions only; propagate the update to later columns using U's rows.
    4. Do lazy batch updates with B = 128.
    5. For n:m, set B_s = m and choose the n lowest-error weights per row.
  - **Movement pruning.** A `MaskedLinear` with parameter `scores` shaped like the weight. The forward is `F.linear(x, W * TopKSTE.apply(scores, keep_ratio))`, where the custom Function's backward returns `grad` unchanged. Use a cubic keep or sparsity schedule with warm-up and cool-down, and optionally add a KD loss against the fine-tuned teacher.
  - **DistilBERT-style.** Copy embeddings plus teacher layers [0, 2, 4, 7, 9, 11]. Use loss = 5.0·T²·KL(log_softmax(s/T) ‖ softmax(t/T)) + 2.0·L_mlm + 1.0·CosineEmbeddingLoss(h_s, h_t, target = 1) with T = 2. These are the HF recipe values, not the paper's.
  - **TinyBERT-style.** Per mapped layer, MSE on pre-softmax attention scores plus MSE(H^S·W_h, H^T). Add MSE(E^S·W_e, E^T) at the embedding layer and soft CE with t = 1 on logits in the task stage.
- **Memory feasibility on a 16 GB T4.** A 1.3B model in fp16 is about 2.6 GB. SparseGPT keeps one layer, its calibration activations, and Hessians of at most 8192² fp32 (about 268 MB) in memory at a time, so it fits. A 1B-parameter **distillation** with full fine-tuning (fp32 Adam needs about 16 bytes per parameter) would not fit without tricks. The T4's Turing architecture limits mixed precision to fp16 rather than bf16; this is not verified here. These are arithmetic estimates.
- **Time estimates.** At 65 TFLOPS peak FP16, a T4 would need weeks for DistilBERT's 720 V100-hour budget, so it cannot fit in 12-hour sessions. Exact multiples are unsourced because I did not fetch V100 specs.

### Gaps
- I found no published wall-clock numbers for SparseGPT or Wanda on a T4, or for 125M to 1B models on any GPU, other than the 175B A100 figure.
- I found no published T4 timing for DistilBERT- or TinyBERT-style task distillation.
- Whether Colab free tier still offers T4s in late 2026 is unverified; the FAQ names no GPU models.
