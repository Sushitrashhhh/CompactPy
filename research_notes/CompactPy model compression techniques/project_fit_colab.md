# Project fit (architecture/packaging) and Google Colab runtime for CompactPy model-level compression

Research date: 2026-12-09. Local repo facts are cited by file path (read-only inspection); everything else is cited by URL.

## Q1. Packaging: how to add heavy optional deps (torch, transformers, bitsandbytes) via extras + lazy imports, keeping the core light

### Takeaway
PEP 621 `[project.optional-dependencies]` extras are the standard way to do this, and the packaging guide says the package "should remain usable without these optional dependencies installed". But CompactPy's core is NOT torch-free today: its hard dependency `sentence-transformers` itself requires `torch>=2.2` and `transformers>=5.0.0,<6.0.0`. So a `compactpy[models]` extra would add little install weight beyond what already ships. Its real value would be keeping the extra packages (accelerate, bitsandbytes, flash-attn, kvpress, llmcompressor) and the GPU-only code paths optional.

### Cited Findings
- Current CompactPy state: `pyproject.toml` declares `requires-python = ">=3.12"`, core deps `tiktoken>=0.7.0`, `sentence-transformers>=3.0.0`, `networkx>=3.0`, `numpy>=1.26.4`, and one extra, `test` (pytest, pytest-cov, tox) — local file `pyproject.toml`.
- `setup.py` separately declares `python_requires=">=3.9"`, which conflicts with pyproject's `>=3.12`. setuptools reads both, so this is a latent inconsistency — local file `setup.py`.
- sentence-transformers is imported at module top level (not lazily) in `compactpy/compressors/attention.py`, `compressors/semantic.py`, `ml/clustering.py`, `ml/ranker.py` and `retrieval.py`, so importing those modules already pulls in torch — local grep of `compactpy/`.
- `compactpy/compressors/kv_cache.py` is a stub: `class KVCacherPruner` whose `prune(cache, max_entries=None)` just `return cache` ("Placeholder for future KV cache pruning support") — local file.
- PyPA guide on extras: "You may want to make some of your dependencies optional, if they are only needed for a specific feature of your package… put them in `optional-dependencies`… Your package should remain usable without these optional dependencies installed." Example `[project.optional-dependencies] gui = ["PyQt5"]`, installed with `pip install your-project-name[gui]` — [Writing your pyproject.toml (PyPA)](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- **sentence-transformers (main) hard deps include `torch>=2.2`, `transformers>=5.0.0,<6.0.0`, `huggingface-hub>=1.3.0,<3.0.0`, `scikit-learn`, `scipy`; `requires-python = ">=3.10"`.** Its extras pattern: `image`, `audio`, `video`, `train = ["datasets>=2.16.0","accelerate>=1.3.0"]`, `onnx`, `onnx-gpu`, `openvino`, `kernels`, `merge`, `dev` — [sentence-transformers pyproject.toml](https://raw.githubusercontent.com/huggingface/sentence-transformers/main/pyproject.toml)
- LLMLingua puts `transformers>=4.26.0`, `accelerate`, `torch`, `tiktoken`, `nltk`, `numpy` in core `install_requires`. Its only extras are `quality` (lint/test tools) and `dev`. It is MIT-licensed with `python_requires=">=3.8.0"` — [LLMLingua setup.py](https://raw.githubusercontent.com/microsoft/LLMLingua/main/setup.py)
- NVIDIA kvpress (v0.5.5) puts `torch>=2.3.1,<3`, `transformers>=4.56.0,<5.3`, `accelerate>=1.0.0,<2`, `datasets`, `pandas`, `peft>=0.20.0`, `numpy>=2.0.0,<3` in core deps. It has extras `eval` (rouge, nltk, bert-score…) and `flash-attn = ["flash-attn"]`, with `requires-python = ">=3.10"` — [kvpress pyproject.toml](https://raw.githubusercontent.com/NVIDIA/kvpress/main/pyproject.toml)
- Optimum uses per-backend extras: `pip install --upgrade --upgrade-strategy eager optimum[onnxruntime]`, `optimum[onnxruntime-gpu]`, `optimum[openvino]`, `optimum[amd]`, `optimum[neuronx]`, `optimum[habana]`. It has also spun backends out into separate packages (ONNX moved to `optimum-onnx`; `optimum-intel`, `optimum-executorch`) — [huggingface/optimum README](https://github.com/huggingface/optimum)
- Hugging Face gates optional backends with availability checks: transformers' test utilities use `is_torch_available()` (from `transformers.utils`), `is_bitsandbytes_available()` and `is_flash_attn_2_available()` to skip code paths when a backend is missing — [transformers testing_utils.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/testing_utils.py)
- pip supports installing extras from a VCS URL: `MyProject[extra] @ git+https://…`, pinned by `@branch`/`@tag`/`@commit`, plus `#subdirectory=` and editable `-e "pkg @ git+…"` — [pip VCS support](https://pip.pypa.io/en/stable/topics/vcs-support/)

### Inferences
- The "torch-free core" premise is false today. Any CompactPy install already brings torch (and transformers 5.x) through sentence-transformers. If a genuinely light core is a goal, the existing sentence-transformers usage would itself need to become an extra (e.g. `compactpy[semantic]`) with lazy imports inside functions or classes. That would be a breaking change for current users.
- A reasonable extras layout, modelled on sentence-transformers and optimum, could be:
  - `compactpy[models]`: transformers, accelerate.
  - `compactpy[quant]`: bitsandbytes, plus optionally llmcompressor or torchao.
  - `compactpy[kv]`: kvpress.
  - `compactpy[flash]`: flash-attn.
  - `compactpy[bench]`: datasets and eval tooling.
  Each module would guard imports with `importlib.util.find_spec` or `is_*_available` style helpers and raise a clear "install compactpy[quant]" error.
- Do not put kvpress in core. Its `transformers<5.3` pin would constrain every CompactPy user (see the Colab conflict under Q4).
- Fix `setup.py` `python_requires=">=3.9"`, or drop the redundant `setup.py`, so it matches pyproject's `>=3.12`.

### Gaps
- I did not fetch `transformers/utils/import_utils.py` or accelerate's `utils/imports.py` to quote their `_LazyModule` and `is_torch_available` implementations. They were only seen indirectly through testing_utils.
- I did not inspect llm-compressor's own pyproject (extras and pins).

## Q2. Scope: how existing projects separate prompt/context compression from model compression; precedent for one library doing both; kvpress details

### Takeaway
The ecosystem is split. Prompt-text compressors (LLMLingua) leave the target LLM untouched. KV-cache compressors (kvpress) hook attention inside a Hugging Face model at prefill. Weight compressors (llm-compressor, torchao, optimum/quanto) produce smaller checkpoints. No surveyed project does both text-level prompt compression and weight quantization/pruning as first-class features. kvpress is the closest bridge: it explicitly compresses the *context* (not the question) within an HF pipeline, which matches CompactPy's "compress context for a query" framing.

### Cited Findings
- **LLMLingua (Microsoft, MIT):** a family of prompt-compression methods that uses a separate small compressor LM (GPT2-small or LLaMA-7B) "to identify and remove non-essential tokens in prompts". It claims "up to 20x compression with minimal performance loss" and needs "No additional training needed for LLMs".
  - LongLLMLingua targets RAG and "lost in the middle", claiming "up to 21.4%" RAG improvement "using only 1/4 of the tokens".
  - LLMLingua-2 is a BERT-level token classifier (xlm-roberta-large, mBERT) distilled from GPT-4 and is "3x-6x faster".
  - It integrates with LangChain, LlamaIndex and Prompt flow.
  - The only quantization it shows is a GPTQ-quantized *compressor* model ("<8GB GPU memory"), not quantization of the target LLM. "KV-Cache Compression" appears in the repo's title or features, with no implementation details on the page.
  - Source: [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua)
- **NVIDIA kvpress (Apache-2.0):** "LLM KV cache compression made easy"; it implements and benchmarks KV-cache compression methods on Hugging Face transformers.
  - API: "presses", each with a `compression_ratio`. The main entry point is a custom `KVPressTextGenerationPipeline` registered as `"kv-press-text-generation"`. Presses can also be used as a context manager on a model, via forward hooks on attention layers during prefill.
  - `DecodingPress` (experimental) compresses during generation.
  - Compression applies to context tokens only, so one compressed context can be queried with several questions; the question is excluded from compression.
  - Example:
    ```python
    pipe = pipeline("kv-press-text-generation", model=model, device_map="auto", dtype="auto")
    press = ExpectedAttentionPress(compression_ratio=0.5)
    answer = pipe(context, question=question, press=press)["answer"]
    ```
  - Presses include KnormPress, SnapKVPress, ExpectedAttentionPress, StreamingLLMPress, TOVAPress, ObservedAttentionPress, PyramidKVPress, DuoAttentionPress, KVzipPress and others. Wrappers include AdaKVPress, ComposedPress, ChunkKVPress, DecodingPress and others.
  - Tested models: Llama, Mistral, Phi3, Qwen2, Qwen3, Gemma3 (CausalLM).
  - Supports `attn_implementation="flash_attention_2"` and transformers' `QuantizedCache` (quanto backend, 4-bit, needs `optimum-quanto`).
  - Memory saving is roughly `compression_ratio * kv_cache_size`.
  - PRs are generally not accepted unless requested by maintainers.
  - Source: [NVIDIA/kvpress README](https://github.com/NVIDIA/kvpress)
- **llm-compressor (vLLM project, Apache-2.0):** "library for optimizing models for deployment with vLLM".
  - Covers weight, activation, KV-cache and attention quantization, plus expert pruning.
  - Algorithms: simple PTQ, GPTQ, AWQ, SmoothQuant, AutoRound, SpinQuant/QuIP rotations, REAP expert pruning. Its README does not list SparseGPT.
  - KV cache quantization: FP8 and NVFP4.
  - Outputs `compressed-tensors` checkpoints, loads models via HF `AutoModelForCausalLM`, and installs with `pip install llmcompressor`.
  - It has no prompt or context compression.
  - Source: [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor)
- **torchao (PyTorch, BSD-3-Clause):** "an easy to use quantization library for native PyTorch".
  - Covers quantization, sparsity and training: int4 weight-only (with HQQ option), int8, float8, 2:4 semi-structured sparsity, QAT, and 8-bit/4-bit optimizers.
  - Integrates with HF via `TorchAoConfig`.
  - GPTQ and AWQ are not mentioned on the README.
  - The README states "We are minimizing new feature development in torchao", with work consolidating into other repos.
  - Source: [pytorch/ao](https://github.com/pytorch/ao)
- **Optimum (HF, Apache-2.0):** an "extension of Transformers, Diffusers, TIMM and Sentence-Transformers" for hardware optimization (ONNX Runtime, OpenVINO, TensorRT-LLM, Gaudi, Inferentia, ExecuTorch). Quanto is its quantization backend. Source: [huggingface/optimum](https://github.com/huggingface/optimum)

### Inferences
- There is no precedent among these projects for one library covering text-level prompt compression plus weight quantization or pruning. Each picks one layer of the stack. LLMLingua mentions KV-cache compression only as a related-work or "family" item.
- The cleanest fit for CompactPy is a layered design:
  - The existing text-level core stays model-agnostic and works with API LLMs.
  - An optional `compactpy.models` (or `compactpy.backends.hf`) subpackage handles local HF models.
- Inside that subpackage, two kinds of technique are a natural fit:
  - **Runtime context compression** (kvpress-style KV pruning, KIVI-style KV quantization, SDPA/flash/flex attention selection). These are "context compression at the model level", so they match CompactPy's mission. The empty `KVCacherPruner` could become a thin adapter over kvpress presses rather than a reimplementation.
  - **Weight compression** (AWQ, GPTQ, SparseGPT, LLM.int8, distillation such as DistilBERT/TinyBERT, Movement Pruning). These are a different product: they produce smaller models, not smaller prompts. They would be better offered as thin wrappers or recipes around llm-compressor, torchao or bitsandbytes (or via HF `from_pretrained` quantization configs) than as reimplementations.
- Architecture alternatives (Reformer, Linformer, Longformer, Mamba, RetNet, Hyena) are model families, not compression passes you apply to an existing checkpoint. Inference: they fit only as "benchmark targets / model choices" in a benchmark harness, not as CompactPy compressors.
- Apache-2.0 (kvpress, llm-compressor, optimum) and BSD-3 (torchao) are compatible with depending on them from an MIT project such as CompactPy (README badge). I did not verify license-compatibility rules against a legal source.

### Gaps
- I did not verify whether kvpress has a newer release that lifts the `transformers<5.3` pin (checked `main` pyproject only).
- I did not survey other context-compression libraries (e.g. Selective Context, RECOMP) or KV libraries (e.g. vLLM's own KV quantization) for "both layers" precedent.

## Q3. Does sentence-transformers depend on torch (is "torch-free core" true)?

### Takeaway
Yes, it depends on torch directly, so CompactPy's core already installs torch plus transformers 5.x.

### Cited Findings
- sentence-transformers `[project] dependencies` includes `"torch>=2.2"` and `"transformers>=5.0.0,<6.0.0"` — [sentence-transformers pyproject.toml](https://raw.githubusercontent.com/huggingface/sentence-transformers/main/pyproject.toml)
- CompactPy pins `sentence-transformers>=3.0.0` as a hard dependency — local `pyproject.toml`.

### Inferences
- Because CompactPy already has a transitive torch plus transformers 5 dependency, model-level code built on HF transformers adds no new framework. Only bitsandbytes, flash-attn, kvpress, llmcompressor and similar packages are genuinely new weight.
- The transformers>=5 floor (pulled in by recent sentence-transformers) can conflict with libraries pinned to transformers 4.x or early 5.x (kvpress: `<5.3`).

### Gaps
- I did not check which sentence-transformers version first moved to transformers>=5. The CompactPy floor `>=3.0.0` allows older sentence-transformers with transformers 4.x.

## Q4. Google Colab environment (late 2026): GPUs, preinstalled versions, Python 3.12 support, session limits, installing a package, VS Code/Antigravity extension

### Takeaway
Colab's latest listed runtime, 2026.10, uses Python 3.13; 2026.07 and 2026.04 used Python 3.12.13. CompactPy's `>=3.12` is therefore satisfied on all current runtimes.
- **Preinstalled:** Colab's GPU image (latest pip freeze) ships transformers 5.24.1, sentence-transformers 5.7.0, accelerate 1.16.0, torchao 0.10.0, triton 3.8.0, and a CUDA 13 build of torch. bitsandbytes and flash-attn are not preinstalled.
- **GPUs:** Free tier is effectively a T4 when available. Paid tiers add L4, A100 and H100 (and a G4/RTX PRO 6000 per third-party sources).
- **VS Code extension:** the official "Google Colab" extension (also on Open VSX for forks such as Antigravity) lets a local `.ipynb` run on a Colab runtime after Google OAuth sign-in.

### Cited Findings
- **Runtime versions table (official FAQ):**
  - 2026.10: Python 3.13.18, PyTorch 2.11.0, numpy 2.1.3, TF 2.21.0
  - 2026.07: Python 3.12.13, PyTorch 2.11.0, numpy 2.0.2
  - 2026.04: Python 3.12.13, PyTorch 2.10.0
  - Past runtimes are selectable under Runtime -> Change runtime type -> "Runtime Version". They are "available for 1 year after their release", and pinned older runtimes take 2-3 minutes to connect.
  - Source: [Colab Runtime Version FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)
- backend-info repo lists the same runtimes, plus 2026.01 (Python 3.12.12, PyTorch 2.9.0). It notes "There may be a one or two day delay to see the changes in Colab runtimes" — [googlecolab/backend-info](https://github.com/googlecolab/backend-info)
- **GPU image pip freeze** (`pip-freeze.gpu.txt`):
  - Versions: `torch==2.14.1+cu130`, `transformers==5.24.1`, `sentence-transformers==5.7.0`, `accelerate==1.16.0`, `triton==3.8.0`, `torchao==0.10.0`.
  - CUDA packages: `nvidia-cuda-runtime==13.0.96` and `nvidia-cudnn-cu13==9.24.0.43`, plus some cu12 libs.
  - **bitsandbytes and flash-attn absent.**
  - Header: the list reflects "the most recent submitted CL", not necessarily production.
  - Source: [backend-info pip-freeze.gpu.txt](https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.gpu.txt)
- CPU image pip freeze uses a `cp313` torch 2.14.1+cpu wheel, plus `tiktoken==0.14.0`, `networkx==3.7`, `numpy==2.4.6`, `peft==0.22.0`; `optimum` and `xformers` are absent — [backend-info pip-freeze.txt](https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.txt)
- **Conflict to flag:** the FAQ table says PyTorch 2.11.0 for 2026.10, but the backend-info pip-freeze shows torch 2.14.1. The freeze header says it may run ahead of production, so the freeze likely reflects a newer, unreleased image. Users should check `torch.__version__` in-session — [FAQ](https://research.google.com/colaboratory/runtime-version-faq.html) vs [pip-freeze.gpu.txt](https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.gpu.txt)
- Colab Enterprise notes say Python 3.13 is now the latest, and new runtimes from latest templates use 3.13 — [Colab Enterprise release notes](https://docs.cloud.google.com/colab/docs/release-notes) (search snippet; page not fetched in full)
- Historical: a colabtools issue tracked the upgrade to Python 3.12 — [colabtools #5483](https://github.com/googlecolab/colabtools/issues/5483)
- **Session limits (official FAQ):**
  - Free notebooks "can run for at most 12 hours, depending on availability and your usage patterns".
  - Idle runtimes time out.
  - "In the version of Colab that is free of charge, access to expensive resources like GPUs is heavily restricted".
  - GPU types "vary over time".
  - Pro, Pro+ and Pay As You Go give "increased compute availability based on your compute unit balance".
  - "Colab Pro+ supports continuous code execution for up to 24 hours".
  - Exhausted paid users revert to free-tier policies.
  - The FAQ names no specific GPU models.
  - Source: [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- **GPU tiers (third-party, not official; sources disagree on specifics):**
  - Free is effectively T4 only. Pro, Pro+ and Pay As You Go add L4 and A100 (40/80 GB).
  - H100 and G4 (RTX PRO 6000, 96 GB) are reportedly Pro+-only since Aug 2026; another source does not restrict them.
  - A Sept 2026 Colab CLI test saw L4/A100 requests denied on free.
  - Community-measured burn per 100 compute units: about 80-90 h on T4, 60 h on L4, 18 h on A100-40GB, 5-6 h on H100.
  - Sources: [fastero.com Colab GPU guide (2026)](https://fastero.com/blog/google-colab-gpu); [freakyjolly Colab free GPU limits 2026](https://freakyjolly.com/google-colab-free-gpu-limits/); [note.com Colab CLI free vs paid test](https://note.com/crisp_parrot8257/n/neb9e9713d06b?hl=en). The official pricing page [colab.research.google.com/signup](https://colab.research.google.com/signup) did not render its plan details to the fetcher.
- **VS Code extension:**
  - Announced Nov 13, 2025. Install: search "Google Colab" (ID `Google.colab`) in the Extensions view, plus the Jupyter dependency.
  - Connect: open or create a local `.ipynb` -> Select Kernel -> Colab -> choose runtime -> sign in with Google.
  - It supports "Pro-tier runtimes with premium GPUs and TPUs".
  - "for VS Code derivatives the extension is also published on Open VSX". Open VSX is the registry used by forks such as Antigravity and Cursor; that is an inference, since the post names no specific fork.
  - Source: [Google Developers Blog: Google Colab is Coming to VS Code](https://developers.googleblog.com/google-colab-is-coming-to-vs-code/)
- **Extension user guide:**
  - Sign-in: when prompted to "sign in using Google" select *Allow*. The browser OAuth flow redirects back to VS Code.
  - Kernel choice: *Auto Connect* (default server) or *New Colab Server* (pick machine type).
  - Local files are **not** automatically on the runtime. Options: right-click -> *Upload to Colab* (to `/content`), the `Colab: Mount Google Drive to Server...` command, or experimental Server Mounting.
  - Source: [colab-vscode User Guide wiki](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
- A GitHub issue reports that the remote runtime cannot access local files directly — [colab-vscode issue #210](https://github.com/googlecolab/colab-vscode/issues/210) (search result; not fetched)
- **Installing CompactPy in Colab:** pip VCS syntax `compactpy[extra] @ git+https://github.com/<owner>/CompactPy.git@<ref>`, i.e. `!pip install "compactpy[models] @ git+https://github.com/Sushitrashhhh/CompactPy.git@main"`. Alternatively, upload or mount the local workspace and run `pip install -e .` — [pip VCS support](https://pip.pypa.io/en/stable/topics/vcs-support/); [colab-vscode User Guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
- **kvpress conflict on Colab:** kvpress requires `transformers>=4.56.0,<5.3` ([kvpress pyproject](https://raw.githubusercontent.com/NVIDIA/kvpress/main/pyproject.toml)), while Colab preinstalls transformers 5.24.1 ([pip-freeze.gpu.txt](https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.gpu.txt)). Installing kvpress would therefore downgrade transformers. This inference is from the version specifiers; I did not test it in Colab.

### Inferences
- CompactPy's `requires-python>=3.12` works on Colab (3.12 or 3.13). It should avoid 3.14-only syntax, and CI should test both 3.12 and 3.13. The current CI matrix is `["3.12"]` only (local `.github/workflows/ci.yml`).
- Design target for the 15 techniques: a free T4 (16 GB, Turing, no bf16 or FlashAttention-2 support). The T4 spec and FA2 Ampere+ requirement come from my background knowledge and were not verified in this research, so another researcher should confirm them. FA2/flash-attn paths need L4/A100/H100 (paid) and a manual `pip install flash-attn`. bitsandbytes (LLM.int8) also needs a manual `pip install`.
- Notebooks should start with a version-print cell (`python --version`, `torch.__version__`, `transformers.__version__`, `nvidia-smi`) because the FAQ and freeze disagree.
- 12-hour free sessions with idle timeouts mean the benchmark harness should checkpoint results (e.g. to Drive) and keep per-technique runs short.

### Gaps
- No official Google page found listing exact GPU models per tier for late 2026; GPU-tier claims rely on third-party blogs.
- I could not determine which runtime (2026.10 vs a newer image with torch 2.14.1) is the live default today without running Colab.
- I did not confirm Antigravity by name in any official Colab extension source. Only "VS Code derivatives via Open VSX" is stated.
- Transformers version per official runtime table is not listed in the FAQ; only the pip-freeze gives 5.24.1.

## Q5. Testing strategy for GPU-dependent code when GitHub Actions has no GPU

### Takeaway
Use pytest skip mechanisms, following transformers' pattern:
- `pytest.importorskip("torch")` or `skipif(not torch.cuda.is_available())`, with shared markers defined in one file (e.g. `conftest.py`).
- An opt-in env flag (like transformers' `RUN_SLOW`) for heavy model tests.
- CPU-only CI on free GitHub runners.
- GPU tests run manually on Colab or on paid GitHub GPU runners, which exist only for Team/Enterprise Cloud org plans.

### Cited Findings
- pytest: "You can skip tests on a missing import by using pytest.importorskip at module level, within a test, or test setup function", e.g. `docutils = pytest.importorskip("docutils")`. `@pytest.mark.skipif(condition, reason=...)` handles conditional skips. "You can share skipif markers between modules", and "For larger test suites it's usually a good idea to have one file where you define the markers which you then consistently apply throughout your test suite" — [pytest skipping docs](https://docs.pytest.org/en/stable/how-to/skipping.html)
- transformers testing utilities:
  - `require_torch` → `unittest.skipUnless(is_torch_available(), "test requires PyTorch")`
  - `require_torch_gpu` → `skipUnless(torch_device == "cuda", "test requires CUDA")`
  - `require_torch_accelerator` → skips unless the device is non-CPU
  - `require_bitsandbytes`, `require_flash_attn` → skip based on library availability
  - `slow` → "Slow tests are skipped by default. Set the RUN_SLOW environment variable to a truthy value to run them."
  - Source: [transformers testing_utils.py](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/testing_utils.py)
- GitHub Actions GPU hosted runners (Linux/Windows, 4 vCPU + 1 T4) became GA in July 2024 — [GitHub changelog 2024-07-08](https://github.blog/changelog/2024-07-08-github-actions-gpu-hosted-runners-are-now-generally-available)
- GPU runners are "larger runners", available only to organizations and enterprises on GitHub Team or GitHub Enterprise Cloud plans, so free personal repos do not get them — [GitHub Docs: larger runners](https://docs.github.com/de/enterprise-cloud@latest/actions/concepts/runners/about-larger-runners); [GitHub Docs: supported runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners). These are search-result summaries; pricing pages were not fetched.
- CompactPy's current CI: ubuntu-latest, Python 3.12, `pip install -e .[test]`, `pytest`; tests exist only for attention, dedup, graph, scoring — local `.github/workflows/ci.yml`, `tests/`.

### Inferences
- Recommended CI split:
  1. Default job: CPU only. It installs core plus `[test]` and runs unit tests with GPU tests auto-skipped. Tiny CPU-runnable HF models (e.g. `sshleifer/tiny-gpt2`-style checkpoints) can exercise model-level wrappers. That checkpoint name was not verified here.
  2. Optional job: installs `[models]` on CPU to check imports and API wiring.
  3. GPU/benchmark tests: marked `@pytest.mark.gpu` / `slow` and run manually in a Colab notebook that installs from git.
- Since CompactPy already pulls in torch via sentence-transformers, CI could reduce install time by installing CPU-only torch from the PyTorch CPU index. Colab's own CPU image uses a `download.pytorch.org/whl/cpu` torch wheel ([pip-freeze.txt](https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.txt)); I did not fetch PyTorch install docs to cite this approach directly.
- Register custom markers (gpu, slow) in `pyproject.toml` `[tool.pytest.ini_options]`. This is standard pytest practice, but the skipping page fetched did not cover marker registration, so it needs a citation from pytest's marker docs.

### Gaps
- Did not fetch pytest's "Working with custom markers" page or GitHub's current GPU runner pricing.
- Did not verify a specific tiny HF test model ID suitable for CPU CI.
