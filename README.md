# CompactPy 🧠⚡

An intelligent, multi-evolutionary hierarchical memory and context compression framework designed to optimize LLM prompt footprints and eliminate token bloat in RAG pipelines.

[![PyPI Version](https://img.shields.io/pypi/v/compactpy.svg)](https://pypi.org/project/compactpy/)
[![GitHub Actions CI](https://github.com/Sushitrashhhh/CompactPy/actions/workflows/ci.yml/badge.svg)](https://github.com/Sushitrashhhh/CompactPy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub](https://img.shields.io/badge/github-Sushitrashhhh%2FCompactPy-blue)](https://github.com/Sushitrashhhh/CompactPy)

---

## � Motivation

This project was born out of practical challenges in building complex, agentic RAG systems for MLOps. When multiple agents collaborate to resolve an engineering ticket, they generate a massive stream of context: command outputs, API responses, code snippets, and conversational loops. Feeding this raw history into an LLM for the next reasoning step is inefficient and expensive. CompactPy was created to intelligently compress this stream, identifying and preserving critical information while discarding noise, ultimately making agentic systems more efficient, affordable, and scalable.

---

## �🚀 The Core Problem

Large Language Models have finite, expensive context windows. Storing raw, repetitive conversational history, system clutter, and loose narrative prose directly in the prompt window leads to massive API billing inflation, elevated system latency, and model confusion due to key context dilution.

**CompactPy solves this.** By mimicking cognitive memory tiers, vector math similarities, and directed knowledge graphs, it drops prompt footprints by **40%+** while perfectly preserving deep engineering states and concept dependencies.

---

## 🛠️ Multi-Evolutionary Architecture

CompactPy processes raw runtime context streams across six specialized optimization phases:

### 1. Token Analytics Core (`compactpy.core`)

Uses high-speed BPE tokenization via `tiktoken` to run precision boundaries, calculating exact text lengths and tracking compression metrics down to individual bits.

### 2. Algorithmic Compression Engines (`compactpy.compressors`)

* **Exact Deduplication Engine:** Automatically strips out repetitive context loops and chronological logs while keeping structural stream order intact.
* **Semantic Compressor:** Embeds data blocks via `SentenceTransformer`, executing vector **Cosine Similarity** arrays to eliminate overlapping thoughts (e.g., keeping only one variation of a phrase if similarity crosses a `0.75` threshold).

### 3. Hierarchical Memory Repository (`compactpy.memory`)

Isolates text strings into explicit cognitive abstraction layers based on real-world utility:

* `raw_memory`: The volatile, incoming execution log dump.
* `working_memory`: Active short-term operational buffers available for immediate context retrieval.
* `long_term_memory`: High-value project parameters and user rules that never decay.

### 4. Memory Scoring Engine (`compactpy.memory.scoring`)

Memories are evaluated dynamically using a custom, long-horizon linear performance formula:

```math
Score = 0.4 × Importance + 0.3 × Utility + 0.2 × Frequency + 0.1 × Recency
```

High-scoring nodes are promoted straight to Long-Term Memory, medium nodes stay in Working storage, and low-scoring noise is automatically evicted to prevent token bloat.

### 5. Relational Graph Memory System (`compactpy.graph_memory`)

Converts raw long-term strings into dense, indexed, bidirectional **Knowledge Graphs** using `NetworkX`. Instead of raw prose, it stores knowledge as structured triplets:

```text
Source Entity --(Relation)--> Target Entity
```

**Example:**

```text
FastAPI --(backend_of)--> Mediscan AI
```

This retains complex causal relationships without wasting prompt space.

### 6. Attention-Aware Compressor (`compactpy.compressors.attention`)

Acts as a dynamic "Importance Predictor." When a user passes a live query, it calculates the attention weight of your history pool relative to that query, dynamically filling a targeted prompt token budget with the highest-relevance vectors.

---

## 💾 Installation

Install the production framework directly from PyPI:

```bash
pip install compactpy
```

Optional feature groups:

| Extra | Adds | For |
| --- | --- | --- |
| `compactpy[ml]` | scikit-learn | `compactpy.ml` clustering / ranking |
| `compactpy[lingua]` | llmlingua | LLMLingua-2 prompt compression (`compactpy.compressors.lingua`) |
| `compactpy[models]` | transformers, accelerate | KV-cache compression for local models (`compactpy.models`) |
| `compactpy[quant]` | bitsandbytes | LLM.int8() / NF4 weight quantization (CUDA) |
| `compactpy[bench]` | datasets | Benchmark harness with WikiText-2 perplexity (`compactpy.bench`) |
| `compactpy[all]` | all of the above | |

---

## 🧩 Model-Level Compression (optional, for locally run models)

Everything above shrinks the **prompt text** you send to an LLM API. The features below act *inside* a local
Hugging Face model instead. They do not reduce API tokens, but they let a local model hold more RAG context or
agent memory in the same GPU memory. The design and the reasons for each choice are in
[reports/CompactPy model compression techniques.md](reports/CompactPy%20model%20compression%20techniques.md).

```python
from compactpy.models import load_causal_lm, cache_kwarg
from compactpy.models.kv import KIVICache, SinkWindowCache
from compactpy.bench import compare, Variant

model, tok = load_causal_lm("Qwen/Qwen3-0.6B")             # SDPA attention, fp16 on T4 / bf16 on Ampere+
inputs = tok("Summarise the incident log:", return_tensors="pt").to(model.device)

# KIVI 2-bit KV cache: keys per-channel, values per-token, group 32, last 128 tokens kept in full precision
out = model.generate(**inputs, max_new_tokens=128, **{cache_kwarg(model): KIVICache(nbits=2)})

# Side-by-side: weights MB, peak VRAM, tokens/s, KV-cache MB, WikiText-2 perplexity delta
compare(Variant("fp16", model), Variant("KIVI-2", model, cache_factory=lambda: KIVICache(nbits=2)), tokenizer=tok)
```

* **`KIVICache`** implements [KIVI](https://arxiv.org/abs/2402.02750) as described in the paper (keys per-channel,
  values per-token, append-only). This differs from `transformers.QuantizedCache`, which quantizes keys and values
  the same way and re-quantizes the whole cache. It is pure PyTorch, so it saves memory but is slower than an fp16
  cache.
* **`SinkWindowCache`** keeps the first tokens plus a recent window ([StreamingLLM](https://arxiv.org/abs/2309.17453)),
  so KV memory stays bounded. Tokens keep their original positions, as in NVIDIA kvpress's default, so the total length
  must stay within the model's context.
* **`load_causal_lm(..., quantization="int8" | "nf4")`** loads LLM.int8() or NF4 weights through bitsandbytes.
* **`compactpy.models.env.environment_report()`** shows the GPU, its compute capability and which SDPA kernels run.
  On a T4, FlashAttention is not available.

GPU tests and benchmarks run on Google Colab with
[notebooks/compactpy_gpu_tests.ipynb](notebooks/compactpy_gpu_tests.ipynb). Run `python bin/make_colab_zip.py`,
upload `dist/compactpy-src.zip` to `/content`, then run all cells. Locally, `pytest` runs the CPU suite.
GPU-marked tests skip without CUDA, and `slow` tests need `RUN_SLOW=1`.

---

## 💻 Quickstart: End-to-End Pipeline

Here is how to run the complete automated ingestion, scoring, and query-aware compaction loop:

```python
from compactpy.memory import HierarchicalMemory
from compactpy.memory.scoring import MemoryScoringEngine
from compactpy.graph_memory import GraphMemorySystem
from compactpy.compressors.attention import AttentionAwareCompressor

# 1. Initialize our modular cognitive layers
memory_vault = HierarchicalMemory()
scoring_engine = MemoryScoringEngine()
graph_db = GraphMemorySystem()
attention_compressor = AttentionAwareCompressor()

# 2. Ingest raw conversational logs
raw_logs = [
    "We are designing a medicine detection module called Mediscan AI.",
    "Mediscan AI uses FastAPI for the backend framework architecture.",
    "Today the weather in Delhi is cloudy and rainy."
]

for log in raw_logs:
    importance = 0.85 if "FastAPI" in log or "Mediscan" in log else 0.3
    memory_vault.add_memory(log, importance=importance, utility=0.7)

# 3. Simulate usage hits and run lifecycle scoring
memory_vault.increment_frequency(raw_logs[1])
scoring_engine.process_lifecycle_cycle(memory_vault)

# 4. Map persistent facts into the knowledge graph
graph_db.add_relation("FastAPI", "backend_of", "Mediscan AI")
graph_facts = graph_db.get_relationships_as_text()

# 5. Build a query-aware compact context
user_query = "What backend options did we settle on for Mediscan AI?"
combined_context = [m["text"] for m in memory_vault.working_memory] + graph_facts

optimized_payload, metrics = attention_compressor.compress_context_for_query(
    query=user_query,
    context_pool=combined_context,
    token_budget=45
)

print(f"Optimized Prompt Context: {optimized_payload}")
print(f"Token Reduction: {metrics['reduction_percentage']}%")
```

---

## 🧪 Running Validation Demos

The project repository keeps runnable verification scripts under `bin/`. Run them to watch the math and optimization phases execute live in your terminal:

```bash
# Test token utilities and basic compressors
python bin/demo_phase1_foundations.py
python bin/demo_step2.py

# Test hierarchical lifecycle scoring loops
python bin/demo_step3.py

# Test graph relationship mapping
python bin/demo_step5.py

# Test dynamic attention query budgeting
python bin/demo_step6.py

# Run the complete end-to-end processing pipeline
python bin/run_compactpy_pipeline.py
```

---

## 📊 Performance Benchmarks

CompactPy scales robustly with dense context footprints. Below is the empirical efficiency evaluation demonstrating token reduction scaling against processing latency:

![CompactPy Performance Curve](bin/compactpy_benchmark_curve.png)

* **Token Optimization:** Reaches up to **95%+ token space reduction** under dense context scales by aggressively pruning semantic redundancies and noise.
* **Latency Footprint:** Post-initialization, context filtration operates dynamically in **under 50ms**, ensuring real-world suitability for high-throughput LLM pipelines.


## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
