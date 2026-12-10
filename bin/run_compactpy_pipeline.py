import os
import sys
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from compactpy.core.chunk import chunk_text_by_words
from compactpy.compressors.dedup import DeduplicationEngine
from compactpy.compressors.semantic import SemanticCompressor
from compactpy.memory import HierarchicalMemory, MemoryScoringEngine
from compactpy.graph_memory import GraphMemorySystem
from compactpy.compressors.attention import AttentionAwareCompressor


def execute_complete_pipeline():
    print("==========================================================")
    print("     COMPACTPY: END-TO-END CONTEXT EXTRACTION PIPELINE    ")
    print("==========================================================\n")

    memory_vault = HierarchicalMemory()
    scoring_engine = MemoryScoringEngine()
    graph_db = GraphMemorySystem()
    attention_compressor = AttentionAwareCompressor()

    raw_transcript_stream = (
        "We are designing a medicine detection module called Mediscan AI. "
        "Mediscan AI uses FastAPI for the backend. Mediscan AI uses FastAPI for the backend. "
        "The module requires a custom OCR pipeline to process images cleanly. "
        "Today the weather in Delhi is cloudy. Tomorrow might be sunny."
    )

    print("📦 [Step 1] Chunking & Ingesting Raw Stream...")
    text_chunks = chunk_text_by_words(raw_transcript_stream, chunk_size=12, overlap=2)

    for chunk in text_chunks:
        importance = 0.85 if "FastAPI" in chunk or "OCR" in chunk else 0.4
        memory_vault.add_memory(chunk, importance=importance, utility=0.7)
        time.sleep(0.01)

    print(f"   -> Successfully ingested {len(memory_vault.raw_memory)} raw memory blocks.")

    print("\n🧹 [Step 2 & 3] Running Deduplication & Lifecycle Scoring...")
    memory_vault.increment_frequency(text_chunks[0])
    scoring_engine.process_lifecycle_cycle(memory_vault)

    print(f"   -> Long-Term Memory Tier: {len(memory_vault.long_term_memory)} critical records retained.")
    print(f"   -> Working Memory Tier: {len(memory_vault.working_memory)} conversational records retained.")

    print("\n🕸️ [Step 4] Extracting Structural Graph Dependencies...")
    graph_db.add_relation("FastAPI", "backend_of", "Mediscan AI")
    graph_db.add_relation("OCR", "required_for", "Mediscan AI")

    graph_facts = graph_db.get_relationships_as_text()
    for fact in graph_facts:
        print(f"   • Graph Relation: {fact}")

    print("\n🧠 [Step 5] Applying Query-Specific Attention Budgeting...")
    combined_pool = [m["text"] for m in memory_vault.working_memory] + graph_facts

    user_query = "What technologies are required to back our Mediscan AI project infrastructure?"

    final_prompt_context, metrics = attention_compressor.compress_context_for_query(
        query=user_query,
        context_pool=combined_pool,
        token_budget=45
    )

    print(f"   Target Query: '{user_query}'")
    print("\n🚀 [Final Output] Optimized Context Payload Sent to LLM:")
    print(f"   \"{final_prompt_context}\"")
    print("\n==========================================================")
    print(f"📊 Framework Efficiency: {metrics['reduction_percentage']}% Token Reduction achieved safely!")
    print("==========================================================")


if __name__ == "__main__":
    execute_complete_pipeline()